# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
r"""Sweep config candidates of the MegaMoEV2 fused routes (small- and large-input) on one network.

One instance as production builds it (``routed=True``, ``--mtpr``), each candidate a set of knob overrides applied
to the selected config of the token buckets it names; every M is timed (CUDA graph replay, median, max over ranks)
and its output compared with the default config's (relL2). A candidate must not change a protocol knob (direct_done,
tok_done, tok_counters, bf16_head_tokens, dedup_rows, bucket_pairs, comb_tok_wait, row_align, scale_stage): those
size buffers at construction, so they come with ``--recipe`` (the layout's whole tune is the one of another layout).

    torchrun --nproc-per-node 8 tune_mega_moe_fused.py --network glm53 --quant a4w4 --path small \
        --tokens 1,8,64,256,512 --cands cands.json
    cands.json: [{"name": "dcu64", "stage1": {"num_dispatch_cu": 64}, "buckets": [64, 128]}]
    keys: stage1, stage2, fused_stage1, fused_stage2 (dataclass fields of mega_moe_config), buckets (optional).
    --recipe base | untuned | flash_ep8 | v4pro: the network's own tune (base), the generic config, or the tune of
    EP8 V4.1-Flash / V4-Pro.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import replace

os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "40G")

import test_mega_moe_v2 as T
import torch
import torch.distributed as dist

from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
from aiter.ops.flydsl.kernels.mega_moe import mega_moe_config as mc
from aiter.ops.flydsl.kernels.mega_moe import mega_moe_large_m as lm
from aiter.ops.flydsl.kernels.mega_moe import mega_moe_small_m as sm

CUR = {"cand": None}


def _apply(config, tokens):
    cand = CUR["cand"]
    if not cand:
        return config
    bucket = mc.nearest_token_bucket(max(int(tokens), 1), mc.FUSED_TOKEN_BUCKETS)
    if cand.get("buckets") and bucket not in cand["buckets"]:
        return config
    return replace(
        config,
        stage1=replace(config.stage1, **cand.get("stage1", {})),
        stage2=replace(config.stage2, **cand.get("stage2", {})),
        fused_stage1=replace(config.fused_stage1, **cand.get("fused_stage1", {})),
        fused_stage2=replace(config.fused_stage2, **cand.get("fused_stage2", {})),
    )


def _use_recipe(recipe, layout):
    # _fused_config picks a layout's tune by comparing its layout with these constants: let the network take
    # another layout's tune.
    if recipe == "base":
        return
    # Take the GLM-5.3 layouts out of _fused_config's own branch.
    mc.GLM53_LAYOUTS = ()
    if recipe == "flash_ep8":
        mc.V41_FLASH_EP8_LAYOUT = layout
    elif recipe == "v4pro":
        mc.V4_PRO_EP8_LAYOUT = layout
    elif recipe != "untuned":
        raise ValueError(recipe)
    mc._fused_config.cache_clear()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--network", default="glm53")
    p.add_argument("--quant", default="a4w4")
    p.add_argument("--path", choices=("small", "large"), required=True)
    p.add_argument("--mtpr", type=int, default=8192)
    p.add_argument("--tokens", required=True)
    p.add_argument("--cands", default="")
    p.add_argument("--recipe", default="base")
    p.add_argument("--routes", default="u", help="';'-separated: u = uniform, zX = zipf X")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    T._SHARED_SLOT = a.network in T._SHARED_SLOT_NETWORKS
    net = T.NETWORKS[a.network]
    ep_world = int(os.environ.get("WORLD_SIZE", "8"))
    epr = net["experts"] // ep_world
    _use_recipe(a.recipe, (ep_world, epr, net["model_dim"], net["inter_dim"]))
    cands = [{"name": "default"}] + (json.load(open(a.cands)) if a.cands else [])

    rank, world, device = T._setup_dist()
    try:
        w = T._quantize_weights(
            net["model_dim"], net["inter_dim"], epr, rank, a.seed, device
        )[:4]
        moe = MegaMoEV2(
            rank=rank, world_size=world, quant=a.quant, w1=w[0], w1_scale=w[1], w2=w[2], w2_scale=w[3],
            max_tok_per_rank=a.mtpr, large_m_state_slots=2, routed=True, **net,
        )
        base_small = [dict(rt._configs) for rt in moe._small_m_runtimes]
        _orig_large = lm.select_fused_config
        lm.select_fused_config = lambda tokens, mtpr, **kw: _apply(_orig_large(tokens, mtpr, **kw), tokens)

        def set_small(cand):
            CUR["cand"] = cand
            for rt, base in zip(moe._small_m_runtimes, base_small):
                rt._configs = {b: _apply(c, b) for b, c in base.items()}

        res = {}
        for route in [r for r in a.routes.split(";") if r]:
            zm = re.search(r"z([0-9.]+)", route)
            zipf = float(zm.group(1)) if zm else 0.0
            for m in [int(t) for t in a.tokens.split(",")]:
                x, wt, ids = T._make_inputs(
                    m, net["model_dim"], net["experts"], net["topk"], rank, a.seed + m, device,
                    force_fanout_boundary=False, inject_invalid_route=False, force_padding_boundary=False, zipf=zipf,
                )
                if a.path == "small":
                    fn = lambda: moe.forward(x, wt, ids, max_tokens=m)[:m]  # noqa: E731
                    calls = 50
                else:
                    fn = lambda: moe.forward(x, wt, ids, max_tokens=m)[:m]  # noqa: E731
                    calls = 20 if m <= 2048 else (6 if m <= 8192 else 3)
                ref = None
                for c in cands:
                    cand = None if c["name"] == "default" else c
                    set_small(cand)
                    CUR["cand"] = cand
                    try:
                        out = fn().clone()
                        T._barrier()
                        err = torch.sum((out.float() - (ref if ref is not None else out).float()) ** 2)
                        den = torch.sum((ref if ref is not None else out).float() ** 2)
                        dist.all_reduce(err)
                        dist.all_reduce(den)
                        rel = float(torch.sqrt(err / den.clamp_min(1e-30)))
                        if ref is None:
                            ref = out
                        t = T._time_replays(fn, calls, a.trials, device)
                    except Exception as e:  # noqa: BLE001
                        t, rel = float("nan"), float("nan")
                        if rank == 0:
                            import traceback

                            traceback.print_exc()
                            print(f"[ERR] M={m} {c['name']}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                    res.setdefault(f"{route}:{m}", {})[c["name"]] = (t, rel)
                    if rank == 0:
                        print(
                            f"[TUNE]{a.tag} recipe={a.recipe} route={route} path={a.path} M={m} cand={c['name']} "
                            f"us={t:.1f} relL2_vs_default={rel:.4f}", flush=True,
                        )
        CUR["cand"] = None
        if rank == 0:
            names = [c["name"] for c in cands]
            print("| M | " + " | ".join(names) + " | best |")
            print("|---" * (len(names) + 2) + "|")
            for m, r in res.items():
                best = min((v[0], k) for k, v in r.items() if v[0] == v[0])
                print(f"| {m} | " + " | ".join(f"{r[n][0]:.1f}" for n in names) + f" | {best[1]} ({r['default'][0] / best[0]:.3f}x) |", flush=True)
    finally:
        T._cleanup()


if __name__ == "__main__":
    main()
