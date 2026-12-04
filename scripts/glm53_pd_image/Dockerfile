# glm53-pd-aiter: glm53-dep8-aiter (aiter branch glm53-megamoe-fused, prebuilt) + the glm53-megamoe-ep4 python changes
# (GLM-5.3 EP4 layouts of MegaMoEV2) + a FlyDSL AOT replay of every MegaMoE profile.
# Why a replay: the FlyDSL AOT cache keys its kernels on the source text of mega_moe_config.py, so the EP4 patch
# invalidates the EP8 entries of the parent image too. The replay (CPU only, `python -m aiter.aot.flydsl.mega_moe`)
# rebuilds all of them; the compiled aiter/jit/*.so modules do not depend on the changed files.
# Build with build.sh (it exports the changed files of the branch into the context).
ARG BASE=glm53-dep8-aiter:dev
FROM ${BASE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY aiter /sgl-workspace/aiter/aiter
COPY op_tests /sgl-workspace/aiter/op_tests
COPY tests /sgl-workspace/aiter/tests
WORKDIR /sgl-workspace/aiter
# Same env as the parent image build (the AOT cache keys on AITER_MEGA_FIXED_SLOT_MAX_MTPR).
ENV GPU_ARCHS=gfx950 \
    AITER_MEGA_FIXED_SLOT_MAX_MTPR=511
RUN python3 -m aiter.aot.flydsl.mega_moe 2>&1 | tail -n 40
# Every EP4 key must load from the cache (no compile at serving time).
RUN python3 -m aiter.aot.flydsl.mega_moe --check --world-size 4 --experts-per-rank 65 --topk 9 --model-dim 6144 \
        --inter-dim 2048 --swiglu-limit 0 --quant a4w4 --mtpr 128 512 2>&1 | tail -n 5 \
    && python3 -m aiter.aot.flydsl.mega_moe --check --world-size 4 --experts-per-rank 64 --topk 8 --model-dim 6144 \
        --inter-dim 2048 --swiglu-limit 0 --quant a4w4 --mtpr 128 512 2>&1 | tail -n 5
