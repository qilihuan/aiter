#!/bin/bash
# Build glm53-pd-aiter:dev from glm53-dep8-aiter:dev and the checkout of this branch.
#   build.sh [--base IMAGE] [--tag TAG] [--ctx DIR]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
BASE=glm53-dep8-aiter:dev
TAG=glm53-pd-aiter:dev
CTX=/home/qilihuan/workspace/dockerx/glm53_fp8/tmp/aiter_pd_image_ctx
while [ $# -gt 0 ]; do
  case $1 in
    --base) BASE=$2; shift 2;;
    --tag) TAG=$2; shift 2;;
    --ctx) CTX=$2; shift 2;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
rm -rf "$CTX"; mkdir -p "$CTX/aiter/ops/flydsl/kernels" "$CTX/aiter/aot/flydsl" "$CTX/op_tests/multigpu_tests" "$CTX/tests"
# Committed files only (git archive), so the image matches the branch head.
git -C "$REPO" archive HEAD aiter/ops/flydsl/kernels/mega_moe aiter/aot/flydsl/mega_moe.py \
    op_tests/multigpu_tests/test_mega_moe_v2.py op_tests/multigpu_tests/tune_mega_moe_fused.py \
    tests/test_mega_moe_gfx950_route_plan.py | tar -x -C "$CTX"
cp "$HERE/Dockerfile" "$CTX/Dockerfile"
docker build --network host --build-arg BASE="$BASE" -t "$TAG" -f "$CTX/Dockerfile" "$CTX" 2>&1 \
    | tee "$CTX/../aiter_pd_image_build_$(echo "$TAG" | tr ':/' '__').log"
rm -rf "$CTX"
