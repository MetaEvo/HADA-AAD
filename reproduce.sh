#!/usr/bin/env bash
# Evaluate the released HADA* in an isolated copy of metabbo/.
set -euo pipefail
cd "$(dirname "$0")"
docker build -t hada:latest -f Dockerfile .
mkdir -p outputs
out=$(mktemp -d "$PWD/outputs/hada-star-20d-100k.XXXXXXXX")
docker run --rm --network=none --user "$(id -u):$(id -g)" \
    --tmpfs /hada/metabbo:rw,mode=1777 -e HOME=/tmp \
    -v "$out:/hada/outputs" -w /hada hada:latest bash -eu -c '
    cp results/bbob_unconstrained/hada_star_gen23/metabbo/*.py metabbo/
    python -B -c "from metabbo.ec_algorithm import DEOptimizer, ShadeOptimizer
if ShadeOptimizer is None or not issubclass(DEOptimizer, ShadeOptimizer):
    raise RuntimeError(\"Could not load the released HADA* optimizer\")"
    python -B -m domains.harness --domain bbob_unconstrained --split test \
        --skip_task_agent --run_id scores --num_epochs 10 --seeds 42-51 --bbob_fes 100000
    python -B -m domains.report --domain bbob_unconstrained --split test --dname outputs/scores
'
echo "Results: $out/scores"
