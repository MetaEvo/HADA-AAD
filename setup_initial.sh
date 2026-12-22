#!/bin/bash
# ============================================================================
# Setup Initial Generation - Run current code directly in Docker containers
# ============================================================================
#
# Usage:
#   bash setup_initial.sh                    # Run all domains
#   bash setup_initial.sh bbob_unconstrained # Run only bbob_unconstrained
#   bash setup_initial.sh bbob_constrained   # Run only bbob_constrained
#   bash setup_initial.sh metabox_mo         # Run only metabox_mo
#
# Output:
#   outputs/initial_<domain>_0/report.json
#   outputs/initial_<domain>_0/predictions.csv
#   outputs/initial_<domain>_0/generate.log
#
# This is the directory that generate_loop.py's setup_initial_gen() copies
# into gen_initial/<domain>_eval (and gen_initial/<domain>_eval_validate).
#
# ============================================================================

set -u

# Always operate from the project root so the volume mount is correct
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

REPO_NAME="hada"
IMAGE_NAME="hada"
RUN_ID=$(date +%Y%m%d_%H%M%S_%N)

CURRENT_CONTAINER=""

cleanup_current_container() {
    if [ -n "${CURRENT_CONTAINER}" ]; then
        docker rm -f "${CURRENT_CONTAINER}" >/dev/null 2>&1 || true
        CURRENT_CONTAINER=""
    fi
}
trap cleanup_current_container EXIT INT TERM

if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: docker command not found."
    exit 1
fi

if ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
    echo "ERROR: Docker image '${IMAGE_NAME}' not found."
    echo "Build it first: docker build -t ${IMAGE_NAME} -f Dockerfile ."
    exit 1
fi

# Function to run initial eval for a domain in a container
run_initial_eval() {
    local domain=$1
    local output_dir="outputs/initial_${domain}_0"
    local container_name="${REPO_NAME}-initial-${domain}-${RUN_ID}"

    echo "=== Running initial eval for ${domain} ==="

    # multi_seed_eval writes report.json / predictions.csv directly into output_dir
    rm -rf "${output_dir}"
    mkdir -p "${output_dir}"

    # Remove any stale container with the same name
    docker rm -f "${container_name}" >/dev/null 2>&1 || true

    CURRENT_CONTAINER="${container_name}"
    if ! docker create --name "${container_name}" --network=host \
        -v "$(pwd)":/hada "${IMAGE_NAME}" tail -f /dev/null >/dev/null; then
        echo "ERROR: failed to create container '${container_name}'"
        exit 1
    fi

    if ! docker start "${container_name}" >/dev/null; then
        echo "ERROR: failed to start container '${container_name}'"
        cleanup_current_container
        exit 1
    fi

    echo "Running evaluation inside container..."
    docker exec -w /hada "${container_name}" bash -c "
        set -o pipefail;
        python -m domains.multi_seed_eval --domain ${domain} --output_dir /hada/${output_dir} 2>&1 | tee /hada/${output_dir}/generate.log
    "
    local exit_code=$?

    cleanup_current_container

    if [ ${exit_code} -ne 0 ]; then
        echo "ERROR: initial eval failed for ${domain} (exit code ${exit_code})"
        exit ${exit_code}
    fi

    if [ ! -s "${output_dir}/report.json" ]; then
        echo "ERROR: ${output_dir}/report.json was not produced for ${domain}"
        exit 1
    fi

    echo "=== Completed initial eval for ${domain} ==="
    echo "    score: $(python3 -c "import json;print(json.load(open('${output_dir}/report.json')).get('score'))" 2>/dev/null || echo 'n/a')"
    echo "    results: ${output_dir}/"
    echo
}

case "${1:-all}" in
    bbob_unconstrained)
        run_initial_eval "bbob_unconstrained"
        ;;
    bbob_constrained)
        run_initial_eval "bbob_constrained"
        ;;
    metabox_mo)
        run_initial_eval "metabox_mo"
        ;;
    all|"")
        run_initial_eval "bbob_unconstrained"
        run_initial_eval "bbob_constrained"
        run_initial_eval "metabox_mo"
        ;;
    *)
        echo "Unknown domain: $1"
        echo "Usage: bash setup_initial.sh [bbob_unconstrained|bbob_constrained|metabox_mo|all]"
        exit 1
        ;;
esac