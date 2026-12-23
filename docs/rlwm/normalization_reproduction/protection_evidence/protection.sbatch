#!/bin/bash -l
#SBATCH --job-name=TF_NORM_PROTECT
#SBATCH --partition=a100mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a100small:1
#SBATCH --time=00:20:00

set -Eeuo pipefail

D="$PWD"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

unset PYTHONOPTIMIZE

source "$HOME/gpu_neko_tf/neko-rlwm-supervisor-review/scripts/alex/setup_neko_torchfort_al9_bc_curved.sh"

PY="$(cat python_path.txt)"

sha256sum -c execution.sha256
sha256sum -c libraries.sha256

for MODE in SINGLE ANTI2
do
    echo "===== $MODE ====="

    if ! "$PY" -B protection_test.py "$D" "$MODE" \
        > "$MODE.log" 2>&1
    then
        tail -n 100 "$MODE.log"
        exit 1
    fi

    tail -n 50 "$MODE.log"

    grep -Fxq \
        'PROTECTION_ARM=PASS' \
        "$MODE.log"
done

O="$(cat actual_regression_path.txt)"

(
    cd "$O"
    sha256sum -c original_inputs.sha256 --quiet
    sha256sum -c results.sha256 --quiet
)

find SINGLE ANTI2 -type f -print0 |
    sort -z |
    xargs -0 sha256sum \
    > results.sha256

sha256sum SINGLE.log ANTI2.log \
    >> results.sha256

sha256sum -c results.sha256 --quiet

echo "ORIGINAL_CHECKPOINTS_PRESERVED=PASS"
echo "RETRY21P8B_EXECUTION=PASS"
