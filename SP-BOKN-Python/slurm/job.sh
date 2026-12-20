#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/%x-%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=(--data "$DATA" --run "$RUN")
if [[ -n "${BOUNDARY_DIR:-}" ]]; then
    base+=(--boundary-dir "$BOUNDARY_DIR")
fi
case "$1" in
    prepare)
        python -u -m spbokn prepare "${base[@]}" --config configs/swro.json \
            --workers "$SLURM_CPUS_PER_TASK" --conditions "$CONDITIONS" "${MODE[@]}"
        ;;
    initial|replay)
        python -u -m spbokn "$1" "${base[@]}" --device cuda --index "$SLURM_ARRAY_TASK_ID"
        ;;
    train)
        python -u -m spbokn train "${base[@]}" --device cuda --count "$CHUNK"
        ;;
    *) exit 2 ;;
esac
