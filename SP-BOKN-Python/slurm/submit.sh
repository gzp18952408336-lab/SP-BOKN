#!/usr/bin/env bash
set -euo pipefail
: "${DATA:?Set DATA to the directory containing the raw COMSOL files}"
: "${RUN:?Set RUN to a shared run directory}"
export DATA RUN
export CONDITIONS="${CONDITIONS:-examples/conditions.csv}"
export MODE="${MODE:---estimate-missing}"
export CHUNK="${CHUNK:-1}"
JOBS="${JOBS:-1}"
PARALLEL="${PARALLEL:-8}"
mkdir -p logs "$RUN"
gpu=(--gres=gpu:1)
submit() {
    local id
    id=$(sbatch --parsable "$@")
    echo "${id%%;*}"
}

dependency=()
if [[ ! -f "$RUN/plan.npz" ]]; then
    pre=$(submit -J swro-prep slurm/job.sh prepare)
    dependency=("--dependency=afterok:$pre")
fi
if [[ ! -f "$RUN/latest.pt" ]]; then
    init=$(submit -J swro-op "${gpu[@]}" "${dependency[@]}" --array="0-7%$PARALLEL" slurm/job.sh initial)
    loo=$(submit -J swro-loo "${gpu[@]}" "${dependency[@]}" --array="0-99%$PARALLEL" slurm/job.sh replay)
    dependency=("--dependency=afterok:$init:$loo")
    echo "Initial operators $init, replay $loo"
fi
for ((i=0; i<JOBS; i++)); do
    job=$(submit -J swro-seq "${gpu[@]}" "${dependency[@]}" slurm/job.sh train)
    dependency=("--dependency=afterok:$job")
    echo "Sequential job $job"
done
