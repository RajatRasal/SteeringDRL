#!/usr/bin/env bash

# Copy a Python config for each repetition and submit module-based training.
# Usage: dup_run_sbatch.sh PARTITION JOB_NAME MODULE PARAMS [module arguments...]

set -euo pipefail

if (( $# < 4 )); then
    echo "Usage: $0 PARTITION JOB_NAME MODULE PARAMS [module arguments...]" >&2
    exit 2
fi

partition=$1
job_name=$2
module=$3
params=$4
shift 4
module_args=("$@")
repeat=${REPEAT:-3}
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
params_path="$repo_root/$params"

if [[ ! -f $params_path ]]; then
    echo "Config file not found: $params_path" >&2
    exit 2
fi

for repeat_idx in $(seq 1 "$repeat"); do
    config_stem=${params_path%.py}
    repeated_params="${config_stem}-dup${repeat_idx}.py"
    if [[ ! -e $repeated_params ]]; then
        cp "$params_path" "$repeated_params"
    fi
    repeated_job="${job_name}-dup${repeat_idx}"
    "$(dirname "${BASH_SOURCE[0]}")/sbatch_run.sh" \
        "$partition" "$repeated_job" "$module" \
        --params "$repeated_params" "${module_args[@]}"
done
