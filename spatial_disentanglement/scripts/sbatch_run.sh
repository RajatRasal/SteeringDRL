#!/usr/bin/env bash

# Submit a module-based spatial-disentanglement command from the repository root.
# Usage: sbatch_run.sh PARTITION JOB_NAME MODULE [ddp] [module arguments...]

set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: $0 PARTITION JOB_NAME MODULE [ddp] [module arguments...]" >&2
    exit 2
fi

partition=$1
job_name=$2
module=$3
shift 3
ddp=""
if [[ ${1:-} == "ddp" ]]; then
    ddp=ddp
    shift
fi
module_args=("$@")

gpus=${GPUS:-1}
cpus_per_gpu=${CPUS_PER_GPU:-8}
qos=${QOS:-normal}
time_limit=${TIME:-0}
cpus_per_task=$((gpus * cpus_per_gpu))
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
safe_job_name=${job_name//\//_}
log_dir="$repo_root/checkpoint/$(basename -- "$job_name")"
mkdir -p "$log_dir"
log_file="$log_dir/$(date '+%Y-%m-%d_%H:%M:%S').log"
script="$repo_root/run-${safe_job_name}.slrm"

if [[ $ddp == ddp ]]; then
    port=$((29501 + RANDOM % 100))
    command=(uv run torchrun --nproc_per_node="$gpus" --master_port="$port" -m "$module" "${module_args[@]}")
else
    command=(uv run python3 -m "$module" "${module_args[@]}")
fi
command_string=""
for arg in "${command[@]}"; do
    printf -v quoted_arg '%q' "$arg"
    command_string+=" $quoted_arg"
done

cat > "$script" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=$safe_job_name
#SBATCH --output=$log_file
#SBATCH --error=$log_file
#SBATCH --open-mode=append
#SBATCH --partition=$partition
#SBATCH --cpus-per-task=$cpus_per_task
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:$partition:$gpus
#SBATCH --nodes=1
#SBATCH --qos=$qos
#SBATCH --time=$time_limit

set -euo pipefail
cd "$repo_root"
echo "SLURM job: \$SLURM_JOB_ID"
echo "Partition: \$SLURM_JOB_PARTITION"
uv --version
uv run python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())'
$command_string
EOF

sbatch "$script"
rm -f "$script"
