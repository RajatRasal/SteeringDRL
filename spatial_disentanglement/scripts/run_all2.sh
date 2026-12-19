#!/usr/bin/env bash

set -euo pipefail
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"

submit_repeats() {
    local partition=$1 job_name=$2 config=$3
    TIME=24:00:00 GPUS=1 CPUS_PER_GPU=16 QOS=normal REPEAT=5 \
        "$repo_root/spatial_disentanglement/scripts/dup_run_sbatch.sh" \
        "$partition" "$job_name" spatial_disentanglement.scripts.train \
        "$config" --task img_based --fp16 --cudnn
}

submit_repeats a40 sa_ldm_clevrtex_params-res128_r32 \
    spatial_disentanglement/slotdiffusion/img_based/configs/sa_ldm/sa_ldm_clevrtex_params-res128_r32.py
submit_repeats a40 sa_ldm_clevrtex_params-res128 \
    spatial_disentanglement/slotdiffusion/img_based/configs/sa_ldm/sa_ldm_clevrtex_params-res128.py
submit_repeats a40 sa_ldm_dino_coco_params-res224_ctsigmoid \
    spatial_disentanglement/slotdiffusion/img_based/configs/sa_ldm/sa_ldm_dino_coco_params-res224_ctsigmoid.py
submit_repeats a40 sa_ldm_dino_voc_params-res224_ctsigmoid \
    spatial_disentanglement/slotdiffusion/img_based/configs/sa_ldm/sa_ldm_dino_voc_params-res224_ctsigmoid.py
