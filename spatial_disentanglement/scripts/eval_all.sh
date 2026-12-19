#!/usr/bin/env bash
# Evaluate the five VOC segmentation runs from the repository root with:
#   sbatch spatial_disentanglement/scripts/eval_all.sh

#SBATCH --output=spatial-eval.%N.%j.log
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00

set -euo pipefail
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"

for i in $(seq 1 5); do
    uv run python3 -m spatial_disentanglement.slotdiffusion.img_based.test_seg \
        --params "spatial_disentanglement/slotdiffusion/img_based/configs/sa_ldm/sa_ldm_dino_voc_params-res224_ctsigmoid-dup$i.py" \
        --weight "checkpoint/sa_ldm_dino_voc_params-res224_ctsigmoid-dup$i/models/model_82500.pth" \
        --bs 64
done
