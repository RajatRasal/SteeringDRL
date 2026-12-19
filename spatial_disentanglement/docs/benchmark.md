# Benchmark

## Overview

We provide instructions on reproducing the results reported in the paper, including:

-   Fully unsupervised object-centric learning on CLEVRTex, CelebA, MOVi-D/E/Solid/Tex
-   Video prediction and VQA on Physion with SlotFormer
-   Unsupervised segmentation on PASCAL VOC and MS COCO with DINO

**We provide config files for SlotDiffusion AND baselines.**

### Pre-trained Weights

We provide pre-trained weights of our models on [Google Drive](https://drive.google.com/file/d/1PSElX2ucqqLuCjjl2_skM-7-qjwb2hWh/view?usp=sharing) to facilitate future research.
Please download the pre-trained weights `pretrained.zip` and unzip them to [`spatial_disentanglement/pretrained/`](../pretrained/).

## Basic Usage

**We provide a unified script [train.py](../scripts/train.py) to train all models used in this project.**
You should always call it in the root directory of this repo (i.e. calling `uv run python3 -m spatial_disentanglement.scripts.train xxx`).

**All of the model training can be done by specifying the task it belongs to (we have 3 tasks: `img_based`, `video_based`, `vp_vqa`), providing a config file (called `params` here), and adding other args.**
Please check the config file for the number of GPUs and other resources (e.g. `num_workers` CPUs) before launching a training.

For example, to train a Slot Attention model on CLEVRTex dataset, simply run:

```
uv run python3 -m spatial_disentanglement.scripts.train --task img_based --params spatial_disentanglement/slotdiffusion/img_based/configs/sa/sa_clevrtex_params-res128.py --fp16 --cudnn
```

Other arguments include:

-   `--weight`: resume training from this weight
-   `--ddp`: use DDP multi-GPU training (needed when using `>=2` GPUs)
-   `--fp16`: enable half-precision training (highly recommended)
-   `--cudnn`: enable cudnn benchmark (highly recommended)
-   `--local_rank`/`--local-rank`: required by DDP, don't change it

During training, model checkpoints and visualizations will be saved under `./checkpoint/$PARAMS/models/`.

When producing final results (e.g. image/video visualizations), we usually save them under the same directory as the model weight used to generate them.

See the docs of each task below for more details.

### Scripts

We provide helper scripts if you're running experiments on a Slurm GPU cluster.

You can use [sbatch_run.sh](../scripts/sbatch_run.sh) to generate a Slurm job that runs a project module through `uv`:

```
GPUS=$NUM_GPU CPUS_PER_GPU=8 QOS=$QOS \
    spatial_disentanglement/scripts/sbatch_run.sh $PARTITION $JOB_NAME \
    spatial_disentanglement.scripts.train [ddp] --task img_based \
    --params spatial_disentanglement/slotdiffusion/img_based/configs/sa/sa_clevrtex_params-res128.py \
    --fp16 --cudnn
```

For example, to train a Slot Attention model on CLEVRTex dataset, we can set `--py_args...` as (see the config file for the number of GPU/CPU to use)

```
--task img_based \
    --params spatial_disentanglement/slotdiffusion/img_based/configs/sa/sa_clevrtex_params-res128.py \
    --fp16 --cudnn
```

This is equivalent to running the module directly from the repository root:

```
uv run python3 -m spatial_disentanglement.scripts.train --task img_based \
    --params spatial_disentanglement/slotdiffusion/img_based/configs/sa/sa_clevrtex_params-res128.py \
    --fp16 --cudnn
```

We also provide a script to **submit multiple runs of the same experiment with different random seeds** to slurm.
This is important because unsupervised object-centric learning is sometimes unstable due to weight initializations.
According to our experiments, Slot Attention and SAVi have the largest variance, while SLATE, STEVE and SlotDiffusion are often stable.

To use the duplicate-run script [dup_run_sbatch.sh](../scripts/dup_run_sbatch.sh), simply do:

```
GPUS=$NUM_GPU CPUS_PER_GPU=8 QOS=$QOS REPEAT=$NUM_REPEAT \
    spatial_disentanglement/scripts/dup_run_sbatch.sh $PARTITION $JOB_NAME \
    spatial_disentanglement.scripts.train $PARAMS --task img_based --fp16 --cudnn
```

The other parts are really the same as `sbatch_run.sh`.
The only difference is that we need to input the config file `$PARAMS` separately, so that the script will make several copies to it, and submit different jobs.

Again if we want to train Slot Attention on CLEVRTex dataset, with `1` GPU and `1x8=8` CPUs, duplicating `3` times, on `rtx6000` partition, and in the name of `sa_clevrtex_params-res128`, simply run:

```
GPUS=1 CPUS_PER_GPU=8 QOS=normal REPEAT=3 \
    spatial_disentanglement/scripts/dup_run_sbatch.sh rtx6000 sa_clevrtex_params-res128 \
    spatial_disentanglement.scripts.train \
    spatial_disentanglement/slotdiffusion/img_based/configs/sa/sa_clevrtex_params-res128.py \
    --task img_based --fp16 --cudnn
```

## Image Data

For unsupervised object-centric learning on images, see [img_based.md](./img_based.md).

## Video Data

For unsupervised object-centric learning on videos, see [video_based.md](./video_based.md).

## Video Prediction and VQA

For video prediction and VQA tasks on Physion dataset, see [vp_vqa.md](./vp_vqa.md).
