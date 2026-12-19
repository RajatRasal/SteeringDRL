# Install and run with uv

Run commands from the repository root. The root `pyproject.toml` contains the shared dependencies for both research codebases.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and sync the project environment:

```bash
uv sync
```

To train SlotDiffusion, use the module entry point and pass the config path from the repository root:

```bash
uv run python3 -m spatial_disentanglement.scripts.train \
    --task img_based \
    --params spatial_disentanglement/slotdiffusion/img_based/configs/sa/sa_clevrtex_params-res128.py \
    --fp16 --cudnn
```

To evaluate a trained image model, run its evaluation module the same way:

```bash
uv run python3 -m spatial_disentanglement.slotdiffusion.img_based.test_seg \
    --params spatial_disentanglement/slotdiffusion/img_based/configs/sa/sa_clevrtex_params-res128.py \
    --weight checkpoint/sa_clevrtex_params-res128/models/model_125000.pth \
    --bs 64
```

The config files expect dataset files and checkpoints at the paths documented in the experiment guides. Prepare those before launching training or evaluation. We use [wandb](https://wandb.ai/) for logging; run `wandb login` if you want to log in to your account.
