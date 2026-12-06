"""Train the ResNet-18 driver on a Modal H100 (A100 fallback) from a preprocessed cache.

One-time setup (cache built locally with `python -m participants.mps_train --dataset ... --write-cache DIR`):
  modal volume create gp-train
  modal volume put gp-train DIR /cache

Run (ephemeral app: the GPU container stops when training returns or the timeout hits):
  modal run modal_train.py --run-name h100-baseline

Checkpoints are committed to the volume after every epoch:
  modal volume get gp-train /runs/h100-baseline LOCAL_DIR
"""

import os

import modal

app = modal.App("gp-resnet18-train")
volume = modal.Volume.from_name("gp-train", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", "numpy>=1.26,<3")
    .run_commands(
        'python -c "from torchvision.models import resnet18, ResNet18_Weights; '
        'resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)"'
    )
    .add_local_python_source("participants")
)


# The timeout is a hard spending cap: at most 20 GPU-minutes per run.
# H100 requires a payment method on the Modal workspace; set GP_GPU=H100 once one is added.
@app.function(image=image, gpu=os.environ.get("GP_GPU", "A100-80GB"), volumes={"/vol": volume},
              timeout=20 * 60, cpu=4, memory=16384)
def train(run_name: str, extra_args: list[str]):
    import torch

    from participants.mps_train import main

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    main(["--cache", "/vol/cache", "--output", f"/vol/runs/{run_name}", "--device", "cuda", *extra_args],
         on_epoch=volume.commit)
    volume.commit()


@app.local_entrypoint()
def run(run_name: str = "h100-baseline", finetune_epochs: int = 20):
    train.remote(run_name, ["--finetune-epochs", str(finetune_epochs)])
