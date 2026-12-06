"""Train the truncated ResNet-18 driver on Apple-silicon (MPS), CUDA or CPU from garage shards.

Reuses ``DrivingNet`` and ``export_weights`` from ``pretrained_train`` so every exported
``pretrained.weights.npz`` matches the offline NumPy format in ``pretrained_policy``.

Every epoch it writes:
  <out>/latest/pretrained.weights.npz   submission-ready NumPy checkpoint (most recent epoch)
  <out>/best/pretrained.weights.npz     submission-ready NumPy checkpoint (lowest validation loss)
  <out>/torch/epoch_XX.pt               PyTorch state dict for resuming or re-exporting

Validation uses held-out blocks of consecutive rows from the *training* tracks. The manifest's
test split (Zandvoort) is never used for training or checkpoint selection; it is scored once at the end.

Usage (from the template root):
  python -m participants.mps_train --dataset DATASET_DIR --output WEIGHTS_DIR
"""

import argparse
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import types

import numpy as np


def _stub_runtime():
    """pretrained_policy imports the organizer runtime only for Action/Observation types."""
    try:
        import simulation.grand_prix.policy  # noqa: F401
    except ImportError:
        policy = types.ModuleType("simulation.grand_prix.policy")
        policy.Action = namedtuple("Action", "steering_rad target_speed_mps")
        policy.Observation = namedtuple("Observation", "frame speed_mps")
        for name in ("simulation", "simulation.grand_prix"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["simulation.grand_prix.policy"] = policy


_stub_runtime()

import torch  # noqa: E402
from torch import nn  # noqa: E402

from . import pretrained_policy as numpy_policy  # noqa: E402
from .pretrained_policy import CHECKPOINT, SPEED_SCALE, STEER_SCALE, resize_frames  # noqa: E402
from .pretrained_train import DrivingNet, export_weights  # noqa: E402

class _ContiguousGrad(torch.autograd.Function):
    """Identity whose backward makes the gradient contiguous (MPS avg_pool2d backward rejects strided grads)."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad.contiguous()


def _frozen_bn_forward(bn, x):
    """Eval-mode BatchNorm as elementwise ops; MPS NativeBatchNormBackward fails on these strides."""
    scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
    shift = bn.bias - bn.running_mean * scale
    return x * scale[None, :, None, None] + shift[None, :, None, None]


class TrainNet(DrivingNet):
    """DrivingNet with identical eval-mode math and the same state dict, made trainable on MPS.

    BatchNorm stays frozen (running statistics) during training, as in the reference recipe.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.forward = types.MethodType(_frozen_bn_forward, module)

    def forward(self, frames, speeds):
        x = (frames.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        x = self.maxpool(self.bn1(self.conv1(x)).relu())
        x = self.layer2(self.layer1(x))
        x = _ContiguousGrad.apply(nn.functional.avg_pool2d(x, 2)).permute(0, 2, 3, 1).reshape(len(x), -1)
        return self.head(torch.cat((x, speeds[:, None] / SPEED_SCALE), dim=1))


DEFAULT_SEGMENTS = (
    "map_reference", "recovery", "corner", "crash_recovery",
    "race_grid", "race_godot", "race_traffic_tyrewear",
)


STEER_ONLY_SEGMENTS = ("vision_lap", "demo_vision_lap")  # other teachers' speed profiles conflict


def segment_of(name):
    return name.split("_", 1)[1].removesuffix(".npz")


def select_rows(manifest, split, segments):
    names = set(manifest["split"][split]["shards"])
    for row in manifest["shards"]:
        if (row["path"] in names and row["segment_type"] in segments
                and row.get("renderer", manifest.get("renderer")) == "godot"):
            if Path(row["path"]).name != row["path"] or not row["path"].endswith(".npz"):
                raise ValueError(f"Invalid shard filename: {row['path']!r}")
            yield row


def load_shard(root, row):
    path = root / "shards" / row["path"]
    with np.load(path, allow_pickle=False) as shard:
        if (shard["map"].item() != row["map"] or shard["renderer"].item() != "godot"
                or shard["segment_type"].item() != row["segment_type"]):
            raise ValueError(f"Shard metadata does not match the manifest: {path.name}")
        rgb, mps, labels = shard["frames"], shard["speeds"], shard["actions"]
        if (rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8
                or mps.shape != (len(rgb),) or labels.shape != (len(rgb), 2)
                or not np.isfinite(mps).all() or not np.isfinite(labels).all()):
            raise ValueError(f"Invalid frames, speeds or actions: {path.name}")
        small = np.ascontiguousarray(resize_frames(rgb))
    targets = labels.astype(np.float32) / np.array([STEER_SCALE, SPEED_SCALE], dtype=np.float32)
    return row["path"], small, mps.astype(np.float32), targets


def load_split(root, rows, workers):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda row: load_shard(root, row), rows))


def save_cache(path, shards):
    path.parent.mkdir(parents=True, exist_ok=True)
    names, frames, speeds, targets = zip(*shards)
    np.savez_compressed(path, names=np.array(names), offsets=np.cumsum([0, *map(len, frames)]),
                        frames=np.concatenate(frames), speeds=np.concatenate(speeds),
                        targets=np.concatenate(targets))


def load_cache(path):
    with np.load(path, allow_pickle=False) as data:
        names, offsets = data["names"], data["offsets"]
        frames, speeds, targets = data["frames"], data["speeds"], data["targets"]
    return [(str(names[i]), frames[a:b], speeds[a:b], targets[a:b])
            for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:]))]


def block_split(n, block, val_fraction, rng):
    """Hold out whole blocks of consecutive rows to limit leakage between neighbouring ticks."""
    blocks = np.arange(n) // block
    count = blocks[-1] + 1
    held = rng.random(count) < val_fraction
    if count > 1 and not held.any():
        held[rng.integers(count)] = True
    return ~held[blocks], held[blocks]


def atomic_export(model, directory, speed_cap):
    tmp = directory.with_name(directory.name + ".tmp")
    export_weights(model, tmp, speed_cap)
    directory.mkdir(parents=True, exist_ok=True)
    os.replace(tmp / CHECKPOINT, directory / CHECKPOINT)
    tmp.rmdir()


@torch.no_grad()
def evaluate(model, frames, speeds, targets, device, batch_size):
    model.eval()
    loss = torch.zeros((), device=device)
    abs_err = torch.zeros(2, device=device)
    for start in range(0, len(frames), batch_size):
        # Copy each slice: on MPS (torch 2.6) an offset uint8 view gives wrong results through the model.
        image = frames[start:start + batch_size].clone()
        speed, target = speeds[start:start + batch_size].clone(), targets[start:start + batch_size].clone()
        prediction = model(image, speed)
        loss += nn.functional.smooth_l1_loss(prediction, target, beta=0.1, reduction="sum") / 2
        abs_err += (prediction - target).abs().sum(dim=0)
    n = max(len(frames), 1)
    mae = (abs_err / n).cpu().numpy() * np.array([STEER_SCALE, SPEED_SCALE])
    return float(loss) / n, {"steer_mae_rad": round(float(mae[0]), 4), "speed_mae_mps": round(float(mae[1]), 4)}


def parity_check(model, directory, frames, speeds):
    """Confirm the exported NumPy checkpoint reproduces the PyTorch model's outputs."""
    driver = numpy_policy.Driver()
    driver.load(directory)
    model = model.eval()
    worst = 0.0
    timings = []
    for i in range(min(16, len(frames))):
        frame = frames[i]
        big = np.repeat(np.repeat(frame, 240 // frame.shape[0] + 1, 0), 320 // frame.shape[1] + 1, 1)[:240, :320]
        small = torch.from_numpy(resize_frames(big[None]))
        with torch.no_grad():
            expected = model(small, torch.tensor([float(speeds[i])])).numpy()[0]
        started = perf_counter()
        actual = driver.inference.predict(big, float(speeds[i]), driver.weights)
        timings.append(perf_counter() - started)
        worst = max(worst, float(np.abs(actual - expected).max()))
    return worst, 1000 * float(np.median(timings))


def main(argv=None, on_epoch=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--cache", type=Path, help="directory with train.npz/test.npz from --write-cache")
    parser.add_argument("--write-cache", type=Path, help="preprocess the dataset into this directory and exit")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--segment", action="append", choices=(
        "vision_lap", "demo_vision_lap", *DEFAULT_SEGMENTS))
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                        else "cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--val-block", type=int, default=200)
    parser.add_argument("--speed-cap", type=float, default=3.2)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--init", type=Path, help="PyTorch state dict to start from (e.g. a stage-1 epoch)")
    parser.add_argument("--val-track", choices=("Spielberg", "Spa", "Silverstone"),
                        help="hold out this whole training track for validation instead of row blocks")
    parser.add_argument("--augment", action="store_true", help="random brightness, contrast and colour gain")
    parser.add_argument("--skip-test", action="store_true", help="do not score the manifest test split at the end")
    args = parser.parse_args(argv)
    if (args.dataset is None) == (args.cache is None):
        parser.error("pass exactly one of --dataset or --cache")
    if args.write_cache is None and args.output is None:
        parser.error("--output is required for training")

    started = perf_counter()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    segments = set(args.segment or DEFAULT_SEGMENTS)
    if args.cache:
        shards = [shard for shard in load_cache(args.cache / "train.npz") if segment_of(shard[0]) in segments]
    else:
        manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
        rows = list(select_rows(manifest, "train", segments))
        if not rows:
            raise SystemExit("No eligible Godot shards in the training split")
        shards = load_split(args.dataset, rows, args.workers)
    if args.write_cache:
        save_cache(args.write_cache / "train.npz", shards)
        del shards
        test_rows = list(select_rows(manifest, "test", segments))
        save_cache(args.write_cache / "test.npz", load_split(args.dataset, test_rows, args.workers))
        print(json.dumps({"cache": str(args.write_cache), "seconds": round(perf_counter() - started, 1)}))
        return
    shard_names = [shard[0] for shard in shards]
    train_parts, val_parts = [], []
    for name, small, mps, targets in shards:
        steer_only = segment_of(name) in STEER_ONLY_SEGMENTS
        weight = np.full(len(small), 0.0 if steer_only else 1.0, dtype=np.float32)
        if args.val_track:
            held = np.full(len(small), name.startswith(args.val_track + "_") and not steer_only)
            keep = ~held if not name.startswith(args.val_track + "_") else np.zeros(len(small), bool)
        elif steer_only:
            keep, held = np.ones(len(small), bool), np.zeros(len(small), bool)
        else:
            keep, held = block_split(len(small), args.val_block, args.val_fraction, rng)
        train_parts.append((small[keep], mps[keep], targets[keep], weight[keep]))
        val_parts.append((small[held], mps[held], targets[held]))
    del shards

    def stack(parts, to_device):
        return tuple(torch.from_numpy(np.concatenate(v)).to(to_device) for v in zip(*parts))

    frames, speeds, targets, speed_weight = stack(train_parts, device)
    val = stack(val_parts, device)
    sample_frames = np.concatenate([p[0][:2] for p in val_parts if len(p[0])])
    sample_speeds = np.concatenate([p[1][:2] for p in val_parts if len(p[0])])
    del train_parts, val_parts
    print(json.dumps({
        "device": str(device), "train_samples": len(frames), "val_samples": len(val[0]),
        "shards": shard_names, "load_seconds": round(perf_counter() - started, 1),
    }), flush=True)

    out = args.output
    (out / "torch").mkdir(parents=True, exist_ok=True)
    model = TrainNet(pretrained=args.init is None)
    if args.init is not None:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    model = model.to(device)
    best = float("inf")
    history = []
    epoch_index = 0
    for stage, epochs in enumerate((args.warmup_epochs, args.finetune_epochs), start=1):
        groups = [{"params": model.head.parameters(), "lr": 1e-3 if stage == 1 else 3e-4}]
        if stage == 2:
            groups.append({"params": model.layer2.parameters(), "lr": 5e-5})
        optimizer = torch.optim.AdamW(groups)
        for epoch in range(epochs):
            epoch_started = perf_counter()
            # BatchNorm stays in eval mode so running statistics fold cleanly into the export.
            model.requires_grad_(False).eval()
            model.head.requires_grad_(True).train()
            if stage == 2:
                model.layer2.requires_grad_(True)
            total = torch.zeros((), device=device)
            for indices in torch.randperm(len(frames), device=device).split(args.batch_size):
                image, speed, target = frames[indices], speeds[indices], targets[indices].clone()
                flip = torch.rand(len(image), device=device) < 0.5
                image = torch.where(flip[:, None, None, None], image.flip(2), image)
                target[:, 0] *= torch.where(flip, -1.0, 1.0)
                if args.augment:
                    n = len(image)
                    gain = (torch.empty(n, 1, 1, 1, device=device).uniform_(0.75, 1.25)
                            * torch.empty(n, 1, 1, 3, device=device).uniform_(0.92, 1.08))
                    bias = torch.empty(n, 1, 1, 1, device=device).uniform_(-20.0, 20.0)
                    image = (image.float() * gain + bias).clamp_(0, 255)
                errors = nn.functional.smooth_l1_loss(model(image, speed), target, beta=0.1, reduction="none")
                loss = (errors[:, 0] + errors[:, 1] * speed_weight[indices]).mean() / 2
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(indices)
            epoch_index += 1
            val_loss, val_mae = evaluate(model, *val, device, 512)
            cpu_model = DrivingNet()
            cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
            torch.save(cpu_model.state_dict(), out / "torch" / f"epoch_{epoch_index:02d}.pt")
            atomic_export(cpu_model, out / "latest", args.speed_cap)
            improved = val_loss < best
            if improved:
                best = val_loss
                atomic_export(cpu_model, out / "best", args.speed_cap)
            record = {
                "stage": stage, "epoch": epoch_index, "train_loss": round(float(total) / len(frames), 5),
                "val_loss": round(val_loss, 5), **val_mae, "best": improved,
                "epoch_seconds": round(perf_counter() - epoch_started, 1),
            }
            if epoch_index == 1:
                worst, ms = parity_check(cpu_model, out / "latest", sample_frames, sample_speeds)
                record.update(numpy_parity_max_abs=round(worst, 6), numpy_inference_ms=round(ms, 2))
                if worst > 1e-3:
                    raise SystemExit(f"NumPy export does not match PyTorch (max abs diff {worst})")
            history.append(record)
            (out / "history.json").write_text(json.dumps(history, indent=1))
            print(json.dumps(record), flush=True)
            if on_epoch is not None:
                on_epoch()

    # One-time held-out score on the manifest's test split (never used for selection).
    del frames, speeds, targets, speed_weight, val
    if args.skip_test:
        return
    if args.cache:
        test = [t for t in load_cache(args.cache / "test.npz") if segment_of(t[0]) in DEFAULT_SEGMENTS]
    else:
        test = load_split(args.dataset, list(select_rows(manifest, "test", set(DEFAULT_SEGMENTS))), args.workers)
    test_tensors = tuple(torch.from_numpy(np.concatenate(v)).to(device) for v in zip(*[t[1:] for t in test]))
    results = {}
    for label in ("best", "latest"):
        best_epoch = min(history, key=lambda r: r["val_loss"])["epoch"] if label == "best" else epoch_index
        state = torch.load(out / "torch" / f"epoch_{best_epoch:02d}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        loss, mae = evaluate(model, *test_tensors, device, 512)
        results[label] = {"epoch": best_epoch, "test_loss": round(loss, 5), **mae}
    summary = {"test_split": [t[0] for t in test], "test_samples": len(test_tensors[0]),
               "results": results, "total_seconds": round(perf_counter() - started, 1)}
    (out / "test_results.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    if on_epoch is not None:
        on_epoch()


if __name__ == "__main__":
    main()
