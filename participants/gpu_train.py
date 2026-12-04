"""Generate Godot training examples and fit/post-train a Grand Prix policy on CUDA."""

import argparse
import json
from pathlib import Path

import numpy as np

from .gpu_policy import CHECKPOINT, CONVS, FLAT, IMAGE_SHAPE, NUM_CONTEXT, STRIDES, context, load_weights, pool_frame


def generate(output, tracks, map_dir, first_seed, shards, samples, *, camera_factory=None):
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import TimeTrialConfig, load_track_assets, make_camera

    from .driving_dataset import (
        PINNED_DATASET_TRACKS, PUBLIC_TRAINING_TRACKS, _fast_map_teacher_action, validate_public_tracks,
    )

    allowed = PUBLIC_TRAINING_TRACKS
    if map_dir is not None:
        allowed = tuple(dict.fromkeys(allowed + PINNED_DATASET_TRACKS))
    tracks = validate_public_tracks(tracks, allowed_tracks=allowed)
    output.mkdir(parents=True)
    manifest = []
    for track in tracks:
        assets = load_track_assets(track, map_dir)
        geometry = TrackGeometry(*assets.centerline_widths.T)
        for seed in range(first_seed, first_seed + shards):
            cfg = TimeTrialConfig.grand_prix(map_name=track, seed=seed)
            rng = np.random.default_rng(seed)
            frames = np.empty((samples, *IMAGE_SHAPE), dtype=np.uint8)
            features = np.empty((samples, NUM_CONTEXT), dtype=np.float32)
            labels = np.empty((samples, 3), dtype=np.float32)
            with (camera_factory or make_camera)(assets.centerline_widths, cfg) as camera:
                for i in range(samples):
                    s = rng.uniform(0, geometry.length_m)
                    right, left = geometry.width_at(s)
                    x, y, heading = geometry.point_at(s, rng.uniform(-0.60 * right, 0.60 * left))
                    yaw = heading + rng.uniform(-0.30, 0.30)
                    speed = rng.uniform(0, 7.0)
                    steer, target = _fast_map_teacher_action(geometry, x, y, yaw, speed, max_speed=7.4)
                    frames[i] = pool_frame(camera.render(x, y, yaw))
                    features[i] = context(speed)
                    labels[i] = steer / 0.4, target / 8, 0
            path = output / f"{track}-{seed}.npz"
            np.savez(path, frames=frames, features=features, labels=labels)
            manifest.append({"path": path.name, "map": track, "map_sha256": assets.digest_sha256,
                             "seed": seed, "samples": samples})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_examples(path):
    with np.load(path, allow_pickle=False) as shard:
        if "features" in shard:
            return shard["frames"], shard["features"], shard["labels"]
        records = [json.loads(row) for row in shard["records"]]
        indices = [i for i, row in enumerate(records) if row["action"] is not None]
        frames, features, labels = [], [], []
        images = shard["frames"]
        for i in indices:
            row = records[i]
            action = row["action"]
            frames.append(pool_frame(images[i]))
            features.append(context(row["speed_mps"], row["tyre_wear"], row["situation"]))
            labels.append((action["steering_rad"] / 0.4, action["target_speed_mps"] / 8, action["pit_request"]))
        return np.asarray(frames), np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def make_model():
    import torch
    from torch import nn

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            for i, ((c_out, c_in, kernel, _), stride) in enumerate(zip(CONVS, STRIDES)):
                setattr(self, f"conv{i}", nn.Conv2d(c_in, c_out, kernel, stride))
            self.fc = nn.Linear(FLAT + NUM_CONTEXT, 128)
            self.output = nn.Linear(128, 3)

        def forward(self, image, features):
            for i in range(len(CONVS)):
                image = getattr(self, f"conv{i}")(image).relu()
            return self.output(self.fc(torch.cat((image.flatten(1), features), dim=1)).relu())

    return Policy()


def fit(shards, output, *, epochs, batch_size, seed, initial=None, device="cuda"):
    import torch
    from torch.nn import functional as F

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training; --device cpu is for a smoke test only")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = make_model()
    if initial:
        model.load_state_dict({key: torch.from_numpy(w) for key, w in load_weights(initial).items()})
    if output.exists():
        raise FileExistsError(output)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4 if initial else 1e-3)
    positive_weight = torch.tensor(20.0, device=device)
    for epoch in range(epochs):
        total = count = 0
        for index in rng.permutation(len(shards)):
            frames, features, labels = load_examples(shards[index])
            order = rng.permutation(len(frames))
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                image = torch.from_numpy(frames[idx]).to(device).permute(0, 3, 1, 2).float() / 255
                state = torch.from_numpy(features[idx]).to(device)
                target = torch.from_numpy(labels[idx]).to(device)
                optimizer.zero_grad()
                prediction = model(image, state)
                loss = F.smooth_l1_loss(prediction[:, :2], target[:, :2])
                loss += F.binary_cross_entropy_with_logits(prediction[:, 2], target[:, 2], pos_weight=positive_weight)
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(idx)
                count += len(idx)
        if not count:
            raise ValueError("no valid training observations")
        print(f"epoch={epoch + 1} examples={count} loss={total / count:.6f}", flush=True)
    output.mkdir(parents=True)
    np.savez(output / CHECKPOINT, version=1,
             **{key: value.detach().cpu().numpy() for key, value in model.state_dict().items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--track", action="append", required=True)
    gen.add_argument("--map-dir")
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--seed", type=int, default=2000)
    gen.add_argument("--shards-per-track", type=int, default=32)
    gen.add_argument("--samples-per-shard", type=int, default=4096)
    train = sub.add_parser("fit")
    train.add_argument("--data", type=Path, action="append", required=True, help="NPZ file or shard directory")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--init", type=Path, help="previous Grand Prix checkpoint for post-training")
    train.add_argument("--seed", type=int, default=2026)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.command == "generate":
        if args.seed < 0 or min(args.shards_per_track, args.samples_per_shard) < 1:
            parser.error("positive shard/sample counts and a nonnegative seed are required")
        generate(args.output, args.track, args.map_dir, args.seed, args.shards_per_track, args.samples_per_shard)
    else:
        shards = [p for path in args.data for p in (sorted(path.glob("*.npz")) if path.is_dir() else [path])]
        if not shards or args.seed < 0 or min(args.epochs, args.batch_size) < 1:
            parser.error("provide data, positive epoch/batch counts and a nonnegative seed")
        fit(shards, args.output, epochs=args.epochs, batch_size=args.batch_size,
            seed=args.seed, initial=args.init, device=args.device)


if __name__ == "__main__":
    main()
