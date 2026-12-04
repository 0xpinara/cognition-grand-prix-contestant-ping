# Build your own driver for the public circuits

The main path is to train a model you design on data you choose. Start with
the [pinned private driving dataset](driving-dataset-card.md#download-and-verify),
or write your own teacher and collect student recovery data. Compare against
the [Rookie baseline](ROOKIE.md) on fresh seeds. Fine-tuning and pixel
post-training are optional on-ramps.

Run these commands from the full Grand Prix scoring checkout after following
its `SETUP.md`. The exported starter does not include the scoring simulator.

```sh
PY="$PWD/simulation/f1tenth_gym/.venv/bin/python"
OUT="$HOME/gp-training"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

### Train from the downloaded dataset

Set `DATASET` as in the [dataset card](driving-dataset-card.md#download-and-verify).
This fits the Rookie architecture **from scratch**, without loading any base
checkpoint or simulator maps. It learns from the vision, map-reference and
recovery shards.

```sh
"$PY" -m participants.driving_dataset train --dataset-dir "$DATASET" \
  --output "$OUT/dataset-scratch/weights/rookie.weights.npz"
```

### Select maps for simulation

Spielberg, Spa, Silverstone and Zandvoort are bundled with the scoring
checkout; no map download is needed for event practice. The measured starter
recipes below are historical benchmarks that include Austin and Monza. To
reproduce them, use the archived maps in the full scoring checkout:

```bash
MAPS="$PWD/simulation/tracks/archive"
```

Use the explicit `--map-dir "$MAPS"` for those benchmarks.

### Generate fresh demos and train from scratch

```sh
"$PY" -m participants.starter_training train vision-scratch --map-dir "$MAPS" --output "$OUT/vision-scratch"
```

The command records the camera-only planner from [a07e9e2](https://github.com/Zakee47/cognition-grand-prix/blob/a07e9e2df1a50ad16980d98f44c114ed95bfc6c9/participants/cv_planner.py) driving a simulated lap per circuit and labeling extra perturbed poses for recovery. A fresh quadratic student learns steering and target speed from RGB road geometry and measured speed. It uses the shared road detector at inference, not the teacher's planner or a map. To use just the data in your own trainer, export one archive with `"$PY" -m participants.rookie demos --vision --map Spielberg --map-dir "$MAPS" --seed 10 --output /path/to/Spielberg.npz`; repeat for Austin. Each archive pairs the observed frame and speed with that tick's teacher action.

Load the archive with `numpy.load(path, allow_pickle=False)`: `frames` contains RGB images (`N × 120 × 160 × 3`, uint8), `speeds` is measured m/s, and `actions` contains steering in radians and target speed in m/s, in that order. Keep evaluation seeds separate from training seeds; for generalization, hold out whole circuits rather than nearby frames from the same lap.

**Optional on-ramps:** choose one of these if you want to start from an existing simulator checkpoint instead.

```sh
"$PY" -m participants.starter_training train rookie-finetune --map-dir "$MAPS" --output "$OUT/rookie-finetune"
"$PY" -m participants.starter_training train pixel-posttrain --map-dir "$MAPS" --output "$OUT/pixel-posttrain"
```

- **Fine-tune the Rookie checkpoint.** The command rebuilds the [Rookie base](ROOKIE.md) as `$OUT/rookie-finetune/rookie.weights.npz`, then fits new weights on fresh map-teacher samples while keeping the base feature normalization and penalizing changes from the base coefficients. To reuse a compatible checkpoint, add `--base /path/to/rookie.weights.npz`. To fine-tune on your own version-1 demo archives, run `"$PY" -m participants.rookie train --resume BASE --demos DEMOS --output WEIGHTS` (repeat `--demos` as needed).
- **Post-train the scoring pixel starter.** The command first runs the existing pooled-RGB neural-network trainer on Spielberg and Monza. The second stage keeps that checkpoint's normalization and initializes from its weights; a fresh optimizer learns from map-teacher recovery and lap examples on Spielberg and Austin. That stage scales teacher speed labels to 68% and clips them to 1.0–3.35 m/s before fitting, to give the RGB-only network more room to recover. Add `--base /path/to/track.weights.npz` to start with your own learned pixel model and skip the Monza requirement. The toy JSON checkpoint is not compatible.

For pinned pixel post-training, set `PIXEL_BASE` to a compatible
`track.weights.npz`, such as the base at `$OUT/pixel-posttrain/track.weights.npz`
produced by the generated-demo command above. Supply both the base and the
downloaded shards to skip all map simulation during training:

```sh
"$PY" -m participants.starter_training train pixel-posttrain \
  --base "$PIXEL_BASE" --output "$OUT/pixel-pinned" \
  --demos "$DATASET/shards/Spielberg_map_reference.npz" \
  --demos "$DATASET/shards/Austin_map_reference.npz"
```

Repeat `--demos` once per version-1 archive. Without `--base`, supplying
`--demos` still skips post-training demo generation, but rebuilding the base
needs `--map-dir`.

### Package a custom policy

For example, keep the classical camera planner for steering and fit a speed
cap from the teacher actions in a downloaded vision shard. Set `DATASET` as
above and `WEIGHTS` to a separate, empty staging directory:

```sh
WEIGHTS="$HOME/gp-custom-weights"
mkdir -p "$WEIGHTS"
"$PY" - "$DATASET" "$WEIGHTS" <<'PY'
from pathlib import Path
import sys
import numpy as np

dataset, weights = map(Path, sys.argv[1:])
with np.load(dataset / "shards/Spielberg_vision_lap.npz", allow_pickle=False) as shard:
    speed_labels = shard["actions"][~shard["is_recovery"], 1]
    np.savez(weights / "pace.weights.npz", speed_cap=np.quantile(speed_labels, 0.75))
PY
```

Replace `driver.py` **in your exported starter** with the driver below.
It loads only the custom checkpoint from `weights_dir`; don't route it
through the starter's generic loader, which recognizes different filenames.

```python
import numpy as np
from participants.cv_planner import Driver as Planner
from simulation.grand_prix.policy import Action


class Driver:
    def load(self, weights_dir):
        if weights_dir is None:
            raise FileNotFoundError("Stage pace.weights.npz in the weights directory")
        with np.load(weights_dir / "pace.weights.npz", allow_pickle=False) as checkpoint:
            self.speed_cap = float(checkpoint["speed_cap"])
        self.planner = Planner()

    def drive(self, observation):
        action = self.planner.drive(observation)
        return Action(action.steering_rad, min(action.target_speed_mps, self.speed_cap))


drive = Driver
```

Pass that source and weights directory to the [offline worker check](SUBMISSION.md#offline-worker-check)
and [Spielberg practice](PRACTICE.md#public-spielberg-practice). Keep the
training dataset out of both submission trees.

Each training command creates a new output directory with `training.json` and a staged checkpoint in `weights/`. Use a clean source checkout and a fresh evaluator output directory. Set `PATH_KIND` to the path you trained:

```sh
PATH_KIND=vision-scratch
"$PY" -m participants.starter_training evaluate "$PATH_KIND" --map-dir "$MAPS" \
  --weights-dir "$OUT/$PATH_KIND/weights" --commit "$(git rev-parse HEAD)" \
  --jobs 2 --output "$OUT/$PATH_KIND-evaluation"
```

The evaluator runs both tracks in the official phase using the normal worker ABI, **trusted-local only**, with a 400-second simulated cutoff. The default ten seeds (400–409) change camera texture and simulator seed, not starting pose. A target requires two valid, collision-free laps in at least 8/10 sessions on each track, plus a median best lap at or below that path's target. The command records the exact source commit and checkpoint SHA-256 and exits nonzero if either track misses. Use fresh seeds for a team qualification; these are public training-track results, not held-out-track or race results.

## Local CPU benchmarks

| Path | Measured median best lap · Spielberg / Austin | Practice target · Spielberg / Austin | Clean sessions · Spielberg / Austin | Final fit / full build |
| --- | --- | --- | --- | --- |
| From scratch on vision demos | 75.700 / 100.605 s | **83 / 110 s** | 10/10 / 10/10 | 22.82 / 188.95 s |
| Rookie fine-tune (optional) | 72.910 / 96.755 s | **80 / 105 s** | 10/10 / 10/10 | 49.70 / 290.18 s |
| Pixel post-training (optional) | 97.965 / 129.395 s | **108 / 142 s** | 10/10 / 10/10 | 19.05 / 752.43 s |

These checkpoints ran against the clean worker source at `410f2775decd30059b1796c4b62226f2d1edaeb4`. The full build times include demo export and any base rebuild, but not evaluation, and were measured with other CPU jobs running. Targets have about 8–11% headroom over the medians and apply to the starter paths, not to Pro/Elite promotion. Use the [original Rookie checkpoint's 73.04 / 96.69 s](ROOKIE.md) medians as the baseline to beat, not as a claim that an on-ramp must improve on both tracks.

Before submission, rerun evaluation with `--policy-cwd /path/to/contestant/source` and that checkout's commit. This uses its `driver:drive` by default, or the exact custom entry specified with `--entry-point`, without importing policy modules from the organizer checkout. When you supply a contestant checkout or a custom entry point, evaluation hashes the entire staged weights tree and the driver chooses which files to load. The template's `driver:drive` supports all three paths without edits. Stage only your driver's required files; do not commit or upload demonstration archives as submission weights. See [SUBMISSION.md](SUBMISSION.md) for version pinning.
