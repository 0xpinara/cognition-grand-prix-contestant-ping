# Cognition Grand Prix driving dataset

The event training corpus includes reference laps, mistake recovery, and
race traffic with tyre wear. The expanded release adds starting grids,
side-by-side and overtaking examples, and a circuit-level evaluation split.
See the downloaded manifest for the exact tracks, shards, and renderer.

## Download and verify

Open the [Grand Prix team garage](https://cognition-grand-prix.vercel.app/garage).
Sign in with your invited email and create or join your team. When the
download is enabled, select **Download dataset**. No Hugging Face account
or token is needed. If the download is unavailable, [generate Godot training
data locally](TRAINING.md#train-for-grand-prix-v1).

Verify the ZIP's SHA-256 against the value shown in the garage before extracting:

```sh
ZIP="$HOME/Downloads/grand-prix-driving-dataset-expanded.zip"
sha256sum "$ZIP"
unzip "$ZIP" -d "$HOME/gp-dataset"
```

Verify the downloaded archives before training (Python 3.11+):

```sh
export DATASET="$HOME/gp-dataset"
python - "$DATASET" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = json.loads((root / "manifest.json").read_text())["shards"]
if not rows or len({row["path"] for row in rows}) != len(rows):
    raise SystemExit("Expected distinct shards in the downloaded manifest")
for row in rows:
    with (root / "shards" / row["path"]).open("rb") as shard:
        if file_digest(shard, "sha256").hexdigest() != row["sha256"]:
            raise SystemExit(f"SHA-256 mismatch: {row['path']}")
print(f"Verified {len(rows)} shard SHA-256 hashes")
PY
```

Each shard is a NumPy archive readable with `numpy.load(path, allow_pickle=False)`.
The main arrays are `frames` (uint8 RGB, N×H×W×3), `speeds` (m/s) and
`actions` (steering radians, target speed m/s). Legacy NumPy shards use
120×160 images; locally generated Godot shards use 240×320. The traffic
shards include `tyre_wear`, `has_traffic`, and `opponents_ahead`; overtaking
shards also label `side_by_side`, `overtaking`, and `gap_ahead_m`. These
labels are not the live four-slot radar. Prefer Godot data for race-camera
training. Keep the dataset and credentials out of submissions.

For motion training, pair frames only within a real rollout, in the same shard
and episode (`episode_ids`), with consecutive control ticks (`ticks`). Do not
pair independent pose samples or stride-sampled rows that skip a control tick.
New public-practice captures also mark each JSON record with
`has_previous_frame`. Process chunks in order for one car: when that flag is
true, use the frame at the preceding tick, which may be in the previous chunk.
When false, handle the sample like the first observation of a run.
