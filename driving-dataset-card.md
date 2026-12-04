# Cognition Grand Prix driving dataset

The historical training corpus contains 26,885 onboard camera frames from
Spielberg, Austin and Monza (15 NumPy shards, 260.1 MiB compressed). It includes
laps from reference drivers, mistake recovery, and race traffic with tyre wear.
This pin is distinct from the four-circuit event release; use the revision
provided by the organizer for that release.

## Download and verify

Use the private
[Hugging Face dataset at revision `8996fcd2b5c9b4fac697d051c83042d97886a652`](https://huggingface.co/datasets/Zakee47/cognition-grand-prix-driving-dataset/tree/8996fcd2b5c9b4fac697d051c83042d97886a652).
Sign in with approved read access. Download `manifest.json` and all 15 files
in `shards/` to `$HOME/gp-dataset`, or use the Hugging Face CLI with a
fine-grained read token supplied privately as `HF_TOKEN`:

```sh
hf download Zakee47/cognition-grand-prix-driving-dataset \
  --repo-type dataset --revision 8996fcd2b5c9b4fac697d051c83042d97886a652 \
  --local-dir "$HOME/gp-dataset"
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
if len(rows) != 15 or len({row["path"] for row in rows}) != 15:
    raise SystemExit("Expected 15 distinct shards in the pinned manifest")
for row in rows:
    with (root / "shards" / row["path"]).open("rb") as shard:
        if file_digest(shard, "sha256").hexdigest() != row["sha256"]:
            raise SystemExit(f"SHA-256 mismatch: {row['path']}")
print(f"Verified {len(rows)} shard SHA-256 hashes")
PY
```

Each shard is a NumPy archive readable with `numpy.load(path, allow_pickle=False)`.
The main arrays are `frames` (RGB, N×120×160×3), `speeds` (m/s) and `actions`
(steering radians, target speed m/s). See [training](TRAINING.md) for loading
and fitting a model. Keep the dataset and credentials out of submissions.
