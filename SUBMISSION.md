# Prepare a driver for submission

The judged policy worker is CPU-only and offline. It starts with a fixed minimal environment, without organizer or team configuration variables and without secrets. Your driver must work from the pinned source tree and the staged weights tree alone; it cannot download model files, read credentials or depend on environment variables at startup.

## Official worker ABI v1

The organizer chooses a Python entry point in the form `module:attribute`; this starter's default is `driver:drive`. At worker startup the official runner imports that attribute. If the object is a class it is instantiated with no arguments. If it exposes `load(weights_dir)`, that method is called once with the local staged weights directory (or `None` when no weights were supplied). Each control tick then calls `drive(observation)` — or calls the attribute directly if it is a function — and requires an instance of `simulation.grand_prix.policy.Action`.

- `observation.frame` is a NumPy `uint8` RGB array, normally `(240, 320, 3)` from the Godot onboard camera. Legacy tools and preflight may use other dimensions.
- `observation.previous_frame` is the same driver's RGB image from the preceding control tick, with the same shape and dtype. It is `None` on the first tick, after a gap in observations, or in tools without frame history. Existing drivers and checkpoints can keep using `frame` unchanged.
- `observation.speed_mps` is instantaneous speed in meters per second.
- `observation.tick` is the zero-based control tick. The `observation.phase` is `race` for wheel-to-wheel events, and `practice`, `preflight`, or `official` for standalone runs.
- `observation.opponents` contains four nearest-car readings with relative offsets, gap, closing speeds, heading, and physics chassis dimensions. Use each slot's `valid` mask; solo runs have four zero-filled slots. See the [opponent radar schema](https://github.com/Zakee47/cognition-grand-prix/blob/main/participants/SUBMISSION.md#opponent-radar).
- `observation.car_state` may be absent. When present, it contains `damage_fraction`, `tyre_wear` (both 0–1), `tyre_compound` (`"soft"`, `"medium"`, or `"hard"`), and cumulative `track_limit_strikes`. The optional `observation.situation` holds timing, circuit tyre degradation (`track_degradation`, `track_abrasion`), `tyre_compound`, `tyre_age_laps`, `compounds_used`, `two_compound_satisfied`, and pit-strategy signals.
- `Action.steering_rad` must be finite and `Action.target_speed_mps` must be finite and nonnegative.
- In Level 3 (Elite) wheel-to-wheel races (10 laps by default, pit window laps 2–9), three dry tyre compounds are available per circuit: `"soft"` (highest peak grip, fastest wear, earliest cliff), `"medium"` (balanced), and `"hard"` (lowest peak grip, slowest wear, highest cliff resistance). Each circuit has realistic track-specific tyre degradation.
- Optionally implement `choose_starting_tyre(race_info) -> str` on your policy object to pick the starting compound (`"soft"`, `"medium"`, or `"hard"`) from `track_length_m`, `total_laps`, `track_degradation`, `track_abrasion`, and `compounds` (defaults to `"medium"` if omitted). See [`participants/tyre_strategy.py`](participants/tyre_strategy.py).
- `observation.tyre_wear` runs from `0.0` (fresh) to `1.0` (fully worn); it is `None` outside Level 3 races. Return `Action(steering_rad, target_speed_mps, pit_request=True, pit_compound="hard")` (or `"soft"` / `"medium"`) to queue a pit stop and choose the next compound at the next eligible pass of the pit approach. Mandatory pit races enforce the F1 two-compound rule (at least two different dry compounds used during the race); 1-stop and 2-stop strategies are both permitted. Two- and three-argument `Action` values remain backward compatible.
- Optional `load` failures and missing Python packages fail the run. The error should name the missing package or staged file clearly.

Shared local races use a **50 ms wall-clock action deadline** by default. It
covers the request/reply round trip, not just model inference. Load and warm
up the model before the first action where possible, and check latency with
opponents visible and all cars active. Passing solo practice does not
establish race deadline headroom. A local worker timeout closes its process;
a subsequent worker-not-ready error is not evidence of a second slow action.

The official Python worker decodes the JSON-lines request for you. It carries `shape` and base64-encoded current RGB bytes in `frame`, with `opponents` and optional `car_state`, `situation`, and `tyre_wear`. `has_previous_frame: true` tells the worker to reuse the preceding current frame from the same contiguous tick stream; a second image is not sent on the wire.

The included [`participants/worker_policy.py`](participants/worker_policy.py) loads a single `grand-prix.weights.npz`, `rookie.weights.npz`, `track.weights.npz`, or `toy.weights.json` from the supplied local directory. The Grand Prix policy uses NumPy at inference; PyTorch is only needed to fit weights.

## CPU-safe weight loading

Use [`participants/cpu_safe_loading_example.py`](participants/cpu_safe_loading_example.py) as the reference pattern for PyTorch-style checkpoints. The important properties are:

1. read only files already inside `weights_dir`;
2. call `torch.load(..., map_location=torch.device("cpu"), weights_only=True)`;
3. move the model with `.to(torch.device("cpu"))` and use CPU tensors for inference;
4. do not use `torch.hub`, Hugging Face hub download helpers, URLs or network-backed `from_pretrained` calls during worker startup;
5. if a framework supports local loading, pass its explicit local-only option (for example `local_files_only=True`) and point it at a directory inside the pinned weights tree.

Package every required weight or tokenizer file in the pinned weights repository. A missing file should raise a clear `FileNotFoundError` before inference starts.

## Before submitting

1. Record the source revision, dependency versions, training command/seed and checkpoint artifact needed to reproduce your run.
2. Reload the checkpoint from local staged files and complete a local lap with [the practice instructions](PRACTICE.md).
3. Confirm that the exact entry point starts without organizer environment variables, GPU visibility or network access. A successful local practice lap is not official validation.

### Offline worker check

From the full scoring checkout, use the `PY`, `STARTER` and `WEIGHTS` paths in
[public Spielberg practice](PRACTICE.md#public-spielberg-practice). On Linux with
unprivileged user/network namespaces enabled, run:

```sh
env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$HOME" CUDA_VISIBLE_DEVICES= \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 unshare -Urn \
  "$PY" -m participants.check_submission --source "$STARTER" --weights "$WEIGHTS" \
  --entry-point driver:drive
```

This checks worker startup from your source tree, staged weights and two
synthetic preflight actions without external network access. If `unshare` is unavailable or denied, use a
Linux environment that supports it; running without it is not an offline check.
This is only for your own trusted code: the namespace is not a filesystem
sandbox, and the check does not score driving or verify provider access.

### Local intake rehearsal

A plain starter export has no Git history. Commit the source files in the
starter's own local Git repository before recording a pin; do not add weights
or credentials to it. If you already cloned the starter as a Git repo, skip
initializing it and commit just your reviewed changes. The following is for a
fresh, unchanged export, with your Git author identity already configured:

```sh
git -C "$STARTER" init
git -C "$STARTER" add .gitignore README.md PRACTICE.md ROOKIE.md RULES.md SUBMISSION.md TRAINING.md \
  driver.py driving-dataset-card.md 'participants/*.py' requirements.txt test_grand_prix.py
git -C "$STARTER" commit -m "Pin starter policy for local rehearsal"
git -C "$STARTER" rev-parse HEAD
```

To check the committed tree rather than live edits, export that exact revision
to a fresh temporary directory, set `STARTER` to it, and rerun the offline
worker check with the same external weights directory:

```sh
PINNED="$(mktemp -d)"
git -C "$STARTER" archive HEAD | tar -xf - -C "$PINNED"
STARTER="$PINNED"
```

This does not push or publish anything. It checks local artifact startup, not
portal receipt handling. The [organizer's offline bridge rehearsal](https://github.com/Zakee47/cognition-grand-prix/blob/devin/grand-prix-race-and-time-trial/docs/official-compute.md#offline-portal-filesystem-bridge)
exercises the intake queue with exact fixture pins.
