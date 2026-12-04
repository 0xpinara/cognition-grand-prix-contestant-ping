# Cognition Grand Prix contestant starter

Train a small driver on camera images and speed, then submit an exact private source revision plus an exact weights revision. This lightweight repository is the only tree contestants need to copy; it intentionally omits the organizer deck, research notes, portal, media and race operations artifacts.

## Start here

Use Python 3.10 or newer from this repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m participants.selftest
```

The smoke test trains, saves, reloads and drives a checkpoint from scratch. A successful run prints JSON with `"valid": true` and `"reason": "completed"`. It does not use a cloud account or download a model.

For Spielberg and Austin, [build your own model or training pipeline](TRAINING.md) with the [pinned private driving dataset](driving-dataset-card.md#download-and-verify) or generate data with your own teacher. Use the [Rookie baseline](ROOKIE.md) as a baseline to beat; fine-tuning it or post-training the learned pixel starter are optional on-ramps. The toy checkpoint below only runs the lightweight starter track.

Train a checkpoint you can upload to your weights repository:

```sh
python -m participants.train --output toy.weights.json
```

## Submission shape

- This source repository's default official entry point is `driver:drive`.
- `driver.py` delegates to `participants.worker_policy.Driver`, which loads a single `rookie.weights.npz`, `track.weights.npz`, or `toy.weights.json` from the staged weights directory supplied by the official runner.
- Create a separate private Hugging Face model repository for weights and upload the checkpoint there. Do not commit trained weights or secrets to this source repository.
- Submit full 40-character commit SHAs for both repositories before the round cutoff.

Read the [practice rules](RULES.md), the [practice guide](PRACTICE.md), and the [policy contract and submission checklist](SUBMISSION.md) before replacing the starter model.
If you started from a plain export, follow the [local Git pin and intake rehearsal](SUBMISSION.md#local-intake-rehearsal) before publishing anything.

## What to change

| File | What to change |
| --- | --- |
| [`participants/model.py`](participants/model.py) | Replace the learned model and its factory without changing the practice entry points. |
| [`participants/cpu_safe_loading_example.py`](participants/cpu_safe_loading_example.py) | Reference judged-worker pattern for loading staged weights onto CPU without startup downloads. |
| [`participants/train.py`](participants/train.py) | Replace the training routine; the starter fits a small model to steering demonstrations from the toy simulator. |
| [`participants/config.py`](participants/config.py) | Provisional camera, speed, timestep and lap limit. |
| [`participants/sim_adapter.py`](participants/sim_adapter.py) | Offline simulator boundary: reset, observation and step. The toy teacher is used only during training. |
