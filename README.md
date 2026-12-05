# Cognition Grand Prix contestant starter

Train a starter driver on onboard video, speed, car state and opponent radar, then submit an exact private source revision plus an exact weights revision. This lightweight repository is the only tree contestants need to copy; it intentionally omits the simulator, track assets and race operations artifacts.

## Start here

Use Python 3.10 or newer from this repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m participants.selftest
```

The smoke test trains, saves, reloads and drives a checkpoint from scratch. A successful run prints JSON with `"valid": true` and `"reason": "completed"`. It does not use a cloud account or download a model.

With the scoring checkout on `PYTHONPATH` as in [training](TRAINING.md#train-for-grand-prix-v1), run `"$PY" -m unittest` from this starter to test the Grand Prix observation and checkpoint path.

For the public circuits, [train the Grand Prix starter](TRAINING.md#train-for-grand-prix-v1) on your allocated GPU using the same 320×240 Godot onboard view as the competition. You can generate examples locally without the [team garage dataset](driving-dataset-card.md#download-and-verify). The toy checkpoint below only runs the lightweight starter track.

To start with ImageNet weights instead, [fine-tune the pretrained vision starter](TRAINING.md#fine-tune-a-pretrained-vision-encoder). It learns steering and target speed on your GPU, then exports a standalone NumPy checkpoint for the offline CPU worker.

Train a checkpoint you can upload to your weights repository:

```sh
python -m participants.train --output toy.weights.json
```

## Submission shape

- This source repository's default official entry point is `driver:drive`.
- `driver.py` delegates to `participants.worker_policy.Driver`, which loads a single `grand-prix.weights.npz`, `rookie.weights.npz`, `track.weights.npz`, or `toy.weights.json` from the staged weights directory supplied by the official runner.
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
