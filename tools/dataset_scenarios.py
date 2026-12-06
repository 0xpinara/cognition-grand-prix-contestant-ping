"""Difficult-scenario inspection of the official Godot dataset (TRAIN split only).

Usage: python tools/dataset_scenarios.py DATASET WEIGHTS_DIR [--out report.json] [--per-group 800]

Slices Spielberg / Spa / Silverstone Godot shards (the held-out Zandvoort split is never read)
into scenario groups and reports, per group: frames available and sampled, road-detection rate
(= 1 - crawl-fallback rate of the deployed driver), share of frames whose traced road ends
before 5 m, median traced visible distance, the deployed rookie model's steering MAE /
wrong-turn rate / speed MAE against the labels, and the label target-speed distribution.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from participants.cv_planner import _centerline  # noqa: E402
from participants.rookie_policy import CHECKPOINT_NAME, Policy, _AHEAD, _NEAR  # noqa: E402

GROUP_ORDER = (
    "straight_reference", "tight_corners", "race_starts", "traffic", "worn_tyres_ge_0.6",
    "worn_tyres_0.3_0.6", "worn_tyres_lt_0.3", "recovery", "crash_recovery", "pit_requests",
)


def features_from(x, y, speed):
    """Same features as rookie_policy.camera_features, from an already traced centre line."""
    near = np.interp(_NEAR, x, y)
    ahead = np.interp(_AHEAD, x, y)
    slope = np.diff(ahead)
    bends = np.diff(np.arctan(slope))
    lookahead = np.clip(0.9 + 0.16 * speed, 1.0, 1.75)
    forward = min(lookahead, x[-1])
    lateral = float(np.interp(forward, x, y))
    pursuit = 2 * lateral / (forward ** 2 + lateral ** 2)
    return (np.r_[near, slope, bends, x[-1], speed, lateral, pursuit],
            np.r_[-near, -slope, -bends, x[-1], speed, -lateral, -pursuit])


def episode_start_mask(episodes, ticks, first_ticks=60):
    mask = np.zeros(len(ticks), dtype=bool)
    for episode in np.unique(episodes):
        rows = episodes == episode
        mask |= rows & (ticks - ticks[rows].min() < first_ticks)
    return mask


def groups_for(segment, meta):
    """Map one shard's metadata to {group: boolean mask}."""
    n = len(meta["speeds"])
    curvature = meta.get("curvature_per_m", np.full(n, np.nan))
    out = {}
    if segment == "map_reference":
        teacher = ~meta["is_recovery"].astype(bool)
        out["straight_reference"] = teacher & (curvature < 0.02)
        out["tight_corners"] = curvature >= 0.08
    if segment == "corner":
        out["tight_corners"] = curvature >= 0.08
    if segment in ("race_grid", "race_godot"):
        out["race_starts"] = episode_start_mask(meta["episode_ids"], meta["ticks"])
    if segment in ("race_traffic_tyrewear", "race_grid", "race_godot"):
        out["traffic"] = meta["opponents_ahead"] > 0
    if segment == "race_traffic_tyrewear":
        wear = meta["tyre_wear"]
        known = np.isfinite(wear)
        out["worn_tyres_ge_0.6"] = known & (wear >= 0.6)
        out["worn_tyres_0.3_0.6"] = known & (wear >= 0.3) & (wear < 0.6)
        out["worn_tyres_lt_0.3"] = known & (wear < 0.3)
    if segment == "recovery":
        out["recovery"] = meta["is_recovery"].astype(bool)
    if segment == "crash_recovery":
        out["crash_recovery"] = np.ones(n, dtype=bool)
    if "pit_requests" in meta:
        pit = meta["pit_requests"].astype(bool)
        if pit.any():
            out["pit_requests"] = pit
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--per-group", type=int, default=800)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    train = set(manifest["split"]["train"]["shards"])
    rows = [r for r in manifest["shards"] if r["path"] in train
            and r.get("renderer", manifest.get("renderer")) == "godot"]
    assert not any(r["map"] == "Zandvoort" for r in rows), "held-out circuit must not be read"
    policy = Policy.load(args.weights / CHECKPOINT_NAME)
    meta_keys = ("speeds", "actions", "episode_ids", "ticks", "curvature_per_m", "opponents_ahead",
                 "tyre_wear", "is_recovery", "pit_requests")

    # Pass 1: metadata only -> candidate indices per group.
    candidates = defaultdict(list)            # group -> [(shard, index)]
    for row in rows:
        with np.load(args.dataset / "shards" / row["path"], allow_pickle=False) as shard:
            meta = {k: shard[k] for k in meta_keys if k in shard.files}
        for group, mask in groups_for(row["segment_type"], meta).items():
            candidates[group] += [(row["path"], int(i)) for i in np.flatnonzero(mask)]

    rng = np.random.default_rng(args.seed)
    chosen = defaultdict(list)                # shard -> [(group, index)]
    available = {}
    for group, items in candidates.items():
        available[group] = len(items)
        pick = rng.choice(len(items), min(len(items), args.per_group), replace=False) if items else []
        for k in pick:
            path, index = items[int(k)]
            chosen[path].append((group, index))

    # Pass 2: frames for the chosen indices only.
    samples = defaultdict(list)               # group -> list of per-frame dicts
    for path, picks in chosen.items():
        with np.load(args.dataset / "shards" / path, allow_pickle=False) as shard:
            frames, speeds, actions = shard["frames"], shard["speeds"], shard["actions"]
            for group, index in picks:
                speed = float(speeds[index])
                x, y = _centerline(frames[index])
                visible = float(x[-1]) if len(x) else 0.0
                record = {"visible": visible, "road": bool(len(x)), "label": actions[index].astype(float)}
                if len(x):
                    record["pred"] = np.array(policy.predict(*features_from(x, y, speed)))
                samples[group].append(record)

    report = {"split": "train", "circuits": sorted({r["map"] for r in rows}), "per_group_cap": args.per_group,
              "seed": args.seed, "groups": {}}
    for group in GROUP_ORDER:
        recs = samples.get(group, [])
        if not recs:
            continue
        labels = np.array([r["label"] for r in recs])
        visible = np.array([r["visible"] for r in recs])
        road = np.array([r["road"] for r in recs])
        with_pred = [r for r in recs if "pred" in r]
        entry = {"available": available[group], "sampled": len(recs),
                 "road_detected": round(float(road.mean()), 3),
                 "crawl_fallback_rate": round(float(1 - road.mean()), 3),
                 "road_ends_before_5m": round(float(np.mean(visible < 5.0)), 3),
                 "visible_m_median": round(float(np.median(visible)), 2),
                 "label_speed_p10_p50_p90": [round(float(v), 2) for v in np.percentile(labels[:, 1], [10, 50, 90])],
                 "label_speed_zero_share": round(float(np.mean(labels[:, 1] < 0.05)), 3)}
        if with_pred:
            pred = np.array([r["pred"] for r in with_pred])
            lab = np.array([r["label"] for r in with_pred])
            err = np.abs(pred - lab)
            entry.update({
                "steer_mae": round(float(err[:, 0].mean()), 4),
                "steer_p95": round(float(np.percentile(err[:, 0], 95)), 4),
                "wrong_turn_rate": round(float(np.mean((np.sign(pred[:, 0]) != np.sign(lab[:, 0]))
                                                       & (np.abs(lab[:, 0]) > 0.1))), 4),
                "speed_mae": round(float(err[:, 1].mean()), 3),
                "speed_bias": round(float((pred[:, 1] - lab[:, 1]).mean()), 3),
            })
        report["groups"][group] = entry

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))
    header = (f"{'group':<20}{'avail':>7}{'n':>5}{'road':>6}{'<5m':>6}{'vis_m':>6}{'steerMAE':>9}"
              f"{'p95':>7}{'wrong':>7}{'spdMAE':>7}{'bias':>7}  label speed p10/p50/p90 (zero%)")
    print(header)
    for group, e in report["groups"].items():
        p10, p50, p90 = e["label_speed_p10_p50_p90"]
        print(f"{group:<20}{e['available']:>7}{e['sampled']:>5}{e['road_detected']:>6.2f}"
              f"{e['road_ends_before_5m']:>6.2f}{e['visible_m_median']:>6.1f}"
              f"{e.get('steer_mae', float('nan')):>9.4f}{e.get('steer_p95', float('nan')):>7.3f}"
              f"{e.get('wrong_turn_rate', float('nan')):>7.3f}{e.get('speed_mae', float('nan')):>7.2f}"
              f"{e.get('speed_bias', float('nan')):>7.2f}  {p10:.2f}/{p50:.2f}/{p90:.2f} "
              f"({100 * e['label_speed_zero_share']:.0f}%)")


if __name__ == "__main__":
    main()
