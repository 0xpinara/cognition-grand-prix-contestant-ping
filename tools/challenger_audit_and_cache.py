"""Phase 1b & 2a: Audit incumbent rookie-godot (Zandvoort + LOCO + traffic failure diagnosis)
and build a shared 120x160 Godot frame + Rookie feature cache in grand-prix-checkpoints.
"""
import json
from pathlib import Path
import time
import modal

app = modal.App("ping-challenger-audit-cache")
dataset_vol = modal.Volume.from_name("grand-prix-dataset", create_if_missing=False)
ckpt_vol = modal.Volume.from_name("grand-prix-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=1.26,<3")
    .add_local_python_source("participants")
    .add_local_python_source("tools")
)


def _stub_sim():
    import sys, types
    from collections import namedtuple
    try:
        import simulation.grand_prix.policy  # noqa: F401
    except ImportError:
        policy = types.ModuleType("simulation.grand_prix.policy")
        policy.Action = namedtuple("Action", "steering_rad target_speed_mps pit_request pit_compound", defaults=(False, None))
        policy.Observation = namedtuple("Observation", "frame speed_mps")
        for name in ("simulation", "simulation.grand_prix"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["simulation.grand_prix.policy"] = policy


@app.function(
    image=image,
    volumes={"/data": dataset_vol, "/checkpoints": ckpt_vol},
    cpu=8,
    memory=24576,
    timeout=600,
)
def audit_and_build_cache(incumbent_bytes: bytes):
    import io
    import numpy as np

    _stub_sim()
    from participants.rookie_policy import Policy, camera_features, fit_policy

    t0 = time.perf_counter()
    root = Path("/data/dataset")
    manifest = json.loads((root / "manifest.json").read_text())

    # Load exact frozen incumbent weights
    incumbent_path = Path("/tmp/incumbent.rookie.weights.npz")
    incumbent_path.write_bytes(incumbent_bytes)
    incumbent = Policy.load(incumbent_path)

    split_map = {}
    for split_name, info in manifest["split"].items():
        for p in info["shards"]:
            split_map[p] = split_name

    circuits = ["Silverstone", "Spa", "Spielberg", "Zandvoort"]
    circuit_to_id = {c: i for i, c in enumerate(circuits)}
    segments = [
        "map_reference", "recovery", "corner", "crash_recovery",
        "vision_lap", "demo_vision_lap",
        "race_godot", "race_grid", "race_traffic_tyrewear",
    ]
    seg_to_id = {s: i for i, s in enumerate(segments)}

    godot_rows = [
        r for r in manifest["shards"]
        if r.get("renderer", manifest.get("renderer")) == "godot"
        and r["segment_type"] in seg_to_id
    ]
    print(f"Processing {len(godot_rows)} Godot shards...", flush=True)

    # First pass: collect all data, compute 120x160 downsampled frames (2x2 box average -> uint8)
    # and compute Rookie camera_features + incumbent predictions
    all_frames_120 = []
    all_speeds = []
    all_actions = []
    all_curv = []
    all_ep = []
    all_ticks = []
    all_traffic = []
    all_opp_ahead = []
    all_is_rec = []
    all_tyre = []
    all_circuit = []
    all_seg = []
    all_split = []
    all_feat_n = []
    all_feat_r = []
    all_has_road = []
    all_prior = []

    shard_stats = []
    for row in godot_rows:
        sp = split_map[row["path"]]
        circ = row["path"].split("_")[0]
        seg = row["segment_type"]
        with np.load(root / "shards" / row["path"], allow_pickle=False) as d:
            frames = d["frames"]  # (N, 240, 320, 3) uint8
            speeds = d["speeds"].astype(np.float32)
            actions = d["actions"].astype(np.float32)
            n = len(frames)
            curv = d["curvature_per_m"].astype(np.float32) if "curvature_per_m" in d else np.zeros(n, np.float32)
            ep = d["episode_ids"].astype(np.int32) if "episode_ids" in d else np.zeros(n, np.int32)
            ticks = d["ticks"].astype(np.int32) if "ticks" in d else np.arange(n, dtype=np.int32)
            traffic = d["has_traffic"].astype(np.uint8) if "has_traffic" in d else np.zeros(n, np.uint8)
            opp_ahead = d["opponents_ahead"].astype(np.int16) if "opponents_ahead" in d else np.zeros(n, np.int16)
            is_rec = d["is_recovery"].astype(np.uint8) if "is_recovery" in d else np.zeros(n, np.uint8)
            tyre = d["tyre_wear"].astype(np.float32) if "tyre_wear" in d else np.zeros(n, np.float32)

        # 2x2 box downsample 240x320 -> 120x160 (uint8)
        f120 = frames.reshape(n, 120, 2, 160, 2, 3).mean(axis=(2, 4)).astype(np.uint8)

        feat_n = np.zeros((n, 26), dtype=np.float32)
        feat_r = np.zeros((n, 26), dtype=np.float32)
        has_road = np.zeros(n, dtype=np.uint8)
        prior = np.zeros((n, 2), dtype=np.float32)

        for i in range(n):
            res = camera_features(frames[i], float(speeds[i]))
            if res is not None:
                fn, fr = res
                feat_n[i] = fn
                feat_r[i] = fr
                has_road[i] = 1
                prior[i] = incumbent.predict(fn, fr)
            else:
                prior[i] = (0.0, 1.0)

        err = np.abs(prior - actions)
        no_road_rate = float(1.0 - has_road.mean())
        sign_flip = float(np.mean((np.sign(prior[:, 0]) != np.sign(actions[:, 0])) & (np.abs(actions[:, 0]) > 0.1)))
        shard_stats.append({
            "split": sp, "circuit": circ, "seg": seg, "n": n,
            "no_road": round(no_road_rate, 4),
            "steer_mae": round(float(err[:, 0].mean()), 4),
            "steer_p95": round(float(np.percentile(err[:, 0], 95)), 4),
            "speed_mae": round(float(err[:, 1].mean()), 3),
            "wrong_turn": round(sign_flip, 4),
            "mean_vis_dist": round(float(feat_n[has_road == 1, 22].mean()), 2) if has_road.any() else 0.0,
        })

        all_frames_120.append(f120)
        all_speeds.append(speeds)
        all_actions.append(actions)
        all_curv.append(curv)
        all_ep.append(ep)
        all_ticks.append(ticks)
        all_traffic.append(traffic)
        all_opp_ahead.append(opp_ahead)
        all_is_rec.append(is_rec)
        all_tyre.append(tyre)
        all_circuit.append(np.full(n, circuit_to_id[circ], dtype=np.uint8))
        all_seg.append(np.full(n, seg_to_id[seg], dtype=np.uint8))
        all_split.append(np.full(n, 0 if sp == "train" else 1, dtype=np.uint8))
        all_feat_n.append(feat_n)
        all_feat_r.append(feat_r)
        all_has_road.append(has_road)
        all_prior.append(prior)

    # Concatenate
    frames_120 = np.concatenate(all_frames_120, axis=0)
    speeds = np.concatenate(all_speeds, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    curv = np.concatenate(all_curv, axis=0)
    ep = np.concatenate(all_ep, axis=0)
    ticks = np.concatenate(all_ticks, axis=0)
    traffic = np.concatenate(all_traffic, axis=0)
    opp_ahead = np.concatenate(all_opp_ahead, axis=0)
    is_rec = np.concatenate(all_is_rec, axis=0)
    tyre = np.concatenate(all_tyre, axis=0)
    circuit_id = np.concatenate(all_circuit, axis=0)
    seg_id = np.concatenate(all_seg, axis=0)
    split_id = np.concatenate(all_split, axis=0)
    feat_n = np.concatenate(all_feat_n, axis=0)
    feat_r = np.concatenate(all_feat_r, axis=0)
    has_road = np.concatenate(all_has_road, axis=0)
    prior = np.concatenate(all_prior, axis=0)

    print(f"\nBuilt arrays ({len(frames_120)} frames) in {time.perf_counter() - t0:.1f}s", flush=True)

    # Save cache to /checkpoints/cache_godot_v1/
    cache_dir = Path("/checkpoints/cache_godot_v1")
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "frames_120x160.npy", frames_120)
    np.savez(
        cache_dir / "meta.npz",
        speeds=speeds, actions=actions, curv=curv, ep=ep, ticks=ticks,
        traffic=traffic, opp_ahead=opp_ahead, is_rec=is_rec, tyre=tyre,
        circuit_id=circuit_id, seg_id=seg_id, split_id=split_id,
        feat_n=feat_n, feat_r=feat_r, has_road=has_road, incumbent_prior=prior,
    )
    meta_info = {"circuits": circuits, "segments": segments, "n_total": int(len(frames_120))}
    (cache_dir / "info.json").write_text(json.dumps(meta_info, indent=2))
    ckpt_vol.commit()
    print(f"Committed cache to /checkpoints/cache_godot_v1 in {time.perf_counter() - t0:.1f}s", flush=True)

    # Print incumbent audit on held-out Zandvoort (ALL 9 Godot segments)
    print("\n=== FROZEN INCUMBENT ON HELD-OUT ZANDVOORT (FULL SHARDS, ALL 9 GODOT SEGMENTS) ===")
    for s in shard_stats:
        if s["split"] == "test":
            print(
                f"  {s['seg']:22s} | n={s['n']:4d} | no_road={s['no_road']*100:5.1f}% | "
                f"vis={s['mean_vis_dist']:4.2f}m | steer_mae={s['steer_mae']:.4f} p95={s['steer_p95']:.4f} | "
                f"spd_mae={s['speed_mae']:.3f} | wrong_turn={s['wrong_turn']*100:4.1f}%"
            )

    # Leave-One-Circuit-Out (LOCO) validation of Rookie on train circuits (Silverstone, Spa, Spielberg)
    core_segs = {seg_to_id[s] for s in ("map_reference", "recovery", "corner", "crash_recovery")}
    core_mask = np.isin(seg_id, list(core_segs)) & (has_road == 1)
    print("\n=== INCUMBENT ROOKIE LEAVE-ONE-CIRCUIT-OUT (LOCO) ON CORE SEGMENTS ===")
    for hold_c in ("Silverstone", "Spa", "Spielberg"):
        cid = circuit_to_id[hold_c]
        tr_m = core_mask & (split_id == 0) & (circuit_id != cid)
        va_m = core_mask & (split_id == 0) & (circuit_id == cid)
        X_tr = np.concatenate([feat_n[tr_m], feat_r[tr_m]], axis=0).astype(np.float64)
        y_tr = np.concatenate([actions[tr_m], actions[tr_m] * np.array([-1.0, 1.0])], axis=0).astype(np.float64)
        pol = fit_policy(X_tr, y_tr)
        preds = np.array([pol.predict(fn, fr) for fn, fr in zip(feat_n[va_m], feat_r[va_m])])
        err = np.abs(preds - actions[va_m])
        ref_m = va_m & (seg_id == seg_to_id["map_reference"])
        ref_preds = np.array([pol.predict(fn, fr) for fn, fr in zip(feat_n[ref_m], feat_r[ref_m])])
        ref_err = np.abs(ref_preds - actions[ref_m])
        print(
            f"  Holdout={hold_c:11s} | core steer_mae={err[:,0].mean():.4f} spd_mae={err[:,1].mean():.3f} | "
            f"map_ref steer_mae={ref_err[:,0].mean():.4f} spd_mae={ref_err[:,1].mean():.3f}"
        )

    # Diagnose traffic-trained Rookie failure mode
    print("\n=== TRAFFIC-TRAINED ROOKIE FAILURE DIAGNOSIS ===")
    traffic_segs = {seg_to_id[s] for s in ("race_godot", "race_grid", "race_traffic_tyrewear")}
    tr_core = core_mask & (split_id == 0)
    tr_all = (np.isin(seg_id, list(core_segs | traffic_segs))) & (has_road == 1) & (split_id == 0)
    X_race = np.concatenate([feat_n[tr_all], feat_r[tr_all]], axis=0).astype(np.float64)
    y_race = np.concatenate([actions[tr_all], actions[tr_all] * np.array([-1.0, 1.0])], axis=0).astype(np.float64)
    pol_race = fit_policy(X_race, y_race)

    # Compare predicted steering magnitude & error on Zandvoort recovery/corner/map_reference
    for seg_name in ("map_reference", "recovery", "corner", "race_godot", "race_grid", "race_traffic_tyrewear"):
        m = (split_id == 1) & (seg_id == seg_to_id[seg_name]) & (has_road == 1)
        p_inc = prior[m]
        p_race = np.array([pol_race.predict(fn, fr) for fn, fr in zip(feat_n[m], feat_r[m])])
        y_gt = actions[m]
        ratio_inc = float(np.abs(p_inc[:, 0]).mean() / max(np.abs(y_gt[:, 0]).mean(), 1e-6))
        ratio_race = float(np.abs(p_race[:, 0]).mean() / max(np.abs(y_gt[:, 0]).mean(), 1e-6))
        print(
            f"  Zandvoort {seg_name:22s} | inc steer_mae={np.abs(p_inc[:,0]-y_gt[:,0]).mean():.4f} (|pred|/|gt|={ratio_inc:.2f}) | "
            f"race steer_mae={np.abs(p_race[:,0]-y_gt[:,0]).mean():.4f} (|pred|/|gt|={ratio_race:.2f}) | "
            f"no_road={(1 - has_road[(split_id==1)&(seg_id==seg_to_id[seg_name])].mean())*100:.1f}%"
        )

    return {"shard_stats": shard_stats, "n_total": int(len(frames_120))}


@app.local_entrypoint()
def main():
    inc_bytes = Path("/home/ubuntu/weights/incumbent/rookie.weights.npz").read_bytes()
    res = audit_and_build_cache.remote(inc_bytes)
    print("Audit & cache complete! Total Godot frames cached:", res["n_total"])
