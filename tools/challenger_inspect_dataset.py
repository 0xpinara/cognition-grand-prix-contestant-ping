"""Inspect grand-prix-dataset on Modal: verify SHA-256, inspect manifest, shards, episodes, actions, and rookie coverage."""
import hashlib
import json
from pathlib import Path
import modal

app = modal.App("ping-challenger-inspect")
dataset_vol = modal.Volume.from_name("grand-prix-dataset", create_if_missing=False)
ckpt_vol = modal.Volume.from_name("grand-prix-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy>=1.26,<3")
)


@app.function(
    image=image,
    volumes={"/data": dataset_vol, "/checkpoints": ckpt_vol},
    cpu=4,
    memory=8192,
    timeout=300,
)
def inspect_dataset():
    import numpy as np

    root = Path("/data/dataset")
    manifest = json.loads((root / "manifest.json").read_text())
    print("=== MANIFEST TOP-LEVEL KEYS ===")
    for k, v in manifest.items():
        if k != "shards":
            print(f"  {k}: {json.dumps(v)[:300]}")
    shards = manifest["shards"]
    print(f"\nTotal shards in manifest: {len(shards)}")

    split_map = {}
    for split_name, info in manifest.get("split", {}).items():
        for p in info.get("shards", []):
            split_map[p] = split_name

    sha_ok = 0
    sha_fail = []
    summary = []
    for row in shards:
        path = root / "shards" / row["path"]
        h = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        digest = h.hexdigest()
        if digest == row.get("sha256"):
            sha_ok += 1
        else:
            sha_fail.append(row["path"])

        with np.load(path, allow_pickle=False) as d:
            keys = sorted(d.files)
            frames = d["frames"]
            speeds = d["speeds"]
            actions = d["actions"]
            n = len(frames)
            ep_info = ""
            if "episode_ids" in d:
                eps = np.unique(d["episode_ids"])
                ep_info = f"eps={len(eps)}"
            tick_info = ""
            if "ticks" in d:
                t = d["ticks"]
                if "episode_ids" in d:
                    same_ep = d["episode_ids"][1:] == d["episode_ids"][:-1]
                    dt = np.diff(t)[same_ep]
                    consec = float(np.mean(dt == 1)) if len(dt) else 0.0
                    tick_info = f"consec_dt1={consec:.2f}"
            steer = actions[:, 0]
            spd = actions[:, 1]
            extra_keys = [k for k in keys if k not in ("frames", "speeds", "actions")]
            rec = {
                "path": row["path"],
                "split": split_map.get(row["path"], "?"),
                "circuit": row.get("map") or row.get("circuit") or row["path"].split("_")[0],
                "seg": row.get("segment_type"),
                "renderer": row.get("renderer", manifest.get("renderer")),
                "n": int(n),
                "shape": list(frames.shape[1:]),
                "steer_abs_mean": round(float(np.abs(steer).mean()), 4),
                "steer_max": round(float(np.abs(steer).max()), 4),
                "spd_mean": round(float(spd.mean()), 2),
                "meas_spd_mean": round(float(speeds.mean()), 2),
                "ep_info": ep_info,
                "tick_info": tick_info,
                "extra": extra_keys,
            }
            summary.append(rec)

    print(f"\nSHA-256 verified: {sha_ok}/{len(shards)}, failures: {sha_fail}")
    print("\n=== SHARDS ===")
    for r in summary:
        print(
            f"{r['split']:5s} | {r['renderer']:5s} | {r['seg']:22s} | n={r['n']:5d} | "
            f"{str(r['shape']):13s} | |st|={r['steer_abs_mean']:.3f} max={r['steer_max']:.2f} | "
            f"v_tgt={r['spd_mean']:.2f} v_meas={r['meas_spd_mean']:.2f} | {r['ep_info']:7s} {r['tick_info']:14s} | "
            f"{r['path']} | extra={r['extra']}"
        )

    # Totals by split & renderer & segment
    from collections import Counter
    by_sr = Counter()
    by_seg = Counter()
    for r in summary:
        by_sr[(r["split"], r["renderer"])] += r["n"]
        by_seg[(r["split"], r["renderer"], r["seg"])] += r["n"]
    print("\n=== FRAME COUNTS BY (SPLIT, RENDERER) ===")
    for k, v in sorted(by_sr.items()):
        print(f"  {k}: {v}")
    print("\n=== FRAME COUNTS BY (SPLIT, RENDERER, SEGMENT) ===")
    for k, v in sorted(by_seg.items()):
        print(f"  {k}: {v}")

    return {"sha_ok": sha_ok, "total": len(shards), "sha_fail": sha_fail}


@app.local_entrypoint()
def main():
    res = inspect_dataset.remote()
    print("DONE:", res)
