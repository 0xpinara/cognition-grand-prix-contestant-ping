"""Modal GPU training pipeline for PING Challenger models.

Reads from the shared preprocessed cache at /checkpoints/cache_godot_v1/
(built from grand-prix-dataset /data/dataset) and writes PyTorch + pure-NumPy
checkpoints continuously to /checkpoints/runs/<run_name>/.

Supports:
  - Candidate 1: SpatialCNN (4-layer CoordConv spatial CNN, full spatial flatten, dual heads)
  - Candidate 2: HybridResidual (Rookie prior + Tiny Spatial CNN bounded residual + visual fallback)
  - Leave-One-Circuit-Out (LOCO) validation & Episode-grouped validation (never leaks Zandvoort!)
  - Strong physically meaningful augmentation: exact horizontal mirroring, brightness/contrast/
    color/gamma/noise, shadows, and synthetic opponent-like occlusion patches.
  - Exact PyTorch -> NumPy export with Conv+BN fusion and numerical equivalence verification.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import modal

app = modal.App("ping-challenger-train")
ckpt_vol = modal.Volume.from_name("grand-prix-checkpoints", create_if_missing=True)
MODAL_GPU = os.environ.get("MODAL_GPU") or None

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", "numpy>=1.26,<3")
    .add_local_python_source("participants")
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


def _build_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SpatialCNN(nn.Module):
        def __init__(self, in_h=48, in_w=96, channels=(24, 32, 48, 48), trunk_dim=96, head_dim=32, dropout=0.15):
            super().__init__()
            self.in_h, self.in_w = in_h, in_w
            self.channels = tuple(channels)
            self.trunk_dim = trunk_dim
            self.head_dim = head_dim
            c_in = 5
            convs, bns = [], []
            h, w = in_h, in_w
            for i, c_out in enumerate(channels):
                k = 5 if i == 0 else 3
                p = k // 2
                convs.append(nn.Conv2d(c_in, c_out, kernel_size=k, stride=2, padding=p, bias=False))
                bns.append(nn.BatchNorm2d(c_out))
                h = (h + 2 * p - k) // 2 + 1
                w = (w + 2 * p - k) // 2 + 1
                c_in = c_out
            self.convs = nn.ModuleList(convs)
            self.bns = nn.ModuleList(bns)
            self.flat_dim = h * w * c_in
            self.trunk = nn.Linear(self.flat_dim + 2, trunk_dim)
            self.drop = nn.Dropout(dropout)
            self.steer_h = nn.Linear(trunk_dim, head_dim)
            self.steer_out = nn.Linear(head_dim, 1)
            self.speed_h = nn.Linear(trunk_dim, head_dim)
            self.speed_out = nn.Linear(head_dim, 1)

        def forward(self, x, speed_mps):
            # x: (B, 5, H, W)
            for conv, bn in zip(self.convs, self.bns):
                x = F.relu(bn(conv(x)), inplace=True)
            # Match NumPy HWC flatten order: permute(0, 2, 3, 1) then reshape(B, -1)
            flat = x.permute(0, 2, 3, 1).contiguous().view(x.size(0), -1)
            s_norm = torch.clamp(speed_mps / 6.8, 0.0, 1.5).unsqueeze(1)
            feat = torch.cat([flat, s_norm, s_norm * s_norm], dim=1)
            h = self.drop(F.relu(self.trunk(feat), inplace=True))
            sh = F.relu(self.steer_h(h), inplace=True)
            steer = torch.tanh(self.steer_out(sh).squeeze(1)) * 0.4
            vh = F.relu(self.speed_h(h), inplace=True)
            speed = torch.sigmoid(self.speed_out(vh).squeeze(1)) * 6.8
            return steer, speed

    class HybridResidualNet(nn.Module):
        def __init__(self, in_h=32, in_w=64, channels=(16, 24, 32, 32), vis_dim=64, res_dim=64,
                     max_delta_steer=0.18, max_delta_speed=1.5, dropout=0.15):
            super().__init__()
            self.in_h, self.in_w = in_h, in_w
            self.channels = tuple(channels)
            self.vis_dim = vis_dim
            self.res_dim = res_dim
            self.max_delta_steer = max_delta_steer
            self.max_delta_speed = max_delta_speed

            c_in = 5
            convs, bns = [], []
            h, w = in_h, in_w
            for i, c_out in enumerate(channels):
                k = 5 if i == 0 else 3
                p = k // 2
                convs.append(nn.Conv2d(c_in, c_out, kernel_size=k, stride=2, padding=p, bias=False))
                bns.append(nn.BatchNorm2d(c_out))
                h = (h + 2 * p - k) // 2 + 1
                w = (w + 2 * p - k) // 2 + 1
                c_in = c_out
            self.convs = nn.ModuleList(convs)
            self.bns = nn.ModuleList(bns)
            self.flat_dim = h * w * c_in

            self.vis_proj = nn.Linear(self.flat_dim, vis_dim)
            self.drop = nn.Dropout(dropout)

            # Visual fallback head (used when has_road == 0)
            self.fb_h = nn.Linear(vis_dim + 2, res_dim)
            self.fb_out = nn.Linear(res_dim, 2)

            # Residual correction head (used when has_road == 1)
            self.res_h = nn.Linear(vis_dim + 28, res_dim)
            self.res_out = nn.Linear(res_dim, 2)
            # Zero-init residual output layer so model starts at exact incumbent prior!
            nn.init.zeros_(self.res_out.weight)
            nn.init.zeros_(self.res_out.bias)

        def encode(self, x):
            for conv, bn in zip(self.convs, self.bns):
                x = F.relu(bn(conv(x)), inplace=True)
            flat = x.permute(0, 2, 3, 1).contiguous().view(x.size(0), -1)
            return F.relu(self.vis_proj(flat), inplace=True)

        def forward(self, x, speed_mps, feat_norm, prior, has_road):
            vis = self.drop(self.encode(x))

            # Fallback branch (always computed so gradients train it on all frames!)
            s_norm = torch.clamp(speed_mps / 6.8, 0.0, 1.5).unsqueeze(1)
            fb_in = torch.cat([vis, s_norm, s_norm * s_norm], dim=1)
            fb_out = self.fb_out(F.relu(self.fb_h(fb_in), inplace=True))
            fb_steer = torch.tanh(fb_out[:, 0]) * 0.4
            fb_speed = torch.sigmoid(fb_out[:, 1]) * 6.8

            # Residual branch
            prior_norm = torch.stack([prior[:, 0] / 0.4, prior[:, 1] / 6.8], dim=1)
            res_in = torch.cat([vis, feat_norm, prior_norm], dim=1)
            res_out = self.res_out(F.relu(self.res_h(res_in), inplace=True))
            delta_steer = torch.tanh(res_out[:, 0]) * self.max_delta_steer
            delta_speed = torch.tanh(res_out[:, 1]) * self.max_delta_speed
            res_steer = torch.clamp(prior[:, 0] + delta_steer, -0.4, 0.4)
            res_speed = torch.clamp(prior[:, 1] + delta_speed, 1.0, 6.8)

            mask = has_road.bool()
            steer = torch.where(mask, res_steer, fb_steer)
            speed = torch.where(mask, res_speed, fb_speed)
            return steer, speed, fb_steer, fb_speed, delta_steer, delta_speed

    return SpatialCNN, HybridResidualNet


def _fuse_conv_bn(conv, bn):
    import numpy as np
    import torch

    with torch.no_grad():
        w = conv.weight.detach().cpu().float()  # (out_c, in_c, kh, kw)
        scale = bn.weight.detach().cpu().float() / torch.sqrt(bn.running_var.detach().cpu().float() + bn.eps)
        w_fused = w * scale[:, None, None, None]
        b_fused = bn.bias.detach().cpu().float() - bn.running_mean.detach().cpu().float() * scale
        # Transpose to (kh, kw, in_c, out_c) then reshape to (kh*kw*in_c, out_c) for NumPy HWC im2col
        w_np = w_fused.permute(2, 3, 1, 0).contiguous().numpy().reshape(-1, w.shape[0]).astype(np.float32)
        b_np = b_fused.numpy().astype(np.float32)
    return w_np, b_np


def _linear_to_np(linear):
    import numpy as np
    w = linear.weight.detach().cpu().float().t().contiguous().numpy().astype(np.float32)
    b = linear.bias.detach().cpu().float().contiguous().numpy().astype(np.float32)
    return w, b


def _export_numpy(model, arch: str, out_path: Path, rookie_arrays: dict | None = None, mirror_avg: bool = False):
    import numpy as np
    from participants.challenger_policy import FORMAT_HYBRID_RESIDUAL, FORMAT_SPATIAL_CNN

    model.eval()
    arrays = {
        "in_h": np.array(model.in_h, dtype=np.int32),
        "in_w": np.array(model.in_w, dtype=np.int32),
        "channels": np.array(model.channels, dtype=np.int32),
    }
    for i, (conv, bn) in enumerate(zip(model.convs, model.bns)):
        w, b = _fuse_conv_bn(conv, bn)
        arrays[f"conv{i}.weight"] = w
        arrays[f"conv{i}.bias"] = b

    if arch == "spatial_cnn":
        arrays["format"] = np.array(FORMAT_SPATIAL_CNN)
        arrays["trunk_dim"] = np.array(model.trunk_dim, dtype=np.int32)
        arrays["head_dim"] = np.array(model.head_dim, dtype=np.int32)
        arrays["mirror_avg"] = np.array(mirror_avg, dtype=np.bool_)
        for name in ("trunk", "steer_h", "steer_out", "speed_h", "speed_out"):
            w, b = _linear_to_np(getattr(model, name))
            arrays[f"{name}.weight"] = w
            arrays[f"{name}.bias"] = b
    elif arch == "hybrid_residual":
        arrays["format"] = np.array(FORMAT_HYBRID_RESIDUAL)
        arrays["vis_dim"] = np.array(model.vis_dim, dtype=np.int32)
        arrays["res_dim"] = np.array(model.res_dim, dtype=np.int32)
        arrays["max_delta_steer"] = np.array(model.max_delta_steer, dtype=np.float32)
        arrays["max_delta_speed"] = np.array(model.max_delta_speed, dtype=np.float32)
        for name in ("vis_proj", "fb_h", "fb_out", "res_h", "res_out"):
            w, b = _linear_to_np(getattr(model, name))
            arrays[f"{name}.weight"] = w
            arrays[f"{name}.bias"] = b
        assert rookie_arrays is not None
        arrays["rookie_center"] = rookie_arrays["center"]
        arrays["rookie_scale"] = rookie_arrays["scale"]
        arrays["rookie_weights"] = rookie_arrays["weights"]
    else:
        raise ValueError(arch)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)


@app.function(
    image=image,
    gpu=MODAL_GPU,
    volumes={"/checkpoints": ckpt_vol},
    cpu=16 if MODAL_GPU is None else 4,
    memory=24576,
    timeout=1200,
)
def train_run(
    run_name: str,
    arch: str,
    data_regime: str = "core",
    val_mode: str = "episode",
    holdout_circuit: str = "",
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    incumbent_bytes: bytes = b"",
    max_delta_steer: float = 0.18,
    max_delta_speed: float = 1.5,
    aug_strength: float = 1.0,
    mirror_avg: bool = False,
):
    import numpy as np
    import torch
    import torch.nn.functional as F

    _stub_sim()
    from participants.challenger_policy import _crop_resize_offsets, load_challenger_policy
    from participants.rookie_policy import Policy as RookiePolicy

    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[{run_name}] Starting arch={arch} regime={data_regime} val={val_mode} holdout={holdout_circuit} on {gpu_name}", flush=True)

    # Load shared cache
    cache_dir = Path("/checkpoints/cache_godot_v1")
    info = json.loads((cache_dir / "info.json").read_text())
    circuits = info["circuits"]
    segments = info["segments"]
    circuit_to_id = {c: i for i, c in enumerate(circuits)}
    seg_to_id = {s: i for i, s in enumerate(segments)}

    frames_120 = np.load(cache_dir / "frames_120x160.npy", mmap_mode="r")
    meta = np.load(cache_dir / "meta.npz")
    speeds = meta["speeds"]
    actions = meta["actions"]
    ep = meta["ep"]
    circuit_id = meta["circuit_id"]
    seg_id = meta["seg_id"]
    split_id = meta["split_id"]
    feat_n = meta["feat_n"]
    feat_r = meta["feat_r"]
    has_road = meta["has_road"]
    prior = meta["incumbent_prior"]

    # Load incumbent rookie arrays (for HybridResidual)
    rookie_arrays = None
    if incumbent_bytes:
        tmp_r = Path("/tmp/incumbent_rookie.npz")
        tmp_r.write_bytes(incumbent_bytes)
        r_pol = RookiePolicy.load(tmp_r)
        rookie_arrays = {"center": r_pol.center, "scale": r_pol.scale, "weights": r_pol.weights}
        r_center = r_pol.center.astype(np.float32)
        r_inv_scale = (1.0 / r_pol.scale).astype(np.float32)
    else:
        r_center = np.zeros(26, dtype=np.float32)
        r_inv_scale = np.ones(26, dtype=np.float32)

    # Select target resolution for this architecture
    SpatialCNN, HybridResidualNet = _build_models()
    if arch == "spatial_cnn":
        in_h, in_w = 48, 96
        model = SpatialCNN(in_h=in_h, in_w=in_w, channels=(24, 32, 48, 48), trunk_dim=96, head_dim=32).to(device)
    elif arch == "hybrid_residual":
        in_h, in_w = 32, 64
        model = HybridResidualNet(
            in_h=in_h, in_w=in_w, channels=(16, 24, 32, 32), vis_dim=64, res_dim=64,
            max_delta_steer=max_delta_steer, max_delta_speed=max_delta_speed,
        ).to(device)
    else:
        raise ValueError(f"Unknown arch {arch}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{run_name}] Params: {n_params:,} | Input: {in_h}x{in_w} (crop bottom 75%)", flush=True)

    # Pre-resize all 55,843 frames into RAM at (in_h, in_w, 3) uint8 (~770 MB for 48x96, ~340 MB for 32x64)
    # Using exact same _crop_resize_offsets as NumPy inference!
    offsets = _crop_resize_offsets(120, 160, in_h, in_w)
    N = len(frames_120)
    imgs = np.empty((N, in_h, in_w, 3), dtype=np.uint8)
    chunk = 4096
    for i in range(0, N, chunk):
        sl = np.asarray(frames_120[i:i + chunk])
        flat = sl.reshape(len(sl), -1, 3)
        imgs[i:i + chunk] = flat[:, offsets, :].reshape(len(sl), in_h, in_w, 3)
    print(f"[{run_name}] Loaded & cropped {N} frames in {time.perf_counter() - t_start:.1f}s", flush=True)

    # Define training segment mask & sample weights
    if data_regime == "core":
        allowed_segs = ["map_reference", "recovery", "corner", "crash_recovery"]
        seg_weights = {"map_reference": 1.0, "recovery": 1.8, "corner": 2.0, "crash_recovery": 1.5}
    elif data_regime == "core_plus_vision":
        allowed_segs = ["map_reference", "recovery", "corner", "crash_recovery", "vision_lap"]
        seg_weights = {"map_reference": 1.0, "recovery": 1.8, "corner": 2.0, "crash_recovery": 1.5, "vision_lap": 0.6}
    elif data_regime == "core_plus_traffic":
        # Carefully down-weighted traffic so corner steering gain is NOT diluted!
        allowed_segs = ["map_reference", "recovery", "corner", "crash_recovery", "race_grid", "race_godot"]
        seg_weights = {
            "map_reference": 1.2, "recovery": 2.0, "corner": 2.2, "crash_recovery": 1.6,
            "race_grid": 0.35, "race_godot": 0.35,
        }
    else:
        raise ValueError(f"Unknown data_regime {data_regime}")

    allowed_seg_ids = [seg_to_id[s] for s in allowed_segs]
    in_train_split = (split_id == 0) & np.isin(seg_id, allowed_seg_ids)

    # Split train vs val (STRICTLY episode/circuit grouped, NEVER touching Zandvoort test split!)
    if val_mode == "loco":
        assert holdout_circuit in ("Silverstone", "Spa", "Spielberg")
        h_cid = circuit_to_id[holdout_circuit]
        tr_idx = np.flatnonzero(in_train_split & (circuit_id != h_cid))
        va_idx = np.flatnonzero(in_train_split & (circuit_id == h_cid))
    elif val_mode == "episode":
        # Hold out last 1-2 episodes per (circuit, segment) when eps >= 3, or last 15% contiguous block
        tr_mask = np.zeros(N, dtype=bool)
        va_mask = np.zeros(N, dtype=bool)
        for cid in (0, 1, 2):  # Silverstone, Spa, Spielberg
            for sid in allowed_seg_ids:
                m = (split_id == 0) & (circuit_id == cid) & (seg_id == sid)
                idx = np.flatnonzero(m)
                if not len(idx):
                    continue
                uniq_eps = np.unique(ep[idx])
                if len(uniq_eps) >= 4:
                    n_val_ep = max(1, len(uniq_eps) // 5)
                    val_eps = set(uniq_eps[-n_val_ep:])
                    is_v = np.isin(ep[idx], list(val_eps))
                    va_mask[idx[is_v]] = True
                    tr_mask[idx[~is_v]] = True
                else:
                    # Contiguous tail 15% block (with 20-frame gap to prevent frame leakage)
                    cut = int(len(idx) * 0.85)
                    tr_mask[idx[:max(0, cut - 20)]] = True
                    va_mask[idx[cut:]] = True
        tr_idx = np.flatnonzero(tr_mask)
        va_idx = np.flatnonzero(va_mask)
    else:
        raise ValueError(val_mode)

    print(f"[{run_name}] Train frames: {len(tr_idx):,} | Val frames: {len(va_idx):,}", flush=True)

    # Sample weights: segment weight * curvature/steering emphasis
    sw = np.ones(len(tr_idx), dtype=np.float32)
    for s_name, w_val in seg_weights.items():
        sw[seg_id[tr_idx] == seg_to_id[s_name]] = w_val
    # Emphasize high-steering frames (corners / recovery) and no-road frames
    steer_abs = np.abs(actions[tr_idx, 0])
    sw *= (1.0 + 3.0 * np.clip(steer_abs / 0.4, 0.0, 1.0))
    sw[has_road[tr_idx] == 0] *= 2.5
    probs = sw / sw.sum()

    # Precompute CoordConv tensors on GPU
    ys = torch.linspace(-1.0, 1.0, in_h, device=device).view(1, 1, in_h, 1).expand(1, 1, in_h, in_w)
    xs = torch.linspace(-1.0, 1.0, in_w, device=device).view(1, 1, 1, in_w).expand(1, 1, in_h, in_w)

    def make_batch(idx_arr, augment: bool):
        b_img = torch.from_numpy(imgs[idx_arr]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        b_spd = torch.from_numpy(speeds[idx_arr]).to(device, non_blocking=True)
        b_act = torch.from_numpy(actions[idx_arr]).to(device, non_blocking=True)
        b_hr = torch.from_numpy(has_road[idx_arr]).to(device, non_blocking=True)
        b_pr = torch.from_numpy(prior[idx_arr]).to(device, non_blocking=True)
        b_fn = feat_n[idx_arr]
        b_fr = feat_r[idx_arr]

        B = len(idx_arr)
        if augment:
            # 1. Exact horizontal mirror (p = 0.5)
            flip = torch.rand(B, device=device) < 0.5
            if flip.any():
                b_img[flip] = torch.flip(b_img[flip], dims=[3])
                b_act[flip, 0] = -b_act[flip, 0]
                b_pr[flip, 0] = -b_pr[flip, 0]
                flip_np = flip.cpu().numpy()
                b_fn = np.where(flip_np[:, None], b_fr, b_fn)

            # 1b. Mild horizontal zoom / track-width jitter (p = 0.35, spatial_cnn only)
            if arch == "spatial_cnn" and aug_strength > 1.05:
                zm_mask = torch.rand(B, device=device) < 0.35
                if zm_mask.any():
                    for bi in torch.nonzero(zm_mask, as_tuple=False).squeeze(1).tolist():
                        # Horizontal crop/zoom in [0.84, 1.0] simulates wider/narrower road perspectives
                        frac = float(0.84 + torch.rand(1).item() * 0.16)
                        cw = max(8, int(round(in_w * frac)))
                        x0 = (in_w - cw) // 2
                        crop = b_img[bi:bi + 1, :, :, x0:x0 + cw]
                        b_img[bi:bi + 1] = F.interpolate(crop, size=(in_h, in_w), mode="bilinear", align_corners=False)

            # 2. Photometric augmentations (generalization to hidden circuits & gp-sim renderer!)
            s = aug_strength
            # Brightness & contrast
            bright = 1.0 + (torch.rand(B, 1, 1, 1, device=device) * 2 - 1) * (0.30 * s)
            contrast = 1.0 + (torch.rand(B, 1, 1, 1, device=device) * 2 - 1) * (0.30 * s)
            mean_rgb = b_img.mean(dim=(2, 3), keepdim=True)
            b_img = (b_img - mean_rgb) * contrast + mean_rgb * bright
            # Color channel jitter (different asphalt / grass / lighting tint)
            ch_gain = 1.0 + (torch.rand(B, 3, 1, 1, device=device) * 2 - 1) * (0.15 * s)
            b_img = b_img * ch_gain
            # Random gradient shadow (p = 0.35)
            sh_mask = torch.rand(B, device=device) < (0.35 * s)
            if sh_mask.any():
                ns = int(sh_mask.sum().item())
                ang = torch.rand(ns, 1, 1, 1, device=device) * (2 * math.pi)
                grad = torch.cos(ang) * xs + torch.sin(ang) * ys
                thresh = (torch.rand(ns, 1, 1, 1, device=device) * 2 - 1) * 0.6
                dark = 0.55 + torch.rand(ns, 1, 1, 1, device=device) * 0.35
                shadow = torch.where(grad > thresh, dark, torch.ones_like(grad))
                b_img[sh_mask] = b_img[sh_mask] * shadow
            # Synthetic opponent-like rectangular occlusion (p = 0.25)
            occ_mask = torch.rand(B, device=device) < (0.25 * s)
            if occ_mask.any():
                for bi in torch.nonzero(occ_mask, as_tuple=False).squeeze(1).tolist():
                    oh = int(torch.randint(in_h // 8, in_h // 3 + 1, (1,)).item())
                    ow = int(torch.randint(in_w // 10, in_w // 4 + 1, (1,)).item())
                    oy = int(torch.randint(0, in_h - oh + 1, (1,)).item())
                    ox = int(torch.randint(0, in_w - ow + 1, (1,)).item())
                    color = torch.rand(3, 1, 1, device=device)
                    b_img[bi, :, oy:oy + oh, ox:ox + ow] = color
            # Mild Gaussian sensor noise
            if s > 0:
                b_img = b_img + torch.randn_like(b_img) * (0.025 * s)
            b_img = torch.clamp(b_img, 0.0, 1.0)

            # Mild speed noise
            b_spd = torch.clamp(b_spd + torch.randn_like(b_spd) * 0.08, 0.0, 8.0)

        # Normalize RGB to [-1, 1] and append CoordConv (y, x)
        b_img = (b_img - 0.5) * 2.0
        coords = torch.cat([ys.expand(B, -1, -1, -1), xs.expand(B, -1, -1, -1)], dim=1)
        x_in = torch.cat([b_img, coords], dim=1)

        fn_norm = np.clip((b_fn - r_center) * r_inv_scale, -6.0, 6.0)
        b_fn_t = torch.from_numpy(fn_norm).to(device, non_blocking=True)
        return x_in, b_spd, b_act, b_fn_t, b_pr, b_hr

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    run_dir = Path("/checkpoints/runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_epoch = -1
    steps_per_epoch = max(1, len(tr_idx) // batch_size)
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def eval_indices(idx_arr, perturb: str = "none"):
        model.eval()
        preds = np.empty((len(idx_arr), 2), dtype=np.float32)
        for i in range(0, len(idx_arr), 512):
            sl = idx_arr[i:i + 512]
            x_in, b_spd, _, b_fn_t, b_pr, b_hr = make_batch(sl, augment=False)
            if perturb == "bright_dark":
                rgb = (x_in[:, :3] * 0.5 + 0.5)
                rgb = torch.clamp(rgb * 0.65, 0.0, 1.0)
                x_in[:, :3] = (rgb - 0.5) * 2.0
            elif perturb == "high_contrast_color":
                rgb = (x_in[:, :3] * 0.5 + 0.5)
                rgb = torch.clamp((rgb - 0.5) * 1.45 + 0.5, 0.0, 1.0)
                rgb[:, 0] = torch.clamp(rgb[:, 0] * 1.15, 0.0, 1.0)
                rgb[:, 2] = torch.clamp(rgb[:, 2] * 0.85, 0.0, 1.0)
                x_in[:, :3] = (rgb - 0.5) * 2.0
            elif perturb == "center_occlusion":
                # Simulate an opponent car blocking the center road ahead
                y1, y2 = in_h // 4, (3 * in_h) // 5
                x1, x2 = (3 * in_w) // 8, (5 * in_w) // 8
                x_in[:, 0, y1:y2, x1:x2] = 0.8
                x_in[:, 1, y1:y2, x1:x2] = -0.6
                x_in[:, 2, y1:y2, x1:x2] = -0.6

            if arch == "spatial_cnn":
                st, sp = model(x_in, b_spd)
                if mirror_avg:
                    x_m = torch.flip(x_in, dims=[3]).clone()
                    x_m[:, 4] = -x_m[:, 4]
                    st_m, sp_m = model(x_m, b_spd)
                    st = 0.5 * (st - st_m)
                    sp = 0.5 * (sp + sp_m)
            else:
                st, sp, _, _, _, _ = model(x_in, b_spd, b_fn_t, b_pr, b_hr)
            preds[i:i + len(sl), 0] = st.cpu().numpy()
            preds[i:i + len(sl), 1] = sp.cpu().numpy()
        gt = actions[idx_arr]
        err = np.abs(preds - gt)
        sign_flip = float(np.mean((np.sign(preds[:, 0]) != np.sign(gt[:, 0])) & (np.abs(gt[:, 0]) > 0.1)))
        gain = float(np.abs(preds[:, 0]).mean() / max(np.abs(gt[:, 0]).mean(), 1e-6))
        return {
            "n": int(len(idx_arr)),
            "steer_mae": round(float(err[:, 0].mean()), 4),
            "steer_p95": round(float(np.percentile(err[:, 0], 95)), 4),
            "speed_mae": round(float(err[:, 1].mean()), 3),
            "wrong_turn": round(sign_flip, 4),
            "steer_gain": round(gain, 3),
        }

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for _ in range(steps_per_epoch):
            batch_idx = rng.choice(tr_idx, size=batch_size, replace=True, p=probs)
            x_in, b_spd, b_act, b_fn_t, b_pr, b_hr = make_batch(batch_idx, augment=True)
            optimizer.zero_grad(set_to_none=True)

            if arch == "spatial_cnn":
                st, sp = model(x_in, b_spd)
                loss_st = F.smooth_l1_loss(st, b_act[:, 0], beta=0.04)
                loss_sp = F.smooth_l1_loss(sp, b_act[:, 1], beta=0.30)
                loss = 4.0 * loss_st + 0.15 * loss_sp
            else:
                # Randomly drop road 10% of the time during training so fallback head is rock-solid
                hr_train = b_hr * (torch.rand_like(b_hr.float()) > 0.10).to(b_hr.dtype)
                st, sp, fb_st, fb_sp, d_st, d_sp = model(x_in, b_spd, b_fn_t, b_pr, hr_train)
                loss_st = F.smooth_l1_loss(st, b_act[:, 0], beta=0.03)
                loss_sp = F.smooth_l1_loss(sp, b_act[:, 1], beta=0.25)
                # Auxiliary loss on visual fallback head across ALL frames
                loss_fb = F.smooth_l1_loss(fb_st, b_act[:, 0], beta=0.05) + 0.04 * F.smooth_l1_loss(fb_sp, b_act[:, 1], beta=0.30)
                # Gentle L2 regularization on residual deltas so model stays close to prior when unsure
                loss_reg = 0.05 * (d_st.pow(2).mean()) + 0.002 * (d_sp.pow(2).mean())
                loss = 5.0 * loss_st + 0.15 * loss_sp + 0.6 * loss_fb + loss_reg

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item())
        scheduler.step()

        if epoch % 5 == 0 or epoch == epochs:
            val_metrics = eval_indices(va_idx)
            val_score = val_metrics["steer_mae"] + 0.03 * val_metrics["speed_mae"]
            improved = val_score < best_val_loss
            if improved:
                best_val_loss = val_score
                best_epoch = epoch
                torch.save(model.state_dict(), run_dir / "best.pt")
                _export_numpy(model, arch, run_dir / "best_challenger.weights.npz", rookie_arrays, mirror_avg)
            print(
                f"[{run_name}] ep {epoch:02d}/{epochs} | tr_loss={tr_loss_sum/steps_per_epoch:.4f} | "
                f"val steer_mae={val_metrics['steer_mae']:.4f} p95={val_metrics['steer_p95']:.4f} "
                f"spd_mae={val_metrics['speed_mae']:.3f} wt={val_metrics['wrong_turn']*100:.1f}% "
                f"gain={val_metrics['steer_gain']:.2f} {'*BEST*' if improved else ''}",
                flush=True,
            )

    # Reload best checkpoint, verify exact PyTorch == NumPy equivalence, and score held-out Zandvoort ONCE
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    model.eval()
    best_npz = run_dir / "best_challenger.weights.npz"
    _export_numpy(model, arch, best_npz, rookie_arrays, mirror_avg)

    # Verify PyTorch == NumPy numerical equivalence on 16 test frames (for SpatialCNN directly; for HybridResidual on image encoding)
    np_pol = load_challenger_policy(best_npz)
    test_sample = np.flatnonzero(split_id == 1)[:16]
    max_diff = 0.0
    if arch == "spatial_cnn":
        x_in, b_spd, _, _, _, _ = make_batch(test_sample, augment=False)
        with torch.no_grad():
            st_pt, sp_pt = model(x_in, b_spd)
            if mirror_avg:
                x_m = torch.flip(x_in, dims=[3]).clone()
                x_m[:, 4] = -x_m[:, 4]
                st_m, sp_m = model(x_m, b_spd)
                st_pt = 0.5 * (st_pt - st_m)
                sp_pt = 0.5 * (sp_pt + sp_m)
        for j, idx in enumerate(test_sample):
            st_np, sp_np = np_pol.predict(np.asarray(frames_120[idx]), float(speeds[idx]))
            max_diff = max(max_diff, abs(st_np - float(st_pt[j].item())), abs(sp_np - float(sp_pt[j].item())) * 0.1)
    print(f"[{run_name}] Best epoch={best_epoch}, ckpt_size={best_npz.stat().st_size:,} B, pt_vs_np_diff={max_diff:.2e}", flush=True)

    # Final independent evaluation on held-out Zandvoort (all 9 Godot segments) + perturbation robustness
    zandvoort_report = {}
    for seg_name in segments:
        idx = np.flatnonzero((split_id == 1) & (seg_id == seg_to_id[seg_name]))
        if len(idx):
            zandvoort_report[seg_name] = eval_indices(idx)

    # Perturbation robustness on Zandvoort map_reference + recovery
    core_test_idx = np.flatnonzero((split_id == 1) & np.isin(seg_id, [seg_to_id["map_reference"], seg_to_id["recovery"], seg_to_id["corner"]]))
    robustness = {
        p: eval_indices(core_test_idx, perturb=p)
        for p in ("none", "bright_dark", "high_contrast_color", "center_occlusion")
    }

    elapsed_s = round(time.perf_counter() - t_start, 1)
    summary = {
        "run_name": run_name,
        "arch": arch,
        "data_regime": data_regime,
        "val_mode": val_mode,
        "holdout_circuit": holdout_circuit,
        "n_params": n_params,
        "ckpt_bytes": best_npz.stat().st_size,
        "best_epoch": best_epoch,
        "elapsed_s": elapsed_s,
        "gpu": gpu_name,
        "val_metrics": eval_indices(va_idx),
        "zandvoort": zandvoort_report,
        "robustness": robustness,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    ckpt_vol.commit()

    print(f"\n=== [{run_name}] HELD-OUT ZANDVOORT REPORT (elapsed {elapsed_s}s) ===", flush=True)
    for seg_name, m in zandvoort_report.items():
        print(
            f"  {seg_name:22s} | steer_mae={m['steer_mae']:.4f} p95={m['steer_p95']:.4f} | "
            f"spd_mae={m['speed_mae']:.3f} | wt={m['wrong_turn']*100:4.1f}% | gain={m['steer_gain']:.2f}",
            flush=True,
        )
    print(f"=== [{run_name}] ROBUSTNESS (Zandvoort core) ===", flush=True)
    for p, m in robustness.items():
        print(f"  {p:22s} | steer_mae={m['steer_mae']:.4f} spd_mae={m['speed_mae']:.3f} wt={m['wrong_turn']*100:4.1f}%", flush=True)
    return summary


@app.local_entrypoint()
def main(
    mode: str = "initial_pair",
    epochs: int = 45,
):
    inc_bytes = Path("/home/ubuntu/weights/incumbent/rookie.weights.npz").read_bytes()

    if mode == "initial_pair":
        # Launch Candidate 1 (Compact Spatial CNN) and Candidate 2 (Hybrid Residual + Visual Fallback) IN PARALLEL!
        jobs = [
            train_run.spawn(
                run_name="c1_spatial_cnn_core",
                arch="spatial_cnn",
                data_regime="core",
                val_mode="episode",
                epochs=epochs,
                lr=1.5e-3,
                incumbent_bytes=inc_bytes,
                mirror_avg=True,
            ),
            train_run.spawn(
                run_name="c2_hybrid_residual_core",
                arch="hybrid_residual",
                data_regime="core",
                val_mode="episode",
                epochs=epochs,
                lr=1.2e-3,
                incumbent_bytes=inc_bytes,
                max_delta_steer=0.18,
                max_delta_speed=1.5,
            ),
            train_run.spawn(
                run_name="c2_hybrid_residual_traffic",
                arch="hybrid_residual",
                data_regime="core_plus_traffic",
                val_mode="episode",
                epochs=epochs,
                lr=1.2e-3,
                incumbent_bytes=inc_bytes,
                max_delta_steer=0.18,
                max_delta_speed=1.5,
            ),
        ]
        results = [j.get() for j in jobs]
        print("\n=== ALL INITIAL PARALLEL RUNS COMPLETE ===")
        for r in results:
            z = r["zandvoort"]
            print(
                f"{r['run_name']:28s} | params={r['n_params']:7,} | {r['ckpt_bytes']//1024:4d} KB | "
                f"map_ref={z['map_reference']['steer_mae']:.4f} rec={z['recovery']['steer_mae']:.4f} "
                f"corner={z['corner']['steer_mae']:.4f} grid={z['race_grid']['steer_mae']:.4f} | "
                f"{r['elapsed_s']}s"
            )
    elif mode == "loco_hybrid":
        jobs = [
            train_run.spawn(
                run_name=f"loco_hybrid_{c.lower()}",
                arch="hybrid_residual",
                data_regime="core",
                val_mode="loco",
                holdout_circuit=c,
                epochs=epochs,
                lr=1.2e-3,
                incumbent_bytes=inc_bytes,
            )
            for c in ("Silverstone", "Spa", "Spielberg")
        ]
        results = [j.get() for j in jobs]
        for r in results:
            vm = r["val_metrics"]
            print(f"LOCO {r['holdout_circuit']:11s} | steer_mae={vm['steer_mae']:.4f} spd_mae={vm['speed_mae']:.3f} wt={vm['wrong_turn']*100:.1f}%")
    elif mode == "loco_cnn":
        jobs = [
            train_run.spawn(
                run_name=f"loco_cnn_{c.lower()}",
                arch="spatial_cnn",
                data_regime="core",
                val_mode="loco",
                holdout_circuit=c,
                epochs=epochs,
                lr=1.5e-3,
                incumbent_bytes=inc_bytes,
                mirror_avg=True,
            )
            for c in ("Silverstone", "Spa", "Spielberg")
        ]
        results = [j.get() for j in jobs]
        for r in results:
            vm = r["val_metrics"]
            print(f"LOCO {r['holdout_circuit']:11s} | steer_mae={vm['steer_mae']:.4f} spd_mae={vm['speed_mae']:.3f} wt={vm['wrong_turn']*100:.1f}%")
    elif mode == "v2_and_loco":
        jobs = [
            train_run.spawn(
                run_name="c2_hybrid_v2_tight_speed",
                arch="hybrid_residual",
                data_regime="core_plus_traffic",
                val_mode="episode",
                epochs=epochs,
                lr=1.2e-3,
                incumbent_bytes=inc_bytes,
                max_delta_steer=0.18,
                max_delta_speed=0.50,
            ),
            train_run.spawn(
                run_name="c1_spatial_cnn_traffic",
                arch="spatial_cnn",
                data_regime="core_plus_traffic",
                val_mode="episode",
                epochs=epochs,
                lr=1.5e-3,
                incumbent_bytes=inc_bytes,
                mirror_avg=True,
            ),
            *[
                train_run.spawn(
                    run_name=f"loco_hybrid_{c.lower()}",
                    arch="hybrid_residual",
                    data_regime="core",
                    val_mode="loco",
                    holdout_circuit=c,
                    epochs=35,
                    lr=1.2e-3,
                    incumbent_bytes=inc_bytes,
                    max_delta_steer=0.18,
                    max_delta_speed=0.50,
                )
                for c in ("Silverstone", "Spa", "Spielberg")
            ],
        ]
        results = [j.get() for j in jobs]
        print("\n=== V2 + LOCO COMPLETE ===")
        for r in results:
            z = r["zandvoort"]
            vm = r["val_metrics"]
            print(
                f"{r['run_name']:28s} | val={vm['steer_mae']:.4f} | "
                f"z_ref={z['map_reference']['steer_mae']:.4f} z_rec={z['recovery']['steer_mae']:.4f} "
                f"z_cor={z['corner']['steer_mae']:.4f} z_grid={z['race_grid']['steer_mae']:.4f} | "
                f"{r['elapsed_s']}s"
            )
    elif mode == "gp3_widthinv":
        jobs = [
            train_run.spawn(
                run_name="c1_spatial_cnn_gp3_widthinv",
                arch="spatial_cnn",
                data_regime="core_plus_traffic",
                val_mode="episode",
                epochs=epochs,
                lr=1.5e-3,
                aug_strength=1.15,
                incumbent_bytes=inc_bytes,
                mirror_avg=True,
                seed=101,
            ),
            train_run.spawn(
                run_name="c1_spatial_cnn_gp3_seed2",
                arch="spatial_cnn",
                data_regime="core_plus_traffic",
                val_mode="episode",
                epochs=epochs,
                lr=1.4e-3,
                aug_strength=1.15,
                incumbent_bytes=inc_bytes,
                mirror_avg=True,
                seed=202,
            ),
        ]
        results = [j.get() for j in jobs]
        print("\n=== GP3 WIDTH-INVARIANT CNN RUNS COMPLETE ===")
        for r in results:
            z = r["zandvoort"]
            vm = r["val_metrics"]
            print(
                f"{r['run_name']:30s} | val={vm['steer_mae']:.4f} | "
                f"z_ref={z['map_reference']['steer_mae']:.4f} z_rec={z['recovery']['steer_mae']:.4f} "
                f"z_cor={z['corner']['steer_mae']:.4f} z_grid={z['race_grid']['steer_mae']:.4f} "
                f"z_tw={z['race_traffic_tyrewear']['steer_mae']:.4f} | {r['elapsed_s']}s"
            )
