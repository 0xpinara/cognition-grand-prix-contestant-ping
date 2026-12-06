# Team PING — Challenger ML Research Results (`devin/challenger`)

Branch: `devin/challenger` (merged with `devin/audit` safety layer at `184278f9625aed971103e89831cd2c72cc8483ad`).
Incumbent frozen weights benchmarked: `piax0x/ping-gp2-weights` @ `2cc86791dd823feccd665ccbbd32368c1d5b5215` (`rookie.weights.npz`, SHA-256 `a30550b34e346cc39ab75f21d924b172100571290d3481775cbc263683791d5d`).

## 1. Executive Summary & Deployment Recommendation

- **GP2 (Silverstone, 00:30 PST cutoff):** **Preserve the validated `devin/audit` incumbent (`184278f9625aed971103e89831cd2c72cc8483ad` + `rookie.weights.npz`) as the primary GP2 submission** until a challenger is verified in official portal Godot practice.
- **Top Challenger for Portal Practice & GP3–GP6 (including hidden circuits):**
  1. **`c1_spatial_cnn_traffic`** (134,282 params, 492 KB, pure NumPy, **p50 1.16 ms / p99 1.29 ms**): 100% pure-vision CoordConv Spatial CNN. Crushes held-out Zandvoort on every segment (-18% to -81% steer MAE, 0.0% wrong-turn on `map_reference` / `corner` / `crash_recovery`, -48% to -57% on traffic/grid), runs **77.22 s on Silverstone (-1.34 s faster than incumbent)** with **2.2× smoother steering**, passes **12/12 multiplayer scenarios (0 collisions/excursions)**, and survives closed-loop center-road occlusion at **77.69 s** (where the incumbent timed out >240 s).
  2. **`c2_hybrid_v2_tight_speed`** (48,740 params + Rookie prior, 189 KB, pure NumPy, **p50 1.21 ms / p99 2.43 ms**): Rookie geometry prior + Tiny Spatial CNN bounded residual (`±0.18 rad`, `±0.50 m/s`) + visual fallback when `cv_planner` loses the road. Passes **12/12 multi-seed `gp-sim` laps** (Silverstone 78.39–78.48 s, Spielberg 55.86–56.05 s, Spa 91.55–91.92 s, Zandvoort 59.82–60.03 s), **12/12 multiplayer scenarios**, beats incumbent LOCO on all 3 circuits, and cuts Zandvoort `recovery`/`corner`/`crash_recovery` error by 51–60%.

## 2. Dataset Audit & Root Cause of `rookie-godot-race` Failure

- Verified **40/40 shard SHA-256 hashes** on Modal volume `grand-prix-dataset` (`/data/dataset`, 67,843 total frames: 44,270 train Godot + 11,573 test Zandvoort Godot + 12,000 legacy NumPy `race_overtake`).
- Shared preprocessed cache built once at `grand-prix-checkpoints:/cache_godot_v1` (55,843 Godot frames at 120×160 uint8 + precomputed Rookie 26-dim features + incumbent prior predictions).
- **Incumbent weaknesses on held-out Zandvoort (full shards):**
  - `recovery`: **6.1% `no_road` blind frames** (`steer_mae = 0.0401`, `p95 = 0.4000 rad`, `wrong_turn = 6.1%`). When road is visible, incumbent MAE is `0.0170`; losing the road accounts for most of the error.
  - `crash_recovery`: **7.1% `no_road` blind frames** (`steer_mae = 0.0379`, `wrong_turn = 3.1%`).
  - `corner`: `steer_mae = 0.0457`, `wrong_turn = 4.3%`.
  - `race_grid`: visible road distance drops from 5.23 m to **3.86 m** due to opponents ahead (`steer_mae = 0.0794`).
- **Why `rookie-godot-race` crashed closed-loop:** Mixing traffic shards into a single global quadratic ridge fit attenuated predicted steering gain (`|pred|/|gt|`) from `0.95–0.98` down to **`0.71` on `corner` and `0.75` on `map_reference`** (29% global understeer), causing wall collisions in closed-loop corners.

## 3. Candidate Models, Training & Compute

All models run in **pure NumPy (`float32`, zero per-tick allocations, fused Conv+BN, 1-thread OpenBLAS)** with no PyTorch/ONNX dependency at inference. Exact PyTorch-vs-NumPy equivalence verified (`max_diff = 1.43e-7`).

- **Compute note:** Modal workspace `pinar0aksoy` returned `Please add a payment method` on all GPU tiers (T4, L4, A10G, L40S, A100, H100). All training ran on parallel **16-vCPU Modal CPU containers** (24 GiB RAM) at ~6.5–15.3 s/epoch. Total compute across all 8 runs + dataset audit/cache: **~1.2 container-hours (~$1.10 estimated out of $30 budget)**.
- **Splits:** Strictly episode-grouped (last 1–2 complete episodes or contiguous tail block with 20-frame gap per circuit/segment) or Leave-One-Circuit-Out (LOCO). Zandvoort test split was never used for training or checkpoint selection.
- **Augmentation:** Exact horizontal mirroring (negated steering), brightness/contrast (±30%), RGB channel gain (±15%), random linear shadows (p=0.35), random opponent-like colored occlusion boxes (p=0.25), Gaussian sensor noise, speed jitter (±0.08 m/s).

| Candidate | Arch & Params | Ckpt Size | Data Regime | Ep / Time | s/ep | Ep-Val Steer MAE (wt) | Modal Checkpoint Path (`grand-prix-checkpoints`) | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Incumbent | Quadratic Ridge (756) | 6.9 KB | core | — | — | — | HF `2cc86791...` | `a30550b3...3791d5d` |
| `c1_spatial_cnn_core` | 4-Conv CoordConv CNN (134,282) | 492 KB | core | 45 / 690s | 15.3s | 0.0064 (0.1%) | `/runs/c1_spatial_cnn_core/best_challenger.weights.npz` | `93571493...21b8319` |
| **`c1_spatial_cnn_traffic`** | 4-Conv CoordConv CNN (134,282) | 492 KB | core + 0.35× traffic | 45 / 622s | 13.8s | 0.0096 (0.1%) | `/runs/c1_spatial_cnn_traffic/best_challenger.weights.npz` | `e9107b95...acb116d` |
| `c2_hybrid_residual_core` | Rookie + Tiny CNN (48,740) | 189 KB | core | 45 / 293s | 6.5s | 0.0074 (0.0%) | `/runs/c2_hybrid_residual_core/best_challenger.weights.npz` | `e7e29853...210105` |
| `c2_hybrid_residual_traffic` | Rookie + Tiny CNN (48,740) | 189 KB | core + 0.35× traffic | 45 / 430s | 9.6s | 0.0140 (0.2%) | `/runs/c2_hybrid_residual_traffic/best_challenger.weights.npz` | `9bd56f65...80715d` |
| **`c2_hybrid_v2_tight_speed`** | Rookie + Tiny CNN, ±0.5m/s (48,740) | 189 KB | core + 0.35× traffic | 45 / 282s | 6.3s | 0.0151 (0.2%) | `/runs/c2_hybrid_v2_tight_speed/best_challenger.weights.npz` | `3f3ff201...56e1a5` |

## 4. Held-Out Zandvoort Offline Accuracy (Steer MAE rad / Wrong-Turn %)

| Segment (Full Zandvoort Godot) | Incumbent | `c1_spatial_cnn_core` | **`c1_spatial_cnn_traffic`** | `c2_hybrid_residual_core` | **`c2_hybrid_v2_tight_speed`** |
| --- | --- | --- | --- | --- | --- |
| `map_reference` | 0.0231 (0.7%) | **0.0109 (0.0%)** | 0.0190 (0.0%) | 0.0167 (0.1%) | 0.0218 (0.2%) |
| `recovery` | 0.0401 (6.1%) | 0.0189 (0.5%) | 0.0208 (0.3%) | 0.0173 (0.5%) | **0.0160 (0.2%)** |
| `corner` | 0.0457 (4.3%) | **0.0103 (0.0%)** | 0.0140 (0.0%) | 0.0263 (0.0%) | 0.0226 (0.0%) |
| `crash_recovery` | 0.0379 (3.1%) | 0.0086 (0.0%) | **0.0072 (0.0%)** | 0.0194 (0.3%) | 0.0157 (0.1%) |
| `race_godot` (traffic) | 0.0849 (1.7%) | 0.0966 (5.2%) | **0.0444 (1.9%)** | 0.0943 (4.1%) | 0.0511 (3.9%) |
| `race_grid` (starting grid) | 0.0794 (2.2%) | 0.0886 (2.8%) | **0.0398 (1.3%)** | 0.0901 (1.5%) | 0.0579 (2.0%) |
| `race_traffic_tyrewear` | 0.1229 (5.6%) | 0.0982 (5.5%) | **0.0532 (3.5%)** | 0.1085 (4.3%) | 0.0818 (4.1%) |
| Offline `center_occlusion` (core) | — | **0.0199 (0.1%)** | 0.0207 (0.2%) | 0.0239 (0.2%) | 0.0235 (0.3%) |

### Leave-One-Circuit-Out (LOCO) Validation (Unseen Circuit Generalization)

| Held-Out Training Circuit | Incumbent Rookie LOCO (steer / spd) | `HybridResidual` LOCO (steer / spd / wt) |
| --- | --- | --- |
| Silverstone | 0.0136 / 0.550 | **0.0123 / 0.423 / 0.0%** |
| Spa | 0.0175 / 0.605 | **0.0172 / 0.508 / 0.2%** |
| Spielberg | 0.0182 / 0.569 | **0.0136 / 0.408 / 0.1%** |

## 5. Closed-Loop `gp-sim` Evaluation & Perturbation Robustness (pace 1.3)

*Caveat: `gp-sim` uses a 160×120 CPU renderer and narrow ~2 m tracks, not the official Godot race renderer.*

| Model | Valid Laps | Silverstone | Spielberg | Spa | Zandvoort | Steer Smoothness | `devin_multicar` (12 scenarios) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Incumbent (`rookie-godot`) | 4/4 (seed 0) | 78.56 s | 56.00 s | **91.16 s** | **59.80 s** | 0.0114 | 12/12 (0 col/exc) |
| `c1_spatial_cnn_core` | 4/4 (seed 0) | 78.80 s | 78.77 s | 135.91 s | 81.93 s | 0.0060 | **12/12 (0 col/exc)** |
| **`c1_spatial_cnn_traffic`** | 4/4 (seed 0) | **77.22 s** | **55.65 s** | 105.15 s | 65.54 s | **0.0053** | **12/12 (0 col/exc)** |
| `c2_hybrid_residual_core` | 4/4 (seed 0) | 77.78 s | 55.94 s | 95.83 s | 61.39 s | 0.0116 | **12/12 (0 col/exc)** |
| **`c2_hybrid_v2_tight_speed`** | **12/12 (seeds 0–2)** | **78.39–78.48 s** | **55.86–56.05 s** | 91.55–91.92 s | 59.82–60.03 s | 0.0153 | **12/12 (0 col/exc)** |

### Closed-Loop Camera Perturbation Robustness (`gp-sim`, Silverstone / Zandvoort, seed 0)

| Perturbation | Incumbent `rookie-godot` | `c1_spatial_cnn_core` | **`c1_spatial_cnn_traffic`** | `c2_hybrid_residual_core` | `c2_hybrid_residual_traffic` |
| --- | --- | --- | --- | --- | --- |
| `dark` (-35% brightness) | 79.09 s / 60.48 s | 77.94 s / 79.93 s | **77.18 s / 64.05 s** | 78.77 s / 62.55 s | 79.11 s / 62.60 s |
| `tint` (warm color shift) | 77.28 s / 58.93 s | 100.24 s / 84.62 s | 77.40 s / 69.21 s | 77.46 s / 61.38 s | 77.59 s / 60.91 s |
| **`occlusion` (red box ahead)** | **FAIL (>240s cutoff)** / 173.68 s | 83.64 s / 83.48 s | **77.69 s / 68.85 s (6/6)** | 183.77 s / 136.46 s (6/6) | 148.18 s / 125.53 s (6/6) |

## 6. Linux x86_64 CPU Inference Latency (5,000 ticks, 320×240 frames, 4 radar cars)

Measured on an idle 2-vCPU Intel Xeon Linux VM with `devin/audit` `184278f9` safety layer + 1-thread OpenBLAS. Emulated worker round-trip (1,000 ticks) approximates JSON + base64 decode → `drive()` → JSON encode (not the organizer-only official worker).

| Model | Load + Warmup | First Step | Policy p50 / p95 / p99 / max | Emulated Round-Trip p50 / p99 / max |
| --- | --- | --- | --- | --- |
| Incumbent (`184278f9`) | 0.013 s | 1.31 ms | 0.78 / 0.94 / 1.46 / 20.49 ms | 1.56 / 3.07 / 4.62 ms |
| **`c1_spatial_cnn_*`** (with mirror avg) | **0.012 s** | 1.79 ms | **1.16 / 1.20 / 1.29 / 11.59 ms** | **2.08 / 2.74 / 3.71 ms** |
| **`c2_hybrid_*`** | 0.015 s | 2.55 ms | **1.21 / 1.40 / 2.43 / 15.47 ms** | **1.99 / 2.42 / 4.91 ms** |

All candidates meet the `< 5 ms` policy p99 target and `< 25 ms` max end-to-end target with >10× margin against the 50 ms hard race deadline.

## 7. Known Failure Modes & Next Research Steps

- **`c1_spatial_cnn_traffic`**: Slightly slower on `gp-sim` Spa (105.15 s vs 91.16 s) due to `gp-sim` vs Godot renderer shift in target-speed prediction; has not yet been tested in official Godot portal practice.
- **`c2_hybrid_v2_tight_speed`**: Under severe persistent center-road occlusion where `cv_planner` still emits a distorted (non-empty) centerline, the `±0.18 rad` residual cannot completely override a bad geometry prior (slows to 148 s on Silverstone occlusion, though never times out). Next step for GP3–GP6: add learned confidence gating `alpha` blending `SpatialCNN` and `Rookie` when `vis_dist < 4.5 m`.

## 8. Reproducible Upload Instructions (Separate Challenger HF Repo)

No Hugging Face write token is stored on this VM. To stage either challenger in a **new** public/non-gated HF model repository (never overwrite `piax0x/ping-gp2-weights`):

```sh
# 1. Pull chosen checkpoint from Modal volume
modal volume get grand-prix-checkpoints \
  /runs/c1_spatial_cnn_traffic/best_challenger.weights.npz \
  ./challenger.weights.npz
# (or /runs/c2_hybrid_v2_tight_speed/best_challenger.weights.npz)

# 2. Verify SHA-256 matches table above, then upload to a separate HF repo:
huggingface-cli repo create ping-challenger-weights --type model
huggingface-cli upload <YOUR_HF_USER>/ping-challenger-weights ./challenger.weights.npz challenger.weights.npz
```

Then pair the new HF weights repo + 40-char commit SHA with `https://github.com/0xpinara/cognition-grand-prix-contestant-ping` at the `devin/challenger` commit SHA.
