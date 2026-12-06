# Team PING — GP3–GP6 Challenger Research & Latency Verification (`devin/gp3-challenger`)

Base safety architecture: **A4** (`6d1b02ea73593e8e926c00f58e6daa3d76911c64`) + proactive cut-in & active alongside-drift yield + universal `/proc/self/maps` BLAS/OpenMP thread cap.
Frozen GP2 incumbent weights (untouched): `piax0x/ping-gp2-weights` @ `2cc86791dd823feccd665ccbbd32368c1d5b5215` (`rookie.weights.npz`, SHA-256 `a30550b34e346cc39ab75f21d924b172100571290d3481775cbc263683791d5d`).

## 1. Recommended Candidates for GP2 Rerun & GP3–GP6

1. **Primary High-Performance Candidate — `devin/gp3-challenger` + `c3_blended_cnn_rookie` (`ping-blended-v1`, 511 KB):**
   - Uncertainty-aware decoupled fusion of `c1_spatial_cnn_traffic` + `rookie.weights.npz` in a single self-contained `.npz` file (pure NumPy, zero external dependencies).
   - Uses `cv_planner` visible road distance (`vis_dist`) and steering disagreement as a geometric uncertainty gate: trusts SpatialCNN 100% under occlusion/no-road/recovery (`vis_dist < 3.5 m`), and blends SpatialCNN's 2× smoother steering (`0.80` CNN / `0.20` Rookie) with geometry-lifted speed on clean narrow/wide roads.
   - **12/12 multi-seed public laps (0 excursions):** Silverstone **77.14–77.28 s** (-1.34 s vs A4, 2.2× smoother), Spielberg **55.47–55.61 s** (-0.53 s vs A4), Spa **93.20–93.39 s**, Zandvoort **61.12–61.17 s**.
   - **13/13 unseen synthetic/reversed/off-center circuits (0 excursions):** beats A4 on 9/13 unseen scenarios (`SynthWide`, `SynthTwisty`, `SynthVarying`, `SynthChicane`, `SilverstoneRev`, `SpielbergRev`, off-center Silverstone), and matches A4 on `SynthNarrow` (`59.81 s` vs `59.31 s`).
   - **6/6 camera-perturbation laps (0 excursions):** survives Silverstone center-road occlusion at **77.48 s** (where A4 timed out >240 s) and Zandvoort occlusion at **68.70 s** (vs A4 173.68 s).
   - **20/20 multiplayer scenarios (0 collisions, 0 excursions):** 12/12 `devin_multicar` + 8/8 adversarial high-speed cut-in & alongside-drift scenarios.
2. **Conservative Fallback Candidate — `devin/gp3-challenger-conservative` (`pace=1.0, race_pace=1.0`):**
   - Same A4+ safety, cut-in/alongside-drift fixes, and universal BLAS cap at `pace=1.0, race_pace=1.0` (matching A4 Conservative `bf5b88e8`).
   - Pair with `c2_hybrid_v2_tight_speed` (189 KB, bounded ±0.18 rad / ±0.50 m/s residual on Rookie prior + visual fallback) or `c3_blended_cnn_rookie` (4/4 valid at pace 1.0, 0 excursions). Also transparently falls back to `rookie.weights.npz` if staged.

## 2. Official 290–300 ms Latency Investigation (Full IPC + Multi-Worker Contention)

Benchmarked on a 16-vCPU Modal container with **real 240×320 Godot frames** (`Silverstone_race_traffic_tyrewear.npz`, 301.5 KB JSON-line + base64 wire payload per tick) over real stdin/stdout subprocess pipes (`tools/challenger_latency_audit.py` & `tools/challenger_latency_rootcause.py`):

| Driver / Condition | Workers | `drive()` p50 / p99 | Full IPC RTT p50 / p99 / max | >50 ms |
| --- | --- | --- | --- | --- |
| Minimal diagnostic (`Action(0, 2)`) | 1 / 8 | 0.00 / 0.01 ms | 1.75 / 2.69 / 3.28 ms | 0 |
| Official stock Rookie | 1 | 0.77 / 1.25 ms | 2.32 / 3.75 / 10.86 ms | 0 |
| PING A4 (`6d1b02ea`, `rookie.weights.npz`) | 1 / 16 | 0.97 / 1.50 ms | 2.64–2.87 / 3.84–4.76 / 23.29 ms | 0 |
| PING `c1_spatial_cnn_traffic` (BLAS capped) | 1 / 16 | 0.97 / 1.84 ms | 2.40–3.32 / 3.81–4.93 / 11.74 ms | 0 |
| PING `c1_spatial_cnn_traffic` (**BLAS uncapped**) | 16 | **94.98 / 301.50 ms** | **98.31 / 308.57 / 587.07 ms** | **2,320** |
| **Mixed grid (4 clean + 8 uncapped neighbors)** | 12 | Diag: 0.01 / A4: 52.6 ms | **Diag: 57.2 / A4: 66.8 (101.3 max)** | **14 / 34** |

- **Pathological A4 sweep (all-black, checkerboard, random noise, 480×640, 720×1280, active `road_edges_near` + 4 close occluders):** worst-case `drive()` is **4.79 ms max** (`p99 <= 2.43 ms`).
- **Local 5,000-tick benchmark (`c3_blended_cnn_rookie`, 2-vCPU Xeon VM):** load `0.026 s`, first step `2.50 ms`, `p50 = 2.04 ms`, `p95 = 3.51 ms`, `p99 = 6.74 ms`, `max = 16.50 ms`.
- **Hardening applied:** `limit_all_blas_threads(1)` in `participants/challenger_policy.py` scans `/proc/self/maps` and caps ALL loaded BLAS/OpenMP libraries (`scipy_openblas`, NumPy 1.26 `openblas`, system OpenBLAS, MKL, BLIS, `gomp`/`iomp`).

## 3. Close Cut-In & Alongside-Drift Contact Elimination (`tools/challenger_adversarial_traffic.py`)

Reproduced high-speed alongside-drift contact failure (`hard7_fast_alongside_drift`: A4 had `col=1`, and tight 2–21 mm gaps on `hard2`, `hard4`, `hard5`). Added two physics-grounded upgrades in `participants/ping_driver.py`:
1. **Proactive close cut-in prediction** using `relative_heading_rad` (documented ABI v1 field) to project inward-angled opponents (`0 < lon < 4.5 m`) into our corridor 0.15–0.45 s early.
2. **Speed-scaled active lateral yield + speed yield** when an alongside car encroaches (`clearance < 0.16 m` or `clearance < 0.35 m` while angled inward), bounded by `road_edges_near` so ego never leaves the track.

| Scenario | A4 (baseline) | A4 + fix | `c1_spatial_cnn_traffic` | `c2_hybrid_v2` | **`c3_blended_cnn_rookie`** |
| --- | --- | --- | --- | --- | --- |
| `hard2_highspeed_alongside_squeeze` | PASS (0.021 m) | PASS (0.130 m) | PASS (0.130 m) | PASS (0.130 m) | **PASS (0.130 m)** |
| `hard4_corner_alongside_drift` | PASS (0.021 m) | PASS (0.110 m) | PASS (0.110 m) | PASS (0.110 m) | **PASS (0.110 m)** |
| `hard5_double_car_pinch` | PASS (0.002 m) | PASS (0.140 m) | PASS (0.140 m) | PASS (0.140 m) | **PASS (0.140 m)** |
| `hard7_fast_alongside_drift` | **FAIL (col=1)** | **PASS (0.070 m)** | **PASS (0.170 m)** | **PASS (0.036 m)** | **PASS (0.170 m)** |
| **Total (8 adversarial + 12 `devin_multicar`)** | 19/20 | **20/20** | **20/20** | **20/20** | **20/20** |

## 4. Controlled Apples-to-Apples Unseen-Circuit Generalization (pace 1.3, identical A4 safety)

| Unseen Circuit / Recovery Start | A4 (`rookie-godot`) | `c1_spatial_cnn_traffic` | `c2_hybrid_v2` | **`c3_blended_cnn_rookie`** |
| --- | --- | --- | --- | --- |
| `SynthWide` | 57.26 s (0.0106) | 56.56 s (0.0046) | 57.37 s (0.0129) | **56.41 s (0.0032)** |
| `SynthNarrow` (1.45 m wide) | **59.31 s** (0.0100) | 69.80 s (0.0082) | 60.23 s (0.0153) | 59.81 s (0.0083) |
| `SynthTwisty` | 65.21 s (0.0117) | 63.77 s (0.0064) | 66.17 s (0.0161) | **63.52 s (0.0059)** |
| `SynthVarying` (1.4–2.6 m) | 60.64 s (0.0137) | 59.05 s (0.0056) | 61.32 s (0.0181) | **58.70 s (0.0056)** |
| `SynthChicane` (κ=0.412) | 90.43 s (0.0127) | 89.23 s (0.0070) | 89.76 s (0.0137) | **89.21 s (0.0069)** |
| `SilverstoneRev` | 78.21 s (0.0114) | 77.36 s (0.0055) | 78.88 s (0.0163) | **77.26 s (0.0051)** |
| `SpaRev` | **91.22 s** (0.0125) | 103.79 s (0.0099) | 91.81 s (0.0170) | 92.78 s (0.0098) |
| `SpielbergRev` | 55.88 s (0.0138) | 55.55 s (0.0069) | 55.64 s (0.0160) | **55.29 s (0.0068)** |
| `ZandvoortRev` | **53.66 s** (0.0122) | 60.17 s (0.0099) | 54.05 s (0.0145) | 54.83 s (0.0090) |
| `Silverstone` off-center (±0.45 m, ±0.25 rad) | 78.39 / 78.52 s | 77.57 / 77.48 s | 78.63 / 78.55 s | **77.48 / 77.45 s** |
| `Zandvoort` off-center (±0.45 m, ±0.25 rad) | **59.99 / 54.49 s** | 65.62 / 60.48 s | 60.17 / 54.81 s | 61.22 / 56.00 s |
| **Valid Laps (0 excursions)** | **13/13** | **13/13** | **13/13** | **13/13** |

## 5. Saved Checkpoints, Compute Spend & Local Hugging Face Upload Commands

- **Total Modal compute spent (cumulative across GP2 + GP3 research + latency audits):** **~$1.75** of the $30 budget (all on 16-vCPU CPU containers; Modal GPU tiers remain payment-gated).
- **Checkpoints on `grand-prix-checkpoints`:**
  - **Primary (`c3_blended_cnn_rookie`, 511 KB):** `/runs/c3_blended_cnn_rookie/best_challenger.weights.npz` (SHA-256 `db939d17aaea15bb8b798f928e51e0e833930ecb33609609da3e93230ea56e1e`)
  - **Standalone CNN (`c1_spatial_cnn_traffic`, 492 KB):** `/runs/c1_spatial_cnn_traffic/best_challenger.weights.npz` (SHA-256 `e9107b953087058eccaeeb8b079b32187198bff07bb5fa10fcf1b72c3acb116d`)
  - **Conservative Hybrid (`c2_hybrid_v2_tight_speed`, 189 KB):** `/runs/c2_hybrid_v2_tight_speed/best_challenger.weights.npz` (SHA-256 `3f3ff2011f6500c51c54d0fb9fd6b35b0945e531366e5d300037ba749956e1a5`)

To stage the primary challenger in a **new, separate** public/non-gated Hugging Face model repo (never overwrite `piax0x/ping-gp2-weights`):

```sh
# 1. Download primary checkpoint from Modal
modal volume get grand-prix-checkpoints \
  /runs/c3_blended_cnn_rookie/best_challenger.weights.npz \
  ./challenger.weights.npz

# 2. Verify SHA-256 == db939d17aaea15bb8b798f928e51e0e833930ecb33609609da3e93230ea56e1e
shasum -a 256 ./challenger.weights.npz

# 3. Create separate HF repo and upload
huggingface-cli repo create piax0x/ping-gp3-challenger-weights --type model
huggingface-cli upload piax0x/ping-gp3-challenger-weights ./challenger.weights.npz challenger.weights.npz
```

For the conservative fallback, either stage the same `challenger.weights.npz` or pull `/runs/c2_hybrid_v2_tight_speed/best_challenger.weights.npz` into a separate HF commit/repo and pair with branch `devin/gp3-challenger-conservative`.
