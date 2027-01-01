# `mujoco-rl-release-gate`

**Sim-to-Sim Reality Gap & 8-Gate Hardware-Health Release Gate Bench for MuJoCo Quadruped RL Policies (Unitree Go1 / Google DeepMind `mujoco_playground`).**

A zero-hardware pre-flight certification harness that stress-tests any 50 Hz quadruped locomotion policy on a **500 Hz MuJoCo Unitree Go1** physics twin across injected control latency, low-friction epoxy floors, unmodeled payloads/CoM shifts, `14 mm` expansion-joint seams, IMU noise, and lateral shoves — catching both **tip-over failures** and **hidden hardware abuse** (FFT torque chatter, `I²R` winding thermals, actuator saturation, and foot slip).

---

## Live RL Showdown: Reward-Hacked `go1_naive_rl` vs. `go1_production_dr_rl`

Both policies were trained locally with the **exact same** `50 → 24 → 12` PMTG MLP architecture and ARS-V2t optimizer (`23.9 s` total on 8 CPU cores), then evaluated back-to-back on `warehouse_stress` (`μ = 0.35`, `30 ms` lag, `+2.0 kg` payload, `14 mm` amber seams, `70 N` shove, IMU noise):

| `go1_naive_rl` — **BLOCK (1/8)** *(Dive-Bomb Reward Hack)* | `go1_production_dr_rl` — **PASS (8/8)** *(DR + Hardware Reg.)* |
| :---: | :---: |
| ![Naive RL dive-bomb crash](docs/images/01_naive_rl_divebomb_crash.png) | ![Production DR RL warehouse seam clearance](docs/images/02_production_dr_rl_warehouse_seams.png) |
| **Collapses at `0.272 s`** (`7/7` in-ODD falls, `113.1°C` eq, `29.74%` sat) despite scoring **`9.57`** training reward! | **Survives cleanly at `+0.49 m/s`** (`0/7` falls, `44.3°C` eq, `0.19%` sat, `μ ≥ 0.20 / 130 N` ODD). |

![ARS-V2t Training Curves vs. 500 Hz Torque FFT Spectrum](docs/images/03_learning_curves_and_fft.svg)

---

## Unified 7-Policy Release Gate Scorecard

Full per-gate breakdown: **[`docs/RELEASE_SCORECARD.md`](docs/RELEASE_SCORECARD.md)** · Deep engineering analysis: **[`docs/SYSTEMS_POSTMORTEM.md`](docs/SYSTEMS_POSTMORTEM.md)**

| Policy | Type | Verdict | Gates | Nom `vx` | Falls | `>15 Hz` Chatter | Eq Temp | Sat % | Certified ODD (`μ` / Lag / Load / Shove) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `smooth_trot_baseline` | Hand-tuned trot | **PASS** | `8/8` | `+0.23 m/s` | `0/7` | `3.5%` | `47.0°C` | `0.38%` | `μ≥0.35 / 50 ms / +4.5 kg / 100 N` |
| `vibrating_penguin_hack` | Zero-fall chatter bug | **BLOCK** | `3/8` | `-0.02 m/s` | `0/7` | **`57.8%`** | `59.3°C` | `0.59%` | `NONE` |
| `fragile_high_gain_sim` | High-gain latency cliff | **BLOCK** | `3/8` | `+0.22 m/s` | `4/7` | `7.7%` | `73.5°C` | `9.65%` | `μ≥0.85 / 10 ms / +4.5 kg / 0 N` |
| `go1_naive_ppo` | **Real GPU PPO (GDM, 20M)** | **BLOCK** | `4/8` | **`+0.68 m/s`** | `0/7` | **`27.4%`** | **`78.8°C`** | **`12.76%`** | `NONE` *(passes G1–G4, fails ALL C1–C4!)* |
| `go1_production_dr_ppo` | **Real GPU PPO (GDM, 40M)** | **BLOCK** | `5/8` | **`+0.00 m/s`** | `0/7` | **`50.0%`** | `35.1°C` | `0.12%` | `NONE` *(Cowardly Statue freeze hack)* |
| `go1_naive_rl` | **Real RL (ARS-V2t)** | **BLOCK** | `1/8` | `+1.54 m/s` *(FELL)* | **`7/7`** | `8.8%` | **`113.1°C`** | **`29.74%`** | `NONE` |
| `go1_production_dr_rl` | **Real RL (ARS-V2t DR)** | **PASS** | `8/8` | **`+0.49 m/s`** | `0/7` | **`3.3%`** | **`44.3°C`** | **`0.19%`** | **`μ≥0.20 / 50 ms / +4.5 kg / 130 N`** |

---

## Architecture Overview

```text
   ┌────────────────────────────────┐      ┌─────────────────────────────────┐
   │  Local ARS-V2t (rl_trainer.py) │      │  Colab GPU PPO (mujoco_playgnd) │
   │  50-dim PMTG MLP (8 CPU cores) │      │  48-dim JAX/MJX Brax PPO → .npz │
   └───────────────┬────────────────┘      └────────────────┬────────────────┘
                   └───────────────────┬────────────────────┘
                                       ▼
                ┌──────────────────────────────────────────────┐
                │  MujocoPlaygroundMLPPolicy (.npz, NumPy)     │
                │  50 Hz policy clock · optional lpf_alpha     │
                └──────────────────────┬───────────────────────┘
                                       ▼
                ┌──────────────────────────────────────────────┐
                │  Go1EvalSim (500 Hz MuJoCo Physics Twin)     │
                │  Injectors: lag, μ, payload+CoM, 14mm seams, │
                │  IMU noise, lateral shoves (priority="2")    │
                └──────────────────────┬───────────────────────┘
                                       ▼
                ┌──────────────────────────────────────────────┐
                │  ReleaseGateEvaluator (G1–G4, C1–C4 + ODD)   │
                │  FFT >15 Hz · I²R T_eq · Sat % · Slip ·      │
                │  4-Axis Cliff Sweeps → JSON / MD / HTML SVG  │
                └──────────────────────────────────────────────┘
```

### Automated 8-Gate Release Criteria (`G1–G4`, `C1–C4`)

| Gate | Criterion | Release Threshold | Failure Mode Caught |
| :--- | :--- | :---: | :--- |
| `G1` | Nominal Locomotion Competence | `vx >= 0.15 m/s`, `0` falls | Cowardly-statue freeze hacks |
| `G2` | In-ODD Fall Rate (7 scenarios) | `0%` falls | Broad sim-to-real fragility |
| `G3` | Transport Latency Stability (20/30 ms) | `0/2` falls | Unsmoothed high-gain phase-margin collapse |
| `G4` | 14 mm Warehouse Seam Clearance | `>= 70%` nominal `vx` | Low-clearance toe-drag tripping/stalling |
| `C1` | Torque FFT Chatter (`>15 Hz`) | `<= 15.0%` power | "Vibrating Penguin" gear-pitting buzz |
| `C2` | `I²R` Continuous Thermal Envelope | `<= 6.2 A` RMS & `<= 75°C` eq | Winding overheat under continuous duty |
| `C3` | Actuator Torque Saturation Duty | `<= 2.0%` ticks `>=98%` limit | Joint-limit slamming & headroom exhaustion |
| `C4` | Foot Slip & 50 Hz Action Smoothness | `<= 0.08 m/s` & `<= 12.0 rad/s` | Pad scuffing & jerky command streams |

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install mujoco numpy pillow pytest
.venv/bin/pip install --no-deps -e .

# 1. Run full verification suite (Milestones 1–4)
.venv/bin/pytest -v

# 2. Watch ALL 4 real RL policies (Colab GPU PPO + Local ARS) live in 3D MuJoCo (macOS: use mjpython)
.venv/bin/mjpython scripts/demo_rl_showdown.py --viewer --ppo

# 3. Re-run the unified 7-policy 8-gate certifier + 4-axis ODD cliff sweeps (~7.5 s)
.venv/bin/python scripts/run_release_gate.py --include-trained \
  --checkpoint policies/go1_naive_ppo.npz \
  --checkpoint policies/go1_production_dr_ppo.npz
# Exports outputs/milestone2/{release_gate_report.json, RELEASE_SCORECARD.md, release_dashboard.html}

# 4. Re-train both RL policies locally via parallel ARS-V2t (~24 s on 8 cores)
.venv/bin/python scripts/train_local_rl.py

# 5. Milestone 1 demo: Smooth Trot vs. Vibrating Penguin chatter hack
.venv/bin/mjpython scripts/demo_milestone1.py --viewer
```

**Interactive 3D Viewer Controls (`--viewer`):** Starts **paused at `t = 0.00 s`** so nothing happens abruptly, with an on-screen HUD. Use **`SPACE`** to play/pause/replay, **`R`** or MuJoCo's left-panel **Reset** button to restart from `t = 0`, **`S`** to cycle slow-motion (`1.0x / 0.5x / 0.25x`), **`1–N` / `N` / `P`** to switch policies/episodes, and **`A`** (or `--autoplay`) to auto-play all episodes with a `1.5 s` countdown.

> **Note on Google Colab GPU PPO (`mujoco_playground`):** Open [`notebooks/train_go1_mujoco_playground.ipynb`](notebooks/train_go1_mujoco_playground.ipynb) in Colab (**T4 GPU**), train **Naive PPO** vs. **Production DR PPO** on `Go1JoystickFlatTerrain` (JAX/MJX + Brax), drop the exported `.npz` files into `policies/`, and run `scripts/run_release_gate.py --checkpoint policies/go1_naive_ppo.npz --checkpoint policies/go1_production_dr_ppo.npz`.

---

## Repository Structure

```text
mujoco-rl-release-gate/
├── assets/
│   ├── go1_eval_arena.xml                # 500 Hz arena, priority="2" floor & 14 mm amber seams
│   └── unitree_go1/                      # Official GDM mujoco_menagerie model (BSD-3-Clause)
├── docs/
│   ├── RELEASE_SCORECARD.md              # Full 5-policy gate-by-gate certification report
│   ├── SYSTEMS_POSTMORTEM.md             # Failure-mode taxonomy, MuJoCo bugs & sim-to-real plan
│   └── images/                           # Curated showdown renders & learning/FFT SVG chart
├── notebooks/
│   └── train_go1_mujoco_playground.ipynb # Colab T4 GPU JAX/MJX Brax PPO notebook
├── policies/
│   ├── go1_naive_ppo.npz                 # Colab T4 GPU PPO: 20M steps, G1-G4 pass / C1-C4 block (4/8)
│   ├── go1_production_dr_ppo.npz         # Colab T4 GPU PPO: 40M steps, Cowardly Statue freeze (5/8)
│   ├── go1_naive_rl.npz                  # Local ARS-V2t dive-bomb reward hack (BLOCK 1/8)
│   └── go1_production_dr_rl.npz          # Local ARS-V2t DR policy (PASS 8/8)
├── scripts/
│   ├── demo_milestone1.py                # Smooth Trot vs. Vibrating Penguin 3D demo
│   ├── demo_rl_showdown.py               # Live 3D RL showdown + showcase image/SVG exporter
│   ├── run_release_gate.py               # Automated 8-gate certifier & ODD sweep CLI
│   └── train_local_rl.py                 # Parallel ARS-V2t trainer CLI
├── src/mujoco_rl_release_gate/
│   ├── brax_export.py                    # Flax/Brax PPO -> portable 48-dim .npz exporter
│   ├── config.py                         # Go1HardwareSpec & StressScenario dataclasses
│   ├── policies.py                       # Baselines + 48/50-dim MujocoPlaygroundMLPPolicy
│   ├── release_gate.py                   # G1–G4 / C1–C4 metrics, FFT, T_eq, ODD sweeps
│   ├── rl_trainer.py                     # Parallel ProcessPoolExecutor ARS-V2t trainer
│   └── sim.py                            # 500 Hz Go1EvalSim twin + reality-gap injectors
└── tests/
    └── test_milestone{1,2,3,4}.py        # End-to-end physics, gate, RL & repo hygiene tests
```

## Milestone Checklist

- [x] **Milestone 1:** 500 Hz Unitree Go1 evaluation arena (`priority="2"` contact fix), 50 Hz policy wrapper with reality-gap injectors, FFT/thermal telemetry, and `.npz` MLP loader.
- [x] **Milestone 2:** Automated 8-Gate Release Certification Engine, 3-policy diagnostic validation, 4-axis ODD cliff sweeps, and standalone SVG HTML dashboard.
- [x] **Milestone 3:** Real RL policy training — local parallel ARS-V2t trainer (`go1_naive_rl` vs. `go1_production_dr_rl` `.npz` checkpoints) + Colab `mujoco_playground` Brax PPO notebook & exporter.
- [x] **Milestone 4:** Live 3D RL showdown script, curated showcase renders & vector chart, unified 5-policy scorecard, flagship Systems Postmortem, and public GitHub release.

## License & Asset Attribution

- **Code & Documentation:** [Apache License 2.0](LICENSE) — Copyright 2026 Sajal Kumar.
- **Robot Model (`assets/unitree_go1/`):** Sourced from Google DeepMind’s [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) under the BSD-3-Clause License (see [`assets/unitree_go1/LICENSE`](assets/unitree_go1/LICENSE)).
