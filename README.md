# `mujoco-rl-release-gate`

**Sim-to-Sim Reality Gap & Hardware-Health Release Gate Bench for MuJoCo Quadruped RL Policies (Unitree Go1 / Google DeepMind `mujoco_playground`).**

Evaluates any 50 Hz locomotion policy on a 500 Hz MuJoCo Unitree Go1 physics twin across injected control latency, low-friction floors, unmodeled payloads, expansion-joint seams, IMU noise, and lateral shoves—measuring both survival AND hidden hardware abuse (FFT torque chatter, RMS current, `I²R` motor thermals, foot slip).

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install mujoco numpy pillow pytest
.venv/bin/pip install --no-deps -e .

# 1. Run verification tests (Milestones 1 & 2)
.venv/bin/pytest -v

# 2. Run headless Milestone 1 demo (Smooth Trot vs. Reward-Hacked Vibrating Penguin)
.venv/bin/python scripts/demo_milestone1.py

# 3. Watch both policies live in 3D MuJoCo (macOS: use mjpython)
.venv/bin/mjpython scripts/demo_milestone1.py --viewer

# 4. Run Automated 8-Gate Release Certification Engine + 4-Axis ODD Cliff Sweeps
.venv/bin/python scripts/run_release_gate.py --include-trained
# Exports outputs/milestone2/{release_gate_report.json, RELEASE_SCORECARD.md, release_dashboard.html}

# 5. Train real RL policies locally via parallel ARS-V2t (Naive RL vs. Production DR RL)
.venv/bin/python scripts/train_local_rl.py
# Exports policies/{go1_naive_rl.npz, go1_production_dr_rl.npz} & outputs/milestone3/rl_release_dashboard.html
```

### Training Real PPO on Google Colab GPU (`mujoco_playground`)

Open [`notebooks/train_go1_mujoco_playground.ipynb`](notebooks/train_go1_mujoco_playground.ipynb) in Google Colab (**T4 GPU** runtime) to train **Naive PPO** vs. **Production DR PPO** on Google DeepMind’s `Go1JoystickFlatTerrain` (JAX/MJX + Brax), download both `.npz` files into `policies/`, and certify them locally:

```bash
.venv/bin/python scripts/run_release_gate.py \
  --checkpoint policies/go1_naive_ppo.npz \
  --checkpoint policies/go1_production_dr_ppo.npz
```

## Automated 8-Gate Release Criteria (`G1–G4`, `C1–C4`)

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

## Milestone Checklist

- [x] **Milestone 1:** 500 Hz Unitree Go1 evaluation arena, 50 Hz policy wrapper with reality-gap injectors (latency, low-`μ`, payload/CoM, 14 mm seams, shoves, IMU noise), FFT/thermal telemetry, and `mujoco_playground` `.npz` MLP loader.
- [x] **Milestone 2:** Automated 8-Gate Hardware & Sim-to-Real Release Certification Engine, 3-policy contrast validation (`SmoothTrot` = `PASS`, `VibratingPenguin` = `BLOCK`, `FragileHighGain` = `BLOCK`), 4-axis ODD cliff sweeps, and standalone SVG HTML dashboard.
- [x] **Milestone 3:** Real RL policy training — local parallel ARS-V2t trainer (`Naive RL` vs. `Production DR RL` `.npz` checkpoints) + ready-to-run Google Colab `mujoco_playground` JAX/MJX Brax PPO notebook & exporter (`brax_export.py`).
- [ ] **Milestone 4:** Side-by-side real-RL audit scorecard, Systems Postmortem, and public GitHub release.

## Asset Attribution

The Unitree Go1 MJCF model and meshes in `assets/unitree_go1/` are sourced from Google DeepMind’s [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) under the BSD-3-Clause License.
