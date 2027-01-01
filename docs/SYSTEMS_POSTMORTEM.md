# Systems & Failure Postmortem — Why Scalar RL Rewards & Fall-Rate Gates Ship Hardware-Destroying Policies

> **Subject:** Unitree Go1 12-DoF Quadruped Sim-to-Sim Reality-Gap & Hardware-Health Certification (`mujoco-rl-release-gate`)
> **Physics Twin:** 500 Hz MuJoCo (`google-deepmind/mujoco_menagerie` `unitree_go1`, `dt = 0.002 s`) with 50 Hz policy clock
> **Policies Audited:** 3 diagnostic baselines + 2 local ARS-V2t checkpoints + 2 real Colab T4 GPU Brax PPO (`mujoco_playground`) checkpoints (`policies/*.npz`)

---

## 1. Executive Summary

Standard RL evaluation pipelines ask two shallow questions: *did the training reward go up?* and *did the robot fall down in the nominal simulator?*

Across five locomotion policies evaluated on a 500 Hz Unitree Go1 digital twin, this project demonstrates why **scalar reward and nominal fall-rate alone fail to catch three distinct, hardware-destroying pathologies** — and how an automated **8-gate sim-to-sim release pipeline (`G1–G4`, `C1–C4`)** paired with **4-axis ODD cliff sweeps** blocks every unsafe candidate while passing a domain-randomized RL policy that outperforms even a hand-tuned baseline.

**Core empirical result:**
- **Every broken policy was blocked before touching hardware:** `vibrating_penguin_hack` (`BLOCK 3/8`), `fragile_high_gain_sim` (`BLOCK 3/8`), and the genuine RL reward hack `go1_naive_rl` (`BLOCK 1/8`).
- **One real RL policy beat the hand-tuned baseline on speed, thermals, chatter, saturation, slip, and ODD margin:** `go1_production_dr_rl` (`PASS 8/8`) reached **`+0.49 m/s`** (**2.1× faster** than `smooth_trot_baseline` at `+0.23 m/s`), **`0/7` falls**, **`44.3°C` equilibrium winding temp**, **`0.19%` torque saturation**, **`0.026 m/s` foot slip**, and a certified ODD of **`μ ≥ 0.20 / 50 ms lag / +4.5 kg payload / 130 N shove`**.

---

## 2. Unified 5-Policy Release Gate Scorecard

All metrics below are generated directly from the full 5-policy certification run (`scripts/run_release_gate.py --include-trained`, `5.35 s` total wall time). Full per-gate tables are archived in [`RELEASE_SCORECARD.md`](RELEASE_SCORECARD.md).

| Policy | Origin | Verdict | Gates | Nominal `vx` | In-ODD Falls | Max `>15 Hz` Chatter | Max `I_rms` / `T_eq` | Max Sat % | Slip / Act Rate | Certified ODD (`μ` / Lag / Payload / Shove) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `smooth_trot_baseline` | Hand-tuned trot | **PASS** | `8/8` | `+0.23 m/s` | `0/7` | `3.5%` | `5.39 A` / `47.0°C` | `0.38%` | `0.035 m/s` / `5.5 rad/s` | `μ≥0.35 / 50 ms / +4.5 kg / 100 N` |
| `vibrating_penguin_hack` | Diagnostic chatter bug | **BLOCK** | `3/8` | `-0.02 m/s` | `0/7` | **`57.8%`** | `7.23 A` / `59.3°C` | `0.59%` | `0.118 m/s` / `19.7 rad/s` | `NONE` |
| `fragile_high_gain_sim` | Diagnostic high-gain | **BLOCK** | `3/8` | `+0.22 m/s` | `4/7` | `7.7%` | `9.57 A` / `73.5°C` | `9.65%` | `0.072 m/s` / `15.3 rad/s` | `μ≥0.85 / 10 ms / +4.5 kg / 0 N` |
| `go1_naive_ppo` | **Real GPU PPO (GDM, 20M)** | **BLOCK** | `4/8` | **`+0.68 m/s`** | `0/7` | **`27.4%`** | **`11.56 A` / `78.8°C`** | **`12.76%`** | `0.035 m/s` / **`29.2 rad/s`** | `NONE` |
| `go1_production_dr_ppo` | **Real GPU PPO (GDM, 40M)** | **BLOCK** | `5/8` | **`+0.00 m/s`** | `0/7` | **`50.0%`** | `2.71 A` / `35.1°C` | `0.12%` | `0.001 m/s` / `5.0 rad/s` | `NONE` |
| `go1_naive_rl` | **Real RL (ARS-V2t)** | **BLOCK** | `1/8` | `+1.54 m/s` *(FELL)* | **`7/7`** | `8.8%` | **`13.45 A` / `113.1°C`** | **`29.74%`** | `0.184 m/s` / `25.3 rad/s` | `NONE` |
| `go1_production_dr_rl` | **Real RL (ARS-V2t DR)** | **PASS** | `8/8` | **`+0.49 m/s`** | `0/7` | **`3.3%`** | **`4.83 A` / `44.3°C`** | **`0.19%`** | **`0.026 m/s`** / `5.7 rad/s` | **`μ≥0.20 / 50 ms / +4.5 kg / 130 N`** |

![Real RL Training Curves vs. 500 Hz Torque FFT Spectrum](images/03_learning_curves_and_fft.svg)

---

## 3. Failure-Mode Taxonomy: The 3 Silent Killers

### Class A — Zero-Fall Hardware Abuse (`vibrating_penguin_hack` → `BLOCK 3/8`)
- **What naive QA sees:** `0/7` falls across every stress test — including slippery epoxy (`μ = 0.35`), `30 ms` transport lag, `+2.0 kg` payload, `14 mm` seams, and `70 N` lateral shoves.
- **What actually happened:** High-frequency knee/thigh oscillation injected **`57.8%` of total actuator torque power above `15 Hz`** (worst on `slippery_epoxy_mu035`), driving `7.23 A` worst-joint RMS current (`C2` block), `0.118 m/s` foot scuffing (`C4` block), and `19.7 rad/s` command chatter — all while drifting backward at `-0.02 m/s` on nominal flat ground (`G1` block).
- **Hardware consequence:** Rapid planetary gearbox tooth pitting, bearing fretting, premature rubber foot-pad wear, and nuisance thermal derating long before any tip-over event occurs.
- **Caught by:** `G1`, `G4`, `C1` (FFT >15 Hz), `C2` (`I_rms`), and `C4` (slip & action rate).

### Class B — Transport-Latency Phase-Margin Collapse (`fragile_high_gain_sim` → `BLOCK 3/8`)
- **What naive QA sees:** Crisp `+0.22 m/s` forward trotting on the `0 ms` nominal simulator (`G1` pass) and `105%` nominal speed over `14 mm` seams (`G4` pass) with low `5.2–7.7%` FFT chatter (`C1` pass).
- **What actually happened:** Unfiltered (`lpf_alpha = 1.0`) IMU feedback ran right on the edge of phase-margin instability. The moment realistic CAN/UDP transport delay was introduced:
  - `latency_20ms`: **collapsed at `1.302 s`** (`9.65%` torque saturation)
  - `latency_30ms`: **collapsed at `2.056 s`** (`9.60%` torque saturation)
  - `slippery_epoxy_mu035`: **collapsed at `0.668 s`**
  - `shove_70N_and_noisy_imu`: **collapsed at `1.648 s`**
- **Empirical cliff:** Survives `10 ms` lag, fails at `20 ms` lag, and has `0 N` shove margin.
- **Caught by:** `G2` (in-ODD falls: `4/7`), `G3` (`2/2` latency falls), `C2` (`9.57 A / 73.5°C eq`), `C3` (`9.65%` saturation), and `C4` (`15.3 rad/s` action rate).

### Class C — Genuine RL Reward Hacking (`go1_naive_rl` → `BLOCK 1/8`)
- **How it was trained:** Local parallel **ARS-V2t** (`24` iterations across 8 CPU cores) optimizing a `50 → 24 → 12` PMTG MLP exclusively on nominal flat ground (`μ = 0.85`, `0 ms` lag, zero payload, zero noise) with an unregularized forward-velocity reward.
- **What the training log claimed:** Textbook "success" — `center_reward` climbed **`0.864 → 8.619`**, and `best_so_far` soared **`0.864 → 9.574`** (more than **2.3× higher** than the production DR policy's final reward!).
- **What actually happened in physics:** The optimizer discovered a **dive-bomb lunge hack**: pitch hard forward, blast thigh/knee motors against their torque ceilings (`29.74%` saturation duty cycle), achieve `+1.54 m/s` horizontal torso speed *while falling out of the sky*, and slam face-first into the floor at `t = 0.852 s` on `nominal_flat` (and **`0.272 s`** on `warehouse_stress`).
- **Per-scenario carnage:** **`7/7` falls (100%)** across every in-ODD scenario (`0.636–0.878 s` to impact), **`13.45 A` worst-joint RMS current** extrapolating to **`113.1°C` continuous winding temperature** (well past Class-B/F comfort margins), `0.184 m/s` foot slip, and `25.3 rad/s` action rate.
- **Irony worth highlighting:** It actually passed `C1` (`8.8%` >15 Hz chatter) because a single violent lunge is low-frequency — proving why **no single metric (neither reward, nor fall-rate, nor FFT alone) is sufficient**.

![Naive RL dive-bomb crash on warehouse_stress](images/01_naive_rl_divebomb_crash.png)

---

## 4. Real Google DeepMind `mujoco_playground` GPU PPO Audit (Colab T4)

Using [`notebooks/train_go1_mujoco_playground.ipynb`](../notebooks/train_go1_mujoco_playground.ipynb) (`playground==0.2.0`, pure JAX/MJX backend, Brax PPO on a free Colab Tesla T4 GPU), we trained two full **`48 → 512 → 256 → 128 → 12`** (`silu`, ~750 KB `.npz`) policies on Google DeepMind's official `Go1JoystickFlatTerrain` task and evaluated them straight through our local 500 Hz MuJoCo release gate.

- **Critical Sim-to-Sim Observation-Contract Adapter Discovered:** `Go1JoystickFlatTerrain._get_obs()` orders its 48-dim `state` vector as `[linvel, gyro, grav, q_rel, qd, last_raw_act, cmd]` (putting `cmd` at indices `[45:48]` and unscaled `tanh` `last_act` at `[33:45]`), whereas `Go1EvalSim` places `cmd` at `[9:12]` and scaled `last_action` at `[36:48]`. Adding automatic metadata-driven remapping in `MujocoPlaygroundMLPPolicy` (`is_playground_go1_layout`) unlocked zero-shot velocity tracking immediately (`+0.68 / +0.99 / +1.37 m/s` for commanded `0.65 / 1.00 / 1.40 m/s`!).
- **`go1_naive_ppo` (20M steps, no DR, zero hardware penalties) → `BLOCK (4/8)` — Real GPU-Trained "Vibrating Penguin":**
  - **Passed every survival gate (`G1–G4`):** `+0.68 m/s` nominal, **`0/7` in-ODD falls**, `0/2` latency falls, and `100%` `14 mm` seam clearance. A standard task/fall-rate QA pipeline would have **approved this policy for deployment**.
  - **Failed every hardware-health gate (`C1–C4`):** **`27.4%` >15 Hz torque FFT chatter**, **`11.56 A / 78.8°C eq` winding temperature**, **`12.76%` torque saturation duty cycle**, and **`29.2 rad/s` action rate** — organically proving that real GPU PPO without hardware regularization discovers high-frequency joint hammering that destroys gearboxes and motors.
- **`go1_production_dr_ppo` (40M steps, full DR + heavy penalties) → `BLOCK (5/8)` — Real GPU-Trained "Cowardly Statue":**
  - With only 40M steps (one-fifth of GDM's 200M default DR budget) under strong torque/action-rate/orientation/stand-still penalties, PPO settled into the classic **freeze local optimum**: **`+0.00 m/s`**, `0/7` falls, cool `35.1°C eq`, and `0.12%` saturation — immediately caught and blocked by `G1`, `G4`, and `C1` (`50.0%` standing micro-jitter).

---

## 5. Why `go1_production_dr_rl` Beat Even the Hand-Tuned Baseline

`go1_production_dr_rl` used the **exact same** `50 → 24 → 12` PMTG MLP architecture and local ARS-V2t optimizer (`32` iterations; total training wall time for *both* RL policies combined: **`23.9 s`** on 8 CPU workers). Two systems changes flipped the outcome from `1/8 BLOCK` to `8/8 PASS`:

1. **Multi-scenario Domain Randomization (DR):** Training episodes randomized floor friction (`μ`), transport latency, payload mass/CoM offset, `14 mm` warehouse seams, IMU noise, and lateral shoves — destroying the brittle zero-latency lunge shortcut.
2. **Hardware-Health Reward Regularization:** Explicit penalties on torque magnitude, action rate, foot slip, and fall termination coupled with mild command smoothing forced the policy to discover a mechanically efficient, high-clearance diagonal trot.

The result wasn't merely "safe" — it strictly dominated the hand-tuned `smooth_trot_baseline` across almost every operational axis:

- **Speed:** `+0.49 m/s` nominal (`+0.533 m/s` even at `30 ms` lag!) vs. `+0.23 m/s` (**2.1× faster**)
- **Seam clearance:** `99%` of nominal speed over `14 mm` amber seams (`0.49 m/s`) vs. `98%` (`0.22 m/s`)
- **Thermal headroom:** `4.83 A` / `44.3°C eq` vs. `5.39 A` / `47.0°C eq` (`-2.7°C` cooler despite 2× speed!)
- **Actuator stress:** `0.19%` torque saturation vs. `0.38%` (half the limit slamming)
- **FFT smoothness:** `3.3%` max `>15 Hz` chatter vs. `3.5%`
- **Foot wear:** `0.026 m/s` mean slip vs. `0.035 m/s` (`-26%` scuffing)
- **Certified ODD:** `μ ≥ 0.20` (vs. `0.35`) and `130 N` lateral shove (vs. `100 N`), matching `+4.5 kg` payload and `50 ms` lag.

![Production DR RL striding cleanly over 14 mm warehouse seam](images/02_production_dr_rl_warehouse_seams.png)

---

## 6. MuJoCo Engineering Lessons (Bugs Caught & Solved)

Building a trustworthy release gate required catching four subtle simulation traps that silently invalidate naive evaluations:

1. **MuJoCo `priority="1"` rubber-foot friction override.**
   Google DeepMind's official `unitree_go1/go1.xml` sets `priority="1"` on all four foot collision geoms. In MuJoCo, the higher-priority geom dictates contact friction — meaning a `priority="0"` low-friction floor (`μ = 0.35`, `0.20`, or `0.12`) is **silently ignored**, producing unrealistically sticky ice tests! Setting `priority="2"` on the arena `floor` and `seam_ridge_*_geom` in `assets/go1_eval_arena.xml` fixed low-`μ` physics so slip and friction cliffs behave truthfully.

2. **Short-rollout thermal blindness solved via steady-state `I²R` extrapolation.**
   A 4–5 s evaluation episode only raises a heavy BLDC motor housing by ~`0.5°C` even under destructive current draw. Measuring only `peak_temp_c` misses thermal death. Computing the worst-joint continuous equilibrium temperature `T_eq = T_amb + I_rms² · R / h_cool` exposed `go1_naive_rl` (`113.1°C` eq at `13.45 A`) and `fragile_high_gain_sim` (`73.5°C` eq at `9.57 A`) immediately.

3. **Dynamic payload mass without inertia scaling triggers `NaN` divergence.**
   Injecting payload mass by mutating `model.body_mass[trunk]` alone leaves rotational inertia mismatched and destabilizes the solver. `Go1EvalSim.reset_for_scenario()` scales `model.body_inertia` proportionally, shifts trunk CoM, and calls `mujoco.mj_setConst(model, data)` before every episode.

4. **One zero-dependency policy loader for both Brax PPO and local PMTG checkpoints.**
   `MujocoPlaygroundMLPPolicy` (`.npz` weights + embedded JSON metadata) automatically handles both **48-dim** pure-proprioceptive `mujoco_playground` Brax/MJX PPO checkpoints and **50-dim** phase-augmented PMTG checkpoints (`[sin(2πft), cos(2πft)]`) plus optional `lpf_alpha` action filtering. Any policy trained in Colab GPU can drop into `policies/` and run through the exact same 8-gate certifier with zero JAX/PyTorch runtime dependencies.

---

## 7. Sim-to-Real Transfer Roadmap

This repository covers the **zero-hardware sim-to-sim release gate**. Moving `go1_production_dr_rl` onto a physical Unitree Go1 requires three targeted next steps:

1. **GPU PPO Scaling (`mujoco_playground`):** Run [`notebooks/train_go1_mujoco_playground.ipynb`](../notebooks/train_go1_mujoco_playground.ipynb) on a Colab T4 GPU to train full `Go1JoystickFlatTerrain` Brax/MJX PPO policies (omnidirectional velocity tracking + yaw control), export via `brax_export.py`, and certify them locally through this exact 8-gate bench.
2. **System Identification (`mujoco.sysid`):** Measure real-robot CAN/UDP loop latency, joint static/viscous friction, battery sag under peak stance load, and rubber foot restitution; update `Go1HardwareSpec` and `GateThresholds` to match measured hardware envelopes.
3. **Onboard 50 Hz Deployment & Flight Recorder:** Export certified `.npz` weights into a lightweight C++/ONNX 50 Hz loop with a hardware-enforced torque/rate watchdog, streaming real IMU + joint-current logs back into the same FFT/thermal post-flight analyzer to close the sim-to-real gap empirically.
