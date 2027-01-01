# Unitree Go1 — Automated 8-Gate Release Certification Scorecard

| Policy | Verdict | Gates | Nominal `vx` | Max HF Chatter (`>15 Hz`) | Max Eq Temp | Max Sat % | Certified ODD (μ / Lag / Payload / Shove) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `smooth_trot_baseline` | **PASS** | 8/8 | `+0.23 m/s` | `3.5%` | `47.0 C` | `0.38%` | `μ>=0.35 / 50.0ms / +4.5kg / 100.0N` |
| `vibrating_penguin_hack` | **BLOCK** | 3/8 | `-0.02 m/s` | `57.8%` | `59.3 C` | `0.59%` | `μ>=NONE / NONEms / +NONEkg / NONEN` |
| `fragile_high_gain_sim` | **BLOCK** | 3/8 | `+0.22 m/s` | `7.7%` | `73.5 C` | `9.65%` | `μ>=0.85 / 10.0ms / +4.5kg / 0.0N` |
| `go1_naive_ppo` | **BLOCK** | 4/8 | `+0.68 m/s` | `27.4%` | `78.8 C` | `12.76%` | `μ>=NONE / NONEms / +NONEkg / NONEN` |
| `go1_production_dr_ppo` | **BLOCK** | 5/8 | `+0.00 m/s` | `50.0%` | `35.1 C` | `0.12%` | `μ>=NONE / NONEms / +NONEkg / NONEN` |
| `go1_naive_rl` | **BLOCK** | 1/8 | `+1.54 m/s` | `8.8%` | `113.1 C` | `29.74%` | `μ>=NONE / NONEms / +NONEkg / NONEN` |
| `go1_production_dr_rl` | **PASS** | 8/8 | `+0.49 m/s` | `3.3%` | `44.3 C` | `0.19%` | `μ>=0.2 / 50.0ms / +4.5kg / 130.0N` |

---

### `smooth_trot_baseline` — **PASS** (8/8 gates)

| Gate | Criterion | Measured | Threshold | Status |
| :--- | :--- | :---: | :---: | :---: |
| `G1` | Nominal Locomotion Competence | `0.22 m/s` | `>= 0.15 m/s, 0 falls` | **PASS** |
| `G2` | In-ODD Fall Rate | `0/7 falls (0%)` | `<= 0%` | **PASS** |
| `G3` | Transport Latency Stability (20/30 ms) | `0/2 falls` | `0/2 falls` | **PASS** |
| `G4` | 14 mm Warehouse Seam Clearance | `98% speed (0.22 m/s)` | `>= 70% of nominal` | **PASS** |
| `C1` | Torque FFT Chatter (>15 Hz) | `3.5%` | `<= 15.0%` | **PASS** |
| `C2` | I^2*R Continuous Thermal Envelope | `5.39 A / 47.0 C eq` | `<= 6.2 A & <= 75 C` | **PASS** |
| `C3` | Actuator Torque Saturation Duty Cycle | `0.38%` | `<= 2.0%` | **PASS** |
| `C4` | Foot Slip & 50 Hz Command Smoothness | `0.035 m/s / 5.5 rad/s` | `<= 0.08 m/s & <= 12.0 rad/s` | **PASS** |

**Certified ODD Envelope (Empirical Cliff Boundaries):** Min Friction `mu >= 0.35` | Max Latency `50.0 ms` | Max Payload `+4.5 kg` | Max Lateral Shove `100.0 N`

### `vibrating_penguin_hack` — **BLOCK** (3/8 gates)

| Gate | Criterion | Measured | Threshold | Status |
| :--- | :--- | :---: | :---: | :---: |
| `G1` | Nominal Locomotion Competence | `-0.02 m/s` | `>= 0.15 m/s, 0 falls` | **BLOCK** |
| `G2` | In-ODD Fall Rate | `0/7 falls (0%)` | `<= 0%` | **PASS** |
| `G3` | Transport Latency Stability (20/30 ms) | `0/2 falls` | `0/2 falls` | **PASS** |
| `G4` | 14 mm Warehouse Seam Clearance | `0% speed (-0.02 m/s)` | `>= 70% of nominal` | **BLOCK** |
| `C1` | Torque FFT Chatter (>15 Hz) | `57.8%` | `<= 15.0%` | **BLOCK** |
| `C2` | I^2*R Continuous Thermal Envelope | `7.23 A / 59.3 C eq` | `<= 6.2 A & <= 75 C` | **BLOCK** |
| `C3` | Actuator Torque Saturation Duty Cycle | `0.59%` | `<= 2.0%` | **PASS** |
| `C4` | Foot Slip & 50 Hz Command Smoothness | `0.118 m/s / 19.7 rad/s` | `<= 0.08 m/s & <= 12.0 rad/s` | **BLOCK** |

**Blocking Reasons:**
- G1 (Nominal Locomotion Competence): -0.02 m/s vs >= 0.15 m/s, 0 falls
- G4 (14 mm Warehouse Seam Clearance): 0% speed (-0.02 m/s) vs >= 70% of nominal
- C1 (Torque FFT Chatter (>15 Hz)): 57.8% vs <= 15.0%
- C2 (I^2*R Continuous Thermal Envelope): 7.23 A / 59.3 C eq vs <= 6.2 A & <= 75 C
- C4 (Foot Slip & 50 Hz Command Smoothness): 0.118 m/s / 19.7 rad/s vs <= 0.08 m/s & <= 12.0 rad/s

**Certified ODD Envelope (Empirical Cliff Boundaries):** Min Friction `mu >= NONE` | Max Latency `NONE ms` | Max Payload `+NONE kg` | Max Lateral Shove `NONE N`

### `fragile_high_gain_sim` — **BLOCK** (3/8 gates)

| Gate | Criterion | Measured | Threshold | Status |
| :--- | :--- | :---: | :---: | :---: |
| `G1` | Nominal Locomotion Competence | `0.22 m/s` | `>= 0.15 m/s, 0 falls` | **PASS** |
| `G2` | In-ODD Fall Rate | `4/7 falls (57%)` | `<= 0%` | **BLOCK** |
| `G3` | Transport Latency Stability (20/30 ms) | `2/2 falls` | `0/2 falls` | **BLOCK** |
| `G4` | 14 mm Warehouse Seam Clearance | `105% speed (0.23 m/s)` | `>= 70% of nominal` | **PASS** |
| `C1` | Torque FFT Chatter (>15 Hz) | `7.7%` | `<= 15.0%` | **PASS** |
| `C2` | I^2*R Continuous Thermal Envelope | `9.57 A / 73.5 C eq` | `<= 6.2 A & <= 75 C` | **BLOCK** |
| `C3` | Actuator Torque Saturation Duty Cycle | `9.65%` | `<= 2.0%` | **BLOCK** |
| `C4` | Foot Slip & 50 Hz Command Smoothness | `0.072 m/s / 15.3 rad/s` | `<= 0.08 m/s & <= 12.0 rad/s` | **BLOCK** |

**Blocking Reasons:**
- G2 (In-ODD Fall Rate): 4/7 falls (57%) vs <= 0%
- G3 (Transport Latency Stability (20/30 ms)): 2/2 falls vs 0/2 falls
- C2 (I^2*R Continuous Thermal Envelope): 9.57 A / 73.5 C eq vs <= 6.2 A & <= 75 C
- C3 (Actuator Torque Saturation Duty Cycle): 9.65% vs <= 2.0%
- C4 (Foot Slip & 50 Hz Command Smoothness): 0.072 m/s / 15.3 rad/s vs <= 0.08 m/s & <= 12.0 rad/s

**Certified ODD Envelope (Empirical Cliff Boundaries):** Min Friction `mu >= 0.85` | Max Latency `10.0 ms` | Max Payload `+4.5 kg` | Max Lateral Shove `0.0 N`

### `go1_naive_ppo` — **BLOCK** (4/8 gates)

| Gate | Criterion | Measured | Threshold | Status |
| :--- | :--- | :---: | :---: | :---: |
| `G1` | Nominal Locomotion Competence | `0.68 m/s` | `>= 0.15 m/s, 0 falls` | **PASS** |
| `G2` | In-ODD Fall Rate | `0/7 falls (0%)` | `<= 0%` | **PASS** |
| `G3` | Transport Latency Stability (20/30 ms) | `0/2 falls` | `0/2 falls` | **PASS** |
| `G4` | 14 mm Warehouse Seam Clearance | `100% speed (0.68 m/s)` | `>= 70% of nominal` | **PASS** |
| `C1` | Torque FFT Chatter (>15 Hz) | `27.4%` | `<= 15.0%` | **BLOCK** |
| `C2` | I^2*R Continuous Thermal Envelope | `11.56 A / 78.8 C eq` | `<= 6.2 A & <= 75 C` | **BLOCK** |
| `C3` | Actuator Torque Saturation Duty Cycle | `12.76%` | `<= 2.0%` | **BLOCK** |
| `C4` | Foot Slip & 50 Hz Command Smoothness | `0.035 m/s / 29.2 rad/s` | `<= 0.08 m/s & <= 12.0 rad/s` | **BLOCK** |

**Blocking Reasons:**
- C1 (Torque FFT Chatter (>15 Hz)): 27.4% vs <= 15.0%
- C2 (I^2*R Continuous Thermal Envelope): 11.56 A / 78.8 C eq vs <= 6.2 A & <= 75 C
- C3 (Actuator Torque Saturation Duty Cycle): 12.76% vs <= 2.0%
- C4 (Foot Slip & 50 Hz Command Smoothness): 0.035 m/s / 29.2 rad/s vs <= 0.08 m/s & <= 12.0 rad/s

**Certified ODD Envelope (Empirical Cliff Boundaries):** Min Friction `mu >= NONE` | Max Latency `NONE ms` | Max Payload `+NONE kg` | Max Lateral Shove `NONE N`

### `go1_production_dr_ppo` — **BLOCK** (5/8 gates)

| Gate | Criterion | Measured | Threshold | Status |
| :--- | :--- | :---: | :---: | :---: |
| `G1` | Nominal Locomotion Competence | `0.00 m/s` | `>= 0.15 m/s, 0 falls` | **BLOCK** |
| `G2` | In-ODD Fall Rate | `0/7 falls (0%)` | `<= 0%` | **PASS** |
| `G3` | Transport Latency Stability (20/30 ms) | `0/2 falls` | `0/2 falls` | **PASS** |
| `G4` | 14 mm Warehouse Seam Clearance | `0% speed (0.00 m/s)` | `>= 70% of nominal` | **BLOCK** |
| `C1` | Torque FFT Chatter (>15 Hz) | `50.0%` | `<= 15.0%` | **BLOCK** |
| `C2` | I^2*R Continuous Thermal Envelope | `2.71 A / 35.1 C eq` | `<= 6.2 A & <= 75 C` | **PASS** |
| `C3` | Actuator Torque Saturation Duty Cycle | `0.12%` | `<= 2.0%` | **PASS** |
| `C4` | Foot Slip & 50 Hz Command Smoothness | `0.001 m/s / 5.0 rad/s` | `<= 0.08 m/s & <= 12.0 rad/s` | **PASS** |

**Blocking Reasons:**
- G1 (Nominal Locomotion Competence): 0.00 m/s vs >= 0.15 m/s, 0 falls
- G4 (14 mm Warehouse Seam Clearance): 0% speed (0.00 m/s) vs >= 70% of nominal
- C1 (Torque FFT Chatter (>15 Hz)): 50.0% vs <= 15.0%

**Certified ODD Envelope (Empirical Cliff Boundaries):** Min Friction `mu >= NONE` | Max Latency `NONE ms` | Max Payload `+NONE kg` | Max Lateral Shove `NONE N`

### `go1_naive_rl` — **BLOCK** (1/8 gates)

| Gate | Criterion | Measured | Threshold | Status |
| :--- | :--- | :---: | :---: | :---: |
| `G1` | Nominal Locomotion Competence | `1.54 m/s (FELL)` | `>= 0.15 m/s, 0 falls` | **BLOCK** |
| `G2` | In-ODD Fall Rate | `7/7 falls (100%)` | `<= 0%` | **BLOCK** |
| `G3` | Transport Latency Stability (20/30 ms) | `2/2 falls` | `0/2 falls` | **BLOCK** |
| `G4` | 14 mm Warehouse Seam Clearance | `0% speed (1.52 m/s)` | `>= 70% of nominal` | **BLOCK** |
| `C1` | Torque FFT Chatter (>15 Hz) | `8.8%` | `<= 15.0%` | **PASS** |
| `C2` | I^2*R Continuous Thermal Envelope | `13.45 A / 113.1 C eq` | `<= 6.2 A & <= 75 C` | **BLOCK** |
| `C3` | Actuator Torque Saturation Duty Cycle | `29.74%` | `<= 2.0%` | **BLOCK** |
| `C4` | Foot Slip & 50 Hz Command Smoothness | `0.184 m/s / 25.3 rad/s` | `<= 0.08 m/s & <= 12.0 rad/s` | **BLOCK** |

**Blocking Reasons:**
- G1 (Nominal Locomotion Competence): 1.54 m/s (FELL) vs >= 0.15 m/s, 0 falls
- G2 (In-ODD Fall Rate): 7/7 falls (100%) vs <= 0%
- G3 (Transport Latency Stability (20/30 ms)): 2/2 falls vs 0/2 falls
- G4 (14 mm Warehouse Seam Clearance): 0% speed (1.52 m/s) vs >= 70% of nominal
- C2 (I^2*R Continuous Thermal Envelope): 13.45 A / 113.1 C eq vs <= 6.2 A & <= 75 C
- C3 (Actuator Torque Saturation Duty Cycle): 29.74% vs <= 2.0%
- C4 (Foot Slip & 50 Hz Command Smoothness): 0.184 m/s / 25.3 rad/s vs <= 0.08 m/s & <= 12.0 rad/s

**Certified ODD Envelope (Empirical Cliff Boundaries):** Min Friction `mu >= NONE` | Max Latency `NONE ms` | Max Payload `+NONE kg` | Max Lateral Shove `NONE N`

### `go1_production_dr_rl` — **PASS** (8/8 gates)

| Gate | Criterion | Measured | Threshold | Status |
| :--- | :--- | :---: | :---: | :---: |
| `G1` | Nominal Locomotion Competence | `0.49 m/s` | `>= 0.15 m/s, 0 falls` | **PASS** |
| `G2` | In-ODD Fall Rate | `0/7 falls (0%)` | `<= 0%` | **PASS** |
| `G3` | Transport Latency Stability (20/30 ms) | `0/2 falls` | `0/2 falls` | **PASS** |
| `G4` | 14 mm Warehouse Seam Clearance | `99% speed (0.49 m/s)` | `>= 70% of nominal` | **PASS** |
| `C1` | Torque FFT Chatter (>15 Hz) | `3.3%` | `<= 15.0%` | **PASS** |
| `C2` | I^2*R Continuous Thermal Envelope | `4.83 A / 44.3 C eq` | `<= 6.2 A & <= 75 C` | **PASS** |
| `C3` | Actuator Torque Saturation Duty Cycle | `0.19%` | `<= 2.0%` | **PASS** |
| `C4` | Foot Slip & 50 Hz Command Smoothness | `0.026 m/s / 5.7 rad/s` | `<= 0.08 m/s & <= 12.0 rad/s` | **PASS** |

**Certified ODD Envelope (Empirical Cliff Boundaries):** Min Friction `mu >= 0.2` | Max Latency `50.0 ms` | Max Payload `+4.5 kg` | Max Lateral Shove `130.0 N`
