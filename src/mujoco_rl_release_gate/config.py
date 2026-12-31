"""Unitree Go1 hardware specs, stress-test ODD parameters, and observation schema."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARENA_XML_PATH = PROJECT_ROOT / "assets" / "go1_eval_arena.xml"

# Exact Unitree Go1 / MuJoCo Menagerie / mujoco_playground 12-DoF actuator ordering
JOINT_NAMES: tuple[str, ...] = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)
FOOT_GEOM_NAMES: tuple[str, ...] = ("FR", "FL", "RR", "RL")

# Nominal standing crouch (matches `home` keyframe in go1.xml)
HOME_JOINT_POS = np.array(
    [0.0, 0.9, -1.8, 0.0, 0.9, -1.8, 0.0, 0.9, -1.8, 0.0, 0.9, -1.8],
    dtype=np.float64,
)


@dataclass(frozen=True)
class Go1HardwareSpec:
    """Electro-mechanical parameters for Unitree Go1 BLDC quasi-direct-drive actuators."""

    hip_torque_limit_nm: float = 23.7
    knee_torque_limit_nm: float = 35.55
    # Approximate phase current constants (K_t ~ 1.15 Nm/A hip/thigh, 1.72 Nm/A geared knee)
    hip_kt_nm_per_a: float = 1.15
    knee_kt_nm_per_a: float = 1.72
    winding_resistance_ohm: float = 0.55
    ambient_temp_c: float = 25.0
    thermal_capacitance_j_per_c: float = 85.0
    thermal_dissipation_w_per_c: float = 1.8
    max_safe_temp_c: float = 75.0
    # Nominal robot body fall thresholds
    min_standing_height_m: float = 0.165
    max_tilt_deg: float = 55.0


@dataclass(frozen=True)
class StressScenario:
    """Configurable Sim-to-Sim reality-gap perturbation parameters for one eval episode."""

    name: str = "nominal"
    cmd_vx_m_s: float = 0.65
    cmd_vy_m_s: float = 0.0
    cmd_wz_rad_s: float = 0.0
    duration_s: float = 6.0
    floor_friction_mu: float = 0.85
    control_latency_ms: float = 0.0         # End-to-end obs + action transport lag (ms)
    payload_mass_kg: float = 0.0            # Extra unmodeled payload bolted on trunk
    payload_com_shift_x_m: float = 0.0      # Forward/back CoM shift (m)
    seam_height_m: float = 0.0              # Warehouse expansion-joint ridge height (m)
    imu_gyro_noise_std: float = 0.0         # Gyro white noise std (rad/s)
    imu_gravity_noise_std: float = 0.0      # Projected gravity tilt noise std
    shove_time_s: float | None = None       # Optional lateral push time
    shove_impulse_n: float = 0.0            # Lateral push force applied for 120 ms (N)
    shove_duration_s: float = 0.12
    seed: int = 42
