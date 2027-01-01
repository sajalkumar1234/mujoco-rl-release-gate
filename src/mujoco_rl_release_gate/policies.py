"""Locomotion policy interface, `mujoco_playground` MLP checkpoint loader, and contrast baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol
import numpy as np

from .config import HOME_JOINT_POS


class LocomotionPolicy(Protocol):
    """Unified 50 Hz policy contract (works for CPG baselines AND Colab-trained RL checkpoints)."""

    name: str

    def reset(self) -> None: ...

    def act(self, obs: np.ndarray, t_s: float) -> np.ndarray:
        """Map 48-dim proprioceptive observation -> 12 target joint angles (rad)."""
        ...


class SmoothTrotPolicy:
    """Hardware-friendly 2.5 Hz compliant diagonal trot with active IMU stabilization.

    Designed as a healthy-hardware reference baseline:
    - Smooth raised swing (~5.5 cm clearance) to clear warehouse floor seams.
    - IMU roll/pitch PD attitude feedback to reject lateral shoves and payload CoM shifts.
    - First-order low-pass action filter so motor torque stays smooth (low >15 Hz FFT chatter).
    """

    def __init__(
        self,
        name: str = "smooth_trot_baseline",
        freq_hz: float = 2.5,
        step_lift_rad: float = 0.28,
        stride_rad: float = 0.16,
        lpf_alpha: float = 0.45,
    ) -> None:
        self.name = name
        self.freq_hz = freq_hz
        self.step_lift_rad = step_lift_rad
        self.stride_rad = stride_rad
        self.lpf_alpha = lpf_alpha
        self._filtered_q = HOME_JOINT_POS.copy()

    def reset(self) -> None:
        self._filtered_q = HOME_JOINT_POS.copy()

    def act(self, obs: np.ndarray, t_s: float) -> np.ndarray:
        # Unpack key IMU & command slices from 48-dim observation
        gyro = obs[3:6]         # [roll_rate, pitch_rate, yaw_rate]
        grav = obs[6:9]         # projected gravity in body frame (~ [0, 0, -1] upright)
        cmd_vx = float(obs[9])

        # Diagonal trot pairs: (FR=0, RL=3) in phase; (FL=1, RR=2) 180 deg out of phase
        phases = (0.0, np.pi, np.pi, 0.0)
        omega = 2.0 * np.pi * self.freq_hz

        # Scale stride smoothly with commanded forward velocity
        v_scale = float(np.clip(cmd_vx / 0.65, -1.0, 1.4))

        # Active posture stabilization from projected gravity + gyro damping
        # grav[1] > 0 means rolled right -> push right legs down / abduct gently
        roll_corr = 0.22 * grav[1] + 0.04 * gyro[0]
        pitch_corr = -0.25 * grav[0] - 0.04 * gyro[1]

        q_target = HOME_JOINT_POS.copy()
        for leg_idx, phase_off in enumerate(phases):
            base = leg_idx * 3
            phi = omega * t_s + phase_off
            swing = max(0.0, float(np.sin(phi)))         # >0 during swing, 0 during stance
            fore_aft = float(np.cos(phi)) * v_scale      # swings forward in air, pushes back on ground

            # Side sign: FR(0), RR(2) are right (-1); FL(1), RL(3) are left (+1)
            side = -1.0 if leg_idx in (0, 2) else 1.0
            # Front/rear sign: FR(0), FL(1) front (+1); RR(2), RL(3) rear (-1)
            front = 1.0 if leg_idx in (0, 1) else -1.0

            hip_abd = 0.04 * side + side * roll_corr
            # Around +Y axis: +thigh swings foot backward (-X) during stance, -thigh swings foot forward (+X) in swing
            thigh = (
                HOME_JOINT_POS[base + 1]
                + self.stride_rad * fore_aft
                - 0.14 * swing
                + front * pitch_corr
                + side * 0.12 * grav[1]
            )
            knee = (
                HOME_JOINT_POS[base + 2]
                - self.step_lift_rad * swing
                - 0.08 * fore_aft
            )

            q_target[base + 0] = hip_abd
            q_target[base + 1] = thigh
            q_target[base + 2] = knee

        # Smooth low-pass filter eliminates high-frequency gear-pitting chatter
        self._filtered_q = (1.0 - self.lpf_alpha) * self._filtered_q + self.lpf_alpha * q_target
        return self._filtered_q.copy()


class VibratingPenguinPolicy:
    """Deliberately reward-hacked 'Vibrating Penguin' shuffle policy (Month 3 Week 2 failure mode).

    Demonstrates why nominal flat-floor fall rate alone is a dangerous release metric:
    - Tiny foot clearance (~0.8 cm) shuffles cleanly on flat nominal floors yet catches on 1.2 cm seams.
    - High-frequency 22 Hz oscillatory action chatter spikes >15 Hz torque FFT and I^2*R heat.
    - Zero active attitude stabilization -> collapses under shoves, latency, or low-mu floors.
    """

    def __init__(
        self,
        name: str = "vibrating_penguin_hack",
        shuffle_freq_hz: float = 3.8,
        chatter_freq_hz: float = 22.0,
        chatter_amp_rad: float = 0.11,
    ) -> None:
        self.name = name
        self.shuffle_freq_hz = shuffle_freq_hz
        self.chatter_freq_hz = chatter_freq_hz
        self.chatter_amp_rad = chatter_amp_rad

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, t_s: float) -> np.ndarray:
        cmd_vx = float(obs[9])
        v_scale = float(np.clip(cmd_vx / 0.65, -1.0, 1.4))
        phases = (0.0, np.pi, np.pi, 0.0)
        omega = 2.0 * np.pi * self.shuffle_freq_hz

        # High-frequency alternating motor chatter (classic unpenalized RL reward hack)
        chatter = self.chatter_amp_rad * float(np.sin(2.0 * np.pi * self.chatter_freq_hz * t_s))

        q_target = HOME_JOINT_POS.copy()
        for leg_idx, phase_off in enumerate(phases):
            base = leg_idx * 3
            phi = omega * t_s + phase_off
            swing = max(0.0, float(np.sin(phi)))
            fore_aft = float(np.cos(phi)) * v_scale
            sign = 1.0 if (leg_idx % 2 == 0) else -1.0

            # Low-clearance forward shuffle + 22 Hz motor buzz (zero attitude stabilization)
            q_target[base + 0] = 0.0 + 0.30 * sign * chatter
            q_target[base + 1] = HOME_JOINT_POS[base + 1] + 0.16 * fore_aft - 0.07 * swing + 0.65 * sign * chatter
            q_target[base + 2] = HOME_JOINT_POS[base + 2] - 0.10 * swing - 0.08 * fore_aft + 1.10 * sign * chatter

        return q_target


class FragileHighGainPolicy:
    """Sim-only 'glass cannon' baseline tuned for 0 ms latency and noiseless IMU.

    Walks cleanly and smoothly on an ideal flat floor (`0 ms` lag, zero sensor noise),
    yet destabilizes or spikes chatter/saturation under real transport lag or IMU noise.
    """

    def __init__(
        self,
        name: str = "fragile_high_gain_sim",
        freq_hz: float = 2.5,
        step_lift_rad: float = 0.28,
        stride_rad: float = 0.16,
        roll_grav_gain: float = 0.22,
        roll_gyro_gain: float = 0.08,
        pitch_grav_gain: float = 0.22,
        pitch_gyro_gain: float = 0.08,
    ) -> None:
        self.name = name
        self.freq_hz = freq_hz
        self.step_lift_rad = step_lift_rad
        self.stride_rad = stride_rad
        self.roll_grav_gain = roll_grav_gain
        self.roll_gyro_gain = roll_gyro_gain
        self.pitch_grav_gain = pitch_grav_gain
        self.pitch_gyro_gain = pitch_gyro_gain

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, t_s: float) -> np.ndarray:
        gyro = obs[3:6]
        grav = obs[6:9]
        cmd_vx = float(obs[9])

        phases = (0.0, np.pi, np.pi, 0.0)
        omega = 2.0 * np.pi * self.freq_hz
        v_scale = float(np.clip(cmd_vx / 0.65, -1.0, 1.4))

        # Aggressive unfiltered IMU feedback (lpf_alpha = 1.0 -> zero smoothing)
        roll_corr = self.roll_grav_gain * grav[1] + self.roll_gyro_gain * gyro[0]
        pitch_corr = -self.pitch_grav_gain * grav[0] - self.pitch_gyro_gain * gyro[1]

        q_target = HOME_JOINT_POS.copy()
        for leg_idx, phase_off in enumerate(phases):
            base = leg_idx * 3
            phi = omega * t_s + phase_off
            swing = max(0.0, float(np.sin(phi)))
            fore_aft = float(np.cos(phi)) * v_scale

            side = -1.0 if leg_idx in (0, 2) else 1.0
            front = 1.0 if leg_idx in (0, 1) else -1.0

            q_target[base + 0] = 0.04 * side + side * roll_corr
            q_target[base + 1] = (
                HOME_JOINT_POS[base + 1]
                + self.stride_rad * fore_aft
                - 0.14 * swing
                + front * pitch_corr
                + side * 0.12 * grav[1]
            )
            q_target[base + 2] = (
                HOME_JOINT_POS[base + 2]
                - self.step_lift_rad * swing
                - 0.08 * fore_aft
            )

        return q_target


def save_mlp_checkpoint(
    path: str | Path,
    weights: list[tuple[np.ndarray, np.ndarray]],
    obs_mean: np.ndarray | None = None,
    obs_std: np.ndarray | None = None,
    action_scale: float | np.ndarray = 0.5,
    default_qpos: np.ndarray | None = None,
    activation: str = "elu",
    phase_freq_hz: float = 0.0,
    lpf_alpha: float = 1.0,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a portable zero-dependency `.npz` MLP policy checkpoint."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for idx, (w, b) in enumerate(weights):
        arrays[f"W{idx}"] = np.asarray(w, dtype=np.float32)
        arrays[f"b{idx}"] = np.asarray(b, dtype=np.float32)
    if obs_mean is not None:
        arrays["obs_mean"] = np.asarray(obs_mean, dtype=np.float32)
    if obs_std is not None:
        arrays["obs_std"] = np.asarray(obs_std, dtype=np.float32)
    arrays["action_scale"] = np.asarray(action_scale, dtype=np.float32)
    arrays["default_qpos"] = np.asarray(
        HOME_JOINT_POS if default_qpos is None else default_qpos, dtype=np.float32
    )
    arrays["activation"] = np.asarray(activation)
    arrays["phase_freq_hz"] = np.asarray(float(phase_freq_hz), dtype=np.float32)
    arrays["lpf_alpha"] = np.asarray(float(lpf_alpha), dtype=np.float32)
    if metadata is not None:
        arrays["metadata"] = np.asarray(json.dumps(metadata))
    np.savez(out, **arrays)
    return out


class MujocoPlaygroundMLPPolicy:
    """Zero-dependency NumPy inference wrapper for `mujoco_playground` (JAX/Brax/PyTorch) & ARS MLP checkpoints.

    Supports both:
      - 48-dim pure proprioceptive `mujoco_playground` Brax PPO checkpoints (`W0.shape[0] == 48`)
      - 50-dim PMTG phase-augmented checkpoints (`W0.shape[0] == 50` or `phase_freq_hz > 0`),
        appending `[sin(2*pi*f*t), cos(2*pi*f*t)]` to the 48-dim observation.
    """

    def __init__(self, checkpoint_path: str | Path, name: str | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.name = name or self.checkpoint_path.stem
        bundle = np.load(self.checkpoint_path, allow_pickle=False)

        self.weights: list[tuple[np.ndarray, np.ndarray]] = []
        idx = 0
        while f"W{idx}" in bundle and f"b{idx}" in bundle:
            self.weights.append((bundle[f"W{idx}"].astype(np.float64), bundle[f"b{idx}"].astype(np.float64)))
            idx += 1
        if not self.weights:
            raise ValueError(f"No W0/b0 weight layers found in {self.checkpoint_path}")

        self.input_dim = int(self.weights[0][0].shape[0])
        self.obs_mean = bundle["obs_mean"].astype(np.float64) if "obs_mean" in bundle else None
        self.obs_std = bundle["obs_std"].astype(np.float64) if "obs_std" in bundle else None
        self.action_scale = (
            bundle["action_scale"].astype(np.float64) if "action_scale" in bundle else np.array(0.5)
        )
        self.default_qpos = (
            bundle["default_qpos"].astype(np.float64) if "default_qpos" in bundle else HOME_JOINT_POS.copy()
        )
        self.activation = str(bundle["activation"].item()) if "activation" in bundle else "elu"
        self.phase_freq_hz = (
            float(bundle["phase_freq_hz"].item()) if "phase_freq_hz" in bundle else 0.0
        )
        if self.input_dim == 50 and self.phase_freq_hz <= 0.0:
            self.phase_freq_hz = 2.5
        self.lpf_alpha = float(np.clip(bundle["lpf_alpha"].item(), 1e-3, 1.0)) if "lpf_alpha" in bundle else 1.0
        self.metadata: dict[str, Any] = (
            json.loads(str(bundle["metadata"].item())) if "metadata" in bundle else {}
        )
        # Google DeepMind `Go1JoystickFlatTerrain._get_obs()` orders its 48-dim state as:
        #   [linvel(0:3), gyro(3:6), grav(6:9), q_rel(9:21), qd(21:33), last_raw_act(33:45), cmd(45:48)]
        # whereas `Go1EvalSim._build_observation()` places `cmd` at (9:12) and scaled `last_action` at (36:48).
        self.is_playground_go1_layout: bool = (
            self.input_dim == 48 and self.metadata.get("env") == "Go1JoystickFlatTerrain"
        )
        self._filtered_q = self.default_qpos.copy()
        self._last_raw_action = np.zeros(12, dtype=np.float64)

    def reset(self) -> None:
        self._filtered_q = self.default_qpos.copy()
        self._last_raw_action = np.zeros(12, dtype=np.float64)

    def _act_fn(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "elu":
            return np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)
        if self.activation == "silu":
            return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
        if self.activation == "tanh":
            return np.tanh(x)
        if self.activation == "relu":
            return np.maximum(0.0, x)
        raise ValueError(f"Unsupported activation '{self.activation}'")

    def act(self, obs: np.ndarray, t_s: float) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        if self.is_playground_go1_layout and x.shape[0] == 48:
            x = np.concatenate(
                [x[0:3], x[3:6], x[6:9], x[12:24], x[24:36], self._last_raw_action, x[9:12]]
            )
        elif self.input_dim == 50 and x.shape[0] == 48:
            omega = 2.0 * np.pi * self.phase_freq_hz
            x = np.concatenate([x, [np.sin(omega * t_s), np.cos(omega * t_s)]])
        if self.obs_mean is not None and self.obs_std is not None:
            x = (x - self.obs_mean) / np.maximum(self.obs_std, 1e-6)
        x = np.clip(x, -10.0, 10.0)

        for layer_i, (w, b) in enumerate(self.weights):
            x = x @ w + b
            if layer_i < len(self.weights) - 1:
                x = self._act_fn(x)

        raw_action = np.tanh(x[:12])
        self._last_raw_action = raw_action.copy()
        q_target = self.default_qpos + self.action_scale * raw_action
        if self.lpf_alpha < 1.0:
            self._filtered_q = (1.0 - self.lpf_alpha) * self._filtered_q + self.lpf_alpha * q_target
            return self._filtered_q.copy()
        return q_target
