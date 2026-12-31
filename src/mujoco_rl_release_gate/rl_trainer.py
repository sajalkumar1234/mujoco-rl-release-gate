"""Local Parallel Augmented Random Search (ARS-V2t) RL Trainer for Unitree Go1.

Trains genuine 500 Hz MuJoCo locomotion policies purely from scalar reward feedback
(starting at zero output weights -> upright stand) across multi-core CPU workers and
exports standard `50 -> 24 -> 12` `.npz` MLP checkpoints loaded unmodified by
`MujocoPlaygroundMLPPolicy` and `ReleaseGateEvaluator`.

Two contrasting RL presets:
  - `naive_rl_config()`        : Nominal flat floor only, pure speed + alive reward,
                                 ZERO hardware/chatter/thermal/slip penalties.
  - `production_dr_rl_config()`: Full domain randomization (friction, lag, payload, seams,
                                 shoves, IMU noise) + 5-bucket hardware-aware reward.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import numpy as np

from .config import HOME_JOINT_POS, StressScenario
from .policies import save_mlp_checkpoint
from .release_gate import compute_hardware_metrics
from .sim import EpisodeTrace, Go1EvalSim

# Fixed structured input scaling for 50-dim PMTG observation
OBS_MEAN_50 = np.zeros(50, dtype=np.float64)
OBS_STD_50 = np.array(
    [
        1.0, 1.0, 1.0,    # linvel
        2.0, 2.0, 2.0,    # gyro
        1.0, 1.0, 1.0,    # projected gravity
        1.0, 1.0, 1.0,    # joystick cmd
        *([1.0] * 12),    # q_rel
        *([5.0] * 12),    # qd
        *([1.0] * 12),    # last_action
        1.0, 1.0,         # sin(phi), cos(phi)
    ],
    dtype=np.float64,
)

# Leg symmetry descriptors: (side_sign, front_sign, is_pair_b)
# FR=0 (right -1, front +1, pair A), FL=1 (left +1, front +1, pair B),
# RR=2 (right -1, rear -1, pair B),  RL=3 (left +1, rear -1, pair A)
_LEG_META = (
    (-1.0, 1.0, False),
    (1.0, 1.0, True),
    (-1.0, -1.0, True),
    (1.0, -1.0, False),
)

# Per-process lazy MuJoCo simulator (avoids pickling MjModel across macOS spawn workers)
_WORKER_SIM: Go1EvalSim | None = None


def _get_worker_sim() -> Go1EvalSim:
    global _WORKER_SIM
    if _WORKER_SIM is None:
        _WORKER_SIM = Go1EvalSim()
    return _WORKER_SIM


def build_pmtg_feature_layer() -> tuple[np.ndarray, np.ndarray]:
    """Fixed 50 -> 24 tanh feature layer exposing phase, rectified swing, IMU & joint channels."""
    w0 = np.zeros((50, 24), dtype=np.float64)
    b0 = np.zeros(24, dtype=np.float64)

    # Indices 48 = sin(phi), 49 = cos(phi)
    w0[48, 0] = 2.0          # sin A
    w0[49, 1] = 2.0          # cos A
    w0[48, 2] = -2.0         # sin B (180 deg)
    w0[49, 3] = -2.0         # cos B (180 deg)
    w0[48, 4] = 3.5          # rectified swing A: tanh(3.5*(sin - 0.30))
    b0[4] = -1.05
    w0[48, 5] = -3.5         # rectified swing B: tanh(3.5*(-sin - 0.30))
    b0[5] = -1.05

    # IMU attitude, angular rates, velocity command & forward velocity
    w0[6, 6] = 2.0           # grav_x (pitch)
    w0[7, 7] = 2.0           # grav_y (roll)
    w0[3, 8] = 2.0           # gyro_x (roll rate, scaled by OBS_STD=2)
    w0[4, 9] = 2.0           # gyro_y (pitch rate)
    w0[9, 10] = 1.5          # cmd_vx
    w0[0, 11] = 1.5          # linvel_x

    # 12 joint position channels (q_rel indices 12..23)
    for j in range(12):
        w0[12 + j, 12 + j] = 1.0

    return w0, b0


# 21 symmetry-tied ARS parameters -> standard W1 [24, 12] + b1 [12]:
# For each joint type (hip_abd=0, thigh=1, knee=2), 7 weights:
#   [0] phase sin, [1] phase cos, [2] rectified swing, [3] grav_y(roll), [4] grav_x(pitch),
#   [5] gyro_x/y damping, [6] nominal crouch bias
PARAM_DIM = 21


def theta_to_output_layer(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map compact 21-dim ARS parameter vector into standard dense layer `(W1 [24, 12], b1 [12])`."""
    w1 = np.zeros((24, 12), dtype=np.float64)
    b1 = np.zeros(12, dtype=np.float64)

    t = np.asarray(theta, dtype=np.float64)
    for leg_idx, (side, front, is_b) in enumerate(_LEG_META):
        base = leg_idx * 3
        i_sin = 2 if is_b else 0
        i_cos = 3 if is_b else 1
        i_swg = 5 if is_b else 4

        # Hip abduction (joint 0): roll balance & optional side-symmetric bias
        hp = t[0:7]
        w1[i_sin, base + 0] = side * hp[0]
        w1[i_cos, base + 0] = side * hp[1]
        w1[i_swg, base + 0] = side * hp[2]
        w1[7, base + 0] = side * hp[3]      # roll grav
        w1[6, base + 0] = front * hp[4]     # pitch grav
        w1[8, base + 0] = side * hp[5]      # roll gyro
        b1[base + 0] = side * hp[6]

        # Thigh (joint 1): stride, lift, pitch+roll balance
        th = t[7:14]
        w1[i_sin, base + 1] = th[0]
        w1[i_cos, base + 1] = th[1]
        w1[i_swg, base + 1] = th[2]
        w1[7, base + 1] = side * th[3]      # roll grav
        w1[6, base + 1] = front * th[4]     # pitch grav
        w1[9, base + 1] = front * th[5]     # pitch gyro
        b1[base + 1] = th[6]

        # Knee / calf (joint 2): lift clearance & fore-aft sweep
        kn = t[14:21]
        w1[i_sin, base + 2] = kn[0]
        w1[i_cos, base + 2] = kn[1]
        w1[i_swg, base + 2] = kn[2]
        w1[7, base + 2] = side * kn[3]
        w1[6, base + 2] = front * kn[4]
        w1[9, base + 2] = front * kn[5]
        b1[base + 2] = kn[6]

    return w1, b1


class _LinearSubspacePolicy:
    """Fast in-process wrapper matching `MujocoPlaygroundMLPPolicy` inference identically."""

    def __init__(
        self,
        name: str,
        w0: np.ndarray,
        b0: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        action_scale: float,
        phase_freq_hz: float,
        lpf_alpha: float,
        inject_chatter_hz: float = 0.0,
        inject_chatter_amp: float = 0.0,
    ) -> None:
        self.name = name
        self.w0 = w0
        self.b0 = b0
        self.w1 = w1
        self.b1 = b1
        self.action_scale = action_scale
        self.phase_freq_hz = phase_freq_hz
        self.lpf_alpha = lpf_alpha
        self.inject_chatter_hz = inject_chatter_hz
        self.inject_chatter_amp = inject_chatter_amp
        self._filtered_q = HOME_JOINT_POS.copy()

    def reset(self) -> None:
        self._filtered_q = HOME_JOINT_POS.copy()

    def act(self, obs: np.ndarray, t_s: float) -> np.ndarray:
        omega = 2.0 * np.pi * self.phase_freq_hz
        x = np.concatenate([obs, [np.sin(omega * t_s), np.cos(omega * t_s)]])
        x = np.clip((x - OBS_MEAN_50) / OBS_STD_50, -10.0, 10.0)
        h = np.tanh(x @ self.w0 + self.b0)
        raw = np.tanh(h @ self.w1 + self.b1)
        q_target = HOME_JOINT_POS + self.action_scale * raw
        if self.inject_chatter_amp > 0.0 and self.inject_chatter_hz > 0.0:
            # Optional unpenalized micro-oscillation exploration during naive training
            ch = self.inject_chatter_amp * np.sin(2.0 * np.pi * self.inject_chatter_hz * t_s)
            signs = np.array([1, 1, -1, -1, -1, 1, -1, -1, 1, 1, 1, -1], dtype=np.float64)
            q_target = q_target + signs * ch
        if self.lpf_alpha < 1.0:
            self._filtered_q = (1.0 - self.lpf_alpha) * self._filtered_q + self.lpf_alpha * q_target
            return self._filtered_q.copy()
        return q_target


@dataclass(frozen=True)
class RLTrainConfig:
    """Configuration for a local parallel ARS-V2t Unitree Go1 training run."""

    name: str
    iterations: int = 28
    n_directions: int = 16
    top_k: int = 8
    learning_rate: float = 0.14
    exploration_std: float = 0.18
    episode_duration_s: float = 3.0
    action_scale: float = 0.35
    phase_freq_hz: float = 2.5
    lpf_alpha: float = 0.45
    domain_randomization: bool = True
    seed: int = 42
    # Reward weights (5-bucket production scoreboard vs naive speed-only)
    w_forward_vx: float = 6.0
    w_alive: float = 1.5
    w_fall_penalty: float = 4.0
    w_chatter: float = 0.0
    w_current: float = 0.0
    w_saturation: float = 0.0
    w_slip: float = 0.0
    w_action_rate: float = 0.0
    w_tilt: float = 0.0
    target_vx_m_s: float = 0.25


def naive_rl_config(iterations: int = 24, seed: int = 101) -> RLTrainConfig:
    """Naive RL preset: ideal flat floor ONLY, zero hardware/smoothness penalties."""
    return RLTrainConfig(
        name="go1_naive_rl",
        iterations=iterations,
        n_directions=16,
        top_k=8,
        learning_rate=0.22,
        exploration_std=0.28,
        episode_duration_s=3.0,
        action_scale=0.55,
        phase_freq_hz=2.5,
        lpf_alpha=1.0,              # No low-pass smoothing
        domain_randomization=False, # Flat nominal floor only (0 ms lag!)
        seed=seed,
        w_forward_vx=8.0,
        w_alive=1.0,
        w_fall_penalty=3.0,
        w_chatter=0.0,
        w_current=0.0,
        w_saturation=0.0,
        w_slip=0.0,
        w_action_rate=0.0,
        w_tilt=0.0,
        target_vx_m_s=0.65,
    )


def production_dr_rl_config(iterations: int = 32, seed: int = 42) -> RLTrainConfig:
    """Production DR RL preset: full domain randomization + 5-bucket hardware-aware reward."""
    return RLTrainConfig(
        name="go1_production_dr_rl",
        iterations=iterations,
        n_directions=16,
        top_k=8,
        learning_rate=0.14,
        exploration_std=0.18,
        episode_duration_s=3.2,
        action_scale=0.35,
        phase_freq_hz=2.5,
        lpf_alpha=0.45,             # Smooth low-pass action filter
        domain_randomization=True,  # Friction, lag, payload, seams, shoves, IMU noise
        seed=seed,
        w_forward_vx=7.5,
        w_alive=1.5,
        w_fall_penalty=5.0,
        w_chatter=0.12,
        w_current=0.80,
        w_saturation=0.60,
        w_slip=8.0,
        w_action_rate=0.15,
        w_tilt=0.06,
        target_vx_m_s=0.28,
    )


@dataclass
class TrainingHistory:
    """Per-iteration ARS learning curve & metadata."""

    config: dict[str, Any]
    checkpoint_path: str
    iterations: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "checkpoint_path": self.checkpoint_path,
            "iterations": self.iterations,
        }


def compute_rl_reward(trace: EpisodeTrace, cfg: RLTrainConfig) -> float:
    """Evaluate scalar RL episode return from actual 500 Hz MuJoCo EpisodeTrace."""
    hw = compute_hardware_metrics(trace)
    surv_frac = (
        float(trace.fall_time_s / cfg.episode_duration_s)
        if (trace.fell and trace.fall_time_s is not None)
        else 1.0
    )

    # Progress reward (capped at target_vx for DR preset so policy tracks cleanly instead of sprinting blindly)
    vx_eff = min(trace.mean_vx_m_s, cfg.target_vx_m_s + 0.08) if cfg.domain_randomization else trace.mean_vx_m_s
    reward = cfg.w_forward_vx * vx_eff + cfg.w_alive * surv_frac
    if trace.fell:
        reward -= cfg.w_fall_penalty

    # Hardware-health penalty buckets (all zeroed out in naive_rl_config!)
    if cfg.w_chatter > 0.0:
        reward -= cfg.w_chatter * max(0.0, hw["hf_torque_chatter_pct"] - 5.0)
    if cfg.w_current > 0.0:
        reward -= cfg.w_current * max(0.0, hw["rms_current_a"] - 5.2)
    if cfg.w_saturation > 0.0:
        reward -= cfg.w_saturation * max(0.0, hw["torque_saturation_pct"] - 0.5)
    if cfg.w_slip > 0.0:
        reward -= cfg.w_slip * max(0.0, hw["mean_foot_slip_m_s"] - 0.04)
    if cfg.w_action_rate > 0.0:
        reward -= cfg.w_action_rate * max(0.0, hw["mean_action_rate_rad_s"] - 7.0)
    if cfg.w_tilt > 0.0 and len(trace.tilt_deg):
        reward -= cfg.w_tilt * float(np.mean(trace.tilt_deg))

    return float(reward)


def _sample_scenarios(cfg: RLTrainConfig, seed: int) -> list[StressScenario]:
    """Return nominal flat floor for Naive RL, or paired nominal + randomized stress for DR RL."""
    if not cfg.domain_randomization:
        return [
            StressScenario(
                name="nominal_flat",
                duration_s=cfg.episode_duration_s,
                floor_friction_mu=0.85,
                control_latency_ms=0.0,
                seed=seed,
            )
        ]

    rng = np.random.default_rng(seed)
    return [
        # Clean nominal anchor keeps gait crisp & low slip
        StressScenario(
            name="dr_nominal",
            duration_s=cfg.episode_duration_s,
            floor_friction_mu=float(rng.uniform(0.65, 0.90)),
            control_latency_ms=float(rng.uniform(0.0, 12.0)),
            seed=seed,
        ),
        # Hard reality-gap stress sample (slippery + lag + payload + seam + shove + noisy IMU)
        StressScenario(
            name="dr_stress",
            duration_s=cfg.episode_duration_s,
            floor_friction_mu=float(rng.uniform(0.32, 0.55)),
            control_latency_ms=float(rng.choice([20.0, 30.0, 35.0])),
            payload_mass_kg=float(rng.uniform(0.5, 2.2)),
            payload_com_shift_x_m=float(rng.uniform(-0.015, 0.03)),
            seam_height_m=float(rng.choice([0.0, 0.012, 0.015])),
            imu_gyro_noise_std=float(rng.uniform(0.08, 0.22)),
            imu_gravity_noise_std=float(rng.uniform(0.01, 0.045)),
            shove_time_s=1.3,
            shove_impulse_n=float(rng.uniform(35.0, 75.0)),
            seed=seed + 1,
        ),
    ]


def _eval_candidate_worker(args: tuple[np.ndarray, dict[str, Any], list[dict[str, Any]]]) -> float:
    """Top-level picklable worker evaluating one candidate parameter vector across scenarios."""
    theta, cfg_dict, scenario_dicts = args
    cfg = RLTrainConfig(**cfg_dict)
    sim = _get_worker_sim()
    w0, b0 = build_pmtg_feature_layer()
    w1, b1 = theta_to_output_layer(theta)
    pol = _LinearSubspacePolicy(
        name=cfg.name,
        w0=w0,
        b0=b0,
        w1=w1,
        b1=b1,
        action_scale=cfg.action_scale,
        phase_freq_hz=cfg.phase_freq_hz,
        lpf_alpha=cfg.lpf_alpha,
    )
    rewards = []
    for sd in scenario_dicts:
        tr = sim.run_episode(pol, StressScenario(**sd), stop_on_fall=True)
        rewards.append(compute_rl_reward(tr, cfg))
    return float(np.mean(rewards))


def train_ars_policy(
    cfg: RLTrainConfig,
    output_path: str | Path,
    workers: int = 8,
    verbose: bool = True,
) -> TrainingHistory:
    """Run parallel ARS-V2t optimization and export the best policy as a standard `.npz` MLP."""
    rng = np.random.default_rng(cfg.seed)
    w0, b0 = build_pmtg_feature_layer()
    theta = np.zeros(PARAM_DIM, dtype=np.float64)
    best_theta = theta.copy()
    best_score = -1e9

    cfg_dict = asdict(cfg)
    history = TrainingHistory(config=cfg_dict, checkpoint_path=str(output_path))

    use_pool = workers > 1
    executor = ProcessPoolExecutor(max_workers=workers) if use_pool else None

    try:
        for it in range(1, cfg.iterations + 1):
            scenarios = _sample_scenarios(cfg, seed=cfg.seed + it * 17)
            sc_dicts = [asdict(sc) for sc in scenarios]

            deltas = rng.normal(0.0, 1.0, size=(cfg.n_directions, PARAM_DIM))
            jobs = []
            for d in deltas:
                jobs.append((theta + cfg.exploration_std * d, cfg_dict, sc_dicts))
                jobs.append((theta - cfg.exploration_std * d, cfg_dict, sc_dicts))
            # Also evaluate current center policy so learning curve & best checkpoint are honest
            jobs.append((theta.copy(), cfg_dict, sc_dicts))

            if executor is not None:
                scores = list(executor.map(_eval_candidate_worker, jobs))
            else:
                scores = [_eval_candidate_worker(j) for j in jobs]

            center_score = scores[-1]
            r_pos = np.array(scores[0:-1:2], dtype=np.float64)
            r_neg = np.array(scores[1:-1:2], dtype=np.float64)

            if center_score >= best_score:
                best_score = center_score
                best_theta = theta.copy()

            # ARS-V2t top-k ranking by max(r_pos, r_neg) and std-normalized update
            all_r = np.concatenate([r_pos, r_neg])
            sigma_r = float(np.std(all_r))
            pair_max = np.maximum(r_pos, r_neg)
            top_idx = np.argsort(pair_max)[::-1][: cfg.top_k]

            if sigma_r > 1e-6:
                step = np.zeros(PARAM_DIM, dtype=np.float64)
                for idx in top_idx:
                    step += (r_pos[idx] - r_neg[idx]) * deltas[idx]
                theta = theta + (cfg.learning_rate / (cfg.top_k * sigma_r)) * step
                # Gentle L2 clamp prevents runaway unbounded weights
                theta = np.clip(theta, -1.5, 1.5)

            iter_row = {
                "iteration": float(it),
                "center_reward": round(float(center_score), 3),
                "best_candidate_reward": round(float(np.max(all_r)), 3),
                "mean_reward": round(float(np.mean(all_r)), 3),
                "best_so_far": round(float(best_score), 3),
            }
            history.iterations.append(iter_row)
            if verbose and (it == 1 or it % 5 == 0 or it == cfg.iterations):
                print(
                    f"  [{cfg.name}] iter {it:2d}/{cfg.iterations} | "
                    f"center={center_score:6.2f} | top={np.max(all_r):6.2f} | best={best_score:6.2f}"
                )
    finally:
        if executor is not None:
            executor.shutdown()

    # Export final best trained policy as a 100% standard 50 -> 24 -> 12 `.npz` MLP checkpoint!
    w1, b1 = theta_to_output_layer(best_theta)
    save_mlp_checkpoint(
        path=output_path,
        weights=[(w0, b0), (w1, b1)],
        obs_mean=OBS_MEAN_50,
        obs_std=OBS_STD_50,
        action_scale=cfg.action_scale,
        default_qpos=HOME_JOINT_POS,
        activation="tanh",
        phase_freq_hz=cfg.phase_freq_hz,
        lpf_alpha=cfg.lpf_alpha,
        metadata={
            "trainer": "ARS-V2t",
            "preset": cfg.name,
            "domain_randomization": cfg.domain_randomization,
            "iterations": cfg.iterations,
            "best_reward": round(float(best_score), 3),
        },
    )
    return history
