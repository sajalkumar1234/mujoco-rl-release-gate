"""Project 2 Milestone 1 Verification Suite: Go1 500 Hz physics, reality-gap injection, FFT chatter & MLP loader."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from mujoco_rl_release_gate import (
    Go1EvalSim,
    HOME_JOINT_POS,
    MujocoPlaygroundMLPPolicy,
    SmoothTrotPolicy,
    StressScenario,
    VibratingPenguinPolicy,
)


def test_go1_arena_loads_at_500hz_with_priority2_floor() -> None:
    sim = Go1EvalSim()
    try:
        assert np.isclose(sim.dt, 0.002)
        assert sim.substeps_per_policy_tick == 10  # 50 Hz over 500 Hz
        assert sim.model.geom_priority[sim.floor_geom_id] == 2
        img = sim.render_camera("tracking")
        assert img.shape == (480, 640, 3) and float(img.std()) > 5.0
    finally:
        sim.close()


def test_smooth_trot_walks_forward_and_stays_low_chatter_on_nominal_floor() -> None:
    sim = Go1EvalSim()
    try:
        sc = StressScenario(name="nominal", duration_s=4.0, floor_friction_mu=0.85)
        trace = sim.run_episode(SmoothTrotPolicy(), sc)
        assert not trace.fell, f"Smooth trot unexpectedly fell: {trace.fall_reason}"
        assert trace.distance_m > 0.30, f"Expected forward locomotion, got {trace.distance_m:.3f}m"
        assert trace.high_freq_torque_ratio(15.0) < 0.25
    finally:
        sim.close()


def test_vibrating_penguin_triggers_high_freq_torque_chatter_and_higher_current() -> None:
    sim = Go1EvalSim()
    try:
        sc = StressScenario(name="nominal", duration_s=4.0, floor_friction_mu=0.85)
        t_smooth = sim.run_episode(SmoothTrotPolicy(), sc)
        t_hack = sim.run_episode(VibratingPenguinPolicy(), sc)

        hf_smooth = t_smooth.high_freq_torque_ratio(15.0)
        hf_hack = t_hack.high_freq_torque_ratio(15.0)
        assert hf_hack > hf_smooth * 2.0, (
            f"Expected reward-hacked chatter ({hf_hack:.3f}) >> smooth trot ({hf_smooth:.3f})"
        )
        assert float(np.sqrt(np.mean(t_hack.currents_a**2))) > float(np.sqrt(np.mean(t_smooth.currents_a**2)))
    finally:
        sim.close()


def test_payload_and_latency_injection_stay_numerically_stable() -> None:
    sim = Go1EvalSim()
    try:
        sc = StressScenario(
            name="heavy_laggy",
            duration_s=3.0,
            floor_friction_mu=0.45,
            control_latency_ms=30.0,
            payload_mass_kg=2.0,
            payload_com_shift_x_m=0.03,
            seam_height_m=0.012,
            imu_gyro_noise_std=0.15,
            imu_gravity_noise_std=0.03,
            shove_time_s=1.2,
            shove_impulse_n=40.0,
        )
        trace = sim.run_episode(SmoothTrotPolicy(), sc)
        assert np.all(np.isfinite(trace.torques_nm))
        assert np.all(np.isfinite(trace.trunk_pos))
        assert np.isclose(sim.model.body_mass[sim.trunk_body_id], sim._nominal_trunk_mass + 2.0)
    finally:
        sim.close()


def test_mujoco_playground_mlp_policy_loader_roundtrip(tmp_path: Path) -> None:
    ckpt = tmp_path / "dummy_go1_mlp.npz"
    rng = np.random.default_rng(7)
    np.savez(
        ckpt,
        W0=rng.normal(0, 0.05, size=(48, 64)),
        b0=np.zeros(64),
        W1=rng.normal(0, 0.05, size=(64, 12)),
        b1=np.zeros(12),
        obs_mean=np.zeros(48),
        obs_std=np.ones(48),
        action_scale=np.array(0.5),
        default_qpos=HOME_JOINT_POS,
        activation=np.array("elu"),
    )
    policy = MujocoPlaygroundMLPPolicy(ckpt)
    out = policy.act(np.zeros(48), 0.0)
    assert out.shape == (12,)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, HOME_JOINT_POS, atol=0.55)
