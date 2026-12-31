"""Project 2 Milestone 3 Verification Suite: MLP PMTG, Brax Exporter, ARS Trainer, Colab Notebook & RL Gates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from mujoco_rl_release_gate import (
    Go1EvalSim,
    HOME_JOINT_POS,
    MujocoPlaygroundMLPPolicy,
    PROJECT_ROOT,
    ReleaseGateEvaluator,
    StressScenario,
    export_brax_ppo_params_to_npz,
    naive_rl_config,
    save_mlp_checkpoint,
    train_ars_policy,
)


def test_50dim_pmtg_checkpoint_roundtrip_with_lpf_and_metadata(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    w0 = rng.normal(0, 0.05, size=(50, 16))
    b0 = np.zeros(16)
    w1 = rng.normal(0, 0.05, size=(16, 12))
    b1 = np.zeros(12)
    ckpt = tmp_path / "pmtg_test.npz"
    save_mlp_checkpoint(
        path=ckpt,
        weights=[(w0, b0), (w1, b1)],
        obs_mean=np.zeros(50),
        obs_std=np.ones(50),
        action_scale=0.35,
        activation="tanh",
        phase_freq_hz=2.5,
        lpf_alpha=0.45,
        metadata={"trainer": "unit_test", "dr": True},
    )
    pol = MujocoPlaygroundMLPPolicy(ckpt)
    assert pol.input_dim == 50
    assert np.isclose(pol.phase_freq_hz, 2.5)
    assert np.isclose(pol.lpf_alpha, 0.45)
    assert pol.metadata == {"trainer": "unit_test", "dr": True}

    out0 = pol.act(np.zeros(48), 0.0)
    out1 = pol.act(np.zeros(48), 0.1)
    assert out0.shape == (12,) and np.all(np.isfinite(out0))
    assert not np.allclose(out0, out1), "Phase oscillator should evolve action over time"


def test_brax_ppo_params_export_to_48dim_mlp(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    normalizer_params = SimpleNamespace(
        mean={"state": np.zeros(48, dtype=np.float32)},
        std={"state": np.ones(48, dtype=np.float32)},
    )
    policy_params = {
        "params": {
            "hidden_0": {"kernel": rng.normal(0, 0.05, (48, 32)).astype(np.float32), "bias": np.zeros(32, np.float32)},
            "hidden_1": {"kernel": rng.normal(0, 0.05, (32, 24)).astype(np.float32), "bias": np.zeros(24, np.float32)},
        }
    }
    ckpt = tmp_path / "brax_export.npz"
    export_brax_ppo_params_to_npz((normalizer_params, policy_params), ckpt, action_scale=0.5, activation="silu")
    pol = MujocoPlaygroundMLPPolicy(ckpt)
    assert pol.input_dim == 48
    assert pol.weights[-1][0].shape[1] == 12, "Log-std half should be sliced off leaving 12 action means"
    out = pol.act(np.zeros(48), 0.0)
    assert out.shape == (12,) and np.all(np.isfinite(out))
    assert np.allclose(out, HOME_JOINT_POS, atol=0.55)


def test_ars_trainer_smoke_produces_runnable_checkpoint(tmp_path: Path) -> None:
    cfg = naive_rl_config(iterations=2, seed=11)
    cfg = cfg.__class__(**{**cfg.__dict__, "n_directions": 4, "top_k": 2, "episode_duration_s": 1.2})
    ckpt = tmp_path / "ars_smoke.npz"
    hist = train_ars_policy(cfg, ckpt, workers=2, verbose=False)
    assert ckpt.exists()
    assert len(hist.iterations) == 2

    sim = Go1EvalSim()
    try:
        pol = MujocoPlaygroundMLPPolicy(ckpt)
        tr = sim.run_episode(pol, StressScenario(name="smoke", duration_s=1.5))
        assert np.all(np.isfinite(tr.torques_nm))
    finally:
        sim.close()


def test_colab_notebook_is_valid_nbformat_json() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "train_go1_mujoco_playground.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "Go1JoystickFlatTerrain" in full_src
    assert "brax.training.agents.ppo" in full_src
    assert "export_brax_to_npz" in full_src


def test_trained_rl_checkpoints_naive_blocked_vs_production_dr_pass() -> None:
    naive_ckpt = PROJECT_ROOT / "policies" / "go1_naive_rl.npz"
    dr_ckpt = PROJECT_ROOT / "policies" / "go1_production_dr_rl.npz"
    assert naive_ckpt.exists(), "Run scripts/train_local_rl.py first to generate go1_naive_rl.npz"
    assert dr_ckpt.exists(), "Run scripts/train_local_rl.py first to generate go1_production_dr_rl.npz"

    evaluator = ReleaseGateEvaluator()
    try:
        v_naive = evaluator.evaluate(MujocoPlaygroundMLPPolicy(naive_ckpt), run_odd_sweeps=False)
        v_dr = evaluator.evaluate(MujocoPlaygroundMLPPolicy(dr_ckpt), run_odd_sweeps=False)
        assert v_naive.verdict == "BLOCK", f"Expected Naive RL to be BLOCKED, got {v_naive.verdict}"
        assert v_dr.verdict == "PASS", (
            f"Expected Production DR RL to PASS 8/8, got {v_dr.verdict}: {v_dr.blocking_reasons}"
        )
        assert v_dr.gates_passed == 8
    finally:
        evaluator.close()
