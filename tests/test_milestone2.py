"""Project 2 Milestone 2 Verification Suite: 8-Gate Release Certification & ODD Cliff Sweeps."""

from __future__ import annotations

import numpy as np

from mujoco_rl_release_gate import (
    FragileHighGainPolicy,
    ReleaseGateEvaluator,
    SmoothTrotPolicy,
    VibratingPenguinPolicy,
)


def _gate_map(verdict) -> dict[str, bool]:
    return {g.gate_id: g.passed for g in verdict.gates}


def test_smooth_trot_passes_all_8_release_gates_with_valid_odd_envelope() -> None:
    evaluator = ReleaseGateEvaluator()
    try:
        verdict = evaluator.evaluate(SmoothTrotPolicy(), run_odd_sweeps=True)
        assert verdict.verdict == "PASS", f"Expected PASS, got BLOCK: {verdict.blocking_reasons}"
        assert verdict.gates_passed == 8 and verdict.gates_total == 8
        assert set(verdict.odd_sweeps.keys()) == {"friction_mu", "latency_ms", "payload_kg", "shove_n"}
        env = verdict.certified_odd_envelope
        assert env["min_safe_friction_mu"] <= 0.35
        assert env["max_safe_latency_ms"] >= 30.0
    finally:
        evaluator.close()


def test_vibrating_penguin_is_blocked_for_chatter_thermal_and_slip() -> None:
    evaluator = ReleaseGateEvaluator()
    try:
        verdict = evaluator.evaluate(VibratingPenguinPolicy(), run_odd_sweeps=False)
        gm = _gate_map(verdict)
        assert verdict.verdict == "BLOCK"
        assert not gm["C1"], "Expected C1 (FFT chatter >15 Hz) failure"
        assert not gm["C2"], "Expected C2 (I^2*R RMS current/thermal) failure"
        assert not gm["C4"], "Expected C4 (foot slip & action rate) failure"
        # Even though it never falls in-ODD (G2 passes!), hardware gates block release!
        assert gm["G2"], "Reward-hacked penguin stays upright on all 7 in-ODD runs (proving why fall rate alone fails)"
    finally:
        evaluator.close()


def test_fragile_high_gain_survives_nominal_yet_is_blocked_by_latency_and_imu() -> None:
    evaluator = ReleaseGateEvaluator()
    try:
        verdict = evaluator.evaluate(FragileHighGainPolicy(), run_odd_sweeps=False)
        gm = _gate_map(verdict)
        nom = next(r for r in verdict.scenario_results if r["scenario"] == "nominal_flat")
        assert not nom["fell"], "Fragile high-gain policy should survive ideal 0 ms flat floor"
        assert verdict.verdict == "BLOCK"
        assert not gm["G3"], "Expected G3 (20/30 ms latency collapse) failure"
        assert not gm["G2"], "Expected G2 (in-ODD falls under lag/shove+noisy IMU) failure"
    finally:
        evaluator.close()


def test_odd_cliff_sweeps_return_finite_metrics_and_find_cliffs() -> None:
    evaluator = ReleaseGateEvaluator()
    try:
        sweeps, env = evaluator.run_odd_cliff_sweeps(FragileHighGainPolicy())
        for axis, rows in sweeps.items():
            assert len(rows) >= 5, f"Missing sweep points on {axis}"
            for row in rows:
                assert np.isfinite(row["mean_vx_m_s"])
                assert np.isfinite(row["hf_torque_chatter_pct"])
                assert np.isfinite(row["steady_state_eq_temp_c"])
        # Latency cliff must stop below 20 ms for FragileHighGainPolicy
        assert env["max_safe_latency_ms"] in ("NONE", 0.0, 10.0)
    finally:
        evaluator.close()


def test_release_verdict_dict_and_markdown_serialization() -> None:
    evaluator = ReleaseGateEvaluator()
    try:
        verdict = evaluator.evaluate(SmoothTrotPolicy(), run_odd_sweeps=False)
        d = verdict.to_dict()
        md = verdict.to_markdown()
        assert d["verdict"] == "PASS"
        assert len(d["gates"]) == 8
        assert "G1" in md and "C4" in md and "smooth_trot_baseline" in md
    finally:
        evaluator.close()
