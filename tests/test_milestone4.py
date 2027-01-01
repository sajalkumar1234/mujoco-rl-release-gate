"""Milestone 4 verification: showcase artifacts, links, scorecard, and showdown smoke test."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import mujoco

from mujoco_rl_release_gate import (
    Go1EvalSim,
    InteractiveEpisodeStepper,
    MujocoPlaygroundMLPPolicy,
    PROJECT_ROOT,
    StressScenario,
    ViewerEpisode,
)


REQUIRED_DOCS = [
    PROJECT_ROOT / "LICENSE",
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "docs" / "RELEASE_SCORECARD.md",
    PROJECT_ROOT / "docs" / "SYSTEMS_POSTMORTEM.md",
    PROJECT_ROOT / "docs" / "images" / "01_naive_rl_divebomb_crash.png",
    PROJECT_ROOT / "docs" / "images" / "02_production_dr_rl_warehouse_seams.png",
    PROJECT_ROOT / "docs" / "images" / "03_learning_curves_and_fft.svg",
]

EXPECTED_VERDICTS = {
    "smooth_trot_baseline": "PASS",
    "vibrating_penguin_hack": "BLOCK",
    "fragile_high_gain_sim": "BLOCK",
    "go1_naive_ppo": "BLOCK",
    "go1_production_dr_ppo": "BLOCK",
    "go1_naive_rl": "BLOCK",
    "go1_production_dr_rl": "PASS",
}


def test_milestone4_deliverables_exist_and_nonempty() -> None:
    for path in REQUIRED_DOCS:
        assert path.exists(), f"Missing Milestone 4 deliverable: {path}"
        assert path.stat().st_size > 0, f"Empty Milestone 4 deliverable: {path}"


def test_release_scorecard_contains_all_five_policies_and_verdicts() -> None:
    text = (PROJECT_ROOT / "docs" / "RELEASE_SCORECARD.md").read_text()
    for policy_name, verdict in EXPECTED_VERDICTS.items():
        pattern = rf"\|\s*`{re.escape(policy_name)}`\s*\|\s*\*\*{verdict}\*\*"
        assert re.search(pattern, text), (
            f"Expected policy `{policy_name}` with verdict `{verdict}` in docs/RELEASE_SCORECARD.md"
        )


def test_readme_local_links_resolve() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text()
    targets = re.findall(r"\[[^\]]*\]\(([^)]+)\)", readme)
    assert targets, "Expected markdown links/images in README.md"
    for target in targets:
        if target.startswith(("http://", "https://", "#")):
            continue
        resolved = PROJECT_ROOT / target.split("#", 1)[0]
        assert resolved.exists(), f"Broken local link in README.md: {target} -> {resolved}"
        assert not target.startswith("outputs/"), (
            f"README.md must not link to gitignored outputs/: {target}"
        )


def test_showdown_script_imports_and_loads_checkpoints() -> None:
    script_path = PROJECT_ROOT / "scripts" / "demo_rl_showdown.py"
    spec = importlib.util.spec_from_file_location("demo_rl_showdown", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    scenario = mod.make_warehouse_stress_scenario()
    assert scenario.name == "warehouse_stress"
    assert scenario.seam_height_m == 0.014
    assert (PROJECT_ROOT / "policies" / "go1_naive_rl.npz").exists()
    assert (PROJECT_ROOT / "policies" / "go1_production_dr_rl.npz").exists()


def test_interactive_viewer_stepper_pause_replay_reset_slowmo_and_switch() -> None:
    sim = Go1EvalSim()
    sc = StressScenario(
        name="warehouse_stress",
        duration_s=2.0,
        floor_friction_mu=0.35,
        control_latency_ms=30.0,
        payload_mass_kg=2.0,
        seam_height_m=0.014,
        shove_time_s=1.5,
        shove_impulse_n=70.0,
        imu_gyro_noise_std=0.20,
        imu_gravity_noise_std=0.04,
    )
    naive = MujocoPlaygroundMLPPolicy(PROJECT_ROOT / "policies" / "go1_naive_rl.npz", name="go1_naive_rl")
    prod = MujocoPlaygroundMLPPolicy(
        PROJECT_ROOT / "policies" / "go1_production_dr_rl.npz", name="go1_production_dr_rl"
    )
    episodes = [
        ViewerEpisode(label="go1_naive_rl", policy=naive, scenario=sc, badge="BLOCK (1/8)"),
        ViewerEpisode(label="go1_production_dr_rl", policy=prod, scenario=sc, badge="PASS (8/8)"),
    ]

    stepper = InteractiveEpisodeStepper(sim, episodes)
    assert stepper.state == "ready"
    assert stepper.step_idx == 0

    # SPACE starts running from t=0
    stepper.handle_key(ord(" "))
    assert stepper.state == "running"

    # Step until naive RL crashes
    for _ in range(500):
        if not stepper.step_once():
            break
    assert stepper.state == "fell"
    assert stepper.step_idx > 0
    assert stepper.fall_time_s is not None

    # SPACE replays from t=0
    stepper.handle_key(ord(" "))
    assert stepper.state == "running"
    assert stepper.step_idx == 0

    # Step slightly, then simulate MuJoCo left-panel Reset button click
    for _ in range(20):
        stepper.step_once()
    assert stepper.step_idx == 20
    assert not stepper.detect_external_reset()
    mujoco.mj_resetData(sim.model, sim.data)
    assert stepper.detect_external_reset()

    # R restarts cleanly from t=0 (test both uppercase and lowercase)
    stepper.handle_key(ord("R"))
    assert stepper.state == "running"
    assert stepper.step_idx == 0
    stepper.step_once()
    stepper.handle_key(ord("r"))
    assert stepper.state == "running"
    assert stepper.step_idx == 0

    # S cycles slow-mo speed (test lowercase too)
    stepper.handle_key(ord("S"))
    assert stepper.speed_scale == 0.5
    stepper.handle_key(ord("s"))
    assert stepper.speed_scale == 0.25
    stepper.handle_key(ord("S"))
    assert stepper.speed_scale == 1.0

    # N / 1 switches episodes into paused ready state (test lowercase too)
    stepper.handle_key(ord("n"))
    assert stepper.episode_idx == 1
    assert stepper.state == "ready"
    stepper.handle_key(ord("1"))
    assert stepper.episode_idx == 0
    assert stepper.state == "ready"

    # HUD overlay returns valid pure 7-bit ASCII MuJoCo set_texts tuples
    hud = stepper.hud_texts()
    assert len(hud) == 2
    for font, gridpos, left_txt, right_txt in hud:
        assert isinstance(left_txt, str) and isinstance(right_txt, str)
        assert all(ord(c) < 128 for c in left_txt), f"Non-ASCII HUD text: {left_txt!r}"
        assert all(ord(c) < 128 for c in right_txt), f"Non-ASCII HUD text: {right_txt!r}"
        assert font is not None and gridpos is not None

    # Regression guardrail: never call viewer.set_texts() inside `with viewer.lock():`
    import ast
    src = (PROJECT_ROOT / "src" / "mujoco_rl_release_gate" / "interactive_viewer.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            is_viewer_lock = any(
                isinstance(item.context_expr, ast.Call)
                and isinstance(item.context_expr.func, ast.Attribute)
                and item.context_expr.func.attr == "lock"
                for item in node.items
            )
            if is_viewer_lock:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr == "set_texts":
                        raise AssertionError("set_texts() must NEVER be called inside `with viewer.lock():`!")

    sim.close()


def test_colab_gpu_ppo_checkpoints_load_and_track_velocity() -> None:
    naive_ppo = MujocoPlaygroundMLPPolicy(
        PROJECT_ROOT / "policies" / "go1_naive_ppo.npz", name="go1_naive_ppo"
    )
    dr_ppo = MujocoPlaygroundMLPPolicy(
        PROJECT_ROOT / "policies" / "go1_production_dr_ppo.npz", name="go1_production_dr_ppo"
    )
    assert naive_ppo.is_playground_go1_layout is True
    assert dr_ppo.is_playground_go1_layout is True

    sim = Go1EvalSim()
    sc = StressScenario(name="nominal_flat", duration_s=3.0, floor_friction_mu=0.85)
    naive_trace = sim.run_episode(naive_ppo, sc)
    dr_trace = sim.run_episode(dr_ppo, sc)
    sim.close()

    assert not naive_trace.fell
    assert naive_trace.mean_vx_m_s > 0.40
    assert not dr_trace.fell
    assert abs(dr_trace.mean_vx_m_s) < 0.05
