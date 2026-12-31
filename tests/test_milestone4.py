"""Milestone 4 verification: showcase artifacts, links, scorecard, and showdown smoke test."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

from mujoco_rl_release_gate import PROJECT_ROOT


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
