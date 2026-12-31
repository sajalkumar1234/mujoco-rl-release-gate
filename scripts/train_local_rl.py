"""Train Naive RL vs. Production Domain-Randomized RL policies locally via parallel ARS-V2t.

Exports two real RL-trained `50 -> 24 -> 12` `.npz` MLP checkpoints:
  - `policies/go1_naive_rl.npz`         (flat floor only, speed reward, zero hardware penalties)
  - `policies/go1_production_dr_rl.npz` (domain randomization + 5-bucket hardware-aware reward)

and immediately certifies both through Milestone 2's 8-Gate `ReleaseGateEvaluator`.

Usage:
    .venv/bin/python scripts/train_local_rl.py
    .venv/bin/python scripts/train_local_rl.py --iters 30 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import sys

from mujoco_rl_release_gate import (
    MujocoPlaygroundMLPPolicy,
    PROJECT_ROOT,
    ReleaseGateEvaluator,
    ReleaseVerdict,
    naive_rl_config,
    production_dr_rl_config,
    train_ars_policy,
)

# Reuse HTML dashboard renderer from scripts/run_release_gate.py
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_release_gate import render_html_dashboard


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Naive vs. Production DR RL Unitree Go1 policies.")
    parser.add_argument("--iters", type=int, default=None, help="Override iteration count for both presets.")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 4) - 1)),
        help="Number of parallel MuJoCo rollout workers.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip 8-gate release evaluation after training.")
    args = parser.parse_args()

    policies_dir = PROJECT_ROOT / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)
    out_dir = PROJECT_ROOT / "outputs" / "milestone3"
    out_dir.mkdir(parents=True, exist_ok=True)

    naive_cfg = naive_rl_config(iterations=args.iters or 24, seed=args.seed + 59)
    dr_cfg = production_dr_rl_config(iterations=args.iters or 32, seed=args.seed)

    naive_path = policies_dir / "go1_naive_rl.npz"
    dr_path = policies_dir / "go1_production_dr_rl.npz"

    print(f"=== Milestone 3: Local Parallel ARS-V2t RL Training ({args.workers} workers) ===")
    t0 = time.perf_counter()

    print("\n[1/2] Training Naive RL policy (nominal flat floor ONLY, zero hardware penalties)...")
    h_naive = train_ars_policy(naive_cfg, naive_path, workers=args.workers, verbose=True)

    print("\n[2/2] Training Production DR RL policy (domain randomization + 5-bucket hardware reward)...")
    h_dr = train_ars_policy(dr_cfg, dr_path, workers=args.workers, verbose=True)

    train_s = time.perf_counter() - t0
    print(f"\nTraining complete in {train_s:.1f} s!")
    print(f"  Saved Naive RL checkpoint:         {naive_path}")
    print(f"  Saved Production DR RL checkpoint: {dr_path}")

    (out_dir / "training_history.json").write_text(
        json.dumps(
            {
                "train_wall_s": round(train_s, 2),
                "workers": args.workers,
                "go1_naive_rl": h_naive.to_dict(),
                "go1_production_dr_rl": h_dr.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.skip_eval:
        return

    print("\n=== Running Milestone 2 Automated 8-Gate Release Certification on Both RL Policies ===")
    evaluator = ReleaseGateEvaluator()
    verdicts: list[ReleaseVerdict] = []
    try:
        for ckpt in (naive_path, dr_path):
            pol = MujocoPlaygroundMLPPolicy(ckpt)
            print(f"  Evaluating `{pol.name}` (full 8-gate + 4-axis ODD cliff sweeps)...")
            verdicts.append(evaluator.evaluate(pol, run_odd_sweeps=True))
    finally:
        evaluator.close()

    print(
        f"\n{'Policy':24s} | {'Verdict':7s} | {'Gates':5s} | {'Nom vx':7s} | "
        f"{'HF>15Hz':7s} | {'Eq Temp':7s} | {'Sat %':6s} | Certified ODD"
    )
    print("-" * 112)
    md_lines = [
        "# Milestone 3 — Real RL Policy Release Comparison (Naive RL vs. Production DR RL)",
        "",
        f"Trained locally via parallel ARS-V2t (`{args.workers}` workers, `{train_s:.1f} s` wall-clock) on 500 Hz MuJoCo Unitree Go1.",
        "",
        "| Policy | Verdict | Gates | Nominal `vx` | Max HF Chatter (`>15 Hz`) | Max Eq Temp | Max Sat % | Certified ODD (μ / Lag / Payload / Shove) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for v in verdicts:
        nom = next(r for r in v.scenario_results if r["scenario"] == "nominal_flat")
        max_hf = max(r["hf_torque_chatter_pct"] for r in v.scenario_results)
        max_teq = max(r["steady_state_eq_temp_c"] for r in v.scenario_results)
        max_sat = max(r["torque_saturation_pct"] for r in v.scenario_results)
        env = v.certified_odd_envelope
        odd_str = (
            f"μ>={env.get('min_safe_friction_mu', 'N/A')} / "
            f"{env.get('max_safe_latency_ms', 'N/A')}ms / "
            f"+{env.get('max_safe_payload_kg', 'N/A')}kg / "
            f"{env.get('max_safe_shove_n', 'N/A')}N"
        )
        print(
            f"{v.policy_name:24s} | {v.verdict:7s} | {v.gates_passed:2d}/{v.gates_total:<2d} | "
            f"{nom['mean_vx_m_s']:+5.2f}  | {max_hf:6.1f}% | {max_teq:6.1f}C | {max_sat:5.2f}% | {odd_str}"
        )
        md_lines.append(
            f"| `{v.policy_name}` | **{v.verdict}** | {v.gates_passed}/{v.gates_total} | "
            f"`{nom['mean_vx_m_s']:+.2f} m/s` | `{max_hf:.1f}%` | `{max_teq:.1f} C` | `{max_sat:.2f}%` | `{odd_str}` |"
        )

    md_lines.extend(["", "---", ""])
    for v in verdicts:
        md_lines.append(v.to_markdown())
        md_lines.append("")

    md_path = out_dir / "rl_release_comparison.md"
    html_path = out_dir / "rl_release_dashboard.html"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    render_html_dashboard(verdicts, html_path)
    (out_dir / "rl_release_report.json").write_text(
        json.dumps({"policies": [v.to_dict() for v in verdicts]}, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved comparison card: {md_path}")
    print(f"Saved HTML dashboard:  {html_path}")


if __name__ == "__main__":
    main()
