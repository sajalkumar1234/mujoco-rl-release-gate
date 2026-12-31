"""Run the Automated 8-Gate Hardware & Sim-to-Real Release Certification Engine.

Evaluates the 3 built-in contrast baselines (`SmoothTrotPolicy`, `VibratingPenguinPolicy`,
`FragileHighGainPolicy`) plus any optional `mujoco_playground` `.npz` MLP checkpoint.

Usage:
    # Certify all 3 built-in policies + export JSON, Markdown, and interactive SVG HTML dashboard:
    .venv/bin/python scripts/run_release_gate.py

    # Also certify a Colab-trained RL checkpoint:
    .venv/bin/python scripts/run_release_gate.py --checkpoint path/to/go1_policy.npz
"""

from __future__ import annotations

import argparse
import html
import json
import time
from pathlib import Path

from mujoco_rl_release_gate import (
    FragileHighGainPolicy,
    MujocoPlaygroundMLPPolicy,
    PROJECT_ROOT,
    ReleaseGateEvaluator,
    ReleaseVerdict,
    SmoothTrotPolicy,
    VibratingPenguinPolicy,
)

COLORS = ["#22c55e", "#ef4444", "#f59e0b", "#38bdf8", "#a855f7"]


def _svg_fft_chart(verdicts: list[ReleaseVerdict]) -> str:
    w, h, pl, pr, pt, pb = 760, 260, 56, 20, 24, 38
    pw, ph = w - pl - pr, h - pt - pb
    max_p = max(
        [10.0]
        + [
            p
            for v in verdicts
            for p in v.nominal_spectrum.get("power_pct", [])
        ]
    )
    max_p = min(100.0, max_p * 1.15)

    def x_px(f: float) -> float:
        return pl + (f / 60.0) * pw

    def y_px(p: float) -> float:
        return pt + ph - (p / max_p) * ph

    elems = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#0f172a;border-radius:10px">',
        # Danger zone (>= 15 Hz chatter band)
        f'<rect x="{x_px(15):.1f}" y="{pt}" width="{x_px(60)-x_px(15):.1f}" height="{ph}" fill="rgba(239,68,68,0.10)"/>',
        f'<line x1="{x_px(15):.1f}" y1="{pt}" x2="{x_px(15):.1f}" y2="{pt+ph}" stroke="#ef4444" stroke-dasharray="5,4" stroke-width="1.5"/>',
        f'<text x="{x_px(15.8):.1f}" y="{pt+14}" fill="#fca5a5" font-size="11" font-family="system-ui">15 Hz Chatter Cutoff (C1)</text>',
    ]
    # Axes & grid
    for f_tick in (0, 10, 15, 20, 30, 40, 50, 60):
        tx = x_px(f_tick)
        elems.append(f'<line x1="{tx:.1f}" y1="{pt+ph}" x2="{tx:.1f}" y2="{pt+ph+5}" stroke="#64748b"/>')
        elems.append(f'<text x="{tx:.1f}" y="{h-12}" text-anchor="middle" fill="#94a3b8" font-size="11" font-family="system-ui">{f_tick} Hz</text>')
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = max_p * frac
        ty = y_px(val)
        elems.append(f'<line x1="{pl}" y1="{ty:.1f}" x2="{pl+pw}" y2="{ty:.1f}" stroke="#1e293b"/>')
        elems.append(f'<text x="{pl-8}" y="{ty+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11" font-family="system-ui">{val:.0f}%</text>')

    for idx, v in enumerate(verdicts):
        fs = v.nominal_spectrum.get("freqs_hz", [])
        ps = v.nominal_spectrum.get("power_pct", [])
        if not fs:
            continue
        pts = " ".join(f"{x_px(f):.1f},{y_px(p):.1f}" for f, p in zip(fs, ps))
        col = COLORS[idx % len(COLORS)]
        elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{pts}"/>')

    elems.append("</svg>")
    return "\n".join(elems)


def _svg_odd_heatmap(verdicts: list[ReleaseVerdict]) -> str:
    axis_labels = [
        ("friction_mu", "Floor Friction (mu)"),
        ("latency_ms", "Control Latency (ms)"),
        ("payload_kg", "Extra Payload (kg)"),
        ("shove_n", "Lateral Shove (N)"),
    ]
    blocks = []
    for axis_key, title in axis_labels:
        rows_html = []
        for v in verdicts:
            pts = v.odd_sweeps.get(axis_key, [])
            cells = []
            for p in pts:
                if p["safe"]:
                    bg, fg, tag = "#14532d", "#bbf7d0", "OK"
                elif not p["fell"]:
                    bg, fg, tag = "#78350f", "#fde68a", "HW"
                else:
                    bg, fg, tag = "#7f1d1d", "#fecaca", "FALL"
                tip = (
                    f"{v.policy_name} @ {axis_key}={p['value']}: "
                    f"fell={p['fell']}, hf={p['hf_torque_chatter_pct']}%, "
                    f"slip={p['mean_foot_slip_m_s']}m/s, sat={p['torque_saturation_pct']}%"
                )
                cells.append(
                    f'<div title="{html.escape(tip)}" style="background:{bg};color:{fg};padding:6px 4px;'
                    f'border-radius:6px;text-align:center;font-size:11px;font-weight:600;min-width:48px">'
                    f'{p["value"]}<div style="font-size:10px;opacity:0.85">{tag}</div></div>'
                )
            rows_html.append(
                f'<div style="display:flex;align-items:center;gap:8px;margin:6px 0;flex-wrap:wrap">'
                f'<div style="width:170px;font-size:12px;color:#cbd5e1;font-family:monospace">{html.escape(v.policy_name)}</div>'
                f'<div style="display:flex;gap:6px;flex-wrap:wrap">{"".join(cells)}</div></div>'
            )
        blocks.append(
            f'<div style="background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:12px">'
            f'<div style="font-size:13px;font-weight:600;color:#e2e8f0;margin-bottom:6px">{title}</div>'
            f'{"".join(rows_html)}</div>'
        )
    return '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px">' + "".join(blocks) + "</div>"


def render_html_dashboard(verdicts: list[ReleaseVerdict], out_path: Path) -> None:
    legend = " ".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:16px;font-size:12px">'
        f'<span style="width:12px;height:3px;background:{COLORS[i % len(COLORS)]};display:inline-block"></span>'
        f'<code>{html.escape(v.policy_name)}</code> ({v.verdict} {v.gates_passed}/{v.gates_total})</span>'
        for i, v in enumerate(verdicts)
    )
    cards = []
    for i, v in enumerate(verdicts):
        badge_bg = "#14532d" if v.verdict == "PASS" else "#7f1d1d"
        badge_fg = "#bbf7d0" if v.verdict == "PASS" else "#fecaca"
        rows = "".join(
            f"<tr><td><code>{g.gate_id}</code></td><td>{html.escape(g.name)}</td>"
            f"<td><code>{html.escape(g.measured)}</code></td><td><code>{html.escape(g.threshold)}</code></td>"
            f"<td style='color:{'#4ade80' if g.passed else '#f87171'};font-weight:700'>"
            f"{'PASS' if g.passed else 'BLOCK'}</td></tr>"
            for g in v.gates
        )
        cards.append(
            f'<section style="background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:14px">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">'
            f'<h3 style="margin:0;font-size:15px;color:#f8fafc"><code>{html.escape(v.policy_name)}</code></h3>'
            f'<span style="background:{badge_bg};color:{badge_fg};padding:3px 10px;border-radius:999px;'
            f'font-size:12px;font-weight:700">{v.verdict} ({v.gates_passed}/{v.gates_total})</span></div>'
            f'<table style="width:100%;border-collapse:collapse;font-size:12px">'
            f'<thead><tr style="text-align:left;color:#94a3b8;border-bottom:1px solid #1e293b">'
            f'<th>Gate</th><th>Criterion</th><th>Measured</th><th>Threshold</th><th>Status</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></section>'
        )

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Unitree Go1 — MuJoCo RL Release Gate Dashboard</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#020617; color:#e2e8f0; margin:0; padding:24px; }}
  h1 {{ margin:0 0 6px; font-size:22px; }} h2 {{ font-size:16px; margin:24px 0 10px; color:#cbd5e1; }}
  td, th {{ padding:5px 6px; border-bottom:1px solid #1e293b; }} code {{ font-family: ui-monospace, monospace; }}
</style></head>
<body>
  <h1>Unitree Go1 — Sim-to-Real RL Release Gate Dashboard</h1>
  <p style="color:#94a3b8;margin:0 0 18px;font-size:13px">500 Hz MuJoCo Physics • 50 Hz Policy Loop • 8 Hardware &amp; Survival Certification Gates (G1–G4, C1–C4) • 4-Axis ODD Cliff Sweeps</p>
  <h2>1. 500 Hz Torque FFT Spectrum (Nominal Flat Floor)</h2>
  <div style="margin-bottom:8px">{legend}</div>
  {_svg_fft_chart(verdicts)}
  <h2>2. 4-Axis ODD Cliff Sweeps (<span style="color:#86efac">OK</span> = safe, <span style="color:#fcd34d">HW</span> = hardware limit breached without falling, <span style="color:#fca5a5">FALL</span> = collapsed)</h2>
  {_svg_odd_heatmap(verdicts)}
  <h2>3. Gate-by-Gate Release Certification Matrix</h2>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px">{''.join(cards)}</div>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 8-gate release certification on Go1 policies.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="Path to a `.npz` MLP policy checkpoint (repeatable).",
    )
    parser.add_argument(
        "--include-trained",
        action="store_true",
        help="Auto-include trained policies/go1_naive_rl.npz and policies/go1_production_dr_rl.npz if present.",
    )
    parser.add_argument(
        "--no-sweeps",
        action="store_true",
        help="Skip 4-axis ODD cliff sweeps for faster CI checks.",
    )
    args = parser.parse_args()

    policies = [
        SmoothTrotPolicy(),
        VibratingPenguinPolicy(),
        FragileHighGainPolicy(),
    ]
    ckpts = list(args.checkpoint)
    if args.include_trained:
        for default_name in ("go1_naive_rl.npz", "go1_production_dr_rl.npz"):
            p = PROJECT_ROOT / "policies" / default_name
            if p.exists() and p not in ckpts:
                ckpts.append(p)
    for ckpt in ckpts:
        policies.append(MujocoPlaygroundMLPPolicy(ckpt))

    out_dir = PROJECT_ROOT / "outputs" / "milestone2"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    evaluator = ReleaseGateEvaluator()
    verdicts: list[ReleaseVerdict] = []
    try:
        for pol in policies:
            print(f"Evaluating `{pol.name}` ({'full 8-gate + 4-axis ODD sweeps' if not args.no_sweeps else '8-gate suite'})...")
            verdicts.append(evaluator.evaluate(pol, run_odd_sweeps=not args.no_sweeps))
    finally:
        evaluator.close()

    elapsed_s = time.perf_counter() - t0
    print(f"\nCompleted {len(verdicts)} policy certifications in {elapsed_s:.2f} s\n")

    # Executive summary table
    md_lines = [
        "# Unitree Go1 — Automated 8-Gate Release Certification Scorecard",
        "",
        "| Policy | Verdict | Gates | Nominal `vx` | Max HF Chatter (`>15 Hz`) | Max Eq Temp | Max Sat % | Certified ODD (μ / Lag / Payload / Shove) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    print(
        f"{'Policy':24s} | {'Verdict':7s} | {'Gates':5s} | {'Nom vx':7s} | "
        f"{'HF>15Hz':7s} | {'Eq Temp':7s} | {'Sat %':6s} | Certified ODD"
    )
    print("-" * 112)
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
            if env
            else "skipped"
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

    json_path = out_dir / "release_gate_report.json"
    md_path = out_dir / "RELEASE_SCORECARD.md"
    html_path = out_dir / "release_dashboard.html"

    json_path.write_text(
        json.dumps(
            {"elapsed_s": round(elapsed_s, 2), "policies": [v.to_dict() for v in verdicts]},
            indent=2,
        ),
        encoding="utf-8",
    )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    render_html_dashboard(verdicts, html_path)

    print(f"\nSaved JSON report:    {json_path}")
    print(f"Saved Markdown card:  {md_path}")
    print(f"Saved HTML dashboard: {html_path}")


if __name__ == "__main__":
    main()
