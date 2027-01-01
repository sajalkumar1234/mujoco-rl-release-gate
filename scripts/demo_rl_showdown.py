"""Project 2 Milestone 4 Showcase: Real RL Showdown (Naive RL vs. Production DR RL).

Runs both trained `.npz` RL checkpoints back-to-back on the `warehouse_stress`
arena (mu=0.35, 30 ms lag, +2.0 kg payload, 14 mm amber seams, 70 N shove, IMU noise).

Usage:
    # Headless showcase capture -> docs/images/{01_*,02_*,03_*}.png/.svg
    .venv/bin/python scripts/demo_rl_showdown.py

    # Watch BOTH real RL policies live in 3D MuJoCo (macOS: use mjpython)
    .venv/bin/mjpython scripts/demo_rl_showdown.py --viewer
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

from mujoco_rl_release_gate import (
    Go1EvalSim,
    MujocoPlaygroundMLPPolicy,
    PROJECT_ROOT,
    StressScenario,
    ViewerEpisode,
    launch_interactive_viewer,
)


def make_warehouse_stress_scenario() -> StressScenario:
    return StressScenario(
        name="warehouse_stress",
        duration_s=4.5,
        floor_friction_mu=0.35,
        control_latency_ms=30.0,
        payload_mass_kg=2.0,
        seam_height_m=0.014,
        shove_time_s=1.5,
        shove_impulse_n=70.0,
        imu_gyro_noise_std=0.20,
        imu_gravity_noise_std=0.04,
    )


def _polyline_points(
    xs: list[float],
    ys: list[float],
    x_to_px: Any,
    y_to_px: Any,
) -> str:
    return " ".join(f"{x_to_px(x):.1f},{y_to_px(y):.1f}" for x, y in zip(xs, ys))


def generate_learning_curves_and_fft_svg(
    out_svg: Path,
    training_history_path: Path,
    release_report_path: Path,
) -> bool:
    """Generate a self-contained light-card SVG combining ARS-V2t reward curves and 500 Hz FFT spectra."""
    if not training_history_path.exists() or not release_report_path.exists():
        print(
            "Skipping SVG regeneration (missing outputs/milestone3/training_history.json "
            "or outputs/milestone2/release_gate_report.json)."
        )
        return False

    history = json.loads(training_history_path.read_text())
    report = json.loads(release_report_path.read_text())
    policies_by_name = {p["policy_name"]: p for p in report["policies"]}

    naive_iters = history["go1_naive_rl"]["iterations"]
    dr_iters = history["go1_production_dr_rl"]["iterations"]

    # Canvas geometry (1120 x 440, crisp on both GitHub light & dark themes)
    W, H = 1120, 440
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}" font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif">',
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="14" fill="#ffffff" stroke="#d0d7de" stroke-width="1"/>',
        # Header
        '<text x="36" y="38" font-size="18" font-weight="700" fill="#1f2328">'
        'Real RL Training Curves vs. 500 Hz Actuator Torque FFT Spectrum</text>',
        '<text x="36" y="59" font-size="12.5" fill="#59636e">'
        'High scalar training reward does not guarantee safe hardware deployment — '
        'FFT &amp; release-gate telemetry expose hidden chatter and dive-bomb hacks.</text>',
    ]

    # ---------- LEFT PANEL: ARS-V2t Learning Curves ----------
    lx, ly, lw, lh = 66, 98, 456, 268
    x_min, x_max = 1.0, 32.0
    y_min, y_max = 0.0, 10.5

    def lx_px(x: float) -> float:
        return lx + (x - x_min) / (x_max - x_min) * lw

    def ly_px(y: float) -> float:
        return ly + lh - (y - y_min) / (y_max - y_min) * lh

    parts.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" fill="#f6f8fa" stroke="#e1e6eb"/>'
    )
    parts.append(
        f'<text x="{lx}" y="{ly - 12}" font-size="13.5" font-weight="700" fill="#1f2328">'
        'A. ARS-V2t Training Reward (best-so-far vs. iteration)</text>'
    )

    for ytick in (0, 2, 4, 6, 8, 10):
        yp = ly_px(float(ytick))
        parts.append(f'<line x1="{lx}" y1="{yp:.1f}" x2="{lx + lw}" y2="{yp:.1f}" stroke="#dfe4e9" stroke-width="1"/>')
        parts.append(
            f'<text x="{lx - 10}" y="{yp + 4:.1f}" font-size="11" fill="#59636e" text-anchor="end">{ytick}</text>'
        )

    for xtick in (1, 8, 16, 24, 32):
        xp = lx_px(float(xtick))
        parts.append(f'<line x1="{xp:.1f}" y1="{ly}" x2="{xp:.1f}" y2="{ly + lh}" stroke="#dfe4e9" stroke-width="1"/>')
        parts.append(
            f'<text x="{xp:.1f}" y="{ly + lh + 18}" font-size="11" fill="#59636e" text-anchor="middle">{xtick}</text>'
        )

    parts.append(
        f'<text x="{lx + lw / 2:.1f}" y="{ly + lh + 40}" font-size="11.5" font-weight="600" '
        f'fill="#424a53" text-anchor="middle">ARS-V2t Iteration</text>'
    )
    parts.append(
        f'<text x="24" y="{ly + lh / 2:.1f}" font-size="11.5" font-weight="600" fill="#424a53" '
        f'text-anchor="middle" transform="rotate(-90 24 {ly + lh / 2:.1f})">Episode Reward</text>'
    )

    # Naive RL center (faint dashed) + best_so_far (bold red)
    n_x = [float(it["iteration"]) for it in naive_iters]
    n_center = [float(it["center_reward"]) for it in naive_iters]
    n_best = [float(it["best_so_far"]) for it in naive_iters]
    d_x = [float(it["iteration"]) for it in dr_iters]
    d_center = [float(it["center_reward"]) for it in dr_iters]
    d_best = [float(it["best_so_far"]) for it in dr_iters]

    parts.append(
        f'<polyline fill="none" stroke="#cf222e" stroke-opacity="0.35" stroke-width="1.6" stroke-dasharray="4 3" '
        f'points="{_polyline_points(n_x, n_center, lx_px, ly_px)}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="#cf222e" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" '
        f'points="{_polyline_points(n_x, n_best, lx_px, ly_px)}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="#1a7f37" stroke-opacity="0.35" stroke-width="1.6" stroke-dasharray="4 3" '
        f'points="{_polyline_points(d_x, d_center, lx_px, ly_px)}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="#1a7f37" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" '
        f'points="{_polyline_points(d_x, d_best, lx_px, ly_px)}"/>'
    )

    # Endpoint callouts
    nx_end, ny_end = lx_px(n_x[-1]), ly_px(n_best[-1])
    dx_end, dy_end = lx_px(d_x[-1]), ly_px(d_best[-1])
    parts.append(f'<circle cx="{nx_end:.1f}" cy="{ny_end:.1f}" r="4.5" fill="#cf222e" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'<circle cx="{dx_end:.1f}" cy="{dy_end:.1f}" r="4.5" fill="#1a7f37" stroke="#ffffff" stroke-width="1.5"/>')

    # Badge labels
    parts.append(
        f'<rect x="{nx_end + 8:.1f}" y="{ny_end - 22:.1f}" width="102" height="36" rx="6" fill="#ffebe9" stroke="#ff8182"/>'
        f'<text x="{nx_end + 15:.1f}" y="{ny_end - 6:.1f}" font-size="10.5" font-weight="700" fill="#a40e26">BLOCK (1/8)</text>'
        f'<text x="{nx_end + 15:.1f}" y="{ny_end + 8:.1f}" font-size="10" fill="#a40e26">{n_best[0]:.2f} &#8594; {n_best[-1]:.2f}</text>'
    )
    parts.append(
        f'<rect x="{dx_end - 110:.1f}" y="{dy_end + 12:.1f}" width="108" height="36" rx="6" fill="#dafbe1" stroke="#6fdd8b"/>'
        f'<text x="{dx_end - 103:.1f}" y="{dy_end + 28:.1f}" font-size="10.5" font-weight="700" fill="#116329">PASS (8/8)</text>'
        f'<text x="{dx_end - 103:.1f}" y="{dy_end + 42:.1f}" font-size="10" fill="#116329">{d_best[0]:.2f} &#8594; {d_best[-1]:.2f}</text>'
    )

    # Left Legend
    parts.append(
        f'<rect x="{lx + 12}" y="{ly + 12}" width="212" height="44" rx="5" fill="#ffffff" fill-opacity="0.92" stroke="#d0d7de"/>'
        f'<line x1="{lx + 22}" y1="{ly + 26}" x2="{lx + 42}" y2="{ly + 26}" stroke="#cf222e" stroke-width="2.6"/>'
        f'<text x="{lx + 48}" y="{ly + 30}" font-size="10.8" fill="#1f2328">go1_naive_rl (dive-bomb hack)</text>'
        f'<line x1="{lx + 22}" y1="{ly + 44}" x2="{lx + 42}" y2="{ly + 44}" stroke="#1a7f37" stroke-width="2.6"/>'
        f'<text x="{lx + 48}" y="{ly + 48}" font-size="10.8" fill="#1f2328">go1_production_dr_rl (DR + reg.)</text>'
    )

    # ---------- RIGHT PANEL: 500 Hz Torque FFT Spectrum ----------
    rx, ry, rw, rh = 616, 98, 468, 268
    f_min, f_max = 0.0, 45.0
    p_min, p_max = 0.0, 1.0

    # Determine peak y across plotted policies
    plot_specs = [
        ("vibrating_penguin_hack", "#d97706", "vibrating_penguin_hack (57.8% >15 Hz)"),
        ("smooth_trot_baseline", "#0969da", "smooth_trot_baseline (3.5% >15 Hz)"),
        ("go1_production_dr_rl", "#1a7f37", "go1_production_dr_rl (3.3% >15 Hz)"),
    ]
    all_p = []
    for pname, _, _ in plot_specs:
        spec = policies_by_name[pname]["nominal_spectrum"]
        for f, p in zip(spec["freqs_hz"], spec["power_pct"]):
            if f_min <= f <= f_max:
                all_p.append(float(p))
    p_max = max(25.0, max(all_p) * 1.15)
    # Round p_max up to nearest 10
    p_max = float(int((p_max + 9.999) // 10) * 10)

    def rx_px(f: float) -> float:
        return rx + (f - f_min) / (f_max - f_min) * rw

    def ry_px(p: float) -> float:
        return ry + rh - (p - p_min) / (p_max - p_min) * rh

    parts.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="6" fill="#f6f8fa" stroke="#e1e6eb"/>'
    )
    # Shaded >15 Hz gear-pitting danger zone
    x15 = rx_px(15.0)
    parts.append(
        f'<rect x="{x15:.1f}" y="{ry + 1}" width="{rx + rw - x15 - 1:.1f}" height="{rh - 2}" fill="#ffebe9" fill-opacity="0.58"/>'
    )
    parts.append(
        f'<text x="{rx}" y="{ly - 12}" font-size="13.5" font-weight="700" fill="#1f2328">'
        'B. 500 Hz Torque FFT Spectrum (nominal_flat)</text>'
    )

    step_y = 10 if p_max <= 60 else 20
    for ytick in range(0, int(p_max) + 1, step_y):
        yp = ry_px(float(ytick))
        parts.append(f'<line x1="{rx}" y1="{yp:.1f}" x2="{rx + rw}" y2="{yp:.1f}" stroke="#dfe4e9" stroke-width="1"/>')
        parts.append(
            f'<text x="{rx - 10}" y="{yp + 4:.1f}" font-size="11" fill="#59636e" text-anchor="end">{ytick}%</text>'
        )

    for f_tick in (0, 5, 10, 15, 20, 25, 30, 35, 40, 45):
        xp = rx_px(float(f_tick))
        parts.append(f'<line x1="{xp:.1f}" y1="{ry}" x2="{xp:.1f}" y2="{ry + rh}" stroke="#dfe4e9" stroke-width="1"/>')
        parts.append(
            f'<text x="{xp:.1f}" y="{ry + rh + 18}" font-size="11" fill="#59636e" text-anchor="middle">{f_tick}</text>'
        )

    # 15 Hz gate line
    parts.append(
        f'<line x1="{x15:.1f}" y1="{ry}" x2="{x15:.1f}" y2="{ry + rh}" '
        f'stroke="#cf222e" stroke-width="2" stroke-dasharray="6 4"/>'
    )
    parts.append(
        f'<text x="{x15 + 6:.1f}" y="{ry + 16}" font-size="10.5" font-weight="700" fill="#a40e26">'
        '15 Hz Chatter Gate</text>'
    )
    parts.append(
        f'<text x="{rx + rw - 10}" y="{ry + 16}" font-size="10" fill="#a40e26" text-anchor="end">'
        '&gt;15 Hz danger zone</text>'
    )

    parts.append(
        f'<text x="{rx + rw / 2:.1f}" y="{ry + rh + 40}" font-size="11.5" font-weight="600" '
        f'fill="#424a53" text-anchor="middle">Torque Frequency (Hz)</text>'
    )
    parts.append(
        f'<text x="572" y="{ry + rh / 2:.1f}" font-size="11.5" font-weight="600" fill="#424a53" '
        f'text-anchor="middle" transform="rotate(-90 572 {ry + rh / 2:.1f})">Power Share (%)</text>'
    )

    # Plot FFT curves (draw penguin first, then smooth, then DR on top for readability)
    for pname, color, _ in plot_specs:
        spec = policies_by_name[pname]["nominal_spectrum"]
        pts = [(float(f), float(p)) for f, p in zip(spec["freqs_hz"], spec["power_pct"]) if f_min <= f <= f_max]
        fs = [p[0] for p in pts]
        ps = [p[1] for p in pts]
        stroke_w = "2.6" if pname != "smooth_trot_baseline" else "2.0"
        opacity = "0.95" if pname != "smooth_trot_baseline" else "0.8"
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-opacity="{opacity}" stroke-width="{stroke_w}" '
            f'stroke-linejoin="round" points="{_polyline_points(fs, ps, rx_px, ry_px)}"/>'
        )

    # Right Legend (top-right inside plot below danger text)
    leg_x, leg_y = rx + rw - 246, ry + 26
    parts.append(
        f'<rect x="{leg_x}" y="{leg_y}" width="236" height="62" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="#d0d7de"/>'
    )
    for i, (_, color, label) in enumerate(plot_specs):
        ly_row = leg_y + 16 + i * 18
        parts.append(
            f'<line x1="{leg_x + 10}" y1="{ly_row}" x2="{leg_x + 28}" y2="{ly_row}" stroke="{color}" stroke-width="2.6"/>'
            f'<text x="{leg_x + 34}" y="{ly_row + 3.5}" font-size="10.4" fill="#1f2328">{html.escape(label)}</text>'
        )

    # Footer note
    parts.append(
        f'<text x="36" y="{H - 18}" font-size="11" fill="#6e7781">'
        f'Source: Unitree Go1 (500 Hz MuJoCo) | Local ARS-V2t ({history.get("train_wall_s", 23.9):.1f}s on '
        f'{history.get("workers", 8)} CPU workers) | Dashed lines = center policy reward; solid = best-so-far.</text>'
    )
    parts.append("</svg>")

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts) + "\n")
    return True


def run_showdown(
    use_viewer: bool = False,
    realtime: bool = True,
    autoplay: bool = False,
    include_ppo: bool = False,
    out_dir: Path | None = None,
) -> None:
    sim = Go1EvalSim()
    save_dir = out_dir or (PROJECT_ROOT / "docs" / "images")
    save_dir.mkdir(parents=True, exist_ok=True)

    scenario = make_warehouse_stress_scenario()
    naive_ckpt = PROJECT_ROOT / "policies" / "go1_naive_rl.npz"
    dr_ckpt = PROJECT_ROOT / "policies" / "go1_production_dr_rl.npz"
    policies = [
        MujocoPlaygroundMLPPolicy(naive_ckpt, name="go1_naive_rl"),
        MujocoPlaygroundMLPPolicy(dr_ckpt, name="go1_production_dr_rl"),
    ]

    def execute_headless() -> None:
        print("\n=== Project 2 (Milestone 4): Real RL Showdown (warehouse_stress) ===")
        print(
            f"Scenario: mu={scenario.floor_friction_mu}, lag={scenario.control_latency_ms:.0f}ms, "
            f"payload=+{scenario.payload_mass_kg:.1f}kg, seam={scenario.seam_height_m*1000:.0f}mm, "
            f"shove={scenario.shove_impulse_n:.0f}N @ {scenario.shove_time_s:.1f}s"
        )

        # 1. Naive RL — capture right as it crashes / dives
        naive_trace = sim.run_episode(policies[0], scenario, stop_on_fall=True)
        ns = naive_trace.summary_dict()
        naive_img = sim.save_camera_image("tracking", save_dir / "01_naive_rl_divebomb_crash.png")
        print(
            f"  [go1_naive_rl        ] {'FELL at ' + str(ns['fall_time_s']) + 's (' + ns['fall_reason'] + ')' if ns['fell'] else 'SURVIVED'} "
            f"| dist={ns['distance_m']:5.2f}m | vx={naive_trace.mean_vx_m_s:+5.2f}m/s | saved {naive_img.name}"
        )

        # 2. Production DR RL — capture mid-stride crossing the 1 m / 14 mm warehouse seam region
        captured_mid = False
        mid_img_path = save_dir / "02_production_dr_rl_warehouse_seams.png"

        def on_step_capture() -> None:
            nonlocal captured_mid
            if captured_mid:
                return
            trunk_x = float(sim.data.xpos[sim.trunk_body_id, 0])
            if sim.data.time >= 2.2 or trunk_x >= 1.05:
                sim.save_camera_image("tracking", mid_img_path)
                captured_mid = True

        sim.set_step_callback(on_step_capture)
        dr_trace = sim.run_episode(policies[1], scenario, stop_on_fall=True)
        sim.set_step_callback(None)
        if not captured_mid:
            sim.save_camera_image("tracking", mid_img_path)
        ds = dr_trace.summary_dict()
        print(
            f"  [go1_production_dr_rl] {'FELL at ' + str(ds['fall_time_s']) + 's (' + ds['fall_reason'] + ')' if ds['fell'] else 'SURVIVED'} "
            f"| dist={ds['distance_m']:5.2f}m | vx={dr_trace.mean_vx_m_s:+5.2f}m/s | saved {mid_img_path.name}"
        )

        # 3. Vector SVG chart (learning curves + 500 Hz torque FFT spectrum)
        svg_path = save_dir / "03_learning_curves_and_fft.svg"
        svg_ok = generate_learning_curves_and_fft_svg(
            svg_path,
            PROJECT_ROOT / "outputs" / "milestone3" / "training_history.json",
            PROJECT_ROOT / "outputs" / "milestone2" / "release_gate_report.json",
        )
        if svg_ok:
            print(f"  [vector chart        ] saved {svg_path.name}")

    if use_viewer:
        episodes: list[ViewerEpisode] = []
        if include_ppo:
            naive_ppo_ckpt = PROJECT_ROOT / "policies" / "go1_naive_ppo.npz"
            dr_ppo_ckpt = PROJECT_ROOT / "policies" / "go1_production_dr_ppo.npz"
            if naive_ppo_ckpt.exists():
                episodes.append(
                    ViewerEpisode(
                        label="go1_naive_ppo",
                        policy=MujocoPlaygroundMLPPolicy(naive_ppo_ckpt, name="go1_naive_ppo"),
                        scenario=scenario,
                        badge="BLOCK (4/8) - GPU PPO 27.4% Chatter / 78.8C",
                    )
                )
            if dr_ppo_ckpt.exists():
                episodes.append(
                    ViewerEpisode(
                        label="go1_production_dr_ppo",
                        policy=MujocoPlaygroundMLPPolicy(dr_ppo_ckpt, name="go1_production_dr_ppo"),
                        scenario=scenario,
                        badge="BLOCK (5/8) - GPU PPO 40M Cowardly Statue",
                    )
                )
        episodes.extend(
            [
                ViewerEpisode(
                    label="go1_naive_rl",
                    policy=policies[0],
                    scenario=scenario,
                    badge="BLOCK (1/8) - Local ARS Dive-Bomb Hack",
                ),
                ViewerEpisode(
                    label="go1_production_dr_rl",
                    policy=policies[1],
                    scenario=scenario,
                    badge="PASS (8/8) - Local ARS DR + Hardware Reg.",
                ),
            ]
        )
        title = (
            "Project 2 RL Showdown: Colab GPU PPO + Local ARS Policies"
            if include_ppo
            else "Project 2 RL Showdown: go1_naive_rl vs. go1_production_dr_rl"
        )
        launch_interactive_viewer(
            sim,
            episodes,
            title=title,
            realtime=realtime,
            autoplay=autoplay,
        )
    else:
        execute_headless()

    sim.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the real RL showdown (go1_naive_rl vs. go1_production_dr_rl) on warehouse_stress."
    )
    parser.add_argument("--viewer", action="store_true", help="Launch interactive 3D MuJoCo viewer (use mjpython on macOS).")
    parser.add_argument("--ppo", action="store_true", help="Include Colab GPU PPO checkpoints (go1_naive_ppo, go1_production_dr_ppo) in viewer.")
    parser.add_argument("--fast", action="store_true", help="Run viewer without real-time sleep.")
    parser.add_argument("--autoplay", action="store_true", help="Auto-play all episodes with a 1.5s countdown.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for headless renders/SVG.")
    args = parser.parse_args()
    run_showdown(
        use_viewer=args.viewer,
        realtime=not args.fast,
        autoplay=args.autoplay,
        include_ppo=args.ppo,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
