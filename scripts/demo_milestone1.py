"""Project 2 Milestone 1 Demo: Smooth Compliant Trot vs. Reward-Hacked 'Vibrating Penguin'.

Usage:
    # Headless comparison + tracking camera PNGs & JSON telemetry:
    .venv/bin/python scripts/demo_milestone1.py

    # Watch BOTH policies walk live in 3D MuJoCo viewer on macOS:
    .venv/bin/mjpython scripts/demo_milestone1.py --viewer
"""

from __future__ import annotations

import argparse
import json

from mujoco_rl_release_gate import (
    Go1EvalSim,
    PROJECT_ROOT,
    SmoothTrotPolicy,
    StressScenario,
    VibratingPenguinPolicy,
    ViewerEpisode,
    launch_interactive_viewer,
)


def run_demo(use_viewer: bool = False, realtime: bool = True, autoplay: bool = False) -> None:
    sim = Go1EvalSim()
    out_dir = PROJECT_ROOT / "outputs" / "milestone1"
    out_dir.mkdir(parents=True, exist_ok=True)

    policies = [
        SmoothTrotPolicy(),
        VibratingPenguinPolicy(),
    ]
    scenarios = [
        StressScenario(name="nominal_flat", duration_s=5.0, floor_friction_mu=0.85),
        StressScenario(
            name="warehouse_stress",
            duration_s=5.0,
            floor_friction_mu=0.35,
            control_latency_ms=30.0,
            payload_mass_kg=1.5,
            seam_height_m=0.014,
            shove_time_s=2.0,
            shove_impulse_n=55.0,
        ),
    ]

    results = []

    def execute_runs() -> None:
        print("\n=== Project 2 (Milestone 1): Unitree Go1 500 Hz Reality-Gap & Chatter Demo ===")
        for sc in scenarios:
            print(f"\n--- Scenario: {sc.name} (mu={sc.floor_friction_mu}, lag={sc.control_latency_ms}ms, "
                  f"seam={sc.seam_height_m*1000:.0f}mm, payload=+{sc.payload_mass_kg}kg, shove={sc.shove_impulse_n}N) ---")
            for pol in policies:
                trace = sim.run_episode(pol, sc, stop_on_fall=True)
                s = trace.summary_dict()
                results.append(s)
                status = f"FELL at {s['fall_time_s']}s ({s['fall_reason']})" if s["fell"] else "SURVIVED"
                print(
                    f"  [{s['policy']:24s}] {status:44s} | dist={s['distance_m']:5.2f}m | "
                    f"HF_chatter(>15Hz)={s['hf_torque_chatter_pct']:5.1f}% | "
                    f"I_rms={s['rms_current_a']:4.1f}A | T_peak={s['peak_temp_c']:5.2f}C"
                )
                if not use_viewer:
                    sim.save_camera_image("tracking", out_dir / f"{sc.name}_{pol.name}.png")

        if not use_viewer:
            (out_dir / "milestone1_summary.json").write_text(json.dumps(results, indent=2))
            print(f"\nSaved tracking camera renders & JSON summary to: {out_dir}")

    if use_viewer:
        episodes = [
            ViewerEpisode(
                label="smooth_trot_baseline",
                policy=SmoothTrotPolicy(),
                scenario=scenarios[0],
                badge="PASS (8/8) — Hand-Tuned Trot",
            ),
            ViewerEpisode(
                label="vibrating_penguin_hack",
                policy=VibratingPenguinPolicy(),
                scenario=scenarios[0],
                badge="BLOCK (3/8) — 57.8% >15Hz Chatter",
            ),
            ViewerEpisode(
                label="smooth_trot_baseline",
                policy=SmoothTrotPolicy(),
                scenario=scenarios[1],
                badge="PASS (8/8) — Hand-Tuned Trot",
            ),
            ViewerEpisode(
                label="vibrating_penguin_hack",
                policy=VibratingPenguinPolicy(),
                scenario=scenarios[1],
                badge="BLOCK (3/8) — 57.8% >15Hz Chatter",
            ),
        ]
        launch_interactive_viewer(
            sim,
            episodes,
            title="Project 2 Milestone 1: Smooth Trot vs. Vibrating Penguin",
            realtime=realtime,
            autoplay=autoplay,
        )
    else:
        execute_runs()

    sim.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project 2 Milestone 1 Unitree Go1 demo.")
    parser.add_argument("--viewer", action="store_true", help="Launch interactive 3D MuJoCo viewer (use mjpython).")
    parser.add_argument("--fast", action="store_true", help="Run viewer without real-time sleep.")
    parser.add_argument("--autoplay", action="store_true", help="Auto-play all episodes with a 1.5s countdown.")
    args = parser.parse_args()
    run_demo(use_viewer=args.viewer, realtime=not args.fast, autoplay=args.autoplay)


if __name__ == "__main__":
    main()
