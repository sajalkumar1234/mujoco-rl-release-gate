"""Interactive 3D MuJoCo viewer controller with Pause, Replay, Slow-Mo, Reset detection, and HUD."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import queue
import time
from typing import Any, Literal

import mujoco
import mujoco.viewer
import numpy as np

from .config import HOME_JOINT_POS, StressScenario
from .sim import Go1EvalSim

ViewerState = Literal["ready", "countdown", "running", "paused", "fell", "finished"]
SPEED_STEPS: tuple[float, ...] = (1.0, 0.5, 0.25)

# GLFW keycodes used by mujoco.viewer key_callback
KEY_SPACE = 32
KEY_R = 82
KEY_N = 78
KEY_P = 80
KEY_S = 83
KEY_A = 65
KEY_BACKSPACE = 259
KEY_RIGHT = 262
KEY_LEFT = 263


@dataclass
class ViewerEpisode:
    """One selectable (policy, scenario) rollout in the interactive 3D viewer."""

    label: str
    policy: Any
    scenario: StressScenario
    badge: str = ""


class InteractiveEpisodeStepper:
    """Non-GUI state machine driving single-stepped 500 Hz MuJoCo rollouts with replay/pause/slow-mo."""

    def __init__(
        self,
        sim: Go1EvalSim,
        episodes: list[ViewerEpisode],
        stop_on_fall: bool = True,
        default_countdown_s: float = 1.5,
        auto_hold_s: float = 1.8,
    ) -> None:
        if not episodes:
            raise ValueError("InteractiveEpisodeStepper requires at least one ViewerEpisode.")
        self.sim = sim
        self.episodes = list(episodes)
        self.stop_on_fall = stop_on_fall
        self.default_countdown_s = default_countdown_s
        self.auto_hold_s = auto_hold_s

        self.episode_idx = 0
        self.state: ViewerState = "ready"
        self.speed_scale: float = 1.0
        self.auto_sequence: bool = False
        self.countdown_remaining_s: float = 0.0
        self.hold_remaining_s: float = 0.0

        self.step_idx: int = 0
        self.total_steps: int = 0
        self.cmd_queue: deque[np.ndarray] = deque()
        self.rng: np.random.Generator = np.random.default_rng(0)
        self.last_action: np.ndarray = np.zeros(12, dtype=np.float64)
        self.curr_target_q: np.ndarray = HOME_JOINT_POS.copy()

        self.start_x: float = 0.0
        self.distance_m: float = 0.0
        self.mean_vx_m_s: float = 0.0
        self.tilt_deg: float = 0.0
        self.fell: bool = False
        self.fall_time_s: float | None = None
        self.fall_reason: str = ""
        self.last_sim_time: float = 0.0

        self.load_episode(0, auto_play=False, countdown_s=0.0)

    @property
    def current_episode(self) -> ViewerEpisode:
        return self.episodes[self.episode_idx]

    def load_episode(
        self,
        idx: int,
        auto_play: bool = False,
        countdown_s: float = 0.0,
    ) -> None:
        """Reset simulation & policy to `t = 0.00 s` for episode `idx`."""
        self.episode_idx = idx % len(self.episodes)
        ep = self.current_episode

        self.sim.reset_for_scenario(ep.scenario)
        ep.policy.reset()
        self.rng = np.random.default_rng(ep.scenario.seed)

        delay_steps = max(0, int(round((ep.scenario.control_latency_ms / 1000.0) / self.sim.dt)))
        self.cmd_queue = deque([HOME_JOINT_POS.copy() for _ in range(delay_steps + 1)])

        self.step_idx = 0
        self.total_steps = int(round(ep.scenario.duration_s / self.sim.dt))
        self.last_action = np.zeros(12, dtype=np.float64)
        self.curr_target_q = HOME_JOINT_POS.copy()

        self.start_x = float(self.sim.data.xpos[self.sim.trunk_body_id, 0])
        self.distance_m = 0.0
        self.mean_vx_m_s = 0.0
        self.tilt_deg = 0.0
        self.fell = False
        self.fall_time_s = None
        self.fall_reason = ""
        self.last_sim_time = 0.0
        self.hold_remaining_s = 0.0

        if countdown_s > 0.0:
            self.countdown_remaining_s = countdown_s
            self.state = "countdown"
        elif auto_play:
            self.countdown_remaining_s = 0.0
            self.state = "running"
        else:
            self.countdown_remaining_s = 0.0
            self.state = "ready"

    def step_once(self) -> bool:
        """Advance exactly one 500 Hz physics tick. Returns True while episode remains active."""
        if self.state != "running":
            return False
        if self.step_idx >= self.total_steps:
            self.state = "finished"
            self.hold_remaining_s = self.auto_hold_s if self.auto_sequence else 0.0
            return False

        ep = self.current_episode
        sc = ep.scenario
        t_sim = self.step_idx * self.sim.dt

        # 50 Hz policy tick
        if self.step_idx % self.sim.substeps_per_policy_tick == 0:
            obs = self.sim._build_observation(sc, self.last_action, self.rng)
            curr = np.asarray(ep.policy.act(obs, t_sim), dtype=np.float64)
            self.curr_target_q = np.clip(
                curr,
                self.sim.model.actuator_ctrlrange[:, 0],
                self.sim.model.actuator_ctrlrange[:, 1],
            )
            self.last_action = self.curr_target_q - HOME_JOINT_POS

        # Transport latency queue
        self.cmd_queue.append(self.curr_target_q.copy())
        self.sim.data.ctrl[:12] = self.cmd_queue.popleft()

        # Optional lateral shove perturbation on trunk
        self.sim.data.xfrc_applied[self.sim.trunk_body_id, :] = 0.0
        if (
            sc.shove_time_s is not None
            and sc.shove_time_s <= t_sim < (sc.shove_time_s + sc.shove_duration_s)
        ):
            self.sim.data.xfrc_applied[self.sim.trunk_body_id, 1] = sc.shove_impulse_n

        mujoco.mj_step(self.sim.model, self.sim.data)
        self.sim._update_thermal()
        is_fall, reason, tilt_deg = self.sim._check_fall()

        self.step_idx += 1
        self.last_sim_time = float(self.sim.data.time)
        self.tilt_deg = tilt_deg
        self.distance_m = float(self.sim.data.xpos[self.sim.trunk_body_id, 0]) - self.start_x
        elapsed = max(self.last_sim_time, self.sim.dt)
        self.mean_vx_m_s = self.distance_m / elapsed

        if is_fall and not self.fell:
            self.fell = True
            self.fall_time_s = t_sim
            self.fall_reason = reason
            if self.stop_on_fall:
                self.state = "fell"
                self.hold_remaining_s = self.auto_hold_s if self.auto_sequence else 0.0
                return False

        if self.step_idx >= self.total_steps:
            self.state = "finished"
            self.hold_remaining_s = self.auto_hold_s if self.auto_sequence else 0.0
            return False

        return True

    def advance_timers(self, wall_dt: float) -> str | None:
        """Update countdown / post-episode auto-sequence timers. Returns status event if changed."""
        if wall_dt <= 0.0:
            return None

        if self.state == "countdown":
            self.countdown_remaining_s -= wall_dt
            if self.countdown_remaining_s <= 0.0:
                self.countdown_remaining_s = 0.0
                self.state = "running"
                return "started"
        elif self.auto_sequence and self.state in ("fell", "finished"):
            self.hold_remaining_s -= wall_dt
            if self.hold_remaining_s <= 0.0:
                if self.episode_idx + 1 < len(self.episodes):
                    self.load_episode(
                        self.episode_idx + 1,
                        auto_play=False,
                        countdown_s=self.default_countdown_s,
                    )
                    return "auto_next"
                else:
                    self.auto_sequence = False
                    self.hold_remaining_s = 0.0
                    return "auto_done"
        return None

    def detect_external_reset(self) -> bool:
        """Detect when the user clicks MuJoCo's built-in left-sidebar 'Reset' button."""
        return (
            self.step_idx > 0
            and float(self.sim.data.time) < (self.step_idx - 1) * self.sim.dt - 1e-6
        )

    def cycle_speed(self) -> float:
        """Cycle playback speed through 1.0x -> 0.5x -> 0.25x -> 1.0x."""
        try:
            cur_i = SPEED_STEPS.index(self.speed_scale)
        except ValueError:
            cur_i = 0
        self.speed_scale = SPEED_STEPS[(cur_i + 1) % len(SPEED_STEPS)]
        return self.speed_scale

    def handle_key(self, keycode: int) -> None:
        """Handle a keyboard command from the MuJoCo viewer window."""
        if 97 <= keycode <= 122:  # normalize lowercase a-z -> A-Z
            keycode -= 32
        if keycode == KEY_SPACE:
            if self.state in ("ready", "paused"):
                self.state = "running"
            elif self.state in ("running", "countdown"):
                self.countdown_remaining_s = 0.0
                self.state = "paused"
            else:  # fell / finished -> one-key replay
                self.load_episode(self.episode_idx, auto_play=True)
        elif keycode in (KEY_R, KEY_BACKSPACE):
            self.load_episode(self.episode_idx, auto_play=True)
        elif keycode in (KEY_N, KEY_RIGHT):
            self.auto_sequence = False
            self.load_episode(self.episode_idx + 1, auto_play=False)
        elif keycode in (KEY_P, KEY_LEFT):
            self.auto_sequence = False
            self.load_episode(self.episode_idx - 1, auto_play=False)
        elif 49 <= keycode <= 57:  # '1'..'9'
            target = keycode - 49
            if target < len(self.episodes):
                self.auto_sequence = False
                self.load_episode(target, auto_play=False)
        elif keycode == KEY_S:
            self.cycle_speed()
        elif keycode == KEY_A:
            self.auto_sequence = not self.auto_sequence
            if self.auto_sequence:
                start_idx = 0 if self.state == "finished" and self.episode_idx == len(self.episodes) - 1 else self.episode_idx
                self.load_episode(start_idx, auto_play=False, countdown_s=self.default_countdown_s)

    def _status_line(self) -> str:
        if self.state == "ready":
            return "READY (PAUSED AT t=0)  -  Press SPACE to start"
        if self.state == "countdown":
            return f"STARTING IN {self.countdown_remaining_s:.1f}s  (SPACE to pause)"
        if self.state == "running":
            return f"RUNNING ({self.speed_scale:g}x)"
        if self.state == "paused":
            return f"PAUSED ({self.speed_scale:g}x)  -  SPACE to resume, R to restart"
        if self.state == "fell":
            t_str = f"{self.fall_time_s:.3f}s" if self.fall_time_s is not None else f"{self.last_sim_time:.3f}s"
            return f"FELL at {t_str}  -  SPACE / R / Reset to replay"
        return "FINISHED  -  SPACE / R / Reset to replay, N for next"

    def hud_texts(self) -> list[tuple[Any, Any, str, str]]:
        """Build MuJoCo viewer overlay tuples for `viewer.set_texts(...)`."""
        ep = self.current_episode
        sc = ep.scenario
        policy_line = f"{ep.label}  [{ep.badge}]" if ep.badge else ep.label
        auto_tag = "  |  AUTO-PLAY ON" if self.auto_sequence else ""

        top_left_keys = "Episode\nPolicy\nScenario\nStatus\nTelemetry"
        top_left_vals = (
            f"{self.episode_idx + 1} / {len(self.episodes)}{auto_tag}\n"
            f"{policy_line}\n"
            f"{sc.name} (mu={sc.floor_friction_mu}, lag={sc.control_latency_ms:.0f}ms, "
            f"seam={sc.seam_height_m * 1000:.0f}mm, shove={sc.shove_impulse_n:.0f}N)\n"
            f"{self._status_line()}\n"
            f"t={self.last_sim_time:.2f}/{sc.duration_s:.1f}s  |  "
            f"dist={self.distance_m:+.2f}m  |  vx={self.mean_vx_m_s:+.2f}m/s  |  "
            f"tilt={self.tilt_deg:.1f} deg"
        )

        bottom_left_keys = "SPACE\nR / Backspace\n1-N / N / P\nS\nA"
        bottom_left_vals = (
            "Play / Pause / Replay from t=0\n"
            "Restart current run from t=0\n"
            "Switch policy (starts paused)\n"
            f"Slow-mo speed (current: {self.speed_scale:g}x)\n"
            f"Auto-play all w/ 1.5s countdown ({'ON' if self.auto_sequence else 'OFF'})"
        )

        return [
            (
                mujoco.mjtFontScale.mjFONTSCALE_150,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                top_left_keys,
                top_left_vals,
            ),
            (
                mujoco.mjtFontScale.mjFONTSCALE_100,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                bottom_left_keys,
                bottom_left_vals,
            ),
        ]


def launch_interactive_viewer(
    sim: Go1EvalSim,
    episodes: list[ViewerEpisode],
    title: str = "Unitree Go1 Interactive Viewer",
    realtime: bool = True,
    autoplay: bool = False,
) -> None:
    """Launch a passive 3D MuJoCo viewer that starts paused at t=0 with full replay/slow-mo HUD."""
    stepper = InteractiveEpisodeStepper(sim, episodes)
    if autoplay:
        stepper.auto_sequence = True
        stepper.load_episode(0, auto_play=False, countdown_s=stepper.default_countdown_s)

    key_queue: queue.Queue[int] = queue.Queue()

    def on_key(keycode: int) -> None:
        key_queue.put(int(keycode))

    print(f"\n=== {title} ===", flush=True)
    print(f"Loaded {len(episodes)} episode(s):", flush=True)
    for idx, ep in enumerate(episodes, start=1):
        badge_str = f" - {ep.badge}" if ep.badge else ""
        print(f"  [{idx}] {ep.label} ({ep.scenario.name}){badge_str}", flush=True)
    print("\nControls inside the 3D MuJoCo window:", flush=True)
    print("  SPACE             : Play / Pause / Replay current episode", flush=True)
    print("  R or Reset button : Restart current episode from t=0 (left sidebar has Reset!)", flush=True)
    print("  1-N / N / P       : Switch policy / episode (starts paused at t=0)", flush=True)
    print("  S                 : Cycle playback speed (1.0x / 0.5x / 0.25x slow-mo)", flush=True)
    print("  A                 : Auto-play all episodes with a 1.5s countdown", flush=True)
    if not autoplay:
        print("\nStarting PAUSED at t = 0.00 s so nothing happens abruptly - press SPACE when ready!\n", flush=True)
    else:
        print("\nAuto-play enabled - starting with a 1.5 s countdown!\n", flush=True)

    with mujoco.viewer.launch_passive(
        sim.model,
        sim.data,
        key_callback=on_key,
        show_left_ui=True,
        show_right_ui=False,
    ) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = sim.trunk_body_id
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -18
        viewer.cam.distance = 1.65

        # CRITICAL: viewer.set_texts() locks internally in MuJoCo 4.2.
        # Always call it OUTSIDE `with viewer.lock():` to prevent AB-BA deadlock on macOS.
        last_hud = stepper.hud_texts()
        viewer.set_texts(last_hud)
        viewer.sync()

        last_wall = time.perf_counter()
        batch_steps = 8  # 8 * 0.002s = 16 ms (~60 Hz visual sync)

        while viewer.is_running():
            now = time.perf_counter()
            wall_dt = min(now - last_wall, 0.1)
            last_wall = now
            steps_done = 0

            with viewer.lock():
                # 1. Drain keyboard events from the viewer thread
                while True:
                    try:
                        kc = key_queue.get_nowait()
                    except queue.Empty:
                        break
                    prev_state = stepper.state
                    prev_ep = stepper.episode_idx
                    prev_speed = stepper.speed_scale
                    stepper.handle_key(kc)
                    if stepper.episode_idx != prev_ep:
                        ep = stepper.current_episode
                        print(f"  -> Switched to [{stepper.episode_idx + 1}/{len(episodes)}] {ep.label} ({ep.scenario.name})", flush=True)
                    elif stepper.speed_scale != prev_speed:
                        print(f"  -> Playback speed: {stepper.speed_scale:g}x", flush=True)
                    elif stepper.state == "running" and prev_state in ("ready", "paused", "fell", "finished"):
                        print(f"  -> Playing {stepper.current_episode.label} from t={stepper.last_sim_time:.2f}s ({stepper.speed_scale:g}x)", flush=True)

                # 2. Catch clicks on MuJoCo's native left-sidebar 'Reset' button
                if stepper.detect_external_reset():
                    stepper.load_episode(stepper.episode_idx, auto_play=True)
                    print(
                        f"  -> Reset button clicked: restarting {stepper.current_episode.label} "
                        f"from t=0.00s ({stepper.speed_scale:g}x)",
                        flush=True,
                    )

                # 3. Advance countdown / auto-play hold timers
                event = stepper.advance_timers(wall_dt)
                if event == "started":
                    print(f"  -> Starting {stepper.current_episode.label} ({stepper.speed_scale:g}x)", flush=True)
                elif event == "auto_next":
                    print(f"  -> Next up: {stepper.current_episode.label} (countdown {stepper.default_countdown_s:.1f}s)", flush=True)

                # 4. Step physics when running
                if stepper.state == "running":
                    for _ in range(batch_steps):
                        active = stepper.step_once()
                        steps_done += 1
                        if not active:
                            if stepper.state == "fell":
                                print(
                                    f"  [{stepper.current_episode.label}] FELL at {stepper.fall_time_s:.3f}s "
                                    f"({stepper.fall_reason}) | dist={stepper.distance_m:+.2f}m",
                                    flush=True,
                                )
                            elif stepper.state == "finished":
                                print(
                                    f"  [{stepper.current_episode.label}] FINISHED | "
                                    f"dist={stepper.distance_m:+.2f}m | vx={stepper.mean_vx_m_s:+.2f}m/s",
                                    flush=True,
                                )
                            break

                hud = stepper.hud_texts()

            if hud != last_hud:
                viewer.set_texts(hud)
                last_hud = hud
            viewer.sync()

            if steps_done > 0 and realtime:
                target_sleep = (sim.dt * steps_done) / max(stepper.speed_scale, 0.05)
                remaining = target_sleep - (time.perf_counter() - now)
                if remaining > 0.0:
                    time.sleep(remaining)
            else:
                time.sleep(0.025)
