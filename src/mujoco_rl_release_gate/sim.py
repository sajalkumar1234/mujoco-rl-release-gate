"""500 Hz Unitree Go1 Evaluation Simulator with 50 Hz Policy Loop & Reality-Gap Injection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import mujoco
import numpy as np
from PIL import Image

from .config import (
    ARENA_XML_PATH,
    FOOT_GEOM_NAMES,
    Go1HardwareSpec,
    HOME_JOINT_POS,
    JOINT_NAMES,
    StressScenario,
)


@dataclass
class EpisodeTrace:
    """High-rate (500 Hz) physical & hardware-health trace from one evaluation episode."""

    scenario_name: str
    policy_name: str
    dt_s: float
    times_s: np.ndarray              # [T]
    torques_nm: np.ndarray           # [T, 12] — 500 Hz raw torques for FFT chatter analysis!
    currents_a: np.ndarray           # [T, 12]
    temps_c: np.ndarray              # [T, 12]
    trunk_pos: np.ndarray            # [T, 3]
    trunk_vel: np.ndarray            # [T, 3]
    tilt_deg: np.ndarray             # [T]
    foot_slip_speed_m_s: np.ndarray  # [T, 4] tangential speed while in contact
    foot_contact_n: np.ndarray       # [T, 4] normal contact load per foot
    action_rate_rad_s: np.ndarray    # [T_policy] 50 Hz policy command jerk/rate
    fell: bool
    fall_time_s: float | None
    fall_reason: str
    distance_m: float
    mean_vx_m_s: float

    def high_freq_torque_ratio(self, cutoff_hz: float = 15.0) -> float:
        """Fraction of total AC torque spectral power lying above `cutoff_hz` (catches motor chatter!)."""
        if len(self.times_s) < 64:
            return 0.0
        # Remove DC gravity bias per joint before FFT so we measure dynamic oscillation power
        ac = self.torques_nm - np.mean(self.torques_nm, axis=0, keepdims=True)
        freqs = np.fft.rfftfreq(ac.shape[0], d=self.dt_s)
        power = np.abs(np.fft.rfft(ac, axis=0)) ** 2
        total_power = float(np.sum(power[1:]))  # exclude DC bin 0
        if total_power < 1e-6:
            return 0.0
        hf_power = float(np.sum(power[freqs >= cutoff_hz]))
        return hf_power / total_power

    def summary_dict(self) -> dict:
        rms_current = float(np.sqrt(np.mean(self.currents_a**2))) if len(self.currents_a) else 0.0
        max_temp = float(np.max(self.temps_c)) if len(self.temps_c) else 25.0
        peak_torque = float(np.max(np.abs(self.torques_nm))) if len(self.torques_nm) else 0.0
        mean_slip = float(np.mean(self.foot_slip_speed_m_s)) if len(self.foot_slip_speed_m_s) else 0.0
        mean_act_rate = float(np.mean(self.action_rate_rad_s)) if len(self.action_rate_rad_s) else 0.0
        return {
            "scenario": self.scenario_name,
            "policy": self.policy_name,
            "fell": self.fell,
            "fall_time_s": round(self.fall_time_s, 3) if self.fall_time_s is not None else None,
            "fall_reason": self.fall_reason,
            "distance_m": round(self.distance_m, 3),
            "mean_vx_m_s": round(self.mean_vx_m_s, 3),
            "hf_torque_chatter_pct": round(self.high_freq_torque_ratio(15.0) * 100.0, 2),
            "rms_current_a": round(rms_current, 2),
            "peak_temp_c": round(max_temp, 2),
            "peak_torque_nm": round(peak_torque, 2),
            "mean_foot_slip_m_s": round(mean_slip, 3),
            "mean_action_rate_rad_s": round(mean_act_rate, 2),
        }


class Go1EvalSim:
    """500 Hz MuJoCo Unitree Go1 simulator running 50 Hz locomotion policies under injected stress."""

    def __init__(
        self,
        xml_path: str | Path = ARENA_XML_PATH,
        hw_spec: Go1HardwareSpec | None = None,
        policy_hz: int = 50,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        self.xml_path = Path(xml_path)
        self.hw_spec = hw_spec or Go1HardwareSpec()
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.substeps_per_policy_tick = max(1, int(round((1.0 / policy_hz) / self.dt)))

        self.trunk_body_id = self.model.body("trunk").id
        self.floor_geom_id = self.model.geom("floor").id
        self.foot_geom_ids = [self.model.geom(name).id for name in FOOT_GEOM_NAMES]
        self.foot_site_ids = [self.model.site(name).id for name in FOOT_GEOM_NAMES]
        self.seam_mocap_ids = [
            int(self.model.body_mocapid[self.model.body(f"seam_ridge_{i}").id])
            for i in (1, 2, 3)
        ]
        self.seam_geom_ids = [self.model.geom(f"seam_ridge_{i}_geom").id for i in (1, 2, 3)]

        # Save nominal trunk inertial & floor friction so every episode resets hermetically
        self._nominal_trunk_mass = float(self.model.body_mass[self.trunk_body_id])
        self._nominal_trunk_inertia = self.model.body_inertia[self.trunk_body_id].copy()
        self._nominal_trunk_ipos = self.model.body_ipos[self.trunk_body_id].copy()
        self._nominal_geom_friction = self.model.geom_friction.copy()

        # Per-actuator torque constants (hip/thigh vs geared knee)
        self._kt = np.array(
            [
                self.hw_spec.knee_kt_nm_per_a if "calf" in n else self.hw_spec.hip_kt_nm_per_a
                for n in JOINT_NAMES
            ],
            dtype=np.float64,
        )
        self._temps_c = np.full(12, self.hw_spec.ambient_temp_c, dtype=np.float64)
        self._contact_wrench = np.zeros(6, dtype=np.float64)
        self._foot_vel6 = np.zeros(6, dtype=np.float64)

        self.render_width = render_width
        self.render_height = render_height
        self._renderer: mujoco.Renderer | None = None
        self._step_callback: Callable[[], None] | None = None

    def set_step_callback(self, callback: Callable[[], None] | None) -> None:
        self._step_callback = callback

    def reset_for_scenario(self, scenario: StressScenario) -> None:
        """Reset Go1 to standing home keyframe and inject scenario physics perturbations."""
        # Restore nominal physics parameters first
        self.model.body_mass[self.trunk_body_id] = self._nominal_trunk_mass
        self.model.body_inertia[self.trunk_body_id] = self._nominal_trunk_inertia
        self.model.body_ipos[self.trunk_body_id] = self._nominal_trunk_ipos
        self.model.geom_friction[:] = self._nominal_geom_friction

        # Inject unmodeled payload mass & CoM shift (properly scaling inertia + calling mj_setConst!)
        if scenario.payload_mass_kg > 0.0 or abs(scenario.payload_com_shift_x_m) > 1e-6:
            new_mass = self._nominal_trunk_mass + scenario.payload_mass_kg
            scale = new_mass / self._nominal_trunk_mass
            self.model.body_mass[self.trunk_body_id] = new_mass
            self.model.body_inertia[self.trunk_body_id] = self._nominal_trunk_inertia * scale
            shifted_ipos = self._nominal_trunk_ipos.copy()
            shifted_ipos[0] += scenario.payload_com_shift_x_m
            self.model.body_ipos[self.trunk_body_id] = shifted_ipos

        # Inject floor & seam friction (floor has priority=2 -> overrides Go1 foot priority=1!)
        self.model.geom_friction[self.floor_geom_id, 0] = scenario.floor_friction_mu
        self.model.geom_friction[self.floor_geom_id, 1] = scenario.floor_friction_mu * 0.025
        for sgid in self.seam_geom_ids:
            self.model.geom_friction[sgid, 0] = scenario.floor_friction_mu

        # Reset robot state to standing home keyframe
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.xfrc_applied[:] = 0.0

        # Position retractable floor seam ridges (geom half-height = 0.010 m)
        seam_x = (0.95, 1.85, 2.75)
        for idx, mid in enumerate(self.seam_mocap_ids):
            if scenario.seam_height_m > 0.0:
                z_center = scenario.seam_height_m - 0.010
            else:
                z_center = -0.050
            self.data.mocap_pos[mid] = [seam_x[idx], 0.0, z_center]

        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self._temps_c[:] = self.hw_spec.ambient_temp_c
        # Brief 100 ms settle on all 4 feet so contact state starts cleanly
        for _ in range(50):
            self.data.ctrl[:12] = HOME_JOINT_POS
            mujoco.mj_step(self.model, self.data)

    def _build_observation(
        self,
        scenario: StressScenario,
        last_action: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Build 48-dim `mujoco_playground`-style proprioceptive observation vector."""
        # Trunk rotation matrix (world -> body transpose)
        rot_wb = self.data.xmat[self.trunk_body_id].reshape(3, 3)
        rot_bw = rot_wb.T

        linvel_body = rot_bw @ self.data.qvel[:3]
        gyro_body = self.data.qvel[3:6].copy()
        gravity_body = rot_bw @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        if scenario.imu_gyro_noise_std > 0.0:
            gyro_body += rng.normal(0.0, scenario.imu_gyro_noise_std, size=3)
        if scenario.imu_gravity_noise_std > 0.0:
            gravity_body += rng.normal(0.0, scenario.imu_gravity_noise_std, size=3)
            norm = np.linalg.norm(gravity_body)
            if norm > 1e-6:
                gravity_body /= norm

        cmd = np.array([scenario.cmd_vx_m_s, scenario.cmd_vy_m_s, scenario.cmd_wz_rad_s], dtype=np.float64)
        q_rel = self.data.qpos[7:19] - HOME_JOINT_POS
        qd = self.data.qvel[6:18]

        return np.concatenate([linvel_body, gyro_body, gravity_body, cmd, q_rel, qd, last_action])

    def _update_thermal(self) -> np.ndarray:
        """First-order lumped I^2*R Joule heating + cooling across all 12 Go1 actuators."""
        torques = self.data.actuator_force[:12]
        currents = np.abs(torques) / self._kt
        p_joule = (currents**2) * self.hw_spec.winding_resistance_ohm
        p_cool = self.hw_spec.thermal_dissipation_w_per_c * (self._temps_c - self.hw_spec.ambient_temp_c)
        dtemp = ((p_joule - p_cool) / self.hw_spec.thermal_capacitance_j_per_c) * self.dt
        self._temps_c = np.maximum(self.hw_spec.ambient_temp_c, self._temps_c + dtemp)
        return currents

    def _measure_foot_contacts_and_slip(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (foot_normal_force_n [4], foot_tangential_slip_m_s [4])."""
        forces = np.zeros(4, dtype=np.float64)
        slips = np.zeros(4, dtype=np.float64)
        in_contact = [False, False, False, False]

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            for f_idx, fgid in enumerate(self.foot_geom_ids):
                if con.geom1 == fgid or con.geom2 == fgid:
                    mujoco.mj_contactForce(self.model, self.data, i, self._contact_wrench)
                    fn = abs(float(self._contact_wrench[0]))
                    forces[f_idx] += fn
                    if fn > 1.0:
                        in_contact[f_idx] = True

        for f_idx, sid in enumerate(self.foot_site_ids):
            if in_contact[f_idx]:
                mujoco.mj_objectVelocity(
                    self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, sid, self._foot_vel6, 0
                )
                # Linear velocity in world frame is indices 3:6; XY component is tangential slip
                slips[f_idx] = float(np.hypot(self._foot_vel6[3], self._foot_vel6[4]))

        return forces, slips

    def _check_fall(self) -> tuple[bool, str, float]:
        """Check torso height and roll/pitch tilt against fall limits."""
        trunk_z = float(self.data.xpos[self.trunk_body_id, 2])
        rot_wb = self.data.xmat[self.trunk_body_id].reshape(3, 3)
        # World up projected onto trunk z-axis = rot_wb[2, 2]
        cos_tilt = float(np.clip(rot_wb[2, 2], -1.0, 1.0))
        tilt_deg = float(np.degrees(np.arccos(cos_tilt)))

        if trunk_z < self.hw_spec.min_standing_height_m:
            return True, f"Torso collapsed (z={trunk_z:.3f}m < {self.hw_spec.min_standing_height_m:.3f}m)", tilt_deg
        if tilt_deg > self.hw_spec.max_tilt_deg:
            return True, f"Excessive body tilt ({tilt_deg:.1f} deg > {self.hw_spec.max_tilt_deg:.1f} deg)", tilt_deg
        return False, "", tilt_deg

    def run_episode(
        self,
        policy,
        scenario: StressScenario,
        stop_on_fall: bool = True,
    ) -> EpisodeTrace:
        """Execute a complete 50 Hz-over-500 Hz evaluation rollout and return full telemetry trace."""
        self.reset_for_scenario(scenario)
        policy.reset()
        rng = np.random.default_rng(scenario.seed)

        # Actuator transport latency ring buffer (in 500 Hz ticks)
        delay_steps = max(0, int(round((scenario.control_latency_ms / 1000.0) / self.dt)))
        cmd_queue: deque[np.ndarray] = deque([HOME_JOINT_POS.copy() for _ in range(delay_steps + 1)])

        total_physics_steps = int(round(scenario.duration_s / self.dt))
        start_x = float(self.data.xpos[self.trunk_body_id, 0])

        times_list: list[float] = []
        torques_list: list[np.ndarray] = []
        currents_list: list[np.ndarray] = []
        temps_list: list[np.ndarray] = []
        pos_list: list[np.ndarray] = []
        vel_list: list[np.ndarray] = []
        tilt_list: list[float] = []
        slip_list: list[np.ndarray] = []
        fcon_list: list[np.ndarray] = []
        act_rates: list[float] = []

        last_action = np.zeros(12, dtype=np.float64)
        prev_target_q = HOME_JOINT_POS.copy()
        policy_dt = self.substeps_per_policy_tick * self.dt
        curr_target_q = HOME_JOINT_POS.copy()

        fell = False
        fall_time_s: float | None = None
        fall_reason = ""

        for step in range(total_physics_steps):
            t_sim = step * self.dt

            # 50 Hz policy tick
            if step % self.substeps_per_policy_tick == 0:
                obs = self._build_observation(scenario, last_action, rng)
                curr_target_q = np.asarray(policy.act(obs, t_sim), dtype=np.float64)
                # Clip strictly to actuator ctrlrange
                curr_target_q = np.clip(
                    curr_target_q, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
                )
                act_rates.append(float(np.linalg.norm(curr_target_q - prev_target_q) / policy_dt))
                last_action = curr_target_q - HOME_JOINT_POS
                prev_target_q = curr_target_q.copy()

            # Push into latency queue and pop delayed actuator command
            cmd_queue.append(curr_target_q.copy())
            delayed_cmd = cmd_queue.popleft()
            self.data.ctrl[:12] = delayed_cmd

            # Optional lateral shove perturbation on trunk
            self.data.xfrc_applied[self.trunk_body_id, :] = 0.0
            if (
                scenario.shove_time_s is not None
                and scenario.shove_time_s <= t_sim < (scenario.shove_time_s + scenario.shove_duration_s)
            ):
                self.data.xfrc_applied[self.trunk_body_id, 1] = scenario.shove_impulse_n

            mujoco.mj_step(self.model, self.data)
            currents = self._update_thermal()
            f_con, f_slip = self._measure_foot_contacts_and_slip()
            is_fall, reason, tilt_deg = self._check_fall()

            times_list.append(t_sim)
            torques_list.append(self.data.actuator_force[:12].copy())
            currents_list.append(currents.copy())
            temps_list.append(self._temps_c.copy())
            pos_list.append(self.data.xpos[self.trunk_body_id].copy())
            vel_list.append(self.data.qvel[:3].copy())
            tilt_list.append(tilt_deg)
            slip_list.append(f_slip)
            fcon_list.append(f_con)

            if self._step_callback is not None:
                self._step_callback()

            if is_fall and not fell:
                fell = True
                fall_time_s = t_sim
                fall_reason = reason
                if stop_on_fall:
                    break

        end_x = float(self.data.xpos[self.trunk_body_id, 0])
        dist_m = end_x - start_x
        elapsed = max(times_list[-1] if times_list else self.dt, self.dt)

        return EpisodeTrace(
            scenario_name=scenario.name,
            policy_name=getattr(policy, "name", policy.__class__.__name__),
            dt_s=self.dt,
            times_s=np.asarray(times_list, dtype=np.float64),
            torques_nm=np.asarray(torques_list, dtype=np.float64),
            currents_a=np.asarray(currents_list, dtype=np.float64),
            temps_c=np.asarray(temps_list, dtype=np.float64),
            trunk_pos=np.asarray(pos_list, dtype=np.float64),
            trunk_vel=np.asarray(vel_list, dtype=np.float64),
            tilt_deg=np.asarray(tilt_list, dtype=np.float64),
            foot_slip_speed_m_s=np.asarray(slip_list, dtype=np.float64),
            foot_contact_n=np.asarray(fcon_list, dtype=np.float64),
            action_rate_rad_s=np.asarray(act_rates, dtype=np.float64),
            fell=fell,
            fall_time_s=fall_time_s,
            fall_reason=fall_reason,
            distance_m=dist_m,
            mean_vx_m_s=dist_m / elapsed,
        )

    def render_camera(self, camera_name: str = "tracking") -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render().copy()

    def save_camera_image(self, camera_name: str, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.render_camera(camera_name)).save(out)
        return out

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
