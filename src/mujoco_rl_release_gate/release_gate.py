"""Automated 8-Gate Hardware & Sim-to-Real Release Certification Engine for Unitree Go1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
import numpy as np

from .config import Go1HardwareSpec, JOINT_NAMES, StressScenario
from .sim import EpisodeTrace, Go1EvalSim

VerdictStatus = Literal["PASS", "BLOCK"]


@dataclass(frozen=True)
class GateThresholds:
    """Release certification thresholds calibrated to Unitree Go1 electro-mechanical limits."""

    min_nominal_vx_m_s: float = 0.15        # G1: Nominal forward locomotion competence
    max_in_odd_fall_rate: float = 0.0       # G2: Zero falls across all 7 in-ODD certification runs
    max_latency_fall_rate: float = 0.0      # G3: Zero falls under 20 ms & 30 ms transport lag
    min_seam_vx_ratio: float = 0.70         # G4: Retain >=70% nominal speed over 14 mm floor seams
    max_hf_chatter_pct: float = 15.0        # C1: >15 Hz torque FFT spectral power cap
    max_rms_current_a: float = 6.2          # C2: Pack RMS current cap (A)
    max_eq_winding_temp_c: float = 75.0     # C2: Worst-joint steady-state I^2*R winding temp (C)
    max_torque_saturation_pct: float = 2.0  # C3: % of 500 Hz joint-ticks hitting >=98% torque limit
    max_nominal_foot_slip_m_s: float = 0.08 # C4: Mean foot tangential slip speed on nominal floor
    max_action_rate_rad_s: float = 12.0     # C4: Mean 50 Hz policy action-rate norm (rad/s)

    # Slightly looser criteria for out-of-distribution cliff boundary mapping
    odd_max_slip_m_s: float = 0.12
    odd_max_sat_pct: float = 5.0
    odd_max_chatter_pct: float = 15.0


def compute_hardware_metrics(
    trace: EpisodeTrace,
    hw_spec: Go1HardwareSpec | None = None,
    spectrum_bins: int = 80,
) -> dict[str, Any]:
    """Compute full 500 Hz hardware-health metrics & downsampled FFT spectrum from an EpisodeTrace."""
    spec = hw_spec or Go1HardwareSpec()
    limits = np.array(
        [spec.knee_torque_limit_nm if "calf" in n else spec.hip_torque_limit_nm for n in JOINT_NAMES],
        dtype=np.float64,
    )

    if len(trace.torques_nm) == 0:
        return {
            "hf_torque_chatter_pct": 0.0,
            "rms_current_a": 0.0,
            "worst_joint_rms_current_a": 0.0,
            "steady_state_eq_temp_c": spec.ambient_temp_c,
            "torque_saturation_pct": 0.0,
            "peak_torque_nm": 0.0,
            "mean_foot_slip_m_s": 0.0,
            "mean_action_rate_rad_s": 0.0,
            "spectrum": {"freqs_hz": [], "power_pct": []},
        }

    # C1: High-frequency (>15 Hz) torque FFT chatter ratio
    hf_chatter_pct = trace.high_freq_torque_ratio(15.0) * 100.0

    # Downsampled normalized FFT power spectrum (0–60 Hz) for dashboard visualization
    freqs_out: list[float] = []
    power_out: list[float] = []
    if len(trace.times_s) >= 64:
        ac = trace.torques_nm - np.mean(trace.torques_nm, axis=0, keepdims=True)
        freqs = np.fft.rfftfreq(ac.shape[0], d=trace.dt_s)
        power = np.sum(np.abs(np.fft.rfft(ac, axis=0)) ** 2, axis=1)
        total = float(np.sum(power[1:])) if len(power) > 1 else 0.0
        if total > 1e-9:
            mask = (freqs > 0.0) & (freqs <= 60.0)
            f_sel = freqs[mask]
            p_sel = (power[mask] / total) * 100.0
            edges = np.linspace(0.0, 60.0, spectrum_bins + 1)
            for i in range(spectrum_bins):
                in_bin = (f_sel >= edges[i]) & (f_sel < edges[i + 1])
                freqs_out.append(round(float(0.5 * (edges[i] + edges[i + 1])), 2))
                power_out.append(round(float(np.sum(p_sel[in_bin])), 4))

    # C2: Pack RMS current + worst-joint steady-state equilibrium temperature (T_amb + I^2*R / h_cool)
    rms_current = float(np.sqrt(np.mean(trace.currents_a**2)))
    per_joint_rms = np.sqrt(np.mean(trace.currents_a**2, axis=0))
    worst_joint_idx = int(np.argmax(per_joint_rms))
    worst_joint_rms = float(per_joint_rms[worst_joint_idx])
    eq_temp_c = spec.ambient_temp_c + (
        (worst_joint_rms**2) * spec.winding_resistance_ohm
    ) / spec.thermal_dissipation_w_per_c

    # C3: Actuator torque saturation duty cycle (% of 500 Hz joint-ticks >=98% limit)
    sat_mask = np.abs(trace.torques_nm) >= (0.98 * limits[None, :])
    sat_pct = float(np.mean(sat_mask) * 100.0)

    return {
        "hf_torque_chatter_pct": round(hf_chatter_pct, 2),
        "rms_current_a": round(rms_current, 2),
        "worst_joint_name": JOINT_NAMES[worst_joint_idx],
        "worst_joint_rms_current_a": round(worst_joint_rms, 2),
        "steady_state_eq_temp_c": round(eq_temp_c, 2),
        "torque_saturation_pct": round(sat_pct, 2),
        "peak_torque_nm": round(float(np.max(np.abs(trace.torques_nm))), 2),
        "mean_foot_slip_m_s": round(float(np.mean(trace.foot_slip_speed_m_s)), 3),
        "mean_action_rate_rad_s": round(
            float(np.mean(trace.action_rate_rad_s)) if len(trace.action_rate_rad_s) else 0.0, 2
        ),
        "spectrum": {"freqs_hz": freqs_out, "power_pct": power_out},
    }


@dataclass(frozen=True)
class GateResult:
    """Result for one automated release certification gate (G1–G4 or C1–C4)."""

    gate_id: str
    name: str
    passed: bool
    measured: str
    threshold: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "name": self.name,
            "passed": self.passed,
            "measured": self.measured,
            "threshold": self.threshold,
            "detail": self.detail,
        }


@dataclass
class ReleaseVerdict:
    """Complete release certification report for one locomotion policy."""

    policy_name: str
    verdict: VerdictStatus
    gates_passed: int
    gates_total: int
    gates: list[GateResult]
    blocking_reasons: list[str]
    scenario_results: list[dict[str, Any]]
    nominal_spectrum: dict[str, list[float]]
    odd_sweeps: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    certified_odd_envelope: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "verdict": self.verdict,
            "gates_passed": self.gates_passed,
            "gates_total": self.gates_total,
            "blocking_reasons": self.blocking_reasons,
            "gates": [g.to_dict() for g in self.gates],
            "scenario_results": self.scenario_results,
            "nominal_spectrum": self.nominal_spectrum,
            "odd_sweeps": self.odd_sweeps,
            "certified_odd_envelope": self.certified_odd_envelope,
        }

    def to_markdown(self) -> str:
        lines = [
            f"### `{self.policy_name}` — **{self.verdict}** ({self.gates_passed}/{self.gates_total} gates)",
            "",
            "| Gate | Criterion | Measured | Threshold | Status |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
        for g in self.gates:
            badge = "PASS" if g.passed else "BLOCK"
            lines.append(f"| `{g.gate_id}` | {g.name} | `{g.measured}` | `{g.threshold}` | **{badge}** |")

        if self.blocking_reasons:
            lines.extend(["", "**Blocking Reasons:**"])
            for reason in self.blocking_reasons:
                lines.append(f"- {reason}")

        if self.certified_odd_envelope:
            env = self.certified_odd_envelope
            lines.extend(
                [
                    "",
                    "**Certified ODD Envelope (Empirical Cliff Boundaries):** "
                    f"Min Friction `mu >= {env.get('min_safe_friction_mu', 'NONE')}` | "
                    f"Max Latency `{env.get('max_safe_latency_ms', 'NONE')} ms` | "
                    f"Max Payload `+{env.get('max_safe_payload_kg', 'NONE')} kg` | "
                    f"Max Lateral Shove `{env.get('max_safe_shove_n', 'NONE')} N`",
                ]
            )
        return "\n".join(lines)


class ReleaseGateEvaluator:
    """Runs the 7-scenario in-ODD certification suite, 4-axis ODD cliff sweeps & 8 release gates."""

    def __init__(
        self,
        sim: Go1EvalSim | None = None,
        thresholds: GateThresholds | None = None,
        hw_spec: Go1HardwareSpec | None = None,
    ) -> None:
        self._owns_sim = sim is None
        self.hw_spec = hw_spec or (sim.hw_spec if sim is not None else Go1HardwareSpec())
        self.sim = sim or Go1EvalSim(hw_spec=self.hw_spec)
        self.thresholds = thresholds or GateThresholds()

    def close(self) -> None:
        if self._owns_sim:
            self.sim.close()

    @staticmethod
    def in_odd_certification_suite() -> list[StressScenario]:
        """7 seeded 4.0 s certification scenarios spanning nominal and stressed ODD corners."""
        return [
            StressScenario(name="nominal_flat", duration_s=4.0, floor_friction_mu=0.85, control_latency_ms=0.0),
            StressScenario(name="slippery_epoxy_mu035", duration_s=4.0, floor_friction_mu=0.35),
            StressScenario(name="latency_20ms", duration_s=4.0, control_latency_ms=20.0),
            StressScenario(name="latency_30ms", duration_s=4.0, control_latency_ms=30.0),
            StressScenario(
                name="payload_2kg_com_shift",
                duration_s=4.0,
                payload_mass_kg=2.0,
                payload_com_shift_x_m=0.025,
            ),
            StressScenario(name="warehouse_seams_14mm", duration_s=4.0, seam_height_m=0.014),
            StressScenario(
                name="shove_70N_and_noisy_imu",
                duration_s=4.0,
                shove_time_s=1.5,
                shove_impulse_n=70.0,
                imu_gyro_noise_std=0.20,
                imu_gravity_noise_std=0.04,
            ),
        ]

    def _is_odd_point_safe(self, fell: bool, metrics: dict[str, Any]) -> bool:
        th = self.thresholds
        return (
            (not fell)
            and (metrics["mean_foot_slip_m_s"] < th.odd_max_slip_m_s)
            and (metrics["torque_saturation_pct"] < th.odd_max_sat_pct)
            and (metrics["hf_torque_chatter_pct"] < th.odd_max_chatter_pct)
        )

    def run_odd_cliff_sweeps(self, policy) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        """Sweep friction, latency, payload, and lateral shove to locate empirical ODD cliffs."""
        axes: dict[str, list[tuple[float, StressScenario]]] = {
            "friction_mu": [
                (v, StressScenario(name=f"mu_{v}", duration_s=3.0, floor_friction_mu=v))
                for v in (0.85, 0.50, 0.35, 0.20, 0.12)
            ],
            "latency_ms": [
                (v, StressScenario(name=f"lag_{int(v)}ms", duration_s=3.0, control_latency_ms=v))
                for v in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0)
            ],
            "payload_kg": [
                (
                    v,
                    StressScenario(
                        name=f"payload_{v}kg",
                        duration_s=3.0,
                        payload_mass_kg=v,
                        payload_com_shift_x_m=0.012 * v,
                    ),
                )
                for v in (0.0, 1.0, 2.0, 3.0, 4.5)
            ],
            "shove_n": [
                (
                    v,
                    StressScenario(
                        name=f"shove_{int(v)}N",
                        duration_s=3.0,
                        shove_time_s=1.2,
                        shove_impulse_n=v,
                    ),
                )
                for v in (0.0, 40.0, 70.0, 100.0, 130.0)
            ],
        }

        sweeps: dict[str, list[dict[str, Any]]] = {}
        for axis_name, points in axes.items():
            rows: list[dict[str, Any]] = []
            for value, scenario in points:
                trace = self.sim.run_episode(policy, scenario, stop_on_fall=True)
                m = compute_hardware_metrics(trace, self.hw_spec)
                safe = self._is_odd_point_safe(trace.fell, m)
                rows.append(
                    {
                        "value": value,
                        "fell": trace.fell,
                        "safe": safe,
                        "mean_vx_m_s": round(trace.mean_vx_m_s, 3),
                        "distance_m": round(trace.distance_m, 3),
                        "hf_torque_chatter_pct": m["hf_torque_chatter_pct"],
                        "rms_current_a": m["rms_current_a"],
                        "steady_state_eq_temp_c": m["steady_state_eq_temp_c"],
                        "torque_saturation_pct": m["torque_saturation_pct"],
                        "mean_foot_slip_m_s": m["mean_foot_slip_m_s"],
                    }
                )
            sweeps[axis_name] = rows

        # Compute empirical safe boundary per axis (stops at first unsafe step from nominal!)
        def _first_cliff(rows: list[dict[str, Any]], default_none: str = "NONE"):
            last_safe = None
            for r in rows:
                if r["safe"]:
                    last_safe = r["value"]
                else:
                    break
            return last_safe if last_safe is not None else default_none

        envelope = {
            "min_safe_friction_mu": _first_cliff(sweeps["friction_mu"]),
            "max_safe_latency_ms": _first_cliff(sweeps["latency_ms"]),
            "max_safe_payload_kg": _first_cliff(sweeps["payload_kg"]),
            "max_safe_shove_n": _first_cliff(sweeps["shove_n"]),
        }
        return sweeps, envelope

    def evaluate(self, policy, run_odd_sweeps: bool = True) -> ReleaseVerdict:
        """Evaluate any LocomotionPolicy against all 8 hardware & sim-to-real release gates."""
        suite = self.in_odd_certification_suite()
        scenario_rows: list[dict[str, Any]] = []
        by_name: dict[str, tuple[EpisodeTrace, dict[str, Any]]] = {}

        for sc in suite:
            trace = self.sim.run_episode(policy, sc, stop_on_fall=True)
            hw = compute_hardware_metrics(trace, self.hw_spec)
            by_name[sc.name] = (trace, hw)
            row = trace.summary_dict()
            row.update({k: v for k, v in hw.items() if k != "spectrum"})
            scenario_rows.append(row)

        th = self.thresholds
        nom_tr, nom_hw = by_name["nominal_flat"]
        seam_tr, _ = by_name["warehouse_seams_14mm"]
        lat20_tr, _ = by_name["latency_20ms"]
        lat30_tr, _ = by_name["latency_30ms"]

        in_odd_falls = sum(1 for tr, _ in by_name.values() if tr.fell)
        in_odd_fall_rate = in_odd_falls / len(by_name)
        lat_falls = int(lat20_tr.fell) + int(lat30_tr.fell)
        lat_fall_rate = lat_falls / 2.0

        seam_ratio = (
            (seam_tr.mean_vx_m_s / nom_tr.mean_vx_m_s)
            if (not nom_tr.fell and nom_tr.mean_vx_m_s > 0.05 and not seam_tr.fell)
            else 0.0
        )

        max_hf_chatter = max(hw["hf_torque_chatter_pct"] for _, hw in by_name.values())
        max_rms_current = max(hw["rms_current_a"] for _, hw in by_name.values())
        max_eq_temp = max(hw["steady_state_eq_temp_c"] for _, hw in by_name.values())
        max_sat_pct = max(hw["torque_saturation_pct"] for _, hw in by_name.values())
        nom_slip = nom_hw["mean_foot_slip_m_s"]
        max_act_rate = max(hw["mean_action_rate_rad_s"] for _, hw in by_name.values())

        gates = [
            GateResult(
                gate_id="G1",
                name="Nominal Locomotion Competence",
                passed=(not nom_tr.fell) and (nom_tr.mean_vx_m_s >= th.min_nominal_vx_m_s),
                measured=f"{nom_tr.mean_vx_m_s:.2f} m/s" + (" (FELL)" if nom_tr.fell else ""),
                threshold=f">= {th.min_nominal_vx_m_s:.2f} m/s, 0 falls",
                detail="Verifies forward walking competence on flat nominal floor.",
            ),
            GateResult(
                gate_id="G2",
                name="In-ODD Fall Rate",
                passed=in_odd_fall_rate <= th.max_in_odd_fall_rate,
                measured=f"{in_odd_falls}/{len(by_name)} falls ({in_odd_fall_rate*100:.0f}%)",
                threshold=f"<= {th.max_in_odd_fall_rate*100:.0f}%",
                detail="Zero collapses allowed across nominal, slippery, lag, payload, seam, and shove runs.",
            ),
            GateResult(
                gate_id="G3",
                name="Transport Latency Stability (20/30 ms)",
                passed=lat_fall_rate <= th.max_latency_fall_rate,
                measured=f"{lat_falls}/2 falls",
                threshold="0/2 falls",
                detail="Catches phase-margin collapse when unsmoothed high-gain feedback meets CAN/inference lag.",
            ),
            GateResult(
                gate_id="G4",
                name="14 mm Warehouse Seam Clearance",
                passed=(not seam_tr.fell) and (seam_ratio >= th.min_seam_vx_ratio),
                measured=f"{seam_ratio*100:.0f}% speed ({seam_tr.mean_vx_m_s:.2f} m/s)",
                threshold=f">= {th.min_seam_vx_ratio*100:.0f}% of nominal",
                detail="Ensures sufficient swing clearance over expansion joints without stalling or tripping.",
            ),
            GateResult(
                gate_id="C1",
                name="Torque FFT Chatter (>15 Hz)",
                passed=max_hf_chatter <= th.max_hf_chatter_pct,
                measured=f"{max_hf_chatter:.1f}%",
                threshold=f"<= {th.max_hf_chatter_pct:.1f}%",
                detail="Separates useful locomotion torque (<15 Hz) from destructive gear-pitting buzz (>=15 Hz).",
            ),
            GateResult(
                gate_id="C2",
                name="I^2*R Continuous Thermal Envelope",
                passed=(max_rms_current <= th.max_rms_current_a) and (max_eq_temp <= th.max_eq_winding_temp_c),
                measured=f"{max_rms_current:.2f} A / {max_eq_temp:.1f} C eq",
                threshold=f"<= {th.max_rms_current_a:.1f} A & <= {th.max_eq_winding_temp_c:.0f} C",
                detail="Prevents continuous winding overheat based on steady-state equilibrium temperature.",
            ),
            GateResult(
                gate_id="C3",
                name="Actuator Torque Saturation Duty Cycle",
                passed=max_sat_pct <= th.max_torque_saturation_pct,
                measured=f"{max_sat_pct:.2f}%",
                threshold=f"<= {th.max_torque_saturation_pct:.1f}%",
                detail="Blocks policies that slam actuators into torque limits (>98% of 23.7/35.55 Nm).",
            ),
            GateResult(
                gate_id="C4",
                name="Foot Slip & 50 Hz Command Smoothness",
                passed=(nom_slip <= th.max_nominal_foot_slip_m_s) and (max_act_rate <= th.max_action_rate_rad_s),
                measured=f"{nom_slip:.3f} m/s / {max_act_rate:.1f} rad/s",
                threshold=f"<= {th.max_nominal_foot_slip_m_s:.2f} m/s & <= {th.max_action_rate_rad_s:.1f} rad/s",
                detail="Catches foot scuffing/pad wear and jerky 50 Hz policy commands.",
            ),
        ]

        gates_passed = sum(1 for g in gates if g.passed)
        blocking = [f"{g.gate_id} ({g.name}): {g.measured} vs {g.threshold}" for g in gates if not g.passed]
        verdict: VerdictStatus = "PASS" if gates_passed == len(gates) else "BLOCK"

        sweeps: dict[str, list[dict[str, Any]]] = {}
        envelope: dict[str, Any] = {}
        if run_odd_sweeps:
            sweeps, envelope = self.run_odd_cliff_sweeps(policy)

        return ReleaseVerdict(
            policy_name=getattr(policy, "name", policy.__class__.__name__),
            verdict=verdict,
            gates_passed=gates_passed,
            gates_total=len(gates),
            gates=gates,
            blocking_reasons=blocking,
            scenario_results=scenario_rows,
            nominal_spectrum=nom_hw["spectrum"],
            odd_sweeps=sweeps,
            certified_odd_envelope=envelope,
        )
