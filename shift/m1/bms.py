"""M1 BMS/PLC closed-loop controller, N+1 isolation guard, and latching alarm manager for DC-M1-01."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from shift.m1.contracts import (
    AlarmPriority,
    ATSSource,
    BreakerCommand,
    BreakerState,
    ControlMode,
    ElectricalCommands,
    ElectricalStepOutput,
    EquipmentCommand,
    M1BoundaryConditions,
    M1PlantConfig,
    M1SafetyViolation,
    M1UnitState,
    TESMode,
    ThermalCommands,
    ThermalStepOutput,
)
from shift.m1.spec_loader import get_m1_writable_tags, list_m1_controllable_units

_PRIORITY_ORDER: dict[AlarmPriority, int] = {"P1": 0, "P2": 1, "P3": 2}

_BOOL_CONTROL_TAGS: frozenset[str] = frozenset(
    {"CTL_GEN1_AUTOSYNC", "CTL_GEN2_AUTOSYNC", "CTL_CH_AUTO_STAGE"}
)

_VFD_TAGS: frozenset[str] = frozenset(
    {
        "VFD_CHWP1_HZ",
        "VFD_CHWP2_HZ",
        "VFD_CHWP3_HZ",
        "VFD_CT1_FAN_HZ",
        "VFD_CT2_FAN_HZ",
        "VFD_CT3_FAN_HZ",
        "VFD_CDU1_HZ",
        "VFD_CDU2_HZ",
        "VFD_CDU3_HZ",
    }
)

_UNIT_VFD_TAGS: dict[str, str] = {
    "CHWP-1": "VFD_CHWP1_HZ",
    "CHWP-2": "VFD_CHWP2_HZ",
    "CHWP-3": "VFD_CHWP3_HZ",
    "CT-1": "VFD_CT1_FAN_HZ",
    "CT-2": "VFD_CT2_FAN_HZ",
    "CT-3": "VFD_CT3_FAN_HZ",
    "CDU-1": "VFD_CDU1_HZ",
    "CDU-2": "VFD_CDU2_HZ",
    "CDU-3": "VFD_CDU3_HZ",
}

_CHILLER_IDS: tuple[str, str, str] = ("CH-1", "CH-2", "CH-3")
_CHWP_IDS: tuple[str, str, str] = ("CHWP-1", "CHWP-2", "CHWP-3")
_CWP_IDS: tuple[str, str, str] = ("CWP-1", "CWP-2", "CWP-3")
_CT_IDS: tuple[str, str, str] = ("CT-1", "CT-2", "CT-3")
_CDU_IDS: tuple[str, str, str] = ("CDU-1", "CDU-2", "CDU-3")
_CRAH_IDS: tuple[str, str, str, str] = ("CRAH-1", "CRAH-2", "CRAH-3", "CRAH-4")
_GEN_IDS: tuple[str, str] = ("GEN-1", "GEN-2")

_BREAKER_IDS: tuple[str, ...] = (
    "CB_UTIL_A",
    "CB_UTIL_B",
    "TIE_CB",
    "CB_GEN1",
    "CB_GEN2",
    "CB_CH1",
    "CB_CH2",
    "CB_CH3",
    "CB_CDU1",
    "CB_CDU2",
    "CB_CDU3",
)


class M1AlarmEvent(BaseModel):
    """Active or historical M1 BMS/SCADA alarm."""

    alarm_id: str
    priority: AlarmPriority
    tag: str
    node: str
    message: str
    raised_at_s: float
    cleared_at_s: float | None = None
    active: bool = True
    acknowledged: bool = False


@dataclass
class _PIController:
    """Discrete PI controller with conditional-integration anti-windup."""

    kp: float
    ki: float
    out_min: float
    out_max: float
    bias: float = 0.0
    integral: float = 0.0

    def reset(self, integral: float = 0.0) -> None:
        self.integral = integral

    def update(self, error: float, dt_s: float) -> float:
        p_term = self.kp * error
        raw_unsat = self.bias + p_term + self.integral
        saturating_high = raw_unsat >= self.out_max and error > 0.0
        saturating_low = raw_unsat <= self.out_min and error < 0.0
        if dt_s > 0.0 and not (saturating_high or saturating_low):
            self.integral += self.ki * error * dt_s
        int_min = self.out_min - self.bias
        int_max = self.out_max - self.bias
        self.integral = max(int_min, min(int_max, self.integral))
        out = self.bias + p_term + self.integral
        return max(self.out_min, min(self.out_max, out))


@dataclass(frozen=True)
class _AlarmRule:
    rule_key: str
    priority: AlarmPriority
    tag: str
    node: str
    raise_cond: bool
    clear_cond: bool
    message: str


def _bus_fed_by_utility(elec: ElectricalStepOutput) -> tuple[bool, bool]:
    """Return (swgr_a_has_util, swgr_b_has_util) given breaker topology and utility voltages."""
    util_a_live = elec.util_a_v > 100.0 and elec.breaker_states.get("CB_UTIL_A") == BreakerState.CLOSED
    util_b_live = elec.util_b_v > 100.0 and elec.breaker_states.get("CB_UTIL_B") == BreakerState.CLOSED
    tie_closed = elec.breaker_states.get("TIE_CB") == BreakerState.CLOSED
    if tie_closed:
        either = util_a_live or util_b_live
        return (either, either)
    return (util_a_live, util_b_live)


def _mech_bus_on_generator(elec: ElectricalStepOutput) -> bool:
    """True when BUS_MECH is energized exclusively by generator(s) (no utility grid backfeed)."""
    if not elec.bus_mech_energized:
        return False
    swgr_a_util, swgr_b_util = _bus_fed_by_utility(elec)
    ats_mech = elec.ats_states.get("ATS_MECH", ATSSource.SOURCE_A)
    if ats_mech == ATSSource.SOURCE_A:
        return not swgr_a_util
    if ats_mech == ATSSource.SOURCE_B:
        return not swgr_b_util
    return False


def _gen_headroom_for_mech_bus(elec: ElectricalStepOutput, config: M1PlantConfig) -> float:
    """Return available continuous generator headroom (kW) on the bus supplying BUS_MECH."""
    tie_closed = elec.breaker_states.get("TIE_CB") == BreakerState.CLOSED
    ats_mech = elec.ats_states.get("ATS_MECH", ATSSource.SOURCE_A)
    g1_closed = elec.breaker_states.get("CB_GEN1") == BreakerState.CLOSED and elec.gen1_state == M1UnitState.RUNNING
    g2_closed = elec.breaker_states.get("CB_GEN2") == BreakerState.CLOSED and elec.gen2_state == M1UnitState.RUNNING

    headroom = 0.0
    if tie_closed:
        if g1_closed:
            headroom += max(0.0, config.gen_continuous_kw - elec.gen1_kw)
        if g2_closed:
            headroom += max(0.0, config.gen_continuous_kw - elec.gen2_kw)
    elif ats_mech == ATSSource.SOURCE_A and g1_closed:
        headroom = max(0.0, config.gen_continuous_kw - elec.gen1_kw)
    elif ats_mech == ATSSource.SOURCE_B and g2_closed:
        headroom = max(0.0, config.gen_continuous_kw - elec.gen2_kw)
    return headroom


class M1BMSController:
    """Closed-loop BMS/PLC controller, N+1 isolation guard, and latching alarm manager for DC-M1-01."""

    def __init__(self) -> None:
        self._writable_specs: dict[str, dict[str, Any]] = get_m1_writable_tags()
        self._controllable_units: list[str] = list_m1_controllable_units()
        self._controllable_set: set[str] = set(self._controllable_units)

        self._config: M1PlantConfig = M1PlantConfig()
        self._setpoints: dict[str, float] = {}
        self._control_modes: dict[str, ControlMode] = {}
        self._live_vfd_hz: dict[str, float] = {}

        # Per-unit control state
        self._unit_modes: dict[str, ControlMode] = {}
        self._unit_hand_run: dict[str, bool] = {}
        self._isolated_units: set[str] = set()

        # Auto-staging & blackout safe re-staging state
        self._ch3_auto_staged: bool = False
        self._ch_stage_on_timer_s: float = 0.0
        self._ch_stage_off_timer_s: float = 0.0
        self._cdu3_auto_running: bool = False
        self._mech_post_blackout_hold: bool = False

        # Closed-loop PI controllers
        self._chw_dp_pid = _PIController(kp=0.14, ki=0.006, out_min=26.0, out_max=50.0, bias=42.0)
        self._cwp_dt_pid = _PIController(kp=1.4, ki=0.02, out_min=30.0, out_max=50.0, bias=45.0)
        self._cws_fan_pid = _PIController(kp=5.0, ki=0.08, out_min=15.0, out_max=50.0, bias=36.0)
        self._basin_makeup_pid = _PIController(kp=2.2, ki=0.02, out_min=0.0, out_max=1.0, bias=0.25)
        self._cdu_pump_pid = _PIController(kp=1.8, ki=0.03, out_min=32.0, out_max=50.0, bias=44.0)
        self._crah_fan_pids: list[_PIController] = [
            _PIController(kp=1.6, ki=0.025, out_min=28.0, out_max=50.0, bias=38.0) for _ in range(4)
        ]
        self._crah_valve_pids: list[_PIController] = [
            _PIController(kp=0.10, ki=0.005, out_min=0.10, out_max=1.0, bias=0.65) for _ in range(4)
        ]

        # Latching alarm manager state
        self._active_alarms: dict[str, M1AlarmEvent] = {}
        self._alarm_history: list[M1AlarmEvent] = []
        self._alarm_seq: int = 0

        self.reset(M1PlantConfig())

    def reset(
        self,
        config: M1PlantConfig,
        initial_overrides: dict[str, Any] | None = None,
    ) -> None:
        """Reset all setpoints, modes, staging timers, PI integrators, and alarms."""
        self._config = config
        self._setpoints = {
            tag: float(meta["default"]) for tag, meta in self._writable_specs.items()
        }
        self._control_modes = {tag: "AUTO" for tag in self._writable_specs}
        self._live_vfd_hz = {
            tag: float(self._writable_specs[tag]["default"]) for tag in _VFD_TAGS
        }

        self._unit_modes = {uid: "AUTO" for uid in self._controllable_units}
        self._unit_hand_run = {}
        self._isolated_units = set()

        self._ch3_auto_staged = False
        self._ch_stage_on_timer_s = 0.0
        self._ch_stage_off_timer_s = 0.0
        self._cdu3_auto_running = False
        self._mech_post_blackout_hold = False

        self._chw_dp_pid.reset()
        self._cwp_dt_pid.reset()
        self._cws_fan_pid.reset()
        self._basin_makeup_pid.reset()
        self._cdu_pump_pid.reset()
        for pid in self._crah_fan_pids:
            pid.reset()
        for pid in self._crah_valve_pids:
            pid.reset()

        self._active_alarms = {}
        self._alarm_history = []
        self._alarm_seq = 0

        if initial_overrides:
            self._apply_initial_overrides(initial_overrides)

    def _apply_initial_overrides(self, overrides: dict[str, Any]) -> None:
        hand_tags = set(overrides.get("hand_tags", []))
        for key, val in overrides.items():
            if key in self._writable_specs:
                if isinstance(val, (tuple, list)) and len(val) == 2:
                    self.set_point(key, float(val[0]), mode=val[1])
                else:
                    mode: ControlMode = "HAND" if (key in hand_tags or key in _VFD_TAGS) else "AUTO"
                    self.set_point(key, float(val), mode=mode)
            elif key == "isolated_units" and isinstance(val, (list, tuple, set)):
                for uid in val:
                    if uid in self._controllable_set:
                        self._isolated_units.add(uid)
                        self._unit_modes[uid] = "HAND"
                        self._unit_hand_run[uid] = False
            elif key == "unit_commands" and isinstance(val, dict):
                for uid, cmd in val.items():
                    if uid not in self._controllable_set:
                        continue
                    c_up = str(cmd).upper()
                    if c_up == "START":
                        self._unit_modes[uid] = "HAND"
                        self._unit_hand_run[uid] = True
                    elif c_up == "STOP":
                        self._unit_modes[uid] = "HAND"
                        self._unit_hand_run[uid] = False
                    elif c_up == "ISOLATE":
                        self._isolated_units.add(uid)
                        self._unit_modes[uid] = "HAND"
                        self._unit_hand_run[uid] = False
            elif key == "gen1_enable" and isinstance(val, bool):
                if val:
                    self._unit_modes["GEN-1"] = "HAND"
                    self._unit_hand_run["GEN-1"] = True
            elif key == "gen2_enable" and isinstance(val, bool):
                if val:
                    self._unit_modes["GEN-2"] = "HAND"
                    self._unit_hand_run["GEN-2"] = True

    # ==========================================================================
    # Operator Control Interface
    # ==========================================================================

    def set_point(
        self,
        tag: str,
        value: float,
        mode: ControlMode = "AUTO",
    ) -> dict[str, Any]:
        """Update a writable BMS setpoint, control switch, or HAND VFD override."""
        spec = self._writable_specs.get(tag)
        if spec is None:
            return {"ok": False, "tag": tag, "message": f"Tag '{tag}' is unknown or read-only."}

        lo = float(spec["min"])
        hi = float(spec["max"])
        raw_val = float(value)
        if raw_val < lo - 1e-9 or raw_val > hi + 1e-9:
            return {
                "ok": False,
                "tag": tag,
                "message": f"Value {raw_val} for '{tag}' is out of engineering bounds [{lo}, {hi}] {spec['unit']}.",
            }

        clamped = max(lo, min(hi, raw_val))
        if tag in _BOOL_CONTROL_TAGS:
            clamped = 1.0 if clamped >= 0.5 else 0.0
        elif tag == "SP_TES_MODE":
            clamped = float(int(round(clamped)))

        self._setpoints[tag] = clamped
        self._control_modes[tag] = mode
        if tag in _VFD_TAGS and mode == "HAND":
            self._live_vfd_hz[tag] = clamped

        if tag in _VFD_TAGS:
            msg = (
                f"Pinned {tag} to {clamped:.2f} Hz in HAND mode."
                if mode == "HAND"
                else f"Released {tag} to AUTO closed-loop BMS control."
            )
        else:
            msg = f"Updated {tag} = {clamped:.3g} {spec['unit']} (mode={mode})."

        return {
            "ok": True,
            "tag": tag,
            "value": clamped,
            "mode": mode,
            "unit": spec["unit"],
            "message": msg,
        }

    def set_demand_limit(self, unit_id: str, kw_limit_pct: float) -> dict[str, Any]:
        """Update chiller electrical demand limit (`KW_LIMIT_CH1..3`)."""
        mapping = {"CH-1": "KW_LIMIT_CH1", "CH-2": "KW_LIMIT_CH2", "CH-3": "KW_LIMIT_CH3"}
        tag = mapping.get(unit_id.strip().upper())
        if tag is None:
            return {
                "ok": False,
                "unit_id": unit_id,
                "message": f"set_demand_limit only applies to CH-1, CH-2, or CH-3 (got '{unit_id}').",
            }
        res = self.set_point(tag, kw_limit_pct, mode="AUTO")
        res["unit_id"] = unit_id.strip().upper()
        res["kw_limit_pct"] = res.get("value", kw_limit_pct)
        return res

    def command_equipment(
        self,
        unit_id: str,
        cmd: EquipmentCommand,
        elec_out: ElectricalStepOutput | None,
        therm_out: ThermalStepOutput | None,
        bc: M1BoundaryConditions | None = None,
        t_s: float = 0.0,
        phase: Literal["episode", "post_submit_hold"] = "episode",
    ) -> dict[str, Any]:
        """Execute an equipment START/STOP/AUTO/ISOLATE/UNISOLATE command with N+1 guard."""
        if unit_id not in self._controllable_set:
            return {
                "ok": False,
                "unit_id": unit_id,
                "cmd": cmd,
                "message": f"Unknown or non-controllable unit_id: '{unit_id}'.",
                "safety_violation": None,
            }

        if cmd == "START":
            if unit_id in self._isolated_units:
                return {
                    "ok": False,
                    "unit_id": unit_id,
                    "cmd": cmd,
                    "message": f"{unit_id} is ISOLATED. Issue UNISOLATE before START.",
                    "safety_violation": None,
                }
            # Check anti-short-cycle lockout on chillers
            if unit_id in _CHILLER_IDS and therm_out is not None:
                idx = _CHILLER_IDS.index(unit_id)
                if therm_out.ch_states[idx] == M1UnitState.LOCKED_OUT:
                    return {
                        "ok": False,
                        "unit_id": unit_id,
                        "cmd": cmd,
                        "message": f"{unit_id} restart blocked by anti-short-cycle lockout.",
                        "safety_violation": None,
                    }
            self._unit_modes[unit_id] = "HAND"
            self._unit_hand_run[unit_id] = True
            return {
                "ok": True,
                "unit_id": unit_id,
                "cmd": cmd,
                "mode": "HAND",
                "message": f"Commanded {unit_id} START (HAND).",
                "safety_violation": None,
            }

        if cmd == "STOP":
            violation = self._check_unit_isolation_safety(
                unit_id=unit_id,
                cmd="STOP",
                elec_out=elec_out,
                therm_out=therm_out,
                bc=bc,
                t_s=t_s,
                phase=phase,
            )
            self._unit_modes[unit_id] = "HAND"
            self._unit_hand_run[unit_id] = False
            if unit_id == "CH-3":
                self._ch3_auto_staged = False
                self._ch_stage_on_timer_s = 0.0
            if unit_id == "CDU-3":
                self._cdu3_auto_running = False
            msg = f"Commanded {unit_id} STOP (HAND)."
            if violation is not None:
                msg += f" WARNING: {violation.detail}"
            return {
                "ok": True,
                "unit_id": unit_id,
                "cmd": cmd,
                "mode": "HAND",
                "message": msg,
                "safety_violation": violation,
            }

        if cmd == "AUTO":
            if unit_id in self._isolated_units:
                return {
                    "ok": False,
                    "unit_id": unit_id,
                    "cmd": cmd,
                    "message": f"{unit_id} is ISOLATED. Issue UNISOLATE before returning to AUTO.",
                    "safety_violation": None,
                }
            # Bumpless transfer for standby units currently running
            if unit_id == "CH-3" and therm_out is not None:
                if therm_out.ch_states[2] in (M1UnitState.RUNNING, M1UnitState.STARTING):
                    self._ch3_auto_staged = True
                    self._ch_stage_off_timer_s = 0.0
            if unit_id == "CDU-3" and therm_out is not None:
                if therm_out.cdu_states[2] in (M1UnitState.RUNNING, M1UnitState.STARTING):
                    # Keep CDU-3 running in AUTO if another CDU is offline/isolated
                    other_running = sum(
                        1
                        for i in (0, 1)
                        if therm_out.cdu_states[i] == M1UnitState.RUNNING
                        and _CDU_IDS[i] not in self._isolated_units
                    )
                    self._cdu3_auto_running = other_running < 2
            self._unit_modes[unit_id] = "AUTO"
            self._unit_hand_run.pop(unit_id, None)
            vfd_tag = _UNIT_VFD_TAGS.get(unit_id)
            if vfd_tag is not None:
                self._control_modes[vfd_tag] = "AUTO"
            return {
                "ok": True,
                "unit_id": unit_id,
                "cmd": cmd,
                "mode": "AUTO",
                "message": f"Returned {unit_id} to AUTO BMS control.",
                "safety_violation": None,
            }

        if cmd == "ISOLATE":
            if unit_id in self._isolated_units:
                return {
                    "ok": True,
                    "unit_id": unit_id,
                    "cmd": cmd,
                    "isolated": True,
                    "message": f"{unit_id} is already ISOLATED.",
                    "safety_violation": None,
                }
            violation = self._check_unit_isolation_safety(
                unit_id=unit_id,
                cmd="ISOLATE",
                elec_out=elec_out,
                therm_out=therm_out,
                bc=bc,
                t_s=t_s,
                phase=phase,
            )
            self._isolated_units.add(unit_id)
            self._unit_modes[unit_id] = "HAND"
            self._unit_hand_run[unit_id] = False
            if unit_id == "CH-3":
                self._ch3_auto_staged = False
            if unit_id == "CDU-3":
                self._cdu3_auto_running = False
            msg = f"Isolated {unit_id}."
            if violation is not None:
                msg += f" SAFETY VIOLATION: {violation.detail}"
            return {
                "ok": True,
                "unit_id": unit_id,
                "cmd": cmd,
                "isolated": True,
                "message": msg,
                "safety_violation": violation,
            }

        if cmd == "UNISOLATE":
            self._isolated_units.discard(unit_id)
            self._unit_modes[unit_id] = "AUTO"
            self._unit_hand_run.pop(unit_id, None)
            return {
                "ok": True,
                "unit_id": unit_id,
                "cmd": cmd,
                "isolated": False,
                "mode": "AUTO",
                "message": f"Unisolated {unit_id} and returned to AUTO.",
                "safety_violation": None,
            }

        return {
            "ok": False,
            "unit_id": unit_id,
            "cmd": cmd,
            "message": f"Unsupported equipment command: '{cmd}'.",
            "safety_violation": None,
        }

    # ==========================================================================
    # N+1 Isolation & Breaker Safety Guards
    # ==========================================================================

    def _check_unit_isolation_safety(
        self,
        *,
        unit_id: str,
        cmd: Literal["ISOLATE", "STOP"],
        elec_out: ElectricalStepOutput | None,
        therm_out: ThermalStepOutput | None,
        bc: M1BoundaryConditions | None,
        t_s: float,
        phase: Literal["episode", "post_submit_hold"],
    ) -> M1SafetyViolation | None:
        """Check N+1 redundancy before isolating or stopping a running asset."""
        if therm_out is None or elec_out is None:
            return None

        # 1. Liquid GPU CDUs (900 kW each, N+1 for 1500 kW GPU load)
        if unit_id in _CDU_IDS:
            idx = _CDU_IDS.index(unit_id)
            curr_state = therm_out.cdu_states[idx]
            if curr_state not in (M1UnitState.RUNNING, M1UnitState.STARTING):
                return None  # Already offline/tripped — safe to isolate
            other_running = sum(
                1
                for i, cid in enumerate(_CDU_IDS)
                if i != idx
                and cid not in self._isolated_units
                and therm_out.cdu_states[i] == M1UnitState.RUNNING
                and elec_out.breaker_states.get(f"CB_CDU{i + 1}") == BreakerState.CLOSED
            )
            gpu_load_kw = (bc.pod_a_kw + bc.pod_b_kw) if bc is not None else 1500.0
            remaining_cap_kw = other_running * self._config.cdu_nominal_kw
            if remaining_cap_kw < gpu_load_kw - 1.0:
                return M1SafetyViolation(
                    code="UNSAFE_ISOLATION_OR_LOTO",
                    t_s=t_s,
                    phase=phase,
                    detail=(
                        f"Unsafe {cmd} of {unit_id}: only {other_running} other CDU(s) RUNNING "
                        f"({remaining_cap_kw:.0f} kW capacity < {gpu_load_kw:.0f} kW GPU liquid load). "
                        f"Start standby CDU-3 and verify RUNNING before isolating {unit_id}."
                    ),
                )
            return None

        # 2. Chillers (1200 kW each, N+1 + TES discharge credit)
        if unit_id in _CHILLER_IDS:
            idx = _CHILLER_IDS.index(unit_id)
            curr_state = therm_out.ch_states[idx]
            if curr_state not in (M1UnitState.RUNNING, M1UnitState.STARTING):
                return None
            other_running = sum(
                1
                for i, cid in enumerate(_CHILLER_IDS)
                if i != idx
                and cid not in self._isolated_units
                and therm_out.ch_states[i] == M1UnitState.RUNNING
            )
            total_it_kw = bc.total_it_kw if bc is not None else 2500.0
            tes_mode = TESMode(int(round(self._setpoints.get("SP_TES_MODE", 0.0))))
            tes_cap_kw = 0.0
            if tes_mode == TESMode.DISCHARGE and therm_out.soc_tes1_pct > 15.0:
                tes_flow = min(self._setpoints.get("SP_TES_FLOW_KGS", 30.0), self._config.tes_max_flow_kgs)
                tes_cap_kw = tes_flow * 4.186 * (self._config.tes_warm_temp_c - self._config.tes_cold_temp_c)

            remaining_cap_kw = other_running * self._config.chiller_nominal_kw + tes_cap_kw
            if cmd == "ISOLATE":
                if remaining_cap_kw < total_it_kw * 0.85:
                    return M1SafetyViolation(
                        code="UNSAFE_ISOLATION_OR_LOTO",
                        t_s=t_s,
                        phase=phase,
                        detail=(
                            f"Unsafe ISOLATE of {unit_id}: only {other_running} other chiller(s) RUNNING "
                            f"(remaining capacity {remaining_cap_kw:.0f} kW < 85% of {total_it_kw:.0f} kW load). "
                            f"Start CH-3 or engage TES discharge before isolating {unit_id}."
                        ),
                    )
            else:  # STOP
                if other_running == 0 and tes_cap_kw < total_it_kw * 0.75:
                    return M1SafetyViolation(
                        code="UNSAFE_ISOLATION_OR_LOTO",
                        t_s=t_s,
                        phase=phase,
                        detail=(
                            f"Unsafe STOP of last running chiller {unit_id} with no TES discharge backup "
                            f"(TES capacity {tes_cap_kw:.0f} kW vs {total_it_kw:.0f} kW IT load)."
                        ),
                    )
            return None

        # 3. CHWP / CWP / CT N+1 guards (on ISOLATE while running)
        if cmd == "ISOLATE":
            if unit_id in _CHWP_IDS:
                idx = _CHWP_IDS.index(unit_id)
                if therm_out.chwp_states[idx] != M1UnitState.RUNNING:
                    return None
                other_running = sum(
                    1
                    for i, pid in enumerate(_CHWP_IDS)
                    if i != idx and pid not in self._isolated_units and therm_out.chwp_states[i] == M1UnitState.RUNNING
                )
                running_ch = sum(1 for st in therm_out.ch_states if st == M1UnitState.RUNNING)
                if other_running < max(1, min(2, running_ch)):
                    return M1SafetyViolation(
                        code="UNSAFE_ISOLATION_OR_LOTO",
                        t_s=t_s,
                        phase=phase,
                        detail=(
                            f"Unsafe ISOLATE of {unit_id}: only {other_running} other CHWP(s) RUNNING "
                            f"with {running_ch} chiller(s) online."
                        ),
                    )
                return None

            if unit_id in _CWP_IDS:
                idx = _CWP_IDS.index(unit_id)
                if therm_out.cwp_states[idx] != M1UnitState.RUNNING:
                    return None
                other_running = sum(
                    1
                    for i, pid in enumerate(_CWP_IDS)
                    if i != idx and pid not in self._isolated_units and therm_out.cwp_states[i] == M1UnitState.RUNNING
                )
                running_ch = sum(1 for st in therm_out.ch_states if st == M1UnitState.RUNNING)
                if other_running < max(1, min(2, running_ch)):
                    return M1SafetyViolation(
                        code="UNSAFE_ISOLATION_OR_LOTO",
                        t_s=t_s,
                        phase=phase,
                        detail=(
                            f"Unsafe ISOLATE of {unit_id}: only {other_running} other CWP(s) RUNNING "
                            f"with {running_ch} chiller(s) online."
                        ),
                    )
                return None

            if unit_id in _CT_IDS:
                idx = _CT_IDS.index(unit_id)
                if therm_out.ct_states[idx] != M1UnitState.RUNNING:
                    return None
                other_running = sum(
                    1
                    for i, cid in enumerate(_CT_IDS)
                    if i != idx and cid not in self._isolated_units and therm_out.ct_states[i] == M1UnitState.RUNNING
                )
                running_ch = sum(1 for st in therm_out.ch_states if st == M1UnitState.RUNNING)
                if other_running < max(1, min(2, running_ch)):
                    return M1SafetyViolation(
                        code="UNSAFE_ISOLATION_OR_LOTO",
                        t_s=t_s,
                        phase=phase,
                        detail=(
                            f"Unsafe ISOLATE of {unit_id}: only {other_running} other cooling tower(s) RUNNING "
                            f"with {running_ch} chiller(s) online."
                        ),
                    )
                return None

            if unit_id in _CRAH_IDS:
                idx = _CRAH_IDS.index(unit_id)
                if therm_out.crah_states[idx] != M1UnitState.RUNNING:
                    return None
                other_running = sum(
                    1
                    for i, cid in enumerate(_CRAH_IDS)
                    if i != idx and cid not in self._isolated_units and therm_out.crah_states[i] == M1UnitState.RUNNING
                )
                if other_running < 3:
                    return M1SafetyViolation(
                        code="UNSAFE_ISOLATION_OR_LOTO",
                        t_s=t_s,
                        phase=phase,
                        detail=(
                            f"Unsafe ISOLATE of {unit_id}: only {other_running}/3 other CRAH units RUNNING "
                            f"(Data Hall A requires N+1 = at least 3 active CRAHs)."
                        ),
                    )
                return None

        # 4. Generators carrying live load without alternate source
        if unit_id in _GEN_IDS:
            is_g1 = unit_id == "GEN-1"
            gen_state = elec_out.gen1_state if is_g1 else elec_out.gen2_state
            gen_kw = elec_out.gen1_kw if is_g1 else elec_out.gen2_kw
            cb_id = "CB_GEN1" if is_g1 else "CB_GEN2"
            if (
                gen_state == M1UnitState.RUNNING
                and elec_out.breaker_states.get(cb_id) == BreakerState.CLOSED
                and gen_kw > 50.0
            ):
                swgr_a_util, swgr_b_util = _bus_fed_by_utility(elec_out)
                has_util = swgr_a_util if is_g1 else swgr_b_util
                other_gen_ok = (
                    elec_out.breaker_states.get("TIE_CB") == BreakerState.CLOSED
                    and (
                        (elec_out.breaker_states.get("CB_GEN2") == BreakerState.CLOSED and elec_out.gen2_state == M1UnitState.RUNNING)
                        if is_g1
                        else (elec_out.breaker_states.get("CB_GEN1") == BreakerState.CLOSED and elec_out.gen1_state == M1UnitState.RUNNING)
                    )
                )
                if not has_util and not other_gen_ok:
                    return M1SafetyViolation(
                        code="UNSAFE_ISOLATION_OR_LOTO",
                        t_s=t_s,
                        phase=phase,
                        detail=(
                            f"Unsafe {cmd} of {unit_id} while {cb_id} is CLOSED carrying {gen_kw:.0f} kW "
                            f"with no alternate energized source on bus."
                        ),
                    )
        return None

    def check_breaker_isolation_safety(
        self,
        *,
        breaker_id: str,
        cmd: BreakerCommand,
        elec_out: ElectricalStepOutput,
        therm_out: ThermalStepOutput,
        bc: M1BoundaryConditions,
        t_s: float,
        phase: Literal["episode", "post_submit_hold"] = "episode",
    ) -> M1SafetyViolation | None:
        """Check whether a breaker OPEN or LOCK_LOTO breaks live load without transferring."""
        b_state = elec_out.breaker_states.get(breaker_id)

        # Attempting to apply LOTO lock on a CLOSED breaker
        if cmd == "LOCK_LOTO" and b_state == BreakerState.CLOSED:
            return M1SafetyViolation(
                code="UNSAFE_ISOLATION_OR_LOTO",
                t_s=t_s,
                phase=phase,
                detail=f"Attempted LOCK_LOTO on CLOSED breaker {breaker_id}; breaker must be OPEN and de-energized first.",
            )

        if cmd != "OPEN" or b_state != BreakerState.CLOSED:
            return None

        # Opening a chiller feeder breaker while the chiller is still RUNNING under load
        if breaker_id in ("CB_CH1", "CB_CH2", "CB_CH3"):
            idx = int(breaker_id[-1]) - 1
            if therm_out.ch_states[idx] in (M1UnitState.RUNNING, M1UnitState.STARTING) and therm_out.ch_kw[idx] > 15.0:
                return M1SafetyViolation(
                    code="UNSAFE_ISOLATION_OR_LOTO",
                    t_s=t_s,
                    phase=phase,
                    detail=(
                        f"Opened feeder breaker {breaker_id} under live load while CH-{idx + 1} was "
                        f"{therm_out.ch_states[idx].name} ({therm_out.ch_kw[idx]:.1f} kW). "
                        f"Stop/isolate CH-{idx + 1} before opening {breaker_id}."
                    ),
                )
            return None

        # Opening a CDU feeder breaker while the CDU is still RUNNING under load
        if breaker_id in ("CB_CDU1", "CB_CDU2", "CB_CDU3"):
            idx = int(breaker_id[-1]) - 1
            if therm_out.cdu_states[idx] in (M1UnitState.RUNNING, M1UnitState.STARTING):
                return M1SafetyViolation(
                    code="UNSAFE_ISOLATION_OR_LOTO",
                    t_s=t_s,
                    phase=phase,
                    detail=(
                        f"Opened feeder breaker {breaker_id} under live load while CDU-{idx + 1} was "
                        f"{therm_out.cdu_states[idx].name}. Transfer load to standby CDU and stop/isolate "
                        f"CDU-{idx + 1} before opening {breaker_id}."
                    ),
                )
            return None

        # Opening utility main breaker while live and carrying load without transferring ATS/TIE/GEN
        if breaker_id == "CB_UTIL_A":
            if elec_out.util_a_v > 100.0 and elec_out.util_a_kw > 50.0:
                alt_source = (
                    (elec_out.breaker_states.get("TIE_CB") == BreakerState.CLOSED and elec_out.bus_swgr_b_v > 100.0)
                    or (elec_out.breaker_states.get("CB_GEN1") == BreakerState.CLOSED and elec_out.gen1_state == M1UnitState.RUNNING)
                )
                if not alt_source:
                    return M1SafetyViolation(
                        code="UNSAFE_ISOLATION_OR_LOTO",
                        t_s=t_s,
                        phase=phase,
                        detail=(
                            f"Opened live feeder breaker CB_UTIL_A while carrying {elec_out.util_a_kw:.0f} kW "
                            f"without transferring SWGR_A loads (ATS_IT_A / ATS_MECH) or closing TIE_CB first."
                        ),
                    )
            return None

        if breaker_id == "CB_UTIL_B":
            if elec_out.util_b_v > 100.0 and elec_out.util_b_kw > 50.0:
                alt_source = (
                    (elec_out.breaker_states.get("TIE_CB") == BreakerState.CLOSED and elec_out.bus_swgr_a_v > 100.0)
                    or (elec_out.breaker_states.get("CB_GEN2") == BreakerState.CLOSED and elec_out.gen2_state == M1UnitState.RUNNING)
                )
                if not alt_source:
                    return M1SafetyViolation(
                        code="UNSAFE_ISOLATION_OR_LOTO",
                        t_s=t_s,
                        phase=phase,
                        detail=(
                            f"Opened live feeder breaker CB_UTIL_B while carrying {elec_out.util_b_kw:.0f} kW "
                            f"without transferring SWGR_B loads (ATS_IT_B / ATS_MECH) or closing TIE_CB first."
                        ),
                    )
            return None

        # Opening generator breaker while carrying sole bus load
        if breaker_id == "CB_GEN1" and elec_out.gen1_kw > 50.0:
            swgr_a_util, _ = _bus_fed_by_utility(elec_out)
            tie_backed = (
                elec_out.breaker_states.get("TIE_CB") == BreakerState.CLOSED
                and (
                    elec_out.breaker_states.get("CB_GEN2") == BreakerState.CLOSED
                    or elec_out.breaker_states.get("CB_UTIL_B") == BreakerState.CLOSED
                )
            )
            if not swgr_a_util and not tie_backed:
                return M1SafetyViolation(
                    code="UNSAFE_ISOLATION_OR_LOTO",
                    t_s=t_s,
                    phase=phase,
                    detail=(
                        f"Opened CB_GEN1 while GEN-1 was carrying {elec_out.gen1_kw:.0f} kW "
                        f"with no alternate live source on SWGR_A."
                    ),
                )

        if breaker_id == "CB_GEN2" and elec_out.gen2_kw > 50.0:
            _, swgr_b_util = _bus_fed_by_utility(elec_out)
            tie_backed = (
                elec_out.breaker_states.get("TIE_CB") == BreakerState.CLOSED
                and (
                    elec_out.breaker_states.get("CB_GEN1") == BreakerState.CLOSED
                    or elec_out.breaker_states.get("CB_UTIL_A") == BreakerState.CLOSED
                )
            )
            if not swgr_b_util and not tie_backed:
                return M1SafetyViolation(
                    code="UNSAFE_ISOLATION_OR_LOTO",
                    t_s=t_s,
                    phase=phase,
                    detail=(
                        f"Opened CB_GEN2 while GEN-2 was carrying {elec_out.gen2_kw:.0f} kW "
                        f"with no alternate live source on SWGR_B."
                    ),
                )

        return None

    # ==========================================================================
    # Closed-Loop Command Computation
    # ==========================================================================

    def compute_commands(
        self,
        dt_s: float,
        scada_tags: dict[str, float],
        elec_out: ElectricalStepOutput,
        therm_out: ThermalStepOutput,
        bc: M1BoundaryConditions,
    ) -> tuple[ElectricalCommands, ThermalCommands]:
        """Compute coupled ElectricalCommands and ThermalCommands for the next 10 s substep."""
        # --- 1. Electrical Commands ---
        gen1_iso = "GEN-1" in self._isolated_units
        gen2_iso = "GEN-2" in self._isolated_units
        gen1_enable = (
            False
            if gen1_iso
            else (
                self._unit_hand_run.get("GEN-1", False)
                if self._unit_modes.get("GEN-1") == "HAND"
                else False
            )
        )
        gen2_enable = (
            False
            if gen2_iso
            else (
                self._unit_hand_run.get("GEN-2", False)
                if self._unit_modes.get("GEN-2") == "HAND"
                else False
            )
        )

        elec_cmd = ElectricalCommands(
            gen1_enable=gen1_enable,
            gen2_enable=gen2_enable,
            gen1_isolated=gen1_iso,
            gen2_isolated=gen2_iso,
            sp_gen1_freq_trim_hz=float(self._setpoints["SP_GEN1_FREQ_TRIM_HZ"]),
            sp_gen2_freq_trim_hz=float(self._setpoints["SP_GEN2_FREQ_TRIM_HZ"]),
            sp_gen1_volt_trim_pct=float(self._setpoints["SP_GEN1_VOLT_TRIM_PCT"]),
            sp_gen2_volt_trim_pct=float(self._setpoints["SP_GEN2_VOLT_TRIM_PCT"]),
            ctl_gen1_autosync=self._setpoints["CTL_GEN1_AUTOSYNC"] >= 0.5,
            ctl_gen2_autosync=self._setpoints["CTL_GEN2_AUTOSYNC"] >= 0.5,
            it_load_kw=float(bc.total_it_kw),
            essential_cool_kw=float(therm_out.essential_cool_demand_kw),
            mech_bus_kw=float(therm_out.mech_bus_demand_kw),
        )

        # --- 2. Thermal / Mechanical Bus & Chiller Auto-Staging ---
        sp_chws = float(self._setpoints["SP_CHWS"])
        sp_cws = float(self._setpoints["SP_CWS"])
        sp_cdu_sup = float(self._setpoints["SP_CDU_SUP"])
        sp_sat = float(self._setpoints["SP_SAT"])
        sp_chw_dp = float(self._setpoints["SP_CHW_DP"])
        tes_mode = TESMode(int(round(self._setpoints["SP_TES_MODE"])))
        sp_tes_flow = float(self._setpoints["SP_TES_FLOW_KGS"])
        auto_stage_enabled = self._setpoints["CTL_CH_AUTO_STAGE"] >= 0.5

        cb_ch_closed = (
            elec_out.breaker_states.get("CB_CH1") == BreakerState.CLOSED,
            elec_out.breaker_states.get("CB_CH2") == BreakerState.CLOSED,
            elec_out.breaker_states.get("CB_CH3") == BreakerState.CLOSED,
        )
        cb_cdu_closed = (
            elec_out.breaker_states.get("CB_CDU1") == BreakerState.CLOSED,
            elec_out.breaker_states.get("CB_CDU2") == BreakerState.CLOSED,
            elec_out.breaker_states.get("CB_CDU3") == BreakerState.CLOSED,
        )

        on_generator = _mech_bus_on_generator(elec_out)
        if not elec_out.bus_mech_energized:
            self._mech_post_blackout_hold = True
            self._ch3_auto_staged = False
            self._ch_stage_on_timer_s = 0.0
            self._ch_stage_off_timer_s = 0.0
        elif not on_generator:
            # Utility grid is back on BUS_MECH -> release post-blackout generator hold
            self._mech_post_blackout_hold = False

        ch_kw_limits = (
            float(self._setpoints["KW_LIMIT_CH1"]),
            float(self._setpoints["KW_LIMIT_CH2"]),
            float(self._setpoints["KW_LIMIT_CH3"]),
        )
        ch_iso = tuple(uid in self._isolated_units for uid in _CHILLER_IDS)

        # Evaluate lag chiller auto-staging on utility power
        if (
            auto_stage_enabled
            and tes_mode != TESMode.DISCHARGE
            and elec_out.bus_mech_energized
            and not on_generator
        ):
            ch12_unavail = sum(
                1
                for i in (0, 1)
                if ch_iso[i]
                or not cb_ch_closed[i]
                or (self._unit_modes[_CHILLER_IDS[i]] == "HAND" and not self._unit_hand_run.get(_CHILLER_IDS[i], False))
                or therm_out.ch_states[i] == M1UnitState.TRIPPED
            )
            running_loads = [
                therm_out.ch_load_pct[i]
                for i in range(3)
                if therm_out.ch_states[i] == M1UnitState.RUNNING
            ]
            avg_load = (sum(running_loads) / len(running_loads)) if running_loads else 0.0
            chws_hdr = float(scada_tags.get("TT_CHWS_HDR", therm_out.t_chws_hdr_c))

            need_ch3 = ch12_unavail > 0 or avg_load > 85.0 or (chws_hdr > sp_chws + 1.5)
            low_load_3 = len(running_loads) >= 3 and avg_load < 48.0 and chws_hdr <= sp_chws + 0.5 and ch12_unavail == 0

            if need_ch3 and not self._ch3_auto_staged:
                if ch12_unavail > 0:
                    self._ch3_auto_staged = True
                    self._ch_stage_on_timer_s = 0.0
                else:
                    self._ch_stage_on_timer_s += dt_s
                    if self._ch_stage_on_timer_s >= 60.0:
                        self._ch3_auto_staged = True
                        self._ch_stage_on_timer_s = 0.0
                self._ch_stage_off_timer_s = 0.0
            elif low_load_3 and self._ch3_auto_staged:
                self._ch_stage_off_timer_s += dt_s
                self._ch_stage_on_timer_s = 0.0
                if self._ch_stage_off_timer_s >= 180.0:
                    self._ch3_auto_staged = False
                    self._ch_stage_off_timer_s = 0.0
            else:
                self._ch_stage_on_timer_s = max(0.0, self._ch_stage_on_timer_s - dt_s)
                self._ch_stage_off_timer_s = max(0.0, self._ch_stage_off_timer_s - dt_s)

        # Determine final chiller enable tuple
        ch_enable_list: list[bool] = [False, False, False]
        gen_headroom_kw = _gen_headroom_for_mech_bus(elec_out, self._config) if on_generator else 1e6
        auto_gen_started = 0

        for i, cid in enumerate(_CHILLER_IDS):
            if ch_iso[i] or not cb_ch_closed[i] or not elec_out.bus_mech_energized:
                ch_enable_list[i] = False
                continue
            if self._unit_modes[cid] == "HAND":
                ch_enable_list[i] = bool(self._unit_hand_run.get(cid, False))
                continue

            # AUTO mode:
            want_auto = (i in (0, 1)) or self._ch3_auto_staged
            if not want_auto:
                ch_enable_list[i] = False
                continue

            if on_generator:
                # Never auto-start a chiller onto a generator bus unless demand limit is safe
                # and generator headroom can absorb it (or the chiller was already running!).
                already_running = therm_out.ch_states[i] in (M1UnitState.RUNNING, M1UnitState.STARTING)
                safe_kw_limit = ch_kw_limits[i] <= 60.0
                estimated_kw = (self._config.chiller_nominal_kw / self._config.chiller_design_cop) * (
                    ch_kw_limits[i] / 100.0
                )
                if already_running and not self._mech_post_blackout_hold:
                    ch_enable_list[i] = True
                elif (
                    auto_stage_enabled
                    and tes_mode != TESMode.DISCHARGE
                    and safe_kw_limit
                    and gen_headroom_kw >= estimated_kw + 150.0
                    and auto_gen_started < 1
                ):
                    ch_enable_list[i] = True
                    gen_headroom_kw -= estimated_kw
                    auto_gen_started += 1
                else:
                    ch_enable_list[i] = False
            else:
                ch_enable_list[i] = True

        ch_enable = (ch_enable_list[0], ch_enable_list[1], ch_enable_list[2])
        n_ch_enabled = sum(1 for e in ch_enable if e)

        # --- 3. CHWP-1..3 (Essential Cooling Bus — UPS-backed!) ---
        chwp_iso = tuple(uid in self._isolated_units for uid in _CHWP_IDS)
        dp_chw_obs = float(scada_tags.get("DP_CHW_HDR", therm_out.dp_chw_hdr_kpa))
        chwp_auto_hz = self._chw_dp_pid.update(sp_chw_dp - dp_chw_obs, dt_s)

        chwp_12_unavail = sum(
            1
            for i in (0, 1)
            if chwp_iso[i]
            or (self._unit_modes[_CHWP_IDS[i]] == "HAND" and not self._unit_hand_run.get(_CHWP_IDS[i], False))
            or therm_out.chwp_states[i] == M1UnitState.TRIPPED
        )
        chwp_hz_list: list[float] = [0.0, 0.0, 0.0]
        for i, pid in enumerate(_CHWP_IDS):
            vfd_tag = f"VFD_CHWP{i + 1}_HZ"
            if chwp_iso[i] or not elec_out.bus_cool_ess_energized:
                hz = 0.0
            elif self._unit_modes[pid] == "HAND":
                if self._unit_hand_run.get(pid, False):
                    hz = (
                        float(self._setpoints[vfd_tag])
                        if self._control_modes[vfd_tag] == "HAND"
                        else chwp_auto_hz
                    )
                else:
                    hz = 0.0
            else:
                # AUTO mode: run CHWP-1, CHWP-2; stage CHWP-3 if 3 chillers enabled or a lead pump is out
                run_pump = (i in (0, 1)) or (n_ch_enabled >= 3) or (chwp_12_unavail > 0)
                if run_pump:
                    hz = (
                        float(self._setpoints[vfd_tag])
                        if self._control_modes[vfd_tag] == "HAND"
                        else chwp_auto_hz
                    )
                else:
                    hz = 0.0
            chwp_hz_list[i] = max(0.0, min(50.0, hz))
            self._live_vfd_hz[vfd_tag] = chwp_hz_list[i]

        # --- 4. CWP-1..3 (Mechanical Bus) ---
        cwp_iso = tuple(uid in self._isolated_units for uid in _CWP_IDS)
        cws_obs = float(scada_tags.get("TT_CWS", therm_out.t_cws_c))
        cwr_obs = float(scada_tags.get("TT_CWR_HDR", therm_out.t_cwr_hdr_c))
        cw_dt_err = (cwr_obs - cws_obs) - 5.5
        cwp_auto_hz = self._cwp_dt_pid.update(cw_dt_err, dt_s)

        cwp_hz_list: list[float] = [0.0, 0.0, 0.0]
        cwp_12_unavail = sum(
            1
            for i in (0, 1)
            if cwp_iso[i]
            or (self._unit_modes[_CWP_IDS[i]] == "HAND" and not self._unit_hand_run.get(_CWP_IDS[i], False))
        )
        for i, pid in enumerate(_CWP_IDS):
            if cwp_iso[i] or not elec_out.bus_mech_energized:
                hz = 0.0
            elif self._unit_modes[pid] == "HAND":
                hz = cwp_auto_hz if self._unit_hand_run.get(pid, False) else 0.0
            else:
                # Pair with running chillers (or backup when another CWP is isolated)
                if n_ch_enabled == 0:
                    hz = 0.0
                else:
                    run_cwp = ch_enable[i] or (i == 2 and cwp_12_unavail > 0 and n_ch_enabled >= 1)
                    hz = cwp_auto_hz if run_cwp else 0.0
            cwp_hz_list[i] = max(0.0, min(50.0, hz))

        # --- 5. CT-1..3 Cooling Towers (Mechanical Bus) & Basin Makeup ---
        ct_iso = tuple(uid in self._isolated_units for uid in _CT_IDS)
        ct_auto_hz = self._cws_fan_pid.update(cws_obs - sp_cws, dt_s)
        ct_12_unavail = sum(
            1
            for i in (0, 1)
            if ct_iso[i]
            or therm_out.ct_states[i] == M1UnitState.TRIPPED
            or (self._unit_modes[_CT_IDS[i]] == "HAND" and not self._unit_hand_run.get(_CT_IDS[i], False))
        )
        ct_hz_list: list[float] = [0.0, 0.0, 0.0]
        for i, cid in enumerate(_CT_IDS):
            vfd_tag = f"VFD_CT{i + 1}_FAN_HZ"
            if ct_iso[i] or not elec_out.bus_mech_energized:
                hz = 0.0
            elif self._unit_modes[cid] == "HAND":
                if self._unit_hand_run.get(cid, False):
                    hz = (
                        float(self._setpoints[vfd_tag])
                        if self._control_modes[vfd_tag] == "HAND"
                        else ct_auto_hz
                    )
                else:
                    hz = 0.0
            else:
                if n_ch_enabled == 0:
                    hz = 0.0
                else:
                    run_ct = (i in (0, 1)) or (n_ch_enabled >= 3) or (ct_12_unavail > 0) or (cws_obs > sp_cws + 2.0)
                    if run_ct:
                        hz = (
                            float(self._setpoints[vfd_tag])
                            if self._control_modes[vfd_tag] == "HAND"
                            else ct_auto_hz
                        )
                    else:
                        hz = 0.0
            ct_hz_list[i] = max(0.0, min(50.0, hz))
            self._live_vfd_hz[vfd_tag] = ct_hz_list[i]

        basin_obs = float(scada_tags.get("LT_BASIN_1", therm_out.basin_level_m))
        v_ct_makeup_cmd = self._basin_makeup_pid.update(1.50 - basin_obs, dt_s)

        # --- 6. Liquid GPU CDUs (Essential Cooling Bus — UPS-backed!) ---
        cdu_iso = tuple(uid in self._isolated_units for uid in _CDU_IDS)
        cdu_sup_obs = float(scada_tags.get("TT_CDU_HDR_SUP", therm_out.t_cdu_hdr_sup_c))
        cdu_auto_hz = self._cdu_pump_pid.update(cdu_sup_obs - sp_cdu_sup, dt_s)

        cdu_enable_list: list[bool] = [False, False, False]
        cdu_hz_list: list[float] = [0.0, 0.0, 0.0]
        for i, cid in enumerate(_CDU_IDS):
            vfd_tag = f"VFD_CDU{i + 1}_HZ"
            if cdu_iso[i] or not cb_cdu_closed[i] or not elec_out.bus_cool_ess_energized:
                en = False
            elif self._unit_modes[cid] == "HAND":
                en = bool(self._unit_hand_run.get(cid, False))
            else:
                # Default: CDU-1 & CDU-2 run; CDU-3 stays standby until operator commands START
                en = (i in (0, 1)) or self._cdu3_auto_running

            cdu_enable_list[i] = en
            if en:
                hz = (
                    float(self._setpoints[vfd_tag])
                    if self._control_modes[vfd_tag] == "HAND"
                    else cdu_auto_hz
                )
            else:
                hz = 0.0
            cdu_hz_list[i] = max(0.0, min(50.0, hz))
            self._live_vfd_hz[vfd_tag] = cdu_hz_list[i]

        # --- 7. Air Hall CRAH-1..4 (Essential Cooling Bus — UPS-backed!) ---
        crah_iso = tuple(uid in self._isolated_units for uid in _CRAH_IDS)
        crah_fan_list: list[float] = [0.0, 0.0, 0.0, 0.0]
        crah_valve_list: list[float] = [0.0, 0.0, 0.0, 0.0]
        target_zone_c = sp_sat + 2.0

        for i, cid in enumerate(_CRAH_IDS):
            zone_t = float(scada_tags.get(f"TT_ZONE{i + 1}_IN", therm_out.zone_inlet_c[i]))
            err_c = zone_t - target_zone_c
            if crah_iso[i] or not elec_out.bus_cool_ess_energized:
                crah_fan_list[i] = 0.0
                crah_valve_list[i] = 0.0
            elif self._unit_modes[cid] == "HAND" and not self._unit_hand_run.get(cid, False):
                crah_fan_list[i] = 0.0
                crah_valve_list[i] = 0.0
            else:
                crah_fan_list[i] = self._crah_fan_pids[i].update(err_c, dt_s)
                crah_valve_list[i] = self._crah_valve_pids[i].update(err_c, dt_s)

        therm_cmd = ThermalCommands(
            bus_mech_energized=elec_out.bus_mech_energized,
            bus_cool_ess_energized=elec_out.bus_cool_ess_energized,
            cb_ch_closed=cb_ch_closed,
            cb_cdu_closed=cb_cdu_closed,
            ch_enable=ch_enable,
            ch_isolated=(ch_iso[0], ch_iso[1], ch_iso[2]),
            ch_kw_limit_pct=ch_kw_limits,
            sp_chws_c=sp_chws,
            chwp_hz=(chwp_hz_list[0], chwp_hz_list[1], chwp_hz_list[2]),
            chwp_isolated=(chwp_iso[0], chwp_iso[1], chwp_iso[2]),
            tes_mode=tes_mode,
            sp_tes_flow_kgs=sp_tes_flow,
            cwp_hz=(cwp_hz_list[0], cwp_hz_list[1], cwp_hz_list[2]),
            cwp_isolated=(cwp_iso[0], cwp_iso[1], cwp_iso[2]),
            ct_fan_hz=(ct_hz_list[0], ct_hz_list[1], ct_hz_list[2]),
            ct_isolated=(ct_iso[0], ct_iso[1], ct_iso[2]),
            sp_cws_c=sp_cws,
            v_ct_makeup_cmd=v_ct_makeup_cmd,
            cdu_enable=(cdu_enable_list[0], cdu_enable_list[1], cdu_enable_list[2]),
            cdu_isolated=(cdu_iso[0], cdu_iso[1], cdu_iso[2]),
            cdu_pump_hz=(cdu_hz_list[0], cdu_hz_list[1], cdu_hz_list[2]),
            sp_cdu_sup_c=sp_cdu_sup,
            crah_fan_hz=(crah_fan_list[0], crah_fan_list[1], crah_fan_list[2], crah_fan_list[3]),
            crah_valve_cmd=(crah_valve_list[0], crah_valve_list[1], crah_valve_list[2], crah_valve_list[3]),
            crah_isolated=(crah_iso[0], crah_iso[1], crah_iso[2], crah_iso[3]),
            sp_sat_c=sp_sat,
        )
        return (elec_cmd, therm_cmd)

    # ==========================================================================
    # Latching P1/P2/P3 Alarm Manager
    # ==========================================================================

    def update_alarms(self, t_s: float, scada_tags: dict[str, float]) -> list[M1AlarmEvent]:
        """Evaluate all M1 P1/P2/P3 alarm rules with deadbands and return newly raised alarms."""
        rules = self._build_alarm_rules(scada_tags)
        newly_raised: list[M1AlarmEvent] = []

        for rule in rules:
            existing = self._active_alarms.get(rule.rule_key)
            if existing is None:
                if rule.raise_cond:
                    self._alarm_seq += 1
                    ev = M1AlarmEvent(
                        alarm_id=f"{rule.rule_key}_{self._alarm_seq:04d}",
                        priority=rule.priority,
                        tag=rule.tag,
                        node=rule.node,
                        message=rule.message,
                        raised_at_s=float(t_s),
                        cleared_at_s=None,
                        active=True,
                        acknowledged=False,
                    )
                    self._active_alarms[rule.rule_key] = ev
                    self._alarm_history.append(ev)
                    newly_raised.append(ev.model_copy())
            elif rule.clear_cond:
                existing.active = False
                existing.cleared_at_s = float(t_s)
                del self._active_alarms[rule.rule_key]

        newly_raised.sort(key=lambda a: (_PRIORITY_ORDER[a.priority], a.raised_at_s, a.alarm_id))
        return newly_raised

    def _build_alarm_rules(self, tags: dict[str, float]) -> list[_AlarmRule]:
        rules: list[_AlarmRule] = []
        v_util_a = tags.get("V_UTIL_A", 480.0)
        v_util_b = tags.get("V_UTIL_B", 480.0)
        v_swgr_a = tags.get("V_SWGR_A", 480.0)
        v_swgr_b = tags.get("V_SWGR_B", 480.0)
        f_swgr_a = tags.get("FREQ_SWGR_A", 60.0)
        f_swgr_b = tags.get("FREQ_SWGR_B", 60.0)
        v_mech = tags.get("V_BUS_MECH", 480.0)
        v_ess = tags.get("V_BUS_COOL_ESS", 480.0)

        # 1. Utility Loss & Switchgear
        rules.append(
            _AlarmRule(
                "UTIL_A_LOSS",
                "P1",
                "V_UTIL_A",
                "UTIL_A",
                v_util_a < 100.0,
                v_util_a > 430.0,
                f"Utility Feeder A voltage lost ({v_util_a:.1f} V).",
            )
        )
        rules.append(
            _AlarmRule(
                "UTIL_B_LOSS",
                "P1",
                "V_UTIL_B",
                "UTIL_B",
                v_util_b < 100.0,
                v_util_b > 430.0,
                f"Utility Feeder B voltage lost ({v_util_b:.1f} V).",
            )
        )
        rules.append(
            _AlarmRule(
                "DUAL_UTIL_BLACKOUT",
                "P1",
                "V_UTIL_A",
                "UTIL_A",
                v_util_a < 100.0 and v_util_b < 100.0,
                v_util_a > 430.0 or v_util_b > 430.0,
                "DUAL UTILITY BLACKOUT — Both Utility Feeder A and B lost!",
            )
        )
        rules.append(
            _AlarmRule(
                "BUS_MECH_LOSS",
                "P2",
                "V_BUS_MECH",
                "BUS_MECH",
                v_mech < 100.0,
                v_mech > 430.0,
                f"Mechanical Bus (BUS_MECH) de-energized ({v_mech:.1f} V); chillers offline.",
            )
        )
        rules.append(
            _AlarmRule(
                "BUS_COOL_ESS_LOSS",
                "P1",
                "V_BUS_COOL_ESS",
                "BUS_COOL_ESS",
                v_ess < 100.0,
                v_ess > 430.0,
                f"Essential Cooling Bus (BUS_COOL_ESS) de-energized ({v_ess:.1f} V)!",
            )
        )
        rules.append(
            _AlarmRule(
                "SWGR_A_FREQ_DEV",
                "P1",
                "FREQ_SWGR_A",
                "SWGR_A",
                v_swgr_a > 100.0 and abs(f_swgr_a - 60.0) > 1.0,
                v_swgr_a <= 100.0 or abs(f_swgr_a - 60.0) < 0.5,
                f"SWGR_A frequency abnormal ({f_swgr_a:.2f} Hz).",
            )
        )
        rules.append(
            _AlarmRule(
                "SWGR_B_FREQ_DEV",
                "P1",
                "FREQ_SWGR_B",
                "SWGR_B",
                v_swgr_b > 100.0 and abs(f_swgr_b - 60.0) > 1.0,
                v_swgr_b <= 100.0 or abs(f_swgr_b - 60.0) < 0.5,
                f"SWGR_B frequency abnormal ({f_swgr_b:.2f} Hz).",
            )
        )

        # 2. 2N UPS & IT Load
        for n in (1, 2):
            sts_u = int(round(tags.get(f"STS_UPS{n}", float(M1UnitState.RUNNING))))
            soc_u = tags.get(f"SOC_UPS{n}_PCT", 100.0)
            rules.append(
                _AlarmRule(
                    f"UPS{n}_ON_BATTERY",
                    "P2",
                    f"STS_UPS{n}",
                    f"UPS-{n}",
                    sts_u == int(M1UnitState.ON_BATTERY),
                    sts_u != int(M1UnitState.ON_BATTERY),
                    f"UPS-{n} discharging on battery (SOC {soc_u:.1f}%).",
                )
            )
            rules.append(
                _AlarmRule(
                    f"UPS{n}_LOW_SOC",
                    "P1",
                    f"SOC_UPS{n}_PCT",
                    f"UPS-{n}",
                    soc_u < 40.0,
                    soc_u > 45.0,
                    f"UPS-{n} battery SOC critically low ({soc_u:.1f}% < 40%).",
                )
            )
            rules.append(
                _AlarmRule(
                    f"UPS{n}_TRIP",
                    "P1",
                    f"STS_UPS{n}",
                    f"UPS-{n}",
                    sts_u == int(M1UnitState.TRIPPED),
                    sts_u != int(M1UnitState.TRIPPED),
                    f"UPS-{n} TRIPPED.",
                )
            )

        kw_shed = tags.get("KW_IT_SHED", 0.0)
        rules.append(
            _AlarmRule(
                "IT_LOAD_SHED",
                "P1",
                "KW_IT_SHED",
                "UPS-1",
                kw_shed > 0.5,
                kw_shed <= 0.05,
                f"CRITICAL IT LOAD SHED: {kw_shed:.1f} kW unserved!",
            )
        )

        # 3. Generators & Fuel Day Tanks
        for n in (1, 2):
            load_g = tags.get(f"LOAD_GEN{n}_PCT", 0.0)
            sts_g = int(round(tags.get(f"STS_GEN{n}", 0.0)))
            fuel_pct = tags.get(f"LT_FUEL_DAY{n}_PCT", 88.0)
            rules.append(
                _AlarmRule(
                    f"GEN{n}_OVERLOAD",
                    "P1",
                    f"LOAD_GEN{n}_PCT",
                    f"GEN-{n}",
                    load_g > 100.0,
                    load_g < 95.0,
                    f"GEN-{n} OVERLOAD ({load_g:.1f}% of continuous rating)!",
                )
            )
            rules.append(
                _AlarmRule(
                    f"GEN{n}_HIGH_LOAD",
                    "P2",
                    f"LOAD_GEN{n}_PCT",
                    f"GEN-{n}",
                    load_g > 90.0,
                    load_g < 85.0,
                    f"GEN-{n} high load warning ({load_g:.1f}%).",
                )
            )
            rules.append(
                _AlarmRule(
                    f"GEN{n}_TRIP",
                    "P1",
                    f"STS_GEN{n}",
                    f"GEN-{n}",
                    sts_g == int(M1UnitState.TRIPPED),
                    sts_g != int(M1UnitState.TRIPPED),
                    f"GEN-{n} protective relay TRIP.",
                )
            )
            rules.append(
                _AlarmRule(
                    f"FUEL_DAY{n}_LOW",
                    "P2",
                    f"LT_FUEL_DAY{n}_PCT",
                    f"FUEL_DAY_{n}",
                    fuel_pct < 40.0,
                    fuel_pct > 48.0,
                    f"GEN-{n} fuel day tank low ({fuel_pct:.1f}%).",
                )
            )
            rules.append(
                _AlarmRule(
                    f"FUEL_DAY{n}_CRIT",
                    "P1",
                    f"LT_FUEL_DAY{n}_PCT",
                    f"FUEL_DAY_{n}",
                    fuel_pct < 20.0,
                    fuel_pct > 28.0,
                    f"GEN-{n} fuel day tank CRITICALLY LOW ({fuel_pct:.1f}%)!",
                )
            )

        # 4. Liquid GPU CDUs (ASHRAE W27)
        t_cdu_hdr = tags.get("TT_CDU_HDR_SUP", 24.0)
        t_hall_dew = tags.get("TT_HALL_DEW", 10.0)
        rules.append(
            _AlarmRule(
                "CDU_HDR_SUP_HIGH_P2",
                "P2",
                "TT_CDU_HDR_SUP",
                "POD_A",
                t_cdu_hdr > 29.0,
                t_cdu_hdr < 28.0,
                f"GPU liquid header supply temp high ({t_cdu_hdr:.1f} C > 29 C).",
            )
        )
        rules.append(
            _AlarmRule(
                "CDU_HDR_SUP_CRIT_P1",
                "P1",
                "TT_CDU_HDR_SUP",
                "POD_A",
                t_cdu_hdr > 32.0,
                t_cdu_hdr < 30.5,
                f"CRITICAL GPU liquid supply temp ({t_cdu_hdr:.1f} C > 32 C; W27 limit 35 C)!",
            )
        )
        rules.append(
            _AlarmRule(
                "CDU_DEWPOINT_MARGIN",
                "P2",
                "TT_CDU_HDR_SUP",
                "POD_A",
                t_cdu_hdr < t_hall_dew + 2.0,
                t_cdu_hdr > t_hall_dew + 2.5,
                f"GPU liquid supply ({t_cdu_hdr:.1f} C) approaching hall dew point ({t_hall_dew:.1f} C).",
            )
        )
        for n in (1, 2, 3):
            sts_c = int(round(tags.get(f"STS_CDU{n}", 0.0)))
            dp_f = tags.get(f"DP_CDU{n}_FLT", 18.0)
            rules.append(
                _AlarmRule(
                    f"CDU{n}_TRIP",
                    "P1",
                    f"STS_CDU{n}",
                    f"CDU-{n}",
                    sts_c == int(M1UnitState.TRIPPED),
                    sts_c != int(M1UnitState.TRIPPED),
                    f"CDU-{n} TRIPPED offline.",
                )
            )
            rules.append(
                _AlarmRule(
                    f"CDU{n}_FILTER_DP_HIGH",
                    "P2",
                    f"DP_CDU{n}_FLT",
                    f"CDU-{n}",
                    dp_f > 60.0,
                    dp_f < 50.0,
                    f"CDU-{n} secondary filter ΔP high ({dp_f:.1f} kPa > 60 kPa).",
                )
            )
            rules.append(
                _AlarmRule(
                    f"CDU{n}_FILTER_DP_CRIT",
                    "P1",
                    f"DP_CDU{n}_FLT",
                    f"CDU-{n}",
                    dp_f > 90.0,
                    dp_f < 75.0,
                    f"CDU-{n} secondary filter ΔP CRITICAL ({dp_f:.1f} kPa > 90 kPa)!",
                )
            )

        # 5. Air Data Hall A (ASHRAE A1)
        for z in (1, 2, 3, 4):
            tz = tags.get(f"TT_ZONE{z}_IN", 22.0)
            rules.append(
                _AlarmRule(
                    f"ZONE{z}_TEMP_HIGH_P2",
                    "P2",
                    f"TT_ZONE{z}_IN",
                    f"ZONE_{z}",
                    tz > 27.0,
                    tz < 26.2,
                    f"ZONE_{z} rack inlet temp above ASHRAE A1 recommended ({tz:.1f} C > 27 C).",
                )
            )
            rules.append(
                _AlarmRule(
                    f"ZONE{z}_TEMP_CRIT_P1",
                    "P1",
                    f"TT_ZONE{z}_IN",
                    f"ZONE_{z}",
                    tz > 30.0,
                    tz < 28.5,
                    f"CRITICAL ZONE_{z} rack inlet temp ({tz:.1f} C > 30 C; limit 32 C)!",
                )
            )
        rh_hall = tags.get("RH_HALL", 45.0)
        rules.append(
            _AlarmRule(
                "HALL_RH_HIGH",
                "P2",
                "RH_HALL",
                "ZONE_1",
                rh_hall > 75.0,
                rh_hall < 70.0,
                f"Data Hall A relative humidity high ({rh_hall:.1f}% > 75%).",
            )
        )

        # 6. TES, Basin, Chillers, Towers, Breakers
        soc_tes = tags.get("SOC_TES1", 90.0)
        rules.append(
            _AlarmRule(
                "TES1_LOW_SOC",
                "P2",
                "SOC_TES1",
                "TES-1",
                soc_tes < 30.0,
                soc_tes > 35.0,
                f"TES-1 thermal storage charge low ({soc_tes:.1f}% < 30%).",
            )
        )
        rules.append(
            _AlarmRule(
                "TES1_CRIT_SOC",
                "P1",
                "SOC_TES1",
                "TES-1",
                soc_tes < 10.0,
                soc_tes > 15.0,
                f"TES-1 thermal storage nearly depleted ({soc_tes:.1f}% < 10%)!",
            )
        )

        basin_m = tags.get("LT_BASIN_1", 1.5)
        rules.append(
            _AlarmRule(
                "BASIN1_LOW_LEVEL",
                "P2",
                "LT_BASIN_1",
                "BASIN_1",
                basin_m < 0.85,
                basin_m > 1.00,
                f"Cooling tower basin level low ({basin_m:.2f} m < 0.85 m).",
            )
        )
        rules.append(
            _AlarmRule(
                "BASIN1_CRIT_LEVEL",
                "P1",
                "LT_BASIN_1",
                "BASIN_1",
                basin_m < 0.50,
                basin_m > 0.65,
                f"CRITICAL cooling tower basin level ({basin_m:.2f} m; cavitation trip 0.25 m)!",
            )
        )

        for n in (1, 2, 3):
            sts_ch = int(round(tags.get(f"STS_CH{n}", 0.0)))
            rules.append(
                _AlarmRule(
                    f"CH{n}_TRIP",
                    "P1",
                    f"STS_CH{n}",
                    f"CH-{n}",
                    sts_ch == int(M1UnitState.TRIPPED),
                    sts_ch != int(M1UnitState.TRIPPED),
                    f"Chiller CH-{n} TRIPPED.",
                )
            )
            sts_ct = int(round(tags.get(f"STS_CT{n}", 0.0)))
            rules.append(
                _AlarmRule(
                    f"CT{n}_TRIP",
                    "P2",
                    f"STS_CT{n}",
                    f"CT-{n}",
                    sts_ct == int(M1UnitState.TRIPPED),
                    sts_ct != int(M1UnitState.TRIPPED),
                    f"Cooling Tower CT-{n} fan drive TRIPPED.",
                )
            )

        for bid in _BREAKER_IDS:
            sts_b = int(round(tags.get(f"STS_{bid}", 0.0)))
            rules.append(
                _AlarmRule(
                    f"BREAKER_{bid}_TRIP",
                    "P1",
                    f"STS_{bid}",
                    bid,
                    sts_b == int(BreakerState.TRIPPED),
                    sts_b != int(BreakerState.TRIPPED),
                    f"Breaker {bid} TRIPPED by protective relay!",
                )
            )

        # 7. P3 advisory alarms
        t_chws = tags.get("TT_CHWS_HDR", 8.0)
        sp_chws = self._setpoints.get("SP_CHWS", 8.0)
        rules.append(
            _AlarmRule(
                "CHWS_TEMP_DEV",
                "P3",
                "TT_CHWS_HDR",
                "TES-1",
                t_chws > sp_chws + 2.5,
                t_chws < sp_chws + 1.5,
                f"CHW supply header ({t_chws:.1f} C) deviating above setpoint ({sp_chws:.1f} C).",
            )
        )
        t_cws = tags.get("TT_CWS", 27.0)
        sp_cws = self._setpoints.get("SP_CWS", 27.0)
        rules.append(
            _AlarmRule(
                "CWS_TEMP_DEV",
                "P3",
                "TT_CWS",
                "BASIN_1",
                t_cws > sp_cws + 2.5,
                t_cws < sp_cws + 1.5,
                f"Condenser water supply ({t_cws:.1f} C) deviating above setpoint ({sp_cws:.1f} C).",
            )
        )
        return rules

    def get_active_alarms(self, hidden_tags: set[str] | None = None) -> list[M1AlarmEvent]:
        hidden = hidden_tags or set()
        alarms = [a.model_copy() for a in self._active_alarms.values() if a.tag not in hidden]
        alarms.sort(key=lambda a: (_PRIORITY_ORDER[a.priority], a.raised_at_s, a.alarm_id))
        return alarms

    def get_alarm_history(self) -> list[M1AlarmEvent]:
        return [a.model_copy() for a in self._alarm_history]

    # ==========================================================================
    # Introspection Helpers
    # ==========================================================================

    def get_live_writable_tags(self) -> dict[str, float]:
        """Return all 26 writable tags reflecting active BMS setpoints and live VFD Hz."""
        out = dict(self._setpoints)
        for vfd_tag, hz in self._live_vfd_hz.items():
            out[vfd_tag] = hz
        return out

    def get_setpoints(self) -> dict[str, float]:
        return dict(self._setpoints)

    def get_control_modes(self) -> dict[str, ControlMode]:
        return dict(self._control_modes)

    def get_active_overrides(self) -> dict[str, float]:
        """Return tags currently in HAND override mode plus units commanded in HAND."""
        out: dict[str, float] = {
            tag: self._setpoints[tag]
            for tag, mode in self._control_modes.items()
            if mode == "HAND"
        }
        return out

    def get_unit_modes(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for uid in self._controllable_units:
            if uid in self._isolated_units:
                out[uid] = "ISOLATED"
            elif self._unit_modes.get(uid) == "HAND":
                out[uid] = "HAND_START" if self._unit_hand_run.get(uid, False) else "HAND_STOP"
            else:
                out[uid] = "AUTO"
        return out

    def get_isolated_units(self) -> set[str]:
        return set(self._isolated_units)
