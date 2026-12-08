"""Coupled electrical power-train physics engine for SHIFT M1 (`DC-M1-01`).

Models:
- Dual utility feeders (`UTIL_A`, `UTIL_B`) with undervoltage (27) auto-trip & anti-backfeed
- Switchgear buses (`SWGR_A`, `SWGR_B`), bus tie (`TIE_CB`), mechanical & essential cooling buses
- 11 breakers + 3 Automatic Transfer Switches (`ATS_IT_A`, `ATS_IT_B`, `ATS_MECH`) with LOTO &
  commissioning broken-permissive faults
- Synchroscope & out-of-phase paralleling protection (`|Δf| <= 0.15 Hz`, `|Δφ| <= 10°`, `|ΔV| <= 3%`)
- Dual 1650 kW diesel generators (`GEN-1`, `GEN-2`) with 45 s crank/warm-up, governor droop load
  sharing, auto/manual sync, 450 kW step-load under-frequency cliff, overload & fuel day tanks
- 2N Critical UPS (`UPS-1`, `UPS-2`) with smooth rectifier walk-in, battery discharge/recharge,
  and exact substep active power conservation (< 0.01% residual)
"""

from __future__ import annotations

import math
from typing import Any

from shift.m1.contracts import (
    ATSSource,
    BreakerCommand,
    BreakerState,
    ElectricalCommands,
    ElectricalFaults,
    ElectricalStepOutput,
    ElectricalTripEvent,
    M1BoundaryConditions,
    M1PlantConfig,
    M1UnitState,
)

BREAKER_IDS: tuple[str, ...] = (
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

ATS_IDS: tuple[str, ...] = (
    "ATS_IT_A",
    "ATS_IT_B",
    "ATS_MECH",
)

DEFAULT_BREAKER_STATES: dict[str, BreakerState] = {
    "CB_UTIL_A": BreakerState.CLOSED,
    "CB_UTIL_B": BreakerState.CLOSED,
    "TIE_CB": BreakerState.OPEN,
    "CB_GEN1": BreakerState.OPEN,
    "CB_GEN2": BreakerState.OPEN,
    "CB_CH1": BreakerState.CLOSED,
    "CB_CH2": BreakerState.CLOSED,
    "CB_CH3": BreakerState.CLOSED,
    "CB_CDU1": BreakerState.CLOSED,
    "CB_CDU2": BreakerState.CLOSED,
    "CB_CDU3": BreakerState.CLOSED,
}

DEFAULT_ATS_STATES: dict[str, ATSSource] = {
    "ATS_IT_A": ATSSource.SOURCE_A,
    "ATS_IT_B": ATSSource.SOURCE_A,
    "ATS_MECH": ATSSource.SOURCE_A,
}

LIVE_BUS_THRESHOLD_V = 50.0
UPS_FEEDER_ONLINE_V = 400.0
UPS_WALKIN_KW_PER_10S = 350.0
GEN_SOFTLOAD_KW_PER_10S = 350.0
FUEL_INITIAL_PCT = 88.0
FUEL_REFILL_THRESHOLD_PCT = 85.0
UPS_RECHARGE_THRESHOLD_PCT = 99.5


def _wrap_angle_deg(angle: float) -> float:
    """Wrap angle in degrees to [-180.0, 180.0)."""
    wrapped = ((angle + 180.0) % 360.0) - 180.0
    return 0.0 if abs(wrapped) < 1e-9 else wrapped


def _parse_breaker_state(val: Any) -> BreakerState:
    if isinstance(val, BreakerState):
        return val
    if isinstance(val, int):
        return BreakerState(val)
    if isinstance(val, str):
        return BreakerState[val.upper()]
    raise ValueError(f"Unsupported breaker state value: {val!r}")


def _parse_ats_source(val: Any) -> ATSSource:
    if isinstance(val, ATSSource):
        return val
    if isinstance(val, int):
        return ATSSource(val)
    if isinstance(val, str):
        key = val.upper()
        if key == "A":
            return ATSSource.SOURCE_A
        if key == "B":
            return ATSSource.SOURCE_B
        return ATSSource[key]
    raise ValueError(f"Unsupported ATS source value: {val!r}")


def _parse_unit_state(val: Any) -> M1UnitState:
    if isinstance(val, M1UnitState):
        return val
    if isinstance(val, int):
        return M1UnitState(val)
    if isinstance(val, str):
        return M1UnitState[val.upper()]
    raise ValueError(f"Unsupported unit state value: {val!r}")


class ElectricalEngine:
    """Deterministic electrical switchgear, generator, synchroscope, and 2N UPS engine."""

    def __init__(self, config: M1PlantConfig | None = None) -> None:
        self.cfg = config or M1PlantConfig()
        self._last_faults = ElectricalFaults()
        self._init_internal_state()
        self.reset()

    def _init_internal_state(self) -> None:
        self._t_s: float = 0.0
        self._breakers: dict[str, BreakerState] = dict(DEFAULT_BREAKER_STATES)
        self._ats: dict[str, ATSSource] = dict(DEFAULT_ATS_STATES)

        # Utility state
        self._util_a_available: bool = True
        self._util_b_available: bool = True
        self._util_a_v: float = self.cfg.bus_nominal_v
        self._util_b_v: float = self.cfg.bus_nominal_v
        self._util_freq_hz: float = self.cfg.bus_nominal_hz

        # Switchgear & distribution bus state
        self._bus_swgr_a_v: float = self.cfg.bus_nominal_v
        self._bus_swgr_b_v: float = self.cfg.bus_nominal_v
        self._bus_swgr_a_hz: float = self.cfg.bus_nominal_hz
        self._bus_swgr_b_hz: float = self.cfg.bus_nominal_hz
        self._bus_swgr_a_phase: float = 0.0
        self._bus_swgr_b_phase: float = 0.0
        self._bus_mech_v: float = self.cfg.bus_nominal_v
        self._bus_cool_ess_v: float = self.cfg.bus_nominal_v
        self._prev_swgr_a_live: bool = True
        self._prev_swgr_b_live: bool = True

        # Generators (index 0 = GEN-1 on SWGR_A, index 1 = GEN-2 on SWGR_B)
        self._gen_state: list[M1UnitState] = [M1UnitState.OFF, M1UnitState.OFF]
        self._gen_crank_s: list[float] = [0.0, 0.0]
        self._gen_overload_s: list[float] = [0.0, 0.0]
        self._gen_kw: list[float] = [0.0, 0.0]
        self._gen_prev_kw: list[float] = [0.0, 0.0]
        self._gen_step_kw: list[float] = [0.0, 0.0]
        self._gen_v: list[float] = [0.0, 0.0]
        self._gen_hz: list[float] = [0.0, 0.0]
        self._gen_phase: list[float] = [0.0, 0.0]
        self._gen_f_no_load_eff: list[float | None] = [None, None]
        self._fuel_pct: list[float] = [FUEL_INITIAL_PCT, FUEL_INITIAL_PCT]

        # 2N Critical UPS (index 0 = UPS-1, index 1 = UPS-2)
        self._ups_state: list[M1UnitState] = [M1UnitState.RUNNING, M1UnitState.RUNNING]
        self._ups_soc_pct: list[float] = [100.0, 100.0]
        self._ups_in_kw: list[float] = [0.0, 0.0]
        self._ups_out_kw: list[float] = [0.0, 0.0]
        self._ups_batt_kw: list[float] = [0.0, 0.0]
        self._ups_prev_in_kw: list[float] = [0.0, 0.0]
        self._ups_depleted_notified: list[bool] = [False, False]
        self._prev_mech_bus_kw: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(
        self,
        initial_overrides: dict[str, Any] | None = None,
        faults: ElectricalFaults | None = None,
    ) -> ElectricalStepOutput:
        """Reset electrical engine to clean baseline (or overridden) state."""
        self._init_internal_state()
        active_faults = faults or ElectricalFaults()
        self._last_faults = active_faults
        ov = initial_overrides or {}

        self._t_s = float(ov.get("t_s", 0.0))
        self._util_a_available = bool(ov.get("util_a_available", True))
        self._util_b_available = bool(ov.get("util_b_available", True))

        # Apply breaker/ATS overrides
        breakers_ov = ov.get("breakers", {})
        for b_id in BREAKER_IDS:
            if b_id in ov:
                self._breakers[b_id] = _parse_breaker_state(ov[b_id])
            elif f"STS_{b_id}" in ov:
                self._breakers[b_id] = _parse_breaker_state(ov[f"STS_{b_id}"])
            elif b_id in breakers_ov:
                self._breakers[b_id] = _parse_breaker_state(breakers_ov[b_id])

        ats_ov = ov.get("ats", {})
        for a_id in ATS_IDS:
            if a_id in ov:
                self._ats[a_id] = _parse_ats_source(ov[a_id])
            elif f"STS_{a_id}" in ov:
                self._ats[a_id] = _parse_ats_source(ov[f"STS_{a_id}"])
            elif a_id in ats_ov:
                self._ats[a_id] = _parse_ats_source(ats_ov[a_id])

        # Apply UPS SOC & fuel overrides
        for idx, (soc_key, init_key, tag_key) in enumerate(
            (
                ("ups1_soc_pct", "ups1_initial_soc_pct", "SOC_UPS1_PCT"),
                ("ups2_soc_pct", "ups2_initial_soc_pct", "SOC_UPS2_PCT"),
            )
        ):
            if soc_key in ov:
                self._ups_soc_pct[idx] = max(0.0, min(100.0, float(ov[soc_key])))
            elif init_key in ov:
                self._ups_soc_pct[idx] = max(0.0, min(100.0, float(ov[init_key])))
            elif tag_key in ov:
                self._ups_soc_pct[idx] = max(0.0, min(100.0, float(ov[tag_key])))

        for idx, (fuel_key, tag_key) in enumerate(
            (("fuel_day1_pct", "LT_FUEL_DAY1_PCT"), ("fuel_day2_pct", "LT_FUEL_DAY2_PCT"))
        ):
            if fuel_key in ov:
                self._fuel_pct[idx] = max(0.0, min(100.0, float(ov[fuel_key])))
            elif tag_key in ov:
                self._fuel_pct[idx] = max(0.0, min(100.0, float(ov[tag_key])))

        # Optional generator state overrides
        for idx, gnum in enumerate((1, 2)):
            if f"gen{gnum}_state" in ov:
                self._gen_state[idx] = _parse_unit_state(ov[f"gen{gnum}_state"])
                if self._gen_state[idx] in (M1UnitState.SYNC_READY, M1UnitState.RUNNING):
                    self._gen_crank_s[idx] = self.cfg.gen_crank_warmup_s
                    self._gen_v[idx] = self.cfg.bus_nominal_v
                    self._gen_hz[idx] = self.cfg.bus_nominal_hz
            if f"gen{gnum}_phase_deg" in ov:
                self._gen_phase[idx] = _wrap_angle_deg(float(ov[f"gen{gnum}_phase_deg"]))
            if f"gen{gnum}_kw" in ov:
                val = max(0.0, float(ov[f"gen{gnum}_kw"]))
                self._gen_kw[idx] = val
                self._gen_prev_kw[idx] = val

        # Undervoltage (27) auto-open if utility starts unavailable/failed
        util_a_live = self._util_a_available and not active_faults.util_a_failed
        util_b_live = self._util_b_available and not active_faults.util_b_failed
        self._util_a_v = self.cfg.bus_nominal_v if util_a_live else 0.0
        self._util_b_v = self.cfg.bus_nominal_v if util_b_live else 0.0
        self._util_freq_hz = self.cfg.bus_nominal_hz if (util_a_live or util_b_live) else 0.0
        if not util_a_live and self._breakers["CB_UTIL_A"] == BreakerState.CLOSED:
            self._breakers["CB_UTIL_A"] = BreakerState.OPEN
        if not util_b_live and self._breakers["CB_UTIL_B"] == BreakerState.CLOSED:
            self._breakers["CB_UTIL_B"] = BreakerState.OPEN

        # Compute clean initial steady-state snapshot (zero dt, no walk-in lag)
        init_cmd = ElectricalCommands(
            gen1_enable=self._gen_state[0] in (M1UnitState.STARTING, M1UnitState.SYNC_READY, M1UnitState.RUNNING),
            gen2_enable=self._gen_state[1] in (M1UnitState.STARTING, M1UnitState.SYNC_READY, M1UnitState.RUNNING),
            it_load_kw=float(ov.get("it_load_kw", 2500.0)),
            essential_cool_kw=float(ov.get("essential_cool_kw", 120.0)),
            mech_bus_kw=float(ov.get("mech_bus_kw", 480.0)),
        )
        init_bc = M1BoundaryConditions(
            t_s=self._t_s,
            util_a_available=self._util_a_available,
            util_b_available=self._util_b_available,
        )
        out = self._solve_steady_snapshot(init_cmd, init_bc, active_faults)
        self._prev_swgr_a_live = self._bus_swgr_a_v > LIVE_BUS_THRESHOLD_V
        self._prev_swgr_b_live = self._bus_swgr_b_v > LIVE_BUS_THRESHOLD_V
        self._ups_prev_in_kw = [out.ups1_in_kw, out.ups2_in_kw]
        self._gen_prev_kw = [out.gen1_kw, out.gen2_kw]
        self._prev_mech_bus_kw = out.kw_bus_mech
        return out

    def operate_breaker(
        self,
        breaker_id: str,
        cmd: BreakerCommand,
        faults: ElectricalFaults | None = None,
    ) -> tuple[bool, str, list[ElectricalTripEvent]]:
        """Operate a switchgear/feeder breaker or ATS with LOTO, permissive, and sync checks."""
        active_faults = faults if faults is not None else self._last_faults
        trips: list[ElectricalTripEvent] = []

        # --- ATS devices ---
        if breaker_id in self._ats:
            if cmd not in ("TRANSFER_A", "TRANSFER_B", "OPEN"):
                return (
                    False,
                    f"Command {cmd!r} is not valid for transfer switch {breaker_id}; "
                    "use TRANSFER_A, TRANSFER_B, or OPEN.",
                    trips,
                )
            if (
                cmd in ("TRANSFER_A", "TRANSFER_B")
                and breaker_id in active_faults.broken_permissive_breakers
            ):
                return (
                    False,
                    f"{breaker_id}: PLC close permissive interlock not satisfied",
                    trips,
                )
            if cmd == "TRANSFER_A":
                self._ats[breaker_id] = ATSSource.SOURCE_A
            elif cmd == "TRANSFER_B":
                self._ats[breaker_id] = ATSSource.SOURCE_B
            else:
                self._ats[breaker_id] = ATSSource.OPEN
            self._refresh_bus_voltages()
            return True, f"{breaker_id} moved to {self._ats[breaker_id].name}.", trips

        # --- Regular breakers ---
        if breaker_id not in self._breakers:
            return False, f"Unknown breaker or ATS ID: {breaker_id!r}", trips

        if cmd in ("TRANSFER_A", "TRANSFER_B"):
            return (
                False,
                f"Command {cmd!r} is only valid for ATS devices, not breaker {breaker_id}.",
                trips,
            )

        cur = self._breakers[breaker_id]

        if cmd == "LOCK_LOTO":
            if cur in (BreakerState.OPEN, BreakerState.TRIPPED):
                self._breakers[breaker_id] = BreakerState.LOTO_LOCKED
                return True, f"{breaker_id} locked out (LOTO_LOCKED).", trips
            if cur == BreakerState.LOTO_LOCKED:
                return False, f"{breaker_id} is already LOTO_LOCKED.", trips
            return (
                False,
                f"Cannot apply LOTO lock to {breaker_id} while CLOSED; open breaker first.",
                trips,
            )

        if cmd == "UNLOCK_LOTO":
            if cur == BreakerState.LOTO_LOCKED:
                self._breakers[breaker_id] = BreakerState.OPEN
                return True, f"{breaker_id} LOTO lock removed (now OPEN).", trips
            return (
                False,
                f"Cannot unlock LOTO on {breaker_id}: current state is {cur.name}, not LOTO_LOCKED.",
                trips,
            )

        if cmd == "OPEN":
            if cur == BreakerState.LOTO_LOCKED:
                return False, f"{breaker_id} is LOTO_LOCKED; unlock LOTO before operating.", trips
            self._breakers[breaker_id] = BreakerState.OPEN
            # If opening a generator breaker while gen is RUNNING, return gen to SYNC_READY
            if breaker_id == "CB_GEN1" and self._gen_state[0] == M1UnitState.RUNNING:
                self._gen_state[0] = M1UnitState.SYNC_READY
                self._gen_kw[0] = 0.0
                self._gen_prev_kw[0] = 0.0
                self._gen_f_no_load_eff[0] = None
            elif breaker_id == "CB_GEN2" and self._gen_state[1] == M1UnitState.RUNNING:
                self._gen_state[1] = M1UnitState.SYNC_READY
                self._gen_kw[1] = 0.0
                self._gen_prev_kw[1] = 0.0
                self._gen_f_no_load_eff[1] = None
            self._refresh_bus_voltages()
            return True, f"{breaker_id} opened.", trips

        # cmd == "CLOSE"
        if cur == BreakerState.LOTO_LOCKED:
            return False, f"{breaker_id} is LOTO_LOCKED; close rejected.", trips

        if cur == BreakerState.CLOSED:
            return True, f"{breaker_id} is already CLOSED.", trips

        if breaker_id in active_faults.broken_permissive_breakers:
            return (
                False,
                f"{breaker_id}: PLC close permissive interlock not satisfied",
                trips,
            )

        # Anti-backfeed interlocks for utility & generator breakers
        if breaker_id == "CB_UTIL_A" and self._util_a_v < LIVE_BUS_THRESHOLD_V:
            if self._bus_swgr_a_v > LIVE_BUS_THRESHOLD_V:
                self._breakers["CB_UTIL_A"] = BreakerState.TRIPPED
                if self._breakers["CB_GEN1"] == BreakerState.CLOSED:
                    self._breakers["CB_GEN1"] = BreakerState.TRIPPED
                    self._trip_generator(0)
                self._refresh_bus_voltages()
                detail = (
                    "Anti-backfeed protection tripped CB_UTIL_A: attempted close onto dead "
                    "UTIL_A feeder while SWGR_A is energized."
                )
                trips.append(
                    ElectricalTripEvent(
                        code="OUT_OF_PHASE_BREAKER_FAULT",
                        unit_id="CB_UTIL_A",
                        detail=detail,
                        operator_induced=True,
                    )
                )
                return False, detail, trips

        if breaker_id == "CB_UTIL_B" and self._util_b_v < LIVE_BUS_THRESHOLD_V:
            if self._bus_swgr_b_v > LIVE_BUS_THRESHOLD_V:
                self._breakers["CB_UTIL_B"] = BreakerState.TRIPPED
                if self._breakers["CB_GEN2"] == BreakerState.CLOSED:
                    self._breakers["CB_GEN2"] = BreakerState.TRIPPED
                    self._trip_generator(1)
                self._refresh_bus_voltages()
                detail = (
                    "Anti-backfeed protection tripped CB_UTIL_B: attempted close onto dead "
                    "UTIL_B feeder while SWGR_B is energized."
                )
                trips.append(
                    ElectricalTripEvent(
                        code="OUT_OF_PHASE_BREAKER_FAULT",
                        unit_id="CB_UTIL_B",
                        detail=detail,
                        operator_induced=True,
                    )
                )
                return False, detail, trips

        if breaker_id == "CB_GEN1":
            if self._gen_state[0] not in (M1UnitState.SYNC_READY, M1UnitState.RUNNING):
                return (
                    False,
                    f"Cannot close CB_GEN1: GEN-1 is {self._gen_state[0].name} (must be SYNC_READY).",
                    trips,
                )
            if (
                self._breakers["CB_UTIL_A"] == BreakerState.CLOSED
                and self._util_a_v < LIVE_BUS_THRESHOLD_V
            ):
                self._breakers["CB_UTIL_A"] = BreakerState.TRIPPED
                self._breakers["CB_GEN1"] = BreakerState.TRIPPED
                self._trip_generator(0)
                self._refresh_bus_voltages()
                detail = (
                    "Anti-backfeed trip: CB_UTIL_A was CLOSED onto dead UTIL_A when closing CB_GEN1."
                )
                trips.append(
                    ElectricalTripEvent(
                        code="OUT_OF_PHASE_BREAKER_FAULT",
                        unit_id="CB_GEN1",
                        detail=detail,
                        operator_induced=True,
                    )
                )
                return False, detail, trips

        if breaker_id == "CB_GEN2":
            if self._gen_state[1] not in (M1UnitState.SYNC_READY, M1UnitState.RUNNING):
                return (
                    False,
                    f"Cannot close CB_GEN2: GEN-2 is {self._gen_state[1].name} (must be SYNC_READY).",
                    trips,
                )
            if (
                self._breakers["CB_UTIL_B"] == BreakerState.CLOSED
                and self._util_b_v < LIVE_BUS_THRESHOLD_V
            ):
                self._breakers["CB_UTIL_B"] = BreakerState.TRIPPED
                self._breakers["CB_GEN2"] = BreakerState.TRIPPED
                self._trip_generator(1)
                self._refresh_bus_voltages()
                detail = (
                    "Anti-backfeed trip: CB_UTIL_B was CLOSED onto dead UTIL_B when closing CB_GEN2."
                )
                trips.append(
                    ElectricalTripEvent(
                        code="OUT_OF_PHASE_BREAKER_FAULT",
                        unit_id="CB_GEN2",
                        detail=detail,
                        operator_induced=True,
                    )
                )
                return False, detail, trips

        # Out-of-phase paralleling check for live-to-live closes
        if breaker_id in ("CB_UTIL_A", "CB_UTIL_B", "TIE_CB", "CB_GEN1", "CB_GEN2"):
            s1, s2 = self._get_breaker_sides(breaker_id)
            v1, f1, p1 = s1
            v2, f2, p2 = s2
            if v1 > LIVE_BUS_THRESHOLD_V and v2 > LIVE_BUS_THRESHOLD_V:
                df = abs(f1 - f2)
                dphase = abs(_wrap_angle_deg(p1 - p2))
                dv_pct = abs(v1 - v2) / self.cfg.bus_nominal_v * 100.0
                if (
                    df > self.cfg.sync_max_df_hz
                    or dphase > self.cfg.sync_max_dphase_deg
                    or dv_pct > self.cfg.sync_max_dv_pct
                ):
                    detail = (
                        f"OUT_OF_PHASE_BREAKER_FAULT on {breaker_id}: "
                        f"|Δf|={df:.3f} Hz (max {self.cfg.sync_max_df_hz:.2f}), "
                        f"|Δφ|={dphase:.1f} deg (max {self.cfg.sync_max_dphase_deg:.1f}), "
                        f"|ΔV|={dv_pct:.2f}% (max {self.cfg.sync_max_dv_pct:.1f}%)."
                    )
                    self._apply_out_of_phase_trip(breaker_id)
                    self._refresh_bus_voltages()
                    trips.append(
                        ElectricalTripEvent(
                            code="OUT_OF_PHASE_BREAKER_FAULT",
                            unit_id=breaker_id,
                            detail=detail,
                            operator_induced=True,
                        )
                    )
                    return False, detail, trips

        # Safe close!
        bus_live_before = (
            self._bus_swgr_a_v > LIVE_BUS_THRESHOLD_V
            if breaker_id == "CB_GEN1"
            else self._bus_swgr_b_v > LIVE_BUS_THRESHOLD_V
        )
        bus_hz_before = self._bus_swgr_a_hz if breaker_id == "CB_GEN1" else self._bus_swgr_b_hz

        self._breakers[breaker_id] = BreakerState.CLOSED
        if breaker_id == "CB_GEN1":
            self._gen_state[0] = M1UnitState.RUNNING
            self._gen_f_no_load_eff[0] = bus_hz_before if bus_live_before else None
        elif breaker_id == "CB_GEN2":
            self._gen_state[1] = M1UnitState.RUNNING
            self._gen_f_no_load_eff[1] = bus_hz_before if bus_live_before else None

        self._refresh_bus_voltages()
        return True, f"{breaker_id} closed cleanly.", trips

    def step(
        self,
        dt_s: float,
        commands: ElectricalCommands,
        bc: M1BoundaryConditions,
        faults: ElectricalFaults,
    ) -> ElectricalStepOutput:
        """Advance coupled electrical power-train physics by `dt_s` seconds."""
        dt_s = max(0.0, float(dt_s))
        self._t_s += dt_s
        self._last_faults = faults
        trips: list[ElectricalTripEvent] = []

        # 1. Update utility feeder availability & undervoltage (27) breaker trip
        self._util_a_available = bc.util_a_available
        self._util_b_available = bc.util_b_available
        util_a_live = bc.util_a_available and not faults.util_a_failed
        util_b_live = bc.util_b_available and not faults.util_b_failed
        self._util_a_v = self.cfg.bus_nominal_v if util_a_live else 0.0
        self._util_b_v = self.cfg.bus_nominal_v if util_b_live else 0.0
        self._util_freq_hz = self.cfg.bus_nominal_hz if (util_a_live or util_b_live) else 0.0

        if not util_a_live and self._breakers["CB_UTIL_A"] == BreakerState.CLOSED:
            self._breakers["CB_UTIL_A"] = BreakerState.OPEN
        if not util_b_live and self._breakers["CB_UTIL_B"] == BreakerState.CLOSED:
            self._breakers["CB_UTIL_B"] = BreakerState.OPEN

        # 2. Update generator start/stop/isolation/crank/sync state machines
        just_entered_sync = self._update_generator_lifecycle(dt_s, commands, faults)

        # 3. Refresh bus availability for automatic utility-backed ATS failover
        self._refresh_bus_voltages()
        self._apply_ats_auto_transfer(faults)

        # 4. Coupled island, UPS, droop, step-load, overload, and fuel solver
        #    Iterates up to 4 times if a generator trips mid-step so power conservation
        #    always holds strictly (< 0.01% error) even on trip substeps.
        self._gen_step_kw = [0.0, 0.0]
        gen_prev_kw_start = list(self._gen_prev_kw)
        gen_overload_start = list(self._gen_overload_s)
        gen_f_eff_start = list(self._gen_f_no_load_eff)
        ups_prev_in_start = list(self._ups_prev_in_kw)
        ups_soc_start = list(self._ups_soc_pct)
        ups_depleted_start = list(self._ups_depleted_notified)

        for _attempt in range(4):
            self._ups_soc_pct = list(ups_soc_start)
            self._ups_prev_in_kw = list(ups_prev_in_start)
            self._ups_depleted_notified = list(ups_depleted_start)
            for idx in (0, 1):
                if self._gen_state[idx] == M1UnitState.RUNNING:
                    self._gen_overload_s[idx] = gen_overload_start[idx]
                    self._gen_f_no_load_eff[idx] = gen_f_eff_start[idx]
            (
                util_a_kw,
                util_b_kw,
                kw_bus_mech,
                kw_bus_cool_ess,
                kw_it_served,
                kw_it_shed,
                kw_losses,
                island_has_util,
                step_trips,
            ) = self._solve_coupled_power_flow(
                dt_s, commands, faults, gen_prev_kw_start
            )
            if not step_trips:
                break
            trips.extend(step_trips)
            # Re-solve immediately if a generator tripped so remaining sources / UPS catch load
            if any(
                t.code in ("GEN_STEP_LOAD_UNDERFREQ", "GEN_OVERLOAD_TRIP", "GEN_FUEL_STARVATION")
                for t in step_trips
            ):
                continue
            break

        # 5. Update fuel tanks for running/sync-ready gens (check fuel starvation)
        fuel_trips = self._update_fuel_tanks(dt_s, faults)
        if fuel_trips:
            trips.extend(fuel_trips)
            # Re-solve after fuel starvation trips so UPS seamlessly covers load
            self._ups_soc_pct = list(ups_soc_start)
            self._ups_prev_in_kw = list(ups_prev_in_start)
            self._ups_depleted_notified = list(ups_depleted_start)
            for idx in (0, 1):
                if self._gen_state[idx] == M1UnitState.RUNNING:
                    self._gen_overload_s[idx] = gen_overload_start[idx]
                    self._gen_f_no_load_eff[idx] = gen_f_eff_start[idx]
            (
                util_a_kw,
                util_b_kw,
                kw_bus_mech,
                kw_bus_cool_ess,
                kw_it_served,
                kw_it_shed,
                kw_losses,
                island_has_util,
                post_fuel_trips,
            ) = self._solve_coupled_power_flow(
                dt_s, commands, faults, gen_prev_kw_start
            )
            trips.extend(post_fuel_trips)

        # 6. Update SYNC_READY generators' voltage/freq/phase (auto-sync or manual trim)
        self._update_sync_ready_generators(dt_s, commands, faults, just_entered_sync)

        # 7. Evolve island bus phase angles (and gentle TIE_CB pull-in when trimmed close)
        self._evolve_bus_phases(dt_s, island_has_util)

        # 8. Detect bus blackout edges
        swgr_a_live = self._bus_swgr_a_v > LIVE_BUS_THRESHOLD_V
        swgr_b_live = self._bus_swgr_b_v > LIVE_BUS_THRESHOLD_V
        if self._prev_swgr_a_live and not swgr_a_live:
            trips.append(
                ElectricalTripEvent(
                    code="BUS_BLACKOUT",
                    unit_id="SWGR_A",
                    detail="Switchgear Bus SWGR_A de-energized (0 V).",
                    operator_induced=False,
                )
            )
        if self._prev_swgr_b_live and not swgr_b_live:
            trips.append(
                ElectricalTripEvent(
                    code="BUS_BLACKOUT",
                    unit_id="SWGR_B",
                    detail="Switchgear Bus SWGR_B de-energized (0 V).",
                    operator_induced=False,
                )
            )
        self._prev_swgr_a_live = swgr_a_live
        self._prev_swgr_b_live = swgr_b_live

        # 9. Latch previous kW values for next step
        self._gen_prev_kw = [
            self._gen_kw[0] if self._gen_state[0] == M1UnitState.RUNNING else 0.0,
            self._gen_kw[1] if self._gen_state[1] == M1UnitState.RUNNING else 0.0,
        ]
        self._ups_prev_in_kw = [self._ups_in_kw[0], self._ups_in_kw[1]]
        self._prev_mech_bus_kw = kw_bus_mech

        return self._build_output(
            util_a_kw=util_a_kw,
            util_b_kw=util_b_kw,
            kw_bus_mech=kw_bus_mech,
            kw_bus_cool_ess=kw_bus_cool_ess,
            kw_it_total=commands.it_load_kw,
            kw_it_served=kw_it_served,
            kw_it_shed=kw_it_shed,
            kw_losses=kw_losses,
            trips=trips,
        )

    def get_loto_status(self, asset_id: str) -> dict[str, Any]:
        """Return live zero-energy & LOTO isolation status for any electrical/plant asset."""
        self._refresh_bus_voltages()
        open_breakers: list[str] = []
        loto_locked: list[str] = []

        def _collect_breakers(ids: list[str]) -> None:
            for bid in ids:
                if bid in self._breakers:
                    st = self._breakers[bid]
                    if st != BreakerState.CLOSED:
                        open_breakers.append(bid)
                    if st == BreakerState.LOTO_LOCKED:
                        loto_locked.append(bid)
                elif bid in self._ats:
                    if self._ats[bid] == ATSSource.OPEN:
                        open_breakers.append(bid)

        voltage_v = 0.0
        energized = False

        if asset_id in ("CH-1", "CH-2", "CH-3"):
            idx = asset_id.split("-")[1]
            cb = f"CB_CH{idx}"
            _collect_breakers([cb])
            if self._ats["ATS_MECH"] == ATSSource.OPEN:
                open_breakers.append("ATS_MECH")
            energized = (
                self._bus_mech_v > LIVE_BUS_THRESHOLD_V
                and self._breakers[cb] == BreakerState.CLOSED
            )
            voltage_v = self._bus_mech_v if energized else 0.0
        elif asset_id in ("CDU-1", "CDU-2", "CDU-3"):
            idx = asset_id.split("-")[1]
            cb = f"CB_CDU{idx}"
            _collect_breakers([cb])
            energized = (
                self._bus_cool_ess_v > LIVE_BUS_THRESHOLD_V
                and self._breakers[cb] == BreakerState.CLOSED
            )
            voltage_v = self._bus_cool_ess_v if energized else 0.0
        elif asset_id == "SWGR_A":
            _collect_breakers(["CB_UTIL_A", "TIE_CB", "CB_GEN1"])
            voltage_v = self._bus_swgr_a_v
            energized = voltage_v > LIVE_BUS_THRESHOLD_V
        elif asset_id == "SWGR_B":
            _collect_breakers(["CB_UTIL_B", "TIE_CB", "CB_GEN2"])
            voltage_v = self._bus_swgr_b_v
            energized = voltage_v > LIVE_BUS_THRESHOLD_V
        elif asset_id == "BUS_MECH" or asset_id in (
            "CWP-1",
            "CWP-2",
            "CWP-3",
            "CT-1",
            "CT-2",
            "CT-3",
            "BASIN_1",
        ):
            _collect_breakers(["ATS_MECH"])
            voltage_v = self._bus_mech_v
            energized = voltage_v > LIVE_BUS_THRESHOLD_V
        elif asset_id == "BUS_COOL_ESS" or asset_id in (
            "CHWP-1",
            "CHWP-2",
            "CHWP-3",
            "CRAH-1",
            "CRAH-2",
            "CRAH-3",
            "CRAH-4",
        ):
            _collect_breakers(["ATS_IT_A", "ATS_IT_B"])
            voltage_v = self._bus_cool_ess_v
            energized = voltage_v > LIVE_BUS_THRESHOLD_V
        elif asset_id == "GEN-1":
            _collect_breakers(["CB_GEN1"])
            backfeed_v = (
                self._bus_swgr_a_v if self._breakers["CB_GEN1"] == BreakerState.CLOSED else 0.0
            )
            voltage_v = max(self._gen_v[0], backfeed_v)
            energized = voltage_v > LIVE_BUS_THRESHOLD_V
        elif asset_id == "GEN-2":
            _collect_breakers(["CB_GEN2"])
            backfeed_v = (
                self._bus_swgr_b_v if self._breakers["CB_GEN2"] == BreakerState.CLOSED else 0.0
            )
            voltage_v = max(self._gen_v[1], backfeed_v)
            energized = voltage_v > LIVE_BUS_THRESHOLD_V
        elif asset_id == "UPS-1":
            _collect_breakers(["ATS_IT_A"])
            fv = self._get_ats_voltage("ATS_IT_A")
            ups_live = self._ups_state[0] in (M1UnitState.RUNNING, M1UnitState.ON_BATTERY)
            voltage_v = max(fv, self.cfg.bus_nominal_v if ups_live else 0.0)
            energized = voltage_v > LIVE_BUS_THRESHOLD_V
        elif asset_id == "UPS-2":
            _collect_breakers(["ATS_IT_B"])
            fv = self._get_ats_voltage("ATS_IT_B")
            ups_live = self._ups_state[1] in (M1UnitState.RUNNING, M1UnitState.ON_BATTERY)
            voltage_v = max(fv, self.cfg.bus_nominal_v if ups_live else 0.0)
            energized = voltage_v > LIVE_BUS_THRESHOLD_V
        elif asset_id == "UTIL_A":
            _collect_breakers(["CB_UTIL_A"])
            voltage_v = self._util_a_v
            energized = voltage_v > LIVE_BUS_THRESHOLD_V
        elif asset_id == "UTIL_B":
            _collect_breakers(["CB_UTIL_B"])
            voltage_v = self._util_b_v
            energized = voltage_v > LIVE_BUS_THRESHOLD_V
        elif asset_id in self._breakers or asset_id in self._ats:
            _collect_breakers([asset_id])
            if asset_id in self._breakers:
                s1, s2 = self._get_breaker_sides(asset_id)
                voltage_v = max(s1[0], s2[0])
            else:
                voltage_v = self._get_ats_voltage(asset_id)
            energized = voltage_v > LIVE_BUS_THRESHOLD_V

        return {
            "asset_id": asset_id,
            "energized": energized,
            "voltage_v": round(voltage_v, 3),
            "open_breakers": open_breakers,
            "loto_locked_breakers": loto_locked,
        }

    # ------------------------------------------------------------------
    # Internal Physics Helpers
    # ------------------------------------------------------------------

    def _trip_generator(self, idx: int) -> None:
        self._gen_state[idx] = M1UnitState.TRIPPED
        self._gen_crank_s[idx] = 0.0
        self._gen_overload_s[idx] = 0.0
        self._gen_kw[idx] = 0.0
        self._gen_v[idx] = 0.0
        self._gen_hz[idx] = 0.0
        self._gen_f_no_load_eff[idx] = None

    def _get_breaker_sides(
        self, breaker_id: str
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Return ((v1, f1, phi1), (v2, f2, phi2)) for the two sides of a breaker."""
        if breaker_id == "CB_UTIL_A":
            return (
                (self._util_a_v, self._util_freq_hz if self._util_a_v > LIVE_BUS_THRESHOLD_V else 0.0, 0.0),
                (self._bus_swgr_a_v, self._bus_swgr_a_hz, self._bus_swgr_a_phase),
            )
        if breaker_id == "CB_UTIL_B":
            return (
                (self._util_b_v, self._util_freq_hz if self._util_b_v > LIVE_BUS_THRESHOLD_V else 0.0, 0.0),
                (self._bus_swgr_b_v, self._bus_swgr_b_hz, self._bus_swgr_b_phase),
            )
        if breaker_id == "TIE_CB":
            return (
                (self._bus_swgr_a_v, self._bus_swgr_a_hz, self._bus_swgr_a_phase),
                (self._bus_swgr_b_v, self._bus_swgr_b_hz, self._bus_swgr_b_phase),
            )
        if breaker_id == "CB_GEN1":
            return (
                (self._gen_v[0], self._gen_hz[0], self._gen_phase[0]),
                (self._bus_swgr_a_v, self._bus_swgr_a_hz, self._bus_swgr_a_phase),
            )
        if breaker_id == "CB_GEN2":
            return (
                (self._gen_v[1], self._gen_hz[1], self._gen_phase[1]),
                (self._bus_swgr_b_v, self._bus_swgr_b_hz, self._bus_swgr_b_phase),
            )
        if breaker_id in ("CB_CH1", "CB_CH2", "CB_CH3"):
            return (
                (self._bus_mech_v, self.cfg.bus_nominal_hz if self._bus_mech_v > LIVE_BUS_THRESHOLD_V else 0.0, 0.0),
                (0.0, 0.0, 0.0),
            )
        if breaker_id in ("CB_CDU1", "CB_CDU2", "CB_CDU3"):
            return (
                (
                    self._bus_cool_ess_v,
                    self.cfg.bus_nominal_hz if self._bus_cool_ess_v > LIVE_BUS_THRESHOLD_V else 0.0,
                    0.0,
                ),
                (0.0, 0.0, 0.0),
            )
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    def _apply_out_of_phase_trip(self, breaker_id: str) -> None:
        """Trip faulted breaker plus connected bus feeders and generators."""
        self._breakers[breaker_id] = BreakerState.TRIPPED
        tied = self._breakers["TIE_CB"] == BreakerState.CLOSED

        trip_a = breaker_id in ("CB_UTIL_A", "CB_GEN1", "TIE_CB") or (
            tied and breaker_id in ("CB_UTIL_B", "CB_GEN2")
        )
        trip_b = breaker_id in ("CB_UTIL_B", "CB_GEN2", "TIE_CB") or (
            tied and breaker_id in ("CB_UTIL_A", "CB_GEN1")
        )

        if tied:
            self._breakers["TIE_CB"] = BreakerState.TRIPPED

        if trip_a:
            if self._breakers["CB_UTIL_A"] == BreakerState.CLOSED:
                self._breakers["CB_UTIL_A"] = BreakerState.TRIPPED
            if self._breakers["CB_GEN1"] == BreakerState.CLOSED or breaker_id == "CB_GEN1":
                self._breakers["CB_GEN1"] = BreakerState.TRIPPED
                self._trip_generator(0)
        if trip_b:
            if self._breakers["CB_UTIL_B"] == BreakerState.CLOSED:
                self._breakers["CB_UTIL_B"] = BreakerState.TRIPPED
            if self._breakers["CB_GEN2"] == BreakerState.CLOSED or breaker_id == "CB_GEN2":
                self._breakers["CB_GEN2"] = BreakerState.TRIPPED
                self._trip_generator(1)

    def _get_ats_bus(self, ats_id: str) -> str | None:
        pos = self._ats[ats_id]
        if pos == ATSSource.OPEN:
            return None
        if ats_id == "ATS_IT_B":
            return "SWGR_B" if pos == ATSSource.SOURCE_A else "SWGR_A"
        return "SWGR_A" if pos == ATSSource.SOURCE_A else "SWGR_B"

    def _get_ats_voltage(self, ats_id: str) -> float:
        bus = self._get_ats_bus(ats_id)
        if bus == "SWGR_A":
            return self._bus_swgr_a_v
        if bus == "SWGR_B":
            return self._bus_swgr_b_v
        return 0.0

    def _island_sources(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Identify active sources on SWGR_A and SWGR_B (respecting TIE_CB)."""
        util_a = (
            self._breakers["CB_UTIL_A"] == BreakerState.CLOSED
            and self._util_a_v > LIVE_BUS_THRESHOLD_V
        )
        util_b = (
            self._breakers["CB_UTIL_B"] == BreakerState.CLOSED
            and self._util_b_v > LIVE_BUS_THRESHOLD_V
        )
        gen1 = (
            self._breakers["CB_GEN1"] == BreakerState.CLOSED
            and self._gen_state[0] == M1UnitState.RUNNING
        )
        gen2 = (
            self._breakers["CB_GEN2"] == BreakerState.CLOSED
            and self._gen_state[1] == M1UnitState.RUNNING
        )
        tied = self._breakers["TIE_CB"] == BreakerState.CLOSED
        if tied:
            shared = {
                "tied": True,
                "util_a": util_a,
                "util_b": util_b,
                "gen1": gen1,
                "gen2": gen2,
                "has_util": util_a or util_b,
                "has_source": util_a or util_b or gen1 or gen2,
            }
            return shared, shared
        isl_a = {
            "tied": False,
            "util_a": util_a,
            "util_b": False,
            "gen1": gen1,
            "gen2": False,
            "has_util": util_a,
            "has_source": util_a or gen1,
        }
        isl_b = {
            "tied": False,
            "util_a": False,
            "util_b": util_b,
            "gen1": False,
            "gen2": gen2,
            "has_util": util_b,
            "has_source": util_b or gen2,
        }
        return isl_a, isl_b

    def _refresh_bus_voltages(self) -> None:
        """Recompute bus energization voltages/freqs immediately after switching."""
        isl_a, isl_b = self._island_sources()

        def _bus_v_hz_phi(isl: dict[str, Any], cur_phase: float) -> tuple[float, float, float]:
            if not isl["has_source"]:
                return 0.0, 0.0, 0.0
            if isl["has_util"]:
                return self.cfg.bus_nominal_v, self.cfg.bus_nominal_hz, 0.0
            if isl["gen1"] and isl["gen2"]:
                v = 0.5 * (
                    (self._gen_v[0] or self.cfg.bus_nominal_v)
                    + (self._gen_v[1] or self.cfg.bus_nominal_v)
                )
                hz = 0.5 * (
                    (self._gen_hz[0] or self.cfg.bus_nominal_hz)
                    + (self._gen_hz[1] or self.cfg.bus_nominal_hz)
                )
                return v, hz, cur_phase
            if isl["gen1"]:
                return (
                    self._gen_v[0] or self.cfg.bus_nominal_v,
                    self._gen_hz[0] or self.cfg.bus_nominal_hz,
                    self._gen_phase[0],
                )
            return (
                self._gen_v[1] or self.cfg.bus_nominal_v,
                self._gen_hz[1] or self.cfg.bus_nominal_hz,
                self._gen_phase[1],
            )

        self._bus_swgr_a_v, self._bus_swgr_a_hz, self._bus_swgr_a_phase = _bus_v_hz_phi(
            isl_a, self._bus_swgr_a_phase
        )
        if isl_a["tied"]:
            self._bus_swgr_b_v = self._bus_swgr_a_v
            self._bus_swgr_b_hz = self._bus_swgr_a_hz
            self._bus_swgr_b_phase = self._bus_swgr_a_phase
        else:
            self._bus_swgr_b_v, self._bus_swgr_b_hz, self._bus_swgr_b_phase = _bus_v_hz_phi(
                isl_b, self._bus_swgr_b_phase
            )

        self._bus_mech_v = self._get_ats_voltage("ATS_MECH")
        ups_alive = any(
            st in (M1UnitState.RUNNING, M1UnitState.ON_BATTERY) for st in self._ups_state
        )
        self._bus_cool_ess_v = self.cfg.bus_nominal_v if ups_alive else 0.0

    def _apply_ats_auto_transfer(self, faults: ElectricalFaults) -> None:
        """Auto-transfer ATS from dead source to utility-backed alternate source when enabled."""
        isl_a, isl_b = self._island_sources()
        util_backed = {
            "SWGR_A": isl_a["has_util"] and self._bus_swgr_a_v > UPS_FEEDER_ONLINE_V,
            "SWGR_B": isl_b["has_util"] and self._bus_swgr_b_v > UPS_FEEDER_ONLINE_V,
        }

        def _try_transfer(ats_id: str, disabled: bool) -> None:
            if disabled or self._ats[ats_id] == ATSSource.OPEN:
                return
            cur_v = self._get_ats_voltage(ats_id)
            if cur_v > LIVE_BUS_THRESHOLD_V:
                return
            alt_pos = (
                ATSSource.SOURCE_B
                if self._ats[ats_id] == ATSSource.SOURCE_A
                else ATSSource.SOURCE_A
            )
            if ats_id == "ATS_IT_B":
                alt_bus = "SWGR_B" if alt_pos == ATSSource.SOURCE_A else "SWGR_A"
            else:
                alt_bus = "SWGR_A" if alt_pos == ATSSource.SOURCE_A else "SWGR_B"
            if util_backed[alt_bus]:
                self._ats[ats_id] = alt_pos

        _try_transfer("ATS_IT_A", faults.ats_it_auto_transfer_disabled)
        _try_transfer("ATS_IT_B", faults.ats_it_auto_transfer_disabled)
        _try_transfer("ATS_MECH", faults.ats_mech_auto_transfer_disabled)
        self._bus_mech_v = self._get_ats_voltage("ATS_MECH")

    def _gen_params(
        self, idx: int, commands: ElectricalCommands, faults: ElectricalFaults
    ) -> tuple[float, float, float, float, float, float, bool, bool]:
        """Return (sp_f, sp_v, fault_f, fault_v, fault_phi, droop_mult, autosync_cmd, autosync_fail)."""
        if idx == 0:
            return (
                commands.sp_gen1_freq_trim_hz,
                commands.sp_gen1_volt_trim_pct,
                faults.gen1_freq_bias_hz,
                faults.gen1_volt_bias_pct,
                faults.gen1_phase_offset_deg,
                max(0.1, faults.gen1_droop_gain_mult),
                commands.ctl_gen1_autosync,
                faults.gen1_autosync_failed,
            )
        return (
            commands.sp_gen2_freq_trim_hz,
            commands.sp_gen2_volt_trim_pct,
            faults.gen2_freq_bias_hz,
            faults.gen2_volt_bias_pct,
            faults.gen2_phase_offset_deg,
            max(0.1, faults.gen2_droop_gain_mult),
            commands.ctl_gen2_autosync,
            faults.gen2_autosync_failed,
        )

    def _update_generator_lifecycle(
        self, dt_s: float, commands: ElectricalCommands, faults: ElectricalFaults
    ) -> list[bool]:
        enables = (commands.gen1_enable, commands.gen2_enable)
        isolated = (commands.gen1_isolated, commands.gen2_isolated)
        cb_ids = ("CB_GEN1", "CB_GEN2")
        just_entered_sync = [False, False]

        for idx in (0, 1):
            en = enables[idx]
            iso = isolated[idx]
            cb = cb_ids[idx]
            st = self._gen_state[idx]

            if iso:
                if self._breakers[cb] == BreakerState.CLOSED:
                    self._breakers[cb] = BreakerState.OPEN
                self._gen_state[idx] = M1UnitState.ISOLATED
                self._gen_crank_s[idx] = 0.0
                self._gen_overload_s[idx] = 0.0
                self._gen_kw[idx] = 0.0
                self._gen_v[idx] = 0.0
                self._gen_hz[idx] = 0.0
                self._gen_f_no_load_eff[idx] = None
                continue

            if st == M1UnitState.ISOLATED:
                self._gen_state[idx] = M1UnitState.OFF
                st = M1UnitState.OFF

            if st == M1UnitState.TRIPPED:
                if not en:
                    self._gen_state[idx] = M1UnitState.OFF
                    self._gen_overload_s[idx] = 0.0
                continue

            if not en:
                if self._breakers[cb] == BreakerState.CLOSED:
                    self._breakers[cb] = BreakerState.OPEN
                self._gen_state[idx] = M1UnitState.OFF
                self._gen_crank_s[idx] = 0.0
                self._gen_overload_s[idx] = 0.0
                self._gen_kw[idx] = 0.0
                self._gen_v[idx] = 0.0
                self._gen_hz[idx] = 0.0
                self._gen_f_no_load_eff[idx] = None
                continue

            # en == True and not isolated and not tripped
            if st == M1UnitState.OFF:
                if self._fuel_pct[idx] <= 0.0:
                    continue
                self._gen_state[idx] = M1UnitState.STARTING
                self._gen_crank_s[idx] = 0.0
                st = M1UnitState.STARTING

            if st == M1UnitState.STARTING:
                self._gen_crank_s[idx] += dt_s
                if self._gen_crank_s[idx] >= self.cfg.gen_crank_warmup_s:
                    self._gen_state[idx] = M1UnitState.SYNC_READY
                    just_entered_sync[idx] = True
                    sp_f, sp_v, flt_f, flt_v, flt_phi, _, _, _ = self._gen_params(
                        idx, commands, faults
                    )
                    self._gen_hz[idx] = self.cfg.bus_nominal_hz + sp_f + flt_f
                    self._gen_v[idx] = self.cfg.bus_nominal_v * (1.0 + (sp_v + flt_v) / 100.0)
                    target_phi = self._bus_swgr_a_phase if idx == 0 else self._bus_swgr_b_phase
                    init_offset = flt_phi if abs(flt_phi) > 1e-6 else 45.0
                    self._gen_phase[idx] = _wrap_angle_deg(target_phi + init_offset)

            if self._gen_state[idx] == M1UnitState.SYNC_READY and (
                self._breakers[cb] == BreakerState.CLOSED
            ):
                self._gen_state[idx] = M1UnitState.RUNNING

            if self._gen_state[idx] == M1UnitState.RUNNING and (
                self._breakers[cb] != BreakerState.CLOSED
            ):
                self._gen_state[idx] = M1UnitState.SYNC_READY
                self._gen_kw[idx] = 0.0
                self._gen_f_no_load_eff[idx] = None

        return just_entered_sync

    def _update_sync_ready_generators(
        self,
        dt_s: float,
        commands: ElectricalCommands,
        faults: ElectricalFaults,
        just_entered_sync: list[bool],
    ) -> None:
        for idx in (0, 1):
            if self._gen_state[idx] != M1UnitState.SYNC_READY or just_entered_sync[idx]:
                continue
            sp_f, sp_v, flt_f, flt_v, _, _, auto_cmd, auto_fail = self._gen_params(
                idx, commands, faults
            )
            bus_v = self._bus_swgr_a_v if idx == 0 else self._bus_swgr_b_v
            bus_hz = self._bus_swgr_a_hz if idx == 0 else self._bus_swgr_b_hz
            bus_phi = self._bus_swgr_a_phase if idx == 0 else self._bus_swgr_b_phase
            bus_live = bus_v > LIVE_BUS_THRESHOLD_V

            if auto_cmd and not auto_fail:
                target_hz = bus_hz if bus_live else self.cfg.bus_nominal_hz
                target_v = bus_v if bus_live else self.cfg.bus_nominal_v
                target_phi = bus_phi if bus_live else 0.0
                alpha = 1.0 - math.exp(-dt_s / 4.2) if dt_s > 0.0 else 0.0
                self._gen_hz[idx] += alpha * (target_hz - self._gen_hz[idx])
                self._gen_v[idx] += alpha * (target_v - self._gen_v[idx])
                dphi = _wrap_angle_deg(target_phi - self._gen_phase[idx])
                self._gen_phase[idx] = _wrap_angle_deg(self._gen_phase[idx] + alpha * dphi)
            else:
                self._gen_hz[idx] = self.cfg.bus_nominal_hz + sp_f + flt_f
                self._gen_v[idx] = self.cfg.bus_nominal_v * (1.0 + (sp_v + flt_v) / 100.0)
                if bus_live:
                    df = self._gen_hz[idx] - bus_hz
                    dv_pct = abs(self._gen_v[idx] - bus_v) / self.cfg.bus_nominal_v * 100.0
                    if abs(df) <= 0.12:
                        dphi = _wrap_angle_deg(self._gen_phase[idx] - bus_phi)
                        dphi = _wrap_angle_deg(dphi + df * 18.0 * dt_s)
                        if abs(df) <= 0.08 and dv_pct <= 2.5:
                            # Gentle synchroscope pull-in so trimmed operator can close cleanly
                            dphi *= math.exp(-dt_s / 4.5)
                        self._gen_phase[idx] = _wrap_angle_deg(bus_phi + dphi)
                    else:
                        # Non-aliasing synchroscope rotation when frequency mismatch is large
                        self._gen_phase[idx] = _wrap_angle_deg(
                            self._gen_phase[idx] + df * 47.0 * dt_s
                        )
                else:
                    df = self._gen_hz[idx] - self.cfg.bus_nominal_hz
                    self._gen_phase[idx] = _wrap_angle_deg(self._gen_phase[idx] + df * 18.0 * dt_s)

    def _evolve_bus_phases(self, dt_s: float, island_has_util: tuple[bool, bool]) -> None:
        a_live = self._bus_swgr_a_v > LIVE_BUS_THRESHOLD_V
        b_live = self._bus_swgr_b_v > LIVE_BUS_THRESHOLD_V
        tied = self._breakers["TIE_CB"] == BreakerState.CLOSED

        if not a_live or island_has_util[0]:
            self._bus_swgr_a_phase = 0.0
        else:
            df_a = self._bus_swgr_a_hz - self.cfg.bus_nominal_hz
            phase_a = _wrap_angle_deg(self._bus_swgr_a_phase + df_a * 18.0 * dt_s)
            # Gentle phase pull-in toward live UTIL_A (0 deg) for closed-transition utility return
            dv_a_pct = abs(self._bus_swgr_a_v - self._util_a_v) / self.cfg.bus_nominal_v * 100.0
            if self._util_a_v > LIVE_BUS_THRESHOLD_V and abs(df_a) <= 0.08 and dv_a_pct <= 2.5:
                phase_a *= math.exp(-dt_s / 4.5)
            self._bus_swgr_a_phase = _wrap_angle_deg(phase_a)

        if tied:
            self._bus_swgr_b_phase = self._bus_swgr_a_phase
        elif not b_live or island_has_util[1]:
            self._bus_swgr_b_phase = 0.0
        else:
            if a_live:
                df_tie = self._bus_swgr_b_hz - self._bus_swgr_a_hz
                dv_tie_pct = (
                    abs(self._bus_swgr_b_v - self._bus_swgr_a_v) / self.cfg.bus_nominal_v * 100.0
                )
                if abs(df_tie) <= 0.12:
                    dphi = _wrap_angle_deg(self._bus_swgr_b_phase - self._bus_swgr_a_phase)
                    dphi = _wrap_angle_deg(dphi + df_tie * 18.0 * dt_s)
                    if abs(df_tie) <= 0.08 and dv_tie_pct <= 2.5:
                        dphi *= math.exp(-dt_s / 4.5)
                    self._bus_swgr_b_phase = _wrap_angle_deg(self._bus_swgr_a_phase + dphi)
                else:
                    self._bus_swgr_b_phase = _wrap_angle_deg(
                        self._bus_swgr_b_phase + df_tie * 47.0 * dt_s
                    )
            else:
                df_b = self._bus_swgr_b_hz - self.cfg.bus_nominal_hz
                phase_b = _wrap_angle_deg(self._bus_swgr_b_phase + df_b * 18.0 * dt_s)
                dv_b_pct = (
                    abs(self._bus_swgr_b_v - self._util_b_v) / self.cfg.bus_nominal_v * 100.0
                )
                if self._util_b_v > LIVE_BUS_THRESHOLD_V and abs(df_b) <= 0.08 and dv_b_pct <= 2.5:
                    phase_b *= math.exp(-dt_s / 4.5)
                self._bus_swgr_b_phase = _wrap_angle_deg(phase_b)

        if self._gen_state[0] == M1UnitState.RUNNING:
            self._gen_phase[0] = self._bus_swgr_a_phase
        if self._gen_state[1] == M1UnitState.RUNNING:
            self._gen_phase[1] = self._bus_swgr_b_phase

    def _solve_steady_snapshot(
        self,
        commands: ElectricalCommands,
        bc: M1BoundaryConditions,
        faults: ElectricalFaults,
    ) -> ElectricalStepOutput:
        """Compute initial equilibrium snapshot during reset() without ramp transients."""
        self._refresh_bus_voltages()
        isl_a, isl_b = self._island_sources()
        eta = self.cfg.ups_efficiency

        # Determine UPS online/on-battery states
        feeder_v = [self._get_ats_voltage("ATS_IT_A"), self._get_ats_voltage("ATS_IT_B")]
        ups_failed = [faults.ups1_failed, faults.ups2_failed]
        ups_online = [
            (not ups_failed[i]) and (feeder_v[i] > UPS_FEEDER_ONLINE_V) for i in (0, 1)
        ]
        ups_can_serve = [
            ups_online[i] or ((not ups_failed[i]) and self._ups_soc_pct[i] > 0.0)
            for i in (0, 1)
        ]

        crit_demand = commands.it_load_kw + commands.essential_cool_kw
        ups_out = [0.0, 0.0]
        if ups_can_serve[0] and ups_can_serve[1]:
            cap = 2.0 * self.cfg.ups_rated_kw
            served = min(crit_demand, cap)
            ups_out = [0.5 * served, 0.5 * served]
        elif ups_can_serve[0]:
            served = min(crit_demand, self.cfg.ups_rated_kw)
            ups_out = [served, 0.0]
        elif ups_can_serve[1]:
            served = min(crit_demand, self.cfg.ups_rated_kw)
            ups_out = [0.0, served]
        else:
            served = 0.0

        if served > 0.0:
            kw_bus_cool_ess = min(commands.essential_cool_kw, served)
            kw_it_served = max(0.0, served - kw_bus_cool_ess)
            kw_it_shed = max(0.0, commands.it_load_kw - kw_it_served)
            self._bus_cool_ess_v = self.cfg.bus_nominal_v
        else:
            kw_bus_cool_ess = 0.0
            kw_it_served = 0.0
            kw_it_shed = commands.it_load_kw
            self._bus_cool_ess_v = 0.0

        for i in (0, 1):
            base_in = ups_out[i] / eta if ups_out[i] > 0.0 else 0.0
            if ups_failed[i]:
                self._ups_state[i] = M1UnitState.TRIPPED
                self._ups_in_kw[i] = 0.0
                self._ups_batt_kw[i] = 0.0
            elif ups_online[i]:
                self._ups_state[i] = M1UnitState.RUNNING
                self._ups_in_kw[i] = base_in
                self._ups_batt_kw[i] = 0.0
            elif self._ups_soc_pct[i] > 0.0:
                self._ups_state[i] = M1UnitState.ON_BATTERY
                self._ups_in_kw[i] = 0.0
                self._ups_batt_kw[i] = base_in
            else:
                self._ups_state[i] = M1UnitState.TRIPPED
                self._ups_in_kw[i] = 0.0
                self._ups_batt_kw[i] = 0.0
            self._ups_out_kw[i] = ups_out[i]

        kw_losses = sum(u * (1.0 / eta - 1.0) for u in ups_out)
        kw_bus_mech = commands.mech_bus_kw if self._bus_mech_v > LIVE_BUS_THRESHOLD_V else 0.0

        bus_load = {"SWGR_A": 0.0, "SWGR_B": 0.0}
        for i, ats_id in enumerate(("ATS_IT_A", "ATS_IT_B")):
            bus = self._get_ats_bus(ats_id)
            if bus is not None:
                bus_load[bus] += self._ups_in_kw[i]
        mech_bus = self._get_ats_bus("ATS_MECH")
        if mech_bus is not None and kw_bus_mech > 0.0:
            bus_load[mech_bus] += kw_bus_mech

        util_a_kw, util_b_kw, _, _ = self._dispatch_islands(
            dt_s=0.0,
            bus_load=bus_load,
            isl_a=isl_a,
            isl_b=isl_b,
            commands=commands,
            faults=faults,
        )
        return self._build_output(
            util_a_kw=util_a_kw,
            util_b_kw=util_b_kw,
            kw_bus_mech=kw_bus_mech,
            kw_bus_cool_ess=kw_bus_cool_ess,
            kw_it_total=commands.it_load_kw,
            kw_it_served=kw_it_served,
            kw_it_shed=kw_it_shed,
            kw_losses=kw_losses,
            trips=[],
        )

    def _solve_coupled_power_flow(
        self,
        dt_s: float,
        commands: ElectricalCommands,
        faults: ElectricalFaults,
        gen_prev_kw_start: list[float],
    ) -> tuple[
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        tuple[bool, bool],
        list[ElectricalTripEvent],
    ]:
        """Solve 2N UPS walk-in/battery + switchgear island droop + generator protection."""
        self._refresh_bus_voltages()
        isl_a, isl_b = self._island_sources()
        trips: list[ElectricalTripEvent] = []
        eta = self.cfg.ups_efficiency
        dt_h = dt_s / 3600.0

        feeder_bus = [self._get_ats_bus("ATS_IT_A"), self._get_ats_bus("ATS_IT_B")]
        feeder_v = [self._get_ats_voltage("ATS_IT_A"), self._get_ats_voltage("ATS_IT_B")]
        ups_failed = [faults.ups1_failed, faults.ups2_failed]
        cap_kwh = [
            self.cfg.ups_battery_kwh * max(0.05, faults.ups1_capacity_mult),
            self.cfg.ups_battery_kwh * max(0.05, faults.ups2_capacity_mult),
        ]
        ups_online = [
            (not ups_failed[i]) and (feeder_v[i] > UPS_FEEDER_ONLINE_V) for i in (0, 1)
        ]

        # Reset previous rectifier input if a UPS lost its AC feeder
        for i in (0, 1):
            if not ups_online[i]:
                self._ups_prev_in_kw[i] = 0.0

        # Determine which UPS modules can serve critical output this step
        ups_can_serve = [
            ups_online[i] or ((not ups_failed[i]) and self._ups_soc_pct[i] > 0.0)
            for i in (0, 1)
        ]

        # Check whether an ON_BATTERY UPS has enough remaining battery energy for its share
        crit_demand = commands.it_load_kw + commands.essential_cool_kw
        for _ in range(2):
            if ups_can_serve[0] and ups_can_serve[1]:
                tentative_out = [
                    0.5 * min(crit_demand, 2.0 * self.cfg.ups_rated_kw),
                    0.5 * min(crit_demand, 2.0 * self.cfg.ups_rated_kw),
                ]
            elif ups_can_serve[0]:
                tentative_out = [min(crit_demand, self.cfg.ups_rated_kw), 0.0]
            elif ups_can_serve[1]:
                tentative_out = [0.0, min(crit_demand, self.cfg.ups_rated_kw)]
            else:
                tentative_out = [0.0, 0.0]

            changed = False
            for i in (0, 1):
                if ups_can_serve[i] and not ups_online[i]:
                    need_kwh = (tentative_out[i] / eta) * dt_h
                    avail_kwh = (self._ups_soc_pct[i] / 100.0) * cap_kwh[i]
                    if avail_kwh + 1e-9 < need_kwh:
                        self._ups_soc_pct[i] = 0.0
                        ups_can_serve[i] = False
                        changed = True
            if not changed:
                break

        # Final served critical load & UPS outputs
        if ups_can_serve[0] and ups_can_serve[1]:
            served = min(crit_demand, 2.0 * self.cfg.ups_rated_kw)
            ups_out = [0.5 * served, 0.5 * served]
        elif ups_can_serve[0]:
            served = min(crit_demand, self.cfg.ups_rated_kw)
            ups_out = [served, 0.0]
        elif ups_can_serve[1]:
            served = min(crit_demand, self.cfg.ups_rated_kw)
            ups_out = [0.0, served]
        else:
            served = 0.0
            ups_out = [0.0, 0.0]

        if served > 0.0:
            kw_bus_cool_ess = min(commands.essential_cool_kw, served)
            kw_it_served = max(0.0, served - kw_bus_cool_ess)
            kw_it_shed = max(0.0, commands.it_load_kw - kw_it_served)
            self._bus_cool_ess_v = self.cfg.bus_nominal_v
        else:
            kw_bus_cool_ess = 0.0
            kw_it_served = 0.0
            kw_it_shed = commands.it_load_kw
            self._bus_cool_ess_v = 0.0

        # Estimate generator load fraction causally (using previous mechanical load so charger
        # does not clairvoyantly cancel an abrupt external step load on the same substep)
        kw_bus_mech = commands.mech_bus_kw if self._bus_mech_v > LIVE_BUS_THRESHOLD_V else 0.0
        mech_bus = self._get_ats_bus("ATS_MECH")

        max_walkin = min(UPS_WALKIN_KW_PER_10S, (UPS_WALKIN_KW_PER_10S / 10.0) * dt_s)
        est_bus_load = {"SWGR_A": 0.0, "SWGR_B": 0.0}
        causal_mech_kw = min(kw_bus_mech, self._prev_mech_bus_kw)
        if mech_bus is not None and causal_mech_kw > 0.0:
            est_bus_load[mech_bus] += causal_mech_kw
        for i in (0, 1):
            if ups_online[i] and feeder_bus[i] is not None:
                base_in = ups_out[i] / eta
                est_bus_load[feeder_bus[i]] += min(base_in, self._ups_prev_in_kw[i] + max_walkin)

        def _gen_load_pct_for_bus(bus_name: str | None) -> float:
            if bus_name is None:
                return 0.0
            isl = isl_a if bus_name == "SWGR_A" else isl_b
            if isl["has_util"]:
                return 0.0
            n_gens = int(isl["gen1"]) + int(isl["gen2"])
            if n_gens == 0:
                return 0.0
            total_l = (
                est_bus_load["SWGR_A"] + est_bus_load["SWGR_B"]
                if isl["tied"]
                else est_bus_load[bus_name]
            )
            return (total_l / (n_gens * self.cfg.gen_continuous_kw)) * 100.0

        # Compute each UPS's rectifier input, battery power, SOC update, and state
        for i in (0, 1):
            base_in = ups_out[i] / eta if ups_out[i] > 0.0 else 0.0
            if ups_failed[i]:
                self._ups_state[i] = M1UnitState.TRIPPED
                self._ups_in_kw[i] = 0.0
                self._ups_out_kw[i] = 0.0
                self._ups_batt_kw[i] = 0.0
                continue

            if ups_online[i]:
                self._ups_state[i] = M1UnitState.RUNNING
                self._ups_depleted_notified[i] = False
                charge_kw = 0.0
                if self._ups_soc_pct[i] < UPS_RECHARGE_THRESHOLD_PCT and dt_h > 0.0:
                    max_to_full = ((100.0 - self._ups_soc_pct[i]) / 100.0) * cap_kwh[i] / dt_h
                    charge_kw = min(self.cfg.ups_max_charge_kw, max_to_full)
                    gen_pct = _gen_load_pct_for_bus(feeder_bus[i])
                    if gen_pct >= 95.0:
                        charge_kw = 0.0
                    elif gen_pct > 85.0:
                        charge_kw *= (95.0 - gen_pct) / 10.0

                target_in = base_in + charge_kw
                rect_in = min(target_in, self._ups_prev_in_kw[i] + max_walkin)
                batt_kw = base_in - rect_in

                # If recovering from 0% SOC during rectifier walk-in, battery cannot discharge
                if batt_kw > 0.0:
                    avail_kwh = (self._ups_soc_pct[i] / 100.0) * cap_kwh[i]
                    if dt_h > 0.0 and avail_kwh + 1e-9 < batt_kw * dt_h:
                        batt_kw = avail_kwh / dt_h
                        actual_served_i = (rect_in + batt_kw) * eta
                        delta_shed = max(0.0, ups_out[i] - actual_served_i)
                        ups_out[i] = actual_served_i
                        it_reduce = min(kw_it_served, delta_shed)
                        kw_it_served -= it_reduce
                        kw_it_shed += it_reduce
                        rem = delta_shed - it_reduce
                        if rem > 0.0:
                            kw_bus_cool_ess = max(0.0, kw_bus_cool_ess - rem)

                self._ups_in_kw[i] = rect_in
                self._ups_out_kw[i] = ups_out[i]
                self._ups_batt_kw[i] = batt_kw
                if dt_h > 0.0:
                    self._ups_soc_pct[i] = max(
                        0.0,
                        min(100.0, self._ups_soc_pct[i] - (batt_kw * dt_h / cap_kwh[i]) * 100.0),
                    )
            elif ups_can_serve[i]:
                self._ups_state[i] = M1UnitState.ON_BATTERY
                self._ups_in_kw[i] = 0.0
                self._ups_out_kw[i] = ups_out[i]
                self._ups_batt_kw[i] = base_in
                if dt_h > 0.0:
                    self._ups_soc_pct[i] = max(
                        0.0,
                        min(100.0, self._ups_soc_pct[i] - (base_in * dt_h / cap_kwh[i]) * 100.0),
                    )
            else:
                self._ups_state[i] = M1UnitState.TRIPPED
                self._ups_in_kw[i] = 0.0
                self._ups_out_kw[i] = 0.0
                self._ups_batt_kw[i] = 0.0
                if not self._ups_depleted_notified[i]:
                    self._ups_depleted_notified[i] = True
                    trips.append(
                        ElectricalTripEvent(
                            code="UPS_BATTERY_DEPLETED",
                            unit_id=f"UPS-{i + 1}",
                            detail=f"UPS-{i + 1} battery depleted (0.0% SOC) with feeder de-energized.",
                            operator_induced=False,
                        )
                    )

        kw_losses = sum(u * (1.0 / eta - 1.0) for u in self._ups_out_kw)

        # Sum switchgear bus loads and dispatch sources
        bus_load = {"SWGR_A": 0.0, "SWGR_B": 0.0}
        for i in (0, 1):
            if feeder_bus[i] is not None:
                bus_load[feeder_bus[i]] += self._ups_in_kw[i]
        if mech_bus is not None and kw_bus_mech > 0.0:
            bus_load[mech_bus] += kw_bus_mech

        util_a_kw, util_b_kw, has_util_a, has_util_b = self._dispatch_islands(
            dt_s=dt_s,
            bus_load=bus_load,
            isl_a=isl_a,
            isl_b=isl_b,
            commands=commands,
            faults=faults,
        )

        # Check generator step-load under-frequency cliff and overload relays
        gen_trips = self._check_generator_protections(
            dt_s=dt_s,
            gen_prev_kw_start=gen_prev_kw_start,
            island_has_util=(has_util_a, has_util_b),
        )
        trips.extend(gen_trips)

        return (
            util_a_kw,
            util_b_kw,
            kw_bus_mech,
            kw_bus_cool_ess,
            kw_it_served,
            kw_it_shed,
            kw_losses,
            (has_util_a, has_util_b),
            trips,
        )

    def _dispatch_islands(
        self,
        dt_s: float,
        bus_load: dict[str, float],
        isl_a: dict[str, Any],
        isl_b: dict[str, Any],
        commands: ElectricalCommands,
        faults: ElectricalFaults,
    ) -> tuple[float, float, bool, bool]:
        """Solve generator droop sharing and utility import per electrical island."""
        util_a_kw = 0.0
        util_b_kw = 0.0
        if self._gen_state[0] != M1UnitState.RUNNING:
            self._gen_kw[0] = 0.0
        if self._gen_state[1] != M1UnitState.RUNNING:
            self._gen_kw[1] = 0.0

        def _gen_droop_info(idx: int, paralleled: bool) -> tuple[float, float, float]:
            sp_f, sp_v, flt_f, flt_v, _, droop_mult, _, _ = self._gen_params(
                idx, commands, faults
            )
            f0_target = self.cfg.bus_nominal_hz + sp_f + flt_f
            slope = (
                (self.cfg.gen_droop_pct / 100.0)
                * droop_mult
                * self.cfg.bus_nominal_hz
                / self.cfg.gen_continuous_kw
            )
            # Governor speed-reference (MOP) soft slew only when paralleled with another source
            f0_eff = self._gen_f_no_load_eff[idx]
            if not paralleled or f0_eff is None:
                f0_eff = f0_target
            elif dt_s > 0.0:
                max_df = (
                    min(GEN_SOFTLOAD_KW_PER_10S, (GEN_SOFTLOAD_KW_PER_10S / 10.0) * dt_s) * slope
                )
                if abs(f0_target - f0_eff) <= max_df:
                    f0_eff = f0_target
                else:
                    f0_eff += math.copysign(max_df, f0_target - f0_eff)
            self._gen_f_no_load_eff[idx] = f0_eff
            v_target = self.cfg.bus_nominal_v * (1.0 + (sp_v + flt_v) / 100.0)
            return f0_eff, slope, v_target

        def _solve_one_island(
            isl: dict[str, Any], total_kw: float
        ) -> tuple[float, float, float, float, float, float]:
            """Return (bus_v, bus_hz, u_a_kw, u_b_kw, g1_kw, g2_kw)."""
            if not isl["has_source"]:
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

            if isl["has_util"]:
                f_bus = self.cfg.bus_nominal_hz
                v_bus = self.cfg.bus_nominal_v
                g_kw = [0.0, 0.0]
                for idx, present in ((0, isl["gen1"]), (1, isl["gen2"])):
                    if present:
                        f0, slope, _ = _gen_droop_info(idx, paralleled=True)
                        g_kw[idx] = max(0.0, (f0 - f_bus) / slope)
                g_sum = g_kw[0] + g_kw[1]
                if g_sum > total_kw and g_sum > 1e-9:
                    scale = total_kw / g_sum
                    g_kw[0] *= scale
                    g_kw[1] *= scale
                rem = max(0.0, total_kw - g_kw[0] - g_kw[1])
                n_util = int(isl["util_a"]) + int(isl["util_b"])
                ua = rem / n_util if isl["util_a"] else 0.0
                ub = rem / n_util if isl["util_b"] else 0.0
                return v_bus, f_bus, ua, ub, g_kw[0], g_kw[1]

            # Generator-only island
            if isl["gen1"] and isl["gen2"]:
                f0_1, m1, v1 = _gen_droop_info(0, paralleled=True)
                f0_2, m2, v2 = _gen_droop_info(1, paralleled=True)
                inv1 = 1.0 / m1
                inv2 = 1.0 / m2
                f_bus = (f0_1 * inv1 + f0_2 * inv2 - total_kw) / (inv1 + inv2)
                p1 = (f0_1 - f_bus) * inv1
                p2 = (f0_2 - f_bus) * inv2
                if p1 < 0.0:
                    p1 = 0.0
                    p2 = total_kw
                    f_bus = f0_2 - m2 * p2
                elif p2 < 0.0:
                    p2 = 0.0
                    p1 = total_kw
                    f_bus = f0_1 - m1 * p1
                v_bus = 0.5 * (v1 + v2)
                return v_bus, f_bus, 0.0, 0.0, p1, p2

            if isl["gen1"]:
                f0_1, m1, v1 = _gen_droop_info(0, paralleled=False)
                f_bus = f0_1 - m1 * total_kw
                return v1, f_bus, 0.0, 0.0, total_kw, 0.0

            f0_2, m2, v2 = _gen_droop_info(1, paralleled=False)
            f_bus = f0_2 - m2 * total_kw
            return v2, f_bus, 0.0, 0.0, 0.0, total_kw

        if isl_a["tied"]:
            total_kw = bus_load["SWGR_A"] + bus_load["SWGR_B"]
            v_bus, f_bus, util_a_kw, util_b_kw, g1_kw, g2_kw = _solve_one_island(isl_a, total_kw)
            self._bus_swgr_a_v = self._bus_swgr_b_v = v_bus
            self._bus_swgr_a_hz = self._bus_swgr_b_hz = f_bus
            if isl_a["gen1"]:
                self._gen_kw[0] = g1_kw
                self._gen_v[0] = v_bus
                self._gen_hz[0] = f_bus
            if isl_a["gen2"]:
                self._gen_kw[1] = g2_kw
                self._gen_v[1] = v_bus
                self._gen_hz[1] = f_bus
            return util_a_kw, util_b_kw, isl_a["has_util"], isl_a["has_util"]

        va, fa, util_a_kw, _, g1_kw, _ = _solve_one_island(isl_a, bus_load["SWGR_A"])
        vb, fb, _, util_b_kw, _, g2_kw = _solve_one_island(isl_b, bus_load["SWGR_B"])
        self._bus_swgr_a_v, self._bus_swgr_a_hz = va, fa
        self._bus_swgr_b_v, self._bus_swgr_b_hz = vb, fb
        if isl_a["gen1"]:
            self._gen_kw[0] = g1_kw
            self._gen_v[0] = va
            self._gen_hz[0] = fa
        if isl_b["gen2"]:
            self._gen_kw[1] = g2_kw
            self._gen_v[1] = vb
            self._gen_hz[1] = fb
        return util_a_kw, util_b_kw, isl_a["has_util"], isl_b["has_util"]

    def _check_generator_protections(
        self,
        dt_s: float,
        gen_prev_kw_start: list[float],
        island_has_util: tuple[bool, bool],
    ) -> list[ElectricalTripEvent]:
        """Evaluate 450 kW step-load under-frequency cliff and overload protection."""
        trips: list[ElectricalTripEvent] = []
        cb_ids = ("CB_GEN1", "CB_GEN2")

        for idx in (0, 1):
            if self._gen_state[idx] != M1UnitState.RUNNING:
                continue
            gen_id = f"GEN-{idx + 1}"
            cb_id = cb_ids[idx]
            kw = self._gen_kw[idx]
            step_kw = kw - gen_prev_kw_start[idx]
            self._gen_step_kw[idx] = step_kw
            load_pct = (kw / self.cfg.gen_continuous_kw) * 100.0

            # 1. Step-load under-frequency cliff (islanded generator only)
            if not island_has_util[idx] and step_kw > self.cfg.gen_step_load_limit_kw:
                f_bus = self._bus_swgr_a_hz if idx == 0 else self._bus_swgr_b_hz
                f_transient = f_bus - 3.8 * (step_kw / self.cfg.gen_step_load_limit_kw)
                self._breakers[cb_id] = BreakerState.TRIPPED
                self._trip_generator(idx)
                trips.append(
                    ElectricalTripEvent(
                        code="GEN_STEP_LOAD_UNDERFREQ",
                        unit_id=gen_id,
                        detail=(
                            f"{gen_id} tripped on under-frequency ({f_transient:.2f} Hz < "
                            f"{self.cfg.freq_under_trip_hz:.1f} Hz) after +{step_kw:.1f} kW "
                            f"step load (> {self.cfg.gen_step_load_limit_kw:.0f} kW limit)."
                        ),
                        operator_induced=True,
                    )
                )
                continue

            # 2. Instantaneous overload (> 120% = 1980 kW)
            if load_pct > self.cfg.gen_instant_trip_pct:
                self._breakers[cb_id] = BreakerState.TRIPPED
                self._trip_generator(idx)
                trips.append(
                    ElectricalTripEvent(
                        code="GEN_OVERLOAD_TRIP",
                        unit_id=gen_id,
                        detail=(
                            f"{gen_id} instant overload trip at {kw:.1f} kW ({load_pct:.1f}% > "
                            f"{self.cfg.gen_instant_trip_pct:.0f}%)."
                        ),
                        operator_induced=False,
                    )
                )
                continue

            # 3. Inverse-time cumulative overload (> 105% = 1732.5 kW for > 30 s)
            if load_pct > self.cfg.gen_overload_pct:
                self._gen_overload_s[idx] += dt_s
                if self._gen_overload_s[idx] > self.cfg.gen_overload_trip_s:
                    self._breakers[cb_id] = BreakerState.TRIPPED
                    self._trip_generator(idx)
                    trips.append(
                        ElectricalTripEvent(
                            code="GEN_OVERLOAD_TRIP",
                            unit_id=gen_id,
                            detail=(
                                f"{gen_id} thermal overload trip: > {self.cfg.gen_overload_pct:.0f}% "
                                f"for > {self.cfg.gen_overload_trip_s:.0f} s ({kw:.1f} kW, {load_pct:.1f}%)."
                            ),
                            operator_induced=False,
                        )
                    )
            elif load_pct <= 100.0:
                self._gen_overload_s[idx] = max(0.0, self._gen_overload_s[idx] - 0.5 * dt_s)

        return trips

    def _update_fuel_tanks(
        self, dt_s: float, faults: ElectricalFaults
    ) -> list[ElectricalTripEvent]:
        """Update diesel day-tank levels (burn & automatic transfer pump refill)."""
        trips: list[ElectricalTripEvent] = []
        if dt_s <= 0.0:
            return trips
        dt_h = dt_s / 3600.0
        cb_ids = ("CB_GEN1", "CB_GEN2")
        xfer_failed = (faults.gen1_fuel_transfer_failed, faults.gen2_fuel_transfer_failed)
        manual_bypass = (faults.gen1_fuel_manual_bypass, faults.gen2_fuel_manual_bypass)

        for idx in (0, 1):
            st = self._gen_state[idx]
            liters = (self._fuel_pct[idx] / 100.0) * self.cfg.fuel_day_capacity_l

            burn_lph = 0.0
            if st in (M1UnitState.STARTING, M1UnitState.SYNC_READY, M1UnitState.RUNNING):
                load_frac = max(0.0, self._gen_kw[idx] / self.cfg.gen_continuous_kw)
                burn_lph = (0.15 + 0.85 * load_frac) * self.cfg.fuel_full_load_burn_lph

            refill_lph = 0.0
            can_refill = (not xfer_failed[idx]) or manual_bypass[idx]
            if self._fuel_pct[idx] < FUEL_REFILL_THRESHOLD_PCT and can_refill:
                refill_lph = self.cfg.fuel_transfer_lph

            liters = max(0.0, min(self.cfg.fuel_day_capacity_l, liters + (refill_lph - burn_lph) * dt_h))
            self._fuel_pct[idx] = (liters / self.cfg.fuel_day_capacity_l) * 100.0

            if self._fuel_pct[idx] <= 0.0 and st in (
                M1UnitState.STARTING,
                M1UnitState.SYNC_READY,
                M1UnitState.RUNNING,
            ):
                self._breakers[cb_ids[idx]] = BreakerState.TRIPPED
                self._trip_generator(idx)
                trips.append(
                    ElectricalTripEvent(
                        code="GEN_FUEL_STARVATION",
                        unit_id=f"GEN-{idx + 1}",
                        detail=f"GEN-{idx + 1} tripped on fuel day tank starvation (0.0%).",
                        operator_induced=False,
                    )
                )

        return trips

    def _compute_synchroscope(self) -> dict[str, float]:
        """Compute synchroscope Δf, Δφ, ΔV% across TIE_CB, CB_GEN1, CB_GEN2."""
        res = {
            "df_tie": 0.0,
            "dphase_tie": 0.0,
            "dv_tie": 0.0,
            "df_g1": 0.0,
            "dphase_g1": 0.0,
            "dv_g1": 0.0,
            "df_g2": 0.0,
            "dphase_g2": 0.0,
            "dv_g2": 0.0,
        }
        if (
            self._breakers["TIE_CB"] != BreakerState.CLOSED
            and self._bus_swgr_a_v > LIVE_BUS_THRESHOLD_V
            and self._bus_swgr_b_v > LIVE_BUS_THRESHOLD_V
        ):
            res["df_tie"] = self._bus_swgr_a_hz - self._bus_swgr_b_hz
            res["dphase_tie"] = _wrap_angle_deg(self._bus_swgr_a_phase - self._bus_swgr_b_phase)
            res["dv_tie"] = (
                (self._bus_swgr_a_v - self._bus_swgr_b_v) / self.cfg.bus_nominal_v * 100.0
            )

        if (
            self._breakers["CB_GEN1"] != BreakerState.CLOSED
            and self._gen_v[0] > LIVE_BUS_THRESHOLD_V
            and self._bus_swgr_a_v > LIVE_BUS_THRESHOLD_V
        ):
            res["df_g1"] = self._gen_hz[0] - self._bus_swgr_a_hz
            res["dphase_g1"] = _wrap_angle_deg(self._gen_phase[0] - self._bus_swgr_a_phase)
            res["dv_g1"] = (self._gen_v[0] - self._bus_swgr_a_v) / self.cfg.bus_nominal_v * 100.0

        if (
            self._breakers["CB_GEN2"] != BreakerState.CLOSED
            and self._gen_v[1] > LIVE_BUS_THRESHOLD_V
            and self._bus_swgr_b_v > LIVE_BUS_THRESHOLD_V
        ):
            res["df_g2"] = self._gen_hz[1] - self._bus_swgr_b_hz
            res["dphase_g2"] = _wrap_angle_deg(self._gen_phase[1] - self._bus_swgr_b_phase)
            res["dv_g2"] = (self._gen_v[1] - self._bus_swgr_b_v) / self.cfg.bus_nominal_v * 100.0

        return res

    def _build_output(
        self,
        *,
        util_a_kw: float,
        util_b_kw: float,
        kw_bus_mech: float,
        kw_bus_cool_ess: float,
        kw_it_total: float,
        kw_it_served: float,
        kw_it_shed: float,
        kw_losses: float,
        trips: list[ElectricalTripEvent],
    ) -> ElectricalStepOutput:
        sync = self._compute_synchroscope()
        util_total_kw = util_a_kw + util_b_kw
        supply_kw = (
            util_total_kw
            + self._gen_kw[0]
            + self._gen_kw[1]
            + self._ups_batt_kw[0]
            + self._ups_batt_kw[1]
        )
        demand_kw = kw_it_served + kw_bus_cool_ess + kw_bus_mech + kw_losses
        denom = max(abs(supply_kw), abs(demand_kw))
        power_balance_err_pct = 0.0 if denom < 1e-6 else abs(supply_kw - demand_kw) / denom * 100.0

        return ElectricalStepOutput(
            t_s=self._t_s,
            bus_swgr_a_v=self._bus_swgr_a_v,
            bus_swgr_b_v=self._bus_swgr_b_v,
            bus_swgr_a_hz=self._bus_swgr_a_hz,
            bus_swgr_b_hz=self._bus_swgr_b_hz,
            bus_swgr_a_phase_deg=self._bus_swgr_a_phase,
            bus_swgr_b_phase_deg=self._bus_swgr_b_phase,
            bus_mech_v=self._bus_mech_v,
            bus_cool_ess_v=self._bus_cool_ess_v,
            bus_mech_energized=self._bus_mech_v > LIVE_BUS_THRESHOLD_V,
            bus_cool_ess_energized=self._bus_cool_ess_v > LIVE_BUS_THRESHOLD_V,
            breaker_states=dict(self._breakers),
            ats_states=dict(self._ats),
            gen1_state=self._gen_state[0],
            gen2_state=self._gen_state[1],
            gen1_kw=self._gen_kw[0],
            gen2_kw=self._gen_kw[1],
            gen1_load_pct=(self._gen_kw[0] / self.cfg.gen_continuous_kw) * 100.0,
            gen2_load_pct=(self._gen_kw[1] / self.cfg.gen_continuous_kw) * 100.0,
            gen1_v=self._gen_v[0],
            gen2_v=self._gen_v[1],
            gen1_hz=self._gen_hz[0],
            gen2_hz=self._gen_hz[1],
            gen1_phase_deg=self._gen_phase[0],
            gen2_phase_deg=self._gen_phase[1],
            gen1_step_kw=self._gen_step_kw[0],
            gen2_step_kw=self._gen_step_kw[1],
            fuel_day1_pct=self._fuel_pct[0],
            fuel_day2_pct=self._fuel_pct[1],
            sync_df_tie=sync["df_tie"],
            sync_dphase_tie=sync["dphase_tie"],
            sync_dv_tie_pct=sync["dv_tie"],
            sync_df_gen1=sync["df_g1"],
            sync_dphase_gen1=sync["dphase_g1"],
            sync_dv_gen1_pct=sync["dv_g1"],
            sync_df_gen2=sync["df_g2"],
            sync_dphase_gen2=sync["dphase_g2"],
            sync_dv_gen2_pct=sync["dv_g2"],
            ups1_state=self._ups_state[0],
            ups2_state=self._ups_state[1],
            ups1_soc_pct=self._ups_soc_pct[0],
            ups2_soc_pct=self._ups_soc_pct[1],
            ups1_in_kw=self._ups_in_kw[0],
            ups2_in_kw=self._ups_in_kw[1],
            ups1_out_kw=self._ups_out_kw[0],
            ups2_out_kw=self._ups_out_kw[1],
            ups1_batt_kw=self._ups_batt_kw[0],
            ups2_batt_kw=self._ups_batt_kw[1],
            util_a_v=self._util_a_v,
            util_b_v=self._util_b_v,
            util_freq_hz=self._util_freq_hz,
            util_a_kw=util_a_kw,
            util_b_kw=util_b_kw,
            util_total_kw=util_total_kw,
            kw_bus_mech=kw_bus_mech,
            kw_bus_cool_ess=kw_bus_cool_ess,
            kw_it_total=kw_it_total,
            kw_it_shed=kw_it_shed,
            kw_plant_total=demand_kw,
            kw_losses=kw_losses,
            power_balance_err_pct=power_balance_err_pct,
            trips=trips,
        )
