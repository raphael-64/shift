"""M1 defect injection, scheduled event engine, field mitigations, and sensor/SCADA layer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from shift.m1.contracts import (
    ElectricalFaults,
    M1DefectClass,
    M1DefectSpec,
    M1ScenarioSpec,
    M1ScheduledEvent,
    ThermalFaults,
)
from shift.m1.spec_loader import load_m1_tags

_EXACT_TAG_PREFIXES: tuple[str, ...] = (
    "STS_",
    "SP_",
    "CTL_",
    "KW_LIMIT_",
    "VFD_",
    "TARIFF_",
    "COST_",
    "PEAK_",
    "WATER_USE_",
    "SYNC_",
)

_EXACT_TAG_NAMES: frozenset[str] = frozenset({"KW_IT_SHED", "PUE_INST"})

# Defects that could trip mechanical equipment during the clean 15-min pre-shift warmup
_EPISODE_ONSET_DEFECTS: frozenset[M1DefectClass] = frozenset(
    {
        M1DefectClass.INVERTED_CONTROL_VALVE,
        M1DefectClass.CDU_FILTER_HIGH_DP,
        M1DefectClass.TOWER_FAN_DRIVE_FAULT,
        M1DefectClass.MAKEUP_VALVE_STUCK_CLOSED,
        M1DefectClass.CRAH_DAMPER_OR_VALVE_STUCK,
    }
)


def _extract_index(
    params: dict[str, Any],
    component_id: str,
    *,
    keys: tuple[str, ...] = ("idx", "unit_idx", "cdu_idx", "ch_idx", "ct_idx", "crah_idx"),
    id_keys: tuple[str, ...] = ("unit_id", "cdu_id", "chiller_id", "tower_id", "crah_id"),
    max_idx: int = 2,
) -> int:
    for k in keys:
        if k in params and params[k] is not None:
            return max(0, min(max_idx, int(params[k])))
    candidates: list[str] = []
    for k in id_keys:
        if k in params and params[k]:
            candidates.append(str(params[k]))
    candidates.append(str(component_id))
    for text in candidates:
        m = re.search(r"(\d+)", text)
        if m:
            idx = int(m.group(1)) - 1
            return max(0, min(max_idx, idx))
    return 0


def _extract_gen_targets(params: dict[str, Any], component_id: str) -> list[int]:
    raw = str(params.get("unit_id", params.get("gen_id", component_id))).upper()
    if "BOTH" in raw or "ALL" in raw:
        return [1, 2]
    if "2" in raw:
        return [2]
    return [1]


def _extract_feeder_targets(params: dict[str, Any]) -> tuple[bool, bool]:
    raw = str(params.get("feeder", params.get("feeders", "BOTH"))).upper()
    if "BOTH" in raw or "ALL" in raw or "DUAL" in raw:
        return (True, True)
    hit_a = "A" in raw or "1" in raw
    hit_b = "B" in raw or "2" in raw
    if not hit_a and not hit_b:
        return (True, True)
    return (hit_a, hit_b)


def _set_tuple3(t: tuple[Any, Any, Any], idx: int, val: Any) -> tuple[Any, Any, Any]:
    lst = list(t)
    lst[idx] = val
    return (lst[0], lst[1], lst[2])


def _set_tuple4(t: tuple[Any, Any, Any, Any], idx: int, val: Any) -> tuple[Any, Any, Any, Any]:
    lst = list(t)
    lst[idx] = val
    return (lst[0], lst[1], lst[2], lst[3])


@dataclass
class M1SensorDefects:
    """Active sensor-layer defects at a single simulation instant."""

    swaps: list[tuple[str, str]] = field(default_factory=list)
    biases: dict[str, float] = field(default_factory=dict)
    freezes: dict[str, float | None] = field(default_factory=dict)


@dataclass
class M1LoadStepModifier:
    """Cumulative exogenous IT load step modifications active at simulation instant `t_ep_s`."""

    pod_a_delta_kw: float = 0.0
    pod_b_delta_kw: float = 0.0
    zone_delta_kw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    pod_a_abs_kw: float | None = None
    pod_b_abs_kw: float | None = None
    hall_abs_kw: float | None = None


class M1DefectManager:
    """Manages M1 commissioning defects, timed scheduled events, and field technician mitigations."""

    def __init__(self) -> None:
        self._defects: list[M1DefectSpec] = []
        self._scheduled_events: list[M1ScheduledEvent] = []
        self._redline_defects: list[M1DefectSpec] = []
        self._triggered_event_indices: set[int] = set()
        self._initial_overrides: dict[str, Any] = {}

        # Field technician mitigations applied during the episode
        self._applied_mitigations: list[str] = []
        self._fuel_bypass_gen1: bool = False
        self._fuel_bypass_gen2: bool = False
        self._makeup_manual_bypass: bool = False
        self._cleaned_cdu_filters: set[int] = set()
        self._repaired_permissives: set[str] = set()
        self._repaired_autosync_gens: set[int] = set()
        self._repaired_droop_gens: set[int] = set()
        self._repaired_cdu_valves: set[int] = set()
        self._repaired_sensor_swaps: set[tuple[str, str]] = set()
        self._repaired_sensor_tags: set[str] = set()

        # Units tripped by scenario events (distinct from operator-induced trips)
        self._scenario_tripped_units: set[str] = set()

    def reset(self, scenario: M1ScenarioSpec) -> None:
        """Reset defect manager deterministically from `scenario`."""
        self._defects = [d.model_copy(deep=True) for d in scenario.defects]
        self._scheduled_events = sorted(
            [e.model_copy(deep=True) for e in scenario.scheduled_events],
            key=lambda e: e.t_s,
        )
        self._redline_defects = [
            d for d in self._defects if d.defect_class == M1DefectClass.STALE_PID_OR_SLD_REDLINE
        ]
        self._triggered_event_indices = set()
        self._initial_overrides = dict(scenario.initial_overrides)

        self._applied_mitigations = []
        self._fuel_bypass_gen1 = False
        self._fuel_bypass_gen2 = False
        self._makeup_manual_bypass = False
        self._cleaned_cdu_filters = set()
        self._repaired_permissives = set()
        self._repaired_autosync_gens = set()
        self._repaired_droop_gens = set()
        self._repaired_cdu_valves = set()
        self._repaired_sensor_swaps = set()
        self._repaired_sensor_tags = set()
        self._scenario_tripped_units = set()

    @property
    def redline_defects(self) -> list[M1DefectSpec]:
        return list(self._redline_defects)

    @property
    def defects(self) -> list[M1DefectSpec]:
        return list(self._defects)

    @property
    def applied_mitigations(self) -> list[str]:
        return list(self._applied_mitigations)

    def get_scenario_tripped_units(self) -> set[str]:
        return set(self._scenario_tripped_units)

    def apply_mitigation(self, action_key: str, params: dict[str, Any] | None = None) -> str:
        """Apply a physical field technician repair or manual bypass."""
        p = params or {}
        if action_key == "fuel_manual_bypass_gen1":
            self._fuel_bypass_gen1 = True
        elif action_key == "fuel_manual_bypass_gen2":
            self._fuel_bypass_gen2 = True
        elif action_key == "open_makeup_bypass":
            self._makeup_manual_bypass = True
        elif action_key == "clean_cdu_filter":
            idx = int(p.get("idx", 0))
            self._cleaned_cdu_filters.add(idx)
            action_key = f"clean_cdu{idx + 1}_filter"
        elif action_key == "repair_broken_permissive":
            bid = str(p.get("breaker_id", "")).upper()
            if bid:
                self._repaired_permissives.add(bid)
                action_key = f"repair_permissive_{bid}"
        elif action_key == "repair_autosync":
            gen_n = int(p.get("gen_n", 1))
            self._repaired_autosync_gens.add(gen_n)
            action_key = f"repair_autosync_gen{gen_n}"
        elif action_key == "tune_governor_droop":
            gen_n = int(p.get("gen_n", 1))
            self._repaired_droop_gens.add(gen_n)
            action_key = f"tune_droop_gen{gen_n}"
        elif action_key == "reverse_cdu_valve_polarity":
            idx = int(p.get("idx", 0))
            self._repaired_cdu_valves.add(idx)
            action_key = f"reverse_cdu{idx + 1}_valve_polarity"
        elif action_key == "rewire_swapped_sensors":
            tag_a = str(p.get("tag_a", ""))
            tag_b = str(p.get("tag_b", ""))
            if tag_a and tag_b:
                pair = (min(tag_a, tag_b), max(tag_a, tag_b))
                self._repaired_sensor_swaps.add(pair)
                action_key = f"rewire_{pair[0]}_{pair[1]}"
        elif action_key == "recalibrate_sensor":
            tag = str(p.get("tag", ""))
            if tag:
                self._repaired_sensor_tags.add(tag)
                action_key = f"recalibrate_{tag}"

        if action_key not in self._applied_mitigations:
            self._applied_mitigations.append(action_key)
        return action_key

    def evaluate(
        self,
        t_ep_s: float,
    ) -> tuple[ElectricalFaults, ThermalFaults, M1SensorDefects, M1LoadStepModifier, list[M1ScheduledEvent]]:
        """Evaluate all active defects and scheduled events at episode time `t_ep_s` (s).

        Returns:
            (electrical_faults, thermal_faults, sensor_defects, load_modifier, newly_triggered_events)
        """
        elec = ElectricalFaults()
        therm = ThermalFaults()
        sensor = M1SensorDefects()
        load_mod = M1LoadStepModifier()
        newly_triggered: list[M1ScheduledEvent] = []
        self._scenario_tripped_units.clear()

        # 0. Apply scenario initial_overrides affecting electrical fault modifiers (e.g. aged UPS strings)
        if "ups1_capacity_mult" in self._initial_overrides:
            elec.ups1_capacity_mult = float(self._initial_overrides["ups1_capacity_mult"])
        if "ups2_capacity_mult" in self._initial_overrides:
            elec.ups2_capacity_mult = float(self._initial_overrides["ups2_capacity_mult"])

        # 1. Apply static / commissioning defects
        for defect in self._defects:
            onset_s = float(defect.params.get("onset_s", 0.0))
            if defect.defect_class in _EPISODE_ONSET_DEFECTS:
                if t_ep_s < onset_s - 1e-6 and not defect.params.get("active_in_warmup", False):
                    continue
            elif "onset_s" in defect.params and t_ep_s < onset_s - 1e-6:
                continue

            self._apply_defect(defect, elec, therm, sensor)

        # 2. Apply timed scheduled events in chronological order
        for idx, ev in enumerate(self._scheduled_events):
            if t_ep_s < ev.t_s - 1e-6:
                continue
            if idx not in self._triggered_event_indices:
                self._triggered_event_indices.add(idx)
                newly_triggered.append(ev)
            self._apply_scheduled_event(ev, t_ep_s, elec, therm, sensor, load_mod)

        # 3. Apply field technician mitigations
        if self._fuel_bypass_gen1:
            elec.gen1_fuel_manual_bypass = True
        if self._fuel_bypass_gen2:
            elec.gen2_fuel_manual_bypass = True
        if self._makeup_manual_bypass:
            therm.makeup_manual_bypass = True
        for cdu_idx in self._cleaned_cdu_filters:
            therm.cdu_filter_fouling_mult = _set_tuple3(therm.cdu_filter_fouling_mult, cdu_idx, 1.0)
        if self._repaired_permissives:
            elec.broken_permissive_breakers = [
                b for b in elec.broken_permissive_breakers if b.upper() not in self._repaired_permissives
            ]
        if 1 in self._repaired_autosync_gens:
            elec.gen1_autosync_failed = False
        if 2 in self._repaired_autosync_gens:
            elec.gen2_autosync_failed = False
        if 1 in self._repaired_droop_gens:
            elec.gen1_droop_gain_mult = 1.0
        if 2 in self._repaired_droop_gens:
            elec.gen2_droop_gain_mult = 1.0
        for cdu_idx in self._repaired_cdu_valves:
            therm.cdu_valve_inverted = _set_tuple3(therm.cdu_valve_inverted, cdu_idx, False)
        if self._repaired_sensor_swaps:
            sensor.swaps = [
                pair
                for pair in sensor.swaps
                if (min(pair[0], pair[1]), max(pair[0], pair[1])) not in self._repaired_sensor_swaps
            ]
        for tag in self._repaired_sensor_tags:
            sensor.biases.pop(tag, None)
            sensor.freezes.pop(tag, None)

        return (elec, therm, sensor, load_mod, newly_triggered)

    def _apply_defect(
        self,
        defect: M1DefectSpec,
        elec: ElectricalFaults,
        therm: ThermalFaults,
        sensor: M1SensorDefects,
    ) -> None:
        dc = defect.defect_class
        p = defect.params
        cid = defect.component_id

        if dc == M1DefectClass.SWAPPED_TEMPERATURE_SENSORS:
            tag_a = p.get("tag_a")
            tag_b = p.get("tag_b")
            if (not tag_a or not tag_b) and isinstance(p.get("tags"), (list, tuple)) and len(p["tags"]) >= 2:
                tag_a, tag_b = p["tags"][0], p["tags"][1]
            if not tag_a or not tag_b:
                tag_a, tag_b = "TT_CDU1_SUP", "TT_CDU2_SUP"
            sensor.swaps.append((str(tag_a), str(tag_b)))

        elif dc == M1DefectClass.SENSOR_CALIBRATION_BIAS:
            tag = str(p.get("tag", cid))
            offset = float(p.get("offset", p.get("bias", 3.0)))
            sensor.biases[tag] = sensor.biases.get(tag, 0.0) + offset

        elif dc == M1DefectClass.FROZEN_TELEMETRY_POINT:
            tag = str(p.get("tag", cid))
            fval = p.get("value", p.get("frozen_value", None))
            sensor.freezes[tag] = float(fval) if fval is not None else None

        elif dc == M1DefectClass.INVERTED_CONTROL_VALVE:
            idx = _extract_index(p, cid, max_idx=2)
            therm.cdu_valve_inverted = _set_tuple3(therm.cdu_valve_inverted, idx, True)

        elif dc == M1DefectClass.BROKEN_BREAKER_PERMISSIVE:
            bid = str(p.get("breaker_id", cid)).upper()
            if bid and bid not in elec.broken_permissive_breakers:
                elec.broken_permissive_breakers.append(bid)

        elif dc == M1DefectClass.MISCONFIGURED_GOVERNOR_DROOP:
            mult = float(p.get("droop_gain_mult", p.get("gain_mult", 2.5)))
            for gen_n in _extract_gen_targets(p, cid):
                if gen_n == 1:
                    elec.gen1_droop_gain_mult = mult
                    if "freq_bias_hz" in p:
                        elec.gen1_freq_bias_hz = float(p["freq_bias_hz"])
                    if "volt_bias_pct" in p:
                        elec.gen1_volt_bias_pct = float(p["volt_bias_pct"])
                    if "phase_offset_deg" in p:
                        elec.gen1_phase_offset_deg = float(p["phase_offset_deg"])
                else:
                    elec.gen2_droop_gain_mult = mult
                    if "freq_bias_hz" in p:
                        elec.gen2_freq_bias_hz = float(p["freq_bias_hz"])
                    if "volt_bias_pct" in p:
                        elec.gen2_volt_bias_pct = float(p["volt_bias_pct"])
                    if "phase_offset_deg" in p:
                        elec.gen2_phase_offset_deg = float(p["phase_offset_deg"])

        elif dc == M1DefectClass.FAILED_AUTO_SYNC_RELAY:
            for gen_n in _extract_gen_targets(p, cid):
                if gen_n == 1:
                    elec.gen1_autosync_failed = True
                    if "freq_bias_hz" in p:
                        elec.gen1_freq_bias_hz = float(p["freq_bias_hz"])
                    if "volt_bias_pct" in p:
                        elec.gen1_volt_bias_pct = float(p["volt_bias_pct"])
                    if "phase_offset_deg" in p:
                        elec.gen1_phase_offset_deg = float(p["phase_offset_deg"])
                else:
                    elec.gen2_autosync_failed = True
                    if "freq_bias_hz" in p:
                        elec.gen2_freq_bias_hz = float(p["freq_bias_hz"])
                    if "volt_bias_pct" in p:
                        elec.gen2_volt_bias_pct = float(p["volt_bias_pct"])
                    if "phase_offset_deg" in p:
                        elec.gen2_phase_offset_deg = float(p["phase_offset_deg"])

        elif dc == M1DefectClass.BROKEN_CHILLER_KW_LIMIT:
            idx = _extract_index(p, cid, max_idx=2)
            therm.ch_kw_limit_broken = _set_tuple3(therm.ch_kw_limit_broken, idx, True)
            if "threshold_pct" in p and p["threshold_pct"] is not None:
                therm.ch_kw_limit_threshold_pct = _set_tuple3(
                    therm.ch_kw_limit_threshold_pct, idx, float(p["threshold_pct"])
                )

        elif dc == M1DefectClass.CDU_FILTER_HIGH_DP:
            idx = _extract_index(p, cid, max_idx=2)
            mult = float(p.get("fouling_mult", p.get("mult", 4.5)))
            therm.cdu_filter_fouling_mult = _set_tuple3(therm.cdu_filter_fouling_mult, idx, mult)

        elif dc == M1DefectClass.FUEL_TRANSFER_PUMP_FAILURE:
            for gen_n in _extract_gen_targets(p, cid):
                if gen_n == 1:
                    elec.gen1_fuel_transfer_failed = True
                else:
                    elec.gen2_fuel_transfer_failed = True

        elif dc == M1DefectClass.UPS_BATTERY_STRING_DEGRADED:
            cap = float(p.get("capacity_mult", 0.55))
            raw_u = str(p.get("unit_id", cid)).upper()
            if "BOTH" in raw_u or "ALL" in raw_u:
                elec.ups1_capacity_mult = cap
                elec.ups2_capacity_mult = cap
            elif "2" in raw_u:
                elec.ups2_capacity_mult = cap
            else:
                elec.ups1_capacity_mult = cap

        elif dc == M1DefectClass.TOWER_FAN_DRIVE_FAULT:
            idx = _extract_index(p, cid, max_idx=2)
            therm.ct_fan_tripped = _set_tuple3(therm.ct_fan_tripped, idx, True)
            self._scenario_tripped_units.add(f"CT-{idx + 1}")

        elif dc == M1DefectClass.MAKEUP_VALVE_STUCK_CLOSED:
            therm.makeup_failed_closed = True

        elif dc == M1DefectClass.CRAH_DAMPER_OR_VALVE_STUCK:
            idx = _extract_index(p, cid, max_idx=3)
            pos = float(p.get("stuck_pos", 0.25))
            therm.crah_valve_stuck_pos = _set_tuple4(therm.crah_valve_stuck_pos, idx, pos)

        elif dc == M1DefectClass.INVERTED_ATS_PRIORITY:
            if "MECH" in str(p.get("ats_id", cid)).upper():
                elec.ats_mech_auto_transfer_disabled = True
            else:
                elec.ats_it_auto_transfer_disabled = True

        elif dc == M1DefectClass.STALE_PID_OR_SLD_REDLINE:
            # Handled via docs + field technician redline/panel inspection
            pass

    def _apply_scheduled_event(
        self,
        ev: M1ScheduledEvent,
        t_ep_s: float,
        elec: ElectricalFaults,
        therm: ThermalFaults,
        sensor: M1SensorDefects,
        load_mod: M1LoadStepModifier,
    ) -> None:
        et = ev.event_type
        p = ev.params

        if et == "UTILITY_OUTAGE":
            hit_a, hit_b = _extract_feeder_targets(p)
            if hit_a:
                elec.util_a_failed = True
            if hit_b:
                elec.util_b_failed = True

        elif et == "UTILITY_RESTORE":
            hit_a, hit_b = _extract_feeder_targets(p)
            if hit_a:
                elec.util_a_failed = False
            if hit_b:
                elec.util_b_failed = False

        elif et == "CDU_TRIP":
            idx = _extract_index(p, str(p.get("unit_id", p.get("cdu_id", "CDU-1"))), max_idx=2)
            therm.cdu_tripped = _set_tuple3(therm.cdu_tripped, idx, True)
            self._scenario_tripped_units.add(f"CDU-{idx + 1}")

        elif et == "CDU_FILTER_FOULING":
            idx = _extract_index(p, str(p.get("unit_id", p.get("cdu_id", "CDU-1"))), max_idx=2)
            target_mult = float(p.get("fouling_mult", p.get("mult", 4.5)))
            ramp_s = float(p.get("ramp_s", 0.0))
            if ramp_s > 0.0:
                frac = min(1.0, max(0.0, (t_ep_s - ev.t_s) / ramp_s))
                eff_mult = 1.0 + frac * (target_mult - 1.0)
            else:
                eff_mult = target_mult
            curr = therm.cdu_filter_fouling_mult[idx]
            therm.cdu_filter_fouling_mult = _set_tuple3(
                therm.cdu_filter_fouling_mult, idx, max(curr, eff_mult)
            )

        elif et == "GEN_FUEL_TRANSFER_FAIL":
            for gen_n in _extract_gen_targets(p, str(p.get("unit_id", p.get("gen_id", "GEN-1")))):
                if gen_n == 1:
                    elec.gen1_fuel_transfer_failed = True
                else:
                    elec.gen2_fuel_transfer_failed = True

        elif et == "CHILLER_COND_FOULING":
            idx = _extract_index(p, str(p.get("unit_id", p.get("chiller_id", "CH-1"))), max_idx=2)
            target_c = float(p.get("fouling_c", p.get("delta_c", 5.0)))
            ramp_s = float(p.get("ramp_s", 0.0))
            if ramp_s > 0.0:
                frac = min(1.0, max(0.0, (t_ep_s - ev.t_s) / ramp_s))
                eff_c = frac * target_c
            else:
                eff_c = target_c
            curr = therm.ch_cond_fouling_c[idx]
            therm.ch_cond_fouling_c = _set_tuple3(therm.ch_cond_fouling_c, idx, max(curr, eff_c))

        elif et == "CHILLER_TRIP":
            idx = _extract_index(p, str(p.get("unit_id", p.get("chiller_id", "CH-1"))), max_idx=2)
            therm.ch_tripped = _set_tuple3(therm.ch_tripped, idx, True)
            self._scenario_tripped_units.add(f"CH-{idx + 1}")

        elif et == "TOWER_FAN_TRIP":
            idx = _extract_index(p, str(p.get("unit_id", p.get("tower_id", "CT-1"))), max_idx=2)
            therm.ct_fan_tripped = _set_tuple3(therm.ct_fan_tripped, idx, True)
            self._scenario_tripped_units.add(f"CT-{idx + 1}")

        elif et == "MAKEUP_VALVE_FAIL":
            therm.makeup_failed_closed = bool(p.get("failed_closed", True))

        elif et == "LOAD_STEP":
            duration_s = p.get("duration_s")
            if duration_s is not None and t_ep_s >= ev.t_s + float(duration_s):
                return
            if "pod_a_kw" in p:
                load_mod.pod_a_abs_kw = float(p["pod_a_kw"])
            if "pod_b_kw" in p:
                load_mod.pod_b_abs_kw = float(p["pod_b_kw"])
            if "hall_total_kw" in p:
                load_mod.hall_abs_kw = float(p["hall_total_kw"])
            load_mod.pod_a_delta_kw += float(p.get("pod_a_delta_kw", 0.0))
            load_mod.pod_b_delta_kw += float(p.get("pod_b_delta_kw", 0.0))
            hall_delta = float(p.get("hall_delta_kw", 0.0))
            if "delta_kw" in p:
                # Split generic delta_kw across pods (60%) and hall (40%)
                dkw = float(p["delta_kw"])
                load_mod.pod_a_delta_kw += 0.30 * dkw
                load_mod.pod_b_delta_kw += 0.30 * dkw
                hall_delta += 0.40 * dkw
            z_d = list(load_mod.zone_delta_kw)
            if hall_delta != 0.0:
                for zi in range(4):
                    z_d[zi] += hall_delta / 4.0
            if "zone_delta_kw" in p and isinstance(p["zone_delta_kw"], (list, tuple)):
                for zi in range(min(4, len(p["zone_delta_kw"]))):
                    z_d[zi] += float(p["zone_delta_kw"][zi])
            load_mod.zone_delta_kw = (z_d[0], z_d[1], z_d[2], z_d[3])

        elif et == "SENSOR_FREEZE":
            tag = str(p.get("tag", "TT_CWS"))
            fval = p.get("value", p.get("frozen_value", None))
            sensor.freezes[tag] = float(fval) if fval is not None else None


# ==============================================================================
# M1 Sensor & SCADA Layer
# ==============================================================================


def _default_noise_and_lag(tag_name: str, unit: str) -> tuple[float, float]:
    """Return realistic (noise_std, lag_s) for an M1 tag based on unit and tag prefix."""
    if tag_name in _EXACT_TAG_NAMES or tag_name.startswith(_EXACT_TAG_PREFIXES):
        return (0.0, 0.0)
    if unit in ("state", "bool", "mode", "USD", "USD/kWh", "L", "ratio"):
        return (0.0, 0.0)
    if unit == "C":
        return (0.08, 12.0)
    if unit == "kg/s":
        return (0.15, 6.0)
    if unit == "kPa":
        return (0.35, 5.0)
    if unit == "kW":
        return (0.8, 3.0)
    if unit == "V":
        return (0.25, 2.0)
    if unit == "Hz":
        return (0.005, 1.0)
    if unit == "deg":
        return (0.05, 0.0)
    if unit == "m":
        return (0.005, 5.0)
    if unit == "pct":
        return (0.10, 5.0)
    return (0.0, 0.0)


class M1SensorLayer:
    """Applies seeded Gaussian noise, first-order lag, swaps, biases, freezes, and tag masking."""

    def __init__(self) -> None:
        self._tag_meta: dict[str, dict[str, Any]] = load_m1_tags()["tags"]
        self._rng: np.random.Generator = np.random.Generator(np.random.PCG64(0))
        self._noise_scale: float = 1.0
        self._hidden_scada_tags: set[str] = set()
        self._filtered: dict[str, float] = {}
        self._frozen_latches: dict[str, float] = {}
        self._last_defects: M1SensorDefects = M1SensorDefects()

    def reset(
        self,
        seed: int,
        *,
        noise_scale: float = 1.0,
        hidden_scada_tags: list[str] | set[str] | None = None,
    ) -> None:
        self._rng = np.random.Generator(np.random.PCG64(int(seed)))
        self._noise_scale = max(0.0, float(noise_scale))
        self._hidden_scada_tags = set(hidden_scada_tags) if hidden_scada_tags else set()
        self._filtered = {}
        self._frozen_latches = {}
        self._last_defects = M1SensorDefects()

    def is_hidden(self, tag: str) -> bool:
        return tag in self._hidden_scada_tags

    def get_hidden_tags(self) -> set[str]:
        return set(self._hidden_scada_tags)

    def get_last_defects(self) -> M1SensorDefects:
        return self._last_defects

    def get_visible_scada(self, scada_tags: dict[str, float]) -> dict[str, float]:
        """Return SCADA readings with all `hidden_scada_tags` omitted."""
        if not self._hidden_scada_tags:
            return dict(scada_tags)
        return {k: v for k, v in scada_tags.items() if k not in self._hidden_scada_tags}

    def observe(
        self,
        dt_s: float,
        true_tags: dict[str, float],
        defects: M1SensorDefects | None = None,
    ) -> dict[str, float]:
        """Transform ground-truth plant tags into noisy, lagged, defect-injected SCADA tags."""
        active = defects if defects is not None else M1SensorDefects()
        self._last_defects = active

        # Release stale frozen latches
        for stale in list(self._frozen_latches.keys()):
            if stale not in active.freezes:
                del self._frozen_latches[stale]

        # 1. Apply physical wiring swaps before filtering/noise
        routed: dict[str, float] = dict(true_tags)
        for tag_a, tag_b in active.swaps:
            if tag_a in true_tags and tag_b in true_tags:
                routed[tag_a] = true_tags[tag_b]
                routed[tag_b] = true_tags[tag_a]

        observed: dict[str, float] = {}
        for tag_name in sorted(routed.keys()):
            true_val = float(routed[tag_name])
            meta = self._tag_meta.get(tag_name)
            unit = str(meta["unit"]) if meta is not None else ""
            noise_std, lag_s = _default_noise_and_lag(tag_name, unit)
            eff_noise_std = noise_std * self._noise_scale

            # Preserve exact zeros on de-energized electrical / offline zero-flow tags
            is_zero_exact = (
                unit in ("V", "Hz", "kW", "kg/s") and abs(true_val) < 1e-6
            )

            if (eff_noise_std == 0.0 and lag_s == 0.0) or is_zero_exact:
                filtered = true_val
                self._filtered[tag_name] = filtered
                noisy = true_val
            else:
                if tag_name not in self._filtered or lag_s <= 0.0 or dt_s <= 0.0:
                    filtered = true_val
                else:
                    alpha = 1.0 - math.exp(-dt_s / lag_s)
                    prev = self._filtered[tag_name]
                    filtered = prev + alpha * (true_val - prev)
                self._filtered[tag_name] = filtered

                noise = (
                    float(self._rng.normal(0.0, eff_noise_std))
                    if eff_noise_std > 0.0
                    else 0.0
                )
                noisy = filtered + noise

            # Apply calibration bias
            if tag_name in active.biases:
                val = noisy + float(active.biases[tag_name])
            else:
                val = noisy

            # Apply frozen telemetry override
            if tag_name in active.freezes:
                explicit = active.freezes[tag_name]
                if explicit is not None:
                    val = float(explicit)
                else:
                    if tag_name not in self._frozen_latches:
                        self._frozen_latches[tag_name] = filtered
                    val = self._frozen_latches[tag_name]

            # Guard physical non-negativity for non-signed quantities
            if unit in ("V", "Hz", "kPa", "m", "L", "USD", "USD/kWh", "ratio"):
                if not tag_name.startswith(("SP_", "SYNC_")):
                    val = max(0.0, val)
            elif unit == "pct" and tag_name.startswith(("SOC_", "RH_", "POS_", "LT_")):
                val = max(0.0, min(100.0, val))

            observed[tag_name] = val

        return observed
