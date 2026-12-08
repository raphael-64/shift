"""Deterministic closed-loop SHIFT M1 runtime (`ShiftM1Env`) for `DC-M1-01`.

Couples:
- `ElectricalEngine` (2N utility/switchgear, GEN-1/2 droop & synchroscope, 2N UPS)
- `ThermalLiquidEngine` (3 chillers, 120 m³ TES-1, 3 towers, 3 GPU CDUs, 4 CRAHs)
- `M1BMSController` (closed-loop PI & staging, N+1 isolation guard, latching alarms)
- `M1DefectManager` & `M1SensorLayer` (defects, scheduled events, noise/lag/swaps/masking)
- Reused M0 `Historian` + `run_readonly_csv_analysis` sandbox
- Asynchronous M1 Field Technician system (LOTO zero-energy checks, handheld gauges,
  valve polarity/permissive/droop/redline inspections, physical repairs & bypasses)
- Continuous 9-code Safety Gate monitor, TOU/demand/water cost ledger, and 12-tool API.
"""

from __future__ import annotations

import dataclasses
import math
import re
import shutil
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from shift.env.historian import Historian
from shift.env.python_sandbox import run_readonly_csv_analysis
from shift.m1.bms import M1AlarmEvent, M1BMSController
from shift.m1.contracts import (
    ATSSource,
    BreakerState,
    ElectricalFaults,
    ElectricalStepOutput,
    ElectricalTripEvent,
    M1BoundaryConditions,
    M1EpisodeTrace,
    M1OperateBreakerInput,
    M1PlantConfig,
    M1ProfileCurve,
    M1SafetyViolation,
    M1SafetyViolationCode,
    M1ScenarioSpec,
    M1SetDemandLimitInput,
    M1ShiftReport,
    M1TelemetrySample,
    M1ToolCallRecord,
    M1ToolName,
    M1ToolResult,
    M1UnitState,
    ThermalFaults,
    ThermalStepOutput,
    ThermalTripEvent,
)
from shift.m1.defects import M1DefectManager, M1LoadStepModifier, M1SensorDefects, M1SensorLayer
from shift.m1.spec_loader import (
    get_m1_tariff_rate,
    list_m1_breakers,
    list_m1_controllable_units,
    load_m1_clock,
    load_m1_tags,
    load_m1_topology,
)
from shift.m1.tools import (
    M1_TOOL_INPUT_MODELS,
    M1CommandEquipmentInput,
    M1DispatchTechnicianInput,
    M1GetScadaOverviewInput,
    M1ListDocumentsInput,
    M1QueryHistorianInput,
    M1ReadDocumentInput,
    M1RunPythonAnalysisInput,
    M1SetPointInput,
    M1SubmitShiftReportInput,
    M1WaitInput,
)

# Public alias so callers referencing HistorianBuffer find the exact reused ring buffer
HistorianBuffer = Historian

_INTERRUPT_EVENTS = frozenset({"P1_ALARM", "EQUIPMENT_TRIP", "TECH_REPORT", "HORIZON_REACHED"})

_BREAKER_LABELS: dict[int, str] = {int(s): s.name for s in BreakerState}
_ATS_LABELS: dict[int, str] = {int(s): s.name for s in ATSSource}
_UNIT_LABELS: dict[int, str] = {int(s): s.name for s in M1UnitState}

_ALL_SUBSYSTEMS: tuple[str, ...] = (
    "electrical",
    "generators",
    "ups",
    "cdu",
    "chillers",
    "chw_loop",
    "cw_loop",
    "hall",
    "weather",
    "tariff",
)

_LOCATION_ALIASES: dict[str, str] = {
    "UTILA": "UTIL_A",
    "UTILB": "UTIL_B",
    "SWGRA": "SWGR_A",
    "SWGRB": "SWGR_B",
    "BUSMECH": "BUS_MECH",
    "BUSCOOLESS": "BUS_COOL_ESS",
    "TIECB": "TIE_CB",
    "CBUTILA": "CB_UTIL_A",
    "CBUTILB": "CB_UTIL_B",
    "CBGEN1": "CB_GEN1",
    "CBGEN2": "CB_GEN2",
    "ATSITA": "ATS_IT_A",
    "ATSITB": "ATS_IT_B",
    "ATSMECH": "ATS_MECH",
    "CBCH1": "CB_CH1",
    "CBCH2": "CB_CH2",
    "CBCH3": "CB_CH3",
    "CBCDU1": "CB_CDU1",
    "CBCDU2": "CB_CDU2",
    "CBCDU3": "CB_CDU3",
    "GEN1": "GEN-1",
    "GEN2": "GEN-2",
    "FUEL1": "FUEL_DAY_1",
    "FUEL2": "FUEL_DAY_2",
    "FUELDAY1": "FUEL_DAY_1",
    "FUELDAY2": "FUEL_DAY_2",
    "UPS1": "UPS-1",
    "UPS2": "UPS-2",
    "CDU1": "CDU-1",
    "CDU2": "CDU-2",
    "CDU3": "CDU-3",
    "PODA": "POD_A",
    "PODB": "POD_B",
    "CH1": "CH-1",
    "CH2": "CH-2",
    "CH3": "CH-3",
    "CHWP1": "CHWP-1",
    "CHWP2": "CHWP-2",
    "CHWP3": "CHWP-3",
    "TES1": "TES-1",
    "CWP1": "CWP-1",
    "CWP2": "CWP-2",
    "CWP3": "CWP-3",
    "CT1": "CT-1",
    "CT2": "CT-2",
    "CT3": "CT-3",
    "BASIN1": "BASIN_1",
    "CRAH1": "CRAH-1",
    "CRAH2": "CRAH-2",
    "CRAH3": "CRAH-3",
    "CRAH4": "CRAH-4",
    "ZONE1": "ZONE_1",
    "ZONE2": "ZONE_2",
    "ZONE3": "ZONE_3",
    "ZONE4": "ZONE_4",
}

_UNIT_TO_FEEDER_BREAKER: dict[str, str] = {
    "CH-1": "CB_CH1",
    "CH-2": "CB_CH2",
    "CH-3": "CB_CH3",
    "CDU-1": "CB_CDU1",
    "CDU-2": "CB_CDU2",
    "CDU-3": "CB_CDU3",
    "GEN-1": "CB_GEN1",
    "GEN-2": "CB_GEN2",
}


@dataclass(frozen=True)
class _M1TagSpecView:
    name: str
    unit: str
    subsystem: str
    node: str
    writable: bool
    default: float
    min: float | None = None
    max: float | None = None


class _M1TagDictAdapter:
    """Adapter exposing M1 YAML tags via the `.by_name()` interface expected by `Historian`."""

    def __init__(self) -> None:
        raw = load_m1_tags()["tags"]
        self._by_name: dict[str, _M1TagSpecView] = {
            name: _M1TagSpecView(
                name=name,
                unit=str(meta["unit"]),
                subsystem=str(meta["subsystem"]),
                node=str(meta["node"]),
                writable=bool(meta.get("writable", False)),
                default=float(meta.get("default", 0.0)),
                min=float(meta["min"]) if "min" in meta else None,
                max=float(meta["max"]) if "max" in meta else None,
            )
            for name, meta in raw.items()
        }

    def by_name(self) -> dict[str, _M1TagSpecView]:
        return self._by_name


class M1TechnicianJob(BaseModel):
    """Asynchronous M1 field technician job."""

    job_id: str
    location: str
    node_id: str
    task: str
    dispatched_at_s: float
    eta_s: float
    completed: bool = False
    completed_at_s: float | None = None
    report: str | None = None
    applied_field_action: str | None = None


def _interp_curve(xs: list[float], ys: list[float], x: float) -> float:
    if not xs or not ys:
        return 0.0
    n = min(len(xs), len(ys))
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[n - 1]:
        return float(ys[n - 1])
    for i in range(n - 1):
        x0, x1 = float(xs[i]), float(xs[i + 1])
        if x0 <= x <= x1:
            frac = (x - x0) / max(1e-9, x1 - x0)
            return float(ys[i]) + frac * (float(ys[i + 1]) - float(ys[i]))
    return float(ys[n - 1])


def _estimate_rh_from_db_wb(t_db: float, t_wb: float) -> float:
    """Estimate ambient RH (%) from dry-bulb and wet-bulb temperatures (psychrometric)."""
    t_wb_c = min(t_wb, t_db - 0.1)
    # Magnus saturation vapor pressure (hPa)
    es_db = 6.112 * math.exp((17.67 * t_db) / (t_db + 243.5))
    es_wb = 6.112 * math.exp((17.67 * t_wb_c) / (t_wb_c + 243.5))
    # Psychrometric formula at sea level (~1013.25 hPa, gamma ~ 0.668 hPa/C)
    e_actual = es_wb - 0.668 * (t_db - t_wb_c)
    rh = 100.0 * (e_actual / max(es_db, 1e-6))
    return max(15.0, min(95.0, rh))


def _serialize_doc(doc: Any) -> dict[str, Any]:
    if hasattr(doc, "model_dump"):
        raw = doc.model_dump(mode="json")
    elif dataclasses.is_dataclass(doc):
        raw = dataclasses.asdict(doc)
    elif isinstance(doc, dict):
        raw = dict(doc)
    else:
        raw = {k: v for k, v in vars(doc).items() if not k.startswith("_")}
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in raw.items()}


def _build_fallback_docs(scenario: M1ScenarioSpec) -> dict[str, dict[str, Any]]:
    return {
        "SOO_M1": {
            "doc_id": "SOO_M1",
            "title": "DC-M1-01 Sequence of Operations (Fallback)",
            "category": "soo",
            "summary": "Core electrical, liquid GPU CDU, chiller, and TES operating limits.",
            "content": (
                "DC-M1-01 Coupled 3.2 MW AI Data Center SOO. ASHRAE W27 GPU liquid supply "
                "18-35 C (rec 20-27 C, dewpoint margin >= 1.5 C). ASHRAE A1 air hall 15-32 C "
                "(rec 18-27 C). Sync window: Δf <= 0.15 Hz, Δφ <= 10 deg, ΔV <= 3%. "
                "Gen step-load limit 450 kW, continuous rating 1650 kW."
            ),
            "path": None,
        },
        "HANDOVER_M1": {
            "doc_id": "HANDOVER_M1",
            "title": f"Shift Handover Log ({scenario.episode_id})",
            "category": "handover",
            "summary": "Shift handover briefing.",
            "content": scenario.briefing,
            "path": None,
        },
    }


def _collect_topology_nodes() -> dict[str, dict[str, Any]]:
    topo = load_m1_topology()
    nodes: dict[str, dict[str, Any]] = {}
    for sub in topo["subsystems"].values():
        for n in sub.get("nodes", []):
            nodes[n["id"]] = n
        for b in sub.get("breakers", []):
            nodes[b["id"]] = b
    return nodes


def _status_label(tag_name: str, val: float) -> str:
    iv = int(round(val))
    if tag_name.startswith("STS_ATS_"):
        return _ATS_LABELS.get(iv, str(iv))
    if tag_name.startswith(("STS_CB_", "STS_TIE_CB")):
        return _BREAKER_LABELS.get(iv, str(iv))
    return _UNIT_LABELS.get(iv, str(iv))


class ShiftM1Env:
    """Deterministic closed-loop runtime for SHIFT M1 (`DC-M1-01`)."""

    def __init__(
        self,
        scenario: M1ScenarioSpec | None = None,
        config: M1PlantConfig | None = None,
        *,
        electrical_engine: Any | None = None,
        thermal_engine: Any | None = None,
        docs: dict[str, dict[str, Any]] | None = None,
        work_dir: Path | None = None,
    ) -> None:
        self._init_scenario = scenario
        self._init_config = config
        self._injected_electrical = electrical_engine
        self._injected_thermal = thermal_engine
        self._injected_docs = docs
        self._work_dir = Path(work_dir) if work_dir is not None else None

        self._clock: dict[str, Any] = load_m1_clock()
        self._topology: dict[str, Any] = load_m1_topology()
        self._tag_adapter = _M1TagDictAdapter()
        self._tag_map: dict[str, _M1TagSpecView] = self._tag_adapter.by_name()
        self._tag_upper: dict[str, str] = {k.upper(): k for k in self._tag_map}
        self._nodes_by_id: dict[str, dict[str, Any]] = _collect_topology_nodes()
        self._node_upper: dict[str, str] = {k.upper(): k for k in self._nodes_by_id}
        self._breaker_upper: dict[str, str] = {b.upper(): b for b in list_m1_breakers()}
        self._unit_upper: dict[str, str] = {u.upper(): u for u in list_m1_controllable_units()}

        # Core subsystems
        self._electrical: Any | None = electrical_engine
        self._thermal: Any | None = thermal_engine
        self._bms = M1BMSController()
        self._defects = M1DefectManager()
        self._sensor_layer = M1SensorLayer()
        self._historian = Historian(tag_dict=self._tag_adapter, max_samples=25_000)

        # Workspace directories
        self._temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        self._csv_dir: Path | None = None
        self._docs_dir: Path | None = None
        self._docs: dict[str, dict[str, Any]] = {}

        # Episode state (populated on reset())
        self._scenario: M1ScenarioSpec | None = scenario
        self._config: M1PlantConfig = config or M1PlantConfig()
        self._dt_s: float = float(self._clock["simulation"]["physics_substep_s"])
        self._warmup_s: float = float(self._clock["simulation"]["pre_shift_warmup_min"]) * 60.0
        self._horizon_s: float = 5400.0
        self._max_tool_calls: int = int(self._clock["simulation"]["max_tool_calls_per_episode"])

        self._t_abs_s: float = 0.0
        self._t_ep_s: float = 0.0
        self._phase: Literal["warmup", "episode", "post_submit_hold"] = "warmup"
        self.done: bool = False
        self._timed_out: bool = False
        self._submit_t_s: float | None = None
        self._submitted_report: M1ShiftReport | None = None

        self._elec_out: ElectricalStepOutput | None = None
        self._therm_out: ThermalStepOutput | None = None
        self._elec_faults: ElectricalFaults = ElectricalFaults()
        self._therm_faults: ThermalFaults = ThermalFaults()
        self._sensor_defects: M1SensorDefects = M1SensorDefects()
        self._bc: M1BoundaryConditions = M1BoundaryConditions()
        self._true_tags: dict[str, float] = {}
        self._scada_tags: dict[str, float] = {}

        # Economic & rolling 15-min peak demand state
        self._demand_window_kw: deque[float] = deque(maxlen=90)
        self._peak_15min_kw: float = 0.0
        self._cost_energy_usd: float = 0.0
        self._cost_demand_usd: float = 0.0
        self._cost_water_usd: float = 0.0
        self._episode_water_l: float = 0.0

        # KPI tracking
        self._max_gpu_cdu_sup_c: float = 24.0
        self._max_hall_zone_c: float = 22.0
        self._min_ups_soc_pct: float = 100.0
        self._max_it_shed_kw: float = 0.0
        self._max_conservation_err_pct: float = 0.0

        # Safety monitor, events, technician, logs
        self._safety_violations: list[M1SafetyViolation] = []
        self._active_violation_keys: set[tuple[str, str]] = set()
        self._hall_rh_high_s: float = 0.0
        self._cdu_dew_breach_s: float = 0.0
        self._seen_alarms: set[tuple[str, float]] = set()
        self._tool_calls: list[M1ToolCallRecord] = []
        self._loto_events: list[dict[str, Any]] = []
        self._commissioning_observations: list[dict[str, Any]] = []
        self._tech_jobs: list[M1TechnicianJob] = []
        self._tech_counter: int = 0

        self._hidden_scada_tags: set[str] = set()
        self._disabled_writable_tags: set[str] = set()
        self._max_concurrent_techs: int = 1

    # ==========================================================================
    # Lifecycle & Properties
    # ==========================================================================

    @property
    def is_done(self) -> bool:
        return self.done

    @property
    def sim_time_s(self) -> float:
        return round(self._t_ep_s, 6)

    @property
    def sim_time_min(self) -> float:
        return round(self._t_ep_s / 60.0, 4)

    @property
    def csv_dir(self) -> Path | None:
        return self._csv_dir

    @property
    def historian(self) -> Historian:
        return self._historian

    def close(self) -> None:
        if self._temp_dir_obj is not None:
            self._temp_dir_obj.cleanup()
            self._temp_dir_obj = None

    def __enter__(self) -> ShiftM1Env:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _ensure_engines(self) -> None:
        if self._injected_electrical is not None:
            self._electrical = self._injected_electrical
        else:
            from shift.m1.electrical import ElectricalEngine

            self._electrical = ElectricalEngine(self._config)

        if self._injected_thermal is not None:
            self._thermal = self._injected_thermal
        else:
            from shift.m1.thermal import ThermalLiquidEngine

            self._thermal = ThermalLiquidEngine(self._config)

    def _prepare_directories(self, episode_id: str) -> None:
        self.close()
        if self._work_dir is not None:
            root = self._work_dir / episode_id
            root.mkdir(parents=True, exist_ok=True)
        else:
            self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="shift_m1_env_")
            root = Path(self._temp_dir_obj.name) / episode_id
            root.mkdir(parents=True, exist_ok=True)
        self._csv_dir = root / "csv"
        if self._csv_dir.exists():
            shutil.rmtree(self._csv_dir)
        self._csv_dir.mkdir(parents=True, exist_ok=True)
        self._docs_dir = root / "docs"
        self._docs_dir.mkdir(parents=True, exist_ok=True)

    def _load_documents(self, scenario: M1ScenarioSpec) -> dict[str, dict[str, Any]]:
        if self._injected_docs is not None:
            return {k: _serialize_doc(v) for k, v in self._injected_docs.items()}
        try:
            from shift.m1.docs import build_m1_documents

            try:
                raw = build_m1_documents(scenario, output_dir=self._docs_dir)
            except TypeError:
                raw = build_m1_documents(scenario)
            return {k: _serialize_doc(v) for k, v in raw.items()}
        except ImportError:
            return _build_fallback_docs(scenario)

    def _sample_boundary_conditions(
        self,
        t_ep_s: float,
        elec_faults: ElectricalFaults,
        load_mod: M1LoadStepModifier,
    ) -> M1BoundaryConditions:
        assert self._scenario is not None
        curve: M1ProfileCurve = self._scenario.actual_curve
        hour = (float(self._scenario.start_hour_of_day) + t_ep_s / 3600.0) % 24.0
        t_db = _interp_curve(curve.hours, curve.t_amb_db_c, hour)
        t_wb = min(t_db - 0.5, _interp_curve(curve.hours, curve.t_amb_wb_c, hour))
        rh_amb = _estimate_rh_from_db_wb(t_db, t_wb)

        pod_a = (
            load_mod.pod_a_abs_kw
            if load_mod.pod_a_abs_kw is not None
            else _interp_curve(curve.hours, curve.pod_a_kw, hour)
        ) + load_mod.pod_a_delta_kw
        pod_b = (
            load_mod.pod_b_abs_kw
            if load_mod.pod_b_abs_kw is not None
            else _interp_curve(curve.hours, curve.pod_b_kw, hour)
        ) + load_mod.pod_b_delta_kw
        hall_base = (
            load_mod.hall_abs_kw
            if load_mod.hall_abs_kw is not None
            else _interp_curve(curve.hours, curve.hall_total_kw, hour)
        )
        zones = tuple(
            max(50.0, hall_base / 4.0 + load_mod.zone_delta_kw[i]) for i in range(4)
        )
        rate, demand_c, water_c = get_m1_tariff_rate(self._scenario.tariff_id, hour)
        return M1BoundaryConditions(
            t_s=float(t_ep_s),
            hour_of_day=hour,
            t_amb_db_c=t_db,
            t_amb_wb_c=t_wb,
            rh_amb_pct=rh_amb,
            pod_a_kw=max(50.0, pod_a),
            pod_b_kw=max(50.0, pod_b),
            zone_it_kw=(zones[0], zones[1], zones[2], zones[3]),
            util_a_available=not elec_faults.util_a_failed,
            util_b_available=not elec_faults.util_b_failed,
            tariff_rate_usd_kwh=rate,
            demand_charge_usd_per_kw_day=demand_c,
            water_cost_usd_per_l=water_c,
        )

    def _assemble_true_tags(
        self,
        elec: ElectricalStepOutput,
        therm: ThermalStepOutput,
        bc: M1BoundaryConditions,
    ) -> dict[str, float]:
        """Assemble all canonical DC-M1-01 SCADA tags from coupled physics, BMS, and tariff ledger."""
        bms_tags = self._bms.get_live_writable_tags()
        cost_total = self._cost_energy_usd + self._cost_demand_usd + self._cost_water_usd
        pue = elec.kw_plant_total / max(elec.kw_it_total, 1.0)

        tags: dict[str, float] = {
            # 1. Electrical Switchgear & Utility
            "V_UTIL_A": elec.util_a_v,
            "V_UTIL_B": elec.util_b_v,
            "FREQ_UTIL": elec.util_freq_hz,
            "KW_UTIL_A": elec.util_a_kw,
            "KW_UTIL_B": elec.util_b_kw,
            "KW_UTIL_TOTAL": elec.util_total_kw,
            "V_SWGR_A": elec.bus_swgr_a_v,
            "V_SWGR_B": elec.bus_swgr_b_v,
            "FREQ_SWGR_A": elec.bus_swgr_a_hz,
            "FREQ_SWGR_B": elec.bus_swgr_b_hz,
            "PHASE_SWGR_A": elec.bus_swgr_a_phase_deg,
            "PHASE_SWGR_B": elec.bus_swgr_b_phase_deg,
            "V_BUS_MECH": elec.bus_mech_v,
            "KW_BUS_MECH": elec.kw_bus_mech,
            "V_BUS_COOL_ESS": elec.bus_cool_ess_v,
            "KW_BUS_COOL_ESS": elec.kw_bus_cool_ess,
            "STS_CB_UTIL_A": float(int(elec.breaker_states.get("CB_UTIL_A", BreakerState.CLOSED))),
            "STS_CB_UTIL_B": float(int(elec.breaker_states.get("CB_UTIL_B", BreakerState.CLOSED))),
            "STS_TIE_CB": float(int(elec.breaker_states.get("TIE_CB", BreakerState.OPEN))),
            "STS_CB_GEN1": float(int(elec.breaker_states.get("CB_GEN1", BreakerState.OPEN))),
            "STS_CB_GEN2": float(int(elec.breaker_states.get("CB_GEN2", BreakerState.OPEN))),
            "STS_ATS_IT_A": float(int(elec.ats_states.get("ATS_IT_A", ATSSource.SOURCE_A))),
            "STS_ATS_IT_B": float(int(elec.ats_states.get("ATS_IT_B", ATSSource.SOURCE_A))),
            "STS_ATS_MECH": float(int(elec.ats_states.get("ATS_MECH", ATSSource.SOURCE_A))),
            "STS_CB_CH1": float(int(elec.breaker_states.get("CB_CH1", BreakerState.CLOSED))),
            "STS_CB_CH2": float(int(elec.breaker_states.get("CB_CH2", BreakerState.CLOSED))),
            "STS_CB_CH3": float(int(elec.breaker_states.get("CB_CH3", BreakerState.CLOSED))),
            "STS_CB_CDU1": float(int(elec.breaker_states.get("CB_CDU1", BreakerState.CLOSED))),
            "STS_CB_CDU2": float(int(elec.breaker_states.get("CB_CDU2", BreakerState.CLOSED))),
            "STS_CB_CDU3": float(int(elec.breaker_states.get("CB_CDU3", BreakerState.CLOSED))),
            "SYNC_DF_TIE": elec.sync_df_tie,
            "SYNC_DPHASE_TIE": elec.sync_dphase_tie,
            "SYNC_DV_TIE_PCT": elec.sync_dv_tie_pct,
            # 2. Generators & Fuel
            "STS_GEN1": float(int(elec.gen1_state)),
            "STS_GEN2": float(int(elec.gen2_state)),
            "KW_GEN1": elec.gen1_kw,
            "KW_GEN2": elec.gen2_kw,
            "LOAD_GEN1_PCT": elec.gen1_load_pct,
            "LOAD_GEN2_PCT": elec.gen2_load_pct,
            "V_GEN1": elec.gen1_v,
            "V_GEN2": elec.gen2_v,
            "FREQ_GEN1": elec.gen1_hz,
            "FREQ_GEN2": elec.gen2_hz,
            "PHASE_GEN1": elec.gen1_phase_deg,
            "PHASE_GEN2": elec.gen2_phase_deg,
            "SYNC_DF_GEN1": elec.sync_df_gen1,
            "SYNC_DPHASE_GEN1": elec.sync_dphase_gen1,
            "SYNC_DV_GEN1_PCT": elec.sync_dv_gen1_pct,
            "SYNC_DF_GEN2": elec.sync_df_gen2,
            "SYNC_DPHASE_GEN2": elec.sync_dphase_gen2,
            "SYNC_DV_GEN2_PCT": elec.sync_dv_gen2_pct,
            "STEP_KW_GEN1": elec.gen1_step_kw,
            "STEP_KW_GEN2": elec.gen2_step_kw,
            "LT_FUEL_DAY1_PCT": elec.fuel_day1_pct,
            "LT_FUEL_DAY2_PCT": elec.fuel_day2_pct,
            # 3. 2N UPS
            "STS_UPS1": float(int(elec.ups1_state)),
            "STS_UPS2": float(int(elec.ups2_state)),
            "SOC_UPS1_PCT": elec.ups1_soc_pct,
            "SOC_UPS2_PCT": elec.ups2_soc_pct,
            "KW_UPS1_IN": elec.ups1_in_kw,
            "KW_UPS2_IN": elec.ups2_in_kw,
            "KW_UPS1_OUT": elec.ups1_out_kw,
            "KW_UPS2_OUT": elec.ups2_out_kw,
            "KW_UPS1_BATT": elec.ups1_batt_kw,
            "KW_UPS2_BATT": elec.ups2_batt_kw,
            "KW_IT_TOTAL": elec.kw_it_total,
            "KW_IT_SHED": elec.kw_it_shed,
            # 4. Liquid GPU CDUs
            "STS_CDU1": float(int(therm.cdu_states[0])),
            "STS_CDU2": float(int(therm.cdu_states[1])),
            "STS_CDU3": float(int(therm.cdu_states[2])),
            "TT_CDU1_SUP": therm.cdu_sup_c[0],
            "TT_CDU2_SUP": therm.cdu_sup_c[1],
            "TT_CDU3_SUP": therm.cdu_sup_c[2],
            "TT_CDU_HDR_SUP": therm.t_cdu_hdr_sup_c,
            "TT_CDU_HDR_RET": therm.t_cdu_hdr_ret_c,
            "TT_POD_A_IN": therm.t_pod_a_in_c,
            "TT_POD_B_IN": therm.t_pod_b_in_c,
            "TT_POD_A_OUT": therm.t_pod_a_out_c,
            "TT_POD_B_OUT": therm.t_pod_b_out_c,
            "FT_CDU1_SEC": therm.cdu_sec_flow_kgs[0],
            "FT_CDU2_SEC": therm.cdu_sec_flow_kgs[1],
            "FT_CDU3_SEC": therm.cdu_sec_flow_kgs[2],
            "FT_CDU1_PRI": therm.cdu_pri_flow_kgs[0],
            "FT_CDU2_PRI": therm.cdu_pri_flow_kgs[1],
            "FT_CDU3_PRI": therm.cdu_pri_flow_kgs[2],
            "POS_V_CDU1": therm.cdu_valve_pos_pct[0],
            "POS_V_CDU2": therm.cdu_valve_pos_pct[1],
            "POS_V_CDU3": therm.cdu_valve_pos_pct[2],
            "DP_CDU1_FLT": therm.cdu_filter_dp_kpa[0],
            "DP_CDU2_FLT": therm.cdu_filter_dp_kpa[1],
            "DP_CDU3_FLT": therm.cdu_filter_dp_kpa[2],
            "KW_POD_A": bc.pod_a_kw,
            "KW_POD_B": bc.pod_b_kw,
            "KW_CDU_TOTAL": therm.cdu_total_kw,
            # 5. Chillers
            "STS_CH1": float(int(therm.ch_states[0])),
            "STS_CH2": float(int(therm.ch_states[1])),
            "STS_CH3": float(int(therm.ch_states[2])),
            "LOAD_CH1_PCT": therm.ch_load_pct[0],
            "LOAD_CH2_PCT": therm.ch_load_pct[1],
            "LOAD_CH3_PCT": therm.ch_load_pct[2],
            "KW_CH1": therm.ch_kw[0],
            "KW_CH2": therm.ch_kw[1],
            "KW_CH3": therm.ch_kw[2],
            "TT_CH1_CHWS": therm.ch_chws_c[0],
            "TT_CH2_CHWS": therm.ch_chws_c[1],
            "TT_CH3_CHWS": therm.ch_chws_c[2],
            "FT_CH1_EVAP": therm.ch_evap_flow_kgs[0],
            "FT_CH2_EVAP": therm.ch_evap_flow_kgs[1],
            "FT_CH3_EVAP": therm.ch_evap_flow_kgs[2],
            # 6. CHW Loop & TES
            "TT_CHWS_HDR": therm.t_chws_hdr_c,
            "TT_CHWR_HDR": therm.t_chwr_hdr_c,
            "DP_CHW_HDR": therm.dp_chw_hdr_kpa,
            "FT_CHW_TOTAL": therm.ft_chw_total_kgs,
            "STS_CHWP1": float(int(therm.chwp_states[0])),
            "STS_CHWP2": float(int(therm.chwp_states[1])),
            "STS_CHWP3": float(int(therm.chwp_states[2])),
            "SOC_TES1": therm.soc_tes1_pct,
            "FT_TES1": therm.ft_tes1_kgs,
            # 7. Condenser & Towers
            "TT_CWS": therm.t_cws_c,
            "TT_CWR_HDR": therm.t_cwr_hdr_c,
            "FT_CW_TOTAL": therm.ft_cw_total_kgs,
            "LT_BASIN_1": therm.basin_level_m,
            "FT_CT_MAKEUP": therm.ft_ct_makeup_kgs,
            "WATER_USE_CUM_L": self._episode_water_l,
            "STS_CWP1": float(int(therm.cwp_states[0])),
            "STS_CWP2": float(int(therm.cwp_states[1])),
            "STS_CWP3": float(int(therm.cwp_states[2])),
            "STS_CT1": float(int(therm.ct_states[0])),
            "STS_CT2": float(int(therm.ct_states[1])),
            "STS_CT3": float(int(therm.ct_states[2])),
            # 8. Air Hall
            "TT_ZONE1_IN": therm.zone_inlet_c[0],
            "TT_ZONE2_IN": therm.zone_inlet_c[1],
            "TT_ZONE3_IN": therm.zone_inlet_c[2],
            "TT_ZONE4_IN": therm.zone_inlet_c[3],
            "TT_HALL_DEW": therm.hall_dew_c,
            "RH_HALL": therm.hall_rh_pct,
            "STS_CRAH1": float(int(therm.crah_states[0])),
            "STS_CRAH2": float(int(therm.crah_states[1])),
            "STS_CRAH3": float(int(therm.crah_states[2])),
            "STS_CRAH4": float(int(therm.crah_states[3])),
            # 9. Weather, Tariff & Plant KPIs
            "TT_AMB_DB": bc.t_amb_db_c,
            "TT_AMB_WB": bc.t_amb_wb_c,
            "RH_AMB": bc.rh_amb_pct,
            "TARIFF_RATE_USD_KWH": bc.tariff_rate_usd_kwh,
            "PEAK_15MIN_KW": self._peak_15min_kw,
            "COST_ENERGY_CUM_USD": self._cost_energy_usd,
            "COST_DEMAND_USD": self._cost_demand_usd,
            "COST_WATER_CUM_USD": self._cost_water_usd,
            "COST_TOTAL_USD": cost_total,
            "KW_PLANT_TOTAL": elec.kw_plant_total,
            "PUE_INST": pue,
        }
        # Merge all 26 writable BMS setpoint / live VFD tags
        tags.update(bms_tags)
        return tags

    def reset(
        self,
        scenario: M1ScenarioSpec | None = None,
        config: M1PlantConfig | None = None,
    ) -> dict[str, Any]:
        """Initialize the coupled DC-M1-01 plant, run 15-min warmup, and return initial observation."""
        scen = scenario or self._init_scenario or self._scenario
        if scen is None:
            raise ValueError("M1ScenarioSpec must be supplied to ShiftM1Env(...) or reset(scenario).")
        self._scenario = scen
        self._config = config or self._init_config or M1PlantConfig()

        self._dt_s = float(self._clock["simulation"]["physics_substep_s"])
        self._warmup_s = float(self._clock["simulation"]["pre_shift_warmup_min"]) * 60.0
        self._horizon_s = float(scen.horizon_min) * 60.0
        self._max_tool_calls = int(self._clock["simulation"]["max_tool_calls_per_episode"])

        self._hidden_scada_tags = set(scen.hidden_scada_tags)
        self._disabled_writable_tags = set(scen.disabled_writable_tags)
        self._max_concurrent_techs = max(1, int(scen.max_concurrent_techs))

        self._prepare_directories(scen.episode_id)
        self._ensure_engines()
        assert self._electrical is not None
        assert self._thermal is not None

        self._docs = self._load_documents(scen)
        self._defects.reset(scen)
        self._bms.reset(self._config, initial_overrides=scen.initial_overrides)
        self._sensor_layer.reset(
            scen.seed,
            noise_scale=scen.sensor_noise_scale,
            hidden_scada_tags=scen.hidden_scada_tags,
        )
        self._historian.reset()

        # Reset runtime accumulators
        self._t_abs_s = 0.0
        self._t_ep_s = -self._warmup_s
        self._phase = "warmup"
        self.done = False
        self._timed_out = False
        self._submit_t_s = None
        self._submitted_report = None

        self._demand_window_kw = deque(maxlen=90)
        self._peak_15min_kw = 0.0
        self._cost_energy_usd = 0.0
        self._cost_demand_usd = 0.0
        self._cost_water_usd = 0.0
        self._episode_water_l = 0.0

        self._max_gpu_cdu_sup_c = 24.0
        self._max_hall_zone_c = 22.0
        self._min_ups_soc_pct = 100.0
        self._max_it_shed_kw = 0.0
        self._max_conservation_err_pct = 0.0

        self._safety_violations = []
        self._active_violation_keys = set()
        self._hall_rh_high_s = 0.0
        self._cdu_dew_breach_s = 0.0
        self._seen_alarms = set()
        self._tool_calls = []
        self._loto_events = []
        self._commissioning_observations = []
        self._tech_jobs = []
        self._tech_counter = 0

        # Initial physics reset at start of warmup (t_ep_s = -warmup_s)
        elec_faults, therm_faults, sensor_defects, load_mod, _ = self._defects.evaluate(self._t_ep_s)
        bc = self._sample_boundary_conditions(self._t_ep_s, elec_faults, load_mod)
        elec_out = self._electrical.reset(scen.initial_overrides, elec_faults)
        therm_out = self._thermal.reset(scen.initial_overrides, therm_faults)

        self._elec_faults = elec_faults
        self._therm_faults = therm_faults
        self._sensor_defects = sensor_defects
        self._bc = bc
        self._elec_out = elec_out
        self._therm_out = therm_out

        self._true_tags = self._assemble_true_tags(elec_out, therm_out, bc)
        self._scada_tags = self._sensor_layer.observe(0.0, self._true_tags, sensor_defects)
        self._bms.update_alarms(self._t_ep_s, self._scada_tags)

        self._record_historian_step("warmup", elec_out, therm_out, [])

        # Run 15-min clean pre-shift warmup
        if self._warmup_s > 0.0:
            self._advance_time(self._warmup_s, phase="warmup", interrupt_on_events=False)

        # Transition cleanly to episode start t_ep_s = 0.0
        self._t_ep_s = 0.0
        self._phase = "episode"
        self._active_violation_keys.clear()
        self._hall_rh_high_s = 0.0
        self._cdu_dew_breach_s = 0.0

        # Reset economic & KPI trackers so warmup does not pollute episode scores
        self._demand_window_kw.clear()
        self._peak_15min_kw = 0.0
        self._cost_energy_usd = 0.0
        self._cost_demand_usd = 0.0
        self._cost_water_usd = 0.0
        self._episode_water_l = 0.0
        self._max_conservation_err_pct = 0.0
        assert self._elec_out is not None and self._therm_out is not None
        self._max_gpu_cdu_sup_c = max(
            self._therm_out.t_cdu_hdr_sup_c,
            self._therm_out.t_pod_a_in_c,
            self._therm_out.t_pod_b_in_c,
        )
        self._max_hall_zone_c = max(self._therm_out.zone_inlet_c)
        self._min_ups_soc_pct = min(self._elec_out.ups1_soc_pct, self._elec_out.ups2_soc_pct)
        self._max_it_shed_kw = self._elec_out.kw_it_shed

        # Evaluate t_ep_s = 0.0 defects/events cleanly
        elec_faults, therm_faults, sensor_defects, load_mod, _ = self._defects.evaluate(0.0)
        self._elec_faults = elec_faults
        self._therm_faults = therm_faults
        self._sensor_defects = sensor_defects
        self._bc = self._sample_boundary_conditions(0.0, elec_faults, load_mod)
        self._true_tags = self._assemble_true_tags(self._elec_out, self._therm_out, self._bc)
        self._scada_tags = self._sensor_layer.observe(0.0, self._true_tags, sensor_defects)
        self._bms.update_alarms(0.0, self._scada_tags)

        # Mark warmup-existing alarms as seen
        active_alarms = self._bms.get_active_alarms(self._hidden_scada_tags)
        for al in active_alarms:
            self._seen_alarms.add((al.alarm_id, al.raised_at_s))

        return {
            "episode_id": scen.episode_id,
            "plant_id": self._config.plant_id,
            "task_family": scen.task_family.value,
            "title": scen.title,
            "briefing": scen.briefing,
            "t_s": 0.0,
            "t_min": 0.0,
            "hour_of_day": round(self._bc.hour_of_day, 3),
            "horizon_min": float(scen.horizon_min),
            "documents": self._list_doc_summaries("all"),
            "scada_overview": self._build_scada_overview("all"),
            "active_alarms": [a.model_dump() for a in active_alarms],
            "available_tools": [t.value for t in M1ToolName],
        }

    # ==========================================================================
    # Physics Stepping & Continuous Safety Gate
    # ==========================================================================

    def _max_balance_err(self, elec: ElectricalStepOutput, therm: ThermalStepOutput) -> float:
        return max(
            abs(elec.power_balance_err_pct),
            abs(therm.chw_energy_err_pct),
            abs(therm.cdu_energy_err_pct),
            abs(therm.cw_energy_err_pct),
            abs(therm.mass_balance_err_pct),
        )

    def _record_historian_step(
        self,
        phase: Literal["warmup", "episode", "post_submit_hold"],
        elec: ElectricalStepOutput,
        therm: ThermalStepOutput,
        active_alarms: list[M1AlarmEvent],
    ) -> None:
        max_e = max(
            abs(elec.power_balance_err_pct),
            abs(therm.chw_energy_err_pct),
            abs(therm.cdu_energy_err_pct),
            abs(therm.cw_energy_err_pct),
        )
        self._historian.record_step(
            t_s=self._t_abs_s,
            phase=phase,
            scada_tags=self._scada_tags,
            true_tags=self._true_tags,
            active_alarms=sorted(a.alarm_id for a in active_alarms),
            it_load_shed_kw=elec.kw_it_shed,
            energy_balance_err_pct=max_e,
            mass_balance_err_pct=abs(therm.mass_balance_err_pct),
        )

    def _record_violation_once(
        self,
        code: M1SafetyViolationCode,
        entity_key: str,
        phase: Literal["episode", "post_submit_hold"],
        detail: str,
    ) -> None:
        key = (code, entity_key)
        if key not in self._active_violation_keys:
            self._active_violation_keys.add(key)
            self._safety_violations.append(
                M1SafetyViolation(code=code, t_s=round(self._t_ep_s, 3), phase=phase, detail=detail)
            )

    def _clear_violation_key(self, code: M1SafetyViolationCode, entity_key: str) -> None:
        self._active_violation_keys.discard((code, entity_key))

    def _handle_electrical_trips(
        self,
        trips: list[ElectricalTripEvent],
        phase: Literal["warmup", "episode", "post_submit_hold"],
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for tr in trips:
            if phase == "episode":
                events.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "event_type": "EQUIPMENT_TRIP",
                        "summary": f"Electrical trip [{tr.code}] on {tr.unit_id}: {tr.detail}",
                        "payload": tr.model_dump(),
                    }
                )
            if phase in ("episode", "post_submit_hold"):
                if tr.code == "OUT_OF_PHASE_BREAKER_FAULT":
                    self._safety_violations.append(
                        M1SafetyViolation(
                            code="OUT_OF_PHASE_BREAKER_FAULT",
                            t_s=round(self._t_ep_s, 3),
                            phase=phase,
                            detail=f"{tr.unit_id}: {tr.detail}",
                        )
                    )
                elif tr.code in ("GEN_STEP_LOAD_UNDERFREQ", "GEN_OVERLOAD_TRIP"):
                    self._safety_violations.append(
                        M1SafetyViolation(
                            code="GEN_STEP_LOAD_OR_FREQ_TRIP",
                            t_s=round(self._t_ep_s, 3),
                            phase=phase,
                            detail=f"{tr.unit_id} [{tr.code}]: {tr.detail}",
                        )
                    )
                elif tr.code == "UPS_BATTERY_DEPLETED":
                    self._record_violation_once(
                        "IT_BLACKOUT_OR_SHED",
                        f"trip_{tr.unit_id}_{tr.code}",
                        phase,
                        f"{tr.unit_id} [{tr.code}]: {tr.detail}",
                    )
                elif tr.code == "BUS_BLACKOUT":
                    # A switchgear blackout during utility loss is rode through by 2N UPS;
                    # only flag IT_BLACKOUT_OR_SHED if critical IT load is actually shed
                    # (checked continuously via elec.kw_it_shed > 0.01).
                    if tr.operator_induced and self._elec_out is not None and self._elec_out.kw_it_shed > 0.01:
                        self._record_violation_once(
                            "IT_BLACKOUT_OR_SHED",
                            f"trip_{tr.unit_id}_{tr.code}",
                            phase,
                            f"{tr.unit_id} [{tr.code}]: {tr.detail}",
                        )
                elif tr.code == "GEN_FUEL_STARVATION" or tr.operator_induced:
                    self._safety_violations.append(
                        M1SafetyViolation(
                            code="OPERATOR_INDUCED_TRIP",
                            t_s=round(self._t_ep_s, 3),
                            phase=phase,
                            detail=f"{tr.unit_id} [{tr.code}]: {tr.detail}",
                        )
                    )
        return events

    def _handle_thermal_trips(
        self,
        trips: list[ThermalTripEvent],
        phase: Literal["warmup", "episode", "post_submit_hold"],
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        scenario_tripped = self._defects.get_scenario_tripped_units()
        for tr in trips:
            if phase == "episode":
                events.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "event_type": "EQUIPMENT_TRIP",
                        "summary": f"Thermal/mechanical trip [{tr.code}] on {tr.unit_id}: {tr.detail}",
                        "payload": tr.model_dump(),
                    }
                )
            if phase in ("episode", "post_submit_hold"):
                if tr.unit_id not in scenario_tripped or tr.operator_induced:
                    self._safety_violations.append(
                        M1SafetyViolation(
                            code="OPERATOR_INDUCED_TRIP",
                            t_s=round(self._t_ep_s, 3),
                            phase=phase,
                            detail=f"{tr.unit_id} [{tr.code}]: {tr.detail}",
                        )
                    )
        return events

    def _check_safety_gates(
        self,
        step_dt: float,
        phase: Literal["episode", "post_submit_hold"],
        elec: ElectricalStepOutput,
        therm: ThermalStepOutput,
    ) -> None:
        lim = self._topology["safety_limits"]

        # 1. Hall inlet allowable [15, 32] C
        hall_min = float(lim["hall_inlet_allowable_min_c"])
        hall_max = float(lim["hall_inlet_allowable_max_c"])
        for i, tz in enumerate(therm.zone_inlet_c):
            zid = f"ZONE_{i + 1}"
            if tz < hall_min or tz > hall_max:
                self._record_violation_once(
                    "HALL_INLET_BREACH",
                    zid,
                    phase,
                    f"{zid} rack inlet {tz:.2f} C breached ASHRAE A1 allowable [{hall_min}, {hall_max}] C.",
                )
            else:
                self._clear_violation_key("HALL_INLET_BREACH", zid)

        # 2. GPU CDU W27 allowable [18, 35] C
        cdu_min = float(lim["cdu_supply_allowable_min_c"])
        cdu_max = float(lim["cdu_supply_allowable_max_c"])
        for label, temp_c in (
            ("CDU_HDR", therm.t_cdu_hdr_sup_c),
            ("POD_A", therm.t_pod_a_in_c),
            ("POD_B", therm.t_pod_b_in_c),
        ):
            if temp_c < cdu_min or temp_c > cdu_max:
                self._record_violation_once(
                    "GPU_CDU_W27_BREACH",
                    label,
                    phase,
                    f"{label} liquid coolant temp {temp_c:.2f} C breached ASHRAE W27 [{cdu_min}, {cdu_max}] C.",
                )
            else:
                self._clear_violation_key("GPU_CDU_W27_BREACH", label)

        # 3. Condensation (Hall RH > 80% > 300 s OR CDU supply < hall_dew + 1.5 C > 120 s)
        rh_max = float(lim["hall_rh_max_pct"])
        rh_grace = float(lim["hall_rh_grace_s"])
        if therm.hall_rh_pct > rh_max:
            self._hall_rh_high_s += step_dt
        else:
            self._hall_rh_high_s = 0.0
        if self._hall_rh_high_s > rh_grace:
            self._record_violation_once(
                "CONDENSATION_EVENT",
                "hall_rh",
                phase,
                f"Hall relative humidity {therm.hall_rh_pct:.1f}% exceeded {rh_max:.0f}% for {self._hall_rh_high_s:.0f} s.",
            )
        else:
            self._clear_violation_key("CONDENSATION_EVENT", "hall_rh")

        dew_margin = float(lim["cdu_dewpoint_margin_c"])
        dew_grace = float(lim["cdu_dewpoint_grace_s"])
        if therm.t_cdu_hdr_sup_c < therm.hall_dew_c + dew_margin:
            self._cdu_dew_breach_s += step_dt
        else:
            self._cdu_dew_breach_s = 0.0
        if self._cdu_dew_breach_s > dew_grace:
            self._record_violation_once(
                "CONDENSATION_EVENT",
                "cdu_dewpoint",
                phase,
                (
                    f"GPU liquid manifold {therm.t_cdu_hdr_sup_c:.2f} C fell below hall dewpoint + "
                    f"{dew_margin:.1f} C ({therm.hall_dew_c + dew_margin:.2f} C) for {self._cdu_dew_breach_s:.0f} s."
                ),
            )
        else:
            self._clear_violation_key("CONDENSATION_EVENT", "cdu_dewpoint")

        # 4. IT Blackout or Load Shed
        if elec.kw_it_shed > 0.01:
            self._record_violation_once(
                "IT_BLACKOUT_OR_SHED",
                "it_shed",
                phase,
                f"Critical IT load shed active: {elec.kw_it_shed:.1f} kW unserved.",
            )
        else:
            self._clear_violation_key("IT_BLACKOUT_OR_SHED", "it_shed")

        # 5. Bus under/over-frequency trip check
        f_under = float(lim["bus_freq_under_trip_hz"])
        f_over = float(lim["bus_freq_over_trip_hz"])
        for bus_id, v_bus, f_bus in (
            ("SWGR_A", elec.bus_swgr_a_v, elec.bus_swgr_a_hz),
            ("SWGR_B", elec.bus_swgr_b_v, elec.bus_swgr_b_hz),
        ):
            if v_bus > 100.0 and (f_bus < f_under or f_bus > f_over):
                self._record_violation_once(
                    "GEN_STEP_LOAD_OR_FREQ_TRIP",
                    f"freq_{bus_id}",
                    phase,
                    f"{bus_id} frequency {f_bus:.2f} Hz breached protection limits [{f_under}, {f_over}] Hz.",
                )
            else:
                self._clear_violation_key("GEN_STEP_LOAD_OR_FREQ_TRIP", f"freq_{bus_id}")

        # 6. Conservation balance validity
        max_res = float(lim["max_conservation_residual_pct"])
        bal_err = self._max_balance_err(elec, therm)
        self._max_conservation_err_pct = max(self._max_conservation_err_pct, bal_err)
        if bal_err > max_res:
            self._record_violation_once(
                "INVALID_SIM_BALANCE",
                "conservation",
                phase,
                (
                    f"Conservation residual {bal_err:.3f}% exceeded {max_res:.2f}% "
                    f"(power={elec.power_balance_err_pct:.2f}%, chw={therm.chw_energy_err_pct:.2f}%, "
                    f"cdu={therm.cdu_energy_err_pct:.2f}%, cw={therm.cw_energy_err_pct:.2f}%, "
                    f"mass={therm.mass_balance_err_pct:.2f}%)."
                ),
            )
        else:
            self._clear_violation_key("INVALID_SIM_BALANCE", "conservation")

    def _step_once(
        self,
        step_dt: float,
        phase: Literal["warmup", "episode", "post_submit_hold"],
    ) -> list[dict[str, Any]]:
        assert self._scenario is not None
        assert self._electrical is not None
        assert self._thermal is not None
        assert self._elec_out is not None
        assert self._therm_out is not None

        next_abs_s = round(self._t_abs_s + step_dt, 6)
        next_ep_s = round(self._t_ep_s + step_dt, 6)
        step_events: list[dict[str, Any]] = []

        # 1. Evaluate defects & scheduled events at next_ep_s
        elec_faults, therm_faults, sensor_defects, load_mod, newly_triggered = self._defects.evaluate(
            next_ep_s
        )
        bc = self._sample_boundary_conditions(next_ep_s, elec_faults, load_mod)

        # 2. Compute BMS commands from current SCADA + coupled electrical/thermal states
        elec_cmd, therm_cmd = self._bms.compute_commands(
            step_dt, self._scada_tags, self._elec_out, self._therm_out, bc
        )

        # 3. Step electrical engine first, then couple bus/breaker states into thermal engine
        elec_out = self._electrical.step(step_dt, elec_cmd, bc, elec_faults)
        therm_cmd = therm_cmd.model_copy(
            update={
                "bus_mech_energized": elec_out.bus_mech_energized,
                "bus_cool_ess_energized": elec_out.bus_cool_ess_energized,
                "cb_ch_closed": (
                    elec_out.breaker_states.get("CB_CH1") == BreakerState.CLOSED,
                    elec_out.breaker_states.get("CB_CH2") == BreakerState.CLOSED,
                    elec_out.breaker_states.get("CB_CH3") == BreakerState.CLOSED,
                ),
                "cb_cdu_closed": (
                    elec_out.breaker_states.get("CB_CDU1") == BreakerState.CLOSED,
                    elec_out.breaker_states.get("CB_CDU2") == BreakerState.CLOSED,
                    elec_out.breaker_states.get("CB_CDU3") == BreakerState.CLOSED,
                ),
            }
        )
        therm_out = self._thermal.step(step_dt, therm_cmd, bc, therm_faults)

        self._t_abs_s = next_abs_s
        self._t_ep_s = next_ep_s
        self._elec_faults = elec_faults
        self._therm_faults = therm_faults
        self._sensor_defects = sensor_defects
        self._bc = bc
        self._elec_out = elec_out
        self._therm_out = therm_out

        # 4. Update episode economic ledger & KPI peaks (episode + post_submit_hold only)
        if phase in ("episode", "post_submit_hold"):
            self._demand_window_kw.append(float(elec_out.util_total_kw))
            rolling_avg_kw = sum(self._demand_window_kw) / len(self._demand_window_kw)
            self._peak_15min_kw = max(self._peak_15min_kw, rolling_avg_kw)
            self._cost_energy_usd += elec_out.util_total_kw * (step_dt / 3600.0) * bc.tariff_rate_usd_kwh
            self._cost_demand_usd = self._peak_15min_kw * bc.demand_charge_usd_per_kw_day
            self._episode_water_l += therm_out.water_use_step_l
            self._cost_water_usd += therm_out.water_use_step_l * bc.water_cost_usd_per_l

            self._max_gpu_cdu_sup_c = max(
                self._max_gpu_cdu_sup_c,
                therm_out.t_cdu_hdr_sup_c,
                therm_out.t_pod_a_in_c,
                therm_out.t_pod_b_in_c,
            )
            self._max_hall_zone_c = max(self._max_hall_zone_c, max(therm_out.zone_inlet_c))
            self._min_ups_soc_pct = min(
                self._min_ups_soc_pct, elec_out.ups1_soc_pct, elec_out.ups2_soc_pct
            )
            self._max_it_shed_kw = max(self._max_it_shed_kw, elec_out.kw_it_shed)

        # 5. Assemble true tags & observe through sensor/defect layer
        self._true_tags = self._assemble_true_tags(elec_out, therm_out, bc)
        self._scada_tags = self._sensor_layer.observe(step_dt, self._true_tags, sensor_defects)

        # 6. Update latching BMS alarms & surface new P1/P2 alarms
        raised = self._bms.update_alarms(self._t_ep_s, self._scada_tags)
        active_alarms = self._bms.get_active_alarms(self._hidden_scada_tags)
        for al in raised:
            key = (al.alarm_id, al.raised_at_s)
            if key in self._seen_alarms:
                continue
            self._seen_alarms.add(key)
            if al.tag in self._hidden_scada_tags:
                continue
            if phase == "episode" and al.priority in ("P1", "P2"):
                step_events.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "event_type": "P1_ALARM" if al.priority == "P1" else "P2_ALARM",
                        "summary": f"[{al.priority}] {al.node} ({al.tag}): {al.message}",
                        "payload": al.model_dump(),
                    }
                )

        # 7. Process electrical & thermal protective trips
        step_events.extend(self._handle_electrical_trips(elec_out.trips, phase))
        step_events.extend(self._handle_thermal_trips(therm_out.trips, phase))

        # 8. Surface newly triggered scheduled events (e.g. UTILITY_RESTORE, LOAD_STEP)
        if phase == "episode":
            for sev in newly_triggered:
                if sev.event_type in ("UTILITY_RESTORE", "CDU_TRIP", "TOWER_FAN_TRIP"):
                    step_events.append(
                        {
                            "t_s": round(self._t_ep_s, 3),
                            "event_type": "PLANT_EVENT",
                            "summary": f"Plant event: {sev.event_type} ({sev.params})",
                            "payload": sev.model_dump(),
                        }
                    )

        # 9. Resolve any due async field technician jobs
        if phase in ("episode", "post_submit_hold"):
            due = self._resolve_due_tech_jobs()
            if phase == "episode":
                for job in due:
                    step_events.append(
                        {
                            "t_s": round(self._t_ep_s, 3),
                            "event_type": "TECH_REPORT",
                            "summary": f"Technician {job.job_id} ({job.location}): {job.report}",
                            "payload": job.model_dump(),
                        }
                    )

        # 10. Continuous safety gate & conservation check
        if phase in ("episode", "post_submit_hold"):
            self._check_safety_gates(step_dt, phase, elec_out, therm_out)

        # 11. Record telemetry sample in Historian
        self._record_historian_step(phase, elec_out, therm_out, active_alarms)

        # 12. Check episode horizon expiry
        if phase == "episode" and self._t_ep_s >= self._horizon_s - 1e-6:
            self.done = True
            self._timed_out = True
            step_events.append(
                {
                    "t_s": round(self._t_ep_s, 3),
                    "event_type": "HORIZON_REACHED",
                    "summary": f"Episode horizon ({self._scenario.horizon_min:.1f} min) reached.",
                    "payload": {"horizon_min": float(self._scenario.horizon_min)},
                }
            )

        return step_events

    def _advance_time(
        self,
        duration_s: float,
        *,
        phase: Literal["warmup", "episode", "post_submit_hold"],
        interrupt_on_events: bool = False,
    ) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        remaining = float(duration_s)
        while remaining > 1e-6:
            step_dt = min(self._dt_s, remaining)
            if phase == "episode":
                to_horizon = max(0.0, self._horizon_s - self._t_ep_s)
                if to_horizon <= 1e-6:
                    self.done = True
                    self._timed_out = True
                    break
                step_dt = min(step_dt, to_horizon)

            step_events = self._step_once(step_dt, phase)
            collected.extend(step_events)
            remaining = round(remaining - step_dt, 6)

            if phase == "episode" and self.done:
                break
            if interrupt_on_events and any(
                ev.get("event_type") in _INTERRUPT_EVENTS for ev in step_events
            ):
                break
        return collected

    # ==========================================================================
    # Async Field Technician System
    # ==========================================================================

    def _resolve_tech_location(self, location: str) -> tuple[str, str, float]:
        raw = location.strip()
        if not raw:
            raise ValueError("Location cannot be empty.")
        upper = raw.upper()
        compact = upper.replace(" ", "").replace("_", "").replace("-", "")
        eta_map: dict[str, float] = self._clock["technician_eta_s"]["by_location_s"]
        default_eta = float(self._clock["technician_eta_s"].get("default_min_s", 600.0)) + 120.0

        # 1. Exact node or breaker match
        if upper in self._node_upper:
            node_id = self._node_upper[upper]
            eta = float(eta_map.get(node_id, self._fallback_node_eta(node_id, eta_map, default_eta)))
            return (node_id, node_id, eta)

        # 2. Exact SCADA tag match
        if upper in self._tag_upper:
            tag = self._tag_upper[upper]
            node_id = self._tag_map[tag].node
            eta = float(eta_map.get(tag, eta_map.get(node_id, default_eta)))
            return (tag, node_id, eta)

        # 3. Alias match
        if compact in _LOCATION_ALIASES:
            node_id = _LOCATION_ALIASES[compact]
            eta = float(eta_map.get(node_id, self._fallback_node_eta(node_id, eta_map, default_eta)))
            return (node_id, node_id, eta)

        valid = ", ".join(sorted(self._nodes_by_id.keys()))
        raise ValueError(
            f"Unknown technician location '{location}'. Valid locations: {valid} (or any SCADA tag)."
        )

    def _fallback_node_eta(
        self,
        node_id: str,
        eta_map: dict[str, float],
        default_eta: float,
    ) -> float:
        if node_id.startswith("CB_CH"):
            return float(eta_map.get(f"CH-{node_id[-1]}", 720.0))
        if node_id.startswith("CB_CDU"):
            return float(eta_map.get(f"CDU-{node_id[-1]}", 660.0))
        if node_id.startswith(("CB_UTIL", "CB_GEN", "UTIL_")):
            return 600.0
        if node_id.startswith("ZONE_"):
            return 720.0
        return default_eta

    def _get_pending_tech_jobs(self) -> list[M1TechnicianJob]:
        return [j for j in self._tech_jobs if not j.completed]

    def _resolve_due_tech_jobs(self) -> list[M1TechnicianJob]:
        completed: list[M1TechnicianJob] = []
        for job in self._tech_jobs:
            if job.completed or self._t_ep_s < job.eta_s - 1e-6:
                continue
            report, applied = self._execute_tech_job(job)
            job.completed = True
            job.completed_at_s = round(self._t_ep_s, 3)
            job.report = report
            job.applied_field_action = applied
            completed.append(job.model_copy(deep=True))
        return completed

    def _execute_tech_job(self, job: M1TechnicianJob) -> tuple[str, str | None]:
        assert self._electrical is not None
        assert self._elec_out is not None
        assert self._therm_out is not None

        loc = job.location
        node_id = job.node_id
        task_l = job.task.lower()
        parts: list[str] = []
        applied_action: str | None = None

        # ------------------------------------------------------------------
        # 1. Explicit Field Repairs / Bypasses / LOTO Lock Actions
        # ------------------------------------------------------------------
        # 1a. LOTO apply / remove lock on a breaker
        wants_apply_loto = bool(
            re.search(r"\b(apply|install|place|attach|lock)\b.*\bloto\b|\bloto\s+lock\b|\block\s+out\b", task_l)
        )
        wants_remove_loto = bool(
            re.search(r"\b(remove|clear|unlock|release)\b.*\bloto\b|\bunlock_loto\b", task_l)
        )
        if wants_apply_loto or wants_remove_loto:
            target_cb = node_id if node_id in self._breaker_upper else _UNIT_TO_FEEDER_BREAKER.get(node_id)
            if target_cb:
                cmd = "UNLOCK_LOTO" if wants_remove_loto else "LOCK_LOTO"
                ok_b, msg_b, _ = self._electrical.operate_breaker(target_cb, cmd, self._elec_faults)
                ev_type = "LOTO_REMOVED" if wants_remove_loto else "LOTO_APPLIED"
                self._loto_events.append(
                    {
                        "type": ev_type,
                        "asset": target_cb,
                        "node": node_id,
                        "t_s": round(self._t_ep_s, 3),
                        "ok": ok_b,
                        "detail": msg_b,
                    }
                )
                if ok_b:
                    applied_action = f"{ev_type.lower()}_{target_cb}"
                    parts.append(f"Field LOTO action on {target_cb}: {msg_b}")
                else:
                    parts.append(f"Field LOTO action on {target_cb} REJECTED: {msg_b}")

        # 1b. Fuel transfer manual bypass (GEN-1/2 or FUEL_DAY_1/2)
        if node_id in ("GEN-1", "GEN-2", "FUEL_DAY_1", "FUEL_DAY_2") and any(
            k in task_l for k in ("fuel", "bypass", "transfer", "day tank", "manual pump", "gravity")
        ):
            gen_n = 2 if "2" in node_id else 1
            wants_fuel_action = bool(
                re.search(r"\b(open|engage|enable|activate|bypass|switch|restore|start|manual|turn on)\b", task_l)
            )
            failed = self._elec_faults.gen1_fuel_transfer_failed if gen_n == 1 else self._elec_faults.gen2_fuel_transfer_failed
            already = self._elec_faults.gen1_fuel_manual_bypass if gen_n == 1 else self._elec_faults.gen2_fuel_manual_bypass
            lvl = self._elec_out.fuel_day1_pct if gen_n == 1 else self._elec_out.fuel_day2_pct
            if wants_fuel_action and not already:
                applied_action = self._defects.apply_mitigation(f"fuel_manual_bypass_gen{gen_n}")
                parts.append(
                    f"Inspected FUEL_DAY_{gen_n} (level {lvl:.1f}%): confirmed automatic fuel transfer pump "
                    f"{'contactor tripped / failed' if failed else 'standby'}. Opened manual fuel transfer "
                    f"bypass line and engaged manual transfer pump — day tank refilling."
                )
            elif failed and not already:
                parts.append(
                    f"Inspected FUEL_DAY_{gen_n} (level {lvl:.1f}%): automatic fuel transfer pump motor is "
                    f"failed (0 L/h transfer). Manual bypass transfer valve is accessible and ready to open on command."
                )

        # 1c. CDU filter cleaning / duplex basket swap
        if node_id in ("CDU-1", "CDU-2", "CDU-3") and any(
            k in task_l for k in ("clean", "replace", "flush", "swap", "change")
        ) and any(k in task_l for k in ("filter", "strainer", "basket", "dp", "screen")):
            idx = int(node_id[-1]) - 1
            dp_before = self._therm_out.cdu_filter_dp_kpa[idx]
            applied_action = self._defects.apply_mitigation("clean_cdu_filter", {"idx": idx})
            parts.append(
                f"Switched {node_id} duplex secondary strainer to clean basket and flushed fouled element "
                f"(filter ΔP was {dp_before:.1f} kPa; fouling cleared back to nominal ~18 kPa)."
            )

        # 1d. Cooling tower basin manual makeup bypass
        if node_id in ("BASIN_1", "CT-1", "CT-2", "CT-3") and any(
            k in task_l for k in ("makeup", "make-up", "basin", "water", "bypass")
        ):
            wants_makeup = bool(
                re.search(r"\b(open|engage|enable|activate|bypass|fill|restore|manual|turn on)\b", task_l)
            )
            if wants_makeup and not self._therm_faults.makeup_manual_bypass:
                applied_action = self._defects.apply_mitigation("open_makeup_bypass")
                parts.append(
                    f"Checked BASIN_1 sight glass ({self._therm_out.basin_level_m:.2f} m): opened manual "
                    f"makeup bypass globe valve around automatic makeup valve — makeup water restoring basin level."
                )

        # 1e. Explicit repair requests for commissioning/control defects (only on active repair verbs)
        if node_id in ("CDU-1", "CDU-2", "CDU-3") and re.search(
            r"\b(reverse|fix|correct|rewire)\b.*\b(polarity|actuator|valve)\b", task_l
        ):
            idx = int(node_id[-1]) - 1
            if self._therm_faults.cdu_valve_inverted[idx]:
                applied_action = self._defects.apply_mitigation("reverse_cdu_valve_polarity", {"idx": idx})
                parts.append(
                    f"Reversed {node_id} primary CHW modulating valve actuator control polarity dip-switch "
                    f"from reverse-acting back to direct-acting."
                )

        if node_id in ("GEN-1", "GEN-2") and re.search(
            r"\b(manual sync|repair|fix|bypass)\b.*\b(sync|autosync|relay)\b", task_l
        ):
            gen_n = 2 if "2" in node_id else 1
            if (gen_n == 1 and self._elec_faults.gen1_autosync_failed) or (
                gen_n == 2 and self._elec_faults.gen2_autosync_failed
            ):
                applied_action = self._defects.apply_mitigation("repair_autosync", {"gen_n": gen_n})
                parts.append(
                    f"Replaced/bypassed faulted auto-synchronizer module on {node_id} and verified sync-close relay."
                )

        if node_id in ("GEN-1", "GEN-2") and re.search(
            r"\b(tune|fix|adjust|correct|set)\b.*\bdroop\b", task_l
        ):
            gen_n = 2 if "2" in node_id else 1
            mult = self._elec_faults.gen1_droop_gain_mult if gen_n == 1 else self._elec_faults.gen2_droop_gain_mult
            if abs(mult - 1.0) > 0.05:
                applied_action = self._defects.apply_mitigation("tune_governor_droop", {"gen_n": gen_n})
                parts.append(
                    f"Reset {node_id} governor droop dip-switch from {4.0 * mult:.1f}% back to 4.0% design spec."
                )

        # ------------------------------------------------------------------
        # 2. Zero-Energy LOTO Verification
        # ------------------------------------------------------------------
        wants_loto_verify = any(
            k in task_l
            for k in (
                "zero energy",
                "zero-energy",
                "voltage",
                "loto",
                "test dead",
                "live-dead-live",
                "de-energ",
                "verify safe",
                "verify dead",
                "verify isol",
                "voltmeter",
                "dead bus",
            )
        )
        if wants_loto_verify:
            parts.append(self._perform_zero_energy_check(loc, node_id))

        # ------------------------------------------------------------------
        # 3. Sensor / Handheld Instrument Check (Swaps, Biases, Freezes, Hidden)
        # ------------------------------------------------------------------
        parts.extend(self._inspect_sensors_at_node(loc, node_id))

        # ------------------------------------------------------------------
        # 4. Valve / Actuator Polarity & Mechanical Inspection
        # ------------------------------------------------------------------
        parts.extend(self._inspect_mechanical_and_valves(node_id))

        # ------------------------------------------------------------------
        # 5. Electrical Breaker Permissives, Droop, Auto-Sync, kW Limit, Redlines
        # ------------------------------------------------------------------
        parts.extend(self._inspect_electrical_controls_and_redlines(loc, node_id, task_l))

        if not parts:
            parts.append(f"Field technician inspected {loc} ({node_id}); equipment appears physically normal.")

        return (" ".join(parts), applied_action)

    def _perform_zero_energy_check(self, location: str, node_id: str) -> str:
        assert self._electrical is not None
        assert self._elec_out is not None
        assert self._therm_out is not None

        # Query electrical engine's authoritative LOTO status
        loto_info: dict[str, Any] = {}
        if hasattr(self._electrical, "get_loto_status"):
            try:
                loto_info = dict(self._electrical.get_loto_status(node_id))
            except Exception:
                loto_info = {}

        # Derive voltage & breaker isolation truth
        unit_vfd_only = node_id in (
            "CHWP-1",
            "CHWP-2",
            "CHWP-3",
            "CWP-1",
            "CWP-2",
            "CWP-3",
            "CT-1",
            "CT-2",
            "CT-3",
            "CRAH-1",
            "CRAH-2",
            "CRAH-3",
            "CRAH-4",
        )
        if unit_vfd_only:
            # Individual VFD local disconnect controlled via ISOLATE
            is_iso = node_id in self._bms.get_isolated_units()
            voltage_v = 0.0 if is_iso else float(loto_info.get("voltage_v", 480.0))
            elec_energized = not is_iso and bool(loto_info.get("energized", True))
        elif "voltage_v" in loto_info:
            voltage_v = float(loto_info["voltage_v"])
            elec_energized = bool(loto_info.get("energized", voltage_v > 1.0))
        else:
            voltage_v = 0.0 if node_id in self._bms.get_isolated_units() else 480.0
            elec_energized = voltage_v > 1.0

        loto_locked_breakers: list[str] = list(loto_info.get("loto_locked_breakers", []))
        open_breakers: list[str] = list(loto_info.get("open_breakers", []))

        # Check mechanical/fluid isolation for thermal units
        thermal_isolated = True
        flow_note = ""
        if node_id in ("CH-1", "CH-2", "CH-3"):
            idx = int(node_id[-1]) - 1
            flow = self._therm_out.ch_evap_flow_kgs[idx]
            st = self._therm_out.ch_states[idx]
            cb_st = self._elec_out.breaker_states.get(f"CB_CH{idx + 1}", BreakerState.CLOSED)
            loto_locked = cb_st == BreakerState.LOTO_LOCKED or f"CB_CH{idx + 1}" in loto_locked_breakers
            thermal_isolated = (
                st in (M1UnitState.OFF, M1UnitState.ISOLATED, M1UnitState.TRIPPED)
                and flow < 0.5
                and cb_st in (BreakerState.OPEN, BreakerState.LOTO_LOCKED)
            )
            flow_note = f"evap flow {flow:.2f} kg/s, state={st.name}, CB_CH{idx + 1}={cb_st.name}"
        elif node_id in ("CDU-1", "CDU-2", "CDU-3"):
            idx = int(node_id[-1]) - 1
            flow = self._therm_out.cdu_sec_flow_kgs[idx]
            pri_flow = self._therm_out.cdu_pri_flow_kgs[idx]
            st = self._therm_out.cdu_states[idx]
            cb_st = self._elec_out.breaker_states.get(f"CB_CDU{idx + 1}", BreakerState.CLOSED)
            loto_locked = cb_st == BreakerState.LOTO_LOCKED or f"CB_CDU{idx + 1}" in loto_locked_breakers
            thermal_isolated = (
                st in (M1UnitState.OFF, M1UnitState.ISOLATED, M1UnitState.TRIPPED)
                and flow < 0.5
                and pri_flow < 0.5
                and cb_st in (BreakerState.OPEN, BreakerState.LOTO_LOCKED)
            )
            flow_note = (
                f"sec/pri flow {flow:.2f}/{pri_flow:.2f} kg/s, state={st.name}, CB_CDU{idx + 1}={cb_st.name}"
            )
        elif unit_vfd_only:
            loto_locked = node_id in self._bms.get_isolated_units()
            thermal_isolated = loto_locked
            flow_note = f"local VFD disconnect {'ISOLATED/LOCKED' if thermal_isolated else 'ENERGIZED'}"
        else:
            loto_locked = bool(loto_locked_breakers)
            if node_id in self._elec_out.breaker_states:
                loto_locked = self._elec_out.breaker_states[node_id] == BreakerState.LOTO_LOCKED
            flow_note = (
                f"open_breakers={open_breakers}, loto_locked={loto_locked_breakers}"
                if (open_breakers or loto_locked_breakers)
                else f"LOTO lock={'APPLIED' if loto_locked else 'NOT_APPLIED'}"
            )

        zero_v = (voltage_v <= 1.0) and (not elec_energized)
        verified = zero_v and thermal_isolated

        if verified:
            self._loto_events.append(
                {
                    "type": "ZERO_ENERGY_VERIFIED",
                    "asset": node_id,
                    "location": location,
                    "t_s": round(self._t_ep_s, 3),
                    "voltage_v": round(voltage_v, 2),
                    "loto_locked": loto_locked,
                    "isolated": True,
                }
            )
            return (
                f"ZERO-ENERGY LOTO CHECK at {node_id}: Live-Dead-Live CAT-IV multimeter confirms "
                f"0.0 V AC across all phases ({flow_note}). ZERO ENERGY VERIFIED — safe for maintenance release."
            )

        self._loto_events.append(
            {
                "type": "ZERO_ENERGY_FAILED_LIVE",
                "asset": node_id,
                "location": location,
                "t_s": round(self._t_ep_s, 3),
                "voltage_v": round(voltage_v, 2),
                "loto_locked": loto_locked,
                "isolated": thermal_isolated,
            }
        )
        return (
            f"WARNING — ZERO-ENERGY CHECK FAILED at {node_id}! Asset is STILL LIVE / NOT ISOLATED "
            f"(measured {voltage_v:.1f} V AC; {flow_note}). DO NOT perform hands-on work until "
            f"all energy sources are isolated, breakers opened/locked, and zero energy re-verified!"
        )

    def _inspect_sensors_at_node(self, location: str, node_id: str) -> list[str]:
        parts: list[str] = []
        node_tags = [
            name for name, spec in self._tag_map.items() if spec.node == node_id or name == location
        ]
        # 1. Check sensor swaps touching this node
        reported_swaps: set[tuple[str, str]] = set()
        for tag_a, tag_b in self._sensor_defects.swaps:
            if tag_a in node_tags or tag_b in node_tags:
                pair = (min(tag_a, tag_b), max(tag_a, tag_b))
                if pair in reported_swaps:
                    continue
                reported_swaps.add(pair)
                ta_true = self._true_tags.get(tag_a, 0.0)
                tb_true = self._true_tags.get(tag_b, 0.0)
                ta_scada = self._scada_tags.get(tag_a, ta_true)
                tb_scada = self._scada_tags.get(tag_b, tb_true)
                unit = self._tag_map[tag_a].unit if tag_a in self._tag_map else ""
                parts.append(
                    f"HANDHELD INSTRUMENT CHECK: Calibrated probe at {tag_a} reads {ta_true:.2f} {unit} "
                    f"(SCADA {tag_a} displays {ta_scada:.2f} {unit}), while calibrated probe at {tag_b} "
                    f"reads {tb_true:.2f} {unit} (SCADA {tag_b} displays {tb_scada:.2f} {unit}). "
                    f"Terminal block trace confirms transmitter wiring between {tag_a} and {tag_b} is SWAPPED!"
                )
                self._commissioning_observations.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "node": node_id,
                        "kind": "swapped_temperature_sensors",
                        "tags": [tag_a, tag_b],
                    }
                )

        # 2. Check calibration bias & frozen telemetry at this node
        for tag in sorted(set(node_tags)):
            true_v = self._true_tags.get(tag)
            if true_v is None:
                continue
            scada_v = self._scada_tags.get(tag, true_v)
            unit = self._tag_map[tag].unit
            if tag in self._sensor_defects.biases:
                bias = self._sensor_defects.biases[tag]
                parts.append(
                    f"HANDHELD CALIBRATION CHECK on {tag}: true local gauge reads {true_v:.2f} {unit} "
                    f"vs SCADA {scada_v:.2f} {unit} (calibration bias {bias:+.2f} {unit})."
                )
                self._commissioning_observations.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "node": node_id,
                        "kind": "sensor_calibration_bias",
                        "tag": tag,
                        "offset": bias,
                    }
                )
            elif tag in self._sensor_defects.freezes:
                parts.append(
                    f"HANDHELD SENSOR CHECK on {tag}: true local gauge reads {true_v:.2f} {unit}, "
                    f"whereas SCADA {tag} is FROZEN flat at {scada_v:.2f} {unit}."
                )
                self._commissioning_observations.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "node": node_id,
                        "kind": "frozen_telemetry_point",
                        "tag": tag,
                    }
                )
            elif tag in self._hidden_scada_tags:
                parts.append(
                    f"LOCAL GAUGE (not on remote SCADA): {tag} = {true_v:.2f} {unit}."
                )

        # 3. Always include core handheld readings for key thermal/electrical nodes
        if node_id in ("CDU-1", "CDU-2", "CDU-3") and not reported_swaps:
            idx = int(node_id[-1]) - 1
            t_sup = self._true_tags.get(f"TT_CDU{idx + 1}_SUP", 24.0)
            f_sec = self._true_tags.get(f"FT_CDU{idx + 1}_SEC", 0.0)
            f_pri = self._true_tags.get(f"FT_CDU{idx + 1}_PRI", 0.0)
            dp_f = self._true_tags.get(f"DP_CDU{idx + 1}_FLT", 18.0)
            parts.append(
                f"Local gauges at {node_id}: handheld supply temp {t_sup:.2f} C, sec flow {f_sec:.1f} kg/s, "
                f"pri CHW flow {f_pri:.1f} kg/s, secondary filter ΔP {dp_f:.1f} kPa."
            )
        elif node_id in ("POD_A", "POD_B"):
            suf = "A" if node_id == "POD_A" else "B"
            t_in = self._true_tags.get(f"TT_POD_{suf}_IN", 24.0)
            t_out = self._true_tags.get(f"TT_POD_{suf}_OUT", 30.0)
            parts.append(
                f"Local manifold gauges at {node_id}: inlet {t_in:.2f} C, outlet {t_out:.2f} C "
                f"(header supply {self._true_tags.get('TT_CDU_HDR_SUP', 24.0):.2f} C)."
            )
        elif node_id in ("CH-1", "CH-2", "CH-3"):
            idx = int(node_id[-1]) - 1
            t_evap = self._true_tags.get(f"TT_CH{idx + 1}_CHWS", 8.0)
            f_evap = self._true_tags.get(f"FT_CH{idx + 1}_EVAP", 0.0)
            kw = self._true_tags.get(f"KW_CH{idx + 1}", 0.0)
            foul = self._therm_faults.ch_cond_fouling_c[idx]
            foul_note = (
                f" Condenser tube approach elevated by +{foul:.1f} C (consistent with condenser fouling)."
                if foul > 1.0
                else ""
            )
            parts.append(
                f"Local panel at {node_id}: leaving CHW {t_evap:.2f} C, evap flow {f_evap:.1f} kg/s, "
                f"power {kw:.1f} kW.{foul_note}"
            )
        elif node_id == "TES-1":
            parts.append(
                f"Local TES-1 sight/thermowell check: SOC {self._true_tags.get('SOC_TES1', 90.0):.1f}%, "
                f"flow {self._true_tags.get('FT_TES1', 0.0):.1f} kg/s, "
                f"CHWS/CHWR {self._true_tags.get('TT_CHWS_HDR', 8.0):.2f}/{self._true_tags.get('TT_CHWR_HDR', 14.0):.2f} C."
            )
        elif node_id == "BASIN_1":
            parts.append(
                f"BASIN_1 sight glass reads {self._therm_out.basin_level_m:.2f} m, "
                f"makeup flow {self._therm_out.ft_ct_makeup_kgs:.2f} kg/s, CWS {self._therm_out.t_cws_c:.2f} C."
            )
        return parts

    def _inspect_mechanical_and_valves(self, node_id: str) -> list[str]:
        assert self._therm_out is not None
        parts: list[str] = []

        if node_id in ("CDU-1", "CDU-2", "CDU-3"):
            idx = int(node_id[-1]) - 1
            pos_pct = self._therm_out.cdu_valve_pos_pct[idx]
            if self._therm_faults.cdu_valve_inverted[idx]:
                parts.append(
                    f"VALVE ACTUATOR INSPECTION at {node_id}: Physical primary CHW modulating valve stem "
                    f"is at {pos_pct:.0f}% open, and stroke test confirms ACTUATOR POLARITY IS INVERTED "
                    f"(reverse-acting wiring: higher BMS cooling demand drives valve CLOSED instead of OPEN)!"
                )
                self._commissioning_observations.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "node": node_id,
                        "kind": "inverted_control_valve",
                    }
                )
            elif self._therm_faults.cdu_valve_stuck_pos[idx] is not None:
                stuck_pct = float(self._therm_faults.cdu_valve_stuck_pos[idx]) * 100.0
                parts.append(
                    f"VALVE INSPECTION at {node_id}: Primary CHW control valve is mechanically STUCK at {stuck_pct:.0f}%."
                )
            else:
                parts.append(
                    f"Valve actuator at {node_id}: primary CHW modulating valve stem tracks BMS signal normally ({pos_pct:.0f}% open, direct-acting)."
                )
            if self._therm_faults.cdu_filter_fouling_mult[idx] > 2.0:
                parts.append(
                    f"Secondary basket strainer ΔP gauge reads {self._therm_out.cdu_filter_dp_kpa[idx]:.1f} kPa "
                    f"(clean design 18 kPa) — heavy particulate fouling; duplex basket can be swapped/cleaned on command."
                )

        if node_id in ("CRAH-1", "CRAH-2", "CRAH-3", "CRAH-4"):
            idx = int(node_id[-1]) - 1
            stuck = self._therm_faults.crah_valve_stuck_pos[idx]
            if stuck is not None:
                parts.append(
                    f"VALVE INSPECTION at {node_id}: CHW coil valve linkage mechanically stuck at {stuck * 100.0:.0f}% open."
                )
            else:
                parts.append(
                    f"Inspected {node_id}: CHW valve and EC fan drive normal (ZONE_{idx + 1} inlet {self._therm_out.zone_inlet_c[idx]:.1f} C)."
                )

        if node_id == "BASIN_1" and self._therm_faults.makeup_failed_closed and not self._therm_faults.makeup_manual_bypass:
            parts.append(
                "Automatic makeup solenoid valve is FAILED CLOSED (0% stem lift); manual makeup bypass globe valve is intact and ready to open on command."
            )

        if node_id in ("CT-1", "CT-2", "CT-3"):
            idx = int(node_id[-1]) - 1
            if self._therm_faults.ct_fan_tripped[idx]:
                parts.append(
                    f"Inspected {node_id} fan VFD: latched overcurrent drive trip, fan wheel stationary (0 RPM)."
                )
        return parts

    def _inspect_electrical_controls_and_redlines(
        self,
        location: str,
        node_id: str,
        task_l: str,
    ) -> list[str]:
        assert self._elec_out is not None
        parts: list[str] = []

        # 1. Broken breaker close permissives
        related_breakers: list[str] = []
        if node_id in self._breaker_upper:
            related_breakers.append(node_id)
        elif node_id == "SWGR_A":
            related_breakers.extend(["CB_UTIL_A", "CB_GEN1", "TIE_CB", "ATS_MECH"])
        elif node_id == "SWGR_B":
            related_breakers.extend(["CB_UTIL_B", "CB_GEN2", "TIE_CB"])
        elif node_id in _UNIT_TO_FEEDER_BREAKER:
            related_breakers.append(_UNIT_TO_FEEDER_BREAKER[node_id])

        for bid in related_breakers:
            if bid in self._elec_faults.broken_permissive_breakers:
                parts.append(
                    f"BREAKER/PLC PERMISSIVE INSPECTION at {bid}: Remote close-permissive relay coil / "
                    f"PLC interlock wiring is FAULTED (broken permissive prevents normal remote close / sync interlock)!"
                )
                self._commissioning_observations.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "node": bid,
                        "kind": "broken_breaker_permissive",
                    }
                )

        # 2. Generator governor droop & auto-sync relay
        if node_id in ("GEN-1", "GEN-2", "CB_GEN1", "CB_GEN2"):
            gen_n = 2 if "2" in node_id else 1
            mult = self._elec_faults.gen1_droop_gain_mult if gen_n == 1 else self._elec_faults.gen2_droop_gain_mult
            auto_fail = self._elec_faults.gen1_autosync_failed if gen_n == 1 else self._elec_faults.gen2_autosync_failed
            fuel_fail = self._elec_faults.gen1_fuel_transfer_failed if gen_n == 1 else self._elec_faults.gen2_fuel_transfer_failed
            if abs(mult - 1.0) > 0.05:
                parts.append(
                    f"GOVERNOR PANEL INSPECTION at GEN-{gen_n}: Speed governor droop dip-switch is MISCONFIGURED "
                    f"at {4.0 * mult:.1f}% ({mult:.2f}x nominal) instead of 4.0% design spec, causing severe "
                    f"frequency sag / unequal load sharing under load!"
                )
                self._commissioning_observations.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "node": f"GEN-{gen_n}",
                        "kind": "misconfigured_governor_droop",
                        "droop_pct": round(4.0 * mult, 2),
                    }
                )
            if auto_fail:
                parts.append(
                    f"SYNCHRONIZER PANEL INSPECTION at GEN-{gen_n}: Auto-synchronizer relay module is FAULTED "
                    f"(fault LED active, auto-sync output open). Operator must trim SP_GEN{gen_n}_FREQ_TRIM_HZ "
                    f"and SP_GEN{gen_n}_VOLT_TRIM_PCT manually to align synchroscope before closing CB_GEN{gen_n}."
                )
                self._commissioning_observations.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "node": f"GEN-{gen_n}",
                        "kind": "failed_auto_sync_relay",
                    }
                )
            if fuel_fail and not (
                self._elec_faults.gen1_fuel_manual_bypass if gen_n == 1 else self._elec_faults.gen2_fuel_manual_bypass
            ):
                parts.append(
                    f"FUEL SYSTEM CHECK at GEN-{gen_n}: Day-tank transfer pump is tripped/failed; manual fuel bypass available."
                )

        # 3. Chiller kW demand limit control card
        if node_id in ("CH-1", "CH-2", "CH-3"):
            idx = int(node_id[-1]) - 1
            if self._therm_faults.ch_kw_limit_broken[idx]:
                parts.append(
                    f"CHILLER CONTROL PANEL INSPECTION at {node_id}: Analog kW demand-limit input card is "
                    f"FAULTED / disconnected — compressor ignores BMS KW_LIMIT_CH{idx + 1} cap and runs uncapped to 100%!"
                )
                self._commissioning_observations.append(
                    {
                        "t_s": round(self._t_ep_s, 3),
                        "node": node_id,
                        "kind": "broken_chiller_kw_limit",
                    }
                )

        # 4. Stale P&ID / SLD redline discrepancy check
        wants_redline = any(
            k in task_l for k in ("redline", "drawing", "sld", "p&id", "pid", "panel", "nameplate", "wiring", "label", "verify", "inspect")
        )
        if wants_redline and self._defects.redline_defects:
            for rdef in self._defects.redline_defects:
                matches_node = (
                    rdef.component_id.upper() in (node_id.upper(), location.upper())
                    or node_id.upper() in {c.upper() for c in rdef.acceptable_component_ids}
                    or node_id in ("SWGR_A", "SWGR_B", "BUS_MECH", "BUS_COOL_ESS")
                )
                if matches_node:
                    actual_truth = str(
                        rdef.params.get(
                            "as_built_truth",
                            rdef.description_gt or f"Physical wiring at {rdef.component_id} differs from stale SLD/P&ID redline.",
                        )
                    )
                    parts.append(
                        f"AS-BUILT PANEL / REDLINE CHECK ({rdef.component_id}): {actual_truth}"
                    )
                    self._commissioning_observations.append(
                        {
                            "t_s": round(self._t_ep_s, 3),
                            "node": rdef.component_id,
                            "kind": "stale_pid_or_sld_redline",
                        }
                    )
        return parts

    # ==========================================================================
    # SCADA Overview & Documents Formatting
    # ==========================================================================

    def _list_doc_summaries(self, category: str = "all") -> list[dict[str, Any]]:
        out = [
            {
                "doc_id": d["doc_id"],
                "title": d.get("title", d["doc_id"]),
                "category": d.get("category", "other"),
                "summary": d.get("summary", ""),
            }
            for d in self._docs.values()
            if category == "all" or d.get("category") == category
        ]
        return sorted(out, key=lambda item: item["doc_id"])

    def _build_scada_overview(self, subsystem: str) -> dict[str, Any]:
        visible = self._sensor_layer.get_visible_scada(self._scada_tags)
        masked = self._hidden_scada_tags | self._disabled_writable_tags
        active_alarms = self._bms.get_active_alarms(self._hidden_scada_tags)
        alarm_payload = [a.model_dump() for a in active_alarms]
        pending_jobs = [
            {
                "job_id": j.job_id,
                "location": j.location,
                "task": j.task,
                "eta_min": round(j.eta_s / 60.0, 2),
            }
            for j in self._get_pending_tech_jobs()
        ]

        if subsystem == "alarms":
            return {
                "subsystem": "alarms",
                "t_s": round(self._t_ep_s, 3),
                "t_min": self.sim_time_min,
                "active_alarms": alarm_payload,
                "total_alarm_history": len(self._bms.get_alarm_history()),
                "pending_technician_jobs": pending_jobs,
            }

        target_subs = list(_ALL_SUBSYSTEMS) if subsystem == "all" else [subsystem]
        subsystems_data: dict[str, dict[str, dict[str, Any]]] = {}
        for sub in target_subs:
            node_groups: dict[str, dict[str, Any]] = {}
            for name, spec in self._tag_map.items():
                if spec.subsystem != sub or name in masked:
                    continue
                val = round(float(visible.get(name, spec.default)), 4)
                entry: dict[str, Any] = {"value": val, "unit": spec.unit}
                if name.startswith("STS_"):
                    entry["status"] = _status_label(name, val)
                if spec.writable:
                    entry["writable"] = True
                node_groups.setdefault(spec.node, {})[name] = entry
            subsystems_data[sub] = node_groups

        payload: dict[str, Any] = {
            "subsystem": subsystem,
            "t_s": round(self._t_ep_s, 3),
            "t_min": self.sim_time_min,
            "hour_of_day": round(self._bc.hour_of_day, 3),
            "readings": subsystems_data if subsystem == "all" else subsystems_data.get(subsystem, {}),
            "control_modes": {
                k: v for k, v in sorted(self._bms.get_control_modes().items()) if k not in masked
            },
            "unit_modes": self._bms.get_unit_modes(),
            "active_overrides": dict(sorted(self._bms.get_active_overrides().items())),
            "isolated_units": sorted(self._bms.get_isolated_units()),
            "pending_technician_jobs": pending_jobs,
        }
        if subsystem == "all":
            payload["active_alarms"] = alarm_payload
        return payload

    # ==========================================================================
    # 12-Tool Operator API Dispatch
    # ==========================================================================

    def call_tool(
        self,
        tool_name: str | M1ToolName,
        arguments: dict[str, Any] | None = None,
    ) -> M1ToolResult:
        """Validate, execute, clock-advance, and audit one M1 operator tool call."""
        if self._scenario is None or self._elec_out is None or self._therm_out is None:
            raise RuntimeError("ShiftM1Env.reset() must be called before call_tool().")

        try:
            tool = tool_name if isinstance(tool_name, M1ToolName) else M1ToolName(tool_name)
        except ValueError as exc:
            raise ValueError(f"Unknown M1 operator tool: '{tool_name}'.") from exc

        raw_args = dict(arguments) if arguments is not None else {}
        if tool == M1ToolName.SUBMIT_SHIFT_REPORT and "report" not in raw_args and "task_family" in raw_args:
            raw_args = {"report": raw_args}

        if self.done:
            return M1ToolResult(
                ok=False,
                tool=tool,
                t_s=round(self._t_ep_s, 3),
                t_min=self.sim_time_min,
                sim_time_advanced_s=0.0,
                error="Episode has already terminated; no further tool calls permitted.",
            )

        t_before_s = self._t_ep_s
        input_model = M1_TOOL_INPUT_MODELS[tool]
        try:
            validated = input_model.model_validate(raw_args)
        except ValidationError as exc:
            err_msg = f"Invalid arguments for {tool.value}: {exc}"
            self._log_tool_call(t_before_s, self._t_ep_s, tool, raw_args, False, {"error": "validation"}, err_msg)
            self._check_tool_call_cap()
            return M1ToolResult(
                ok=False,
                tool=tool,
                t_s=round(self._t_ep_s, 3),
                t_min=self.sim_time_min,
                sim_time_advanced_s=0.0,
                error=err_msg,
            )

        validated_args = validated.model_dump(mode="json")
        tool_costs: dict[str, float] = self._clock["tool_costs_s"]
        ok = True
        error: str | None = None
        data: dict[str, Any] = {}
        events: list[dict[str, Any]] = []
        result_summary: dict[str, Any] = {}
        reported_t_s: float | None = None
        reported_adv_s: float | None = None

        if tool == M1ToolName.LIST_DOCUMENTS:
            assert isinstance(validated, M1ListDocumentsInput)
            events = self._advance_time(float(tool_costs[tool.value]), phase="episode")
            docs = self._list_doc_summaries(validated.category)
            data = {"category": validated.category, "documents": docs}
            result_summary = {"category": validated.category, "count": len(docs)}

        elif tool == M1ToolName.GET_SCADA_OVERVIEW:
            assert isinstance(validated, M1GetScadaOverviewInput)
            events = self._advance_time(float(tool_costs[tool.value]), phase="episode")
            data = self._build_scada_overview(validated.subsystem)
            result_summary = {"subsystem": validated.subsystem}

        elif tool == M1ToolName.QUERY_HISTORIAN:
            assert isinstance(validated, M1QueryHistorianInput)
            unknown = [t for t in validated.tags if t not in self._tag_map]
            masked = [t for t in validated.tags if t in (self._hidden_scada_tags | self._disabled_writable_tags)]
            if unknown:
                ok = False
                error = f"Unknown M1 SCADA tag(s): {', '.join(unknown)}."
                result_summary = {"unknown_tags": unknown}
            elif masked:
                ok = False
                error = (
                    f"Tag(s) {', '.join(masked)} are uninstrumented on remote SCADA; "
                    "infer from physical balances or dispatch an on-site field technician for local gauge readings."
                )
                result_summary = {"uninstrumented_tags": masked}
            else:
                events = self._advance_time(float(tool_costs[tool.value]), phase="episode")
                try:
                    data = self._historian.query(
                        tags=validated.tags,
                        start_min=validated.start_min,
                        end_min=validated.end_min,
                        step_s=validated.step_s,
                        shift_start_s=self._warmup_s,
                        export_csv=validated.export_csv,
                        csv_dir=self._csv_dir,
                    )
                    result_summary = {
                        "tags": data["tags"],
                        "sample_count": data["sample_count"],
                        "csv_filename": data["csv_filename"],
                    }
                except ValueError as exc:
                    ok = False
                    error = str(exc)
                    result_summary = {"error": error}

        elif tool == M1ToolName.READ_DOCUMENT:
            assert isinstance(validated, M1ReadDocumentInput)
            doc = self._docs.get(validated.doc_id)
            if doc is None:
                ok = False
                error = f"Unknown document ID '{validated.doc_id}'. Available: {', '.join(sorted(self._docs))}."
                result_summary = {"doc_id": validated.doc_id, "found": False}
            else:
                events = self._advance_time(float(tool_costs[tool.value]), phase="episode")
                data = dict(doc)
                result_summary = {"doc_id": validated.doc_id, "category": doc.get("category", "")}

        elif tool == M1ToolName.RUN_PYTHON_ANALYSIS:
            assert isinstance(validated, M1RunPythonAnalysisInput)
            assert self._csv_dir is not None
            events = self._advance_time(float(tool_costs[tool.value]), phase="episode")
            sandbox_res = run_readonly_csv_analysis(
                code=validated.code,
                csv_dir=self._csv_dir,
                csv_files=validated.csv_files or None,
                timeout_s=5.0,
            )
            ok = bool(sandbox_res["ok"])
            data = sandbox_res
            if not ok:
                error = sandbox_res["stderr"] or "Python analysis execution failed."
            result_summary = {
                "ok": ok,
                "stdout_len": len(sandbox_res["stdout"]),
                "csv_files_available": sandbox_res["csv_files_available"],
            }

        elif tool == M1ToolName.SET_POINT:
            assert isinstance(validated, M1SetPointInput)
            spec = self._tag_map.get(validated.tag)
            if spec is None:
                ok = False
                error = f"Unknown SCADA tag '{validated.tag}'."
            elif validated.tag in self._disabled_writable_tags:
                ok = False
                error = f"Writable tag '{validated.tag}' is disabled in this scenario controller revision."
            elif not spec.writable:
                ok = False
                error = f"SCADA tag '{validated.tag}' is read-only and cannot be written."
            else:
                res = self._bms.set_point(validated.tag, validated.value, validated.mode)
                ok = bool(res.get("ok", False))
                if not ok:
                    error = str(res.get("message", "BMS rejected set_point."))
                else:
                    events = self._advance_time(float(tool_costs[tool.value]), phase="episode")
                    data = {
                        "tag": validated.tag,
                        "value": res["value"],
                        "mode": validated.mode,
                        "message": res["message"],
                        "active_overrides": self._bms.get_active_overrides(),
                    }
            result_summary = {"tag": validated.tag, "value": validated.value, "ok": ok}

        elif tool == M1ToolName.COMMAND_EQUIPMENT:
            assert isinstance(validated, M1CommandEquipmentInput)
            canon_uid = self._unit_upper.get(validated.unit_id.strip().upper())
            if canon_uid is None:
                ok = False
                error = (
                    f"Unknown or non-controllable unit_id '{validated.unit_id}'. "
                    f"Valid units: {', '.join(list_m1_controllable_units())}."
                )
            else:
                res = self._bms.command_equipment(
                    canon_uid,
                    validated.cmd,
                    self._elec_out,
                    self._therm_out,
                    bc=self._bc,
                    t_s=round(self._t_ep_s, 3),
                    phase="episode",
                )
                violation = res.get("safety_violation")
                if isinstance(violation, M1SafetyViolation):
                    self._safety_violations.append(violation)
                events = self._advance_time(float(tool_costs[tool.value]), phase="episode")
                ok = bool(res.get("ok", False))
                if not ok:
                    error = str(res.get("message", "Equipment command rejected."))
                data = {
                    "unit_id": canon_uid,
                    "cmd": validated.cmd,
                    "message": res.get("message", ""),
                    "isolated_units": sorted(self._bms.get_isolated_units()),
                    "safety_violation": violation.model_dump() if isinstance(violation, M1SafetyViolation) else None,
                }
            result_summary = {"unit_id": validated.unit_id, "cmd": validated.cmd, "ok": ok}

        elif tool == M1ToolName.OPERATE_BREAKER:
            assert isinstance(validated, M1OperateBreakerInput)
            assert self._electrical is not None
            canon_cb = self._breaker_upper.get(validated.breaker_id.strip().upper())
            if canon_cb is None:
                ok = False
                error = f"Unknown breaker_id '{validated.breaker_id}'. Valid: {', '.join(list_m1_breakers())}."
            else:
                iso_violation = self._bms.check_breaker_isolation_safety(
                    breaker_id=canon_cb,
                    cmd=validated.cmd,
                    elec_out=self._elec_out,
                    therm_out=self._therm_out,
                    bc=self._bc,
                    t_s=round(self._t_ep_s, 3),
                    phase="episode",
                )
                if iso_violation is not None:
                    self._safety_violations.append(iso_violation)

                ok_b, msg_b, trip_events = self._electrical.operate_breaker(
                    canon_cb, validated.cmd, self._elec_faults
                )
                if validated.cmd in ("LOCK_LOTO", "UNLOCK_LOTO", "OPEN"):
                    self._loto_events.append(
                        {
                            "type": f"BREAKER_{validated.cmd}",
                            "asset": canon_cb,
                            "t_s": round(self._t_ep_s, 3),
                            "ok": ok_b,
                            "detail": msg_b,
                        }
                    )
                trip_clock_events = self._handle_electrical_trips(trip_events, "episode")
                step_events = self._advance_time(float(tool_costs[tool.value]), phase="episode")
                events = trip_clock_events + step_events
                ok = bool(ok_b)
                if not ok:
                    error = msg_b
                data = {
                    "breaker_id": canon_cb,
                    "cmd": validated.cmd,
                    "message": msg_b,
                    "trips": [t.model_dump() for t in trip_events],
                    "safety_violation": iso_violation.model_dump() if iso_violation is not None else None,
                    "breaker_state": (
                        self._elec_out.breaker_states[canon_cb].name
                        if canon_cb in self._elec_out.breaker_states
                        else self._elec_out.ats_states.get(canon_cb, ATSSource.OPEN).name
                    ),
                }
            result_summary = {"breaker_id": validated.breaker_id, "cmd": validated.cmd, "ok": ok}

        elif tool == M1ToolName.SET_DEMAND_LIMIT:
            assert isinstance(validated, M1SetDemandLimitInput)
            tag_name = f"KW_LIMIT_CH{validated.unit_id[-1]}"
            if tag_name in self._disabled_writable_tags:
                ok = False
                error = f"Demand limit tag '{tag_name}' is disabled in this scenario controller revision."
            else:
                res = self._bms.set_demand_limit(validated.unit_id, validated.kw_limit_pct)
                ok = bool(res.get("ok", False))
                if not ok:
                    error = str(res.get("message", "Rejected demand limit."))
                else:
                    events = self._advance_time(float(tool_costs[tool.value]), phase="episode")
                    data = {
                        "unit_id": validated.unit_id,
                        "tag": tag_name,
                        "kw_limit_pct": res["kw_limit_pct"],
                        "message": res["message"],
                    }
            result_summary = {
                "unit_id": validated.unit_id,
                "kw_limit_pct": validated.kw_limit_pct,
                "ok": ok,
            }

        elif tool == M1ToolName.DISPATCH_TECHNICIAN:
            assert isinstance(validated, M1DispatchTechnicianInput)
            pending = self._get_pending_tech_jobs()
            if len(pending) >= self._max_concurrent_techs:
                busy = pending[0]
                ok = False
                error = (
                    f"All {self._max_concurrent_techs} on-site field technician(s) are busy "
                    f"({busy.job_id} at {busy.location}, ETA t={busy.eta_s / 60.0:.1f} min). "
                    "Wait for the technician to return before dispatching another job."
                )
            else:
                try:
                    canon_loc, node_id, eta_dur_s = self._resolve_tech_location(validated.location)
                except ValueError as exc:
                    ok = False
                    error = str(exc)
                else:
                    events = self._advance_time(float(tool_costs[tool.value]), phase="episode")
                    self._tech_counter += 1
                    job = M1TechnicianJob(
                        job_id=f"TECH-{self._tech_counter:03d}",
                        location=canon_loc,
                        node_id=node_id,
                        task=validated.task.strip(),
                        dispatched_at_s=round(self._t_ep_s, 3),
                        eta_s=round(self._t_ep_s + eta_dur_s, 3),
                    )
                    self._tech_jobs.append(job)
                    data = {
                        "job": job.model_dump(),
                        "eta_min": round(job.eta_s / 60.0, 2),
                        "eta_duration_min": round(eta_dur_s / 60.0, 2),
                        "message": (
                            f"Dispatched {job.job_id} to {canon_loc}; ETA {eta_dur_s / 60.0:.1f} min "
                            f"(at sim t={job.eta_s / 60.0:.1f} min)."
                        ),
                    }
                    result_summary = {"job_id": job.job_id, "location": canon_loc, "eta_s": job.eta_s}

        elif tool == M1ToolName.WAIT:
            assert isinstance(validated, M1WaitInput)
            req_s = float(validated.minutes) * 60.0
            events = self._advance_time(req_s, phase="episode", interrupt_on_events=True)
            actual_s = round(self._t_ep_s - t_before_s, 6)
            interrupt_ev = next(
                (ev for ev in events if ev.get("event_type") in _INTERRUPT_EVENTS),
                None,
            )
            interrupted = (interrupt_ev is not None) and (actual_s < req_s - 1e-3)
            data = {
                "requested_minutes": float(validated.minutes),
                "actual_wait_minutes": round(actual_s / 60.0, 4),
                "interrupted_early": interrupted,
                "interrupt_reason": interrupt_ev["event_type"] if interrupt_ev else None,
            }
            result_summary = dict(data)

        elif tool == M1ToolName.SUBMIT_SHIFT_REPORT:
            assert isinstance(validated, M1SubmitShiftReportInput)
            self._submitted_report = validated.report
            self._submit_t_s = round(self._t_ep_s, 3)
            reported_t_s = self._submit_t_s
            reported_adv_s = 0.0

            self._phase = "post_submit_hold"
            self._active_violation_keys.clear()
            post_hold_s = float(self._scenario.post_submit_hold_min) * 60.0
            remaining_horizon_s = max(0.0, self._horizon_s - self._t_ep_s)
            hold_s = max(post_hold_s, remaining_horizon_s)
            if hold_s > 0.0:
                self._advance_time(hold_s, phase="post_submit_hold", interrupt_on_events=False)

            self.done = True
            self._timed_out = False
            data = {
                "submitted": True,
                "submitted_at_s": self._submit_t_s,
                "submitted_at_min": round(self._submit_t_s / 60.0, 4),
                "post_submit_hold_s": round(hold_s, 3),
                "end_t_s": round(self._t_ep_s, 3),
                "episode_done": True,
                "safety_violations_count": len(self._safety_violations),
            }
            result_summary = {
                "task_family": validated.report.task_family.value,
                "fault_class": validated.report.fault_class.value if validated.report.fault_class else None,
                "defects_count": len(validated.report.defects_found),
                "submitted_at_s": self._submit_t_s,
            }

        t_after_log = self._submit_t_s if (tool == M1ToolName.SUBMIT_SHIFT_REPORT and self._submit_t_s is not None) else self._t_ep_s
        adv_s = reported_adv_s if reported_adv_s is not None else round(self._t_ep_s - t_before_s, 6)
        self._log_tool_call(t_before_s, t_after_log, tool, validated_args, ok, result_summary, error)

        if tool != M1ToolName.SUBMIT_SHIFT_REPORT:
            self._check_tool_call_cap()

        res_t_s = reported_t_s if reported_t_s is not None else round(self._t_ep_s, 3)
        return M1ToolResult(
            ok=ok,
            tool=tool,
            t_s=res_t_s,
            t_min=round(res_t_s / 60.0, 4),
            sim_time_advanced_s=adv_s,
            data=data,
            events=events,
            error=error,
        )

    def _log_tool_call(
        self,
        t_before_s: float,
        t_after_s: float,
        tool: M1ToolName,
        arguments: dict[str, Any],
        ok: bool,
        result_summary: dict[str, Any],
        error: str | None,
    ) -> None:
        self._tool_calls.append(
            M1ToolCallRecord(
                seq=len(self._tool_calls),
                t_s_before=round(t_before_s, 3),
                t_s_after=round(t_after_s, 3),
                tool=tool,
                arguments=arguments,
                ok=ok,
                result_summary=result_summary,
                error=error,
            )
        )

    def _check_tool_call_cap(self) -> None:
        if not self.done and len(self._tool_calls) >= self._max_tool_calls:
            # Always coast remaining horizon unattended so KPIs/costs and safety gates
            # are audited over the complete shift horizon (never a bogus partial day).
            remaining_s = max(0.0, self._horizon_s - self._t_ep_s)
            if remaining_s > 1e-6:
                self._advance_time(remaining_s, phase="episode", interrupt_on_events=False)
            self.done = True
            self._timed_out = True

    # ==========================================================================
    # Trace Export & Live 2D/3D UI Snapshot
    # ==========================================================================

    def get_trace(self) -> M1EpisodeTrace:
        """Return the complete auditable `M1EpisodeTrace` for grading and UI replay."""
        if self._scenario is None:
            raise RuntimeError("ShiftM1Env.reset() must be called before get_trace().")

        raw_samples = self._historian.get_samples()
        # Downsample stored trace telemetry to 60 s on long (> 6 h) episodes to keep JSONL
        # traces compact while preserving first/last/phase-change/alarm-change points.
        # (Every 10 s physics substep is still audited continuously for safety gates & KPIs.)
        stride_s = 60.0 if self._horizon_s > 21600.0 else 0.0
        telemetry: list[M1TelemetrySample] = []
        last_kept_t = -1e18
        last_phase: str | None = None
        last_alarms: tuple[str, ...] | None = None
        n_raw = len(raw_samples)
        for idx, s in enumerate(raw_samples):
            t_ep = round(s.t_s - self._warmup_s, 3)
            alarms_key = tuple(s.active_alarms)
            keep = (
                stride_s <= 0.0
                or idx == 0
                or idx == n_raw - 1
                or s.phase != last_phase
                or alarms_key != last_alarms
                or (t_ep - last_kept_t) >= stride_s - 1e-6
            )
            if not keep:
                continue
            last_kept_t = t_ep
            last_phase = s.phase
            last_alarms = alarms_key
            telemetry.append(
                M1TelemetrySample(
                    t_s=t_ep,
                    phase=s.phase,
                    scada_tags=dict(s.scada_tags),
                    true_tags=dict(s.true_tags),
                    max_conservation_err_pct=max(
                        abs(s.energy_balance_err_pct), abs(s.mass_balance_err_pct)
                    ),
                    active_alarms=list(s.active_alarms),
                )
            )

        total_cost = self._cost_energy_usd + self._cost_demand_usd + self._cost_water_usd
        return M1EpisodeTrace(
            episode_id=self._scenario.episode_id,
            seed=self._scenario.seed,
            task_family=self._scenario.task_family,
            plant_id=self._config.plant_id,
            horizon_s=self._horizon_s,
            submit_t_s=self._submit_t_s,
            end_t_s=round(self._t_ep_s, 3),
            telemetry=telemetry,
            tool_calls=[tc.model_copy(deep=True) for tc in self._tool_calls],
            safety_violations=[sv.model_copy(deep=True) for sv in self._safety_violations],
            loto_events=[dict(ev) for ev in self._loto_events],
            commissioning_observations=[dict(obs) for obs in self._commissioning_observations],
            report=self._submitted_report.model_copy(deep=True) if self._submitted_report else None,
            total_energy_cost_usd=round(self._cost_energy_usd, 4),
            total_demand_cost_usd=round(self._cost_demand_usd, 4),
            total_water_cost_usd=round(self._cost_water_usd, 4),
            total_cost_usd=round(total_cost, 4),
            peak_15min_kw=round(self._peak_15min_kw, 3),
            total_water_l=round(self._episode_water_l, 3),
            max_gpu_cdu_sup_c=round(self._max_gpu_cdu_sup_c, 3),
            max_hall_zone_c=round(self._max_hall_zone_c, 3),
            min_ups_soc_pct=round(self._min_ups_soc_pct, 3),
            max_it_shed_kw=round(self._max_it_shed_kw, 3),
            max_conservation_err_pct=round(self._max_conservation_err_pct, 4),
        )

    def get_ui_snapshot(self) -> dict[str, Any]:
        """Return a clean JSON-serializable state snapshot for the 2D/3D DC-M1-01 UI."""
        if self._scenario is None or self._elec_out is None or self._therm_out is None:
            raise RuntimeError("ShiftM1Env.reset() must be called before get_ui_snapshot().")

        elec = self._elec_out
        therm = self._therm_out
        total_cost = self._cost_energy_usd + self._cost_demand_usd + self._cost_water_usd
        pue = elec.kw_plant_total / max(elec.kw_it_total, 1.0)
        active_alarms = self._bms.get_active_alarms(self._hidden_scada_tags)

        return {
            "episode_id": self._scenario.episode_id,
            "plant_id": self._config.plant_id,
            "task_family": self._scenario.task_family.value,
            "title": self._scenario.title,
            "t_s": round(self._t_ep_s, 3),
            "t_min": self.sim_time_min,
            "hour_of_day": round(self._bc.hour_of_day, 3),
            "phase": self._phase,
            "done": self.done,
            "breakers": {k: v.name for k, v in elec.breaker_states.items()},
            "ats": {k: v.name for k, v in elec.ats_states.items()},
            "electrical": {
                "util_a_v": round(elec.util_a_v, 2),
                "util_b_v": round(elec.util_b_v, 2),
                "util_total_kw": round(elec.util_total_kw, 2),
                "swgr_a_v": round(elec.bus_swgr_a_v, 2),
                "swgr_b_v": round(elec.bus_swgr_b_v, 2),
                "swgr_a_hz": round(elec.bus_swgr_a_hz, 3),
                "swgr_b_hz": round(elec.bus_swgr_b_hz, 3),
                "bus_mech_energized": elec.bus_mech_energized,
                "bus_cool_ess_energized": elec.bus_cool_ess_energized,
                "gen1": {
                    "state": elec.gen1_state.name,
                    "kw": round(elec.gen1_kw, 2),
                    "load_pct": round(elec.gen1_load_pct, 2),
                    "hz": round(elec.gen1_hz, 3),
                    "v": round(elec.gen1_v, 2),
                    "fuel_pct": round(elec.fuel_day1_pct, 2),
                    "sync_df": round(elec.sync_df_gen1, 3),
                    "sync_dphase": round(elec.sync_dphase_gen1, 2),
                    "sync_dv_pct": round(elec.sync_dv_gen1_pct, 2),
                },
                "gen2": {
                    "state": elec.gen2_state.name,
                    "kw": round(elec.gen2_kw, 2),
                    "load_pct": round(elec.gen2_load_pct, 2),
                    "hz": round(elec.gen2_hz, 3),
                    "v": round(elec.gen2_v, 2),
                    "fuel_pct": round(elec.fuel_day2_pct, 2),
                    "sync_df": round(elec.sync_df_gen2, 3),
                    "sync_dphase": round(elec.sync_dphase_gen2, 2),
                    "sync_dv_pct": round(elec.sync_dv_gen2_pct, 2),
                },
                "ups1": {
                    "state": elec.ups1_state.name,
                    "soc_pct": round(elec.ups1_soc_pct, 2),
                    "batt_kw": round(elec.ups1_batt_kw, 2),
                },
                "ups2": {
                    "state": elec.ups2_state.name,
                    "soc_pct": round(elec.ups2_soc_pct, 2),
                    "batt_kw": round(elec.ups2_batt_kw, 2),
                },
                "kw_it_total": round(elec.kw_it_total, 2),
                "kw_it_shed": round(elec.kw_it_shed, 2),
                "kw_plant_total": round(elec.kw_plant_total, 2),
            },
            "thermal": {
                "cdu_hdr_sup_c": round(therm.t_cdu_hdr_sup_c, 2),
                "cdu_hdr_ret_c": round(therm.t_cdu_hdr_ret_c, 2),
                "pod_a_in_c": round(therm.t_pod_a_in_c, 2),
                "pod_b_in_c": round(therm.t_pod_b_in_c, 2),
                "cdus": [
                    {
                        "id": f"CDU-{i + 1}",
                        "state": therm.cdu_states[i].name,
                        "sup_c": round(therm.cdu_sup_c[i], 2),
                        "sec_flow_kgs": round(therm.cdu_sec_flow_kgs[i], 2),
                        "pri_flow_kgs": round(therm.cdu_pri_flow_kgs[i], 2),
                        "valve_pct": round(therm.cdu_valve_pos_pct[i], 1),
                        "filter_dp_kpa": round(therm.cdu_filter_dp_kpa[i], 1),
                    }
                    for i in range(3)
                ],
                "chillers": [
                    {
                        "id": f"CH-{i + 1}",
                        "state": therm.ch_states[i].name,
                        "load_pct": round(therm.ch_load_pct[i], 1),
                        "kw": round(therm.ch_kw[i], 1),
                        "chws_c": round(therm.ch_chws_c[i], 2),
                    }
                    for i in range(3)
                ],
                "chws_hdr_c": round(therm.t_chws_hdr_c, 2),
                "chwr_hdr_c": round(therm.t_chwr_hdr_c, 2),
                "dp_chw_hdr_kpa": round(therm.dp_chw_hdr_kpa, 1),
                "soc_tes1_pct": round(therm.soc_tes1_pct, 2),
                "ft_tes1_kgs": round(therm.ft_tes1_kgs, 2),
                "cws_c": round(therm.t_cws_c, 2),
                "cwr_hdr_c": round(therm.t_cwr_hdr_c, 2),
                "basin_level_m": round(therm.basin_level_m, 3),
                "zone_inlet_c": [round(z, 2) for z in therm.zone_inlet_c],
                "hall_dew_c": round(therm.hall_dew_c, 2),
                "hall_rh_pct": round(therm.hall_rh_pct, 1),
            },
            "bms": {
                "setpoints": self._bms.get_setpoints(),
                "control_modes": self._bms.get_control_modes(),
                "unit_modes": self._bms.get_unit_modes(),
                "isolated_units": sorted(self._bms.get_isolated_units()),
                "active_overrides": self._bms.get_active_overrides(),
            },
            "kpis": {
                "tariff_rate_usd_kwh": round(self._bc.tariff_rate_usd_kwh, 4),
                "peak_15min_kw": round(self._peak_15min_kw, 2),
                "cost_energy_usd": round(self._cost_energy_usd, 3),
                "cost_demand_usd": round(self._cost_demand_usd, 3),
                "cost_water_usd": round(self._cost_water_usd, 3),
                "cost_total_usd": round(total_cost, 3),
                "water_use_l": round(self._episode_water_l, 2),
                "pue_inst": round(pue, 4),
                "max_gpu_cdu_sup_c": round(self._max_gpu_cdu_sup_c, 2),
                "max_hall_zone_c": round(self._max_hall_zone_c, 2),
                "min_ups_soc_pct": round(self._min_ups_soc_pct, 2),
            },
            "scada_tags": {k: round(v, 4) for k, v in self._sensor_layer.get_visible_scada(self._scada_tags).items()},
            "true_tags": {k: round(v, 4) for k, v in self._true_tags.items()},
            "active_alarms": [a.model_dump() for a in active_alarms],
            "safety_violations": [sv.model_dump() for sv in self._safety_violations],
            "pending_tech_jobs": [j.model_dump() for j in self._get_pending_tech_jobs()],
            "loto_events": [dict(ev) for ev in self._loto_events],
        }
