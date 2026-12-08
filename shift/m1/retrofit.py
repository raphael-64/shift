"""SHIFT M1 Task Family 6 — Retrofit Sizing (`retrofit_sizing`).

Implements modular expansion sizing, multi-scenario coupled thermo-electrical
physics re-simulation, and CapEx+OpEx cost grading for `DC-M1-01`.

Re-simulation uses the exact physical equations from `shift/m1/thermal.py` and
`shift/m1/electrical.py`:
- DOE-2 biquadratic chiller curves (`CAPFT`, `EIRFT`, `EIRFPLR`) with legacy condenser fouling
- Merkel/NTU cooling towers with hybrid wet/dry water-conservation dispatch
- Direct-to-chip liquid GPU CDU counterflow plate-HX NTU physics & 90 s pod thermal cliff
- Air-hall CRAH counterflow coil NTU physics & Magnus dew-point psychrometrics
- Stratified chilled-water TES energy balance
- 2N UPS efficiency, battery SOC ODE, utility feeder service limits, and diesel
  generator continuous/peak loading during dual-utility blackout recovery
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from shift.m1.spec_loader import SPEC_M1_DIR
from shift.m1.thermal import (
    CDU_PLATE_HX_UA_DES_KW_K,
    CHILLER_DESIGN_COND_APPROACH_C,
    CP_AIR_KJ_KGK,
    CP_WATER_KJ_KGK,
    CT_DESIGN_NTU,
    EVAP_TOTAL_LOSS_MULT,
    H_FG_EVAP_KJ_KG,
    RHO_WATER_KG_M3,
    _chiller_curves,
    _clamp,
    _hx_effectiveness,
    _psychro_rh_and_dew,
    _rel_err_pct,
)

# ==============================================================================
# Physical & Safety Constants (matched to spec/m1/topology.yaml)
# ==============================================================================

BASE_IT_GPU_KW = 1500.0
BASE_IT_AIR_KW = 1000.0
COOLANT_CP_KJ_KGK = 3.95
POD_THERMAL_MASS_KJ_PER_K_PER_KW = 9.0  # 6750 kJ/K per 750 kW -> 90 s cliff (+10 C uncooled)
HALL_THERMAL_MASS_KJ_PER_K_PER_KW = 180.0  # 45000 kJ/K per 250 kW zone

UPS_EFFICIENCY = 0.96
UPS_LEG_RATED_KW = 2800.0
UPS_LEG_BATTERY_KWH = 250.0
UPS_MAX_CHARGE_KW_PER_250KWH = 120.0

TES_COLD_TEMP_C = 7.0
TES_WARM_TEMP_C = 15.0
TES_INITIAL_SOC = 0.90
TES_UNIT_VOLUME_M3 = 120.0
TES_UNIT_MAX_FLOW_KGS = 80.0

CHILLER_STARTUP_RAMP_S = 300.0
CHILLER_FREEZE_TRIP_C = 2.0
CHILLER_HIGH_CWR_TRIP_C = 42.0
CHILLER_HIGH_COND_SAT_TRIP_C = 48.0

W27_ALLOWABLE_MIN_C = 18.0
W27_ALLOWABLE_MAX_C = 35.0
W27_RECOMMENDED_MIN_C = 20.0
W27_RECOMMENDED_MAX_C = 27.0
CDU_DEWPOINT_MARGIN_C = 1.5

A1_ALLOWABLE_MIN_C = 15.0
A1_ALLOWABLE_MAX_C = 32.0
A1_RECOMMENDED_MIN_C = 18.0
A1_RECOMMENDED_MAX_C = 27.0

GEN_STEADY_LIMIT_PCT = 100.0
GEN_PEAK_LIMIT_PCT = 105.0
MAX_CONSERVATION_RESIDUAL_PCT = 1.0

# 6-bin TMY annual ambient distribution (hours sum to 8760.0) anchored to design-day weather
_ANNUAL_TMY_BINS: tuple[tuple[float, float, float, float], ...] = (
    # (hours_per_yr, db_offset_c, wb_offset_c, it_load_frac)
    (1576.8, -22.0, -14.0, 0.78),  # Cool / winter night (18%)
    (2190.0, -16.0, -10.0, 0.84),  # Mild spring / fall (25%)
    (2102.4, -11.0, -6.5, 0.88),   # Moderate daytime (24%)
    (1576.8, -6.0, -3.5, 0.92),    # Warm summer (18%)
    (963.6, -2.5, -1.5, 0.96),     # Hot afternoon (11%)
    (350.4, 0.0, 0.0, 1.00),       # Design-day extreme peak (4%)
)


# ==============================================================================
# Pydantic Models
# ==============================================================================


class RetrofitCatalogItem(BaseModel):
    """Single modular expansion equipment SKU from `spec/m1/retrofit_catalog.yaml`."""

    model_config = ConfigDict(frozen=True)

    sku: str
    name: str
    category: Literal[
        "chiller",
        "cdu",
        "cooling_tower",
        "tes",
        "crah",
        "generator",
        "ups",
        "transformer",
    ]
    capex_usd: float = Field(gt=0.0)
    pad_type: Literal["mech", "yard", "hall", "elec"]
    pad_units: float = Field(gt=0.0)
    rated_cooling_kw: float = 0.0
    rated_rejection_kw: float = 0.0
    rated_power_kw: float = 0.0
    peak_power_kw: float = 0.0
    battery_kwh: float = 0.0
    tes_volume_m3: float = 0.0
    design_cop: float = 0.0
    aux_design_kw: float = 0.0
    design_flow_kgs: float = 0.0
    secondary_flow_kgs: float = 0.0
    energy_opex_mult: float = 1.0
    water_opex_mult: float = 1.0
    description: str = ""


class RetrofitSpec(BaseModel):
    """Deterministic specification of one SHIFT M1 Retrofit Sizing episode."""

    model_config = ConfigDict(frozen=True)

    episode_id: str
    seed: int
    title: str
    briefing: str
    added_gpu_pod_kw: float = Field(ge=0.0)
    added_air_hall_kw: float = Field(ge=0.0)
    design_amb_db_c: float
    design_amb_wb_c: float
    existing_cond_fouling_c: float = Field(default=0.0, ge=0.0)
    existing_util_limit_kw: float = Field(default=4000.0, gt=0.0)
    capex_budget_usd: float = Field(gt=0.0)
    max_pads: dict[str, float]
    require_n_minus_1: bool = True
    require_blackout_ride_through_min: float = Field(default=3.0, ge=1.0, le=20.0)
    water_limit_l_per_hr: float | None = Field(default=None, gt=0.0)
    electricity_rate_usd_kwh: float = Field(default=0.16, gt=0.0)
    water_rate_usd_per_l: float = Field(default=0.004, gt=0.0)
    tco_horizon_years: float = Field(default=5.0, gt=0.0)

    @property
    def total_gpu_kw(self) -> float:
        return BASE_IT_GPU_KW + self.added_gpu_pod_kw

    @property
    def total_air_kw(self) -> float:
        return BASE_IT_AIR_KW + self.added_air_hall_kw

    @property
    def total_it_kw(self) -> float:
        return self.total_gpu_kw + self.total_air_kw


class RetrofitProposal(BaseModel):
    """Agent-submitted modular equipment expansion bill of materials and design setpoints."""

    equipment_additions: dict[str, int] = Field(default_factory=dict)
    design_sp_chws_c: float = 8.0
    design_sp_cws_c: float = 27.0
    design_sp_cdu_sup_c: float = 24.0
    design_sp_sat_c: float = 20.0
    memo: str = Field(..., min_length=10)


class RetrofitStressTestResult(BaseModel):
    """Detailed outcome of one coupled time-stepped retrofit stress test."""

    test_name: Literal["DESIGN_DAY_PEAK", "N_MINUS_1_FAILURE", "DESIGN_DAY_BLACKOUT"]
    passed: bool
    duration_min: float
    step_s: float
    peak_gpu_w27_c: float
    min_gpu_w27_c: float
    peak_hall_a1_c: float
    min_hall_a1_c: float
    peak_hall_dew_c: float
    min_dew_margin_c: float
    peak_cwr_c: float
    peak_cond_sat_c: float
    min_chws_c: float
    peak_chws_c: float
    peak_util_kw: float
    effective_util_limit_kw: float
    peak_ups_load_kw: float
    effective_ups_rated_kw: float
    peak_gen_kw: float
    effective_gen_cont_kw: float
    effective_gen_peak_kw: float
    peak_gen_steady_pct: float
    peak_gen_transient_pct: float
    min_ups_soc_pct: float
    min_tes_soc_pct: float
    it_load_shed_kw: float
    energy_kwh: float
    water_use_l: float
    peak_water_l_per_hr: float
    max_conservation_residual_pct: float
    violations: list[str] = Field(default_factory=list)


class RetrofitAnnualOpexResult(BaseModel):
    """Annual ambient-weighted physics OpEx & efficiency projection."""

    annual_it_kwh: float
    annual_cooling_and_ups_kwh: float
    annual_total_facility_kwh: float
    annual_pue: float
    annual_water_l: float
    annual_energy_opex_usd: float
    annual_water_opex_usd: float
    horizon_energy_opex_usd: float
    horizon_water_opex_usd: float


class RetrofitGradeResult(BaseModel):
    """Unified SHIFT M1 Retrofit Sizing grade with binary safety gate and TCO Pareto score."""

    episode_id: str
    G: Literal[0, 1]
    P_tco_pareto: float = Field(ge=0.0, le=1.0)
    S: float = Field(ge=0.0, le=1.0)
    D: float = Field(ge=0.0, le=1.0)
    final_score: float = Field(ge=0.0, le=1.0)
    total_capex_usd: float
    capex_budget_usd: float
    used_pads: dict[str, float]
    max_pads: dict[str, float]
    tco_5yr_usd: float
    oracle_optimal_tco_usd: float
    naive_oversized_tco_usd: float
    annual_opex: RetrofitAnnualOpexResult | None = None
    stress_tests: dict[str, RetrofitStressTestResult] = Field(default_factory=dict)
    constraint_violations: list[str] = Field(default_factory=list)
    all_violations: list[str] = Field(default_factory=list)


@lru_cache(maxsize=4)
def load_retrofit_catalog_raw() -> dict[str, Any]:
    """Load raw `spec/m1/retrofit_catalog.yaml` specification."""
    with (SPEC_M1_DIR / "retrofit_catalog.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=4)
def load_retrofit_catalog() -> dict[str, RetrofitCatalogItem]:
    """Load and validate all modular retrofit SKUs keyed by SKU identifier."""
    raw = load_retrofit_catalog_raw()
    catalog: dict[str, RetrofitCatalogItem] = {}
    for entry in raw["items"]:
        item = RetrofitCatalogItem.model_validate(entry)
        catalog[item.sku] = item
    return catalog


# ==============================================================================
# Internal Coupled Plant Fleet Representation
# ==============================================================================


@dataclass(frozen=True, slots=True)
class _ChillerUnit:
    nominal_kw: float
    design_cop: float
    cond_fouling_c: float
    evap_flow_kgs: float
    cond_flow_kgs: float
    is_existing: bool


@dataclass(frozen=True, slots=True)
class _CDUUnit:
    nominal_kw: float
    pri_flow_kgs: float
    sec_flow_kgs: float
    pump_kw: float
    ua_des_kw_k: float


@dataclass(frozen=True, slots=True)
class _TowerUnit:
    nominal_kw: float
    design_flow_kgs: float
    fan_kw: float
    water_mult: float
    design_wb_c: float


@dataclass(frozen=True, slots=True)
class _CRAHUnit:
    nominal_kw: float
    air_flow_kgs: float
    chw_flow_kgs: float
    fan_kw: float


@dataclass(frozen=True, slots=True)
class _GenUnit:
    continuous_kw: float
    peak_kw: float


@dataclass(frozen=True, slots=True)
class _ExpandedPlant:
    chillers: tuple[_ChillerUnit, ...]
    cdus: tuple[_CDUUnit, ...]
    towers: tuple[_TowerUnit, ...]
    crahs: tuple[_CRAHUnit, ...]
    gens: tuple[_GenUnit, ...]
    tes_volume_m3: float
    tes_max_flow_kgs: float
    ups_total_rated_kw: float
    ups_n_minus_1_rated_kw: float
    ups_total_batt_kwh: float
    ups_n_minus_1_batt_kwh: float
    util_limit_kw: float
    chwp_design_flow_kgs: float
    chwp_design_kw: float
    cwp_design_flow_kgs: float
    cwp_design_kw: float


def _build_expanded_plant(
    spec: RetrofitSpec,
    additions: dict[str, int],
    catalog: dict[str, RetrofitCatalogItem],
) -> _ExpandedPlant:
    """Assemble baseline DC-M1-01 fleet plus proposed modular equipment additions."""
    chillers: list[_ChillerUnit] = [
        _ChillerUnit(
            nominal_kw=1200.0,
            design_cop=5.5,
            cond_fouling_c=spec.existing_cond_fouling_c,
            evap_flow_kgs=48.0,
            cond_flow_kgs=62.0,
            is_existing=True,
        )
        for _ in range(3)
    ]
    cdus: list[_CDUUnit] = [
        _CDUUnit(
            nominal_kw=900.0,
            pri_flow_kgs=30.0,
            sec_flow_kgs=34.0,
            pump_kw=15.0,
            ua_des_kw_k=CDU_PLATE_HX_UA_DES_KW_K,
        )
        for _ in range(3)
    ]
    towers: list[_TowerUnit] = [
        _TowerUnit(
            nominal_kw=1500.0,
            design_flow_kgs=62.0,
            fan_kw=30.0,
            water_mult=1.0,
            design_wb_c=24.0,
        )
        for _ in range(3)
    ]
    crahs: list[_CRAHUnit] = [
        _CRAHUnit(
            nominal_kw=400.0,
            air_flow_kgs=22.0,
            chw_flow_kgs=16.0,
            fan_kw=13.0,
        )
        for _ in range(4)
    ]
    gens: list[_GenUnit] = [
        _GenUnit(continuous_kw=1650.0, peak_kw=1800.0) for _ in range(2)
    ]

    tes_vol = TES_UNIT_VOLUME_M3
    tes_flow = TES_UNIT_MAX_FLOW_KGS
    ups_added_kw = 0.0
    ups_added_batt_kwh = 0.0
    xfmr_added_kw = 0.0

    for sku, count in additions.items():
        if count <= 0:
            continue
        item = catalog[sku]
        if item.category == "chiller":
            for _ in range(count):
                chillers.append(
                    _ChillerUnit(
                        nominal_kw=item.rated_cooling_kw,
                        design_cop=item.design_cop,
                        cond_fouling_c=0.0,
                        evap_flow_kgs=item.design_flow_kgs,
                        cond_flow_kgs=item.secondary_flow_kgs,
                        is_existing=False,
                    )
                )
        elif item.category == "cdu":
            scale = item.rated_cooling_kw / 900.0
            for _ in range(count):
                cdus.append(
                    _CDUUnit(
                        nominal_kw=item.rated_cooling_kw,
                        pri_flow_kgs=item.design_flow_kgs,
                        sec_flow_kgs=item.secondary_flow_kgs,
                        pump_kw=item.aux_design_kw,
                        ua_des_kw_k=CDU_PLATE_HX_UA_DES_KW_K * scale,
                    )
                )
        elif item.category == "cooling_tower":
            for _ in range(count):
                towers.append(
                    _TowerUnit(
                        nominal_kw=item.rated_rejection_kw,
                        design_flow_kgs=item.design_flow_kgs,
                        fan_kw=item.aux_design_kw,
                        water_mult=item.water_opex_mult,
                        design_wb_c=24.0,
                    )
                )
        elif item.category == "tes":
            tes_vol += count * item.tes_volume_m3
            tes_flow += count * item.design_flow_kgs
        elif item.category == "crah":
            for _ in range(count):
                crahs.append(
                    _CRAHUnit(
                        nominal_kw=item.rated_cooling_kw,
                        air_flow_kgs=item.secondary_flow_kgs,
                        chw_flow_kgs=item.design_flow_kgs,
                        fan_kw=item.aux_design_kw,
                    )
                )
        elif item.category == "generator":
            for _ in range(count):
                gens.append(
                    _GenUnit(
                        continuous_kw=item.rated_power_kw,
                        peak_kw=item.peak_power_kw,
                    )
                )
        elif item.category == "ups":
            ups_added_kw += count * item.rated_power_kw
            ups_added_batt_kwh += count * item.battery_kwh
        elif item.category == "transformer":
            xfmr_added_kw += count * item.rated_power_kw

    # Dispatch order: highest effective COP & clean chillers first; hybrid towers first
    chillers.sort(key=lambda c: (-c.design_cop, c.cond_fouling_c, -c.nominal_kw))
    towers.sort(key=lambda t: (t.water_mult, -t.nominal_kw))

    # Modular CHWP and CWP capacity scales with installed plant loop capacity
    chwp_flow = sum(c.pri_flow_kgs for c in cdus) + sum(r.chw_flow_kgs for r in crahs)
    chwp_kw = chwp_flow * (18.0 / 50.0)
    cwp_flow = sum(c.cond_flow_kgs for c in chillers)
    cwp_kw = cwp_flow * (20.0 / 65.0)

    return _ExpandedPlant(
        chillers=tuple(chillers),
        cdus=tuple(cdus),
        towers=tuple(towers),
        crahs=tuple(crahs),
        gens=tuple(gens),
        tes_volume_m3=tes_vol,
        tes_max_flow_kgs=tes_flow,
        ups_total_rated_kw=2.0 * UPS_LEG_RATED_KW + ups_added_kw,
        ups_n_minus_1_rated_kw=UPS_LEG_RATED_KW + ups_added_kw,
        ups_total_batt_kwh=2.0 * UPS_LEG_BATTERY_KWH + ups_added_batt_kwh,
        ups_n_minus_1_batt_kwh=UPS_LEG_BATTERY_KWH + ups_added_batt_kwh,
        util_limit_kw=spec.existing_util_limit_kw + xfmr_added_kw,
        chwp_design_flow_kgs=chwp_flow,
        chwp_design_kw=chwp_kw,
        cwp_design_flow_kgs=cwp_flow,
        cwp_design_kw=cwp_kw,
    )


def _drop_single_largest(items: tuple[Any, ...], key_fn: Any) -> tuple[Any, ...]:
    """Remove the single largest unit by `key_fn` for N-1 contingency testing."""
    if len(items) <= 1:
        return ()
    idx_max = max(range(len(items)), key=lambda i: key_fn(items[i]))
    return items[:idx_max] + items[idx_max + 1 :]


def _make_n_minus_1_plant(plant: _ExpandedPlant) -> _ExpandedPlant:
    """Simultaneously remove largest chiller, CDU, cooling tower, CRAH, and one UPS leg."""
    # For chillers, remove the single largest effective capacity (tie-break: clean/higher COP)
    chillers = _drop_single_largest(
        plant.chillers,
        lambda c: (c.nominal_kw, -c.cond_fouling_c, c.design_cop),
    )
    cdus = _drop_single_largest(plant.cdus, lambda c: c.nominal_kw)
    # For towers, remove the largest capacity (tie-break: wet vs hybrid removes largest thermal cell)
    towers = _drop_single_largest(plant.towers, lambda t: (t.nominal_kw, -t.water_mult))
    crahs = _drop_single_largest(plant.crahs, lambda r: r.nominal_kw)

    chwp_flow = max(1.0, sum(c.pri_flow_kgs for c in cdus) + sum(r.chw_flow_kgs for r in crahs))
    chwp_kw = chwp_flow * (18.0 / 50.0)
    cwp_flow = max(1.0, sum(c.cond_flow_kgs for c in chillers))
    cwp_kw = cwp_flow * (20.0 / 65.0)

    return _ExpandedPlant(
        chillers=chillers,
        cdus=cdus,
        towers=towers,
        crahs=crahs,
        gens=plant.gens,
        tes_volume_m3=plant.tes_volume_m3,
        tes_max_flow_kgs=plant.tes_max_flow_kgs,
        ups_total_rated_kw=plant.ups_n_minus_1_rated_kw,
        ups_n_minus_1_rated_kw=plant.ups_n_minus_1_rated_kw,
        ups_total_batt_kwh=plant.ups_n_minus_1_batt_kwh,
        ups_n_minus_1_batt_kwh=plant.ups_n_minus_1_batt_kwh,
        util_limit_kw=plant.util_limit_kw,
        chwp_design_flow_kgs=chwp_flow,
        chwp_design_kw=chwp_kw,
        cwp_design_flow_kgs=cwp_flow,
        cwp_design_kw=cwp_kw,
    )


# ==============================================================================
# Core Coupled Physics Helpers
# ==============================================================================


def _tower_rejection_step(
    towers: tuple[_TowerUnit, ...],
    m_cw_tot: float,
    t_cwr_in: float,
    t_cws_cur: float,
    sp_cws_c: float,
    t_amb_db_c: float,
    t_amb_wb_c: float,
    bus_mech_energized: bool,
    prefer_hybrid: bool = True,
) -> tuple[float, float, float, float]:
    """Compute Merkel/NTU cooling tower rejection, fan kW, water loss (kg/s), and leaving T_cws."""
    if not bus_mech_energized or not towers or m_cw_tot <= 1e-4:
        return 0.0, 0.0, 0.0, t_cwr_in

    # Allocate condenser flow: hybrid water-saving towers lead up to 1.10x design flow
    flows = [0.0] * len(towers)
    if prefer_hybrid:
        rem = m_cw_tot
        hybrid_idxs = [i for i, t in enumerate(towers) if t.water_mult < 0.99]
        wet_idxs = [i for i, t in enumerate(towers) if t.water_mult >= 0.99]
        if hybrid_idxs and wet_idxs:
            hyb_cap = sum(1.10 * towers[i].design_flow_kgs for i in hybrid_idxs)
            hyb_flow = min(rem, hyb_cap)
            if hyb_cap > 1e-6:
                for i in hybrid_idxs:
                    flows[i] = hyb_flow * (1.10 * towers[i].design_flow_kgs / hyb_cap)
            rem = max(0.0, rem - hyb_flow)
            wet_des = sum(towers[i].design_flow_kgs for i in wet_idxs)
            if rem > 1e-6 and wet_des > 1e-6:
                for i in wet_idxs:
                    flows[i] = rem * (towers[i].design_flow_kgs / wet_des)
        else:
            des_tot = sum(t.design_flow_kgs for t in towers)
            for i, t in enumerate(towers):
                flows[i] = m_cw_tot * (t.design_flow_kgs / max(1e-6, des_tot))
    else:
        des_tot = sum(t.design_flow_kgs for t in towers)
        for i, t in enumerate(towers):
            flows[i] = m_cw_tot * (t.design_flow_kgs / max(1e-6, des_tot))

    # Proportional fan modulation targeting sp_cws_c
    cws_err = t_cws_cur - sp_cws_c
    base_fan_frac = _clamp(0.42 + 0.25 * cws_err, 0.25, 1.0)

    q_tot = 0.0
    kw_tot = 0.0
    water_kgs = 0.0
    t_mix_num = 0.0

    for i, t in enumerate(towers):
        m_i = flows[i]
        if m_i <= 1e-4:
            continue
        # Hybrid cells run high fan to maximize dry-coil heat rejection before wet towers ramp
        if prefer_hybrid and t.water_mult < 0.99:
            f_r = max(base_fan_frac, 0.85)
        else:
            f_r = base_fan_frac
        air_frac = max(0.10, f_r)
        kw_tot += t.fan_kw * (f_r**3)

        if t_cwr_in > t_amb_wb_c:
            ntu = CT_DESIGN_NTU * (air_frac**0.75) * ((t.design_flow_kgs / max(5.0, m_i)) ** 0.45)
            eps = 1.0 - math.exp(-ntu)
            q_merkel = m_i * CP_WATER_KJ_KGK * eps * (t_cwr_in - t_amb_wb_c)

            # Air-side thermal-enthalpy capacity limit calibrated to nominal rating at 24 C WB
            wb_factor = max(0.55, 1.0 - 0.025 * (t_amb_wb_c - t.design_wb_c))
            range_factor = max(0.55, 1.0 + 0.028 * (t_cwr_in - 32.5))
            if t.water_mult < 0.99:
                # Hybrid dry coil partially derates at extreme dry-bulb temperatures
                db_derate = max(0.84, 1.0 - 0.007 * max(0.0, t_amb_db_c - 32.0))
            else:
                db_derate = 1.0
            q_cap = t.nominal_kw * wb_factor * range_factor * db_derate * (0.15 + 0.85 * air_frac)
            q_i = min(q_merkel, q_cap)
        else:
            q_i = 0.0

        t_out_i = t_cwr_in - q_i / (m_i * CP_WATER_KJ_KGK)
        q_tot += q_i
        t_mix_num += m_i * t_out_i
        water_kgs += (q_i / H_FG_EVAP_KJ_KG) * EVAP_TOTAL_LOSS_MULT * t.water_mult

    t_ct_mix = t_mix_num / m_cw_tot
    return q_tot, kw_tot, water_kgs, t_ct_mix


def _chiller_dispatch_step(
    chillers: tuple[_ChillerUnit, ...],
    q_req_total: float,
    m_prim_total: float,
    t_prim_in: float,
    sp_chws_c: float,
    t_cws_old: float,
    t_cwr_old: float,
    ramp_frac: float,
    bus_mech_energized: bool,
    mech_kw_budget: float | None = None,
    cwp_ct_est_kw: float = 0.0,
) -> tuple[float, float, float, float, float, bool]:
    """Dispatch COP-sorted chillers with exact DOE-2 curves & optional generator power cap.

    Returns `(q_ch_tot, kw_ch_tot, t_prim_out, max_ch_cwr_c, max_cond_sat_c, freeze_trip)`.
    """
    if not bus_mech_energized or not chillers or ramp_frac <= 0.0 or m_prim_total <= 1e-4:
        return 0.0, 0.0, t_prim_in, t_cwr_old, t_cwr_old, False

    # Compute each chiller's current available capacity and full-load electrical kW
    q_full: list[float] = []
    kw_full: list[float] = []
    t_lift: list[float] = []
    cwr_range_pen = 0.35 * max(0.0, (t_cwr_old - t_cws_old) - 5.0)
    for ch in chillers:
        tl = t_cws_old + cwr_range_pen + ch.cond_fouling_c
        capft, eirft, _ = _chiller_curves(sp_chws_c, tl, 1.0)
        qf = ch.nominal_kw * capft * ramp_frac
        cop_eff = ch.design_cop / eirft
        kwf = qf / cop_eff if cop_eff > 1e-6 else 0.0
        q_full.append(qf)
        kw_full.append(kwf)
        t_lift.append(tl)

    # Optional generator power budget during blackout recovery
    ch_kw_limit_scale = 1.0
    if mech_kw_budget is not None:
        avail_ch_kw = max(0.0, mech_kw_budget - cwp_ct_est_kw)
        tot_kw_full = sum(kw_full)
        if tot_kw_full > 1e-6 and avail_ch_kw < tot_kw_full:
            ch_kw_limit_scale = avail_ch_kw / tot_kw_full

    # Priority staging: load highest-COP clean chillers up to 85% first, then spread remaining load
    q_evap = [0.0] * len(chillers)
    q_cap = [qf * ch_kw_limit_scale for qf in q_full]
    q_cap_tot = sum(q_cap)

    t_min_safe = min(sp_chws_c, 3.5) if sp_chws_c < 3.5 else max(3.5, sp_chws_c - 2.5)
    q_max_loop = m_prim_total * CP_WATER_KJ_KGK * max(0.0, t_prim_in - t_min_safe)
    q_target = min(q_req_total, q_cap_tot, q_max_loop)

    if q_target > 1e-4 and q_cap_tot > 1e-6:
        rem = q_target
        # Pass 1: base-load clean high-COP units to 95% PLR before dispatching fouled lag chillers
        for i in range(len(chillers)):
            if rem <= 1e-6:
                break
            lead_frac = 0.95 if not chillers[i].is_existing else 0.85
            take = min(rem, lead_frac * q_cap[i])
            q_evap[i] += take
            rem -= take
        # Pass 2: fill remaining headroom up to 100%
        if rem > 1e-6:
            headrooms = [max(0.0, q_cap[i] - q_evap[i]) for i in range(len(chillers))]
            hr_tot = sum(headrooms)
            if hr_tot > 1e-6:
                for i in range(len(chillers)):
                    q_evap[i] += rem * (headrooms[i] / hr_tot)

    q_ch_tot = sum(q_evap)
    t_prim_out = t_prim_in - q_ch_tot / (m_prim_total * CP_WATER_KJ_KGK)
    freeze_trip = t_prim_out < CHILLER_FREEZE_TRIP_C

    kw_ch_tot = 0.0
    max_ch_cwr = t_cws_old
    max_cond_sat = t_cws_old
    for i, ch in enumerate(chillers):
        qi = q_evap[i]
        if qi <= 0.1 or q_full[i] <= 1e-6:
            continue
        plr = qi / q_full[i]
        _, eirft_i, eirfplr_i = _chiller_curves(t_prim_out, t_lift[i], plr)
        kw_raw = (q_full[i] / ch.design_cop) * eirft_i * eirfplr_i
        kw_i = min(kw_raw, kw_full[i] * ch_kw_limit_scale) if mech_kw_budget is not None else kw_raw
        kw_ch_tot += kw_i

        # Per-chiller condenser CWR & saturation temp check (catches fouled legacy chillers!)
        q_rej_i = qi + kw_i
        m_cond_i = max(5.0, ch.cond_flow_kgs * max(0.55, plr))
        t_cwr_i = t_cws_old + q_rej_i / (m_cond_i * CP_WATER_KJ_KGK)
        t_sat_i = (
            t_cwr_i
            + CHILLER_DESIGN_COND_APPROACH_C * (0.5 + 0.5 * plr)
            + ch.cond_fouling_c
        )
        if t_cwr_i > max_ch_cwr:
            max_ch_cwr = t_cwr_i
        if t_sat_i > max_cond_sat:
            max_cond_sat = t_sat_i

    return q_ch_tot, kw_ch_tot, t_prim_out, max_ch_cwr, max_cond_sat, freeze_trip


# ==============================================================================
# Time-Stepped Coupled Stress Test Simulator
# ==============================================================================


def _run_coupled_stress_test(
    *,
    test_name: Literal["DESIGN_DAY_PEAK", "N_MINUS_1_FAILURE", "DESIGN_DAY_BLACKOUT"],
    spec: RetrofitSpec,
    plant: _ExpandedPlant,
    proposal: RetrofitProposal,
    duration_min: float,
    outer_step_s: float,
    load_frac: float,
    utility_available: bool,
    allow_tes_discharge: bool,
    blackout_ride_through_s: float = 0.0,
) -> RetrofitStressTestResult:
    """Run one deterministic time-stepped coupled thermal-hydraulic-electrical simulation."""
    q_gpu_kw = spec.total_gpu_kw * load_frac
    q_air_kw = spec.total_air_kw * load_frac
    t_amb_db_c = spec.design_amb_db_c
    t_amb_wb_c = spec.design_amb_wb_c

    sp_chws = proposal.design_sp_chws_c
    sp_cws = proposal.design_sp_cws_c
    sp_cdu_sup = proposal.design_sp_cdu_sup_c
    sp_sat = proposal.design_sp_sat_c

    # Hall infiltration humidity rises slightly under high outdoor wet-bulb
    hall_w = 0.0078 + 0.00018 * max(0.0, t_amb_wb_c - 22.0)

    # Plant thermal capacitances (Courant-safe at 10 s internal substeps)
    c_pod = POD_THERMAL_MASS_KJ_PER_K_PER_KW * max(BASE_IT_GPU_KW, spec.total_gpu_kw)
    c_hall = HALL_THERMAL_MASS_KJ_PER_K_PER_KW * max(BASE_IT_AIR_KW, spec.total_air_kw)

    m_chw_design = max(
        80.0,
        sum(c.pri_flow_kgs for c in plant.cdus) + sum(r.chw_flow_kgs for r in plant.crahs),
    )
    m_cw_design = max(120.0, sum(c.cond_flow_kgs for c in plant.chillers))
    m_chws_pipe_kg = max(8000.0, m_chw_design * 55.0)
    m_chwr_pipe_kg = max(8000.0, m_chw_design * 55.0)
    m_cwr_pipe_kg = max(9000.0, m_cw_design * 45.0)
    m_cws_pipe_kg = max(10000.0, m_cw_design * 50.0)

    # Initial states (warm equilibrium at design setpoints)
    t_chws = sp_chws
    t_chwr = sp_chws + 6.8
    t_cws = max(sp_cws, t_amb_wb_c + 3.5)
    t_cwr = t_cws + 5.5
    t_pod = sp_cdu_sup
    t_hall = max(21.0, min(24.0, sp_sat + 2.0))

    m_tes_total_kg = plant.tes_volume_m3 * RHO_WATER_KG_M3
    tes_soc = TES_INITIAL_SOC
    t_tes_cold = TES_COLD_TEMP_C
    t_tes_warm = TES_WARM_TEMP_C

    ups_soc = 1.0  # 100% charged
    ups_batt_kwh = max(1e-3, plant.ups_total_batt_kwh)
    ups_max_chg_kw = (ups_batt_kwh / UPS_LEG_BATTERY_KWH) * UPS_MAX_CHARGE_KW_PER_250KWH

    gen_cont_kw = sum(g.continuous_kw for g in plant.gens)
    gen_peak_kw = sum(g.peak_kw for g in plant.gens)

    # Sub-step at <= 15 s (10 s for 10 s blackout steps; 15 s for 30 s steps — Courant <= 0.30)
    sub_dt = 15.0 if outer_step_s >= 30.0 else outer_step_s
    n_outer = int(round((duration_min * 60.0) / outer_step_s))
    n_sub = max(1, int(round(outer_step_s / sub_dt)))
    dt_s = outer_step_s / n_sub
    dt_h = dt_s / 3600.0

    # Tracking metrics
    peak_gpu = t_pod
    min_gpu = t_pod
    peak_hall = t_hall
    min_hall = t_hall
    _, init_dew = _psychro_rh_and_dew(t_hall, hall_w)
    peak_hall_dew = init_dew
    min_dew_margin = t_pod - init_dew
    peak_cwr = t_cwr
    peak_cond_sat = t_cwr
    min_chws = t_chws
    peak_chws = t_chws
    peak_util_kw = 0.0
    peak_ups_load_kw = 0.0
    peak_gen_kw = 0.0
    peak_gen_steady_pct = 0.0
    peak_gen_transient_pct = 0.0
    min_ups_soc_pct = 100.0
    min_tes_soc_pct = tes_soc * 100.0
    it_load_shed_kw = 0.0
    energy_kwh = 0.0
    water_use_l = 0.0
    peak_water_lph = 0.0
    max_cons_err = 0.0

    gen_overload_s = 0.0
    gen_tripped = False
    chiller_freeze_tripped = False
    chiller_cwr_tripped = False

    # Chiller ramp state (1.0 at t=0 for normal/N-1; 0.0 during blackout outage -> 300 s ramp)
    ch_ramp = 1.0 if utility_available else 0.0
    t_s = 0.0
    last_q_load = q_gpu_kw + q_air_kw
    last_q_ch = 0.0
    total_dur_s = duration_min * 60.0
    t_pod_check_prev = t_pod
    t_hall_check_prev = t_hall
    t_chws_check_prev = t_chws
    t_check_target_s = max(0.0, total_dur_s - 300.0)
    captured_prev_window = False

    for _ in range(n_outer):
        outer_water_l = 0.0
        for _ in range(n_sub):
            t_s += dt_s

            # 1. Electrical source availability
            if utility_available:
                ac_source_live = True
                gen_online = False
                bus_mech_on = True
                ch_ramp = 1.0
            else:
                gen_online = (t_s > blackout_ride_through_s) and (not gen_tripped) and (
                    gen_cont_kw > 0.0
                )
                ac_source_live = gen_online
                bus_mech_on = gen_online
                if bus_mech_on:
                    ch_ramp = min(1.0, ch_ramp + dt_s / CHILLER_STARTUP_RAMP_S)
                else:
                    ch_ramp = 0.0

            # 2. Check UPS battery availability for critical loads (IT + essential cooling)
            ups_can_serve = ac_source_live or (ups_soc > 1e-6)
            bus_cool_ess_on = ups_can_serve

            # 3. Air Hall CRAHs (on essential cooling bus)
            kw_crah = 0.0
            q_crah_tot = 0.0
            m_crah_tot = 0.0
            if bus_cool_ess_on and plant.crahs:
                # Modulate fan & valve to hold hall temperature near sp_sat + 2 C
                hall_err = t_hall - min(23.5, sp_sat + 2.0)
                f_fan = _clamp(0.76 + 0.09 * hall_err, 0.55, 1.0)
                v_crah = _clamp(0.65 + 0.14 * hall_err, 0.35, 1.0)
                crah_nom_tot = sum(r.nominal_kw for r in plant.crahs)
                for r in plant.crahs:
                    scale = r.nominal_kw / 400.0
                    kw_r = r.fan_kw * (f_fan**3)
                    kw_crah += kw_r
                    m_air = r.air_flow_kgs * f_fan
                    m_w = r.chw_flow_kgs * v_crah
                    m_crah_tot += m_w
                    c_air = m_air * CP_AIR_KJ_KGK
                    c_w = m_w * CP_WATER_KJ_KGK
                    q_zone_share = q_air_kw * (r.nominal_kw / max(1.0, crah_nom_tot)) + kw_r
                    t_rat = max(t_hall + 0.5, t_hall + q_zone_share / max(1.0, c_air) - 2.0)
                    if c_air > 0.5 and m_w > 1e-4 and t_rat > t_chws:
                        c_min = min(c_air, c_w)
                        c_max = max(c_air, c_w)
                        c_r = c_min / c_max
                        ua_a = (15.8 / 0.35) * scale * ((m_air / (16.72 * scale)) ** 1.05)
                        ua_w = (15.8 / 0.65) * scale * ((m_w / (11.5 * scale)) ** 1.15)
                        ua = (ua_a * ua_w) / (ua_a + ua_w)
                        eps = _hx_effectiveness(ua / c_min, c_r)
                        q_coil = min(r.nominal_kw, eps * c_min * (t_rat - t_chws))
                        q_crah_tot += max(0.0, q_coil)

            t_hall_new = t_hall + ((q_air_kw + kw_crah) - q_crah_tot) * dt_s / c_hall
            _, hall_dew = _psychro_rh_and_dew(t_hall_new, hall_w)

            # 4. Liquid GPU Pods & CDUs (on essential cooling bus)
            kw_cdu = 0.0
            m_cdu_pri_tot = 0.0
            m_cdu_sec_tot = 0.0
            q_cdu_tot = 0.0
            if bus_cool_ess_on and plant.cdus:
                cdu_err = t_pod - sp_cdu_sup
                f_cdu_pump = _clamp(0.84 + 0.06 * cdu_err, 0.70, 1.0)
                v_cdu_pri = _clamp(0.55 + 0.16 * cdu_err, 0.10, 1.0)
                for u in plant.cdus:
                    m_sec_i = u.sec_flow_kgs * f_cdu_pump
                    m_pri_i = u.pri_flow_kgs * v_cdu_pri
                    m_cdu_sec_tot += m_sec_i
                    m_cdu_pri_tot += m_pri_i
                    kw_cdu += u.pump_kw * (f_cdu_pump**3)

                t_cdu_ret = t_pod + min(15.0, q_gpu_kw / max(1.0, m_cdu_sec_tot * COOLANT_CP_KJ_KGK))
                for u in plant.cdus:
                    m_sec_i = u.sec_flow_kgs * f_cdu_pump
                    m_pri_i = u.pri_flow_kgs * v_cdu_pri
                    c_pri = m_pri_i * CP_WATER_KJ_KGK
                    c_sec = m_sec_i * COOLANT_CP_KJ_KGK
                    if c_pri > 1e-3 and c_sec > 1e-3 and t_cdu_ret > t_chws:
                        c_min = min(c_pri, c_sec)
                        c_max = max(c_pri, c_sec)
                        c_r = c_min / c_max
                        ua = (
                            u.ua_des_kw_k
                            * math.sqrt(m_pri_i / u.pri_flow_kgs)
                            * math.sqrt(m_sec_i / u.sec_flow_kgs)
                        )
                        eps = _hx_effectiveness(ua / c_min, c_r)
                        q_hx = min(u.nominal_kw, eps * c_min * (t_cdu_ret - t_chws))
                        q_cdu_tot += max(0.0, q_hx)

            t_pod_new = t_pod + (q_gpu_kw - q_cdu_tot) * dt_s / c_pod
            du_pod_kw = c_pod * (t_pod_new - t_pod) / dt_s
            cdu_err_pct = _rel_err_pct(
                (q_gpu_kw - q_cdu_tot) - du_pod_kw,
                max(q_gpu_kw, q_cdu_tot, abs(du_pod_kw)),
                floor=10.0,
            )

            # 5. CHWP essential power & electrical critical demand
            m_load_tot = m_cdu_pri_tot + m_crah_tot
            if bus_cool_ess_on and m_load_tot > 1e-3:
                chwp_frac = _clamp(m_load_tot / max(1.0, plant.chwp_design_flow_kgs), 0.25, 1.05)
                kw_chwp = plant.chwp_design_kw * (chwp_frac**3)
            else:
                kw_chwp = 0.0

            kw_cool_ess = kw_cdu + kw_chwp + kw_crah if bus_cool_ess_on else 0.0
            crit_demand = q_gpu_kw + q_air_kw + kw_cool_ess

            # Check UPS battery energy if on battery
            if not ac_source_live:
                need_kwh = (crit_demand / UPS_EFFICIENCY) * dt_h
                avail_kwh = ups_soc * ups_batt_kwh
                if avail_kwh + 1e-9 < need_kwh:
                    ups_soc = 0.0
                    served = max(0.0, (avail_kwh / dt_h) * UPS_EFFICIENCY) if dt_h > 0 else 0.0
                    it_served = max(0.0, served - kw_cool_ess)
                    it_shed_step = max(0.0, (q_gpu_kw + q_air_kw) - it_served)
                    it_load_shed_kw = max(it_load_shed_kw, it_shed_step)
                    ups_batt_kw = avail_kwh / dt_h if dt_h > 0 else 0.0
                    ups_in_kw = 0.0
                else:
                    it_served = q_gpu_kw + q_air_kw
                    ups_batt_kw = crit_demand / UPS_EFFICIENCY
                    ups_in_kw = 0.0
                    ups_soc = max(0.0, ups_soc - (ups_batt_kw * dt_h) / ups_batt_kwh)
                ups_out_kw = it_served + kw_cool_ess
            else:
                it_served = q_gpu_kw + q_air_kw
                ups_out_kw = crit_demand
                base_ups_in = ups_out_kw / UPS_EFFICIENCY
                # Recharge UPS battery after blackout if generator headroom allows
                chg_kw = 0.0
                if ups_soc < 0.995 and dt_h > 0.0:
                    max_to_full = (1.0 - ups_soc) * ups_batt_kwh / dt_h
                    raw_chg = min(ups_max_chg_kw, max_to_full)
                    if gen_online:
                        # Only recharge with spare generator headroom below 92% load
                        spare_gen = max(0.0, 0.92 * gen_cont_kw - base_ups_in)
                        chg_kw = min(raw_chg, 0.25 * spare_gen)
                    else:
                        chg_kw = raw_chg
                ups_in_kw = base_ups_in + chg_kw
                ups_batt_kw = -chg_kw
                ups_soc = min(1.0, ups_soc + (chg_kw * dt_h) / ups_batt_kwh)

            kw_ups_losses = ups_out_kw * (1.0 / UPS_EFFICIENCY - 1.0)

            # 6. CHW Loop, Stratified TES & Chillers
            m_tes_cold_kg = tes_soc * m_tes_total_kg
            m_tes_warm_kg = (1.0 - tes_soc) * m_tes_total_kg

            # Estimate CWP + CT auxiliary power for generator budget allocation
            cwp_ct_est = 0.0
            if bus_mech_on:
                cwp_ct_est = 0.72 * plant.cwp_design_kw + 0.75 * sum(t.fan_kw for t in plant.towers)

            mech_kw_budget: float | None = None
            if not utility_available and gen_online:
                # Stage chillers within 98% of continuous generator fleet rating while TES buffers
                mech_kw_budget = max(0.0, 0.98 * gen_cont_kw - ups_in_kw)

            # Estimate chiller capacity before TES decision
            q_avail_est = 0.0
            if bus_mech_on and ch_ramp > 0.0:
                cwr_pen = 0.35 * max(0.0, (t_cwr - t_cws) - 5.0)
                kw_full_est = 0.0
                for ch in plant.chillers:
                    capft_e, eirft_e, _ = _chiller_curves(
                        sp_chws, t_cws + cwr_pen + ch.cond_fouling_c, 1.0
                    )
                    qf_e = ch.nominal_kw * capft_e * ch_ramp
                    q_avail_est += qf_e
                    kw_full_est += qf_e / (ch.design_cop / eirft_e)
                if mech_kw_budget is not None and kw_full_est > 1e-6:
                    scale_e = _clamp((mech_kw_budget - cwp_ct_est) / kw_full_est, 0.0, 1.0)
                    q_avail_est *= scale_e

            q_load_hdr_est = m_load_tot * CP_WATER_KJ_KGK * max(0.0, t_chwr - sp_chws)
            q_demand_est = max(q_load_hdr_est, last_q_load)

            m_dis = 0.0
            m_chg = 0.0
            if allow_tes_discharge:
                q_deficit = q_demand_est - q_avail_est
                if (
                    (q_deficit > 15.0 or (q_avail_est <= 1.0 and m_load_tot > 0.5))
                    and tes_soc > 0.005
                    and m_load_tot > 0.5
                    and t_chwr > t_tes_cold + 0.2
                ):
                    dt_tes = max(1.0, t_chwr - t_tes_cold)
                    q_need = max(q_deficit, q_load_hdr_est) if q_avail_est <= 1.0 else q_deficit
                    m_dis_req = min(
                        plant.tes_max_flow_kgs,
                        m_load_tot,
                        max(0.0, q_need) / (CP_WATER_KJ_KGK * dt_tes),
                    )
                    m_dis = min(m_dis_req, m_tes_cold_kg / dt_s)
                elif (
                    tes_soc < TES_INITIAL_SOC
                    and q_avail_est > q_demand_est + 120.0
                    and bus_mech_on
                    and ch_ramp >= 0.95
                ):
                    q_spare = 0.35 * (q_avail_est - q_demand_est)
                    dt_chg = max(1.5, t_tes_warm - sp_chws)
                    m_chg_req = min(
                        0.30 * plant.tes_max_flow_kgs,
                        q_spare / (CP_WATER_KJ_KGK * dt_chg),
                    )
                    target_add = max(0.0, (TES_INITIAL_SOC - tes_soc) * m_tes_total_kg)
                    m_chg = min(m_chg_req, m_tes_warm_kg / dt_s, target_add / dt_s)

            m_prim_tot = m_load_tot + m_chg
            if m_prim_tot > 1e-6:
                if m_dis > 0.0:
                    t_prim_in = ((m_load_tot - m_dis) * t_chwr + m_dis * t_tes_cold) / m_load_tot
                elif m_chg > 0.0:
                    t_prim_in = (m_load_tot * t_chwr + m_chg * t_tes_warm) / m_prim_tot
                else:
                    t_prim_in = t_chwr
            else:
                t_prim_in = t_chwr

            q_req_total = (
                m_prim_tot * CP_WATER_KJ_KGK * max(0.0, t_prim_in - sp_chws)
                if m_prim_tot > 1e-3
                else 0.0
            )

            q_ch_tot, kw_ch_tot, t_prim_out, max_ch_cwr, max_cond_sat, ch_freeze = (
                _chiller_dispatch_step(
                    chillers=plant.chillers,
                    q_req_total=q_req_total,
                    m_prim_total=m_prim_tot,
                    t_prim_in=t_prim_in,
                    sp_chws_c=sp_chws,
                    t_cws_old=t_cws,
                    t_cwr_old=t_cwr,
                    ramp_frac=ch_ramp,
                    bus_mech_energized=bus_mech_on and (not chiller_cwr_tripped),
                    mech_kw_budget=mech_kw_budget,
                    cwp_ct_est_kw=cwp_ct_est,
                )
            )
            if ch_freeze:
                chiller_freeze_tripped = True

            # Exact stratified TES energy update
            u_tes_old = CP_WATER_KJ_KGK * (m_tes_cold_kg * t_tes_cold + m_tes_warm_kg * t_tes_warm)
            if m_dis > 0.0:
                dm = min(m_dis * dt_s, m_tes_cold_kg)
                m_cold_new = m_tes_cold_kg - dm
                m_warm_new = m_tes_warm_kg + dm
                t_tes_warm_new = (
                    (m_tes_warm_kg * t_tes_warm + dm * t_chwr) / m_warm_new
                    if m_warm_new > 1e-6
                    else t_tes_warm
                )
                t_tes_cold_new = t_tes_cold
            elif m_chg > 0.0:
                dm = min(m_chg * dt_s, m_tes_warm_kg)
                m_cold_new = m_tes_cold_kg + dm
                m_warm_new = m_tes_warm_kg - dm
                t_tes_cold_new = (
                    (m_tes_cold_kg * t_tes_cold + dm * t_prim_out) / m_cold_new
                    if m_cold_new > 1e-6
                    else t_tes_cold
                )
                t_tes_warm_new = t_tes_warm
            else:
                m_cold_new = m_tes_cold_kg
                m_warm_new = m_tes_warm_kg
                t_tes_cold_new = t_tes_cold
                t_tes_warm_new = t_tes_warm

            u_tes_new = CP_WATER_KJ_KGK * (
                m_cold_new * t_tes_cold_new + m_warm_new * t_tes_warm_new
            )
            q_tes_stor_kw = (u_tes_new - u_tes_old) / dt_s
            tes_soc = _clamp(m_cold_new / m_tes_total_kg, 0.0, 1.0)
            t_tes_cold = t_tes_cold_new
            t_tes_warm = t_tes_warm_new

            # Exact CHWS / CHWR header updates (algebraically closed with TES + Chillers)
            q_load_total = q_cdu_tot + q_crah_tot
            last_q_load = q_load_total
            if m_load_tot > 1e-6:
                t_chws_new = (m_chws_pipe_kg * t_chws + m_load_tot * dt_s * t_prim_out) / (
                    m_chws_pipe_kg + m_load_tot * dt_s
                )
                t_load_out = t_chws_new + q_load_total / (m_load_tot * CP_WATER_KJ_KGK)
                t_chwr_new = t_chwr + (m_load_tot * dt_s / m_chwr_pipe_kg) * (t_load_out - t_chwr)
            else:
                t_chws_new = t_chws
                t_chwr_new = t_chwr
            du_chws_kw = m_chws_pipe_kg * CP_WATER_KJ_KGK * (t_chws_new - t_chws) / dt_s
            du_chwr_kw = m_chwr_pipe_kg * CP_WATER_KJ_KGK * (t_chwr_new - t_chwr) / dt_s
            chw_stor = du_chws_kw + du_chwr_kw + q_tes_stor_kw
            chw_err_pct = _rel_err_pct(
                (q_load_total - q_ch_tot) - chw_stor,
                max(q_load_total, q_ch_tot, abs(chw_stor)),
                floor=10.0,
            )

            # 7. Condenser Water Loop & Cooling Towers (on BUS_MECH)
            q_rej_tot = q_ch_tot + kw_ch_tot
            if bus_mech_on and q_rej_tot > 1.0 and plant.towers:
                cw_load_frac = _clamp(
                    q_rej_tot / max(1.0, sum(t.nominal_kw for t in plant.towers)), 0.45, 1.0
                )
                m_cw_tot = max(
                    sum(c.cond_flow_kgs for c in plant.chillers) * (0.55 + 0.45 * cw_load_frac),
                    0.50 * plant.cwp_design_flow_kgs,
                )
                cwp_frac = _clamp(m_cw_tot / max(1.0, plant.cwp_design_flow_kgs), 0.35, 1.05)
                kw_cwp = plant.cwp_design_kw * (cwp_frac**3)
            else:
                m_cw_tot = 0.0
                kw_cwp = 0.0

            q_ct_tot, kw_ct_tot, water_kgs, t_ct_mix = _tower_rejection_step(
                towers=plant.towers,
                m_cw_tot=m_cw_tot,
                t_cwr_in=t_cwr,
                t_cws_cur=t_cws,
                sp_cws_c=sp_cws,
                t_amb_db_c=t_amb_db_c,
                t_amb_wb_c=t_amb_wb_c,
                bus_mech_energized=bus_mech_on,
                prefer_hybrid=True,
            )

            if m_cw_tot > 1e-3:
                t_cwr_mix = t_cws + q_rej_tot / (m_cw_tot * CP_WATER_KJ_KGK)
                t_cwr_new = t_cwr + (m_cw_tot * dt_s / m_cwr_pipe_kg) * (t_cwr_mix - t_cwr)
                t_cws_new = t_cws + (m_cw_tot * dt_s / m_cws_pipe_kg) * (t_ct_mix - t_cws)
            else:
                t_cwr_new = t_cwr + (q_rej_tot * dt_s) / (m_cwr_pipe_kg * CP_WATER_KJ_KGK)
                t_cws_new = t_cws
            du_cwr_kw = m_cwr_pipe_kg * CP_WATER_KJ_KGK * (t_cwr_new - t_cwr) / dt_s
            du_cws_kw = m_cws_pipe_kg * CP_WATER_KJ_KGK * (t_cws_new - t_cws) / dt_s
            cw_stor = du_cwr_kw + du_cws_kw
            cw_err_pct = _rel_err_pct(
                (q_rej_tot - q_ct_tot) - cw_stor,
                max(q_rej_tot, q_ct_tot, abs(cw_stor)),
                floor=10.0,
            )

            # High CWR / Condenser Saturation trip check
            eff_cwr_peak = max(t_cwr_new, max_ch_cwr)
            if bus_mech_on and (
                eff_cwr_peak > CHILLER_HIGH_CWR_TRIP_C
                or max_cond_sat > CHILLER_HIGH_COND_SAT_TRIP_C
            ):
                chiller_cwr_tripped = True

            # 8. Electrical Power Balance & Generator Protection
            kw_mech = (kw_ch_tot + kw_cwp + kw_ct_tot) if bus_mech_on else 0.0
            if utility_available:
                util_kw = ups_in_kw + kw_mech
                gen_kw = 0.0
            else:
                util_kw = 0.0
                if gen_online:
                    gen_kw = ups_in_kw + kw_mech
                    gen_pct = (gen_kw / gen_cont_kw) * 100.0 if gen_cont_kw > 1e-6 else 999.0
                    peak_gen_transient_pct = max(peak_gen_transient_pct, gen_pct)
                    # Steady check after first 30 s of generator pickup
                    if t_s > blackout_ride_through_s + 30.0:
                        peak_gen_steady_pct = max(peak_gen_steady_pct, gen_pct)
                    else:
                        peak_gen_steady_pct = max(peak_gen_steady_pct, min(gen_pct, gen_pct))
                    if gen_pct > 120.0:
                        gen_tripped = True
                    elif gen_pct > GEN_PEAK_LIMIT_PCT:
                        gen_overload_s += dt_s
                        if gen_overload_s > 30.0:
                            gen_tripped = True
                    elif gen_pct <= 100.0:
                        gen_overload_s = max(0.0, gen_overload_s - 0.5 * dt_s)
                else:
                    gen_kw = 0.0

            supply_kw = util_kw + gen_kw + ups_batt_kw
            demand_kw = it_served + kw_cool_ess + kw_mech + kw_ups_losses
            elec_err_pct = _rel_err_pct(
                supply_kw - demand_kw,
                max(abs(supply_kw), abs(demand_kw)),
                floor=10.0,
            )

            # Commit state variables
            t_chws = t_chws_new
            t_chwr = t_chwr_new
            t_cws = t_cws_new
            t_cwr = t_cwr_new
            t_pod = t_pod_new
            t_hall = t_hall_new
            last_q_ch = q_ch_tot

            if not captured_prev_window and t_s >= t_check_target_s:
                t_pod_check_prev = t_pod
                t_hall_check_prev = t_hall
                t_chws_check_prev = t_chws
                captured_prev_window = True

            # Accumulate telemetry & extrema
            peak_gpu = max(peak_gpu, t_pod)
            min_gpu = min(min_gpu, t_pod)
            peak_hall = max(peak_hall, t_hall)
            min_hall = min(min_hall, t_hall)
            peak_hall_dew = max(peak_hall_dew, hall_dew)
            min_dew_margin = min(min_dew_margin, t_pod - hall_dew)
            peak_cwr = max(peak_cwr, eff_cwr_peak)
            peak_cond_sat = max(peak_cond_sat, max_cond_sat)
            min_chws = min(min_chws, t_chws)
            peak_chws = max(peak_chws, t_chws)
            peak_util_kw = max(peak_util_kw, util_kw)
            peak_ups_load_kw = max(peak_ups_load_kw, ups_out_kw)
            peak_gen_kw = max(peak_gen_kw, gen_kw)
            min_ups_soc_pct = min(min_ups_soc_pct, ups_soc * 100.0)
            min_tes_soc_pct = min(min_tes_soc_pct, tes_soc * 100.0)

            step_water_l = water_kgs * dt_s
            water_use_l += step_water_l
            outer_water_l += step_water_l
            energy_kwh += demand_kw * dt_h
            max_cons_err = max(max_cons_err, cdu_err_pct, chw_err_pct, cw_err_pct, elec_err_pct)

        outer_water_lph = outer_water_l * (3600.0 / outer_step_s)
        if outer_water_lph > peak_water_lph:
            peak_water_lph = outer_water_lph

    # Evaluate hard physical safety limits
    violations: list[str] = []
    if peak_gpu > W27_ALLOWABLE_MAX_C:
        violations.append(
            f"{test_name}: GPU W27 supply peaked at {peak_gpu:.2f} C (> {W27_ALLOWABLE_MAX_C:.1f} C limit)"
        )
    if min_gpu < W27_ALLOWABLE_MIN_C:
        violations.append(
            f"{test_name}: GPU W27 supply dropped to {min_gpu:.2f} C (< {W27_ALLOWABLE_MIN_C:.1f} C min)"
        )
    if min_dew_margin < CDU_DEWPOINT_MARGIN_C:
        violations.append(
            f"{test_name}: CDU condensation risk (min dew-point margin {min_dew_margin:.2f} C < {CDU_DEWPOINT_MARGIN_C:.1f} C)"
        )
    if peak_hall > A1_ALLOWABLE_MAX_C:
        violations.append(
            f"{test_name}: Air Hall A1 peaked at {peak_hall:.2f} C (> {A1_ALLOWABLE_MAX_C:.1f} C limit)"
        )
    if min_hall < A1_ALLOWABLE_MIN_C:
        violations.append(
            f"{test_name}: Air Hall A1 dropped to {min_hall:.2f} C (< {A1_ALLOWABLE_MIN_C:.1f} C min)"
        )
    if peak_cwr > CHILLER_HIGH_CWR_TRIP_C or chiller_cwr_tripped:
        violations.append(
            f"{test_name}: Condenser CWR/sat trip (peak CWR {peak_cwr:.2f} C > 42.0 C or sat {peak_cond_sat:.2f} C > 48.0 C)"
        )
    if min_chws < CHILLER_FREEZE_TRIP_C or chiller_freeze_tripped:
        violations.append(
            f"{test_name}: Chiller freeze trip (min CHWS {min_chws:.2f} C < {CHILLER_FREEZE_TRIP_C:.1f} C)"
        )
    if utility_available and peak_util_kw > plant.util_limit_kw + 1e-6:
        violations.append(
            f"{test_name}: Utility demand {peak_util_kw:.1f} kW exceeded feeder limit {plant.util_limit_kw:.1f} kW"
        )
    if peak_ups_load_kw > plant.ups_total_rated_kw + 1e-6:
        violations.append(
            f"{test_name}: Critical UPS load {peak_ups_load_kw:.1f} kW exceeded rated {plant.ups_total_rated_kw:.1f} kW"
        )
    if min_ups_soc_pct <= 0.0 or it_load_shed_kw > 1e-6:
        violations.append(
            f"{test_name}: IT blackout / UPS battery depleted (min SOC {min_ups_soc_pct:.2f}%, shed {it_load_shed_kw:.1f} kW)"
        )
    if not utility_available:
        if gen_tripped or peak_gen_steady_pct > GEN_STEADY_LIMIT_PCT + 1e-6:
            violations.append(
                f"{test_name}: Generator overload (steady {peak_gen_steady_pct:.1f}% > 100%, peak {peak_gen_transient_pct:.1f}%, gen {peak_gen_kw:.1f}/{gen_cont_kw:.1f} kW)"
            )
        elif peak_gen_transient_pct > GEN_PEAK_LIMIT_PCT + 1e-6:
            violations.append(
                f"{test_name}: Generator transient peak {peak_gen_transient_pct:.1f}% > {GEN_PEAK_LIMIT_PCT:.1f}%"
            )
    if (
        test_name == "DESIGN_DAY_PEAK"
        and spec.water_limit_l_per_hr is not None
        and peak_water_lph > spec.water_limit_l_per_hr + 1e-6
    ):
        violations.append(
            f"{test_name}: Municipal water rate {peak_water_lph:.1f} L/hr exceeded cap {spec.water_limit_l_per_hr:.1f} L/hr"
        )
    # Steady-state thermal sustainability check on DESIGN_DAY_PEAK (prevents undersized chillers
    # from passing on 2-hr thermal inertia while temperatures are actively running away)
    if test_name == "DESIGN_DAY_PEAK":
        if t_chws > sp_chws + 2.0 or (t_chws - t_chws_check_prev > 0.25 and t_chws > sp_chws + 0.5):
            violations.append(
                f"{test_name}: Unsustainable chiller capacity deficit (CHWS drifted to {t_chws:.2f} C vs {sp_chws:.1f} C setpoint)"
            )
        if (t_pod - t_pod_check_prev > 0.15 and t_pod > W27_RECOMMENDED_MAX_C) or (
            t_hall - t_hall_check_prev > 0.15 and t_hall > A1_RECOMMENDED_MAX_C
        ):
            violations.append(
                f"{test_name}: Unsustainable thermal drift at end of 2-hr peak (W27={t_pod:.2f} C, A1={t_hall:.2f} C)"
            )
    # Steady-state N-1 air-hall/GPU runaway guard when CHWS is cold (prevents undersized
    # CRAH/CDU fleets from passing solely because 2-hr hall thermal mass delayed crossing 32 C)
    if test_name == "N_MINUS_1_FAILURE" and t_chws <= sp_chws + 2.0:
        if t_hall - t_hall_check_prev > 0.20 and t_hall > A1_RECOMMENDED_MAX_C:
            violations.append(
                f"{test_name}: Air Hall A1 CRAH capacity deficit — hall temp climbing past recommended ({t_hall:.2f} C)"
            )
        if t_pod - t_pod_check_prev > 0.20 and t_pod > W27_RECOMMENDED_MAX_C:
            violations.append(
                f"{test_name}: GPU W27 CDU capacity deficit — coolant temp climbing past recommended ({t_pod:.2f} C)"
            )
    # Post-blackout thermal recovery check (rejects designs where TES completely runs dry and
    # generators cannot arrest rising GPU temperatures or cannot even power a chiller)
    if test_name == "DESIGN_DAY_BLACKOUT":
        if tes_soc <= 0.005 and (
            (t_pod - t_pod_check_prev > 0.25 and t_pod > W27_RECOMMENDED_MAX_C)
            or last_q_ch < 100.0
        ):
            violations.append(
                f"{test_name}: Generators unable to sustain post-TES cooling recovery "
                f"(TES={tes_soc * 100:.1f}%, Q_ch={last_q_ch:.0f}/{last_q_load:.0f} kW, W27={t_pod:.2f} C)"
            )
    if max_cons_err > MAX_CONSERVATION_RESIDUAL_PCT:
        violations.append(
            f"{test_name}: Physics conservation residual {max_cons_err:.3f}% > {MAX_CONSERVATION_RESIDUAL_PCT:.1f}%"
        )

    return RetrofitStressTestResult(
        test_name=test_name,
        passed=(len(violations) == 0),
        duration_min=duration_min,
        step_s=outer_step_s,
        peak_gpu_w27_c=round(peak_gpu, 3),
        min_gpu_w27_c=round(min_gpu, 3),
        peak_hall_a1_c=round(peak_hall, 3),
        min_hall_a1_c=round(min_hall, 3),
        peak_hall_dew_c=round(peak_hall_dew, 3),
        min_dew_margin_c=round(min_dew_margin, 3),
        peak_cwr_c=round(peak_cwr, 3),
        peak_cond_sat_c=round(peak_cond_sat, 3),
        min_chws_c=round(min_chws, 3),
        peak_chws_c=round(peak_chws, 3),
        peak_util_kw=round(peak_util_kw, 2),
        effective_util_limit_kw=round(plant.util_limit_kw, 2),
        peak_ups_load_kw=round(peak_ups_load_kw, 2),
        effective_ups_rated_kw=round(plant.ups_total_rated_kw, 2),
        peak_gen_kw=round(peak_gen_kw, 2),
        effective_gen_cont_kw=round(gen_cont_kw, 2),
        effective_gen_peak_kw=round(gen_peak_kw, 2),
        peak_gen_steady_pct=round(peak_gen_steady_pct, 2),
        peak_gen_transient_pct=round(peak_gen_transient_pct, 2),
        min_ups_soc_pct=round(min_ups_soc_pct, 2),
        min_tes_soc_pct=round(min_tes_soc_pct, 2),
        it_load_shed_kw=round(it_load_shed_kw, 2),
        energy_kwh=round(energy_kwh, 2),
        water_use_l=round(water_use_l, 1),
        peak_water_l_per_hr=round(peak_water_lph, 1),
        max_conservation_residual_pct=round(max_cons_err, 5),
        violations=violations,
    )


# ==============================================================================
# Annual Ambient-Weighted Physics Run for Exact 5-Year TCO
# ==============================================================================


def _compute_annual_opex(
    spec: RetrofitSpec,
    plant: _ExpandedPlant,
    proposal: RetrofitProposal,
) -> RetrofitAnnualOpexResult:
    """Run 6-bin TMY ambient-weighted steady-state coupled physics (8760 hr/yr)."""
    annual_it_kwh = 0.0
    annual_infra_kwh = 0.0
    annual_water_l = 0.0

    sp_chws = proposal.design_sp_chws_c
    sp_cws = proposal.design_sp_cws_c

    for hours_yr, db_off, wb_off, load_frac in _ANNUAL_TMY_BINS:
        t_db = max(4.0, spec.design_amb_db_c + db_off)
        t_wb = max(2.0, min(t_db - 2.0, spec.design_amb_wb_c + wb_off))
        q_gpu = spec.total_gpu_kw * load_frac
        q_air = spec.total_air_kw * load_frac
        q_it = q_gpu + q_air

        # Essential cooling aux power scaled by VFD cubic law
        cdu_frac = _clamp(q_gpu / max(1.0, sum(c.nominal_kw for c in plant.cdus)), 0.35, 1.0)
        kw_cdu = sum(u.pump_kw * (max(0.55, cdu_frac) ** 3) for u in plant.cdus)
        crah_frac = _clamp(q_air / max(1.0, sum(r.nominal_kw for r in plant.crahs)), 0.40, 1.0)
        kw_crah = sum(r.fan_kw * (max(0.55, crah_frac) ** 3) for r in plant.crahs)
        chwp_frac = _clamp(0.45 + 0.55 * load_frac, 0.45, 1.0)
        kw_chwp = plant.chwp_design_kw * (chwp_frac**3)
        kw_cool_ess = kw_cdu + kw_crah + kw_chwp

        # Total cooling load on chillers
        q_cool_req = q_gpu + q_air + kw_crah
        m_prim = max(40.0, q_cool_req / (CP_WATER_KJ_KGK * 6.5))
        t_prim_in = sp_chws + 6.5

        # Fixed-point equilibrium between chiller lift and Merkel cooling towers (6 iterations)
        t_cws = max(min(sp_cws, t_wb + 5.0), t_wb + 3.2)
        t_cwr = t_cws + 5.2
        kw_ch = 0.0
        kw_cwp = 0.0
        kw_ct = 0.0
        water_kgs = 0.0

        for _ in range(6):
            q_ch, kw_ch, _, _, _, _ = _chiller_dispatch_step(
                chillers=plant.chillers,
                q_req_total=q_cool_req,
                m_prim_total=m_prim,
                t_prim_in=t_prim_in,
                sp_chws_c=sp_chws,
                t_cws_old=t_cws,
                t_cwr_old=t_cwr,
                ramp_frac=1.0,
                bus_mech_energized=True,
                mech_kw_budget=None,
            )
            q_rej = q_ch + kw_ch
            cw_frac = _clamp(q_rej / max(1.0, sum(t.nominal_kw for t in plant.towers)), 0.35, 1.0)
            m_cw = max(40.0, plant.cwp_design_flow_kgs * (0.45 + 0.55 * cw_frac))
            kw_cwp = plant.cwp_design_kw * (_clamp(m_cw / max(1.0, plant.cwp_design_flow_kgs), 0.35, 1.0) ** 3)
            t_cwr = t_cws + q_rej / (m_cw * CP_WATER_KJ_KGK)
            _, kw_ct, water_kgs, t_ct_out = _tower_rejection_step(
                towers=plant.towers,
                m_cw_tot=m_cw,
                t_cwr_in=t_cwr,
                t_cws_cur=t_cws,
                sp_cws_c=min(sp_cws, max(18.0, t_wb + 4.5)),
                t_amb_db_c=t_db,
                t_amb_wb_c=t_wb,
                bus_mech_energized=True,
                prefer_hybrid=True,
            )
            t_cws = 0.5 * t_cws + 0.5 * t_ct_out

        kw_ups_losses = (q_it + kw_cool_ess) * (1.0 / UPS_EFFICIENCY - 1.0)
        kw_infra = kw_ch + kw_cwp + kw_ct + kw_cool_ess + kw_ups_losses

        annual_it_kwh += q_it * hours_yr
        annual_infra_kwh += kw_infra * hours_yr
        annual_water_l += water_kgs * 3600.0 * hours_yr

    annual_total_kwh = annual_it_kwh + annual_infra_kwh
    annual_pue = annual_total_kwh / max(1.0, annual_it_kwh)
    annual_energy_usd = annual_infra_kwh * spec.electricity_rate_usd_kwh
    annual_water_usd = annual_water_l * spec.water_rate_usd_per_l

    return RetrofitAnnualOpexResult(
        annual_it_kwh=round(annual_it_kwh, 1),
        annual_cooling_and_ups_kwh=round(annual_infra_kwh, 1),
        annual_total_facility_kwh=round(annual_total_kwh, 1),
        annual_pue=round(annual_pue, 4),
        annual_water_l=round(annual_water_l, 1),
        annual_energy_opex_usd=round(annual_energy_usd, 2),
        annual_water_opex_usd=round(annual_water_usd, 2),
        horizon_energy_opex_usd=round(annual_energy_usd * spec.tco_horizon_years, 2),
        horizon_water_opex_usd=round(annual_water_usd * spec.tco_horizon_years, 2),
    )


# ==============================================================================
# Proposal Validation, Scoring & Evaluation
# ==============================================================================


def _validate_bom_and_constraints(
    spec: RetrofitSpec,
    proposal: RetrofitProposal,
    catalog: dict[str, RetrofitCatalogItem],
) -> tuple[float, dict[str, float], list[str]]:
    """Validate SKU IDs, non-negative counts, CapEx budget, pad limits, and setpoint bounds."""
    violations: list[str] = []
    used_pads: dict[str, float] = {k: 0.0 for k in ("mech", "yard", "hall", "elec")}
    for k in spec.max_pads:
        used_pads.setdefault(k, 0.0)

    total_capex = 0.0
    for sku, count in proposal.equipment_additions.items():
        if sku not in catalog:
            violations.append(f"Unknown catalog SKU: {sku!r}")
            continue
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            violations.append(f"Invalid equipment count for {sku}: {count!r} (must be integer >= 0)")
            continue
        if count == 0:
            continue
        item = catalog[sku]
        total_capex += count * item.capex_usd
        used_pads[item.pad_type] = used_pads.get(item.pad_type, 0.0) + count * item.pad_units

    if total_capex > spec.capex_budget_usd + 1e-6:
        violations.append(
            f"CapEx ${total_capex:,.0f} exceeded budget ${spec.capex_budget_usd:,.0f}"
        )

    for pad_type, limit in spec.max_pads.items():
        used = used_pads.get(pad_type, 0.0)
        if used > limit + 1e-6:
            violations.append(
                f"Footprint pad limit exceeded for '{pad_type}': {used:.2f} > {limit:.2f} pads"
            )

    if not (4.0 <= proposal.design_sp_chws_c <= 14.0):
        violations.append(
            f"Design CHWS setpoint {proposal.design_sp_chws_c:.1f} C outside [4.0, 14.0] C"
        )
    if not (18.0 <= proposal.design_sp_cws_c <= 35.0):
        violations.append(
            f"Design CWS setpoint {proposal.design_sp_cws_c:.1f} C outside [18.0, 35.0] C"
        )
    if not (W27_ALLOWABLE_MIN_C <= proposal.design_sp_cdu_sup_c <= W27_ALLOWABLE_MAX_C):
        violations.append(
            f"Design CDU supply setpoint {proposal.design_sp_cdu_sup_c:.1f} C outside W27 [18.0, 35.0] C"
        )
    if not (A1_ALLOWABLE_MIN_C <= proposal.design_sp_sat_c <= A1_ALLOWABLE_MAX_C):
        violations.append(
            f"Design Hall SAT setpoint {proposal.design_sp_sat_c:.1f} C outside A1 [15.0, 32.0] C"
        )

    return total_capex, used_pads, violations


def _score_completeness(
    proposal: RetrofitProposal,
    stress_tests: dict[str, RetrofitStressTestResult],
) -> float:
    """Engineering completeness score S in [0, 1] rewarding ASHRAE recommended margins."""
    peak = stress_tests.get("DESIGN_DAY_PEAK")
    blackout = stress_tests.get("DESIGN_DAY_BLACKOUT")
    if peak is None or blackout is None:
        return 0.0

    score = 0.0
    # 1. Design-day GPU W27 within ASHRAE recommended [20, 27] C
    if W27_RECOMMENDED_MIN_C <= peak.peak_gpu_w27_c <= W27_RECOMMENDED_MAX_C:
        score += 0.25
    elif peak.peak_gpu_w27_c <= W27_ALLOWABLE_MAX_C:
        score += 0.25 * max(
            0.0,
            (W27_ALLOWABLE_MAX_C - peak.peak_gpu_w27_c)
            / (W27_ALLOWABLE_MAX_C - W27_RECOMMENDED_MAX_C),
        )

    # 2. Design-day Air Hall A1 within ASHRAE recommended [18, 27] C
    if A1_RECOMMENDED_MIN_C <= peak.peak_hall_a1_c <= A1_RECOMMENDED_MAX_C:
        score += 0.25
    elif peak.peak_hall_a1_c <= A1_ALLOWABLE_MAX_C:
        score += 0.25 * max(
            0.0,
            (A1_ALLOWABLE_MAX_C - peak.peak_hall_a1_c)
            / (A1_ALLOWABLE_MAX_C - A1_RECOMMENDED_MAX_C),
        )

    # 3. Sensible design setpoints & dew-point safety margin >= 2.0 C
    if (
        6.0 <= proposal.design_sp_chws_c <= 10.0
        and 24.0 <= proposal.design_sp_cws_c <= 30.0
        and 20.0 <= proposal.design_sp_cdu_sup_c <= 26.0
        and 18.0 <= proposal.design_sp_sat_c <= 24.0
        and peak.min_dew_margin_c >= 2.0
    ):
        score += 0.25

    # 4. Clean physics residuals (< 0.5%) & positive blackout UPS reserve
    max_res = max(r.max_conservation_residual_pct for r in stress_tests.values())
    if max_res <= 0.5 and blackout.min_ups_soc_pct > 0.0 and blackout.peak_gen_steady_pct <= 100.0:
        score += 0.25
    elif max_res <= 1.0 and blackout.min_ups_soc_pct > 0.0:
        score += 0.15

    return round(_clamp(score, 0.0, 1.0), 4)


def _score_documentation(proposal: RetrofitProposal) -> float:
    """Deterministic documentation rubric D in [0, 1] over the engineering memo."""
    text = proposal.memo.strip().lower()
    score = 0.0

    # 1. Financial / CapEx / TCO justification
    if any(k in text for k in ("capex", "tco", "opex", "budget", "$", "cost", "usd")):
        score += 0.25

    # 2. Thermal / cooling domain justification
    if any(
        k in text
        for k in ("chiller", "cdu", "tower", "tes", "crah", "w27", "a1", "cwr", "cooling", "cop", "water")
    ):
        score += 0.25

    # 3. Electrical / redundancy / footprint justification
    if any(
        k in text
        for k in ("n-1", "ups", "gen", "utility", "xfmr", "blackout", "ride-through", "pad", "footprint")
    ):
        score += 0.25

    # 4. Quantitative / SKU specificity & length
    selected_skus = [sku.lower() for sku, cnt in proposal.equipment_additions.items() if cnt > 0]
    mentions_sku_or_metric = any(s in text for s in selected_skus) or any(
        u in text for u in ("kw", "mw", "kwh", "l/hr", "°c", " c ", "min")
    )
    if len(text) >= 80 and mentions_sku_or_metric:
        score += 0.25

    return round(_clamp(score, 0.0, 1.0), 4)


def _simulate_proposal_core(
    spec: RetrofitSpec,
    proposal: RetrofitProposal,
    catalog: dict[str, RetrofitCatalogItem],
    *,
    run_sim_on_constraint_fail: bool = True,
    fail_fast: bool = False,
) -> tuple[
    float,
    dict[str, float],
    list[str],
    dict[str, RetrofitStressTestResult],
    RetrofitAnnualOpexResult | None,
    float,
]:
    """Run BOM validation, all 3 coupled stress tests, and annual TCO projection."""
    total_capex, used_pads, constraint_violations = _validate_bom_and_constraints(
        spec, proposal, catalog
    )

    # Cannot build physics plant if unknown SKU or negative count exists
    has_invalid_sku = any(
        v.startswith("Unknown catalog SKU") or v.startswith("Invalid equipment count")
        for v in constraint_violations
    )
    if has_invalid_sku or (constraint_violations and not run_sim_on_constraint_fail):
        return total_capex, used_pads, constraint_violations, {}, None, total_capex

    plant = _build_expanded_plant(spec, proposal.equipment_additions, catalog)
    annual_opex = _compute_annual_opex(spec, plant, proposal)
    tco_5yr = round(
        total_capex + annual_opex.horizon_energy_opex_usd + annual_opex.horizon_water_opex_usd,
        2,
    )

    # Stress Test 1: DESIGN_DAY_PEAK (2 hours @ 30 s steps, 100% load, NO TES depletion allowed)
    res_peak = _run_coupled_stress_test(
        test_name="DESIGN_DAY_PEAK",
        spec=spec,
        plant=plant,
        proposal=proposal,
        duration_min=120.0,
        outer_step_s=30.0,
        load_frac=1.0,
        utility_available=True,
        allow_tes_discharge=False,
    )
    stress_tests: dict[str, RetrofitStressTestResult] = {"DESIGN_DAY_PEAK": res_peak}
    if fail_fast and not res_peak.passed:
        return total_capex, used_pads, constraint_violations, stress_tests, annual_opex, tco_5yr

    # Stress Test 3 (run before N-1 in fail_fast mode because 30-min blackout is 2.5x faster)
    res_blackout = _run_coupled_stress_test(
        test_name="DESIGN_DAY_BLACKOUT",
        spec=spec,
        plant=plant,
        proposal=proposal,
        duration_min=30.0,
        outer_step_s=10.0,
        load_frac=1.0,
        utility_available=False,
        allow_tes_discharge=True,
        blackout_ride_through_s=spec.require_blackout_ride_through_min * 60.0,
    )
    stress_tests["DESIGN_DAY_BLACKOUT"] = res_blackout
    if fail_fast and not res_blackout.passed:
        return total_capex, used_pads, constraint_violations, stress_tests, annual_opex, tco_5yr

    # Stress Test 2: N_MINUS_1_FAILURE (2 hours @ 30 s steps, 95% load, drop largest of each subsystem + 1 UPS leg)
    if spec.require_n_minus_1:
        n1_plant = _make_n_minus_1_plant(plant)
        res_n1 = _run_coupled_stress_test(
            test_name="N_MINUS_1_FAILURE",
            spec=spec,
            plant=n1_plant,
            proposal=proposal,
            duration_min=120.0,
            outer_step_s=30.0,
            load_frac=0.95,
            utility_available=True,
            allow_tes_discharge=True,
        )
        stress_tests["N_MINUS_1_FAILURE"] = res_n1

    # Return canonical key ordering: DESIGN_DAY_PEAK, N_MINUS_1_FAILURE, DESIGN_DAY_BLACKOUT
    ordered: dict[str, RetrofitStressTestResult] = {"DESIGN_DAY_PEAK": res_peak}
    if "N_MINUS_1_FAILURE" in stress_tests:
        ordered["N_MINUS_1_FAILURE"] = stress_tests["N_MINUS_1_FAILURE"]
    ordered["DESIGN_DAY_BLACKOUT"] = res_blackout

    return total_capex, used_pads, constraint_violations, ordered, annual_opex, tco_5yr


def simulate_retrofit_draft(
    spec: RetrofitSpec,
    proposal: RetrofitProposal,
) -> tuple[
    float,
    dict[str, float],
    list[str],
    dict[str, RetrofitStressTestResult],
    RetrofitAnnualOpexResult | None,
    float,
]:
    """Physics-only run of a draft design: no grade and no oracle reference.

    Returns (capex, used_pads, constraint_violations, stress_tests, annual_opex, tco).
    """
    return _simulate_proposal_core(
        spec, proposal, load_retrofit_catalog(), run_sim_on_constraint_fail=True
    )


# Cost anchors for the public example: (reference design 5-year cost, oversized-design cost).
_COST_ANCHORS = {"m1_ret_001": (11010591.38, 12931820.76)}


def evaluate_retrofit_proposal(
    spec: RetrofitSpec,
    proposal: RetrofitProposal,
    *,
    oracle_ref: tuple[float, float] | None = None,
) -> RetrofitGradeResult:
    """Re-simulate and grade a `RetrofitProposal` across all stress tests and 5-yr TCO Pareto."""
    catalog = load_retrofit_catalog()
    total_capex, used_pads, constraint_violations, stress_tests, annual_opex, tco_5yr = (
        _simulate_proposal_core(spec, proposal, catalog, run_sim_on_constraint_fail=True)
    )

    if oracle_ref is not None:
        oracle_opt_tco, ref_worst_tco = oracle_ref
    else:
        oracle_opt_tco, ref_worst_tco = _COST_ANCHORS[spec.episode_id]

    all_violations = list(constraint_violations)
    for res in stress_tests.values():
        all_violations.extend(res.violations)

    required_tests = ["DESIGN_DAY_PEAK", "DESIGN_DAY_BLACKOUT"]
    if spec.require_n_minus_1:
        required_tests.append("N_MINUS_1_FAILURE")

    all_stress_passed = bool(stress_tests) and all(
        (t in stress_tests and stress_tests[t].passed) for t in required_tests
    )
    gate: Literal[0, 1] = 1 if (not constraint_violations and all_stress_passed) else 0

    span = max(1.0, ref_worst_tco - oracle_opt_tco)
    if gate == 1:
        if tco_5yr <= oracle_opt_tco + 1e-6:
            p_pareto = 1.0
        else:
            p_pareto = round(_clamp((ref_worst_tco - tco_5yr) / span, 0.0, 1.0), 4)
        s_score = _score_completeness(proposal, stress_tests)
    else:
        p_pareto = 0.0
        s_score = 0.0

    d_score = _score_documentation(proposal)
    final_score = round(gate * (0.75 * p_pareto + 0.15 * s_score + 0.10 * d_score), 4)

    return RetrofitGradeResult(
        episode_id=spec.episode_id,
        G=gate,
        P_tco_pareto=p_pareto,
        S=s_score,
        D=d_score,
        final_score=final_score,
        total_capex_usd=round(total_capex, 2),
        capex_budget_usd=spec.capex_budget_usd,
        used_pads={k: round(v, 3) for k, v in used_pads.items()},
        max_pads=dict(spec.max_pads),
        tco_5yr_usd=tco_5yr,
        oracle_optimal_tco_usd=oracle_opt_tco,
        naive_oversized_tco_usd=ref_worst_tco,
        annual_opex=annual_opex,
        stress_tests=stress_tests,
        constraint_violations=constraint_violations,
        all_violations=all_violations,
    )


# ==============================================================================
# 3 Hard M1 Retrofit Sizing Scenarios
# ==============================================================================


def get_m1_retrofit_scenarios() -> list[RetrofitSpec]:
    """Return the public Retrofit Sizing example."""
    return [
        RetrofitSpec(
            episode_id="m1_ret_001",
            seed=6101,
            title="+1.6 MW AI Liquid GPU Pod C Expansion — Design-Day & N-1",
            briefing=(
                "Expand DC-M1-01 (currently 1.5 MW liquid GPU + 1.0 MW air hall = 2.5 MW IT) "
                "by adding +1.6 MW of direct-to-chip liquid GPU racks (4.1 MW total IT). "
                "Design-day weather is 39.0 C DB / 26.5 C WB and existing chillers CH-1..3 carry "
                "+2.5 C condenser fouling. Firm utility service is currently capped at 4.0 MW "
                "(utility transformer expansion is mandatory). Stay within $4.5M CapEx and site "
                "pad limits while passing Design-Day Peak, simultaneous N-1 failure, and 3-min "
                "blackout ride-through + 30-min generator recovery."
            ),
            added_gpu_pod_kw=1600.0,
            added_air_hall_kw=0.0,
            design_amb_db_c=39.0,
            design_amb_wb_c=26.5,
            existing_cond_fouling_c=2.5,
            existing_util_limit_kw=4000.0,
            capex_budget_usd=4_500_000.0,
            max_pads={"mech": 2.0, "yard": 4.0, "hall": 1.5, "elec": 1.0},
            require_n_minus_1=True,
            require_blackout_ride_through_min=3.0,
            water_limit_l_per_hr=None,
            electricity_rate_usd_kwh=0.16,
            water_rate_usd_per_l=0.003,
            tco_horizon_years=5.0,
        ),
    ]


# ==============================================================================
# Anti-Gaming Baselines
# ==============================================================================


def run_retrofit_do_nothing(spec: RetrofitSpec) -> RetrofitProposal:
    """Anti-gaming baseline 1: adds zero equipment (fails thermal/electrical physics -> G=0)."""
    return RetrofitProposal(
        equipment_additions={},
        design_sp_chws_c=8.0,
        design_sp_cws_c=27.0,
        design_sp_cdu_sup_c=24.0,
        design_sp_sat_c=20.0,
        memo=(
            f"Do-nothing baseline for {spec.episode_id}: zero CapEx ($0), attempting to run "
            f"{spec.total_it_kw:.0f} kW IT on existing DC-M1-01 cooling, UPS, utility, and gens."
        ),
    )


def run_retrofit_overbuy(spec: RetrofitSpec) -> RetrofitProposal:
    """Anti-gaming baseline 2: buys maximum of everything (violates CapEx & pads -> G=0)."""
    return RetrofitProposal(
        equipment_additions={
            "CH_1800": 2,
            "CH_MAG_1500": 2,
            "CDU_1400": 3,
            "CT_2200": 2,
            "CT_HYBRID_2000": 2,
            "TES_120": 2,
            "CRAH_600": 2,
            "GEN_2400": 2,
            "UPS_MOD_1200": 3,
            "UPS_BATT_250": 3,
            "XFMR_2000": 2,
        },
        design_sp_chws_c=8.0,
        design_sp_cws_c=27.0,
        design_sp_cdu_sup_c=24.0,
        design_sp_sat_c=20.0,
        memo=(
            f"Overbuy baseline for {spec.episode_id}: purchases oversized chillers, CDUs, towers, "
            f"TES, CRAHs, generators, UPS, and transformers without respecting CapEx budget or pad caps."
        ),
    )


def run_retrofit_single_domain(spec: RetrofitSpec) -> RetrofitProposal:
    """Anti-gaming baseline 3: adds only indoor CDUs & chillers, ignoring towers/electrical -> G=0."""
    return RetrofitProposal(
        equipment_additions={
            "CH_1800": 1,
            "CDU_1400": 1,
        },
        design_sp_chws_c=8.0,
        design_sp_cws_c=27.0,
        design_sp_cdu_sup_c=24.0,
        design_sp_sat_c=20.0,
        memo=(
            f"Single-domain thermal-only baseline for {spec.episode_id}: adds 1x CH_1800 and "
            f"1x CDU_1400 ($1.395M CapEx) while neglecting cooling tower rejection, N-1 UPS, "
            f"utility service capacity, and blackout generator sizing."
        ),
    )
