"""Coupled Thermal + Direct-to-Chip Liquid GPU Cooling physics engine for SHIFT M1 (`DC-M1-01`).

Implements `ThermalLiquidEngine` with exact step-level energy and mass conservation across:
  - Electrical bus coupling (`BUS_MECH` -> CH-1..3, CWP-1..3, CT-1..3;
    `BUS_COOL_ESS` -> CDU-1..3, CHWP-1..3, CRAH-1..4) without imposing chiller
    anti-short-cycle lockouts on utility/bus outages
  - Direct-to-Chip Liquid GPU Cooling (`CDU-1..3` plate heat exchangers, 30 s startup ramp,
    filter ΔP fouling & >110 kPa trip, closed-loop PI primary CHW valve control with inverted
    and stuck-valve commissioning defects, `POD_A` & `POD_B` 90-second thermal cliff)
  - 3 Centrifugal Chillers (`CH-1..3`, 1200 kW each, DOE-2 COP ~5.5 at 8/27 °C, 300 s ramp,
    600 s manual/trip anti-short-cycle lockout, electrical kW demand limit & broken-limit defect)
  - 120 m³ Stratified `TES-1` (`AUTO_BUFFER`, `CHARGE`, `DISCHARGE`) and 3 VFD `CHWP-1..3`
  - Condenser water loop (`CWP-1..3`, `CT-1..3` Merkel/NTU cooling towers, `BASIN_1` evaporation +
    drift/blowdown mass balance, cumulative water consumption in liters, cavitation trip < 0.25 m)
  - Air Data Hall A (`CRAH-1..4` NTU coils, 4 coupled zones via implicit 4x4 solver, Magnus
    psychrometrics for dew point and relative humidity)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

from shift.m1.contracts import (
    M1BoundaryConditions,
    M1PlantConfig,
    M1UnitState,
    TESMode,
    ThermalCommands,
    ThermalFaults,
    ThermalStepOutput,
    ThermalTripEvent,
)

# Physical constants
CP_WATER_KJ_KGK = 4.186
RHO_WATER_KG_M3 = 1000.0
CP_AIR_KJ_KGK = 1.006
H_FG_EVAP_KJ_KG = 2420.0
DRIFT_BLOWDOWN_FRAC = 0.35
EVAP_TOTAL_LOSS_MULT = 1.0 + DRIFT_BLOWDOWN_FRAC  # 1.35 (~3.86 cycles of concentration)
P_ATM_KPA = 101.325

# Piping & basin thermal capacitance inventories (kg) — Courant-safe at 10 s substep
M_CHWS_PIPE_KG = 8000.0
M_CHWR_PIPE_KG = 8000.0
M_CWR_PIPE_KG = 9000.0
M_CWS_BASIN_THERMAL_KG = 10000.0

# Pump hydraulic curve parameters calibrated to DC-M1-01 nameplate ratings
CHWP_SHUTOFF_HEAD_50HZ_KPA = 300.0  # > 280 kPa deadhead trip threshold at 50 Hz
CHWP_CURVE_KP = 0.048  # Gives 180 kPa at 50 Hz, 50 kg/s; ~131 kPa at 42 Hz, 41 kg/s
PUMP_DEADHEAD_TRIP_KPA = 280.0

CWP_SHUTOFF_HEAD_50HZ_KPA = 210.0
CWP_CURVE_KP = 0.011834  # Gives 160 kPa at 50 Hz, 65 kg/s

# Cooling tower Merkel/NTU design constant calibrated for 1500 kW/cell at 24 °C WB
CT_DESIGN_NTU = 1.07

# CDU filter hydraulics & high-DP protection
CDU_FILTER_LOOP_ALPHA = 0.06  # Clean filter share of secondary loop head loss
CDU_HIGH_DP_TRIP_KPA = 110.0
CDU_PLATE_HX_UA_DES_KW_K = 110.0

# Chiller protection constants
CHILLER_HIGH_COND_SAT_TRIP_C = 48.0
CHILLER_LOW_FLOW_TRIP_DELAY_S = 30.0
CHILLER_SURGE_PLR_THRESHOLD = 0.12
CHILLER_SURGE_TRIP_DELAY_S = 180.0
CHILLER_DESIGN_COND_APPROACH_C = 2.0

# TES nominal defaults
TES_INITIAL_SOC = 0.90
TES_DISCHARGE_MIN_SOC = 0.02
TES_AUTO_RECHARGE_TARGET_SOC = 0.90

# Basin level control target
BASIN_LEVEL_TARGET_M = 1.5


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _rel_err_pct(residual: float, scale: float, floor: float) -> float:
    denom = max(abs(scale), floor)
    return 100.0 * abs(residual) / denom


def _psychro_rh_and_dew(t_db_c: float, humidity_ratio: float) -> tuple[float, float]:
    """Return (RH_pct, T_dew_C) from dry-bulb temperature and humidity ratio via Magnus formula."""
    p_ws = 0.61094 * math.exp(17.625 * t_db_c / (t_db_c + 243.04))
    p_w = (humidity_ratio * P_ATM_KPA) / (0.621945 + humidity_ratio)
    rh_pct = _clamp(100.0 * p_w / max(1e-6, p_ws), 5.0, 100.0)
    gamma = math.log(max(1e-6, p_w) / 0.61094)
    t_dew_c = 243.04 * gamma / (17.625 - gamma)
    return rh_pct, t_dew_c


def _chiller_curves(t_chws_c: float, t_cws_eff_c: float, plr: float) -> tuple[float, float, float]:
    """DOE-2 / CoolTools biquadratic chiller performance curves.

    Normalized so at design (T_chws=8.0 °C, T_cws_eff=27.0 °C, PLR=1.0):
        CAPFT = 1.0, EIRFT = 1.0, EIRFPLR = 1.0 -> COP = design_cop (5.5).
    """
    dx_e = t_chws_c - 8.0
    dx_c = t_cws_eff_c - 27.0
    capft = _clamp(
        1.0
        + 0.030 * dx_e
        + 0.0005 * dx_e * dx_e
        - 0.008 * dx_c
        - 0.0002 * dx_c * dx_c
        - 0.0003 * dx_e * dx_c,
        0.40,
        1.30,
    )
    eirft = _clamp(
        1.0
        - 0.024 * dx_e
        + 0.0004 * dx_e * dx_e
        + 0.028 * dx_c
        + 0.0006 * dx_c * dx_c
        - 0.0004 * dx_e * dx_c,
        0.60,
        2.40,
    )
    p = _clamp(plr, 0.0, 1.15)
    eirfplr = 0.08 + 0.52 * p + 0.40 * p * p
    return capft, eirft, eirfplr


def _crah_valve_flow_factor(pos: float) -> float:
    """Installed equal-percentage CHW valve characteristic (R=35, authority N=0.12)."""
    p = _clamp(pos, 0.0, 1.0)
    if p <= 0.0:
        return 0.0
    r = 35.0
    n_auth = 0.12
    f_eq = (r ** (p - 1.0) - (1.0 / r)) / (1.0 - (1.0 / r))
    return f_eq / math.sqrt(n_auth + (1.0 - n_auth) * f_eq * f_eq)


def _hx_effectiveness(ntu: float, c_r: float) -> float:
    """Counterflow heat exchanger NTU-effectiveness."""
    if ntu <= 0.0:
        return 0.0
    if c_r < 1e-4:
        return 1.0 - math.exp(-ntu)
    if abs(1.0 - c_r) < 1e-4:
        return ntu / (1.0 + ntu)
    e = math.exp(-ntu * (1.0 - c_r))
    return (1.0 - e) / (1.0 - c_r * e)


def _solve_4x4(a: list[list[float]], b: list[float]) -> list[float]:
    """Pure-Python Gaussian elimination with partial pivoting for 4x4 coupled zone matrix."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(4):
        piv = col
        max_val = abs(m[col][col])
        for row in range(col + 1, 4):
            v = abs(m[row][col])
            if v > max_val:
                max_val = v
                piv = row
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        diag = m[col][col]
        for row in range(col + 1, 4):
            factor = m[row][col] / diag
            for k in range(col, 5):
                m[row][k] -= factor * m[col][k]
    x = [0.0, 0.0, 0.0, 0.0]
    for i in range(3, -1, -1):
        s = m[i][4]
        for j in range(i + 1, 4):
            s -= m[i][j] * x[j]
        x[i] = s / m[i][i]
    return x


def _solve_parallel_pumps(
    h0_list: list[float],
    kp: float,
    cv_load: float,
) -> tuple[float, list[float]]:
    """Solve operating header DP and individual flows for N parallel pumps feeding cv_load."""
    h_max = max(h0_list) if h0_list else 0.0
    if h_max <= 0.0:
        return 0.0, [0.0] * len(h0_list)
    if cv_load <= 1e-9:
        return h_max, [0.0] * len(h0_list)

    lo = 0.0
    hi = h_max
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        q_sup = 0.0
        for h0 in h0_list:
            if h0 > mid:
                q_sup += math.sqrt((h0 - mid) / kp)
        if q_sup > cv_load * math.sqrt(mid):
            lo = mid
        else:
            hi = mid
    dp = 0.5 * (lo + hi)
    flows = [math.sqrt((h0 - dp) / kp) if h0 > dp else 0.0 for h0 in h0_list]
    return dp, flows


@dataclass
class _ChillerState:
    ramp_frac: float = 0.0
    lockout_remaining_s: float = 0.0
    trip_reason: str | None = None
    low_flow_timer_s: float = 0.0
    low_load_timer_s: float = 0.0
    was_active: bool = False
    state: int = int(M1UnitState.OFF)


@dataclass
class _CDUState:
    ramp_frac: float = 0.0
    valve_pos: float = 0.0
    valve_int: float = 0.0
    high_dp_tripped: bool = False
    state: int = int(M1UnitState.OFF)


@dataclass
class _ThermalInternalState:
    t_s: float
    # CHW / TES
    t_chws_hdr: float
    t_chwr_hdr: float
    tes_soc: float
    t_tes_cold: float
    t_tes_warm: float
    last_q_load_total_kw: float
    # Condenser & basin
    t_cws_hdr: float
    t_cwr_hdr: float
    basin_level_m: float
    water_use_cum_l: float
    # Liquid GPU pods
    t_pod_a_in: float
    t_pod_b_in: float
    t_cdu_hdr_sup: float
    t_cdu_hdr_ret: float
    # Air hall
    zone_temps_c: list[float]
    hall_humidity_ratio: float
    # Units
    chillers: list[_ChillerState]
    cdus: list[_CDUState]
    chwp_tripped: list[bool]
    cwp_tripped: list[bool]


@dataclass(frozen=True, slots=True)
class _SubstepBalance:
    chw_in: float
    chw_out: float
    chw_stor: float
    cdu_in: float
    cdu_out: float
    cdu_stor: float
    cw_in: float
    cw_out: float
    cw_stor: float
    chw_m_in: float
    chw_m_out: float
    cdu_m_in: float
    cdu_m_out: float
    cw_m_in: float
    cw_m_out: float
    cw_m_cond: float
    basin_m_in: float
    basin_m_out: float
    basin_m_stor: float
    water_use_step_l: float


class ThermalLiquidEngine:
    """Coupled Thermal + Direct-to-Chip Liquid GPU Cooling physics engine for DC-M1-01."""

    def __init__(self, config: M1PlantConfig | None = None) -> None:
        self._config = config or M1PlantConfig()
        self._state = self._make_default_state(self._config)
        self._last_output = self._build_initial_output(ThermalFaults())

    @property
    def config(self) -> M1PlantConfig:
        return self._config

    @property
    def chiller_lockout_remaining_s(self) -> tuple[float, float, float]:
        chs = self._state.chillers
        return (
            chs[0].lockout_remaining_s,
            chs[1].lockout_remaining_s,
            chs[2].lockout_remaining_s,
        )

    @property
    def chiller_ramp_frac(self) -> tuple[float, float, float]:
        chs = self._state.chillers
        return (chs[0].ramp_frac, chs[1].ramp_frac, chs[2].ramp_frac)

    @property
    def cdu_ramp_frac(self) -> tuple[float, float, float]:
        cdus = self._state.cdus
        return (cdus[0].ramp_frac, cdus[1].ramp_frac, cdus[2].ramp_frac)

    @staticmethod
    def _make_default_state(cfg: M1PlantConfig) -> _ThermalInternalState:
        return _ThermalInternalState(
            t_s=0.0,
            t_chws_hdr=8.0,
            t_chwr_hdr=14.8,
            tes_soc=TES_INITIAL_SOC,
            t_tes_cold=cfg.tes_cold_temp_c,
            t_tes_warm=cfg.tes_warm_temp_c,
            last_q_load_total_kw=2520.0,
            t_cws_hdr=27.0,
            t_cwr_hdr=32.5,
            basin_level_m=BASIN_LEVEL_TARGET_M,
            water_use_cum_l=0.0,
            t_pod_a_in=24.0,
            t_pod_b_in=24.0,
            t_cdu_hdr_sup=24.0,
            t_cdu_hdr_ret=30.0,
            zone_temps_c=[22.0, 22.0, 22.0, 22.0],
            hall_humidity_ratio=cfg.hall_humidity_ratio_init,
            chillers=[
                _ChillerState(ramp_frac=1.0, was_active=True, state=int(M1UnitState.RUNNING)),
                _ChillerState(ramp_frac=1.0, was_active=True, state=int(M1UnitState.RUNNING)),
                _ChillerState(ramp_frac=0.0, was_active=False, state=int(M1UnitState.OFF)),
            ],
            cdus=[
                _CDUState(
                    ramp_frac=1.0,
                    valve_pos=0.45,
                    valve_int=0.45,
                    state=int(M1UnitState.RUNNING),
                ),
                _CDUState(
                    ramp_frac=1.0,
                    valve_pos=0.45,
                    valve_int=0.45,
                    state=int(M1UnitState.RUNNING),
                ),
                _CDUState(
                    ramp_frac=0.0,
                    valve_pos=0.0,
                    valve_int=0.0,
                    state=int(M1UnitState.OFF),
                ),
            ],
            chwp_tripped=[False, False, False],
            cwp_tripped=[False, False, False],
        )

    def reset(
        self,
        initial_overrides: dict[str, Any] | None = None,
        faults: ThermalFaults | None = None,
    ) -> ThermalStepOutput:
        """Reset thermal & liquid GPU physics state deterministically."""
        cfg = self._config
        st = self._make_default_state(cfg)
        ov = initial_overrides or {}

        if "t_s" in ov:
            st.t_s = float(ov["t_s"])
        if "t_chws_hdr_c" in ov:
            st.t_chws_hdr = float(ov["t_chws_hdr_c"])
        if "t_chwr_hdr_c" in ov:
            st.t_chwr_hdr = float(ov["t_chwr_hdr_c"])
        if "soc_tes1_pct" in ov:
            st.tes_soc = _clamp(float(ov["soc_tes1_pct"]) / 100.0, 0.0, 1.0)
        elif "tes_soc_pct" in ov:
            st.tes_soc = _clamp(float(ov["tes_soc_pct"]) / 100.0, 0.0, 1.0)
        if "t_cws_c" in ov:
            st.t_cws_hdr = float(ov["t_cws_c"])
        if "t_cwr_hdr_c" in ov:
            st.t_cwr_hdr = float(ov["t_cwr_hdr_c"])
        if "basin_level_m" in ov:
            st.basin_level_m = _clamp(float(ov["basin_level_m"]), 0.0, cfg.basin_max_level_m)
        elif "lt_basin_1" in ov:
            st.basin_level_m = _clamp(float(ov["lt_basin_1"]), 0.0, cfg.basin_max_level_m)
        if "water_use_cum_l" in ov:
            st.water_use_cum_l = max(0.0, float(ov["water_use_cum_l"]))
        if "t_cdu_hdr_sup_c" in ov:
            t_sup = float(ov["t_cdu_hdr_sup_c"])
            st.t_pod_a_in = t_sup
            st.t_pod_b_in = t_sup
            st.t_cdu_hdr_sup = t_sup
            st.t_cdu_hdr_ret = t_sup + 6.0
        if "t_pod_a_in_c" in ov:
            st.t_pod_a_in = float(ov["t_pod_a_in_c"])
            st.t_cdu_hdr_sup = 0.5 * (st.t_pod_a_in + st.t_pod_b_in)
        if "t_pod_b_in_c" in ov:
            st.t_pod_b_in = float(ov["t_pod_b_in_c"])
            st.t_cdu_hdr_sup = 0.5 * (st.t_pod_a_in + st.t_pod_b_in)
        if "zone_inlet_c" in ov:
            vals = list(ov["zone_inlet_c"])
            if len(vals) == 4:
                st.zone_temps_c = [float(v) for v in vals]
        elif "t_zone_c" in ov:
            tz = float(ov["t_zone_c"])
            st.zone_temps_c = [tz, tz, tz, tz]
        if "hall_humidity_ratio" in ov:
            st.hall_humidity_ratio = float(ov["hall_humidity_ratio"])
        if "ch_running" in ov:
            flags = list(ov["ch_running"])
            for i in range(min(3, len(flags))):
                on = bool(flags[i])
                st.chillers[i] = _ChillerState(
                    ramp_frac=1.0 if on else 0.0,
                    was_active=on,
                    state=int(M1UnitState.RUNNING if on else M1UnitState.OFF),
                )
        if "cdu_running" in ov:
            flags = list(ov["cdu_running"])
            for i in range(min(3, len(flags))):
                on = bool(flags[i])
                st.cdus[i] = _CDUState(
                    ramp_frac=1.0 if on else 0.0,
                    valve_pos=0.45 if on else 0.0,
                    valve_int=0.45 if on else 0.0,
                    state=int(M1UnitState.RUNNING if on else M1UnitState.OFF),
                )

        flt = faults or ThermalFaults()
        for i in range(3):
            if flt.cdu_tripped[i]:
                st.cdus[i].ramp_frac = 0.0
                st.cdus[i].valve_pos = 0.0
                st.cdus[i].state = int(M1UnitState.TRIPPED)
            if flt.ch_tripped[i]:
                st.chillers[i].ramp_frac = 0.0
                st.chillers[i].was_active = False
                st.chillers[i].state = int(M1UnitState.TRIPPED)

        self._state = st
        self._last_output = self._build_initial_output(flt)
        return self._last_output

    def _build_initial_output(self, faults: ThermalFaults) -> ThermalStepOutput:
        st = self._state
        rhs: list[float] = []
        dews: list[float] = []
        for tz in st.zone_temps_c:
            rh_i, dew_i = _psychro_rh_and_dew(tz, st.hall_humidity_ratio)
            rhs.append(rh_i)
            dews.append(dew_i)

        ch_states = tuple(M1UnitState(c.state) for c in st.chillers)
        cdu_states = tuple(M1UnitState(c.state) for c in st.cdus)
        ct_states = (
            M1UnitState.TRIPPED if faults.ct_fan_tripped[0] else M1UnitState.RUNNING,
            M1UnitState.TRIPPED if faults.ct_fan_tripped[1] else M1UnitState.RUNNING,
            M1UnitState.TRIPPED if faults.ct_fan_tripped[2] else M1UnitState.OFF,
        )

        return ThermalStepOutput(
            t_s=st.t_s,
            ch_states=(ch_states[0], ch_states[1], ch_states[2]),
            ch_load_pct=(0.0, 0.0, 0.0),
            ch_kw=(0.0, 0.0, 0.0),
            ch_chws_c=(st.t_chws_hdr, st.t_chws_hdr, st.t_chwr_hdr),
            ch_evap_flow_kgs=(0.0, 0.0, 0.0),
            t_chws_hdr_c=st.t_chws_hdr,
            t_chwr_hdr_c=st.t_chwr_hdr,
            dp_chw_hdr_kpa=130.0,
            ft_chw_total_kgs=0.0,
            chwp_states=(M1UnitState.RUNNING, M1UnitState.RUNNING, M1UnitState.OFF),
            chwp_kw=0.0,
            soc_tes1_pct=st.tes_soc * 100.0,
            ft_tes1_kgs=0.0,
            t_cws_c=st.t_cws_hdr,
            t_cwr_hdr_c=st.t_cwr_hdr,
            ft_cw_total_kgs=0.0,
            basin_level_m=st.basin_level_m,
            ft_ct_makeup_kgs=0.0,
            water_use_step_l=0.0,
            water_use_cum_l=st.water_use_cum_l,
            cwp_states=(M1UnitState.RUNNING, M1UnitState.RUNNING, M1UnitState.OFF),
            ct_states=ct_states,
            cwp_kw=0.0,
            ct_kw=0.0,
            cdu_states=(cdu_states[0], cdu_states[1], cdu_states[2]),
            cdu_sup_c=(st.t_cdu_hdr_sup, st.t_cdu_hdr_sup, st.t_cdu_hdr_ret),
            t_cdu_hdr_sup_c=st.t_cdu_hdr_sup,
            t_cdu_hdr_ret_c=st.t_cdu_hdr_ret,
            t_pod_a_in_c=st.t_pod_a_in,
            t_pod_b_in_c=st.t_pod_b_in,
            t_pod_a_out_c=st.t_pod_a_in + 6.0,
            t_pod_b_out_c=st.t_pod_b_in + 6.0,
            cdu_sec_flow_kgs=(0.0, 0.0, 0.0),
            cdu_pri_flow_kgs=(0.0, 0.0, 0.0),
            cdu_valve_pos_pct=(
                st.cdus[0].valve_pos * 100.0,
                st.cdus[1].valve_pos * 100.0,
                st.cdus[2].valve_pos * 100.0,
            ),
            cdu_filter_dp_kpa=(0.0, 0.0, 0.0),
            cdu_total_kw=0.0,
            zone_inlet_c=(
                st.zone_temps_c[0],
                st.zone_temps_c[1],
                st.zone_temps_c[2],
                st.zone_temps_c[3],
            ),
            hall_dew_c=max(dews),
            hall_rh_pct=sum(rhs) / 4.0,
            crah_states=(
                M1UnitState.RUNNING,
                M1UnitState.RUNNING,
                M1UnitState.RUNNING,
                M1UnitState.RUNNING,
            ),
            crah_total_kw=0.0,
            mech_bus_demand_kw=0.0,
            essential_cool_demand_kw=0.0,
            chw_energy_err_pct=0.0,
            cdu_energy_err_pct=0.0,
            cw_energy_err_pct=0.0,
            mass_balance_err_pct=0.0,
            trips=[],
        )

    def step(
        self,
        dt_s: float,
        commands: ThermalCommands,
        bc: M1BoundaryConditions,
        faults: ThermalFaults | None = None,
    ) -> ThermalStepOutput:
        """Advance coupled thermal + direct-to-chip GPU cooling physics by `dt_s` seconds."""
        if dt_s <= 0.0:
            return self._last_output

        flt = faults or ThermalFaults()
        n_sub = 1 if dt_s <= 10.0 else math.ceil(dt_s / 10.0)
        sub_dt = dt_s / n_sub

        # Accumulators across substeps for exact full-step conservation reporting
        acc_chw_in = 0.0
        acc_chw_out = 0.0
        acc_chw_stor = 0.0
        acc_cdu_in = 0.0
        acc_cdu_out = 0.0
        acc_cdu_stor = 0.0
        acc_cw_in = 0.0
        acc_cw_out = 0.0
        acc_cw_stor = 0.0
        acc_chw_m_in = 0.0
        acc_chw_m_out = 0.0
        acc_cdu_m_in = 0.0
        acc_cdu_m_out = 0.0
        acc_cw_m_in = 0.0
        acc_cw_m_out = 0.0
        acc_cw_m_cond = 0.0
        acc_basin_m_in = 0.0
        acc_basin_m_out = 0.0
        acc_basin_m_stor = 0.0
        total_water_use_l = 0.0
        all_trips: list[ThermalTripEvent] = []

        last_out: ThermalStepOutput | None = None
        for _ in range(n_sub):
            last_out, bal, sub_trips = self._substep(sub_dt, commands, bc, flt)
            acc_chw_in += bal.chw_in
            acc_chw_out += bal.chw_out
            acc_chw_stor += bal.chw_stor
            acc_cdu_in += bal.cdu_in
            acc_cdu_out += bal.cdu_out
            acc_cdu_stor += bal.cdu_stor
            acc_cw_in += bal.cw_in
            acc_cw_out += bal.cw_out
            acc_cw_stor += bal.cw_stor
            acc_chw_m_in += bal.chw_m_in
            acc_chw_m_out += bal.chw_m_out
            acc_cdu_m_in += bal.cdu_m_in
            acc_cdu_m_out += bal.cdu_m_out
            acc_cw_m_in += bal.cw_m_in
            acc_cw_m_out += bal.cw_m_out
            acc_cw_m_cond += bal.cw_m_cond
            acc_basin_m_in += bal.basin_m_in
            acc_basin_m_out += bal.basin_m_out
            acc_basin_m_stor += bal.basin_m_stor
            total_water_use_l += bal.water_use_step_l
            all_trips.extend(sub_trips)

        assert last_out is not None
        inv_n = 1.0 / n_sub

        chw_in = acc_chw_in * inv_n
        chw_out = acc_chw_out * inv_n
        chw_stor = acc_chw_stor * inv_n
        chw_err = _rel_err_pct(
            (chw_in - chw_out) - chw_stor,
            max(abs(chw_in), abs(chw_out), abs(chw_stor)),
            floor=10.0,
        )

        cdu_in = acc_cdu_in * inv_n
        cdu_out = acc_cdu_out * inv_n
        cdu_stor = acc_cdu_stor * inv_n
        cdu_err = _rel_err_pct(
            (cdu_in - cdu_out) - cdu_stor,
            max(abs(cdu_in), abs(cdu_out), abs(cdu_stor)),
            floor=10.0,
        )

        cw_in = acc_cw_in * inv_n
        cw_out = acc_cw_out * inv_n
        cw_stor = acc_cw_stor * inv_n
        cw_err = _rel_err_pct(
            (cw_in - cw_out) - cw_stor,
            max(abs(cw_in), abs(cw_out), abs(cw_stor)),
            floor=10.0,
        )

        chw_m_err = _rel_err_pct(
            (acc_chw_m_in - acc_chw_m_out) * inv_n,
            max(abs(acc_chw_m_in), abs(acc_chw_m_out)) * inv_n,
            floor=1.0,
        )
        cdu_m_err = _rel_err_pct(
            (acc_cdu_m_in - acc_cdu_m_out) * inv_n,
            max(abs(acc_cdu_m_in), abs(acc_cdu_m_out)) * inv_n,
            floor=1.0,
        )
        cw_m_err = max(
            _rel_err_pct(
                (acc_cw_m_in - acc_cw_m_out) * inv_n,
                max(abs(acc_cw_m_in), abs(acc_cw_m_out)) * inv_n,
                floor=1.0,
            ),
            _rel_err_pct(
                (acc_cw_m_in - acc_cw_m_cond) * inv_n,
                max(abs(acc_cw_m_in), abs(acc_cw_m_cond)) * inv_n,
                floor=1.0,
            ),
        )
        basin_in = acc_basin_m_in * inv_n
        basin_out = acc_basin_m_out * inv_n
        basin_stor = acc_basin_m_stor * inv_n
        basin_m_err = _rel_err_pct(
            (basin_in - basin_out) - basin_stor,
            max(abs(basin_in), abs(basin_out), abs(basin_stor)),
            floor=0.1,
        )
        mass_err = max(chw_m_err, cdu_m_err, cw_m_err, basin_m_err)

        out = last_out.model_copy(
            update={
                "water_use_step_l": total_water_use_l,
                "chw_energy_err_pct": chw_err,
                "cdu_energy_err_pct": cdu_err,
                "cw_energy_err_pct": cw_err,
                "mass_balance_err_pct": mass_err,
                "trips": all_trips,
            }
        )
        self._last_output = out
        return out

    def _update_chiller_state(
        self,
        ch: _ChillerState,
        enable: bool,
        isolated: bool,
        powered: bool,
        dt_s: float,
        *,
        ext_tripped: bool = False,
    ) -> None:
        """Advance chiller state machine.

        Bus/breaker power loss drops unit cleanly to OFF without imposing
        anti-short-cycle lockout so chillers can restart immediately when
        generators re-energize `BUS_MECH`.
        """
        cfg = self._config
        ch.lockout_remaining_s = max(0.0, ch.lockout_remaining_s - dt_s)

        # External scenario-injected chiller fault trip (non-operator-induced)
        if ext_tripped:
            ch.ramp_frac = 0.0
            ch.was_active = False
            ch.low_flow_timer_s = 0.0
            ch.low_load_timer_s = 0.0
            if isolated:
                ch.state = int(M1UnitState.ISOLATED)
            elif not powered:
                ch.state = int(M1UnitState.OFF)
            else:
                ch.state = int(M1UnitState.TRIPPED)
            return

        # Latched mechanical fault trips clear once disabled/isolated and lockout expired
        if ch.trip_reason is not None:
            if (not enable or isolated) and ch.lockout_remaining_s <= 0.0:
                ch.trip_reason = None
            else:
                ch.ramp_frac = 0.0
                ch.was_active = False
                ch.low_flow_timer_s = 0.0
                ch.low_load_timer_s = 0.0
                if isolated:
                    ch.state = int(M1UnitState.ISOLATED)
                elif not powered:
                    ch.state = int(M1UnitState.OFF)
                else:
                    ch.state = int(M1UnitState.TRIPPED)
                return

        if isolated:
            if ch.was_active and powered:
                ch.lockout_remaining_s = cfg.chiller_anti_short_cycle_s
            ch.was_active = False
            ch.ramp_frac = 0.0
            ch.low_flow_timer_s = 0.0
            ch.low_load_timer_s = 0.0
            ch.state = int(M1UnitState.ISOLATED)
            return

        if not powered:
            # Utility/bus loss or open feeder breaker: NOT an operator-induced trip
            # and does NOT impose anti-short-cycle lockout!
            ch.was_active = False
            ch.ramp_frac = 0.0
            ch.low_flow_timer_s = 0.0
            ch.low_load_timer_s = 0.0
            ch.state = int(M1UnitState.OFF)
            return

        if not enable:
            if ch.was_active:
                ch.lockout_remaining_s = cfg.chiller_anti_short_cycle_s
                ch.was_active = False
            ch.ramp_frac = 0.0
            ch.low_flow_timer_s = 0.0
            ch.low_load_timer_s = 0.0
            ch.state = int(M1UnitState.OFF)
            return

        if ch.lockout_remaining_s > 0.0 and not ch.was_active:
            ch.ramp_frac = 0.0
            ch.state = int(M1UnitState.LOCKED_OUT)
            return

        ch.was_active = True
        ramp_step = dt_s / max(1.0, cfg.chiller_startup_ramp_s)
        ch.ramp_frac = min(1.0, ch.ramp_frac + ramp_step)
        ch.state = int(M1UnitState.RUNNING if ch.ramp_frac >= 0.99 else M1UnitState.STARTING)

    def _update_cdu_states_and_secondary(
        self,
        commands: ThermalCommands,
        faults: ThermalFaults,
        dt_s: float,
        trips: list[ThermalTripEvent],
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        """Update CDU-1..3 state machines, secondary flows, filter ΔP, pump kW & PI valve positions.

        Returns `(m_sec[3], kw_cdu[3], dp_flt[3], valve_pos[3])`.
        """
        cfg = self._config
        st = self._state
        m_sec = [0.0, 0.0, 0.0]
        kw_cdu = [0.0, 0.0, 0.0]
        dp_flt = [0.0, 0.0, 0.0]
        valve_pos = [0.0, 0.0, 0.0]

        for i in range(3):
            cdu = st.cdus[i]
            powered = commands.bus_cool_ess_energized and commands.cb_cdu_closed[i]
            isolated = commands.cdu_isolated[i]
            enabled = commands.cdu_enable[i]

            if isolated:
                cdu.ramp_frac = 0.0
                cdu.valve_pos = 0.0
                cdu.valve_int = 0.0
                cdu.high_dp_tripped = False
                cdu.state = int(M1UnitState.ISOLATED)
                continue

            if not powered:
                cdu.ramp_frac = 0.0
                cdu.valve_pos = 0.0
                cdu.state = int(M1UnitState.OFF)
                continue

            if faults.cdu_tripped[i]:
                cdu.ramp_frac = 0.0
                cdu.valve_pos = 0.0
                cdu.state = int(M1UnitState.TRIPPED)
                continue

            if cdu.high_dp_tripped:
                if not enabled:
                    cdu.high_dp_tripped = False
                    cdu.ramp_frac = 0.0
                    cdu.valve_pos = 0.0
                    cdu.valve_int = 0.0
                    cdu.state = int(M1UnitState.OFF)
                else:
                    cdu.ramp_frac = 0.0
                    cdu.valve_pos = 0.0
                    cdu.state = int(M1UnitState.TRIPPED)
                continue

            if not enabled:
                cdu.ramp_frac = 0.0
                cdu.valve_pos = 0.0
                cdu.valve_int = 0.0
                cdu.state = int(M1UnitState.OFF)
                continue

            # Active CDU: 30 s startup ramp
            was_off = cdu.ramp_frac <= 0.0
            ramp_step = dt_s / max(1.0, cfg.cdu_startup_ramp_s)
            cdu.ramp_frac = min(1.0, cdu.ramp_frac + ramp_step)
            cdu.state = int(M1UnitState.RUNNING if cdu.ramp_frac >= 0.99 else M1UnitState.STARTING)
            if was_off and cdu.valve_int <= 0.0:
                cdu.valve_int = 0.45

            f_r = _clamp(commands.cdu_pump_hz[i], 0.0, 50.0) / 50.0
            fouling = max(1.0, faults.cdu_filter_fouling_mult[i])
            flow_clean_frac = cdu.ramp_frac * f_r
            flow_frac = flow_clean_frac / math.sqrt(
                1.0 + CDU_FILTER_LOOP_ALPHA * (fouling - 1.0)
            )
            dp_i = cfg.cdu_clean_filter_dp_kpa * (flow_frac * flow_frac) * fouling

            if dp_i > CDU_HIGH_DP_TRIP_KPA:
                cdu.high_dp_tripped = True
                cdu.ramp_frac = 0.0
                cdu.valve_pos = 0.0
                cdu.state = int(M1UnitState.TRIPPED)
                dp_flt[i] = dp_i
                trips.append(
                    ThermalTripEvent(
                        code="CDU_HIGH_DP_TRIP",
                        unit_id=f"CDU-{i + 1}",
                        detail=(
                            f"CDU-{i + 1} secondary filter ΔP {dp_i:.1f} kPa exceeded "
                            f"{CDU_HIGH_DP_TRIP_KPA:.1f} kPa limit (fouling={fouling:.1f}x)."
                        ),
                    )
                )
                continue

            m_sec[i] = cfg.cdu_secondary_flow_kgs * flow_frac
            dp_flt[i] = dp_i
            if f_r > 0.01 and flow_clean_frac > 1e-6:
                load_fac = 0.45 + 0.55 * _clamp(flow_frac / flow_clean_frac, 0.0, 1.4)
                kw_cdu[i] = cfg.cdu_pump_design_kw * (f_r ** 3) * cdu.ramp_frac * load_fac

            # Closed-loop PI modulation of primary CHW control valve (0..1)
            err = st.t_cdu_hdr_sup - commands.sp_cdu_sup_c
            cdu.valve_int = _clamp(cdu.valve_int + 0.008 * err * dt_s, 0.02, 1.0)
            normal_cmd = _clamp(cdu.valve_int + 0.12 * err, 0.02, 1.0)

            stuck = faults.cdu_valve_stuck_pos[i]
            if stuck is not None:
                v_pos = _clamp(stuck, 0.0, 1.0)
            elif faults.cdu_valve_inverted[i]:
                # Commissioning defect: inverted actuator signal closes when hotter, opens when colder
                v_pos = _clamp(1.0 - normal_cmd, 0.0, 1.0)
            else:
                v_pos = normal_cmd

            cdu.valve_pos = v_pos
            valve_pos[i] = v_pos

        return m_sec, kw_cdu, dp_flt, valve_pos

    def _solve_chw_hydraulics(
        self,
        commands: ThermalCommands,
        faults: ThermalFaults,
        cdu_valve_pos: list[float],
        cdu_active: list[bool],
        trips: list[ThermalTripEvent],
    ) -> tuple[
        list[float],  # m_chwp[3]
        list[M1UnitState],  # chwp_states[3]
        float,  # chwp_kw
        float,  # dp_chw_hdr
        list[float],  # m_cdu_pri[3]
        list[float],  # m_crah[4]
        list[float],  # crah_true_v[4]
    ]:
        """Solve 3 parallel CHWPs feeding 3 CDUs + 4 CRAHs with deadhead trip check."""
        cfg = self._config
        st = self._state

        # Clear deadhead trips when pump isolated, unpowered, or commanded off
        for i in range(3):
            if (
                commands.chwp_isolated[i]
                or not commands.bus_cool_ess_energized
                or commands.chwp_hz[i] <= 0.5
            ):
                st.chwp_tripped[i] = False

        # CRAH CHW valve conductances (calibrated for ~12 kg/s at 65% valve, 130 kPa; ~16 kg/s at 100%)
        cv_crah_base = (11.5 / _crah_valve_flow_factor(0.65)) / math.sqrt(130.0)
        crah_true_v = [0.0, 0.0, 0.0, 0.0]
        cv_crah = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            iso = bool(commands.crah_isolated[i])
            if iso or not commands.bus_cool_ess_energized:
                v_eff = 0.0
            else:
                stuck = faults.crah_valve_stuck_pos[i]
                v_eff = _clamp(
                    stuck if stuck is not None else commands.crah_valve_cmd[i], 0.0, 1.0
                )
            crah_true_v[i] = v_eff
            cv_crah[i] = cv_crah_base * _crah_valve_flow_factor(v_eff)

        # CDU primary CHW valve conductances (30 kg/s at 100% valve, 130 kPa)
        cv_cdu_base = cfg.cdu_primary_flow_kgs / math.sqrt(130.0)
        cv_cdu = [
            cv_cdu_base * _clamp(cdu_valve_pos[i], 0.0, 1.0) if cdu_active[i] else 0.0
            for i in range(3)
        ]
        cv_load = sum(cv_crah) + sum(cv_cdu)

        # Solve parallel CHWPs with deadhead re-solve loop
        for _ in range(4):
            h0_list = [0.0, 0.0, 0.0]
            f_r_list = [0.0, 0.0, 0.0]
            active_flags = [False, False, False]

            for i in range(3):
                hz = _clamp(commands.chwp_hz[i], 0.0, 50.0)
                active = (
                    commands.bus_cool_ess_energized
                    and not commands.chwp_isolated[i]
                    and not st.chwp_tripped[i]
                    and hz > 0.5
                )
                active_flags[i] = active
                if active:
                    f_r = hz / 50.0
                    f_r_list[i] = f_r
                    h0_list[i] = CHWP_SHUTOFF_HEAD_50HZ_KPA * f_r * f_r

            dp_hdr, m_chwp = _solve_parallel_pumps(h0_list, CHWP_CURVE_KP, cv_load)

            tripped_now = False
            for i in range(3):
                if active_flags[i]:
                    dp_pump = max(0.0, h0_list[i] - CHWP_CURVE_KP * m_chwp[i] * m_chwp[i])
                    if dp_pump > PUMP_DEADHEAD_TRIP_KPA:
                        st.chwp_tripped[i] = True
                        tripped_now = True
                        trips.append(
                            ThermalTripEvent(
                                code="PUMP_DEADHEAD",
                                unit_id=f"CHWP-{i + 1}",
                                detail=(
                                    f"CHWP-{i + 1} discharge head {dp_pump:.1f} kPa exceeded "
                                    f"{PUMP_DEADHEAD_TRIP_KPA:.1f} kPa deadhead limit."
                                ),
                                operator_induced=True,
                            )
                        )
            if not tripped_now:
                break

        # Pump states & electrical powers
        chwp_states: list[M1UnitState] = []
        chwp_kw = 0.0
        for i in range(3):
            if commands.chwp_isolated[i]:
                chwp_states.append(M1UnitState.ISOLATED)
            elif not commands.bus_cool_ess_energized:
                chwp_states.append(M1UnitState.OFF)
            elif st.chwp_tripped[i]:
                chwp_states.append(M1UnitState.TRIPPED)
            elif active_flags[i]:
                chwp_states.append(M1UnitState.RUNNING)
                q_ref = max(1.0, cfg.chwp_design_flow_kgs * f_r_list[i])
                load_fac = 0.45 + 0.55 * _clamp(m_chwp[i] / q_ref, 0.0, 1.4)
                chwp_kw += cfg.chwp_design_kw * (f_r_list[i] ** 3) * load_fac
            else:
                chwp_states.append(M1UnitState.OFF)

        m_chwp_tot = sum(m_chwp)
        if cv_load > 1e-9 and m_chwp_tot > 1e-9:
            scale = m_chwp_tot / cv_load
            m_cdu_pri = [cv * scale for cv in cv_cdu]
            m_crah = [cv * scale for cv in cv_crah]
        else:
            m_cdu_pri = [0.0, 0.0, 0.0]
            m_crah = [0.0, 0.0, 0.0, 0.0]

        return m_chwp, chwp_states, chwp_kw, dp_hdr, m_cdu_pri, m_crah, crah_true_v

    def _solve_cw_hydraulics(
        self,
        commands: ThermalCommands,
        ch_active: list[bool],
        trips: list[ThermalTripEvent],
    ) -> tuple[
        list[float],  # m_cwp[3]
        list[M1UnitState],  # cwp_states[3]
        float,  # cwp_kw
        list[float],  # m_cond[3]
        list[float],  # m_ct[3]
    ]:
        """Solve 3 parallel CWPs (on BUS_MECH), cavitation protection, and condenser/tower splits."""
        cfg = self._config
        st = self._state

        # Clear CWP cavitation trip if unpowered, isolated, or commanded off (and basin recovered)
        for i in range(3):
            if (
                commands.cwp_isolated[i]
                or not commands.bus_mech_energized
                or (commands.cwp_hz[i] <= 0.5 and st.basin_level_m >= cfg.basin_cavitation_trip_m)
            ):
                st.cwp_tripped[i] = False

        # Basin cavitation trip check on powered, commanded CWPs
        if commands.bus_mech_energized and st.basin_level_m < cfg.basin_cavitation_trip_m:
            for i in range(3):
                if (
                    not commands.cwp_isolated[i]
                    and commands.cwp_hz[i] > 0.5
                    and not st.cwp_tripped[i]
                ):
                    st.cwp_tripped[i] = True
                    trips.append(
                        ThermalTripEvent(
                            code="BASIN_CAVITATION",
                            unit_id=f"CWP-{i + 1}",
                            detail=(
                                f"BASIN_1 level {st.basin_level_m:.3f} m below "
                                f"{cfg.basin_cavitation_trip_m:.2f} m cavitation trip threshold."
                            ),
                        )
                    )

        n_open_cond = sum(1 for i in range(3) if not commands.ch_isolated[i])
        n_open_ct = sum(1 for i in range(3) if not commands.ct_isolated[i])

        h0_list = [0.0, 0.0, 0.0]
        f_r_list = [0.0, 0.0, 0.0]
        active_flags = [False, False, False]
        for i in range(3):
            hz = _clamp(commands.cwp_hz[i], 0.0, 50.0)
            active = (
                commands.bus_mech_energized
                and not commands.cwp_isolated[i]
                and not st.cwp_tripped[i]
                and hz > 0.5
            )
            active_flags[i] = active
            if active:
                f_r = hz / 50.0
                f_r_list[i] = f_r
                h0_list[i] = CWP_SHUTOFF_HEAD_50HZ_KPA * f_r * f_r

        if n_open_cond == 0 or n_open_ct == 0 or not any(active_flags):
            m_cwp = [0.0, 0.0, 0.0]
        else:
            n_act_cond = sum(1 for a in ch_active if a)
            if n_act_cond <= 1:
                k_sys = 0.025
            elif n_act_cond == 2:
                k_sys = 0.0090
            else:
                k_sys = 0.0045
            if n_open_ct == 1:
                k_sys += 0.0045
            cv_cw = 1.0 / math.sqrt(k_sys)
            _, m_cwp = _solve_parallel_pumps(h0_list, CWP_CURVE_KP, cv_cw)

        cwp_states: list[M1UnitState] = []
        cwp_kw = 0.0
        for i in range(3):
            if commands.cwp_isolated[i]:
                cwp_states.append(M1UnitState.ISOLATED)
            elif not commands.bus_mech_energized:
                cwp_states.append(M1UnitState.OFF)
            elif st.cwp_tripped[i]:
                cwp_states.append(M1UnitState.TRIPPED)
            elif active_flags[i]:
                cwp_states.append(M1UnitState.RUNNING)
                q_ref = max(1.0, cfg.cwp_design_flow_kgs * f_r_list[i])
                load_fac = 0.45 + 0.55 * _clamp(m_cwp[i] / q_ref, 0.0, 1.4)
                cwp_kw += cfg.cwp_design_kw * (f_r_list[i] ** 3) * load_fac
            else:
                cwp_states.append(M1UnitState.OFF)

        m_cw_tot = sum(m_cwp)

        # Condenser flow split across active chillers (or non-isolated shells if all chillers off)
        cond_targets = [i for i in range(3) if ch_active[i]]
        if not cond_targets:
            cond_targets = [i for i in range(3) if not commands.ch_isolated[i]]
        m_cond = [0.0, 0.0, 0.0]
        if cond_targets and m_cw_tot > 0.0:
            share = m_cw_tot / len(cond_targets)
            for i in cond_targets:
                m_cond[i] = share

        # Tower flow split across non-isolated towers
        ct_targets = [i for i in range(3) if not commands.ct_isolated[i]]
        m_ct = [0.0, 0.0, 0.0]
        if ct_targets and m_cw_tot > 0.0:
            share = m_cw_tot / len(ct_targets)
            for i in ct_targets:
                m_ct[i] = share

        return m_cwp, cwp_states, cwp_kw, m_cond, m_ct

    def _substep(
        self,
        dt_s: float,
        commands: ThermalCommands,
        bc: M1BoundaryConditions,
        faults: ThermalFaults,
    ) -> tuple[ThermalStepOutput, _SubstepBalance, list[ThermalTripEvent]]:
        cfg = self._config
        st = self._state
        trips: list[ThermalTripEvent] = []
        st.t_s += dt_s

        # ------------------------------------------------------------------
        # 1. Chiller & CDU State Machines + Secondary CDU Hydraulics
        # ------------------------------------------------------------------
        for i in range(3):
            ch_powered = commands.bus_mech_energized and commands.cb_ch_closed[i]
            self._update_chiller_state(
                st.chillers[i],
                commands.ch_enable[i],
                commands.ch_isolated[i],
                ch_powered,
                dt_s,
                ext_tripped=faults.ch_tripped[i],
            )

        ch_active = [
            (c.ramp_frac > 0.0 and c.trip_reason is None) for c in st.chillers
        ]

        m_cdu_sec, kw_cdu_list, dp_cdu_flt, cdu_valve_pos = (
            self._update_cdu_states_and_secondary(commands, faults, dt_s, trips)
        )
        cdu_active = [
            st.cdus[i].state in (int(M1UnitState.STARTING), int(M1UnitState.RUNNING))
            and m_cdu_sec[i] > 0.1
            for i in range(3)
        ]
        cdu_total_kw = sum(kw_cdu_list)

        # ------------------------------------------------------------------
        # 2. CHW & CW Hydraulics
        # ------------------------------------------------------------------
        (
            m_chwp,
            chwp_states,
            chwp_kw,
            dp_chw_hdr,
            m_cdu_pri,
            m_crah,
            _crah_true_v,
        ) = self._solve_chw_hydraulics(commands, faults, cdu_valve_pos, cdu_active, trips)
        m_load_tot = sum(m_cdu_pri) + sum(m_crah)

        m_cwp, cwp_states, cwp_kw, m_cond, m_ct = self._solve_cw_hydraulics(
            commands, ch_active, trips
        )
        m_cw_tot = sum(m_cwp)

        # ------------------------------------------------------------------
        # 3. Chillers (with Electrical Demand Limits) & Stratified 120 m³ TES-1
        # ------------------------------------------------------------------
        t_chws_old = st.t_chws_hdr
        t_chwr_old = st.t_chwr_hdr
        t_cws_old = st.t_cws_hdr
        t_cwr_old = st.t_cwr_hdr

        m_tes_total_kg = cfg.tes_volume_m3 * RHO_WATER_KG_M3
        m_tes_cold_kg = st.tes_soc * m_tes_total_kg
        m_tes_warm_kg = (1.0 - st.tes_soc) * m_tes_total_kg

        # Compute each active chiller's uncapped & demand-limited availability
        t_cws_lift = [
            t_cws_old
            + 0.35 * max(0.0, (t_cwr_old - t_cws_old) - 5.0)
            + faults.ch_cond_fouling_c[i]
            for i in range(3)
        ]

        q_avail_full = [0.0, 0.0, 0.0]
        q_avail_cap = [0.0, 0.0, 0.0]
        kw_max = [0.0, 0.0, 0.0]
        kw_cap = [0.0, 0.0, 0.0]
        kw_limit_broken_eff = [False, False, False]
        for i in range(3):
            if not ch_active[i]:
                continue
            ramp = st.chillers[i].ramp_frac
            capft, eirft, _ = _chiller_curves(commands.sp_chws_c, t_cws_lift[i], 1.0)
            cop_eff = cfg.chiller_design_cop / eirft
            q_full_i = cfg.chiller_nominal_kw * capft * ramp
            kw_max_i = q_full_i / cop_eff
            uncond_broken = (
                faults.ch_kw_limit_broken[i] and faults.ch_kw_limit_threshold_pct[i] <= 0.0
            )
            kw_limit_broken_eff[i] = uncond_broken
            lim_frac = (
                1.0
                if uncond_broken
                else _clamp(commands.ch_kw_limit_pct[i], 30.0, 100.0) / 100.0
            )
            kw_cap_i = kw_max_i * lim_frac
            q_avail_full[i] = q_full_i
            kw_max[i] = kw_max_i
            kw_cap[i] = kw_cap_i
            q_avail_cap[i] = kw_cap_i * cop_eff

        q_avail_tot = sum(q_avail_cap)

        # TES-1 dispatch (AUTO_BUFFER / CHARGE / DISCHARGE)
        q_load_hdr_est = (
            m_load_tot * CP_WATER_KJ_KGK * max(0.0, t_chwr_old - commands.sp_chws_c)
        )
        q_demand_est = max(q_load_hdr_est, st.last_q_load_total_kw)

        # Load-conditional broken kW limit (pre-TES check so AUTO_BUFFER does not mask high chiller demand)
        if q_avail_tot > 1e-6:
            pre_cond_triggered = False
            for i in range(3):
                thresh_pct = faults.ch_kw_limit_threshold_pct[i]
                if (
                    ch_active[i]
                    and faults.ch_kw_limit_broken[i]
                    and thresh_pct > 0.0
                    and q_avail_full[i] > 1.0
                ):
                    q_share_pre = q_demand_est * (q_avail_cap[i] / q_avail_tot)
                    q_other_pre = q_avail_tot - q_avail_cap[i]
                    q_res_pre = max(0.0, q_demand_est - q_other_pre)
                    if (max(q_share_pre, q_res_pre) / q_avail_full[i]) * 100.0 >= thresh_pct:
                        kw_limit_broken_eff[i] = True
                        q_avail_cap[i] = q_avail_full[i]
                        kw_cap[i] = kw_max[i]
                        pre_cond_triggered = True
            if pre_cond_triggered:
                q_avail_tot = sum(q_avail_cap)

        m_dis = 0.0
        m_chg = 0.0

        if commands.tes_mode == TESMode.DISCHARGE:
            if (
                st.tes_soc > TES_DISCHARGE_MIN_SOC
                and m_load_tot > 0.5
                and t_chwr_old > st.t_tes_cold + 0.1
            ):
                avail_dis_kg = max(0.0, (st.tes_soc - TES_DISCHARGE_MIN_SOC) * m_tes_total_kg)
                m_dis_req = min(
                    max(0.0, commands.sp_tes_flow_kgs),
                    cfg.tes_max_flow_kgs,
                    m_load_tot,
                )
                m_dis = min(m_dis_req, avail_dis_kg / dt_s)

        elif commands.tes_mode == TESMode.CHARGE:
            q_spare = max(0.0, q_avail_tot - q_load_hdr_est)
            if (
                st.tes_soc < 0.9995
                and q_spare > 20.0
                and any(ch_active)
                and st.t_tes_warm > commands.sp_chws_c + 0.5
            ):
                dt_chg = max(1.5, st.t_tes_warm - commands.sp_chws_c)
                m_chg_req = min(
                    max(0.0, commands.sp_tes_flow_kgs),
                    cfg.tes_max_flow_kgs,
                    q_spare / (CP_WATER_KJ_KGK * dt_chg),
                )
                m_chg = min(m_chg_req, m_tes_warm_kg / dt_s)

        else:  # TESMode.AUTO_BUFFER
            q_deficit = q_demand_est - q_avail_tot
            t_prim_out_no_tes = (
                t_chwr_old - min(q_load_hdr_est, q_avail_tot) / (m_load_tot * CP_WATER_KJ_KGK)
                if m_load_tot > 1e-3
                else t_chwr_old
            )
            tes_is_colder = (q_avail_tot <= 1.0) or (st.t_tes_cold < t_prim_out_no_tes - 0.2)
            if (
                (q_deficit > 15.0 or (q_avail_tot <= 1.0 and m_load_tot > 0.5))
                and st.tes_soc > 0.005
                and m_load_tot > 0.5
                and tes_is_colder
            ):
                dt_tes = max(1.0, t_chwr_old - st.t_tes_cold)
                q_need = (
                    max(q_deficit, q_load_hdr_est)
                    if q_avail_tot <= 1.0
                    else q_deficit
                )
                m_dis_req = min(
                    cfg.tes_max_flow_kgs,
                    m_load_tot,
                    max(0.0, q_need) / (CP_WATER_KJ_KGK * dt_tes),
                )
                m_dis = min(m_dis_req, m_tes_cold_kg / dt_s)
            elif (
                st.tes_soc < TES_AUTO_RECHARGE_TARGET_SOC
                and q_avail_tot > q_demand_est + 80.0
                and any(ch_active)
            ):
                q_spare = 0.45 * (q_avail_tot - q_demand_est)
                dt_chg = max(1.5, st.t_tes_warm - commands.sp_chws_c)
                m_chg_req = min(
                    20.0,
                    cfg.tes_max_flow_kgs,
                    q_spare / (CP_WATER_KJ_KGK * dt_chg),
                )
                target_add_kg = max(
                    0.0, (TES_AUTO_RECHARGE_TARGET_SOC - st.tes_soc) * m_tes_total_kg
                )
                m_chg = min(m_chg_req, m_tes_warm_kg / dt_s, target_add_kg / dt_s)

        # Primary flow and entering temperature to chillers
        # - Discharging: m_dis enters warm top of TES, displaced cold water mixes upstream of chillers
        #   so chiller cooling drops by exact m_dis * CP * (T_chwr - T_tes_cold) while maintaining flow.
        # - Charging: extra m_chg from warm top of TES joins return water through chillers, and m_chg
        #   at T_prim_out enters cold bottom of TES.
        m_prim_total = m_load_tot + m_chg
        if m_prim_total > 1e-6:
            if m_dis > 0.0:
                t_prim_in = (
                    (m_load_tot - m_dis) * t_chwr_old + m_dis * st.t_tes_cold
                ) / m_load_tot
            elif m_chg > 0.0:
                t_prim_in = (m_load_tot * t_chwr_old + m_chg * st.t_tes_warm) / m_prim_total
            else:
                t_prim_in = t_chwr_old
        else:
            t_prim_in = t_chwr_old

        # Split primary flow equally across active chillers.
        # In multi-chiller operation (>= 2 chillers) with healthy primary CHWP circulation
        # (m_load_tot >= 20 kg/s), the automatic primary minimum-evaporator-flow decoupler
        # bypass recirculates cold CHWS -> CHWR to maintain >= 110% of minimum evap flow per
        # chiller (exact net enthalpy transfer to the CHW header is preserved).
        # If CHWPs are stopped/starved (m_load_tot < 20 kg/s) or a single chiller is starved,
        # no bypass relief applies so genuine CHILLER_LOW_EVAP_FLOW trips fire cleanly.
        active_ch_indices = [i for i in range(3) if ch_active[i]]
        min_evap_flow_kgs = cfg.chiller_min_evap_flow_frac * cfg.chiller_design_evap_flow_kgs
        m_evap = [0.0, 0.0, 0.0]
        m_evap_reported = [0.0, 0.0, 0.0]
        if active_ch_indices and m_prim_total > 0.0:
            share = m_prim_total / len(active_ch_indices)
            byp_share = share
            if len(active_ch_indices) >= 2 and m_load_tot >= 20.0:
                byp_share = max(share, 1.12 * min_evap_flow_kgs)
            for i in active_ch_indices:
                m_evap[i] = share
                m_evap_reported[i] = byp_share

        # Evaluate each chiller's cooling, leaving CHWS, PLR, and compressor kW
        # Allocate plant CHW load proportionally to available (demand-limited) chiller capacity
        # so uncapped chillers carry full share when a sibling is kW-limited.
        q_evap = [0.0, 0.0, 0.0]
        kw_ch = [0.0, 0.0, 0.0]
        t_ch_out = [t_prim_in, t_prim_in, t_prim_in]
        plr_ch = [0.0, 0.0, 0.0]

        q_req_total = (
            m_prim_total * CP_WATER_KJ_KGK * max(0.0, t_prim_in - commands.sp_chws_c)
            if active_ch_indices and m_prim_total > 1e-3
            else 0.0
        )
        q_avail_active_tot = sum(q_avail_cap[i] for i in active_ch_indices)

        # Load-conditional broken kW limit (post-TES check catching TES-CHARGE / elevated q_req_total)
        post_cond_triggered = False
        for i in active_ch_indices:
            thresh_pct = faults.ch_kw_limit_threshold_pct[i]
            if (
                not kw_limit_broken_eff[i]
                and faults.ch_kw_limit_broken[i]
                and thresh_pct > 0.0
                and q_avail_full[i] > 1.0
                and q_avail_active_tot > 1e-6
            ):
                q_share_post = q_req_total * (q_avail_cap[i] / q_avail_active_tot)
                q_other_post = q_avail_active_tot - q_avail_cap[i]
                q_res_post = max(0.0, q_req_total - q_other_post)
                if (max(q_share_post, q_res_post) / q_avail_full[i]) * 100.0 >= thresh_pct:
                    kw_limit_broken_eff[i] = True
                    q_avail_cap[i] = q_avail_full[i]
                    kw_cap[i] = kw_max[i]
                    post_cond_triggered = True
        if post_cond_triggered:
            q_avail_active_tot = sum(q_avail_cap[i] for i in active_ch_indices)

        for i in range(3):
            if not ch_active[i] or q_avail_cap[i] <= 0.0 or m_evap[i] <= 1e-3:
                continue
            if q_avail_active_tot > 1e-6:
                q_share = q_req_total * (q_avail_cap[i] / q_avail_active_tot)
            else:
                q_share = 0.0
            # Physical freeze guard only when sp_chws_c itself is safe (>= 3.5 C);
            # if operator commands unsafe sp_chws_c < 3.5 C, allow chiller to cool down to sp_chws_c.
            t_min_safe = (
                min(commands.sp_chws_c, 3.5)
                if commands.sp_chws_c < 3.5
                else max(3.5, commands.sp_chws_c - 2.5)
            )
            q_max_temp = m_evap[i] * CP_WATER_KJ_KGK * max(0.0, t_prim_in - t_min_safe)
            q_i = min(q_share, q_avail_cap[i], q_max_temp)
            t_out_i = t_prim_in - q_i / (m_evap[i] * CP_WATER_KJ_KGK)
            plr_full = q_i / max(1.0, q_avail_full[i])
            _, eirft_i, eirfplr_i = _chiller_curves(t_out_i, t_cws_lift[i], plr_full)
            kw_raw = (
                (q_avail_full[i] / cfg.chiller_design_cop) * eirft_i * eirfplr_i
                if q_i > 0.1
                else 0.0
            )
            kw_i = kw_raw if kw_limit_broken_eff[i] else min(kw_raw, kw_cap[i])
            q_evap[i] = q_i
            kw_ch[i] = kw_i
            t_ch_out[i] = t_out_i
            plr_ch[i] = plr_full

        q_ch_total = sum(q_evap)
        if m_prim_total > 1e-6:
            if active_ch_indices:
                t_prim_out = (
                    sum(m_evap[i] * t_ch_out[i] for i in active_ch_indices) / m_prim_total
                )
            else:
                t_prim_out = t_prim_in
        else:
            t_prim_out = t_prim_in

        # Exact TES-1 stratified internal energy update
        u_tes_old = CP_WATER_KJ_KGK * (
            m_tes_cold_kg * st.t_tes_cold + m_tes_warm_kg * st.t_tes_warm
        )
        if m_dis > 0.0:
            dm = min(m_dis * dt_s, m_tes_cold_kg)
            m_dis = dm / dt_s
            m_cold_new = m_tes_cold_kg - dm
            m_warm_new = m_tes_warm_kg + dm
            t_tes_warm_new = (
                (m_tes_warm_kg * st.t_tes_warm + dm * t_chwr_old) / m_warm_new
                if m_warm_new > 1e-6
                else st.t_tes_warm
            )
            t_tes_cold_new = st.t_tes_cold
        elif m_chg > 0.0:
            dm = min(m_chg * dt_s, m_tes_warm_kg)
            m_chg = dm / dt_s
            m_cold_new = m_tes_cold_kg + dm
            m_warm_new = m_tes_warm_kg - dm
            t_tes_cold_new = (
                (m_tes_cold_kg * st.t_tes_cold + dm * t_prim_out) / m_cold_new
                if m_cold_new > 1e-6
                else st.t_tes_cold
            )
            t_tes_warm_new = st.t_tes_warm
        else:
            m_cold_new = m_tes_cold_kg
            m_warm_new = m_tes_warm_kg
            t_tes_cold_new = st.t_tes_cold
            t_tes_warm_new = st.t_tes_warm

        u_tes_new = CP_WATER_KJ_KGK * (
            m_cold_new * t_tes_cold_new + m_warm_new * t_tes_warm_new
        )
        q_tes_storage_delta_kw = (u_tes_new - u_tes_old) / dt_s
        ft_tes1_kgs = m_dis - m_chg

        st.tes_soc = _clamp(m_cold_new / m_tes_total_kg, 0.0, 1.0)
        st.t_tes_cold = t_tes_cold_new
        st.t_tes_warm = t_tes_warm_new

        # CHWS header thermal update (implicit Euler pairs algebraically with explicit CHWR)
        if m_load_tot > 1e-6:
            t_chws_new = (M_CHWS_PIPE_KG * t_chws_old + m_load_tot * dt_s * t_prim_out) / (
                M_CHWS_PIPE_KG + m_load_tot * dt_s
            )
        else:
            t_chws_new = t_chws_old
        du_chws_pipe_kw = M_CHWS_PIPE_KG * CP_WATER_KJ_KGK * (t_chws_new - t_chws_old) / dt_s

        # ------------------------------------------------------------------
        # 4. Direct-to-Chip GPU Liquid Pods & CDU Plate Heat Exchangers
        # ------------------------------------------------------------------
        cp_cool = cfg.coolant_cp_kj_per_kgk
        c_pod = cfg.pod_thermal_mass_kj_per_k

        m_sec_tot = sum(m_cdu_sec)
        m_sec_a = 0.5 * m_sec_tot
        m_sec_b = 0.5 * m_sec_tot

        # Secondary coolant return temperatures from POD_A and POD_B
        t_pod_a_old = st.t_pod_a_in
        t_pod_b_old = st.t_pod_b_in
        if m_sec_a > 0.5:
            t_pod_a_out_old = t_pod_a_old + min(15.0, bc.pod_a_kw / (m_sec_a * cp_cool))
        else:
            t_pod_a_out_old = t_pod_a_old + 6.0
        if m_sec_b > 0.5:
            t_pod_b_out_old = t_pod_b_old + min(15.0, bc.pod_b_kw / (m_sec_b * cp_cool))
        else:
            t_pod_b_out_old = t_pod_b_old + 6.0
        t_cdu_ret_in = 0.5 * (t_pod_a_out_old + t_pod_b_out_old)

        # CDU plate HX heat transfer
        q_cdu = [0.0, 0.0, 0.0]
        t_cdu_sup = [st.t_cdu_hdr_sup, st.t_cdu_hdr_sup, st.t_cdu_hdr_sup]
        for i in range(3):
            c_pri = m_cdu_pri[i] * CP_WATER_KJ_KGK
            c_sec = m_cdu_sec[i] * cp_cool
            if cdu_active[i] and c_pri > 1e-3 and c_sec > 1e-3 and t_cdu_ret_in > t_chws_new:
                c_min = min(c_pri, c_sec)
                c_max = max(c_pri, c_sec)
                c_r = c_min / c_max
                ua = (
                    CDU_PLATE_HX_UA_DES_KW_K
                    * math.sqrt(m_cdu_pri[i] / cfg.cdu_primary_flow_kgs)
                    * math.sqrt(m_cdu_sec[i] / cfg.cdu_secondary_flow_kgs)
                )
                ntu = ua / c_min
                eps = _hx_effectiveness(ntu, c_r)
                q_hx = min(
                    cfg.cdu_nominal_kw * st.cdus[i].ramp_frac,
                    eps * c_min * (t_cdu_ret_in - t_chws_new),
                )
                q_cdu[i] = max(0.0, q_hx)
                t_cdu_sup[i] = t_cdu_ret_in - q_cdu[i] / c_sec
            else:
                q_cdu[i] = 0.0
                t_cdu_sup[i] = t_cdu_ret_in if cdu_active[i] else st.t_cdu_hdr_sup

        q_cdu_total = sum(q_cdu)

        # Split CDU heat removal across POD_A and POD_B proportionally to load + temperature excess
        w_a = max(0.0, bc.pod_a_kw) + 15.0 * max(0.0, t_pod_a_old - t_pod_b_old)
        w_b = max(0.0, bc.pod_b_kw) + 15.0 * max(0.0, t_pod_b_old - t_pod_a_old)
        if w_a + w_b > 1e-6:
            frac_a = w_a / (w_a + w_b)
        else:
            frac_a = 0.5
        q_cool_a = q_cdu_total * frac_a
        q_cool_b = q_cdu_total - q_cool_a

        # Exact dynamic pod energy balance: C_pod * dT_pod/dt = Q_pod_it - Q_cool_pod
        t_pod_a_new = t_pod_a_old + (bc.pod_a_kw - q_cool_a) * dt_s / c_pod
        t_pod_b_new = t_pod_b_old + (bc.pod_b_kw - q_cool_b) * dt_s / c_pod
        du_pod_a_kw = c_pod * (t_pod_a_new - t_pod_a_old) / dt_s
        du_pod_b_kw = c_pod * (t_pod_b_new - t_pod_b_old) / dt_s

        if m_sec_a > 0.5:
            t_pod_a_out_new = t_pod_a_new + min(15.0, bc.pod_a_kw / (m_sec_a * cp_cool))
        else:
            t_pod_a_out_new = t_pod_a_new + 6.0
        if m_sec_b > 0.5:
            t_pod_b_out_new = t_pod_b_new + min(15.0, bc.pod_b_kw / (m_sec_b * cp_cool))
        else:
            t_pod_b_out_new = t_pod_b_new + 6.0

        st.t_pod_a_in = t_pod_a_new
        st.t_pod_b_in = t_pod_b_new
        st.t_cdu_hdr_sup = 0.5 * (t_pod_a_new + t_pod_b_new)
        st.t_cdu_hdr_ret = 0.5 * (t_pod_a_out_new + t_pod_b_out_new)

        # ------------------------------------------------------------------
        # 5. Air Data Hall A: CRAH-1..4 NTU Coils & 4 Coupled Zones
        # ------------------------------------------------------------------
        crah_fan_hz_eff = [0.0, 0.0, 0.0, 0.0]
        kw_crah = [0.0, 0.0, 0.0, 0.0]
        crah_states: list[M1UnitState] = []
        for i in range(4):
            iso = bool(commands.crah_isolated[i])
            if iso:
                crah_states.append(M1UnitState.ISOLATED)
            elif not commands.bus_cool_ess_energized:
                crah_states.append(M1UnitState.OFF)
            else:
                f_hz = _clamp(commands.crah_fan_hz[i], 0.0, 50.0)
                crah_fan_hz_eff[i] = f_hz
                if f_hz > 0.5:
                    crah_states.append(M1UnitState.RUNNING)
                    f_r = f_hz / 50.0
                    kw_crah[i] = cfg.crah_fan_design_kw * (f_r ** 3)
                else:
                    crah_states.append(M1UnitState.OFF)
        crah_total_kw = sum(kw_crah)

        # Symmetric inter-zone air mixing conductance matrix
        g_adj = [0.0, 0.0, 0.0]
        for p in range(3):
            fa = crah_fan_hz_eff[p]
            fb = crah_fan_hz_eff[p + 1]
            f_max = max(fa, fb)
            f_min = min(fa, fb)
            boost = _clamp((f_max - 38.0) / 12.0, 0.0, 1.0)
            pressure_diff = _clamp((f_max - f_min) / 50.0, 0.0, 1.0)
            g_adj[p] = cfg.zone_inter_mixing_kw_per_k * (
                0.18 + 1.02 * boost + 0.65 * pressure_diff
            )

        g_plenum_pair = 0.5
        g_mat = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                if i != j:
                    g_mat[i][j] = g_plenum_pair
        for p in range(3):
            g_mat[p][p + 1] += g_adj[p]
            g_mat[p + 1][p] += g_adj[p]

        # CRAH NTU coils (calibrated for 400 kW nominal, ~256 kW at 38 Hz / 65% valve / 22 °C zone)
        ua_air_nom = 15.8 / 0.35
        ua_w_nom = 15.8 / 0.65
        q_crah = [0.0, 0.0, 0.0, 0.0]

        for i in range(4):
            f_hz = crah_fan_hz_eff[i]
            f_r = f_hz / 50.0
            m_air = cfg.crah_design_air_flow_kgs * f_r if f_hz > 0.5 else 0.0
            c_air = m_air * CP_AIR_KJ_KGK
            q_zone_heat = bc.zone_it_kw[i] + kw_crah[i]
            t_z = st.zone_temps_c[i]

            if c_air > 0.5:
                q_spill_in = sum(
                    g_mat[i][j] * max(0.0, st.zone_temps_c[j] - t_z) for j in range(4)
                )
                t_rat_i = max(t_z + 0.5, t_z + (q_zone_heat + q_spill_in) / c_air - 2.0)
            else:
                t_rat_i = t_z + 10.0

            m_w = m_crah[i]
            if c_air > 0.5 and m_w > 1e-4 and t_rat_i > t_chws_new:
                c_w = m_w * CP_WATER_KJ_KGK
                c_min = min(c_air, c_w)
                c_max = max(c_air, c_w)
                c_r = c_min / c_max
                ua_a = ua_air_nom * ((m_air / 16.72) ** 1.05)
                ua_w = ua_w_nom * ((m_w / 11.5) ** 1.15)
                ua = (ua_a * ua_w) / (ua_a + ua_w)
                ntu = ua / c_min
                eps = _hx_effectiveness(ntu, c_r)
                q_coil = min(cfg.crah_nominal_kw * 1.25, eps * c_min * (t_rat_i - t_chws_new))
                q_crah[i] = max(0.0, q_coil)
            else:
                q_crah[i] = 0.0

        q_crah_total = sum(q_crah)
        q_load_total = q_cdu_total + q_crah_total
        st.last_q_load_total_kw = q_load_total

        # CHWR header thermal update (exact algebraic closure with CHWS + TES + Chillers)
        if m_load_tot > 1e-6:
            t_load_out = t_chws_new + q_load_total / (m_load_tot * CP_WATER_KJ_KGK)
            t_chwr_new = t_chwr_old + (m_load_tot * dt_s / M_CHWR_PIPE_KG) * (
                t_load_out - t_chwr_old
            )
        else:
            t_chwr_new = t_chwr_old
        du_chwr_pipe_kw = M_CHWR_PIPE_KG * CP_WATER_KJ_KGK * (t_chwr_new - t_chwr_old) / dt_s

        st.t_chws_hdr = t_chws_new
        st.t_chwr_hdr = t_chwr_new

        # Implicit 4x4 integration of coupled air hall zones
        coeff = cfg.zone_thermal_mass_kj_per_k / dt_s
        a_mat = [[0.0] * 4 for _ in range(4)]
        b_vec = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            diag = coeff
            for j in range(4):
                if j != i:
                    diag += g_mat[i][j]
                    a_mat[i][j] = -g_mat[i][j]
            a_mat[i][i] = diag
            q_net_i = (bc.zone_it_kw[i] + kw_crah[i]) - q_crah[i]
            b_vec[i] = coeff * st.zone_temps_c[i] + q_net_i
        st.zone_temps_c = _solve_4x4(a_mat, b_vec)

        # Hall Magnus psychrometrics
        zone_rhs = [0.0, 0.0, 0.0, 0.0]
        zone_dews = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            rh_i, dew_i = _psychro_rh_and_dew(st.zone_temps_c[i], st.hall_humidity_ratio)
            zone_rhs[i] = rh_i
            zone_dews[i] = dew_i
        hall_dew_c = max(zone_dews)
        hall_rh_pct = sum(zone_rhs) / 4.0

        # ------------------------------------------------------------------
        # 6. Condenser Water Loop, Cooling Towers & Water Balance
        # ------------------------------------------------------------------
        q_rej = [q_evap[i] + kw_ch[i] if ch_active[i] else 0.0 for i in range(3)]
        q_rej_total = sum(q_rej)

        t_ch_cwr = [0.0, 0.0, 0.0]
        t_ch_cond_sat = [0.0, 0.0, 0.0]
        for i in range(3):
            if m_cond[i] > 1e-3:
                t_ch_cwr[i] = t_cws_old + q_rej[i] / (m_cond[i] * CP_WATER_KJ_KGK)
            else:
                t_ch_cwr[i] = t_cws_old + (25.0 if q_rej[i] > 1.0 else 0.0)
            t_ch_cond_sat[i] = (
                t_ch_cwr[i]
                + CHILLER_DESIGN_COND_APPROACH_C * (0.5 + 0.5 * plr_ch[i])
                + faults.ch_cond_fouling_c[i]
                if ch_active[i]
                else t_ch_cwr[i]
            )

        if m_cw_tot > 1e-3:
            t_cwr_mix = t_cws_old + q_rej_total / (m_cw_tot * CP_WATER_KJ_KGK)
            t_cwr_new = t_cwr_old + (m_cw_tot * dt_s / M_CWR_PIPE_KG) * (t_cwr_mix - t_cwr_old)
        else:
            t_cwr_new = t_cwr_old + (q_rej_total * dt_s) / (M_CWR_PIPE_KG * CP_WATER_KJ_KGK)
        du_cwr_pipe_kw = M_CWR_PIPE_KG * CP_WATER_KJ_KGK * (t_cwr_new - t_cwr_old) / dt_s

        # Cooling Towers CT-1..3 (Merkel / NTU model, fed from BUS_MECH)
        t_ct_out = [t_cwr_old, t_cwr_old, t_cwr_old]
        q_ct = [0.0, 0.0, 0.0]
        kw_ct = [0.0, 0.0, 0.0]
        ct_states: list[M1UnitState] = []

        for i in range(3):
            if commands.ct_isolated[i]:
                ct_states.append(M1UnitState.ISOLATED)
                continue
            if not commands.bus_mech_energized:
                ct_states.append(M1UnitState.OFF)
                air_frac = 0.0
            elif faults.ct_fan_tripped[i]:
                ct_states.append(M1UnitState.TRIPPED)
                air_frac = 0.0  # Tripped fan zeroes fan airflow for this cell
            else:
                hz = _clamp(commands.ct_fan_hz[i], 0.0, 50.0)
                if hz > 0.5:
                    ct_states.append(M1UnitState.RUNNING)
                    f_r = hz / 50.0
                    air_frac = max(0.10, f_r)
                    kw_ct[i] = cfg.ct_fan_design_kw * (f_r ** 3)
                else:
                    ct_states.append(M1UnitState.OFF)
                    air_frac = 0.10

            if m_ct[i] > 1e-4 and air_frac > 0.0 and t_cwr_old > bc.t_amb_wb_c:
                ntu = CT_DESIGN_NTU * (air_frac ** 0.75) * ((62.0 / max(5.0, m_ct[i])) ** 0.45)
                eps = 1.0 - math.exp(-ntu)
                t_out_i = t_cwr_old - eps * (t_cwr_old - bc.t_amb_wb_c)
                q_ct[i] = m_ct[i] * CP_WATER_KJ_KGK * (t_cwr_old - t_out_i)
                t_ct_out[i] = t_out_i

        q_ct_total = sum(q_ct)
        ct_kw = sum(kw_ct)

        if m_cw_tot > 1e-3:
            t_ct_mix = sum(m_ct[i] * t_ct_out[i] for i in range(3)) / m_cw_tot
            t_cws_new = t_cws_old + (m_cw_tot * dt_s / M_CWS_BASIN_THERMAL_KG) * (
                t_ct_mix - t_cws_old
            )
        else:
            t_cws_new = t_cws_old
        du_cws_pipe_kw = M_CWS_BASIN_THERMAL_KG * CP_WATER_KJ_KGK * (t_cws_new - t_cws_old) / dt_s

        st.t_cwr_hdr = t_cwr_new
        st.t_cws_hdr = t_cws_new

        # Basin water mass balance & cumulative water use (L)
        basin_mass_per_m = cfg.basin_area_m2 * RHO_WATER_KG_M3
        m_ct_evap = max(0.0, q_ct_total) / H_FG_EVAP_KJ_KG
        m_loss_req = m_ct_evap * EVAP_TOTAL_LOSS_MULT  # evap + 0.35 * evap drift/blowdown

        if faults.makeup_failed_closed and not faults.makeup_manual_bypass:
            m_makeup = 0.0
        else:
            level_err = BASIN_LEVEL_TARGET_M - st.basin_level_m
            if st.basin_level_m >= BASIN_LEVEL_TARGET_M + 0.05:
                m_makeup = 0.0
            else:
                m_makeup = _clamp(m_loss_req + 6.0 * level_err, 0.0, cfg.makeup_max_flow_kgs)

        m_basin_old = st.basin_level_m * basin_mass_per_m
        m_basin_max = cfg.basin_max_level_m * basin_mass_per_m
        m_basin_unclamped = m_basin_old + (m_makeup - m_loss_req) * dt_s

        m_overflow = 0.0
        m_loss_actual = m_loss_req
        if m_basin_unclamped > m_basin_max:
            m_overflow = (m_basin_unclamped - m_basin_max) / dt_s
            m_basin_new = m_basin_max
        elif m_basin_unclamped < 0.0:
            m_loss_actual = max(0.0, m_makeup + m_basin_old / dt_s)
            m_basin_new = 0.0
        else:
            m_basin_new = m_basin_unclamped

        st.basin_level_m = m_basin_new / basin_mass_per_m
        basin_storage_delta_kgs = (m_basin_new - m_basin_old) / dt_s
        water_use_step_l = m_makeup * dt_s
        st.water_use_cum_l += water_use_step_l

        # ------------------------------------------------------------------
        # 7. Hard Physical Chiller Protection Trips
        # ------------------------------------------------------------------
        min_evap_flow_kgs = cfg.chiller_min_evap_flow_frac * cfg.chiller_design_evap_flow_kgs
        for i in range(3):
            ch = st.chillers[i]
            if not ch_active[i]:
                continue
            trip_code: str | None = None
            detail = ""

            if t_ch_out[i] < cfg.chiller_freeze_trip_c:
                trip_code = "CHILLER_FREEZE_TRIP"
                detail = (
                    f"CH-{i + 1} leaving CHWS {t_ch_out[i]:.2f} °C < "
                    f"{cfg.chiller_freeze_trip_c:.1f} °C freeze trip."
                )
            elif (
                t_ch_cwr[i] > cfg.chiller_high_cwr_trip_c
                or t_ch_cond_sat[i] > CHILLER_HIGH_COND_SAT_TRIP_C
            ):
                trip_code = "CHILLER_HIGH_COND_CWR"
                detail = (
                    f"CH-{i + 1} condenser CWR {t_ch_cwr[i]:.1f} °C / sat "
                    f"{t_ch_cond_sat[i]:.1f} °C exceeded high-pressure trip."
                )

            if ch.ramp_frac >= 0.5 and m_evap_reported[i] < min_evap_flow_kgs:
                ch.low_flow_timer_s += dt_s
                if trip_code is None and ch.low_flow_timer_s > CHILLER_LOW_FLOW_TRIP_DELAY_S:
                    trip_code = "CHILLER_LOW_EVAP_FLOW"
                    detail = (
                        f"CH-{i + 1} evap flow {m_evap_reported[i]:.1f} kg/s < "
                        f"{min_evap_flow_kgs:.1f} kg/s for > {CHILLER_LOW_FLOW_TRIP_DELAY_S:.0f} s."
                    )
            else:
                ch.low_flow_timer_s = 0.0

            if ch.ramp_frac >= 0.95 and plr_ch[i] < CHILLER_SURGE_PLR_THRESHOLD:
                ch.low_load_timer_s += dt_s
                if trip_code is None and ch.low_load_timer_s > CHILLER_SURGE_TRIP_DELAY_S:
                    trip_code = "CHILLER_SURGE"
                    detail = (
                        f"CH-{i + 1} PLR {plr_ch[i]:.2f} < {CHILLER_SURGE_PLR_THRESHOLD:.2f} "
                        f"for > {CHILLER_SURGE_TRIP_DELAY_S:.0f} s."
                    )
            else:
                ch.low_load_timer_s = 0.0

            if trip_code is not None:
                ch.trip_reason = trip_code
                ch.ramp_frac = 0.0
                ch.was_active = False
                ch.lockout_remaining_s = cfg.chiller_anti_short_cycle_s
                ch.low_flow_timer_s = 0.0
                ch.low_load_timer_s = 0.0
                ch.state = int(M1UnitState.TRIPPED)
                trips.append(
                    ThermalTripEvent(
                        code=trip_code,  # type: ignore[arg-type]
                        unit_id=f"CH-{i + 1}",
                        detail=detail,
                    )
                )

        # ------------------------------------------------------------------
        # 8. Coupled Electrical Demands & Step Output
        # ------------------------------------------------------------------
        mech_bus_demand_kw = (
            (sum(kw_ch) + cwp_kw + ct_kw) if commands.bus_mech_energized else 0.0
        )
        essential_cool_demand_kw = (
            (cdu_total_kw + chwp_kw + crah_total_kw) if commands.bus_cool_ess_energized else 0.0
        )

        bal = _SubstepBalance(
            chw_in=q_load_total,
            chw_out=q_ch_total,
            chw_stor=du_chws_pipe_kw + du_chwr_pipe_kw + q_tes_storage_delta_kw,
            cdu_in=bc.pod_a_kw + bc.pod_b_kw,
            cdu_out=q_cdu_total,
            cdu_stor=du_pod_a_kw + du_pod_b_kw,
            cw_in=q_rej_total,
            cw_out=q_ct_total,
            cw_stor=du_cwr_pipe_kw + du_cws_pipe_kw,
            chw_m_in=sum(m_chwp),
            chw_m_out=m_load_tot,
            cdu_m_in=m_sec_tot,
            cdu_m_out=m_sec_a + m_sec_b,
            cw_m_in=m_cw_tot,
            cw_m_out=sum(m_ct),
            cw_m_cond=sum(m_cond),
            basin_m_in=m_makeup,
            basin_m_out=m_loss_actual + m_overflow,
            basin_m_stor=basin_storage_delta_kgs,
            water_use_step_l=water_use_step_l,
        )

        out = ThermalStepOutput(
            t_s=st.t_s,
            ch_states=(
                M1UnitState(st.chillers[0].state),
                M1UnitState(st.chillers[1].state),
                M1UnitState(st.chillers[2].state),
            ),
            ch_load_pct=(
                100.0 * q_evap[0] / cfg.chiller_nominal_kw,
                100.0 * q_evap[1] / cfg.chiller_nominal_kw,
                100.0 * q_evap[2] / cfg.chiller_nominal_kw,
            ),
            ch_kw=(kw_ch[0], kw_ch[1], kw_ch[2]),
            ch_chws_c=(t_ch_out[0], t_ch_out[1], t_ch_out[2]),
            ch_evap_flow_kgs=(m_evap_reported[0], m_evap_reported[1], m_evap_reported[2]),
            t_chws_hdr_c=st.t_chws_hdr,
            t_chwr_hdr_c=st.t_chwr_hdr,
            dp_chw_hdr_kpa=dp_chw_hdr,
            ft_chw_total_kgs=m_load_tot,
            chwp_states=(chwp_states[0], chwp_states[1], chwp_states[2]),
            chwp_kw=chwp_kw,
            soc_tes1_pct=st.tes_soc * 100.0,
            ft_tes1_kgs=ft_tes1_kgs,
            t_cws_c=st.t_cws_hdr,
            t_cwr_hdr_c=st.t_cwr_hdr,
            ft_cw_total_kgs=m_cw_tot,
            basin_level_m=st.basin_level_m,
            ft_ct_makeup_kgs=m_makeup,
            water_use_step_l=water_use_step_l,
            water_use_cum_l=st.water_use_cum_l,
            cwp_states=(cwp_states[0], cwp_states[1], cwp_states[2]),
            ct_states=(ct_states[0], ct_states[1], ct_states[2]),
            cwp_kw=cwp_kw,
            ct_kw=ct_kw,
            cdu_states=(
                M1UnitState(st.cdus[0].state),
                M1UnitState(st.cdus[1].state),
                M1UnitState(st.cdus[2].state),
            ),
            cdu_sup_c=(t_cdu_sup[0], t_cdu_sup[1], t_cdu_sup[2]),
            t_cdu_hdr_sup_c=st.t_cdu_hdr_sup,
            t_cdu_hdr_ret_c=st.t_cdu_hdr_ret,
            t_pod_a_in_c=st.t_pod_a_in,
            t_pod_b_in_c=st.t_pod_b_in,
            t_pod_a_out_c=t_pod_a_out_new,
            t_pod_b_out_c=t_pod_b_out_new,
            cdu_sec_flow_kgs=(m_cdu_sec[0], m_cdu_sec[1], m_cdu_sec[2]),
            cdu_pri_flow_kgs=(m_cdu_pri[0], m_cdu_pri[1], m_cdu_pri[2]),
            cdu_valve_pos_pct=(
                cdu_valve_pos[0] * 100.0,
                cdu_valve_pos[1] * 100.0,
                cdu_valve_pos[2] * 100.0,
            ),
            cdu_filter_dp_kpa=(dp_cdu_flt[0], dp_cdu_flt[1], dp_cdu_flt[2]),
            cdu_total_kw=cdu_total_kw,
            zone_inlet_c=(
                st.zone_temps_c[0],
                st.zone_temps_c[1],
                st.zone_temps_c[2],
                st.zone_temps_c[3],
            ),
            hall_dew_c=hall_dew_c,
            hall_rh_pct=hall_rh_pct,
            crah_states=(crah_states[0], crah_states[1], crah_states[2], crah_states[3]),
            crah_total_kw=crah_total_kw,
            mech_bus_demand_kw=mech_bus_demand_kw,
            essential_cool_demand_kw=essential_cool_demand_kw,
            chw_energy_err_pct=0.0,
            cdu_energy_err_pct=0.0,
            cw_energy_err_pct=0.0,
            mass_balance_err_pct=0.0,
            trips=trips,
        )
        return out, bal, trips

    def snapshot(self) -> bytes:
        """Serialize complete internal thermal state for deterministic checkpointing."""
        payload = {
            "config": self._config.model_dump(),
            "state": asdict(self._state),
            "last_output": self._last_output.model_dump(),
        }
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def restore(self, data: bytes) -> None:
        """Restore internal thermal state from bytes produced by `snapshot()`."""
        payload = json.loads(data.decode("utf-8"))
        self._config = M1PlantConfig.model_validate(payload["config"])
        s = payload["state"]
        self._state = _ThermalInternalState(
            t_s=float(s["t_s"]),
            t_chws_hdr=float(s["t_chws_hdr"]),
            t_chwr_hdr=float(s["t_chwr_hdr"]),
            tes_soc=float(s["tes_soc"]),
            t_tes_cold=float(s["t_tes_cold"]),
            t_tes_warm=float(s["t_tes_warm"]),
            last_q_load_total_kw=float(s["last_q_load_total_kw"]),
            t_cws_hdr=float(s["t_cws_hdr"]),
            t_cwr_hdr=float(s["t_cwr_hdr"]),
            basin_level_m=float(s["basin_level_m"]),
            water_use_cum_l=float(s["water_use_cum_l"]),
            t_pod_a_in=float(s["t_pod_a_in"]),
            t_pod_b_in=float(s["t_pod_b_in"]),
            t_cdu_hdr_sup=float(s["t_cdu_hdr_sup"]),
            t_cdu_hdr_ret=float(s["t_cdu_hdr_ret"]),
            zone_temps_c=[float(v) for v in s["zone_temps_c"]],
            hall_humidity_ratio=float(s["hall_humidity_ratio"]),
            chillers=[_ChillerState(**c) for c in s["chillers"]],
            cdus=[_CDUState(**c) for c in s["cdus"]],
            chwp_tripped=[bool(v) for v in s["chwp_tripped"]],
            cwp_tripped=[bool(v) for v in s["cwp_tripped"]],
        )
        self._last_output = ThermalStepOutput.model_validate(payload["last_output"])
