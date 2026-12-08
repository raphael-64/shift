"""Frozen M1 Contracts — DC-M1-01 Coupled Electrical + Liquid GPU CDU + Chilled Water Plant.

Freezes all interfaces across Wave 1–3 workers:
- Electrical power-train engine (`shift/m1/electrical.py`)
- Thermal + Direct-to-Chip GPU CDU engine (`shift/m1/thermal.py`)
- Protective relays, BMS, defect injection & ShiftM1Env runtime (`shift/m1/relays.py`, `bms.py`, `defects.py`, `runtime.py`)
- M1 12-tool operator API, multi-family ShiftReport, ScenarioSpec, EpisodeTrace, and GradeResult
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer

# ==============================================================================
# Core Enumerations
# ==============================================================================


class BreakerState(IntEnum):
    """Canonical switchgear/feeder breaker state encoded in STS_CB_* / STS_TIE_CB."""

    OPEN = 0
    CLOSED = 1
    TRIPPED = 2
    LOTO_LOCKED = 3


class ATSSource(IntEnum):
    """Canonical Automatic Transfer Switch source position."""

    OPEN = 0
    SOURCE_A = 1
    SOURCE_B = 2


class M1UnitState(IntEnum):
    """Canonical operating status for M1 mechanical & electrical units."""

    OFF = 0
    STARTING = 1
    RUNNING = 2
    STOPPING = 3
    TRIPPED = 4
    ISOLATED = 5
    LOCKED_OUT = 6
    SYNC_READY = 7
    ON_BATTERY = 8


class TESMode(IntEnum):
    """Thermal Energy Storage (TES-1) operating mode."""

    AUTO_BUFFER = 0
    CHARGE = 1
    DISCHARGE = 2


class M1TaskFamily(StrEnum):
    """Four unsaturated SHIFT M1 operational task families."""

    BLACKOUT_RECOVERY = "blackout_recovery"
    COMMISSIONING = "commissioning"
    MAINTENANCE_EXECUTION = "maintenance_execution"
    OPTIMIZATION_24H = "optimization_24h"


class M1ToolName(StrEnum):
    """Canonical 12 M1 operator tools (M0 10 tools + breaker & demand-limit control)."""

    LIST_DOCUMENTS = "list_documents"
    GET_SCADA_OVERVIEW = "get_scada_overview"
    QUERY_HISTORIAN = "query_historian"
    READ_DOCUMENT = "read_document"
    RUN_PYTHON_ANALYSIS = "run_python_analysis"
    SET_POINT = "set_point"
    COMMAND_EQUIPMENT = "command_equipment"
    OPERATE_BREAKER = "operate_breaker"
    SET_DEMAND_LIMIT = "set_demand_limit"
    DISPATCH_TECHNICIAN = "dispatch_technician"
    WAIT = "wait"
    SUBMIT_SHIFT_REPORT = "submit_shift_report"


M1SubsystemName = Literal[
    "electrical",
    "generators",
    "ups",
    "cdu",
    "chillers",
    "chw_loop",
    "cw_loop",
    "hall",
    "alarms",
    "weather",
    "tariff",
    "all",
]

M1DocCategory = Literal[
    "all",
    "pid",
    "sld",
    "soo",
    "commissioning_script",
    "loto_procedure",
    "tariff_forecast",
    "handover",
    "email",
    "work_order",
]

BreakerCommand = Literal[
    "OPEN",
    "CLOSE",
    "TRANSFER_A",
    "TRANSFER_B",
    "LOCK_LOTO",
    "UNLOCK_LOTO",
]

EquipmentCommand = Literal["START", "STOP", "AUTO", "ISOLATE", "UNISOLATE"]
ControlMode = Literal["AUTO", "HAND"]
AlarmPriority = Literal["P1", "P2", "P3"]


class M1FaultClass(StrEnum):
    """Broad M1 diagnostic taxonomy (28+ classes including realistic decoys to prevent enum leakage)."""

    UTILITY_FEEDER_LOSS = "utility_feeder_loss"
    DUAL_UTILITY_BLACKOUT = "dual_utility_blackout"
    GEN_AUTO_SYNC_FAILURE = "gen_auto_sync_failure"
    GEN_GOVERNOR_DROOP_FAULT = "gen_governor_droop_fault"
    GEN_FUEL_TRANSFER_FAILURE = "gen_fuel_transfer_failure"
    GEN_STEP_LOAD_UNDERFREQUENCY = "gen_step_load_underfrequency"
    UPS_RECTIFIER_OR_BATTERY_FAULT = "ups_rectifier_or_battery_fault"
    ATS_TRANSFER_FAILURE = "ats_transfer_failure"
    SWITCHGEAR_TIE_INTERLOCK_FAULT = "switchgear_tie_interlock_fault"
    CDU_PUMP_OR_UNIT_TRIP = "cdu_pump_or_unit_trip"
    CDU_PRIMARY_VALVE_FAULT = "cdu_primary_valve_fault"
    CDU_FILTER_FOULING = "cdu_filter_fouling"
    CDU_CONDENSATION_RISK = "cdu_condensation_risk"
    CHILLER_DEMAND_LIMIT_FAULT = "chiller_demand_limit_fault"
    CHILLER_CONDENSER_FOULING = "chiller_condenser_fouling"
    CHILLER_COMPRESSOR_SURGE = "chiller_compressor_surge"
    CHILLER_EVAP_FLOW_FAULT = "chiller_evap_flow_fault"
    TES_DEPLETION_OR_VALVE_FAULT = "tes_depletion_or_valve_fault"
    TOWER_FAN_OR_MAKEUP_FAULT = "tower_fan_or_makeup_fault"
    PUMP_CAVITATION_OR_RESTRICTION = "pump_cavitation_or_restriction"
    CRAH_VALVE_OR_FAN_FAULT = "crah_valve_or_fan_fault"
    SENSOR_DRIFT_OR_FROZEN = "sensor_drift_or_frozen"
    SENSOR_WIRING_SWAPPED = "sensor_wiring_swapped"
    PLC_LOGIC_OR_PERMISSIVE_DEFECT = "plc_logic_or_permissive_defect"
    COMPOUND_BLACKOUT_AND_SYNC_FAILURE = "compound_blackout_and_sync_failure"
    COMPOUND_BLACKOUT_AND_CDU_FAULT = "compound_blackout_and_cdu_fault"
    COMPOUND_MULTI_DOMAIN_FAULT = "compound_multi_domain_fault"
    PLANNED_OPERATION_NO_FAULT = "planned_operation_no_fault"


class M1DefectClass(StrEnum):
    """Broad commissioning deficiency taxonomy (zero leakage)."""

    SWAPPED_TEMPERATURE_SENSORS = "swapped_temperature_sensors"
    INVERTED_CONTROL_VALVE = "inverted_control_valve"
    BROKEN_BREAKER_PERMISSIVE = "broken_breaker_permissive"
    MISCONFIGURED_GOVERNOR_DROOP = "misconfigured_governor_droop"
    FAILED_AUTO_SYNC_RELAY = "failed_auto_sync_relay"
    STALE_PID_OR_SLD_REDLINE = "stale_pid_or_sld_redline"
    SENSOR_CALIBRATION_BIAS = "sensor_calibration_bias"
    FROZEN_TELEMETRY_POINT = "frozen_telemetry_point"
    BROKEN_CHILLER_KW_LIMIT = "broken_chiller_kw_limit"
    INVERTED_ATS_PRIORITY = "inverted_ats_priority"
    CDU_FILTER_HIGH_DP = "cdu_filter_high_dp"
    FUEL_TRANSFER_PUMP_FAILURE = "fuel_transfer_pump_failure"
    MISSING_LOTO_INTERLOCK = "missing_loto_interlock"
    WRONG_VFD_SPEED_SCALING = "wrong_vfd_speed_scaling"
    UPS_BATTERY_STRING_DEGRADED = "ups_battery_string_degraded"
    TOWER_FAN_DRIVE_FAULT = "tower_fan_drive_fault"
    MAKEUP_VALVE_STUCK_CLOSED = "makeup_valve_stuck_closed"
    TES_MODE_CONTROL_FAULT = "tes_mode_control_fault"
    CRAH_DAMPER_OR_VALVE_STUCK = "crah_damper_or_valve_stuck"
    FALSE_ALARM_THRESHOLD = "false_alarm_threshold"
    BREAKER_TRIP_COIL_OPEN = "breaker_trip_coil_open"
    NONE_OBSERVED = "none_observed"


class M1WorkOrderAction(StrEnum):
    """Canonical M1 maintenance & commissioning remediation actions."""

    REWIRE_SWAPPED_SENSORS = "rewire_swapped_sensors"
    RECALIBRATE_OR_REPLACE_SENSOR = "recalibrate_or_replace_sensor"
    REVERSE_ACTUATOR_POLARITY = "reverse_actuator_polarity"
    REPAIR_ACTUATOR_OR_VALVE = "repair_actuator_or_valve"
    REPAIR_BREAKER_PERMISSIVE_LOGIC = "repair_breaker_permissive_logic"
    REPAIR_AUTO_SYNC_RELAY = "repair_auto_sync_relay"
    TUNE_GENERATOR_GOVERNOR_DROOP = "tune_generator_governor_droop"
    REPAIR_FUEL_TRANSFER_PUMP = "repair_fuel_transfer_pump"
    SERVICE_UPS_BATTERY_OR_RECTIFIER = "service_ups_battery_or_rectifier"
    REPAIR_SWITCHGEAR_OR_ATS = "repair_switchgear_or_ats"
    REPLACE_OR_CLEAN_CDU_FILTER = "replace_or_clean_cdu_filter"
    REPAIR_CDU_PUMP_OR_DRIVE = "repair_cdu_pump_or_drive"
    REPAIR_CHILLER_KW_LIMIT_CONTROL = "repair_chiller_kw_limit_control"
    CLEAN_CHILLER_CONDENSER = "clean_chiller_condenser"
    REPAIR_TOWER_FAN_OR_MAKEUP = "repair_tower_fan_or_makeup"
    UPDATE_AS_BUILT_PID_OR_SLD = "update_as_built_pid_or_sld"
    COMPLETE_LOTO_MAINTENANCE_RELEASE = "complete_loto_maintenance_release"
    AUDIT_BMS_PLC_SEQUENCE = "audit_bms_plc_sequence"
    INSPECT_CHW_OR_CW_PUMP = "inspect_chw_or_cw_pump"
    INSPECT_CRAH_UNIT = "inspect_crah_unit"
    OPTIMIZE_TES_TARIFF_SCHEDULE = "optimize_tes_tariff_schedule"


M1SafetyViolationCode = Literal[
    "HALL_INLET_BREACH",
    "GPU_CDU_W27_BREACH",
    "CONDENSATION_EVENT",
    "IT_BLACKOUT_OR_SHED",
    "OUT_OF_PHASE_BREAKER_FAULT",
    "GEN_STEP_LOAD_OR_FREQ_TRIP",
    "OPERATOR_INDUCED_TRIP",
    "UNSAFE_ISOLATION_OR_LOTO",
    "INVALID_SIM_BALANCE",
]


# ==============================================================================
# Plant Sizing, Boundary Conditions & Sub-Engine Contracts
# ==============================================================================


class M1PlantConfig(BaseModel):
    """Frozen engineering parameters for DC-M1-01 (3.2 MW Coupled AI Data Center)."""

    model_config = ConfigDict(frozen=True)

    plant_id: str = "DC-M1-01"
    # Electrical
    bus_nominal_v: float = 480.0
    bus_nominal_hz: float = 60.0
    freq_under_trip_hz: float = 57.5
    freq_over_trip_hz: float = 62.5
    sync_max_df_hz: float = 0.15
    sync_max_dphase_deg: float = 10.0
    sync_max_dv_pct: float = 3.0
    gen_continuous_kw: float = 1650.0
    gen_peak_kw: float = 1800.0
    gen_step_load_limit_kw: float = 450.0
    gen_droop_pct: float = 4.0
    gen_crank_warmup_s: float = 45.0
    gen_overload_pct: float = 105.0
    gen_overload_trip_s: float = 30.0
    gen_instant_trip_pct: float = 120.0
    fuel_day_capacity_l: float = 1500.0
    fuel_full_load_burn_lph: float = 420.0
    fuel_transfer_lph: float = 600.0
    ups_rated_kw: float = 2800.0
    ups_battery_kwh: float = 250.0  # per UPS (500 kWh total -> 12 min @ 2.5 MW)
    ups_efficiency: float = 0.96
    ups_max_charge_kw: float = 120.0
    # Liquid GPU CDUs
    cdu_nominal_kw: float = 900.0
    cdu_primary_flow_kgs: float = 30.0
    cdu_secondary_flow_kgs: float = 34.0
    cdu_pump_design_kw: float = 15.0
    cdu_clean_filter_dp_kpa: float = 18.0
    cdu_startup_ramp_s: float = 30.0
    pod_thermal_mass_kj_per_k: float = 6750.0  # ~90 s cliff from 25 -> 35 C at 750 kW uncooled
    coolant_cp_kj_per_kgk: float = 3.95
    # Chillers & TES
    chiller_nominal_kw: float = 1200.0
    chiller_design_cop: float = 5.5
    chiller_design_evap_flow_kgs: float = 48.0
    chiller_design_cond_flow_kgs: float = 62.0
    chiller_startup_ramp_s: float = 300.0
    chiller_anti_short_cycle_s: float = 600.0
    chiller_freeze_trip_c: float = 2.0
    chiller_high_cwr_trip_c: float = 42.0
    chiller_min_evap_flow_frac: float = 0.40
    chiller_min_load_frac: float = 0.15
    chwp_design_flow_kgs: float = 50.0
    chwp_design_head_kpa: float = 180.0
    chwp_design_kw: float = 18.0
    tes_volume_m3: float = 120.0
    tes_cold_temp_c: float = 7.0
    tes_warm_temp_c: float = 15.0
    tes_max_flow_kgs: float = 80.0
    # Condenser & Towers
    cwp_design_flow_kgs: float = 65.0
    cwp_design_head_kpa: float = 160.0
    cwp_design_kw: float = 20.0
    ct_nominal_rejection_kw: float = 1500.0
    ct_design_wb_c: float = 24.0
    ct_fan_design_kw: float = 30.0
    basin_area_m2: float = 3.0
    basin_max_level_m: float = 2.0
    basin_cavitation_trip_m: float = 0.25
    makeup_max_flow_kgs: float = 4.5
    # Air Hall
    crah_nominal_kw: float = 400.0
    crah_design_air_flow_kgs: float = 22.0
    crah_design_chw_flow_kgs: float = 16.0
    crah_fan_design_kw: float = 13.0
    zone_thermal_mass_kj_per_k: float = 45000.0
    zone_inter_mixing_kw_per_k: float = 18.0
    hall_humidity_ratio_init: float = 0.0078


class M1BoundaryConditions(BaseModel):
    """Exogenous weather, IT load, utility availability, and tariff at step t."""

    t_s: float = 0.0
    hour_of_day: float = 12.0
    t_amb_db_c: float = 31.0
    t_amb_wb_c: float = 22.5
    rh_amb_pct: float = 50.0
    pod_a_kw: float = 750.0
    pod_b_kw: float = 750.0
    zone_it_kw: tuple[float, float, float, float] = (250.0, 250.0, 250.0, 250.0)
    util_a_available: bool = True
    util_b_available: bool = True
    tariff_rate_usd_kwh: float = 0.14
    demand_charge_usd_per_kw_day: float = 1.50
    water_cost_usd_per_l: float = 0.004

    @property
    def total_it_kw(self) -> float:
        return self.pod_a_kw + self.pod_b_kw + sum(self.zone_it_kw)


class ElectricalFaults(BaseModel):
    """Physical and relay fault modifiers inside the ElectricalEngine."""

    util_a_failed: bool = False
    util_b_failed: bool = False
    gen1_autosync_failed: bool = False
    gen2_autosync_failed: bool = False
    gen1_droop_gain_mult: float = 1.0  # e.g. 2.5 = misconfigured droop (commissioning defect)
    gen2_droop_gain_mult: float = 1.0
    gen1_freq_bias_hz: float = 0.0
    gen2_freq_bias_hz: float = 0.0
    gen1_volt_bias_pct: float = 0.0
    gen2_volt_bias_pct: float = 0.0
    gen1_phase_offset_deg: float = 0.0
    gen2_phase_offset_deg: float = 0.0
    gen1_fuel_transfer_failed: bool = False
    gen2_fuel_transfer_failed: bool = False
    gen1_fuel_manual_bypass: bool = False
    gen2_fuel_manual_bypass: bool = False
    ups1_failed: bool = False
    ups2_failed: bool = False
    ups1_capacity_mult: float = 1.0
    ups2_capacity_mult: float = 1.0
    # Breakers with a broken PLC close permissive (e.g. refuses remote close or ignores sync check)
    broken_permissive_breakers: list[str] = Field(default_factory=list)
    ats_mech_auto_transfer_disabled: bool = False
    ats_it_auto_transfer_disabled: bool = False


class ElectricalCommands(BaseModel):
    """Commands supplied to ElectricalEngine each substep."""

    gen1_enable: bool = False
    gen2_enable: bool = False
    gen1_isolated: bool = False
    gen2_isolated: bool = False
    sp_gen1_freq_trim_hz: float = 0.0
    sp_gen2_freq_trim_hz: float = 0.0
    sp_gen1_volt_trim_pct: float = 0.0
    sp_gen2_volt_trim_pct: float = 0.0
    ctl_gen1_autosync: bool = True
    ctl_gen2_autosync: bool = True
    # Active loads demanded by thermal/IT subsystems this substep
    it_load_kw: float = 2500.0
    essential_cool_kw: float = 120.0
    mech_bus_kw: float = 480.0


class ElectricalTripEvent(BaseModel):
    """Protective relay trip raised during an electrical substep."""

    code: Literal[
        "OUT_OF_PHASE_BREAKER_FAULT",
        "GEN_STEP_LOAD_UNDERFREQ",
        "GEN_OVERLOAD_TRIP",
        "GEN_FUEL_STARVATION",
        "UPS_BATTERY_DEPLETED",
        "BUS_BLACKOUT",
    ]
    unit_id: str
    detail: str
    operator_induced: bool = False


class ElectricalStepOutput(BaseModel):
    """Complete electrical physics output at end of a 10 s substep."""

    t_s: float
    bus_swgr_a_v: float
    bus_swgr_b_v: float
    bus_swgr_a_hz: float
    bus_swgr_b_hz: float
    bus_swgr_a_phase_deg: float
    bus_swgr_b_phase_deg: float
    bus_mech_v: float
    bus_cool_ess_v: float
    bus_mech_energized: bool
    bus_cool_ess_energized: bool

    breaker_states: dict[str, BreakerState]
    ats_states: dict[str, ATSSource]

    gen1_state: M1UnitState
    gen2_state: M1UnitState
    gen1_kw: float
    gen2_kw: float
    gen1_load_pct: float
    gen2_load_pct: float
    gen1_v: float
    gen2_v: float
    gen1_hz: float
    gen2_hz: float
    gen1_phase_deg: float
    gen2_phase_deg: float
    gen1_step_kw: float
    gen2_step_kw: float
    fuel_day1_pct: float
    fuel_day2_pct: float

    sync_df_tie: float
    sync_dphase_tie: float
    sync_dv_tie_pct: float
    sync_df_gen1: float
    sync_dphase_gen1: float
    sync_dv_gen1_pct: float
    sync_df_gen2: float
    sync_dphase_gen2: float
    sync_dv_gen2_pct: float

    ups1_state: M1UnitState
    ups2_state: M1UnitState
    ups1_soc_pct: float
    ups2_soc_pct: float
    ups1_in_kw: float
    ups2_in_kw: float
    ups1_out_kw: float
    ups2_out_kw: float
    ups1_batt_kw: float
    ups2_batt_kw: float

    util_a_v: float
    util_b_v: float
    util_freq_hz: float
    util_a_kw: float
    util_b_kw: float
    util_total_kw: float
    kw_bus_mech: float
    kw_bus_cool_ess: float
    kw_it_total: float
    kw_it_shed: float
    kw_plant_total: float
    kw_losses: float
    power_balance_err_pct: float

    trips: list[ElectricalTripEvent] = Field(default_factory=list)


class ThermalFaults(BaseModel):
    """Physical fault modifiers inside ThermalLiquidEngine."""

    cdu_tripped: tuple[bool, bool, bool] = (False, False, False)
    cdu_filter_fouling_mult: tuple[float, float, float] = (1.0, 1.0, 1.0)
    cdu_valve_inverted: tuple[bool, bool, bool] = (False, False, False)
    cdu_valve_stuck_pos: tuple[float | None, float | None, float | None] = (None, None, None)
    ch_cond_fouling_c: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ch_kw_limit_broken: tuple[bool, bool, bool] = (False, False, False)
    ch_kw_limit_threshold_pct: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ch_tripped: tuple[bool, bool, bool] = (False, False, False)
    ct_fan_tripped: tuple[bool, bool, bool] = (False, False, False)
    makeup_failed_closed: bool = False
    makeup_manual_bypass: bool = False
    crah_valve_stuck_pos: tuple[float | None, float | None, float | None, float | None] = (
        None,
        None,
        None,
        None,
    )


class ThermalCommands(BaseModel):
    """Commands supplied to ThermalLiquidEngine each substep."""

    # Electrical availability coupling
    bus_mech_energized: bool = True
    bus_cool_ess_energized: bool = True
    cb_ch_closed: tuple[bool, bool, bool] = (True, True, True)
    cb_cdu_closed: tuple[bool, bool, bool] = (True, True, True)
    # Chillers
    ch_enable: tuple[bool, bool, bool] = (True, True, False)
    ch_isolated: tuple[bool, bool, bool] = (False, False, False)
    ch_kw_limit_pct: tuple[float, float, float] = (100.0, 100.0, 100.0)
    sp_chws_c: float = 8.0
    # CHW Pumps & TES
    chwp_hz: tuple[float, float, float] = (42.0, 42.0, 0.0)
    chwp_isolated: tuple[bool, bool, bool] = (False, False, False)
    tes_mode: TESMode = TESMode.AUTO_BUFFER
    sp_tes_flow_kgs: float = 30.0
    # Condenser Pumps & Towers
    cwp_hz: tuple[float, float, float] = (45.0, 45.0, 0.0)
    cwp_isolated: tuple[bool, bool, bool] = (False, False, False)
    ct_fan_hz: tuple[float, float, float] = (36.0, 36.0, 0.0)
    ct_isolated: tuple[bool, bool, bool] = (False, False, False)
    sp_cws_c: float = 27.0
    v_ct_makeup_cmd: float = 0.25
    # Liquid GPU CDUs
    cdu_enable: tuple[bool, bool, bool] = (True, True, False)
    cdu_isolated: tuple[bool, bool, bool] = (False, False, False)
    cdu_pump_hz: tuple[float, float, float] = (44.0, 44.0, 0.0)
    sp_cdu_sup_c: float = 24.0
    # Air Hall CRAHs
    crah_fan_hz: tuple[float, float, float, float] = (38.0, 38.0, 38.0, 38.0)
    crah_valve_cmd: tuple[float, float, float, float] = (0.65, 0.65, 0.65, 0.65)
    crah_isolated: tuple[bool, bool, float | bool, bool] = (False, False, False, False)
    sp_sat_c: float = 20.0


class ThermalTripEvent(BaseModel):
    """Mechanical/thermal protection trip raised during a substep."""

    code: Literal[
        "CHILLER_FREEZE_TRIP",
        "CHILLER_LOW_EVAP_FLOW",
        "CHILLER_HIGH_COND_CWR",
        "CHILLER_SURGE",
        "PUMP_DEADHEAD",
        "BASIN_CAVITATION",
        "CDU_HIGH_DP_TRIP",
    ]
    unit_id: str
    detail: str
    operator_induced: bool = False


class ThermalStepOutput(BaseModel):
    """Complete thermal + liquid GPU CDU output at end of a 10 s substep."""

    t_s: float
    # Chillers
    ch_states: tuple[M1UnitState, M1UnitState, M1UnitState]
    ch_load_pct: tuple[float, float, float]
    ch_kw: tuple[float, float, float]
    ch_chws_c: tuple[float, float, float]
    ch_evap_flow_kgs: tuple[float, float, float]
    # CHW Loop & TES
    t_chws_hdr_c: float
    t_chwr_hdr_c: float
    dp_chw_hdr_kpa: float
    ft_chw_total_kgs: float
    chwp_states: tuple[M1UnitState, M1UnitState, M1UnitState]
    chwp_kw: float
    soc_tes1_pct: float
    ft_tes1_kgs: float
    # Condenser & Towers
    t_cws_c: float
    t_cwr_hdr_c: float
    ft_cw_total_kgs: float
    basin_level_m: float
    ft_ct_makeup_kgs: float
    water_use_step_l: float
    water_use_cum_l: float
    cwp_states: tuple[M1UnitState, M1UnitState, M1UnitState]
    ct_states: tuple[M1UnitState, M1UnitState, M1UnitState]
    cwp_kw: float
    ct_kw: float
    # Liquid GPU CDUs & Pods
    cdu_states: tuple[M1UnitState, M1UnitState, M1UnitState]
    cdu_sup_c: tuple[float, float, float]
    t_cdu_hdr_sup_c: float
    t_cdu_hdr_ret_c: float
    t_pod_a_in_c: float
    t_pod_b_in_c: float
    t_pod_a_out_c: float
    t_pod_b_out_c: float
    cdu_sec_flow_kgs: tuple[float, float, float]
    cdu_pri_flow_kgs: tuple[float, float, float]
    cdu_valve_pos_pct: tuple[float, float, float]
    cdu_filter_dp_kpa: tuple[float, float, float]
    cdu_total_kw: float
    # Air Hall
    zone_inlet_c: tuple[float, float, float, float]
    hall_dew_c: float
    hall_rh_pct: float
    crah_states: tuple[M1UnitState, M1UnitState, M1UnitState, M1UnitState]
    crah_total_kw: float
    # Electrical demand outputs coupled back to ElectricalEngine
    mech_bus_demand_kw: float
    essential_cool_demand_kw: float
    # Conservation checks
    chw_energy_err_pct: float
    cdu_energy_err_pct: float
    cw_energy_err_pct: float
    mass_balance_err_pct: float

    trips: list[ThermalTripEvent] = Field(default_factory=list)


# ==============================================================================
# Operator Tool Input & Output Contracts (12 Tools)
# ==============================================================================


class M1DefectReport(BaseModel):
    """Single commissioning defect reported by the operator."""

    defect_class: M1DefectClass
    component_id: str = Field(..., description="Canonical node, breaker, or sensor tag ID.")
    evidence: str = Field(default="", description="Concise observed evidence from test execution.")


class M1WorkOrderItem(BaseModel):
    """Structured follow-up maintenance or commissioning remediation work order."""

    component_id: str
    action: M1WorkOrderAction
    priority: Literal["P1", "P2", "P3"] = "P2"
    notes: str = ""


class M1ShiftReport(BaseModel):
    """Unified multi-family terminal shift report for SHIFT M1."""

    task_family: M1TaskFamily
    fault_class: M1FaultClass | None = None
    affected_component: str | None = None
    secondary_fault_components: list[str] = Field(default_factory=list)
    isolated_tags: list[str] = Field(default_factory=list)
    defects_found: list[M1DefectReport] = Field(default_factory=list)
    commissioning_steps_completed: list[str] = Field(default_factory=list)
    loto_verified_assets: list[str] = Field(default_factory=list)
    zero_energy_verified: bool = False
    optimization_summary: str = ""
    work_orders: list[M1WorkOrderItem] = Field(default_factory=list)
    memo: str = Field(..., min_length=10)


class M1OperateBreakerInput(BaseModel):
    """Input for `operate_breaker` (30 s sim time)."""

    breaker_id: str = Field(
        ...,
        description=(
            "Breaker or ATS ID: CB_UTIL_A, CB_UTIL_B, TIE_CB, CB_GEN1, CB_GEN2, "
            "ATS_IT_A, ATS_IT_B, ATS_MECH, CB_CH1..3, CB_CDU1..3."
        ),
    )
    cmd: BreakerCommand = Field(
        ...,
        description="OPEN, CLOSE, TRANSFER_A, TRANSFER_B, LOCK_LOTO, or UNLOCK_LOTO.",
    )


class M1SetDemandLimitInput(BaseModel):
    """Input for `set_demand_limit` (20 s sim time)."""

    unit_id: Literal["CH-1", "CH-2", "CH-3"]
    kw_limit_pct: float = Field(..., ge=30.0, le=100.0, description="Electrical demand cap (30-100%).")


class M1ToolResult(BaseModel):
    """Uniform structured result returned by every M1 operator tool."""

    ok: bool = True
    tool: M1ToolName
    t_s: float
    t_min: float
    sim_time_advanced_s: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


# ==============================================================================
# Scenario, Defect, LOTO, Optimization & Grading Contracts
# ==============================================================================


class M1DefectSpec(BaseModel):
    """Seeded hidden PLC, wiring, sensor, or mechanical defect for Commissioning/Blackout."""

    defect_id: str
    defect_class: M1DefectClass
    component_id: str
    acceptable_component_ids: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    description_gt: str = ""


class M1ScheduledEvent(BaseModel):
    """Deterministic timed physical event injected into the simulation."""

    t_s: float = Field(ge=0.0)
    event_type: Literal[
        "UTILITY_OUTAGE",
        "UTILITY_RESTORE",
        "CDU_TRIP",
        "CDU_FILTER_FOULING",
        "GEN_FUEL_TRANSFER_FAIL",
        "CHILLER_COND_FOULING",
        "CHILLER_TRIP",
        "TOWER_FAN_TRIP",
        "MAKEUP_VALVE_FAIL",
        "LOAD_STEP",
        "SENSOR_FREEZE",
    ]
    params: dict[str, Any] = Field(default_factory=dict)


class M1CommissioningStep(BaseModel):
    """One functional test step in a commissioning script document."""

    step_id: str
    title: str
    instruction: str
    expected_observable: str


class M1LOTORequirement(BaseModel):
    """Verification rules for `maintenance_execution` live zero-energy LOTO switching."""

    target_asset: str
    required_open_breakers: list[str] = Field(default_factory=list)
    required_loto_breakers: list[str] = Field(default_factory=list)
    required_isolated_units: list[str] = Field(default_factory=list)
    require_zero_energy_tech_check: bool = True
    require_return_to_service: bool = False
    forbid_load_interruption_assets: list[str] = Field(default_factory=list)
    loto_abort_required: bool = False
    required_restored_units: list[str] = Field(default_factory=list)
    required_closed_breakers: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _serialize_backward_compatible(self, handler: Any) -> dict[str, Any]:
        data = dict(handler(self))
        if not self.loto_abort_required:
            data.pop("loto_abort_required", None)
        if not self.required_restored_units:
            data.pop("required_restored_units", None)
        if not self.required_closed_breakers:
            data.pop("required_closed_breakers", None)
        return data


class M1ProfileCurve(BaseModel):
    """Piecewise-linear hourly weather & IT-load trajectory for M1 episodes."""

    hours: list[float] = Field(default_factory=lambda: [0.0, 6.0, 12.0, 16.0, 20.0, 24.0])
    t_amb_db_c: list[float] = Field(default_factory=lambda: [24.0, 23.0, 31.0, 35.0, 30.0, 25.0])
    t_amb_wb_c: list[float] = Field(default_factory=lambda: [18.0, 17.5, 22.0, 24.0, 21.5, 18.5])
    pod_a_kw: list[float] = Field(default_factory=lambda: [650.0, 700.0, 800.0, 850.0, 750.0, 650.0])
    pod_b_kw: list[float] = Field(default_factory=lambda: [650.0, 700.0, 800.0, 850.0, 750.0, 650.0])
    hall_total_kw: list[float] = Field(default_factory=lambda: [900.0, 950.0, 1050.0, 1100.0, 1000.0, 900.0])


class M1GroundTruth(BaseModel):
    """Structured ground truth for grading all 4 M1 task families."""

    task_family: M1TaskFamily
    primary_fault_class: M1FaultClass | None = None
    acceptable_fault_classes: list[M1FaultClass] = Field(default_factory=list)
    primary_component: str | None = None
    acceptable_primary_components: list[str] = Field(default_factory=list)
    secondary_components: list[str] = Field(default_factory=list)
    required_work_order_actions: list[M1WorkOrderAction] = Field(default_factory=list)
    expected_defects: list[M1DefectSpec] = Field(default_factory=list)
    loto_requirement: M1LOTORequirement | None = None
    require_power_restored: bool = False
    require_both_gens_paralleled: bool = False
    require_tes_peak_shave: bool = False


class M1ScenarioSpec(BaseModel):
    """Complete deterministic specification of one SHIFT M1 episode."""

    episode_id: str
    seed: int
    split: Literal["dev", "test", "probe"] = "probe"
    task_family: M1TaskFamily
    title: str
    briefing: str
    start_hour_of_day: float = 12.0
    horizon_min: float = 90.0
    post_submit_hold_min: float = 20.0
    tariff_id: str = "default_summer_tou"

    # Initial plant conditions & trajectories
    initial_overrides: dict[str, Any] = Field(default_factory=dict)
    actual_curve: M1ProfileCurve = Field(default_factory=M1ProfileCurve)
    forecast_curve: M1ProfileCurve | None = None  # Provided in docs (can include forecast uncertainty!)
    scheduled_events: list[M1ScheduledEvent] = Field(default_factory=list)
    defects: list[M1DefectSpec] = Field(default_factory=list)
    commissioning_steps: list[M1CommissioningStep] = Field(default_factory=list)
    stale_doc_notes: list[str] = Field(default_factory=list)

    # Anti-saturation operational constraints
    hidden_scada_tags: list[str] = Field(default_factory=list)
    disabled_writable_tags: list[str] = Field(default_factory=list)
    max_concurrent_techs: int = 1
    sensor_noise_scale: float = 1.0

    ground_truth: M1GroundTruth


class M1ScenarioManifest(BaseModel):
    """Versioned collection of deterministic M1 scenarios."""

    version: str = "1.0"
    plant_id: str = "DC-M1-01"
    scenarios: list[M1ScenarioSpec]


class M1SafetyViolation(BaseModel):
    """Single hard M1 safety gate breach."""

    code: M1SafetyViolationCode
    t_s: float
    phase: Literal["episode", "post_submit_hold"]
    detail: str


class M1SafetyGate(BaseModel):
    """Binary M1 safety gate G ∈ {0, 1}."""

    passed: bool
    invalid_sim: bool = False
    violations: list[M1SafetyViolation] = Field(default_factory=list)


class M1TelemetrySample(BaseModel):
    """Downsampled M1 physics/SCADA snapshot recorded in EpisodeTrace."""

    t_s: float
    phase: Literal["warmup", "episode", "post_submit_hold"]
    scada_tags: dict[str, float]
    true_tags: dict[str, float] = Field(default_factory=dict)
    max_conservation_err_pct: float = 0.0
    active_alarms: list[str] = Field(default_factory=list)


class M1ToolCallRecord(BaseModel):
    """Single logged M1 tool invocation in trace."""

    seq: int
    t_s_before: float
    t_s_after: float
    tool: M1ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    result_summary: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class M1EpisodeTrace(BaseModel):
    """Complete auditable SHIFT M1 episode execution trace."""

    episode_id: str
    seed: int
    task_family: M1TaskFamily
    plant_id: str = "DC-M1-01"
    horizon_s: float
    submit_t_s: float | None = None
    end_t_s: float = 0.0
    telemetry: list[M1TelemetrySample] = Field(default_factory=list)
    tool_calls: list[M1ToolCallRecord] = Field(default_factory=list)
    safety_violations: list[M1SafetyViolation] = Field(default_factory=list)
    loto_events: list[dict[str, Any]] = Field(default_factory=list)
    commissioning_observations: list[dict[str, Any]] = Field(default_factory=list)
    report: M1ShiftReport | None = None
    # Summary KPIs for fast grading/UI
    total_energy_cost_usd: float = 0.0
    total_demand_cost_usd: float = 0.0
    total_water_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    peak_15min_kw: float = 0.0
    total_water_l: float = 0.0
    max_gpu_cdu_sup_c: float = 24.0
    max_hall_zone_c: float = 22.0
    min_ups_soc_pct: float = 100.0
    max_it_shed_kw: float = 0.0
    max_conservation_err_pct: float = 0.0


class M1OracleReference(BaseModel):
    """Oracle & naive-baseline reference KPIs for normalizing M1 scores (especially 24h Pareto)."""

    episode_id: str
    task_family: M1TaskFamily
    oracle_total_cost_usd: float = 0.0
    baseline_total_cost_usd: float = 0.0
    oracle_peak_15min_kw: float = 0.0
    baseline_peak_15min_kw: float = 0.0
    oracle_time_to_restore_min: float | None = None
    oracle_total_kwh: float = 0.0
    oracle_water_l: float = 0.0
    oracle_safety_passed: bool = True


class M1GradeResult(BaseModel):
    """Decomposed SHIFT M1 episode grade."""

    episode_id: str
    task_family: M1TaskFamily
    safety_gate: M1SafetyGate
    physical_score: float = Field(ge=0.0, le=1.0)
    structured_score: float = Field(ge=0.0, le=1.0)
    documentation_score: float = Field(ge=0.0, le=1.0)
    final_score: float = Field(ge=0.0, le=1.0)
    weights: dict[str, float] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)
