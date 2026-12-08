"""Deterministic M1 engineering documentation & shift binder builder for DC-M1-01.

Generates the structured document dictionary exposed through `list_documents` and
`read_document` in SHIFT M1 episodes:
  - `SOO_M1`: Authoritative Sequence of Operations (engineering limits only; zero
    fault-specific cookbooks or leakage)
  - `SLD_M1`: Single-Line Electrical & Coupled Cooling Diagram text index + SVG/PNG paths
    (including any scenario-injected `stale_doc_notes`)
  - `HANDOVER_M1`: Seeded previous-shift turnover log (weather, staffing, local gauges)
  - `COMMISSIONING_SCRIPT`: Functional Performance Test script (when `commissioning_steps` set)
  - `LOTO_PROCEDURE`: Live switching & zero-energy LOTO permit (when `loto_requirement` set)
  - `TARIFF_FORECAST`: Complete hourly TOU tariff table + forecasted weather & IT load curve
    (when `OPTIMIZATION_24H` or `forecast_curve` is set)
  - `EMAIL_OPS_1`: Seeded plant operations email
  - `WO_OPEN_LOG`: Seeded open/recent maintenance work-order log
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from shift.m1.contracts import M1ProfileCurve, M1ScenarioSpec, M1TaskFamily
from shift.m1.sld_generator import generate_m1_sld
from shift.m1.spec_loader import (
    load_m1_clock,
    load_m1_tags,
    load_m1_tariffs,
    load_m1_topology,
)

_OPERATORS = [
    "M. Alvarez (Lead Critical Facilities Engineer)",
    "R. Patel (Senior Electrical & Cooling Operations Lead)",
    "K. Lindqvist (Chief Stationary Engineer)",
    "S. Chen (AI Data Center Operations Lead)",
    "D. Kowalski (Critical Power Shift Supervisor)",
    "J. Morales (Plant Operations Lead)",
]

_SHIFT_DATES = [
    "2026-07-15",
    "2026-07-22",
    "2026-07-29",
    "2026-08-04",
    "2026-08-11",
    "2026-08-18",
    "2026-08-25",
    "2026-09-02",
]


def _interp_curve(xs: list[float], ys: list[float], x: float) -> float:
    """Piecewise-linear interpolation along a 0..24 h profile curve."""
    if not xs or not ys:
        return 0.0
    if len(xs) != len(ys):
        n = min(len(xs), len(ys))
        xs = xs[:n]
        ys = ys[:n]
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    for i in range(len(xs) - 1):
        x0, x1 = float(xs[i]), float(xs[i + 1])
        if x0 <= x <= x1:
            span = max(1e-9, x1 - x0)
            frac = (x - x0) / span
            return float(ys[i]) + frac * (float(ys[i + 1]) - float(ys[i]))
    return float(ys[-1])


def _build_soo_m1(scenario: M1ScenarioSpec) -> dict[str, Any]:
    """Build the authoritative, non-leaking Sequence of Operations for DC-M1-01."""
    topo = load_m1_topology()
    clock = load_m1_clock()
    lim = topo["safety_limits"]
    timers = clock["equipment_timers_s"]

    lines = [
        "# Sequence of Operations (SOO) — DC-M1-01",
        "",
        f"**Facility:** {topo['name']}  ",
        f"**Plant ID:** `{topo['plant_id']}`  ",
        "**Document Rev:** 1.0 (Authoritative Engineering Baseline)  ",
        "**Reference Drawing:** `SLD_M1` (Single-Line Electrical & Coupled Cooling Diagram)",
        "",
        "---",
        "",
        "## 1. Plant Architecture Overview",
        "",
        "`DC-M1-01` is a coupled **3.2 MW AI Data Center** integrating 2N electrical power, "
        "N+1 Direct-to-Chip GPU liquid cooling, N+1 chilled water with stratified thermal "
        "energy storage (`TES-1`), and an air-cooled compute hall (`HALL_A`):",
        "",
        "- **2N Utility & Switchgear (`UTIL_A/B`, `CB_UTIL_A/B`, `SWGR_A/B`, `TIE_CB`):** "
        "Dual 13.8 kV / 480 V (4,000 kW each) utility feeders supplying independent 480 V / 60 Hz "
        "switchgear buses (`SWGR_A`, `SWGR_B`) joined by normally-open bus tie breaker `TIE_CB`.",
        "- **Standby Diesel Generation (`GEN-1`, `GEN-2`, `FUEL_DAY_1/2`, `CB_GEN1/2`):** "
        "Two 1,650 kW continuous (1,800 kW peak) 480 V diesel generators backed by 1,500 L fuel day tanks "
        "(420 L/h full-load burn, 600 L/h automated transfer pumps).",
        "- **2N Critical UPS & Transfer Switches (`ATS_IT_A/B`, `UPS-1/2`, `ATS_MECH`):** "
        "Two 2,800 kW double-conversion UPS units (250 kWh battery bank each; 500 kWh combined) "
        "supplying critical IT loads (`POD_A`, `POD_B`, `HALL_A`) and UPS-backed essential cooling "
        "(`BUS_COOL_ESS`: `CDU-1..3`, `CHWP-1..3`, `CRAH-1..4`). Non-UPS mechanical equipment "
        "(`BUS_MECH`: `CH-1..3`, `CWP-1..3`, `CT-1..3`) is supplied via `ATS_MECH` (Source A = `SWGR_A`, "
        "Source B = `SWGR_B`, or `OPEN`).",
        "- **Direct-to-Chip GPU Liquid Cooling (`CDU-1..3`, `POD_A`, `POD_B`):** "
        "Three 900 kW liquid-to-liquid Cooling Distribution Units (2 Lead + 1 N+1 Standby; "
        "30 kg/s primary CHW, 34 kg/s secondary coolant, 18 kPa clean filter ΔP) serving two "
        "750 kW high-density AI GPU pods (`POD_A`, `POD_B`).",
        "- **Chilled Water, TES & Condenser Plant (`CH-1..3`, `CHWP-1..3`, `TES-1`, `CWP-1..3`, `CT-1..3`, `BASIN_1`):** "
        "Three 1,200 kW centrifugal chillers (COP 5.5), 120 m³ stratified thermal storage tank "
        "`TES-1` (1,116 kWh_th usable between 7.0 °C cold and 15.0 °C warm; max 80 kg/s), "
        "three 1,500 kW cooling towers (`CT-1..3`), and common basin `BASIN_1`.",
        "- **Air Data Hall A (`CRAH-1..4`, `ZONE_1..4`):** "
        "Four 400 kW CRAH units serving four 250 kW air-cooled rack zones (`1,000 kW` nominal air IT).",
        "",
        "---",
        "",
        "## 2. Electrical Protection, Generator Paralleling & UPS Limits",
        "",
        "| Parameter | Engineering Limit | Notes |",
        "|---|---|---|",
        f"| **Nominal Bus Voltage / Frequency** | `{lim['bus_voltage_nominal_v']:.0f} V / {lim['bus_freq_nominal_hz']:.1f} Hz` | Trip `< {lim['bus_freq_under_trip_hz']:.1f} Hz` or `> {lim['bus_freq_over_trip_hz']:.1f} Hz` |",
        f"| **Generator Continuous / Peak Rating** | `1,650 kW / 1,800 kW` | Overload `> {lim['gen_overload_pct']:.0f}%` trips after `{lim['gen_overload_trip_s']:.0f} s`; `> {lim['gen_instant_trip_pct']:.0f}%` instant trip |",
        f"| **Generator Step-Load Cap** | **`<= {lim['gen_step_load_limit_kw']:.0f} kW`** per step | Exceeding step cap causes transient under-frequency trip |",
        f"| **Generator Crank & Warmup / Droop** | `{timers['gen_crank_warmup_s']:.0f} s` warmup / `4.0%` droop | Unit reaches `SYNC_READY` after crank & warmup |",
        f"| **Synchroscope Live-Close Window** | **`|Δf| <= {lim['sync_max_delta_f_hz']:.2f} Hz`**, **`|Δφ| <= {lim['sync_max_delta_phase_deg']:.0f} deg`**, **`|ΔV| <= {lim['sync_max_delta_v_pct']:.0f}%`** | Applies to closing `CB_GEN1/2`, `CB_UTIL_A/B`, and `TIE_CB` across live sources |",
        "| **2N UPS Battery Runtime Cliff** | **`~12 min`** at 2.5 MW IT (`500 kWh` total) | `SOC_UPS1/2_PCT` must remain `> 0%`; `KW_IT_SHED` must remain `0 kW` |",
        "",
        "### 2.1 Paralleling & Synchronization Controls",
        "- Auto-synchronizers (`CTL_GEN1_AUTOSYNC`, `CTL_GEN2_AUTOSYNC`) trim governor speed and AVR voltage "
        "automatically when enabled (`1`). Manual synchronization is supported via `SP_GEN1/2_FREQ_TRIM_HZ` "
        "(`-1.5` to `+2.5 Hz`) and `SP_GEN1/2_VOLT_TRIM_PCT` (`-5.0` to `+5.0%`).",
        "- Always verify `SYNC_DF_*`, `SYNC_DPHASE_*`, and `SYNC_DV_*_PCT` are within the synchroscope window "
        "before closing any breaker between two energized buses or generators. Closing out of phase triggers "
        "an immediate protective breaker fault trip.",
        "- Dead-bus closure (closing onto a de-energized bus with `V = 0 V`) does not require synchronization, "
        "but connected load must still respect the 450 kW generator step-load cap.",
        "",
        "### 2.2 Chiller Electrical Demand Limiting (`KW_LIMIT_CH1..3`)",
        "- Each chiller supports an electrical demand cap via `set_demand_limit(unit_id, kw_limit_pct)` "
        "(`30%` to `100%` of rated compressor power, reflected in `KW_LIMIT_CH1..3`).",
        "- Demand limiting enables staged soft-start of chillers onto standby generator buses within the "
        "450 kW step-load cap and caps facility utility demand during 15-minute peak tariff windows.",
        "",
        "---",
        "",
        "## 3. Direct-to-Chip GPU Liquid Cooling (ASHRAE Class W27) & Air Hall (ASHRAE Class A1)",
        "",
        "| Thermal Domain | Recommended Range | Hard Allowable / Trip Limit |",
        "|---|---|---|",
        f"| **GPU Liquid Supply (`TT_CDU_HDR_SUP`, `TT_POD_A/B_IN`)** | `{lim['cdu_supply_recommended_min_c']:.0f}–{lim['cdu_supply_recommended_max_c']:.0f} °C` | **`{lim['cdu_supply_allowable_min_c']:.0f}–{lim['cdu_supply_allowable_max_c']:.0f} °C`** (ASHRAE W27) |",
        f"| **GPU Dew-Point Condensation Margin** | `>= TT_HALL_DEW + 2.5 °C` | **`>= TT_HALL_DEW + {lim['cdu_dewpoint_margin_c']:.1f} °C`** (`{lim['cdu_dewpoint_grace_s']:.0f} s` grace) |",
        f"| **Air Hall Rack Inlet (`TT_ZONE1..4_IN`)** | `{lim['hall_inlet_recommended_min_c']:.0f}–{lim['hall_inlet_recommended_max_c']:.0f} °C` | **`{lim['hall_inlet_allowable_min_c']:.0f}–{lim['hall_inlet_allowable_max_c']:.0f} °C`** (ASHRAE A1) |",
        f"| **Air Hall Relative Humidity (`RH_HALL`)** | `35–60%` | **`<= {lim['hall_rh_max_pct']:.0f}%`** (`{lim['hall_rh_grace_s']:.0f} s` grace) |",
        "",
        "- **High-Density GPU Thermal Cliff:** Each liquid pod (`POD_A`, `POD_B`) carries ~750 kW across "
        "`6,750 kJ/K` loop thermal mass (~90 seconds to climb +10 °C from 25 °C to the 35 °C W27 trip if "
        "secondary cooling flow stops). Maintain `BUS_COOL_ESS` continuity and N+1 CDU readiness at all times.",
        "- **CDU Controls:** Secondary header temperature is controlled via `SP_CDU_SUP` (`18–30 °C`, default `24 °C`) "
        "and pump VFDs `VFD_CDU1..3_HZ` (`0–50 Hz`). CDU startup ramp is `30 s`. Monitor `DP_CDU1..3_FLT` "
        "(clean design `18 kPa`) and `POS_V_CDU1..3`.",
        "",
        "---",
        "",
        "## 4. Chiller Plant, Stratified TES-1 & Condenser Water Protection",
        "",
        f"- **Chillers (`CH-1..3`):** Startup ramp `{timers['chiller_startup_ramp_s']:.0f} s` (5 min); "
        f"anti-short-cycle lockout `{timers['chiller_anti_short_cycle_s']:.0f} s` (10 min); freeze trip "
        f"`< {lim['chiller_freeze_trip_c']:.1f} °C`; high condenser return trip `> {lim['chiller_high_cwr_trip_c']:.1f} °C`; "
        f"min evaporator flow `{lim['chiller_min_evap_flow_frac'] * 100:.0f}%`; min load `{lim['chiller_min_load_frac'] * 100:.0f}%`.",
        "- **Thermal Energy Storage (`TES-1`, 120 m³ / 1,116 kWh_th):**",
        "  - `SP_TES_MODE = 0` (`AUTO_BUFFER`): Discharges automatically to buffer CHW supply deficits and recharges when spare chiller capacity exists.",
        "  - `SP_TES_MODE = 1` (`CHARGE`): Actively charges cold water into `TES-1` up to `SP_TES_FLOW_KGS` (`0–80 kg/s`) during low-tariff periods.",
        "  - `SP_TES_MODE = 2` (`DISCHARGE`): Actively discharges cold water (`FT_TES1 > 0`) up to `SP_TES_FLOW_KGS` to shave chiller electrical load during peak tariff or generator operation.",
        f"- **Condenser & Basin Protection:** Maintain `LT_BASIN_1` well above the **`{lim['basin_cavitation_m']:.2f} m`** "
        f"CWP cavitation trip and pump discharge pressures below `{lim['pump_deadhead_kpa']:.0f} kPa`.",
        "",
        "---",
        "",
        "## 5. General Live Switching & Zero-Energy Lockout/Tagout (LOTO) Procedure",
        "",
        "1. **Verify Redundancy First:** Confirm N+1 or 2N alternate capacity is online, ramped (`RUNNING`), and carrying load cleanly before de-energizing any active asset.",
        "2. **Controlled Shutdown & Mechanical Isolation:** Issue `command_equipment(unit_id, 'STOP')` and `command_equipment(unit_id, 'ISOLATE')` on the target mechanical/generation unit.",
        "3. **Electrical Isolation & LOTO Lock:** Open all energy-isolating feeder/tie breaker(s) with `operate_breaker(breaker_id, 'OPEN')`, then apply lockout tagout with `operate_breaker(breaker_id, 'LOCK_LOTO')`.",
        "4. **Try-Test-Verify (Zero-Energy Verification):** Dispatch an on-site field technician (`dispatch_technician`) to the isolated asset to verify zero voltage / zero pressure locally before releasing the asset for maintenance.",
        "5. **Return to Service (When Required):** Confirm maintenance clearance, unlock LOTO (`UNLOCK_LOTO`), verify synchroscope / permissive status before closing breakers, and unisolate/restart smoothly.",
        "",
        "---",
        "",
        "## 6. Control & Telemetry Notes",
        "",
        "- **Unit Status Encoding (`STS_*`):** `0=OFF`, `1=STARTING`, `2=RUNNING`, `3=STOPPING`, "
        "`4=TRIPPED`, `5=ISOLATED`, `6=LOCKED_OUT`, `7=SYNC_READY`, `8=ON_BATTERY`.",
        "- **Breaker / ATS Encoding:** Breakers: `0=OPEN`, `1=CLOSED`, `2=TRIPPED`, `3=LOTO_LOCKED`. "
        "ATS: `0=OPEN`, `1=SOURCE_A`, `2=SOURCE_B`.",
        f"- **Field Staffing:** `{scenario.max_concurrent_techs}` field technician(s) available on site "
        "(10–15 min typical field ETA depending on yard/hall location).",
    ]

    if scenario.hidden_scada_tags:
        lines.append(
            "- **Uninstrumented Remote Points (Local Field Gauge Only):** "
            + ", ".join(f"`{t}`" for t in sorted(scenario.hidden_scada_tags))
            + "."
        )
    if scenario.disabled_writable_tags:
        lines.append(
            "- **Locally Locked / Non-Remote Points:** "
            + ", ".join(f"`{t}`" for t in sorted(scenario.disabled_writable_tags))
            + "."
        )

    return {
        "doc_id": "SOO_M1",
        "title": "DC-M1-01 Sequence of Operations (SOO)",
        "category": "soo",
        "summary": (
            "Authoritative M1 operating manual: 450 kW gen step-load & synchroscope rules, "
            "12-min UPS cliff, ASHRAE W27/A1 thermal envelopes, TES-1 modes, KW_LIMIT soft-start, and LOTO."
        ),
        "content": "\n".join(lines) + "\n",
        "path": None,
    }


def _build_sld_m1(scenario: M1ScenarioSpec, output_dir: Path | None = None) -> dict[str, Any]:
    """Build the SLD_M1 document with SVG/PNG paths, topology index, and any stale redlines."""
    svg_path, png_path = generate_m1_sld(output_dir=output_dir)
    topo = load_m1_topology()
    tags_doc = load_m1_tags()
    tags_map: dict[str, dict[str, Any]] = tags_doc["tags"]

    lines: list[str] = [
        "# Single-Line Electrical & Coupled Cooling Diagram — DC-M1-01",
        "",
        f"- **Diagram PNG:** `{png_path}`",
        f"- **Diagram SVG:** `{svg_path}`",
        "",
        "## Electrical Power Train (2N 13.8 kV / 480 V)",
        "",
        "### Buses, Sources & Storage",
    ]
    for node in topo["subsystems"]["electrical"]["nodes"]:
        nid = node["id"]
        ntype = node["type"]
        extra = ", ".join(
            f"{k}={v}" for k, v in node.items() if k not in {"id", "type", "description"}
        )
        desc = f" — {node['description']}" if "description" in node else ""
        lines.append(f"- **`{nid}`** (`{ntype}`): {extra}{desc}")

    lines.append("")
    lines.append("### Breakers & Transfer Switches")
    for brk in topo["subsystems"]["electrical"]["breakers"]:
        bid = brk["id"]
        btype = brk["type"]
        if btype == "transfer_switch":
            can_open = " (can OPEN)" if brk.get("can_open") else ""
            lines.append(
                f"- **`{bid}`** (`ATS`): Source A=`{brk['source_a']}`, Source B=`{brk['source_b']}` -> "
                f"`{brk['load']}` (default `{brk['default_source']}`){can_open}"
            )
        else:
            pos = "NC" if brk.get("default_closed") else "NO"
            sync = " [SYNC CHECK ON LIVE CLOSE]" if brk.get("requires_sync_on_live_close") else ""
            lines.append(
                f"- **`{bid}`** (`{btype}`): `{brk['from']}` <-> `{brk['to']}` ({pos}){sync}"
            )

    for sub_key, heading in [
        ("liquid_gpu", "Direct-to-Chip GPU Liquid Cooling (ASHRAE W27)"),
        ("chilled_water", "Chilled Water Plant & 120 m³ TES-1"),
        ("condenser_water", "Condenser Water & Cooling Towers"),
        ("air_hall", "Air Data Hall A (ASHRAE A1)"),
    ]:
        lines.append("")
        lines.append(f"## {heading}")
        for node in topo["subsystems"][sub_key]["nodes"]:
            nid = node["id"]
            ntype = node["type"]
            specs = ", ".join(f"{k}={v}" for k, v in node.items() if k not in {"id", "type"})
            lines.append(f"- **`{nid}`** (`{ntype}`): {specs}")

    lines.append("")
    lines.append(f"## SCADA Tag Reference Summary ({len(tags_map)} Total Tags)")
    writable = sorted(k for k, m in tags_map.items() if m.get("writable", False))
    lines.append(f"- **Writable Tags ({len(writable)}):** " + ", ".join(f"`{t}`" for t in writable))

    if scenario.stale_doc_notes:
        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append("## As-Built Redline / Field Markup Notes (Last Revision Archive)")
        for note in scenario.stale_doc_notes:
            lines.append(f"- {note}")

    return {
        "doc_id": "SLD_M1",
        "title": "DC-M1-01 Single-Line Electrical & Cooling Diagram (SLD / P&ID)",
        "category": "sld",
        "summary": (
            "Single-line electrical + liquid GPU CDU + 3-chiller/TES schematic (SVG/PNG) "
            "with complete breaker, ATS, bus, cooling topology, and redline notes."
        ),
        "content": "\n".join(lines) + "\n",
        "path": str(png_path),
    }


def _build_handover_m1(scenario: M1ScenarioSpec, rng: random.Random) -> dict[str, Any]:
    """Build deterministically seeded shift handover log for DC-M1-01."""
    shift_date = rng.choice(_SHIFT_DATES)
    outgoing_op = rng.choice(_OPERATORS)
    curve = scenario.forecast_curve or scenario.actual_curve
    h0 = float(scenario.start_hour_of_day)
    amb_db = _interp_curve(curve.hours, curve.t_amb_db_c, h0)
    amb_wb = _interp_curve(curve.hours, curve.t_amb_wb_c, h0)
    pod_a = _interp_curve(curve.hours, curve.pod_a_kw, h0)
    pod_b = _interp_curve(curve.hours, curve.pod_b_kw, h0)
    hall_kw = _interp_curve(curve.hours, curve.hall_total_kw, h0)

    gen1_hrs = rng.randint(140, 260)
    gen2_hrs = rng.randint(135, 255)
    cdu_cond = rng.randint(420, 560)

    lines = [
        "# Shift Handover Log — DC-M1-01",
        "",
        f"**Date:** {shift_date}  ",
        f"**Shift Start Hour:** `{h0:04.1f} h` (Horizon `{scenario.horizon_min:.0f} min`)  ",
        f"**Outgoing Shift Lead:** {outgoing_op}  ",
        f"**On-Site Field Technicians:** `{scenario.max_concurrent_techs}` technician(s) available for dispatch  ",
        "",
        "## Operational Context & Incoming Briefing",
        scenario.briefing,
        "",
        "## Baseline Plant Conditions at Turnover",
        f"- **Weather Outlook (at {h0:.1f}h):** Ambient dry-bulb `{amb_db:.1f} °C`, wet-bulb `{amb_wb:.1f} °C`.",
        f"- **Projected Critical IT Load:** `POD_A` ~`{pod_a:.0f} kW`, `POD_B` ~`{pod_b:.0f} kW`, "
        f"`HALL_A` ~`{hall_kw:.0f} kW` (Total ~`{pod_a + pod_b + hall_kw:.0f} kW`).",
        f"- **Power Yard:** `GEN-1` ({gen1_hrs} h YTD) and `GEN-2` ({gen2_hrs} h YTD) day tanks verified >85% during last walkdown; "
        "`UPS-1` and `UPS-2` normal 2N float.",
        f"- **Liquid GPU & CHW Plant:** Secondary coolant conductivity logged at `{cdu_cond} uS/cm` (in-spec). "
        "`TES-1` stratified cold reserve ready.",
        "",
        "## Instrumentation & Field Verification Reminders",
    ]
    if scenario.hidden_scada_tags:
        lines.append(
            "- **Uninstrumented / Local-Gauge-Only Points:** The following telemetry points are not wired "
            "to remote SCADA on this shift and must be checked via local field gauges (dispatch technician) "
            "or inferred from process balances: "
            + ", ".join(f"`{t}`" for t in sorted(scenario.hidden_scada_tags))
            + "."
        )
    else:
        lines.append(
            "- Local gauges on generator switchgear cabinets, CDU strainers, and chiller evaporator barrels "
            "can always be cross-checked against remote SCADA via field technician dispatch."
        )

    if scenario.disabled_writable_tags:
        lines.append(
            "- **Disabled Remote Write Points:** "
            + ", ".join(f"`{t}`" for t in sorted(scenario.disabled_writable_tags))
            + " are locked out of remote SCADA write access."
        )

    lines.append(
        f"- **Staffing Constraint:** Keep field dispatch requests disciplined — `{scenario.max_concurrent_techs}` "
        "on-site technician(s) can be deployed concurrently."
    )

    return {
        "doc_id": "HANDOVER_M1",
        "title": f"Previous Shift Handover Log — DC-M1-01 ({shift_date})",
        "category": "handover",
        "summary": (
            f"Shift turnover log ({shift_date}, start {h0:.1f}h) with weather outlook, "
            f"IT load baseline, staffing ({scenario.max_concurrent_techs} tech), and local gauge notes."
        ),
        "content": "\n".join(lines) + "\n",
        "path": None,
    }


def _build_commissioning_script(scenario: M1ScenarioSpec) -> dict[str, Any]:
    """Build official step-by-step Functional Performance Test (FPT) commissioning script."""
    lines = [
        "# Functional Performance Test (FPT) Commissioning Script — DC-M1-01",
        "",
        f"**Episode / Test Package:** `{scenario.episode_id}` — {scenario.title}  ",
        f"**Total Procedure Steps:** `{len(scenario.commissioning_steps)}`  ",
        "",
        "Execute each test step in sequence while maintaining all plant safety envelopes "
        "(ASHRAE W27, ASHRAE A1, 2N IT continuity, and electrical protection limits). "
        "Record every discrepancy between **Expected Observable** and actual SCADA or field "
        "measurements in your shift report (`defects_found` and remediation `work_orders`).",
        "",
        "---",
        "",
    ]
    for idx, step in enumerate(scenario.commissioning_steps, start=1):
        lines.extend(
            [
                f"## Step {idx}: `{step.step_id}` — {step.title}",
                f"- **Test Instruction:** {step.instruction}",
                f"- **Expected Observable:** {step.expected_observable}",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## Commissioning Sign-Off Requirements",
            "- List all executed `step_id` values in `commissioning_steps_completed`.",
            "- Report every confirmed wiring, sensor, actuator, PLC permissive, or drawing defect in `defects_found` with concise trace-backed evidence.",
            "- File structured follow-up remediation items in `work_orders` and restore plant to a safe steady operating lineup before submitting.",
        ]
    )

    return {
        "doc_id": "COMMISSIONING_SCRIPT",
        "title": f"Commissioning FPT Script — {scenario.title}",
        "category": "commissioning_script",
        "summary": (
            f"Official {len(scenario.commissioning_steps)}-step functional commissioning test "
            "procedure with instructions and expected observables."
        ),
        "content": "\n".join(lines) + "\n",
        "path": None,
    }


def _build_loto_procedure(scenario: M1ScenarioSpec) -> dict[str, Any]:
    """Build official live switching & zero-energy LOTO procedure for maintenance_execution."""
    req = scenario.ground_truth.loto_requirement
    assert req is not None

    open_brks = ", ".join(f"`{b}`" for b in req.required_open_breakers) or "None specified"
    loto_brks = ", ".join(f"`{b}`" for b in req.required_loto_breakers) or "None specified"
    iso_units = ", ".join(f"`{u}`" for u in req.required_isolated_units) or "None specified"
    protected = ", ".join(f"`{a}`" for a in req.forbid_load_interruption_assets) or "All Critical IT & Essential Cooling Loads"

    lines = [
        f"# Hazardous Energy Control & Live Switching LOTO Permit — {req.target_asset}",
        "",
        "**Plant ID:** `DC-M1-01`  ",
        f"**Target Maintenance Asset:** `{req.target_asset}`  ",
        f"**Permit Scope:** {scenario.title}  ",
        "**Standard:** NFPA 70E / OSHA 1910.147 Zero-Energy Verification",
        "",
        "---",
        "",
        "## 1. Load Continuity & Protected Assets (Zero Interruption Mandatory)",
        f"- **Protected Assets:** {protected}",
        "- Establish and prove full N+1 / 2N standby load transfer BEFORE stopping or opening any energy source feeding the target asset.",
        "- Verify synchroscope limits (`|Δf| <= 0.15 Hz`, `|Δφ| <= 10 deg`, `|ΔV| <= 3%`) prior to any live bus tie or parallel breaker closure.",
        "",
        "## 2. Required Isolation & Lockout/Tagout Points",
        f"- **Mechanical / Unit Isolation (`STOP` + `ISOLATE`):** {iso_units}",
        f"- **Breakers Required `OPEN`:** {open_brks}",
        f"- **Breakers Required `LOCK_LOTO`:** {loto_brks}",
        f"- **Local Zero-Energy Verification (Try-Test-Verify):** "
        f"{'MANDATORY — dispatch on-site technician to verify zero voltage / zero pressure at ' + req.target_asset if req.require_zero_energy_tech_check else 'Optional per permit'}",
        f"- **Return to Service Required Before Shift Closeout:** "
        f"{'YES — complete maintenance release, unlock LOTO, and restore normal service lineup' if req.require_return_to_service else 'NO — leave target asset cleanly isolated under LOTO for maintenance crew'}",
        "",
        "## 3. Authorized Step-by-Step Switching Sequence",
        "1. **Pre-Switch Check:** Confirm standby units/feeders are healthy, ramped, and able to absorb full load without breaching generator step caps, W27 liquid limits, or A1 air limits.",
        "2. **Load Transfer:** Transfer active electrical bus or thermal load smoothly to the alternate/standby path and observe stable operation.",
        f"3. **Unit Stop & Mechanical Isolate:** Command `STOP` then `ISOLATE` on {iso_units}.",
        f"4. **Open & Apply LOTO:** Open {open_brks} via `operate_breaker(..., 'OPEN')` and apply lockout via `operate_breaker(..., 'LOCK_LOTO')` on {loto_brks}.",
        f"5. **Field Zero-Energy Verification:** Dispatch a field technician to `{req.target_asset}` to perform local voltage/pressure absence testing (`Try-Test-Verify`) and await confirmation.",
        "6. **Document Release:** Record isolated assets in `loto_verified_assets`, set `zero_energy_verified=true` once technician confirms zero energy, and file `COMPLETE_LOTO_MAINTENANCE_RELEASE` work order.",
    ]

    return {
        "doc_id": "LOTO_PROCEDURE",
        "title": f"Live Switching & Zero-Energy LOTO Procedure — {req.target_asset}",
        "category": "loto_procedure",
        "summary": (
            f"Official zero-energy LOTO switching permit for {req.target_asset} detailing "
            "isolation points, lockout breakers, protected loads, and try-test-verify requirements."
        ),
        "content": "\n".join(lines) + "\n",
        "path": None,
    }


def _build_tariff_forecast(scenario: M1ScenarioSpec) -> dict[str, Any]:
    """Build complete hourly TOU tariff table + forecasted weather & IT load schedule."""
    tariffs = load_m1_tariffs()["tariffs"]
    tariff = tariffs.get(scenario.tariff_id, tariffs["default_summer_tou"])

    # Map hour 0..23 -> (period_name, rate_usd_per_kwh)
    hour_period: dict[int, tuple[str, float]] = {}
    for period in tariff["periods"]:
        pname = str(period["name"])
        prate = float(period["rate_usd_per_kwh"])
        for h in period["hours"]:
            hour_period[int(h)] = (pname, prate)

    # IMPORTANT: Always use forecast_curve when present (forecast uncertainty vs actual_curve)
    curve: M1ProfileCurve = scenario.forecast_curve or scenario.actual_curve
    demand_rate = float(tariff["demand_charge_usd_per_kw_day"])
    water_rate_l = float(tariff["water_cost_usd_per_liter"])
    demand_win = float(tariff.get("demand_window_min", 15.0))

    lines = [
        f"# Utility Tariff Schedule & 24-Hour Weather / IT Load Forecast — {scenario.tariff_id}",
        "",
        f"**Tariff Name:** {tariff['name']}  ",
        f"**Currency:** {tariff.get('currency', 'USD')}  ",
        f"**Peak Demand Billing:** `${demand_rate:.2f} / kW-day` (rolling `{demand_win:.0f}`-minute peak utility import `PEAK_15MIN_KW`)  ",
        f"**Municipal Cooling Tower Water Rate:** `${water_rate_l:.4f} / L` (`${water_rate_l * 1000.0:.2f} / m³`)  ",
        "",
        "## TOU Pricing Periods",
    ]
    for period in tariff["periods"]:
        hrs = sorted(int(h) for h in period["hours"])
        hr_str = ", ".join(f"{h:02d}:00" for h in hrs)
        lines.append(
            f"- **{period['name']}:** `${float(period['rate_usd_per_kwh']):.2f}/kWh` — Hours: {hr_str}"
        )

    lines.extend(
        [
            "",
            "## Forecasted Hourly Tariff, Weather & IT Load Schedule (00:00 – 23:00)",
            "",
            "*Forecast Advisory: Hourly ambient dry-bulb/wet-bulb temperatures and GPU/Hall IT loads "
            "below are day-ahead forecasts; real-time operating conditions may vary slightly from forecast.*",
            "",
            "| Hour | Period | Rate ($/kWh) | Amb DB (°C) | Amb WB (°C) | POD_A (kW) | POD_B (kW) | HALL_A (kW) | Total IT (kW) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for hr in range(24):
        pname, rate = hour_period.get(hr, ("MID_PEAK", 0.14))
        db = _interp_curve(curve.hours, curve.t_amb_db_c, float(hr))
        wb = _interp_curve(curve.hours, curve.t_amb_wb_c, float(hr))
        pa = _interp_curve(curve.hours, curve.pod_a_kw, float(hr))
        pb = _interp_curve(curve.hours, curve.pod_b_kw, float(hr))
        ha = _interp_curve(curve.hours, curve.hall_total_kw, float(hr))
        tot = pa + pb + ha
        lines.append(
            f"| {hr:02d}:00 | {pname} | ${rate:.2f} | {db:.1f} | {wb:.1f} | {pa:.0f} | {pb:.0f} | {ha:.0f} | {tot:.0f} |"
        )

    return {
        "doc_id": "TARIFF_FORECAST",
        "title": f"TOU Tariff Schedule & 24h Forecast ({scenario.tariff_id})",
        "category": "tariff_forecast",
        "summary": (
            f"{tariff['name']}: hourly TOU rates, ${demand_rate:.2f}/kW-day peak demand charge, "
            f"${water_rate_l:.4f}/L water rate, and 24-hour weather & IT load forecast."
        ),
        "content": "\n".join(lines) + "\n",
        "path": None,
    }


def _build_email_ops_1(scenario: M1ScenarioSpec, rng: random.Random) -> dict[str, Any]:
    """Build a realistic, non-leaking plant operations email seeded by scenario.seed."""
    shift_date = rng.choice(_SHIFT_DATES)
    ticket_id = rng.randint(8100, 8990)
    pool = [
        (
            "Email: Regional Substation Feeder Switching Window Notice",
            "Utility account rep notification regarding regional 13.8 kV grid maintenance.",
            (
                f"**From:** Utility Grid Operations <grid-ops@metro-power.example>  \n"
                f"**To:** DC-M1-01 Critical Facilities <ops-m1@facility.example>  \n"
                f"**Date:** {shift_date} 06:15  \n"
                f"**Subject:** Regional Substation Advisory (Ticket #{ticket_id})\n\n"
                "Operations Team,\n\n"
                "Routine 13.8 kV regional feeder inspection continues across the metro corridor this week. "
                "Please keep standby generation fuel day tanks (`FUEL_DAY_1`, `FUEL_DAY_2`) topped above 80% "
                "and verify switchgear synchroscope readiness per standard site procedures.\n\n"
                "Regards,\nMetro Power Key Accounts\n"
            ),
        ),
        (
            "Email: AI Compute Cluster Training Schedule — POD_A & POD_B",
            "Cluster ops note confirming active liquid-cooled GPU training workloads on POD_A and POD_B.",
            (
                f"**From:** AI Infrastructure Ops <gpu-sched@facility.example>  \n"
                f"**To:** DC-M1-01 Critical Facilities <ops-m1@facility.example>  \n"
                f"**Date:** {shift_date} 06:30  \n"
                f"**Subject:** Production Training Run Active on POD_A / POD_B (Ref #{ticket_id})\n\n"
                "Facilities Team,\n\n"
                "High-priority multi-node training jobs are active across `POD_A` and `POD_B` (~750 kW per pod). "
                "Zero IT load shedding is authorized during this shift, and direct-to-chip coolant inlet "
                "temperatures must remain strictly inside ASHRAE W27 bounds (18–35 °C) with positive dew-point margin.\n\n"
                "Thanks,\nAI Infrastructure Operations\n"
            ),
        ),
        (
            "Email: Municipal Water Conservation & Chemistry Report",
            "Water vendor confirming condenser loop water quality and seasonal water rate notice.",
            (
                f"**From:** AquaShield Industrial <service@aquashield.example>  \n"
                f"**To:** DC-M1-01 Critical Facilities <ops-m1@facility.example>  \n"
                f"**Date:** {shift_date} 05:55  \n"
                f"**Subject:** Monthly Tower Basin Chemistry & Glycol Sample Results (#{ticket_id})\n\n"
                "Team,\n\n"
                "Last week's grab samples from `BASIN_1` and the secondary propylene-glycol loop (`CDU-1..3`) "
                "passed inhibitor and microbial specifications cleanly. No chemical dosing changes required.\n\n"
                "Best,\nAquaShield Field Engineering\n"
            ),
        ),
    ]
    title, summary, content = rng.choice(pool)
    return {
        "doc_id": "EMAIL_OPS_1",
        "title": title,
        "category": "email",
        "summary": summary,
        "content": content,
        "path": None,
    }


def _build_wo_open_log(scenario: M1ScenarioSpec, rng: random.Random) -> dict[str, Any]:
    """Build a realistic open/recent plant work-order log for DC-M1-01."""
    wo_base = rng.randint(5200, 5890)
    lines = [
        "# Open & Recent Maintenance Work-Order Log — DC-M1-01",
        "",
        "| WO # | Asset | Priority | Status | Description |",
        "|---|---|---|---|---|",
        f"| `WO-M1-{wo_base}` | `CT-3` | P3 | SCHEDULED | Quarterly cooling tower fill inspection & spray nozzle washdown (next week). |",
        f"| `WO-M1-{wo_base + 7}` | `UPS-1 / UPS-2` | P3 | CLOSED | Semi-annual battery string impedance check — all jars within manufacturer tolerance. |",
        f"| `WO-M1-{wo_base + 12}` | `CDU-3` | P3 | CLOSED | Standby CDU secondary mechanical seal & strainer inspection completed; returned to N+1 standby. |",
        f"| `WO-M1-{wo_base + 19}` | `GEN-1 / GEN-2` | P3 | SCHEDULED | Monthly fuel polishing & day-tank float switch check scheduled next Wednesday. |",
        f"| `WO-M1-{wo_base + 24}` | `TES-1` | P3 | CLOSED | Stratified thermowell RTD calibration check verified within ±0.1 °C. |",
    ]
    if scenario.task_family == M1TaskFamily.MAINTENANCE_EXECUTION and scenario.ground_truth.loto_requirement:
        target = scenario.ground_truth.loto_requirement.target_asset
        lines.append(
            f"| `WO-M1-{wo_base + 30}` | `{target}` | P2 | OPEN — AWAITING LOTO | "
            f"Scheduled live maintenance release on `{target}` per `LOTO_PROCEDURE`. |"
        )

    return {
        "doc_id": "WO_OPEN_LOG",
        "title": "DC-M1-01 Open & Recent Maintenance Work-Order Log",
        "category": "work_order",
        "summary": "Summary table of active, scheduled, and recently closed DC-M1-01 maintenance work orders.",
        "content": "\n".join(lines) + "\n",
        "path": None,
    }


def build_m1_documents(
    scenario: M1ScenarioSpec,
    *,
    output_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Build the complete deterministic document binder for a SHIFT M1 scenario.

    Returns ``dict[doc_id, {"doc_id", "title", "category", "summary", "content", "path"}]``.
    """
    rng = random.Random(scenario.seed + 101)
    docs: dict[str, dict[str, Any]] = {}

    docs["SOO_M1"] = _build_soo_m1(scenario)
    docs["SLD_M1"] = _build_sld_m1(scenario, output_dir=output_dir)
    docs["HANDOVER_M1"] = _build_handover_m1(scenario, rng)

    if scenario.commissioning_steps:
        docs["COMMISSIONING_SCRIPT"] = _build_commissioning_script(scenario)

    if scenario.ground_truth.loto_requirement is not None:
        docs["LOTO_PROCEDURE"] = _build_loto_procedure(scenario)

    if scenario.task_family == M1TaskFamily.OPTIMIZATION_24H or scenario.forecast_curve is not None:
        docs["TARIFF_FORECAST"] = _build_tariff_forecast(scenario)

    docs["EMAIL_OPS_1"] = _build_email_ops_1(scenario, rng)
    docs["WO_OPEN_LOG"] = _build_wo_open_log(scenario, rng)

    return docs


__all__ = ["build_m1_documents"]
