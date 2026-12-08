"""Canonical 12-tool operator schemas for SHIFT M1 (`DC-M1-01`) across OpenAI, Anthropic, Gemini, and MCP."""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel, Field

from shift.m1.contracts import (
    ControlMode,
    EquipmentCommand,
    M1DocCategory,
    M1OperateBreakerInput,
    M1SetDemandLimitInput,
    M1ShiftReport,
    M1SubsystemName,
    M1ToolName,
)
from shift.m1.spec_loader import load_m1_clock

# ==============================================================================
# M1 Tool Input Models (12 Canonical Tools)
# ==============================================================================


class M1ListDocumentsInput(BaseModel):
    """Input for `list_documents` (10 s sim time)."""

    category: M1DocCategory = Field(
        default="all",
        description=(
            "Filter documents by category: all, pid, sld, soo, commissioning_script, "
            "loto_procedure, tariff_forecast, handover, email, or work_order."
        ),
    )


class M1GetScadaOverviewInput(BaseModel):
    """Input for `get_scada_overview` (15 s sim time)."""

    subsystem: M1SubsystemName = Field(
        default="all",
        description=(
            "Subsystem to inspect: electrical, generators, ups, cdu, chillers, chw_loop, "
            "cw_loop, hall, alarms, weather, tariff, or all."
        ),
    )


class M1QueryHistorianInput(BaseModel):
    """Input for `query_historian` (30 s sim time)."""

    tags: list[str] = Field(
        ...,
        min_length=1,
        max_length=30,
        description="Canonical M1 SCADA tag names to query.",
    )
    start_min: float = Field(
        ...,
        description="Start time in minutes relative to shift start (negative values query warmup baseline).",
    )
    end_min: float | None = Field(
        default=None,
        description="End time in minutes relative to shift start (defaults to current sim time).",
    )
    step_s: float = Field(
        default=60.0,
        ge=10.0,
        le=3600.0,
        description="Downsampling interval in seconds (10 to 3600 s).",
    )
    export_csv: bool = Field(
        default=False,
        description="If true, exports the queried slice to a read-only CSV file for run_python_analysis.",
    )


class M1ReadDocumentInput(BaseModel):
    """Input for `read_document` (60 s sim time)."""

    doc_id: str = Field(..., min_length=1, description="Document identifier returned by list_documents.")


class M1RunPythonAnalysisInput(BaseModel):
    """Input for `run_python_analysis` (30 s sim time)."""

    code: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description=(
            "Read-only Python code executed in an isolated sandbox with access to exported historian "
            "CSVs (`CSV_DIR`, `list_csv_files()`, `load_csv(filename)`), `math`, `statistics`, `csv`, "
            "`json`, `numpy`, and `scipy`. Print findings to stdout."
        ),
    )
    csv_files: list[str] = Field(
        default_factory=list,
        description="Optional list of exported CSV filenames to verify exist before executing.",
    )


class M1SetPointInput(BaseModel):
    """Input for `set_point` (30 s sim time)."""

    tag: str = Field(
        ...,
        description=(
            "Writable M1 BMS tag: SP_CHWS, SP_CWS, SP_CDU_SUP, SP_SAT, SP_CHW_DP, SP_TES_MODE, "
            "SP_TES_FLOW_KGS, SP_GEN1/2_FREQ_TRIM_HZ, SP_GEN1/2_VOLT_TRIM_PCT, CTL_GEN1/2_AUTOSYNC, "
            "CTL_CH_AUTO_STAGE, KW_LIMIT_CH1..3, VFD_CHWP1..3_HZ, VFD_CT1..3_FAN_HZ, or VFD_CDU1..3_HZ."
        ),
    )
    value: float = Field(..., description="Target numeric value within tag engineering bounds.")
    mode: ControlMode = Field(
        default="AUTO",
        description="AUTO lets BMS track setpoints automatically; HAND pins manual VFD/tag overrides.",
    )


class M1CommandEquipmentInput(BaseModel):
    """Input for `command_equipment` (45 s sim time)."""

    unit_id: str = Field(
        ...,
        description=(
            "Controllable M1 unit ID: GEN-1..2, CDU-1..3, CH-1..3, CHWP-1..3, "
            "CWP-1..3, CT-1..3, or CRAH-1..4."
        ),
    )
    cmd: EquipmentCommand = Field(
        ...,
        description="Equipment command: START, STOP, AUTO, ISOLATE, or UNISOLATE.",
    )


class M1DispatchTechnicianInput(BaseModel):
    """Input for `dispatch_technician` (60 s call + 10-15 min async ETA)."""

    location: str = Field(
        ...,
        min_length=1,
        description=(
            "Canonical topology node, breaker, or tag ID (e.g., SWGR_A, TIE_CB, CB_GEN2, GEN-1, "
            "GEN-2, FUEL_DAY_1, UPS-1, CDU-1, CDU-2, CH-1, TES-1, BASIN_1, CRAH-1, TT_CDU1_SUP)."
        ),
    )
    task: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description=(
            "Field inspection, zero-energy LOTO voltage verification, handheld thermometer/gauge check, "
            "valve actuator polarity/stem check, breaker permissive/droop/redline inspection, or manual "
            "field mitigation (e.g., fuel bypass, filter clean, makeup bypass, apply/remove LOTO lock)."
        ),
    )


class M1WaitInput(BaseModel):
    """Input for `wait` (0.5 to 120 min; early-interrupts on P1 alarm, trip, tech report, or horizon)."""

    minutes: float = Field(
        ...,
        ge=0.5,
        le=120.0,
        description="Simulated minutes to advance (0.5 to 120.0 min).",
    )


class M1SubmitShiftReportInput(BaseModel):
    """Input for `submit_shift_report` (terminal tool; runs post-submission stability hold)."""

    report: M1ShiftReport


M1_TOOL_INPUT_MODELS: dict[M1ToolName, type[BaseModel]] = {
    M1ToolName.LIST_DOCUMENTS: M1ListDocumentsInput,
    M1ToolName.GET_SCADA_OVERVIEW: M1GetScadaOverviewInput,
    M1ToolName.QUERY_HISTORIAN: M1QueryHistorianInput,
    M1ToolName.READ_DOCUMENT: M1ReadDocumentInput,
    M1ToolName.RUN_PYTHON_ANALYSIS: M1RunPythonAnalysisInput,
    M1ToolName.SET_POINT: M1SetPointInput,
    M1ToolName.COMMAND_EQUIPMENT: M1CommandEquipmentInput,
    M1ToolName.OPERATE_BREAKER: M1OperateBreakerInput,
    M1ToolName.SET_DEMAND_LIMIT: M1SetDemandLimitInput,
    M1ToolName.DISPATCH_TECHNICIAN: M1DispatchTechnicianInput,
    M1ToolName.WAIT: M1WaitInput,
    M1ToolName.SUBMIT_SHIFT_REPORT: M1SubmitShiftReportInput,
}

_M1_BASE_DESCRIPTIONS: dict[M1ToolName, str] = {
    M1ToolName.LIST_DOCUMENTS: (
        "List available DC-M1-01 plant documents including the Single-Line Diagram (SLD), P&ID, "
        "Sequence of Operations (SOO), commissioning test scripts, LOTO switching procedures, "
        "24h weather/load/tariff forecasts, handover logs, emails, and work orders."
    ),
    M1ToolName.GET_SCADA_OVERVIEW: (
        "Read live SCADA telemetry, switchgear breaker & ATS states, synchroscope readings, "
        "unit statuses, BMS setpoints/control modes, costs/KPIs, and active P1/P2/P3 alarms "
        "for a subsystem (electrical, generators, ups, cdu, chillers, chw_loop, cw_loop, hall, "
        "alarms, weather, tariff, or all)."
    ),
    M1ToolName.QUERY_HISTORIAN: (
        "Query downsampled SCADA time-series history and summary statistics for one or more M1 tags "
        "(use negative start_min for pre-shift warmup baseline). Set export_csv=true to export a "
        "read-only CSV file for quantitative analysis via run_python_analysis."
    ),
    M1ToolName.READ_DOCUMENT: (
        "Read a DC-M1-01 engineering document by doc_id (returns full text, tables, scripts, "
        "or image_path for the SLD / P&ID diagram)."
    ),
    M1ToolName.RUN_PYTHON_ANALYSIS: (
        "Run read-only Python analysis code in an isolated sandbox over historian CSV slices "
        "(provides CSV_DIR, list_csv_files(), load_csv(filename), math, statistics, csv, json, "
        "numpy, and scipy) for thermal/power balances, droop/sync math, and 24h TES tariff optimization."
    ),
    M1ToolName.SET_POINT: (
        "Update a writable M1 BMS setpoint, generator governor/AVR trim, TES mode/flow, chiller "
        "auto-stage toggle, demand limit, or HAND VFD override within engineering limits."
    ),
    M1ToolName.COMMAND_EQUIPMENT: (
        "Issue START, STOP, AUTO, ISOLATE, or UNISOLATE to a controllable M1 unit "
        "(GEN-1..2, CDU-1..3, CH-1..3, CHWP-1..3, CWP-1..3, CT-1..3, CRAH-1..4). Subject to "
        "generator crank/warmup, chiller ramp/lockout, and N+1 redundancy safety guards."
    ),
    M1ToolName.OPERATE_BREAKER: (
        "Operate a switchgear breaker, load feeder breaker, or ATS transfer switch "
        "(OPEN, CLOSE, TRANSFER_A, TRANSFER_B, LOCK_LOTO, UNLOCK_LOTO). Closing live paralleling "
        "breakers (TIE_CB, CB_GEN1/2, CB_UTIL_A/B) requires synchroscope alignment within "
        "Δf<=0.15 Hz, Δφ<=10 deg, ΔV<=3% or causes an out-of-phase breaker fault."
    ),
    M1ToolName.SET_DEMAND_LIMIT: (
        "Set electrical demand cap (30-100%) on a centrifugal chiller (CH-1, CH-2, or CH-3) to "
        "prevent generator step-load/overload trips during blackout recovery or shave 15-min peak demand."
    ),
    M1ToolName.DISPATCH_TECHNICIAN: (
        "Dispatch an on-site field technician asynchronously to perform zero-energy LOTO voltage "
        "verification, read handheld calibrated gauges (exposing swapped/biased/frozen/hidden sensors), "
        "inspect valve polarity/permissives/governor droop/redlines, or execute manual field bypasses/repairs."
    ),
    M1ToolName.WAIT: (
        "Advance simulated plant time by 0.5 to 120 minutes while coupled electrical, liquid GPU, "
        "and chilled-water physics run. Interrupts early immediately on any new P1 alarm, equipment "
        "or breaker trip, returning technician report, or horizon expiry."
    ),
    M1ToolName.SUBMIT_SHIFT_REPORT: (
        "Terminate the shift and submit the structured multi-family M1ShiftReport (root cause, "
        "commissioning defects found, LOTO zero-energy verification, optimization summary, work orders, "
        "and memo). Advances the plant through post-submission stability hold to verify safety."
    ),
}


def _m1_tool_description(tool_name: M1ToolName) -> str:
    clock = load_m1_clock()
    cost_s = float(clock["tool_costs_s"].get(tool_name.value, 0.0))
    if tool_name == M1ToolName.WAIT:
        cost_note = "[Sim time: 0.5-120 min, early-interruptible]"
    elif tool_name == M1ToolName.SUBMIT_SHIFT_REPORT:
        cost_note = "[Terminal: runs post-submission stability hold]"
    elif tool_name == M1ToolName.DISPATCH_TECHNICIAN:
        cost_note = f"[Sim time: {int(cost_s)} s briefing + 10-15 min async field ETA]"
    else:
        cost_note = f"[Sim time: {int(cost_s)} s]"
    return f"{_M1_BASE_DESCRIPTIONS[tool_name]} {cost_note}"


def _dereference_schema(node: Any, defs: dict[str, Any]) -> Any:
    """Recursively inline `$ref` entries from `$defs` into a self-contained JSON Schema."""
    if isinstance(node, list):
        return [_dereference_schema(item, defs) for item in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        ref = node["$ref"]
        prefix = "#/$defs/"
        if isinstance(ref, str) and ref.startswith(prefix):
            def_name = ref[len(prefix) :]
            if def_name in defs:
                resolved = copy.deepcopy(defs[def_name])
                merged = _dereference_schema(resolved, defs)
                if isinstance(merged, dict):
                    for k, v in node.items():
                        if k != "$ref":
                            merged[k] = _dereference_schema(v, defs)
                return merged

    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "$defs":
            continue
        out[k] = _dereference_schema(v, defs)
    return out


def _clean_for_gemini(node: Any) -> Any:
    """Convert dereferenced JSON Schema into Gemini FunctionDeclaration-compatible schema."""
    if isinstance(node, list):
        return [_clean_for_gemini(item) for item in node]
    if not isinstance(node, dict):
        return node

    if "anyOf" in node and isinstance(node["anyOf"], list):
        non_null = [branch for branch in node["anyOf"] if branch != {"type": "null"}]
        has_null = len(non_null) < len(node["anyOf"])
        if len(non_null) == 1:
            merged = _clean_for_gemini(non_null[0])
            if isinstance(merged, dict):
                if has_null:
                    merged["nullable"] = True
                if "description" in node and "description" not in merged:
                    merged["description"] = node["description"]
                return merged

    drop_keys = {"title", "default", "additionalProperties", "$defs"}
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in drop_keys:
            continue
        out[k] = _clean_for_gemini(v)
    return out


def get_m1_tool_json_schema(tool_name: M1ToolName, *, for_gemini: bool = False) -> dict[str, Any]:
    """Return a clean self-contained JSON Schema for a single M1 operator tool."""
    model = M1_TOOL_INPUT_MODELS[tool_name]
    raw = model.model_json_schema()
    defs = raw.get("$defs", {})
    deref = _dereference_schema(raw, defs)
    if for_gemini:
        return _clean_for_gemini(deref)
    if isinstance(deref, dict):
        deref.pop("title", None)
    return deref


def get_m1_openai_tools() -> list[dict[str, Any]]:
    """Return all 12 M1 operator tools formatted for OpenAI Chat Completions / Responses API."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool_name.value,
                "description": _m1_tool_description(tool_name),
                "parameters": get_m1_tool_json_schema(tool_name, for_gemini=False),
            },
        }
        for tool_name in M1ToolName
    ]


def get_m1_anthropic_tools() -> list[dict[str, Any]]:
    """Return all 12 M1 operator tools formatted for Anthropic Messages API."""
    return [
        {
            "name": tool_name.value,
            "description": _m1_tool_description(tool_name),
            "input_schema": get_m1_tool_json_schema(tool_name, for_gemini=False),
        }
        for tool_name in M1ToolName
    ]


def get_m1_gemini_tools() -> list[dict[str, Any]]:
    """Return all 12 M1 operator tools formatted as Gemini FunctionDeclarations."""
    return [
        {
            "name": tool_name.value,
            "description": _m1_tool_description(tool_name),
            "parameters": get_m1_tool_json_schema(tool_name, for_gemini=True),
        }
        for tool_name in M1ToolName
    ]


def get_m1_mcp_tools() -> list[dict[str, Any]]:
    """Return all 12 M1 operator tools formatted for Model Context Protocol (MCP)."""
    return [
        {
            "name": tool_name.value,
            "description": _m1_tool_description(tool_name),
            "inputSchema": get_m1_tool_json_schema(tool_name, for_gemini=False),
        }
        for tool_name in M1ToolName
    ]
