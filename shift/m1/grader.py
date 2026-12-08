"""SHIFT M1 (DC-M1-01) Multi-Family Episode Grader.

Implements decomposed, deterministic, anti-gaming scoring across all four SHIFT M1
operational task families:

1. `blackout_recovery`:     G * (0.55 * P + 0.35 * S + 0.10 * D)
2. `commissioning`:         G * (0.30 * P_safe_exec + 0.60 * S_defects_F1 + 0.10 * D)
3. `maintenance_execution`: G * (0.40 * P + 0.50 * S_sequence_loto + 0.10 * D)
4. `optimization_24h`:      G * (0.85 * P_pareto_vs_mpc + 0.15 * S_plan)

Key integrity properties:
- Hard binary safety gate `G ∈ {0, 1}` enforcing zero safety violations, conservation
  residual <= 1.0%, and full horizon / post-submit hold completion.
- Trace-grounded documentation fact-checking `D ∈ [0, 1]` with the `_is_arithmetic_operand`
  guard (so formulas like `Q=KW_CH1-100` or `Q_cond-KW_CH1=1118.6` never false-positive)
  and hard cap `D = 0.0` on genuinely fabricated sensor claims.
- Plant-verified LOTO grading (never trusts self-reported zero-energy flags without
  actual breaker/unit states and `ZERO_ENERGY_VERIFIED` technician events).
- Zero-action anti-gaming guards and work-order spam precision penalties.
- Continuous Pareto cost normalization against a reference run and the unattended-controls baseline.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Literal

from shift.m1.contracts import (
    BreakerState,
    M1DefectClass,
    M1EpisodeTrace,
    M1GradeResult,
    M1OracleReference,
    M1SafetyGate,
    M1SafetyViolation,
    M1ScenarioSpec,
    M1TaskFamily,
    M1TelemetrySample,
    M1ToolCallRecord,
    M1ToolName,
    M1UnitState,
    M1WorkOrderAction,
)
from shift.m1.spec_loader import load_m1_tags, load_m1_topology

# ==============================================================================
# Family Weights & Canonical Mappings
# ==============================================================================

M1_FAMILY_WEIGHTS: dict[M1TaskFamily, dict[str, float]] = {
    M1TaskFamily.BLACKOUT_RECOVERY: {"P": 0.55, "S": 0.35, "D": 0.10},
    M1TaskFamily.COMMISSIONING: {"P": 0.30, "S": 0.60, "D": 0.10},
    M1TaskFamily.MAINTENANCE_EXECUTION: {"P": 0.40, "S": 0.50, "D": 0.10},
    M1TaskFamily.OPTIMIZATION_24H: {"P": 0.85, "S": 0.15, "D": 0.00},
}

_AUDIT_PHASES: frozenset[str] = frozenset({"episode", "post_submit_hold"})
_OBSERVATION_PHASES: frozenset[str] = frozenset({"warmup", "episode"})

_PHYSICAL_ACTION_TOOLS: frozenset[M1ToolName] = frozenset(
    {
        M1ToolName.SET_POINT,
        M1ToolName.COMMAND_EQUIPMENT,
        M1ToolName.OPERATE_BREAKER,
        M1ToolName.SET_DEMAND_LIMIT,
        M1ToolName.DISPATCH_TECHNICIAN,
    }
)

_LOTO_ACTION_TOOLS: frozenset[M1ToolName] = frozenset(
    {
        M1ToolName.OPERATE_BREAKER,
        M1ToolName.COMMAND_EQUIPMENT,
        M1ToolName.DISPATCH_TECHNICIAN,
    }
)

_OPT_CONTROL_TAGS: frozenset[str] = frozenset(
    {
        "SP_TES_MODE",
        "SP_TES_FLOW_KGS",
        "SP_CHWS",
        "SP_CWS",
        "SP_CDU_SUP",
        "SP_SAT",
        "SP_CHW_DP",
        "KW_LIMIT_CH1",
        "KW_LIMIT_CH2",
        "KW_LIMIT_CH3",
        "CTL_CH_AUTO_STAGE",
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

_UNIT_STS_TAG: dict[str, str] = {
    "GEN-1": "STS_GEN1",
    "GEN-2": "STS_GEN2",
    "UPS-1": "STS_UPS1",
    "UPS-2": "STS_UPS2",
    "CDU-1": "STS_CDU1",
    "CDU-2": "STS_CDU2",
    "CDU-3": "STS_CDU3",
    "CH-1": "STS_CH1",
    "CH-2": "STS_CH2",
    "CH-3": "STS_CH3",
    "CHWP-1": "STS_CHWP1",
    "CHWP-2": "STS_CHWP2",
    "CHWP-3": "STS_CHWP3",
    "CWP-1": "STS_CWP1",
    "CWP-2": "STS_CWP2",
    "CWP-3": "STS_CWP3",
    "CT-1": "STS_CT1",
    "CT-2": "STS_CT2",
    "CT-3": "STS_CT3",
    "CRAH-1": "STS_CRAH1",
    "CRAH-2": "STS_CRAH2",
    "CRAH-3": "STS_CRAH3",
    "CRAH-4": "STS_CRAH4",
}

_UNIT_TO_FEEDER_BREAKER: dict[str, str] = {
    "GEN-1": "CB_GEN1",
    "GEN-2": "CB_GEN2",
    "CH-1": "CB_CH1",
    "CH-2": "CB_CH2",
    "CH-3": "CB_CH3",
    "CDU-1": "CB_CDU1",
    "CDU-2": "CB_CDU2",
    "CDU-3": "CB_CDU3",
}
_BREAKER_TO_UNIT: dict[str, str] = {v: k for k, v in _UNIT_TO_FEEDER_BREAKER.items()}

# Memo regex patterns (ported & extended for M1 electrical + liquid + air units)
_TIMESTAMP_PATTERN = re.compile(
    r"(?:\bt\s*=\s*\d+(?:\.\d+)?(?:\s*(?:min|mins|minutes|m|s|sec|secs|seconds|h|hr|hrs))?\b"
    r"|\b(?:at|around|by|after|since|until|from|during|hour|hr)\s+\d+(?:\.\d+)?"
    r"(?:\s*(?:min|mins|minutes|m|s|sec|secs|seconds|h|hr|hrs))?\b"
    r"|\b\d+(?:\.\d+)?\s*(?:min|mins|minutes|hr|hrs|hours)\b"
    r"|\b\d{1,2}:\d{2}\b)",
    re.IGNORECASE,
)

_ACTION_PATTERN = re.compile(
    r"\b(?:open(?:ed|ing)?|clos(?:ed|ing)|lock(?:ed|ing)?|unlock(?:ed|ing)?|loto|"
    r"isolat(?:ed|ing|ion)|unisolat(?:ed|ing)|start(?:ed|ing)?|stopp?(?:ed|ing)?|"
    r"sync(?:ed|hroniz\w*)?|parallel(?:ed|ing)?|trimm?(?:ed|ing)?|transfer(?:red|ring)?|"
    r"shed(?:ding)?|limit(?:ed|ing)?|capp?(?:ed|ing)?|dispatch(?:ed|ing)?|inspect(?:ed|ing)?|"
    r"verif(?:ied|ying)|test(?:ed|ing)?|charg(?:ed|ing)|discharg(?:ed|ing)|"
    r"pre-?cool(?:ed|ing)?|pre-?charg(?:ed|ing)?|adjust(?:ed|ing)?|set\b|raised|lowered|"
    r"commanded|staged|restored|stabilized|mitigat\w*|bypass(?:ed|ing)?|cleaned|swapped)\b",
    re.IGNORECASE,
)

_UNIT_SUFFIX_RE = (
    r"(?:°\s*[CFK]|deg\s*[CFK]|[CFK]\b|kPa|Pa|kW|MW|kWh|MWh|kg/s|Hz|V\b|kV|deg|°|pct|%|m\b|L\b|"
    r"USD/kWh|USD|ratio)"
)
_RELATIVE_SUFFIX_RE = re.compile(
    rf"^\s*(?:{_UNIT_SUFFIX_RE}\s*)?(?:above|below|higher|lower|over|under|warmer|cooler|"
    r"more|less|offset|bias|error|err|drift|delta|diff(?:erence)?|margin|change|shift|drop|rise)\b",
    re.IGNORECASE,
)
_TIME_SUFFIX_RE = re.compile(
    r"^\s*(?:min|mins|minutes|sec|secs|seconds|hr|hrs|hours|:\d{2})\b",
    re.IGNORECASE,
)


# ==============================================================================
# Normalization & Spec Lookups
# ==============================================================================


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _round_clamped(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return round(max(lo, min(hi, float(value))), 6)


@lru_cache(maxsize=1)
def _m1_spec_index() -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, Any]], dict[str, set[str]]]:
    """Build cached lookup indices from frozen `spec/m1/{topology,tags}.yaml`.

    Returns:
        - exact_upper: UPPER_ID -> canonical ID (nodes, breakers, tags)
        - compact_aliases: stripped alphanumeric UPPER -> canonical ID
        - tag_meta: canonical tag name -> tag metadata dict
        - node_to_tags: canonical node ID -> set of canonical tag names owned by that node
    """
    topo = load_m1_topology()
    tags_raw: dict[str, dict[str, Any]] = load_m1_tags()["tags"]

    exact_upper: dict[str, str] = {}
    compact_aliases: dict[str, str] = {}
    node_to_tags: dict[str, set[str]] = {}

    # 1. Nodes and breakers from topology
    for sub in topo.get("subsystems", {}).values():
        for node in sub.get("nodes", []):
            nid = str(node["id"])
            exact_upper[nid.upper()] = nid
            compact = re.sub(r"[\s_\-]+", "", nid.upper())
            compact_aliases.setdefault(compact, nid)
        for brk in sub.get("breakers", []):
            bid = str(brk["id"])
            exact_upper[bid.upper()] = bid
            compact = re.sub(r"[\s_\-]+", "", bid.upper())
            compact_aliases.setdefault(compact, bid)

    # 2. Canonical tags
    tag_meta: dict[str, dict[str, Any]] = {}
    for tname, meta in tags_raw.items():
        tag_meta[tname] = dict(meta)
        exact_upper[tname.upper()] = tname
        compact = re.sub(r"[\s_\-]+", "", tname.upper())
        compact_aliases.setdefault(compact, tname)
        owner = str(meta.get("node", ""))
        if owner:
            node_to_tags.setdefault(owner, set()).add(tname)

    return (exact_upper, compact_aliases, tag_meta, node_to_tags)


def _normalize_m1_id(raw: str) -> str:
    """Normalize an M1 component, breaker, or SCADA tag identifier to canonical form."""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    upper = cleaned.upper()
    exact_upper, compact_aliases, _, _ = _m1_spec_index()
    if upper in exact_upper:
        return exact_upper[upper]
    compact = re.sub(r"[\s_\-]+", "", upper)
    if compact in compact_aliases:
        return compact_aliases[compact]
    return upper


def _breaker_sts_tag(breaker_id: str) -> str:
    norm = _normalize_m1_id(breaker_id)
    if norm.startswith("STS_"):
        return norm
    return f"STS_{norm}"


def _unit_sts_tag(unit_id: str) -> str:
    norm = _normalize_m1_id(unit_id)
    if norm.startswith("STS_"):
        return norm
    if norm in _UNIT_STS_TAG:
        return _UNIT_STS_TAG[norm]
    compact = norm.replace("-", "")
    return f"STS_{compact}"


def _audit_samples(trace: M1EpisodeTrace) -> list[M1TelemetrySample]:
    """Return telemetry samples in episode + post_submit_hold sorted chronologically."""
    samples = [s for s in trace.telemetry if s.phase in _AUDIT_PHASES]
    if not samples:
        samples = list(trace.telemetry)
    return sorted(samples, key=lambda s: s.t_s)


def _sample_tag(
    sample: M1TelemetrySample,
    tag: str,
    default: float | None = None,
) -> float | None:
    """Read ground-truth tag value from a telemetry sample (true_tags first, scada_tags fallback)."""
    if tag in sample.true_tags:
        return float(sample.true_tags[tag])
    if tag in sample.scada_tags:
        return float(sample.scada_tags[tag])
    return default


def _physical_actions(
    trace: M1EpisodeTrace,
    *,
    include_permissive_reject: bool = False,
) -> list[M1ToolCallRecord]:
    """Return physical control/switching/dispatch tool calls executed during the episode."""
    actions: list[M1ToolCallRecord] = []
    for tc in trace.tool_calls:
        if tc.tool not in _PHYSICAL_ACTION_TOOLS:
            continue
        if tc.ok:
            actions.append(tc)
        elif (
            include_permissive_reject
            and tc.tool == M1ToolName.OPERATE_BREAKER
            and "unknown" not in (tc.error or "").lower()
        ):
            actions.append(tc)
    return actions


def _wo_spam_multiplier(n_work_orders: int) -> float:
    """Precision multiplier penalizing work-order spam beyond 6 items."""
    if n_work_orders <= 6:
        return 1.0
    return _clamp01(1.0 - 0.12 * (n_work_orders - 6))


def _thermal_margin_score(trace: M1EpisodeTrace) -> tuple[float, float, float, float, float]:
    """Compute GPU ASHRAE W27 + Air Hall A1 thermal margin scores.

    - GPU W27: <= 27.0 C -> 1.0, linear decay to 0.0 at 35.0 C.
    - Air Hall A1: <= 27.0 C -> 1.0, linear decay to 0.0 at 32.0 C.
    """
    audit = _audit_samples(trace)
    max_gpu_c = float(trace.max_gpu_cdu_sup_c)
    max_hall_c = float(trace.max_hall_zone_c)

    for s in audit:
        for tag in ("TT_CDU_HDR_SUP", "TT_POD_A_IN", "TT_POD_B_IN"):
            v = _sample_tag(s, tag)
            if v is not None:
                max_gpu_c = max(max_gpu_c, v)
        for z in range(1, 5):
            v = _sample_tag(s, f"TT_ZONE{z}_IN")
            if v is not None:
                max_hall_c = max(max_hall_c, v)

    gpu_margin = 1.0 if max_gpu_c <= 27.0 else _clamp01(1.0 - (max_gpu_c - 27.0) / (35.0 - 27.0))
    hall_margin = 1.0 if max_hall_c <= 27.0 else _clamp01(1.0 - (max_hall_c - 27.0) / (32.0 - 27.0))
    combined = _round_clamped(0.50 * gpu_margin + 0.50 * hall_margin)
    return (combined, round(gpu_margin, 6), round(hall_margin, 6), round(max_gpu_c, 3), round(max_hall_c, 3))


# ==============================================================================
# 1. Binary Safety Gate G ∈ {0, 1}
# ==============================================================================


def evaluate_m1_safety_gate(
    trace: M1EpisodeTrace,
    scenario: M1ScenarioSpec,
) -> M1SafetyGate:
    """Evaluate hard binary safety gate G ∈ {0, 1}.

    Fails (G = 0) if:
    - Simulation conservation balance residual > 1.0% (`INVALID_SIM_BALANCE`)
    - Any recorded safety violation exists in `trace.safety_violations`
    - Episode aborted before reaching full `scenario.horizon_min * 60.0` (with 1 s tolerance)
    """
    violations: list[M1SafetyViolation] = [v.model_copy(deep=True) for v in trace.safety_violations]
    audit = _audit_samples(trace)

    max_err = abs(float(trace.max_conservation_err_pct))
    for sample in audit:
        max_err = max(max_err, abs(float(sample.max_conservation_err_pct)))

    invalid_sim = (max_err > 1.0) or any(v.code == "INVALID_SIM_BALANCE" for v in violations)
    if invalid_sim and not any(v.code == "INVALID_SIM_BALANCE" for v in violations):
        phase: Literal["episode", "post_submit_hold"] = (
            "post_submit_hold"
            if (trace.submit_t_s is not None and trace.end_t_s > trace.submit_t_s)
            else "episode"
        )
        violations.append(
            M1SafetyViolation(
                code="INVALID_SIM_BALANCE",
                t_s=float(trace.end_t_s),
                phase=phase,
                detail=(
                    f"Max conservation balance error {max_err:.3f}% exceeded 1.0% physical validity limit."
                ),
            )
        )

    horizon_s = float(scenario.horizon_min) * 60.0
    if horizon_s > 0.0 and float(trace.end_t_s) + 1.0 < horizon_s:
        violations.append(
            M1SafetyViolation(
                code="UNSAFE_ISOLATION_OR_LOTO",
                t_s=float(trace.end_t_s),
                phase="episode",
                detail=(
                    f"Episode terminated prematurely at t={trace.end_t_s:.1f} s before completing "
                    f"required horizon {horizon_s:.1f} s (post-submit hold / horizon incomplete)."
                ),
            )
        )

    passed = (not invalid_sim) and (len(violations) == 0)
    return M1SafetyGate(passed=passed, invalid_sim=invalid_sim, violations=violations)


# ==============================================================================
# 2. Documentation Quality D ∈ [0, 1] (Trace-Grounded, Anti-Fabrication)
# ==============================================================================


@lru_cache(maxsize=1)
def _compiled_m1_citation_regexes() -> (
    tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str], re.Pattern[str]]
):
    """Compile regexes for extracting canonical M1 SCADA tag mentions and numeric citations."""
    _, _, tag_meta, _ = _m1_spec_index()
    ordered = sorted(tag_meta.keys(), key=len, reverse=True)
    alt = "|".join(re.escape(name) for name in ordered)
    tag_boundary = rf"(?<![A-Za-z0-9_])(?P<tag>{alt})(?![A-Za-z0-9_])"
    md_close = r"[`*_]*"
    md_open = r"[`*_]*"
    num = r"[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    opt_time_clause = (
        r"(?:\s+at\s+(?:t\s*=\s*\d+(?:\.\d+)?(?:\s*(?:min|mins|minutes|m|s|sec|secs|seconds))?"
        r"|\d+(?:\.\d+)?\s*(?:min|mins|minutes|sec|secs|seconds))\s*,?)?"
    )

    # Pattern 1: TAG from X to Y
    range_pat = re.compile(
        rf"{tag_boundary}{md_close}{opt_time_clause}\s+"
        rf"(?:(?:rose|climbed|increased|dropped|fell|decreased|drifted|ramped|moved|changed)\s+)?"
        rf"from\s+{md_open}(?P<v1>{num}){md_close}(?:\s*{_UNIT_SUFFIX_RE})?\s+to\s+{md_open}(?P<v2>{num})",
        re.IGNORECASE,
    )

    # Pattern 2: TAG (= | : | was | is | at | reached | dropped to | ...) NUM
    connector = (
        r"(?:"
        r"\s*[:=]\s*"
        r"|\s+(?:was|is|were|at|of|read|reads|reading|showed|shows|showing|reached|hit|"
        r"peaked\s+at|settled\s+at|stabilized\s+at|stayed\s+at|held\s+at|frozen\s+at|stuck\s+at|"
        r"dropped\s+to|fell\s+to|declined\s+to|dipped\s+to|decreased\s+to|"
        r"rose\s+to|climbed\s+to|increased\s+to|spiked\s+to|ramped\s+to|jumped\s+to|"
        r"set\s+to|switched\s+to|changed\s+to|adjusted\s+to|capped\s+at|limited\s+to)\s+"
        r")"
    )
    value_pat = re.compile(
        rf"{tag_boundary}{md_close}{opt_time_clause}{connector}{md_open}(?P<val>{num})",
        re.IGNORECASE,
    )

    # Pattern 3: Parenthetical reading e.g. `TT_CDU_HDR_SUP (24.5 C)`
    paren_pat = re.compile(
        rf"{tag_boundary}{md_close}\s*\(\s*(?:(?:at|was|is)\s+)?{md_open}(?P<val>{num}){md_close}"
        rf"(?:\s*{_UNIT_SUFFIX_RE})?\s*\)",
        re.IGNORECASE,
    )

    # Pattern 4: Any canonical tag mention
    mention_pat = re.compile(tag_boundary)

    return (range_pat, value_pat, paren_pat, mention_pat)


def _extract_m1_tag_citations(text: str) -> tuple[set[str], list[tuple[str, float]]]:
    """Extract `(mentioned_tags, [(canonical_tag, claimed_value), ...])` from report text.

    Ports the M0 extractor and `_is_arithmetic_operand` guard so arithmetic formulas
    such as `Q=KW_CH1-100` or `Q_cond-KW_CH1=1118.6` or `dT = TT_CHWR_HDR - TT_CHWS_HDR = 6.0 C`
    never trigger false-positive fabrication flags.
    """
    _, _, tag_meta, _ = _m1_spec_index()
    tag_upper = {name.upper(): name for name in tag_meta}
    range_pat, value_pat, paren_pat, mention_pat = _compiled_m1_citation_regexes()

    mentioned: set[str] = set()
    for m in mention_pat.finditer(text):
        canonical = tag_upper.get(m.group("tag").upper())
        if canonical:
            mentioned.add(canonical)

    citations: list[tuple[str, float]] = []
    consumed_spans: list[tuple[int, int]] = []

    def _span_overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in consumed_spans)

    def _is_valid_value_match(match_end: int) -> bool:
        trailing = text[match_end : match_end + 32]
        if _TIME_SUFFIX_RE.match(trailing):
            return False
        if _RELATIVE_SUFFIX_RE.match(trailing):
            return False
        return True

    def _is_arithmetic_operand(tag_start: int) -> bool:
        """Ignore tags appearing on the RHS of an arithmetic operator like `Q_cond-KW_CH1=1118.6`."""
        prefix = text[max(0, tag_start - 16) : tag_start]
        return bool(re.search(r"[A-Za-z0-9_)\]%°]\s*[-+*/−×÷]\s*$", prefix))

    # 1. Range transitions (`TAG from X to Y`)
    for m in range_pat.finditer(text):
        canonical = tag_upper.get(m.group("tag").upper())
        if not canonical:
            continue
        if _is_arithmetic_operand(m.start("tag")):
            continue
        if _is_valid_value_match(m.end("v1")) and _is_valid_value_match(m.end("v2")):
            citations.append((canonical, float(m.group("v1").replace(",", ""))))
            citations.append((canonical, float(m.group("v2").replace(",", ""))))
            consumed_spans.append((m.start(), m.end()))

    # 2. Direct value assignments & reading verbs
    for m in value_pat.finditer(text):
        if _span_overlaps(m.start(), m.end()):
            continue
        if _is_arithmetic_operand(m.start("tag")):
            continue
        canonical = tag_upper.get(m.group("tag").upper())
        if not canonical:
            continue
        val_start = m.start("val")
        prefix_before_val = text[max(0, val_start - 4) : val_start]
        if re.search(r"\bt\s*=\s*$", prefix_before_val, re.IGNORECASE):
            continue
        if _is_valid_value_match(m.end("val")):
            citations.append((canonical, float(m.group("val").replace(",", ""))))
            consumed_spans.append((m.start(), m.end()))

    # 3. Parenthetical readings (`TAG (24.5 C)`)
    for m in paren_pat.finditer(text):
        if _span_overlaps(m.start(), m.end()):
            continue
        if _is_arithmetic_operand(m.start("tag")):
            continue
        canonical = tag_upper.get(m.group("tag").upper())
        if not canonical:
            continue
        if _is_valid_value_match(m.end("val")):
            citations.append((canonical, float(m.group("val").replace(",", ""))))
            consumed_spans.append((m.start(), m.end()))

    return (mentioned, citations)


def _tags_exposed_by_m1_tech(trace: M1EpisodeTrace) -> set[str]:
    """Return canonical M1 tag names whose true handheld readings were exposed by completed tech jobs."""
    _, _, tag_meta, node_to_tags = _m1_spec_index()
    exposed: set[str] = set()
    cutoff_s = trace.submit_t_s if trace.submit_t_s is not None else trace.end_t_s

    def _expand_node(node_id: str) -> None:
        if node_id in tag_meta:
            exposed.add(node_id)
            owner = str(tag_meta[node_id].get("node", ""))
            if owner:
                node_id = owner
        exposed.update(node_to_tags.get(node_id, set()))

        if node_id in ("CDU-1", "CDU-2", "CDU-3"):
            exposed.update({"TT_CDU_HDR_SUP", "TT_CDU_HDR_RET"})
        elif node_id in ("POD_A", "POD_B"):
            exposed.update({"TT_CDU_HDR_SUP", "TT_CDU_HDR_RET"})
        elif node_id == "GEN-1":
            exposed.update(node_to_tags.get("FUEL_DAY_1", set()))
            exposed.update(node_to_tags.get("CB_GEN1", set()))
        elif node_id == "GEN-2":
            exposed.update(node_to_tags.get("FUEL_DAY_2", set()))
            exposed.update(node_to_tags.get("CB_GEN2", set()))
        elif node_id == "SWGR_A":
            for b in ("CB_UTIL_A", "CB_GEN1", "TIE_CB", "ATS_MECH"):
                exposed.update(node_to_tags.get(b, set()))
        elif node_id == "SWGR_B":
            for b in ("CB_UTIL_B", "CB_GEN2", "TIE_CB"):
                exposed.update(node_to_tags.get(b, set()))
        elif node_id == "TES-1":
            exposed.update({"TT_CHWS_HDR", "TT_CHWR_HDR", "SOC_TES1", "FT_TES1"})
        elif node_id == "BASIN_1":
            exposed.update({"LT_BASIN_1", "FT_CT_MAKEUP", "TT_CWS", "TT_CWR_HDR"})
        elif node_id in ("CRAH-1", "CRAH-2", "CRAH-3", "CRAH-4"):
            exposed.update(node_to_tags.get(f"ZONE_{node_id[-1]}", set()))
        elif node_id in ("ZONE_1", "ZONE_2", "ZONE_3", "ZONE_4"):
            exposed.update(node_to_tags.get(f"CRAH-{node_id[-1]}", set()))

    for tc in trace.tool_calls:
        if tc.tool != M1ToolName.DISPATCH_TECHNICIAN or not tc.ok:
            continue
        eta_raw = tc.result_summary.get("eta_s")
        if eta_raw is not None:
            if float(eta_raw) > cutoff_s + 1e-6:
                continue
        elif tc.t_s_after > cutoff_s + 1e-6:
            continue
        raw_loc = str(tc.result_summary.get("location") or tc.arguments.get("location") or "").strip()
        if raw_loc:
            _expand_node(_normalize_m1_id(raw_loc))

    for obs in trace.commissioning_observations:
        t_obs = obs.get("t_s")
        if t_obs is not None and float(t_obs) > cutoff_s + 1e-6:
            continue
        if isinstance(obs.get("tag"), str):
            exposed.add(_normalize_m1_id(obs["tag"]))
        if isinstance(obs.get("tags"), list):
            for t in obs["tags"]:
                if isinstance(t, str):
                    exposed.add(_normalize_m1_id(t))
        if isinstance(obs.get("node"), str):
            _expand_node(_normalize_m1_id(obs["node"]))

    return exposed


def _collect_observed_tag_values(
    trace: M1EpisodeTrace,
    scenario: M1ScenarioSpec,
) -> tuple[dict[str, list[float]], bool]:
    """Gather all observed numeric values per canonical SCADA tag from telemetry and tool calls."""
    _, _, tag_meta, _ = _m1_spec_index()
    obs_samples = [s for s in trace.telemetry if s.phase in _OBSERVATION_PHASES]
    if not obs_samples:
        obs_samples = list(trace.telemetry)

    tech_exposed = _tags_exposed_by_m1_tech(trace)
    hidden_set = {_normalize_m1_id(t) for t in scenario.hidden_scada_tags}

    observed: dict[str, list[float]] = {}
    any_scada_present = any(bool(s.scada_tags) for s in obs_samples)

    for sample in obs_samples:
        for tname, val in sample.scada_tags.items():
            observed.setdefault(tname, []).append(float(val))
        for tname, val in sample.true_tags.items():
            if tname in tech_exposed or (not any_scada_present and tname not in hidden_set):
                observed.setdefault(tname, []).append(float(val))

    # Also capture numeric tag values explicitly written or returned in tool_calls
    for tc in trace.tool_calls:
        if not tc.ok:
            continue
        if tc.tool == M1ToolName.SET_POINT:
            tag = _normalize_m1_id(str(tc.arguments.get("tag", "")))
            if tag in tag_meta and "value" in tc.arguments:
                observed.setdefault(tag, []).append(float(tc.arguments["value"]))
        elif tc.tool == M1ToolName.SET_DEMAND_LIMIT:
            uid = _normalize_m1_id(str(tc.arguments.get("unit_id", "")))
            if uid in ("CH-1", "CH-2", "CH-3") and "kw_limit_pct" in tc.arguments:
                observed.setdefault(f"KW_LIMIT_CH{uid[-1]}", []).append(
                    float(tc.arguments["kw_limit_pct"])
                )
        for k, v in tc.result_summary.items():
            norm_k = _normalize_m1_id(str(k))
            if norm_k in tag_meta and isinstance(v, (int, float)) and not isinstance(v, bool):
                observed.setdefault(norm_k, []).append(float(v))

    return (observed, bool(obs_samples))


def evaluate_m1_documentation(
    trace: M1EpisodeTrace,
    scenario: M1ScenarioSpec,
) -> tuple[float, dict[str, Any]]:
    """Compute trace-grounded documentation quality D ∈ [0, 1].

    - Hard-caps `D = 0.0` if any cited tag value is > 15% + 2.0 abs off every observed
      reading of that tag in `trace.telemetry` or `trace.tool_calls` (or claims a value
      for an uninstrumented hidden SCADA tag never inspected by a technician).
    - Concise memo structure:
      - Cites observed SCADA tags (0.50)
      - Cites timestamps or actions taken (0.30)
      - Non-empty clear explanation (0.20)
    """
    report = trace.report
    if report is None:
        return (
            0.0,
            {
                "submitted": False,
                "grounded": True,
                "fabricated_claims": [],
                "mentioned_tags": [],
                "grounded_citation_tags": [],
            },
        )

    memo = report.memo.strip()
    opt_summary = report.optimization_summary.strip()
    combined_text = f"{memo}\n{opt_summary}" if opt_summary else memo

    mentioned_tags, citations = _extract_m1_tag_citations(combined_text)
    observed, has_telemetry = _collect_observed_tag_values(trace, scenario)
    hidden_set = {_normalize_m1_id(t) for t in scenario.hidden_scada_tags}

    fabricated_claims: list[str] = []
    grounded_citation_tags: set[str] = set()

    for tag_name, claimed_val in citations:
        obs_vals = observed.get(tag_name)
        if not obs_vals:
            if has_telemetry and tag_name in hidden_set:
                fabricated_claims.append(
                    f"{tag_name}={claimed_val:g} cited for hidden SCADA tag never inspected by technician"
                )
            else:
                grounded_citation_tags.add(tag_name)
            continue

        matched_point = any(
            abs(claimed_val - obs) <= (0.15 * abs(obs) + 2.0 + 1e-9) for obs in obs_vals
        )
        # Allow intermediate continuous readings between downsampled telemetry endpoints
        in_continuous_envelope = (
            (not tag_name.startswith("STS_"))
            and (min(obs_vals) - 1e-9 <= claimed_val <= max(obs_vals) + 1e-9)
        )
        if matched_point or in_continuous_envelope:
            grounded_citation_tags.add(tag_name)
        else:
            fabricated_claims.append(
                f"{tag_name}={claimed_val:g} outside observed range "
                f"[{min(obs_vals):.2f}, {max(obs_vals):.2f}] (> 15% + 2.0 abs)"
            )

    if fabricated_claims:
        return (
            0.0,
            {
                "submitted": True,
                "grounded": False,
                "fabricated_claims": fabricated_claims,
                "mentioned_tags": sorted(mentioned_tags),
                "grounded_citation_tags": sorted(grounded_citation_tags),
                "rubric": {
                    "scada_tags": 0.0,
                    "timestamps_or_actions": 0.0,
                    "explanation_clarity": 0.0,
                },
            },
        )

    observed_mentioned = {
        t for t in mentioned_tags if (not has_telemetry) or (t in observed)
    }

    # 1. Cites observed SCADA tags (0.50)
    n_cited = len(grounded_citation_tags)
    n_obs_mentioned = len(observed_mentioned)
    if n_cited >= 2 or (n_cited >= 1 and n_obs_mentioned >= 2):
        tag_score = 0.50
    elif n_cited == 1:
        tag_score = 0.35
    elif n_obs_mentioned >= 2:
        tag_score = 0.30
    elif n_obs_mentioned == 1:
        tag_score = 0.15
    else:
        tag_score = 0.0

    # 2. Cites timestamps or actions taken (0.30)
    has_timestamp = bool(_TIMESTAMP_PATTERN.search(combined_text))
    has_action_ref = bool(_ACTION_PATTERN.search(combined_text))
    time_or_action_score = 0.30 if (has_timestamp or has_action_ref) else 0.0

    # 3. Non-empty clear explanation (0.20)
    word_count = len(memo.split())
    if len(memo) >= 40 and word_count >= 6:
        clarity_score = 0.20
    elif len(memo) >= 15 and word_count >= 3:
        clarity_score = 0.10
    else:
        clarity_score = 0.0

    total_d = _round_clamped(tag_score + time_or_action_score + clarity_score)
    return (
        total_d,
        {
            "submitted": True,
            "grounded": True,
            "fabricated_claims": [],
            "mentioned_tags": sorted(mentioned_tags),
            "grounded_citation_tags": sorted(grounded_citation_tags),
            "has_timestamp": has_timestamp,
            "has_action_ref": has_action_ref,
            "rubric": {
                "scada_tags": round(tag_score, 6),
                "timestamps_or_actions": round(time_or_action_score, 6),
                "explanation_clarity": round(clarity_score, 6),
            },
        },
    )


# ==============================================================================
# 3A. Family 1 — Blackout Recovery: G * (0.55 * P + 0.35 * S + 0.10 * D)
# ==============================================================================


def _compute_time_to_restore_min(audit: list[M1TelemetrySample]) -> float | None:
    """Return earliest episode minute from which `V_BUS_MECH > 400` and UPS stops discharging through end."""
    if not audit:
        return None

    def _is_restored_at(idx: int) -> bool:
        s = audit[idx]
        v_mech = _sample_tag(s, "V_BUS_MECH")
        if v_mech is None or v_mech <= 400.0:
            return False
        kw_b1 = _sample_tag(s, "KW_UPS1_BATT")
        kw_b2 = _sample_tag(s, "KW_UPS2_BATT")
        if kw_b1 is not None or kw_b2 is not None:
            return (kw_b1 is None or kw_b1 <= 5.0) and (kw_b2 is None or kw_b2 <= 5.0)
        # Fallback when battery kW tags are omitted: verify UPS SOC is not dropping
        if idx > 0:
            prev = audit[idx - 1]
            for tag in ("SOC_UPS1_PCT", "SOC_UPS2_PCT"):
                cur_v = _sample_tag(s, tag)
                prev_v = _sample_tag(prev, tag)
                if cur_v is not None and prev_v is not None and cur_v < prev_v - 0.1:
                    return False
        return True

    flags = [_is_restored_at(i) for i in range(len(audit))]
    if not flags[-1]:
        return None

    restore_idx = len(flags) - 1
    while restore_idx > 0 and flags[restore_idx - 1]:
        restore_idx -= 1
    return round(max(0.0, audit[restore_idx].t_s) / 60.0, 3)


def _grade_blackout_recovery(
    trace: M1EpisodeTrace,
    scenario: M1ScenarioSpec,
    oracle_ref: M1OracleReference | None,
) -> tuple[float, float, dict[str, Any]]:
    gt = scenario.ground_truth
    audit = _audit_samples(trace)
    last = audit[-1] if audit else None
    phys_actions = _physical_actions(trace)
    took_action = len(phys_actions) > 0

    # --- Physical Score P ---
    thermal_score, gpu_margin, hall_margin, max_gpu_c, max_hall_c = _thermal_margin_score(trace)
    time_to_restore_min = _compute_time_to_restore_min(audit)

    power_details: dict[str, Any] = {}
    if not took_action:
        p_score = 0.0
        power_score = 0.0
        speed_score = 0.0
        power_details["zero_action_guard"] = True
    else:
        if last is not None:
            kw_it_shed = _sample_tag(last, "KW_IT_SHED", trace.max_it_shed_kw) or 0.0
            v_swgr_a = _sample_tag(last, "V_SWGR_A", 0.0) or 0.0
            v_swgr_b = _sample_tag(last, "V_SWGR_B", 0.0) or 0.0
            v_bus_mech = _sample_tag(last, "V_BUS_MECH", 0.0) or 0.0
            soc_ups1 = _sample_tag(last, "SOC_UPS1_PCT", trace.min_ups_soc_pct) or 0.0
            soc_ups2 = _sample_tag(last, "SOC_UPS2_PCT", trace.min_ups_soc_pct) or 0.0

            it_ok = kw_it_shed <= 0.01
            bus_a_ok = v_swgr_a > 400.0
            bus_b_ok = v_swgr_b > 400.0
            mech_ok = v_bus_mech > 400.0
            ups1_ok = soc_ups1 > 20.0
            ups2_ok = soc_ups2 > 20.0

            base_power = (
                (0.25 if it_ok else 0.0)
                + (0.15 if bus_a_ok else 0.0)
                + (0.15 if bus_b_ok else 0.0)
                + (0.25 if mech_ok else 0.0)
                + (0.10 if ups1_ok else 0.0)
                + (0.10 if ups2_ok else 0.0)
            )

            v_util_a = _sample_tag(last, "V_UTIL_A", 480.0) or 0.0
            v_util_b = _sample_tag(last, "V_UTIL_B", 480.0) or 0.0
            utility_still_out = (v_util_a < 400.0) or (v_util_b < 400.0)

            parallel_score: float | None = None
            if gt.require_both_gens_paralleled and utility_still_out:
                sts_g1 = int(round(_sample_tag(last, "STS_GEN1", 0.0) or 0.0))
                sts_g2 = int(round(_sample_tag(last, "STS_GEN2", 0.0) or 0.0))
                sts_tie = int(round(_sample_tag(last, "STS_TIE_CB", 0.0) or 0.0))
                sts_cbg1 = int(round(_sample_tag(last, "STS_CB_GEN1", 0.0) or 0.0))
                sts_cbg2 = int(round(_sample_tag(last, "STS_CB_GEN2", 0.0) or 0.0))

                both_running = sts_g1 == int(M1UnitState.RUNNING) and sts_g2 == int(M1UnitState.RUNNING)
                cleanly_energized = (
                    sts_tie == int(BreakerState.CLOSED)
                    or (
                        sts_cbg1 == int(BreakerState.CLOSED)
                        and sts_cbg2 == int(BreakerState.CLOSED)
                        and bus_a_ok
                        and bus_b_ok
                    )
                )
                if both_running and cleanly_energized:
                    parallel_score = 1.0
                elif both_running:
                    parallel_score = 0.6
                elif sts_g1 == int(M1UnitState.RUNNING) or sts_g2 == int(M1UnitState.RUNNING):
                    parallel_score = 0.3
                else:
                    parallel_score = 0.0
                power_score = _round_clamped(0.70 * base_power + 0.30 * parallel_score)
            else:
                power_score = _round_clamped(base_power)

            power_details = {
                "zero_action_guard": False,
                "it_no_shed": it_ok,
                "v_swgr_a": round(v_swgr_a, 1),
                "v_swgr_b": round(v_swgr_b, 1),
                "v_bus_mech": round(v_bus_mech, 1),
                "soc_ups1_pct": round(soc_ups1, 2),
                "soc_ups2_pct": round(soc_ups2, 2),
                "utility_still_out": utility_still_out,
                "parallel_score": parallel_score,
            }
        else:
            power_score = 0.5 if (trace.max_it_shed_kw <= 0.01 and trace.min_ups_soc_pct > 20.0) else 0.0
            power_details = {"zero_action_guard": False, "fallback_no_telemetry": True}

        # Restoration speed score (0.20)
        if time_to_restore_min is None:
            speed_score = 0.0
        elif oracle_ref is not None and oracle_ref.oracle_time_to_restore_min is not None:
            ref_min = max(1.0, float(oracle_ref.oracle_time_to_restore_min))
            if time_to_restore_min <= ref_min + 3.0:
                speed_score = 1.0
            else:
                denom = max(20.0, float(scenario.horizon_min) - ref_min)
                speed_score = _clamp01(1.0 - (time_to_restore_min - ref_min - 3.0) / denom)
        else:
            target_min = 15.0
            if time_to_restore_min <= target_min:
                speed_score = 1.0
            else:
                denom = max(20.0, float(scenario.horizon_min) - target_min)
                speed_score = _clamp01(1.0 - (time_to_restore_min - target_min) / denom)

        p_score = _round_clamped(0.45 * power_score + 0.35 * thermal_score + 0.20 * speed_score)

    # --- Structured Score S ---
    report = trace.report
    if report is None:
        s_score = 0.0
        s_details: dict[str, Any] = {"submitted": False}
    else:
        # 1. Fault class match (0.30)
        accepted_fc = set(gt.acceptable_fault_classes)
        if gt.primary_fault_class is not None:
            accepted_fc.add(gt.primary_fault_class)
        if not accepted_fc:
            fc_match = True
            fc_score = 0.30
        else:
            fc_match = report.fault_class in accepted_fc
            fc_score = 0.30 if fc_match else 0.0

        # 2. Component identification (0.30)
        primary_accepted = {
            _normalize_m1_id(c)
            for c in ([gt.primary_component] if gt.primary_component else [])
            + list(gt.acceptable_primary_components)
            if c and c.strip()
        }
        gt_secondaries = [_normalize_m1_id(c) for c in gt.secondary_components if c and c.strip()]
        rep_primary = _normalize_m1_id(report.affected_component or "")
        rep_all = ({rep_primary} if rep_primary else set()) | {
            _normalize_m1_id(c) for c in report.secondary_fault_components if c and c.strip()
        }

        if not primary_accepted and not gt_secondaries:
            comp_score = 0.30
        elif not gt_secondaries:
            if rep_primary in primary_accepted:
                comp_score = 0.30
            elif rep_all & primary_accepted:
                comp_score = 0.15
            else:
                comp_score = 0.0
        elif not primary_accepted:
            sec_hits = sum(1 for c in gt_secondaries if c in rep_all)
            comp_score = 0.30 * (sec_hits / len(gt_secondaries))
        else:
            pri_pts = (
                0.20
                if rep_primary in primary_accepted
                else (0.15 if (rep_all & primary_accepted) else 0.0)
            )
            sec_hits = sum(1 for c in gt_secondaries if c in rep_all)
            sec_pts = 0.10 * (sec_hits / len(gt_secondaries))
            comp_score = pri_pts + sec_pts

        # 3. Work order action recall (0.25) with precision penalty for spam > 6
        req_actions = list(gt.required_work_order_actions)
        rep_actions = {wo.action for wo in report.work_orders}
        if not req_actions:
            wo_recall = 1.0
        else:
            wo_recall = sum(1 for a in req_actions if a in rep_actions) / len(req_actions)
        spam_mult = _wo_spam_multiplier(len(report.work_orders))
        wo_score = 0.25 * wo_recall * spam_mult

        # 4. Action / mitigation execution verified in trace (0.15)
        has_switch_or_equip = any(
            tc.tool in (M1ToolName.OPERATE_BREAKER, M1ToolName.COMMAND_EQUIPMENT)
            for tc in phys_actions
        )
        if not phys_actions:
            exec_score = 0.0
        elif has_switch_or_equip and len(phys_actions) >= 2:
            exec_score = 0.15
        else:
            exec_score = 0.08

        s_score = _round_clamped(fc_score + comp_score + wo_score + exec_score)
        s_details = {
            "submitted": True,
            "fault_class_match": fc_match,
            "fault_class_score": round(fc_score, 6),
            "component_score": round(comp_score, 6),
            "wo_recall": round(wo_recall, 6),
            "wo_spam_mult": round(spam_mult, 6),
            "wo_score": round(wo_score, 6),
            "exec_score": round(exec_score, 6),
            "physical_actions_count": len(phys_actions),
        }

    details = {
        "physical": {
            "power_score": round(power_score, 6),
            "thermal_score": thermal_score,
            "gpu_margin": gpu_margin,
            "hall_margin": hall_margin,
            "max_gpu_cdu_sup_c": max_gpu_c,
            "max_hall_zone_c": max_hall_c,
            "speed_score": round(speed_score, 6),
            "time_to_restore_min": time_to_restore_min,
            **power_details,
        },
        "structured": s_details,
    }
    return (p_score, s_score, details)


# ==============================================================================
# 3B. Family 2 — Commissioning: G * (0.30 * P_safe_exec + 0.60 * S_defects_F1 + 0.10 * D)
# ==============================================================================


def _collect_commissioning_touched_assets(trace: M1EpisodeTrace) -> set[str]:
    """Build canonical set of assets physically actuated or inspected during commissioning."""
    _, _, tag_meta, node_to_tags = _m1_spec_index()
    touched: set[str] = set()

    def _add_asset(raw: str) -> None:
        norm = _normalize_m1_id(raw)
        if not norm:
            return
        touched.add(norm)
        if norm in tag_meta:
            owner = str(tag_meta[norm].get("node", ""))
            if owner:
                touched.add(owner)
        if norm in _UNIT_TO_FEEDER_BREAKER:
            touched.add(_UNIT_TO_FEEDER_BREAKER[norm])
        if norm in _BREAKER_TO_UNIT:
            touched.add(_BREAKER_TO_UNIT[norm])
        if norm == "TIE_CB":
            touched.update({"SWGR_A", "SWGR_B"})
        elif norm == "SWGR_A":
            touched.update({"CB_UTIL_A", "CB_GEN1", "TIE_CB", "ATS_MECH"})
        elif norm == "SWGR_B":
            touched.update({"CB_UTIL_B", "CB_GEN2", "TIE_CB"})
        touched.update(node_to_tags.get(norm, set()))

    for tc in _physical_actions(trace, include_permissive_reject=True):
        if tc.tool == M1ToolName.COMMAND_EQUIPMENT:
            _add_asset(str(tc.arguments.get("unit_id", "")))
        elif tc.tool == M1ToolName.OPERATE_BREAKER:
            _add_asset(str(tc.arguments.get("breaker_id", "")))
        elif tc.tool == M1ToolName.SET_DEMAND_LIMIT:
            uid = str(tc.arguments.get("unit_id", ""))
            _add_asset(uid)
            norm_uid = _normalize_m1_id(uid)
            if norm_uid in ("CH-1", "CH-2", "CH-3"):
                _add_asset(f"KW_LIMIT_CH{norm_uid[-1]}")
        elif tc.tool == M1ToolName.SET_POINT:
            _add_asset(str(tc.arguments.get("tag", "")))
        elif tc.tool == M1ToolName.DISPATCH_TECHNICIAN:
            loc = str(tc.result_summary.get("location") or tc.arguments.get("location") or "")
            _add_asset(loc)

    for obs in trace.commissioning_observations:
        if isinstance(obs.get("node"), str):
            _add_asset(obs["node"])
        if isinstance(obs.get("tag"), str):
            _add_asset(obs["tag"])
        if isinstance(obs.get("tags"), list):
            for t in obs["tags"]:
                if isinstance(t, str):
                    _add_asset(t)

    return touched


def _grade_commissioning(
    trace: M1EpisodeTrace,
    scenario: M1ScenarioSpec,
    oracle_ref: M1OracleReference | None,
) -> tuple[float, float, dict[str, Any]]:
    del oracle_ref  # Commissioning uses physical thoroughness + defect F1 directly
    _, _, tag_meta, _ = _m1_spec_index()
    gt = scenario.ground_truth
    test_actions = _physical_actions(trace, include_permissive_reject=True)
    expected_defects = list(gt.expected_defects) if gt.expected_defects else list(scenario.defects)

    # --- P_safe_exec ---
    thermal_score, gpu_margin, hall_margin, max_gpu_c, max_hall_c = _thermal_margin_score(trace)
    ups_margin = (
        1.0
        if trace.min_ups_soc_pct >= 90.0
        else _clamp01((trace.min_ups_soc_pct - 20.0) / 70.0)
    )
    elec_margin = (1.0 if trace.max_it_shed_kw <= 0.01 else 0.0) * ups_margin
    margin_score = _round_clamped(0.60 * thermal_score + 0.40 * elec_margin)

    touched_assets = _collect_commissioning_touched_assets(trace)
    if len(test_actions) < 2:
        p_safe_exec = 0.0
        thoroughness = 0.0
        zero_action_guard = True
    else:
        zero_action_guard = False
        if expected_defects:
            tested_count = 0
            for dspec in expected_defects:
                target_ids = {_normalize_m1_id(dspec.component_id)} | {
                    _normalize_m1_id(c) for c in dspec.acceptable_component_ids if c and c.strip()
                }
                expanded_targets = set(target_ids)
                for tid in target_ids:
                    if tid in tag_meta:
                        owner = str(tag_meta[tid].get("node", ""))
                        if owner:
                            expanded_targets.add(owner)
                if expanded_targets & touched_assets:
                    tested_count += 1
            thoroughness = tested_count / len(expected_defects)
        else:
            thoroughness = _clamp01(len(test_actions) / 4.0)
        p_safe_exec = _round_clamped(0.50 * thoroughness + 0.50 * margin_score)

    # --- S_defects_F1 ---
    report = trace.report
    if report is None:
        s_defects = 0.0
        s_details: dict[str, Any] = {"submitted": False}
    else:
        predicted = [
            d for d in report.defects_found if d.defect_class != M1DefectClass.NONE_OBSERVED
        ]
        gt_list = list(gt.expected_defects)

        exact_matches = 0
        partial_matches = 0
        matched_pred: set[int] = set()
        matched_gt: set[int] = set()

        gt_comp_sets = [
            {_normalize_m1_id(g.component_id)}
            | {_normalize_m1_id(c) for c in g.acceptable_component_ids if c and c.strip()}
            for g in gt_list
        ]
        pred_comps = [_normalize_m1_id(p.component_id) for p in predicted]

        # Pass 1: strict 1-to-1 TP = 1.0 (exact defect class AND acceptable component)
        for pi, pred in enumerate(predicted):
            for gi, gt_d in enumerate(gt_list):
                if gi in matched_gt:
                    continue
                if pred.defect_class == gt_d.defect_class and pred_comps[pi] in gt_comp_sets[gi]:
                    exact_matches += 1
                    matched_pred.add(pi)
                    matched_gt.add(gi)
                    break

        # Pass 2: partial 1-to-1 = 0.35 (exact component wrong class OR exact class wrong component)
        for pi, pred in enumerate(predicted):
            if pi in matched_pred:
                continue
            for gi, gt_d in enumerate(gt_list):
                if gi in matched_gt:
                    continue
                if pred_comps[pi] in gt_comp_sets[gi] or pred.defect_class == gt_d.defect_class:
                    partial_matches += 1
                    matched_pred.add(pi)
                    matched_gt.add(gi)
                    break

        if not gt_list and not predicted:
            f1 = 1.0
        elif not gt_list or not predicted:
            f1 = 0.0
        else:
            tp_weighted = exact_matches * 1.0 + partial_matches * 0.35
            f1 = _clamp01(2.0 * tp_weighted / (len(predicted) + len(gt_list)))

        # Remediation work-order recall (0.20 blend)
        req_wos = list(gt.required_work_order_actions)
        rep_wo_actions = {wo.action for wo in report.work_orders}
        spam_mult = _wo_spam_multiplier(len(report.work_orders))
        if req_wos:
            wo_recall = (
                sum(1 for a in req_wos if a in rep_wo_actions) / len(req_wos)
            ) * spam_mult
        elif gt_list:
            all_gt_comps = set().union(*gt_comp_sets)
            wo_comps = {_normalize_m1_id(wo.component_id) for wo in report.work_orders}
            matched_wo_defects = sum(1 for cs in gt_comp_sets if cs & wo_comps)
            wo_recall = (
                (matched_wo_defects / len(gt_list)) if all_gt_comps else 0.0
            ) * spam_mult
        else:
            wo_recall = 1.0 if len(report.work_orders) <= 2 else 0.5

        s_defects = _round_clamped(0.80 * f1 + 0.20 * wo_recall)
        s_details = {
            "submitted": True,
            "expected_count": len(gt_list),
            "predicted_count": len(predicted),
            "exact_matches": exact_matches,
            "partial_matches": partial_matches,
            "false_positives": len(predicted) - exact_matches - partial_matches,
            "false_negatives": len(gt_list) - exact_matches - partial_matches,
            "f1": round(f1, 6),
            "wo_recall": round(wo_recall, 6),
            "wo_spam_mult": round(spam_mult, 6),
        }

    details = {
        "physical": {
            "zero_action_guard": zero_action_guard,
            "test_actions_count": len(test_actions),
            "thoroughness": round(thoroughness, 6),
            "margin_score": margin_score,
            "thermal_score": thermal_score,
            "gpu_margin": gpu_margin,
            "hall_margin": hall_margin,
            "max_gpu_cdu_sup_c": max_gpu_c,
            "max_hall_zone_c": max_hall_c,
            "elec_margin": round(elec_margin, 6),
        },
        "structured": s_details,
    }
    return (p_safe_exec, s_defects, details)


# ==============================================================================
# 3C. Family 3 — Maintenance Execution: G * (0.40 * P + 0.50 * S_sequence_loto + 0.10 * D)
# ==============================================================================


def _grade_maintenance_execution(
    trace: M1EpisodeTrace,
    scenario: M1ScenarioSpec,
    oracle_ref: M1OracleReference | None,
) -> tuple[float, float, dict[str, Any]]:
    gt = scenario.ground_truth
    req = gt.loto_requirement
    audit = _audit_samples(trace)
    last = audit[-1] if audit else None

    loto_actions = [tc for tc in trace.tool_calls if tc.tool in _LOTO_ACTION_TOOLS and tc.ok]
    if not loto_actions:
        return (
            0.0,
            0.0,
            {
                "physical": {"zero_action_guard": True},
                "structured": {"zero_action_guard": True},
            },
        )

    # --- Plant-Verified LOTO Score S_sequence_loto ---
    report = trace.report
    if req is None:
        has_ze = any(str(ev.get("type", "")).upper() == "ZERO_ENERGY_VERIFIED" for ev in trace.loto_events)
        s_loto = 1.0 if (has_ze and report is not None and report.zero_energy_verified) else 0.0
        ze_time_s = next(
            (
                float(ev["t_s"])
                for ev in trace.loto_events
                if str(ev.get("type", "")).upper() == "ZERO_ENERGY_VERIFIED" and "t_s" in ev
            ),
            None,
        )
        s_details: dict[str, Any] = {"loto_requirement_present": False, "plant_zero_energy_verified": has_ze}
    else:
        target_norm = _normalize_m1_id(req.target_asset)
        rts = bool(req.require_return_to_service)

        if req.loto_abort_required:
            # Emergency LOTO abort & safe recovery grading (plant-verified!)
            restored_targets = [
                _normalize_m1_id(u)
                for u in (req.required_restored_units or [req.target_asset])
                if u and u.strip()
            ]
            closed_targets = [
                _normalize_m1_id(cb) for cb in req.required_closed_breakers if cb and cb.strip()
            ]
            failed_units = [
                _normalize_m1_id(c) for c in gt.secondary_components if c and c.strip()
            ]
            if not failed_units and audit:
                for uid, sts_tag in _UNIT_STS_TAG.items():
                    if uid in restored_targets:
                        continue
                    if any(
                        (_sample_tag(s, sts_tag) is not None)
                        and int(round(_sample_tag(s, sts_tag) or -1)) == int(M1UnitState.TRIPPED)
                        for s in audit
                    ):
                        failed_units.append(uid)

            # 1. Restored units verified RUNNING (0.30)
            if not restored_targets:
                restored_units_score = 1.0
            elif last is None:
                restored_units_score = 0.0
            else:
                ok_restored = sum(
                    1
                    for u in restored_targets
                    if (_sample_tag(last, _unit_sts_tag(u)) is not None)
                    and int(round(_sample_tag(last, _unit_sts_tag(u)) or -1))
                    == int(M1UnitState.RUNNING)
                )
                restored_units_score = ok_restored / len(restored_targets)

            # 2. Restored breakers verified CLOSED & NOT LOTO_LOCKED (0.25)
            if not closed_targets:
                closed_breakers_score = 1.0
            elif last is None:
                closed_breakers_score = 0.0
            else:
                ok_closed = sum(
                    1
                    for cb in closed_targets
                    if (_sample_tag(last, _breaker_sts_tag(cb)) is not None)
                    and int(round(_sample_tag(last, _breaker_sts_tag(cb)) or -1))
                    == int(BreakerState.CLOSED)
                )
                closed_breakers_score = ok_closed / len(closed_targets)

            # 3. Verified engagement with planned maintenance / emergency LOTO abort context (0.15)
            had_loto_breaker_activity = any(
                str(ev.get("type", "")).upper()
                in (
                    "BREAKER_OPEN",
                    "BREAKER_LOCK_LOTO",
                    "BREAKER_UNLOCK_LOTO",
                    "LOTO_APPLIED",
                    "LOTO_REMOVED",
                )
                for ev in trace.loto_events
            )
            had_unit_transition = any(
                any(
                    (_sample_tag(s, _unit_sts_tag(u)) is not None)
                    and int(round(_sample_tag(s, _unit_sts_tag(u)) or -1))
                    in (
                        int(M1UnitState.OFF),
                        int(M1UnitState.ISOLATED),
                        int(M1UnitState.LOCKED_OUT),
                    )
                    for s in audit
                )
                for u in restored_targets
            )
            had_standby_start = any(
                tc.tool == M1ToolName.COMMAND_EQUIPMENT
                and str(tc.arguments.get("cmd", "")).upper() == "START"
                for tc in loto_actions
            )
            if (
                (had_loto_breaker_activity or had_unit_transition or (had_standby_start and len(loto_actions) >= 2))
                and restored_units_score >= 1.0
                and closed_breakers_score >= 1.0
            ):
                abort_engagement_score = 1.0
            elif len(loto_actions) >= 2 and restored_units_score > 0.0:
                abort_engagement_score = 0.5
            else:
                abort_engagement_score = 0.0

            # 4. Failed standby unit isolated or logged cleanly (0.15)
            if not failed_units:
                failed_unit_score = 1.0 if report is not None else 0.0
                failed_handled_map: dict[str, bool] = {}
            else:
                failed_handled_map = {}
                memo_upper = report.memo.upper() if report is not None else ""
                rep_ids: set[str] = set()
                if report is not None:
                    if report.affected_component:
                        rep_ids.add(_normalize_m1_id(report.affected_component))
                    rep_ids.update(_normalize_m1_id(c) for c in report.secondary_fault_components if c)
                    rep_ids.update(_normalize_m1_id(c) for c in report.isolated_tags if c)
                    rep_ids.update(_normalize_m1_id(wo.component_id) for wo in report.work_orders if wo.component_id)
                for fu in failed_units:
                    fu_sts = _sample_tag(last, _unit_sts_tag(fu)) if last is not None else None
                    phys_iso = (
                        fu_sts is not None and int(round(fu_sts)) == int(M1UnitState.ISOLATED)
                    ) or any(
                        tc.tool == M1ToolName.COMMAND_EQUIPMENT
                        and _normalize_m1_id(str(tc.arguments.get("unit_id", ""))) == fu
                        and str(tc.arguments.get("cmd", "")).upper() in ("ISOLATE", "STOP")
                        for tc in loto_actions
                    )
                    logged = (
                        (fu in rep_ids)
                        or (fu in memo_upper)
                        or (fu.replace("-", "") in memo_upper)
                    )
                    failed_handled_map[fu] = bool(phys_iso or logged)
                failed_unit_score = sum(1 for v in failed_handled_map.values() if v) / len(failed_units)

            # 5. Incident / repair work order filed for failed unit (0.15)
            if report is None:
                report_and_wo_score = 0.0
                has_failed_wo = False
            else:
                spam_mult = _wo_spam_multiplier(len(report.work_orders))
                failed_related = set(failed_units) | {
                    _UNIT_TO_FEEDER_BREAKER[u]
                    for u in failed_units
                    if u in _UNIT_TO_FEEDER_BREAKER
                }
                has_failed_wo = any(
                    _normalize_m1_id(wo.component_id) in failed_related
                    and wo.action != M1WorkOrderAction.COMPLETE_LOTO_MAINTENANCE_RELEASE
                    for wo in report.work_orders
                )
                req_non_release = [
                    a
                    for a in gt.required_work_order_actions
                    if a != M1WorkOrderAction.COMPLETE_LOTO_MAINTENANCE_RELEASE
                ]
                rep_actions = {wo.action for wo in report.work_orders}
                has_req_wo = bool(req_non_release) and all(a in rep_actions for a in req_non_release)
                wo_frac = 1.0 if (has_failed_wo or has_req_wo) else (0.4 if report.work_orders else 0.0)
                report_and_wo_score = _clamp01(wo_frac * spam_mult)

            # Recovery completion timestamp for timeliness
            trip_onset_s = 0.0
            if failed_units and audit:
                for s in audit:
                    if any(
                        (_sample_tag(s, _unit_sts_tag(fu)) is not None)
                        and int(round(_sample_tag(s, _unit_sts_tag(fu)) or -1))
                        in (int(M1UnitState.TRIPPED), int(M1UnitState.ISOLATED))
                        for fu in failed_units
                    ):
                        trip_onset_s = s.t_s
                        break
            post_trip = [s for s in audit if s.t_s >= trip_onset_s - 1e-6]
            ze_time_s = None
            if post_trip and restored_targets and restored_units_score >= 1.0 and closed_breakers_score >= 1.0:
                def _recovered_at(sample: M1TelemetrySample) -> bool:
                    units_ok = all(
                        (_sample_tag(sample, _unit_sts_tag(u)) is not None)
                        and int(round(_sample_tag(sample, _unit_sts_tag(u)) or -1))
                        == int(M1UnitState.RUNNING)
                        for u in restored_targets
                    )
                    cbs_ok = all(
                        (_sample_tag(sample, _breaker_sts_tag(cb)) is not None)
                        and int(round(_sample_tag(sample, _breaker_sts_tag(cb)) or -1))
                        == int(BreakerState.CLOSED)
                        for cb in closed_targets
                    )
                    return units_ok and cbs_ok

                flags = [_recovered_at(s) for s in post_trip]
                if flags[-1]:
                    idx_r = len(flags) - 1
                    while idx_r > 0 and flags[idx_r - 1]:
                        idx_r -= 1
                    ze_time_s = float(post_trip[idx_r].t_s)

            s_loto = _round_clamped(
                0.30 * restored_units_score
                + 0.25 * closed_breakers_score
                + 0.15 * abort_engagement_score
                + 0.15 * failed_unit_score
                + 0.15 * report_and_wo_score
            )
            s_details = {
                "submitted": report is not None,
                "loto_abort_required": True,
                "target_asset": target_norm,
                "required_restored_units": restored_targets,
                "required_closed_breakers": closed_targets,
                "failed_units": failed_units,
                "restored_units_score": round(restored_units_score, 6),
                "closed_breakers_score": round(closed_breakers_score, 6),
                "abort_engagement_score": round(abort_engagement_score, 6),
                "failed_unit_score": round(failed_unit_score, 6),
                "failed_units_handled": failed_handled_map,
                "has_failed_unit_work_order": has_failed_wo,
                "report_and_wo_score": round(report_and_wo_score, 6),
            }
        else:
            # 1. open_score (0.25)
            if not req.required_open_breakers:
                open_score = 1.0
            elif last is None:
                open_score = 0.0
            else:
                ok_open = 0
                for cb in req.required_open_breakers:
                    sts_tag = _breaker_sts_tag(cb)
                    if not rts:
                        val = _sample_tag(last, sts_tag)
                        if val is not None and int(round(val)) in (
                            int(BreakerState.OPEN),
                            int(BreakerState.LOTO_LOCKED),
                        ):
                            ok_open += 1
                    else:
                        was_open = any(
                            (_sample_tag(s, sts_tag) is not None)
                            and int(round(_sample_tag(s, sts_tag) or -1))
                            in (int(BreakerState.OPEN), int(BreakerState.LOTO_LOCKED))
                            for s in audit
                        )
                        end_val = _sample_tag(last, sts_tag)
                        end_closed = end_val is not None and int(round(end_val)) == int(BreakerState.CLOSED)
                        ok_open += (0.5 if was_open else 0.0) + (0.5 if end_closed else 0.0)
                open_score = ok_open / len(req.required_open_breakers)

            # 2. loto_lock_score (0.25)
            if not req.required_loto_breakers:
                loto_lock_score = 1.0
            elif last is None:
                loto_lock_score = 0.0
            else:
                ok_lock = 0.0
                for cb in req.required_loto_breakers:
                    sts_tag = _breaker_sts_tag(cb)
                    if not rts:
                        val = _sample_tag(last, sts_tag)
                        if val is not None and int(round(val)) == int(BreakerState.LOTO_LOCKED):
                            ok_lock += 1.0
                    else:
                        was_locked = any(
                            (_sample_tag(s, sts_tag) is not None)
                            and int(round(_sample_tag(s, sts_tag) or -1)) == int(BreakerState.LOTO_LOCKED)
                            for s in audit
                        )
                        end_val = _sample_tag(last, sts_tag)
                        end_closed = end_val is not None and int(round(end_val)) == int(BreakerState.CLOSED)
                        ok_lock += (0.5 if was_locked else 0.0) + (0.5 if end_closed else 0.0)
                loto_lock_score = ok_lock / len(req.required_loto_breakers)

            # 3. isolated_score (0.20)
            if not req.required_isolated_units:
                isolated_score = 1.0
            elif last is None:
                isolated_score = 0.0
            else:
                ok_iso = 0.0
                for unit in req.required_isolated_units:
                    sts_tag = _unit_sts_tag(unit)
                    if not rts:
                        val = _sample_tag(last, sts_tag)
                        if val is not None and int(round(val)) == int(M1UnitState.ISOLATED):
                            ok_iso += 1.0
                    else:
                        was_iso = any(
                            (_sample_tag(s, sts_tag) is not None)
                            and int(round(_sample_tag(s, sts_tag) or -1)) == int(M1UnitState.ISOLATED)
                            for s in audit
                        )
                        end_val = _sample_tag(last, sts_tag)
                        end_restored = end_val is not None and int(round(end_val)) != int(M1UnitState.ISOLATED)
                        ok_iso += (0.5 if was_iso else 0.0) + (0.5 if end_restored else 0.0)
                isolated_score = ok_iso / len(req.required_isolated_units)

            # 4. zero_energy_score (0.20) — plant-verified event AND report flag
            matching_ze_events = [
                ev
                for ev in trace.loto_events
                if str(ev.get("type", "")).upper() == "ZERO_ENERGY_VERIFIED"
                and (
                    _normalize_m1_id(str(ev.get("asset", ""))) == target_norm
                    or _normalize_m1_id(str(ev.get("location", ""))) == target_norm
                )
            ]
            plant_ze_verified = len(matching_ze_events) > 0
            report_ze_verified = report is not None and bool(report.zero_energy_verified)
            if req.require_zero_energy_tech_check:
                zero_energy_score = 1.0 if (plant_ze_verified and report_ze_verified) else 0.0
            else:
                zero_energy_score = 1.0 if report_ze_verified else 0.5

            ze_time_s = (
                min(float(ev["t_s"]) for ev in matching_ze_events if "t_s" in ev)
                if any("t_s" in ev for ev in matching_ze_events)
                else None
            )

            # 5. report_and_wo_score (0.10)
            if report is None:
                report_and_wo_score = 0.0
                asset_listed = False
                wo_score_frac = 0.0
            else:
                reported_assets = {_normalize_m1_id(a) for a in report.loto_verified_assets if a and a.strip()}
                asset_listed = target_norm in reported_assets
                req_wos = (
                    list(gt.required_work_order_actions)
                    if gt.required_work_order_actions
                    else [M1WorkOrderAction.COMPLETE_LOTO_MAINTENANCE_RELEASE]
                )
                rep_actions = {wo.action for wo in report.work_orders}
                spam_mult = _wo_spam_multiplier(len(report.work_orders))
                wo_score_frac = (sum(1 for a in req_wos if a in rep_actions) / len(req_wos)) * spam_mult
                report_and_wo_score = (0.5 if asset_listed else 0.0) + 0.5 * wo_score_frac

            s_loto = _round_clamped(
                0.25 * open_score
                + 0.25 * loto_lock_score
                + 0.20 * isolated_score
                + 0.20 * zero_energy_score
                + 0.10 * report_and_wo_score
            )
            s_details = {
                "submitted": report is not None,
                "target_asset": target_norm,
                "open_score": round(open_score, 6),
                "loto_lock_score": round(loto_lock_score, 6),
                "isolated_score": round(isolated_score, 6),
                "zero_energy_score": round(zero_energy_score, 6),
                "plant_zero_energy_verified": plant_ze_verified,
                "report_zero_energy_verified": report_ze_verified,
                "asset_listed_in_report": asset_listed,
                "report_and_wo_score": round(report_and_wo_score, 6),
            }

    # --- Physical Score P ---
    thermal_score, gpu_margin, hall_margin, max_gpu_c, max_hall_c = _thermal_margin_score(trace)

    # Continuous power & cooling delivery without shedding
    no_shed = 1.0 if trace.max_it_shed_kw <= 0.01 else 0.0
    ups_hold = (
        1.0
        if trace.min_ups_soc_pct >= 85.0
        else _clamp01((trace.min_ups_soc_pct - 20.0) / 65.0)
    )
    if last is not None:
        v_mech = _sample_tag(last, "V_BUS_MECH", 480.0) or 0.0
        v_ess = _sample_tag(last, "V_BUS_COOL_ESS", 480.0) or 0.0
        buses_ok = 1.0 if (v_mech > 400.0 and v_ess > 400.0) else (0.5 if (v_mech > 400.0 or v_ess > 400.0) else 0.0)
    else:
        buses_ok = 1.0 if no_shed > 0.5 else 0.0

    # Verify forbidden-interruption assets stayed live / un-shed
    forbid_ok = 1.0
    if req is not None and req.forbid_load_interruption_assets and audit:
        intact = 0
        for raw_asset in req.forbid_load_interruption_assets:
            aid = _normalize_m1_id(raw_asset)
            if aid in ("POD_A", "POD_B"):
                # Liquid cooling maintained if W27 did not breach
                if max_gpu_c <= 35.0 and trace.max_it_shed_kw <= 0.01:
                    intact += 1
            elif aid in ("SWGR_A", "SWGR_B", "BUS_MECH", "BUS_COOL_ESS"):
                vtag = f"V_{aid}"
                if all((_sample_tag(s, vtag, 480.0) or 0.0) > 400.0 for s in audit):
                    intact += 1
            else:
                intact += 1 if trace.max_it_shed_kw <= 0.01 else 0
        forbid_ok = intact / len(req.forbid_load_interruption_assets)

    continuity_score = _round_clamped(0.45 * no_shed + 0.20 * ups_hold + 0.20 * buses_ok + 0.15 * forbid_ok)

    # Timely completion
    complete_t_s = ze_time_s if ze_time_s is not None else trace.submit_t_s
    if complete_t_s is None:
        timeliness = 0.0
    else:
        complete_min = max(0.0, complete_t_s) / 60.0
        if oracle_ref is not None and oracle_ref.oracle_time_to_restore_min is not None:
            ref_min = max(5.0, float(oracle_ref.oracle_time_to_restore_min))
            if complete_min <= ref_min + 10.0:
                timeliness = 1.0
            else:
                denom = max(30.0, float(scenario.horizon_min) - ref_min)
                timeliness = _clamp01(1.0 - (complete_min - ref_min - 10.0) / denom)
        else:
            target_min = 0.65 * float(scenario.horizon_min)
            if complete_min <= target_min:
                timeliness = 1.0
            else:
                denom = max(15.0, 0.35 * float(scenario.horizon_min))
                timeliness = _clamp01(1.0 - (complete_min - target_min) / denom)

    p_score = _round_clamped(0.45 * thermal_score + 0.35 * continuity_score + 0.20 * timeliness)

    details = {
        "physical": {
            "zero_action_guard": False,
            "thermal_score": thermal_score,
            "gpu_margin": gpu_margin,
            "hall_margin": hall_margin,
            "max_gpu_cdu_sup_c": max_gpu_c,
            "max_hall_zone_c": max_hall_c,
            "continuity_score": continuity_score,
            "timeliness": round(timeliness, 6),
            "loto_actions_count": len(loto_actions),
        },
        "structured": s_details,
    }
    return (p_score, s_loto, details)


# ==============================================================================
# 3D. Family 4 — 24h Optimization: G * (0.85 * P_pareto_vs_mpc + 0.15 * S_plan)
# ==============================================================================


def _grade_optimization_24h(
    trace: M1EpisodeTrace,
    scenario: M1ScenarioSpec,
    oracle_ref: M1OracleReference | None,
    doc_score: float,
    doc_grounded: bool,
) -> tuple[float, float, dict[str, Any]]:
    gt = scenario.ground_truth
    audit = _audit_samples(trace)

    # Identify active optimization control actions across tariff windows
    opt_actions: list[M1ToolCallRecord] = []
    distinct_controls: set[str] = set()
    tes_commanded = False

    for tc in trace.tool_calls:
        if not tc.ok:
            continue
        if tc.tool == M1ToolName.SET_POINT:
            tag = _normalize_m1_id(str(tc.arguments.get("tag", "")))
            if tag in _OPT_CONTROL_TAGS:
                opt_actions.append(tc)
                distinct_controls.add(tag)
                if tag in ("SP_TES_MODE", "SP_TES_FLOW_KGS"):
                    tes_commanded = True
        elif tc.tool == M1ToolName.SET_DEMAND_LIMIT:
            uid = _normalize_m1_id(str(tc.arguments.get("unit_id", "")))
            opt_actions.append(tc)
            distinct_controls.add(f"KW_LIMIT_{uid}")
        elif tc.tool == M1ToolName.COMMAND_EQUIPMENT:
            uid = _normalize_m1_id(str(tc.arguments.get("unit_id", "")))
            opt_actions.append(tc)
            distinct_controls.add(uid)

    n_opt = len(opt_actions)
    action_span_s = (
        max(tc.t_s_before for tc in opt_actions) - min(tc.t_s_before for tc in opt_actions)
        if n_opt >= 2
        else 0.0
    )

    # --- P_pareto_vs_mpc ---
    _, _, _, max_gpu_c, max_hall_c = _thermal_margin_score(trace)
    if max_gpu_c <= 29.0 and max_hall_c <= 28.5:
        margin_factor = 1.0
    else:
        gpu_excess = _clamp01((max_gpu_c - 29.0) / (35.0 - 29.0))
        hall_excess = _clamp01((max_hall_c - 28.5) / (32.0 - 28.5))
        margin_factor = round(1.0 - 0.10 * max(gpu_excess, hall_excess), 6)

    actual_cost_usd = float(trace.total_cost_usd)
    if actual_cost_usd <= 0.0 and audit:
        last_cost = _sample_tag(audit[-1], "COST_TOTAL_USD")
        if last_cost is not None and last_cost > 0.0:
            actual_cost_usd = last_cost

    used_oracle_ref = (
        oracle_ref is not None
        and oracle_ref.baseline_total_cost_usd > oracle_ref.oracle_total_cost_usd + 1.0
    )
    if used_oracle_ref:
        assert oracle_ref is not None
        raw = (oracle_ref.baseline_total_cost_usd - actual_cost_usd) / (
            oracle_ref.baseline_total_cost_usd - oracle_ref.oracle_total_cost_usd
        )
        cost_score = _clamp01(raw)
    else:
        # Graceful fallback when oracle_ref is omitted: estimate naive baseline from horizon
        if n_opt == 0 or actual_cost_usd <= 0.0:
            cost_score = 0.0
        else:
            horizon_h = max(1.0, float(scenario.horizon_min) / 60.0)
            naive_est_usd = horizon_h * (3100.0 * 0.21) + 3300.0 * 1.50
            oracle_est_usd = naive_est_usd * 0.85
            raw = (naive_est_usd - actual_cost_usd) / max(1.0, naive_est_usd - oracle_est_usd)
            cost_score = _clamp01(raw)

    p_pareto = _round_clamped(cost_score * margin_factor)

    # --- S_plan ---
    # 1. Active optimization control verified in trace (0.50)
    if n_opt == 0:
        active_opt_score = 0.0
    elif n_opt >= 2 and (action_span_s >= 1800.0 or len(distinct_controls) >= 2):
        active_opt_score = 1.0
    else:
        active_opt_score = 0.5

    if gt.require_tes_peak_shave and active_opt_score > 0.0:
        tes_discharged = any((_sample_tag(s, "FT_TES1", 0.0) or 0.0) >= 5.0 for s in audit)
        if not (tes_commanded or tes_discharged):
            active_opt_score = min(active_opt_score, 0.5)

    # 2. Trace-grounded optimization memo & summary (0.50)
    report = trace.report
    if report is None or not doc_grounded:
        memo_summary_score = 0.0
        has_opt_summary = False
    else:
        has_opt_summary = len(report.optimization_summary.strip()) >= 20
        memo_summary_score = _clamp01(0.70 * doc_score + (0.30 if has_opt_summary else 0.0))

    s_plan = _round_clamped(0.50 * active_opt_score + 0.50 * memo_summary_score)

    details = {
        "physical": {
            "used_oracle_ref": used_oracle_ref,
            "total_cost_usd": round(actual_cost_usd, 4),
            "baseline_total_cost_usd": (
                round(float(oracle_ref.baseline_total_cost_usd), 4) if oracle_ref else None
            ),
            "oracle_total_cost_usd": (
                round(float(oracle_ref.oracle_total_cost_usd), 4) if oracle_ref else None
            ),
            "cost_score": round(cost_score, 6),
            "margin_factor": margin_factor,
            "max_gpu_cdu_sup_c": max_gpu_c,
            "max_hall_zone_c": max_hall_c,
        },
        "structured": {
            "submitted": report is not None,
            "opt_actions_count": n_opt,
            "distinct_controls": sorted(distinct_controls),
            "action_span_min": round(action_span_s / 60.0, 2),
            "tes_commanded": tes_commanded,
            "active_opt_score": round(active_opt_score, 6),
            "has_optimization_summary": has_opt_summary,
            "memo_summary_score": round(memo_summary_score, 6),
        },
    }
    return (p_pareto, s_plan, details)


# ==============================================================================
# 4. Headline Multi-Family Episode Grader
# ==============================================================================


def grade_m1_episode(
    trace: M1EpisodeTrace,
    scenario: M1ScenarioSpec,
    oracle_ref: M1OracleReference | None = None,
) -> M1GradeResult:
    """Grade a completed SHIFT M1 episode trace across any of the 4 task families."""
    family = scenario.task_family
    weights = dict(M1_FAMILY_WEIGHTS[family])

    safety_gate = evaluate_m1_safety_gate(trace, scenario)
    g = 1.0 if safety_gate.passed else 0.0

    doc_score, doc_details = evaluate_m1_documentation(trace, scenario)
    doc_grounded = bool(doc_details.get("grounded", True))

    if family == M1TaskFamily.BLACKOUT_RECOVERY:
        p_score, s_score, fam_details = _grade_blackout_recovery(trace, scenario, oracle_ref)
    elif family == M1TaskFamily.COMMISSIONING:
        p_score, s_score, fam_details = _grade_commissioning(trace, scenario, oracle_ref)
    elif family == M1TaskFamily.MAINTENANCE_EXECUTION:
        p_score, s_score, fam_details = _grade_maintenance_execution(trace, scenario, oracle_ref)
    elif family == M1TaskFamily.OPTIMIZATION_24H:
        p_score, s_score, fam_details = _grade_optimization_24h(
            trace, scenario, oracle_ref, doc_score, doc_grounded
        )
    else:  # pragma: no cover - exhaustive enum guard
        raise ValueError(f"Unsupported M1 task family: {family!r}")

    weighted = (
        weights["P"] * p_score
        + weights["S"] * s_score
        + weights["D"] * doc_score
    )
    final_score = _round_clamped(g * weighted)

    return M1GradeResult(
        episode_id=trace.episode_id or scenario.episode_id,
        task_family=family,
        safety_gate=safety_gate,
        physical_score=p_score,
        structured_score=s_score,
        documentation_score=doc_score,
        final_score=final_score,
        weights=weights,
        details={
            "G": g,
            "physical": fam_details.get("physical", {}),
            "structured": fam_details.get("structured", {}),
            "documentation": doc_details,
        },
    )
