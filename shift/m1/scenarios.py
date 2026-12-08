"""The public example scenarios (one per operating task)."""

from __future__ import annotations

import json
from pathlib import Path

from shift.m1.contracts import M1OracleReference, M1ScenarioSpec

_DATA = json.loads((Path(__file__).with_name("examples.json")).read_text(encoding="utf-8"))


def list_m1_scenarios() -> list[str]:
    return [s["episode_id"] for s in _DATA["scenarios"]]


def get_m1_scenario(episode_id: str) -> M1ScenarioSpec:
    for spec in _DATA["scenarios"]:
        if spec["episode_id"] == episode_id:
            return M1ScenarioSpec.model_validate(spec)
    raise KeyError(f"Unknown scenario '{episode_id}'. Available: {list_m1_scenarios()}")


def get_m1_reference(episode_id: str) -> M1OracleReference | None:
    ref = _DATA["references"].get(episode_id)
    return M1OracleReference.model_validate(ref) if ref else None
