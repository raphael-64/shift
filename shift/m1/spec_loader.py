"""Loaders for frozen SHIFT M1 YAML specifications under `spec/m1/`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

SPEC_M1_DIR = Path(__file__).resolve().parent.parent.parent / "spec" / "m1"


@lru_cache(maxsize=8)
def load_m1_topology() -> dict[str, Any]:
    with (SPEC_M1_DIR / "topology.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=8)
def load_m1_tags() -> dict[str, Any]:
    with (SPEC_M1_DIR / "tags.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=8)
def load_m1_clock() -> dict[str, Any]:
    with (SPEC_M1_DIR / "clock.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=8)
def load_m1_tariffs() -> dict[str, Any]:
    with (SPEC_M1_DIR / "tariffs.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_m1_writable_tags() -> dict[str, dict[str, Any]]:
    tags = load_m1_tags()["tags"]
    return {name: meta for name, meta in tags.items() if meta.get("writable", False)}


def get_m1_tariff_rate(tariff_id: str, hour_of_day: float) -> tuple[float, float, float]:
    """Return (energy_rate_usd_kwh, demand_charge_usd_per_kw_day, water_cost_usd_per_l)."""
    tariffs = load_m1_tariffs()["tariffs"]
    spec = tariffs.get(tariff_id, tariffs["default_summer_tou"])
    hr = int(hour_of_day) % 24
    rate = 0.14
    for period in spec["periods"]:
        if hr in period["hours"]:
            rate = float(period["rate_usd_per_kwh"])
            break
    return (
        rate,
        float(spec["demand_charge_usd_per_kw_day"]),
        float(spec["water_cost_usd_per_liter"]),
    )


def list_m1_breakers() -> list[str]:
    topo = load_m1_topology()
    return [b["id"] for b in topo["subsystems"]["electrical"]["breakers"]]


def list_m1_controllable_units() -> list[str]:
    return [
        "GEN-1",
        "GEN-2",
        "CDU-1",
        "CDU-2",
        "CDU-3",
        "CH-1",
        "CH-2",
        "CH-3",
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
    ]
