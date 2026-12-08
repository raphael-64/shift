"""Ring-buffer SCADA telemetry historian with deterministic CSV export.

Records every simulation sub-step (`scada_tags` and ground-truth `true_tags`).
Ground-truth `true_tags` are preserved strictly for `EpisodeTrace` / grading and
are NEVER exposed to operator tools or exported CSV files.
"""

from __future__ import annotations

import csv
from collections import deque
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class TelemetrySample(BaseModel):
    """Downsampled trace record captured during episode execution and post-submit hold."""

    t_s: float
    phase: Literal["warmup", "episode", "post_submit_hold"]
    scada_tags: dict[str, float]
    true_tags: dict[str, float]
    active_alarms: list[str] = Field(default_factory=list)
    condensation_zones: list[str] = Field(default_factory=list)
    it_load_shed_kw: float = 0.0
    trips: dict[str, str] = Field(default_factory=dict)
    energy_balance_err_pct: float = 0.0
    mass_balance_err_pct: float = 0.0


class Historian:
    """Bounded ring buffer of simulation telemetry with query & CSV export."""

    def __init__(
        self,
        tag_dict: Any,
        max_samples: int = 10_000,
    ) -> None:
        self._tag_dict = tag_dict
        self._tag_map = self._tag_dict.by_name()
        self._max_samples = max_samples
        self._buffer: deque[TelemetrySample] = deque(maxlen=max_samples)
        self._csv_counter: int = 0
        self._exported_csv_files: list[str] = []

    def reset(self) -> None:
        """Clear all recorded telemetry and reset CSV export counters."""
        self._buffer.clear()
        self._csv_counter = 0
        self._exported_csv_files.clear()

    def record(self, sample: TelemetrySample) -> None:
        """Append a `TelemetrySample` to the ring buffer."""
        self._buffer.append(sample.model_copy(deep=True))

    def record_step(
        self,
        *,
        t_s: float,
        phase: Literal["warmup", "episode", "post_submit_hold"],
        scada_tags: dict[str, float],
        true_tags: dict[str, float],
        active_alarms: list[str] | None = None,
        condensation_zones: list[str] | None = None,
        it_load_shed_kw: float = 0.0,
        trips: dict[str, str] | None = None,
        energy_balance_err_pct: float = 0.0,
        mass_balance_err_pct: float = 0.0,
    ) -> TelemetrySample:
        """Construct and record a single telemetry sample."""
        sample = TelemetrySample(
            t_s=float(t_s),
            phase=phase,
            scada_tags={k: float(v) for k, v in scada_tags.items()},
            true_tags={k: float(v) for k, v in true_tags.items()},
            active_alarms=list(active_alarms) if active_alarms else [],
            condensation_zones=list(condensation_zones) if condensation_zones else [],
            it_load_shed_kw=float(it_load_shed_kw),
            trips=dict(trips) if trips else {},
            energy_balance_err_pct=float(energy_balance_err_pct),
            mass_balance_err_pct=float(mass_balance_err_pct),
        )
        self._buffer.append(sample)
        return sample

    def get_samples(self) -> list[TelemetrySample]:
        """Return copies of all stored samples (including `true_tags`) for `EpisodeTrace`."""
        return [s.model_copy(deep=True) for s in self._buffer]

    def latest_sample(self) -> TelemetrySample | None:
        """Return the most recently recorded sample, or None if empty."""
        if not self._buffer:
            return None
        return self._buffer[-1].model_copy(deep=True)

    def exported_csv_files(self) -> list[str]:
        """Return deterministic list of exported CSV filenames in creation order."""
        return list(self._exported_csv_files)

    def __len__(self) -> int:
        return len(self._buffer)

    def query(
        self,
        tags: list[str],
        start_min: float,
        end_min: float | None,
        step_s: float,
        shift_start_s: float,
        export_csv: bool = False,
        csv_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Query downsampled SCADA telemetry and optional summary/CSV export.

        Only `scada_tags` are read or exported; `true_tags` are never exposed.
        """
        if not tags:
            raise ValueError("At least one tag must be requested.")

        # Preserve request order while deduplicating cleanly
        unique_tags: list[str] = []
        seen: set[str] = set()
        unknown_tags: list[str] = []
        for tag in tags:
            if tag not in self._tag_map:
                unknown_tags.append(tag)
            elif tag not in seen:
                seen.add(tag)
                unique_tags.append(tag)

        if unknown_tags:
            raise ValueError(
                f"Unknown SCADA tag(s): {', '.join(unknown_tags)}. "
                "Verify tag names against spec/tags.yaml or get_scada_overview()."
            )

        if step_s < 10.0:
            raise ValueError(f"step_s must be >= 10.0 s (got {step_s}).")

        # Determine query time bounds in absolute simulation seconds
        start_s = float(shift_start_s) + float(start_min) * 60.0
        if end_min is None:
            end_s = self._buffer[-1].t_s if self._buffer else float(shift_start_s)
        else:
            end_s = float(shift_start_s) + float(end_min) * 60.0

        if end_s < start_s - 1e-6:
            raise ValueError(
                f"end_min ({end_min}) must be >= start_min ({start_min})."
            )

        # Filter samples inside [start_s, end_s] (exclude post_submit_hold from operator queries)
        eps = 1e-6
        in_window = [
            s
            for s in self._buffer
            if s.phase != "post_submit_hold"
            and (start_s - eps) <= s.t_s <= (end_s + eps)
        ]

        # Downsample deterministically to step_s interval
        downsampled: list[TelemetrySample] = []
        last_kept_t: float | None = None
        for sample in in_window:
            if last_kept_t is None or (sample.t_s - last_kept_t) >= (step_s - eps):
                downsampled.append(sample)
                last_kept_t = sample.t_s

        t_min_list: list[float] = [
            round((s.t_s - shift_start_s) / 60.0, 4) for s in downsampled
        ]
        series: dict[str, list[float]] = {tag: [] for tag in unique_tags}
        for sample in downsampled:
            for tag in unique_tags:
                val = sample.scada_tags.get(tag, float(self._tag_map[tag].default))
                series[tag].append(round(float(val), 4))

        # Per-tag summary statistics
        summary: dict[str, dict[str, float] | None] = {}
        for tag in unique_tags:
            vals = series[tag]
            if not vals:
                summary[tag] = None
            else:
                first_v = vals[0]
                last_v = vals[-1]
                summary[tag] = {
                    "min": round(min(vals), 4),
                    "max": round(max(vals), 4),
                    "mean": round(sum(vals) / len(vals), 4),
                    "first": first_v,
                    "last": last_v,
                    "delta": round(last_v - first_v, 4),
                }

        csv_filename: str | None = None
        if export_csv:
            if csv_dir is None:
                raise ValueError("csv_dir must be provided when export_csv=True.")
            csv_dir.mkdir(parents=True, exist_ok=True)
            self._csv_counter += 1
            csv_filename = f"hist_{self._csv_counter:03d}.csv"
            csv_path = csv_dir / csv_filename
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh, lineterminator="\n")
                writer.writerow(["t_min", *unique_tags])
                for idx, t_m in enumerate(t_min_list):
                    row = [t_m, *(series[tag][idx] for tag in unique_tags)]
                    writer.writerow(row)
            self._exported_csv_files.append(csv_filename)

        actual_start_min = t_min_list[0] if t_min_list else round(start_min, 4)
        actual_end_min = (
            t_min_list[-1]
            if t_min_list
            else round((end_s - shift_start_s) / 60.0, 4)
        )

        return {
            "tags": unique_tags,
            "units": {tag: self._tag_map[tag].unit for tag in unique_tags},
            "start_min": actual_start_min,
            "end_min": actual_end_min,
            "step_s": float(step_s),
            "sample_count": len(t_min_list),
            "t_min": t_min_list,
            "series": series,
            "summary": summary,
            "csv_filename": csv_filename,
        }
