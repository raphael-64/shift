"""Deterministic Single-Line Electrical & Coupled Cooling Diagram generator for DC-M1-01.

Renders a crisp engineering schematic (`dc_m1_01_sld.svg` and `dc_m1_01_sld.png`)
under `shift/m1/generated/` showing the full coupled 3.2 MW AI Data Center:
  - 2N Electrical Yard & Switchgear: UTIL_A/B, CB_UTIL_A/B, SWGR_A/B, TIE_CB,
    GEN-1/2, FUEL_DAY_1/2, CB_GEN1/2, ATS_IT_A/B, UPS-1/2, ATS_MECH,
    BUS_MECH (CB_CH1..3), BUS_COOL_ESS (CB_CDU1..3)
  - Direct-to-Chip GPU Liquid Cooling: CDU-1..3, POD_A, POD_B (ASHRAE W27)
  - Central Chilled Water & Condenser Plant: CH-1..3, CHWP-1..3, TES-1 (120 m³),
    CWP-1..3, CT-1..3, BASIN_1
  - Air Data Hall A: CRAH-1..4, HALL_A (ZONE_1..4, ASHRAE A1)

Matplotlib is imported lazily so cached calls return instantaneously with zero
startup overhead.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from shift.m1.spec_loader import load_m1_topology

M1_DIR = Path(__file__).resolve().parent
GENERATED_DIR = M1_DIR / "generated"
SLD_SVG_FILENAME = "dc_m1_01_sld.svg"
SLD_PNG_FILENAME = "dc_m1_01_sld.png"


def _draw_ortho_line(
    ax: Any,
    pts: list[tuple[float, float]],
    *,
    color: str,
    lw: float = 2.0,
    ls: str = "-",
    zorder: int = 3,
    arrow: bool = False,
    bidirectional: bool = False,
    patches_mod: Any = None,
) -> None:
    """Draw an orthogonal schematic conductor/pipe with optional arrowhead(s)."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(
        xs,
        ys,
        color=color,
        linewidth=lw,
        linestyle=ls,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder,
    )
    if (arrow or bidirectional) and patches_mod is not None and len(pts) >= 2:
        p0, p1 = pts[-2], pts[-1]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        seg = (dx * dx + dy * dy) ** 0.5
        if seg > 0.25:
            ux, uy = dx / seg, dy / seg
            if bidirectional:
                a0 = (p0[0] + ux * seg * 0.15, p0[1] + uy * seg * 0.15)
                a1 = (p0[0] + ux * seg * 0.85, p0[1] + uy * seg * 0.85)
                style = "<|-|>"
            else:
                a1 = (p0[0] + ux * seg * 0.90, p0[1] + uy * seg * 0.90)
                a0 = (a1[0] - ux * min(1.4, seg * 0.45), a1[1] - uy * min(1.4, seg * 0.45))
                style = "-|>"
            ax.add_patch(
                patches_mod.FancyArrowPatch(
                    a0,
                    a1,
                    arrowstyle=style,
                    mutation_scale=8.5,
                    linewidth=0.0,
                    facecolor=color,
                    edgecolor=color,
                    zorder=zorder + 0.5,
                )
            )


def _draw_breaker(
    ax: Any,
    patches_mod: Any,
    cx: float,
    cy: float,
    label: str,
    *,
    default_closed: bool = True,
    sync_check: bool = False,
    label_side: str = "right",
) -> None:
    """Draw an IEEE circuit breaker box with NC/NO indicator and sync-check tag."""
    w, h = 2.0, 1.8
    fill = "#DCFCE7" if default_closed else "#FEF3C7"
    edge = "#15803D" if default_closed else "#B45309"
    rect = patches_mod.Rectangle(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        facecolor=fill,
        edgecolor=edge,
        linewidth=1.35,
        zorder=7,
    )
    ax.add_patch(rect)
    if default_closed:
        ax.plot([cx - 0.55, cx + 0.55], [cy - 0.50, cy + 0.50], color=edge, lw=1.3, zorder=8)
        ax.plot([cx - 0.55, cx + 0.55], [cy + 0.50, cy - 0.50], color=edge, lw=1.3, zorder=8)
    else:
        ax.plot([cx - 0.55, cx + 0.55], [cy, cy], color=edge, lw=1.1, ls=":", zorder=8)

    state_tag = "NC" if default_closed else "NO"
    suffix = f" ({state_tag}{', SYNC' if sync_check else ''})"
    if label_side == "right":
        ax.text(cx + w / 2 + 0.45, cy + 0.15, label, ha="left", va="center", fontsize=6.4, fontweight="bold", color="#0F172A", zorder=9)
        ax.text(cx + w / 2 + 0.45, cy - 0.85, suffix.strip(), ha="left", va="center", fontsize=5.0, color="#475569", zorder=9)
    elif label_side == "left":
        ax.text(cx - w / 2 - 0.45, cy + 0.15, label, ha="right", va="center", fontsize=6.4, fontweight="bold", color="#0F172A", zorder=9)
        ax.text(cx - w / 2 - 0.45, cy - 0.85, suffix.strip(), ha="right", va="center", fontsize=5.0, color="#475569", zorder=9)
    elif label_side == "top":
        ax.text(cx, cy + h / 2 + 1.15, label, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#0F172A", zorder=9)
        ax.text(cx, cy + h / 2 + 0.25, suffix.strip(), ha="center", va="bottom", fontsize=4.9, color="#475569", zorder=9)
    else:
        ax.text(cx, cy - h / 2 - 0.45, label, ha="center", va="top", fontsize=6.2, fontweight="bold", color="#0F172A", zorder=9)
        ax.text(cx, cy - h / 2 - 1.45, suffix.strip(), ha="center", va="top", fontsize=4.8, color="#475569", zorder=9)


def _draw_ats(
    ax: Any,
    patches_mod: Any,
    cx: float,
    cy: float,
    label: str,
    subtitle: str,
) -> None:
    """Draw an Automatic Transfer Switch (ATS) diamond-in-box symbol."""
    w, h = 4.8, 3.0
    box = patches_mod.FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle="round,pad=0.15,rounding_size=0.35",
        facecolor="#FEF9C3",
        edgecolor="#CA8A04",
        linewidth=1.4,
        zorder=7,
    )
    ax.add_patch(box)
    ax.text(cx, cy + 0.45, label, ha="center", va="center", fontsize=6.8, fontweight="bold", color="#0F172A", zorder=8)
    ax.text(cx, cy - 0.72, subtitle, ha="center", va="center", fontsize=5.0, color="#713F12", zorder=8)


def _render_m1_sld(svg_path: Path, png_path: Path) -> None:
    """Render DC-M1-01 Single-Line Electrical & Coupled Cooling Diagram via lazy matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import patches, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.backends.backend_svg import FigureCanvasSVG
    from matplotlib.figure import Figure

    topo = load_m1_topology()
    limits = topo["safety_limits"]

    with rc_context({"svg.fonttype": "none", "font.family": "DejaVu Sans"}):
        fig = Figure(figsize=(22.0, 13.0), dpi=180, facecolor="#FFFFFF")
        ax = fig.add_axes((0.012, 0.015, 0.976, 0.970))
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(0.0, 100.0)
        ax.axis("off")

        # ------------------------------------------------------------------
        # Outer Engineering Border & Title Block
        # ------------------------------------------------------------------
        ax.add_patch(
            patches.Rectangle((0.4, 0.5), 99.2, 99.0, facecolor="#FFFFFF", edgecolor="#0F172A", linewidth=1.8, zorder=0)
        )
        ax.add_patch(
            patches.Rectangle((0.4, 92.8), 99.2, 6.7, facecolor="#0F172A", edgecolor="#0F172A", linewidth=1.0, zorder=1)
        )
        ax.text(
            1.8,
            96.9,
            "DC-M1-01 — SINGLE-LINE ELECTRICAL & COUPLED LIQUID GPU / CHW COOLING DIAGRAM",
            ha="left",
            va="center",
            fontsize=12.5,
            fontweight="bold",
            color="#F8FAFC",
            zorder=2,
        )
        ax.text(
            1.8,
            94.3,
            "3.2 MW AI Data Center  |  2N 13.8 kV / 480 V Power Train  |  N+1 Direct-to-Chip GPU Liquid Cooling (ASHRAE W27)  |  N+1 Chilled Water & 120 m³ TES-1  |  Air Hall A (ASHRAE A1)",
            ha="left",
            va="center",
            fontsize=7.6,
            color="#BAE6FD",
            zorder=2,
        )
        ax.text(
            98.6,
            96.9,
            "REV 1.0  |  PLANT: DC-M1-01",
            ha="right",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#38BDF8",
            zorder=2,
        )
        ax.text(
            98.6,
            94.3,
            (
                f"LIMITS: GEN STEP ≤{limits['gen_step_load_limit_kw']:.0f} kW | "
                f"SYNC ±{limits['sync_max_delta_f_hz']:.2f} Hz / ±{limits['sync_max_delta_phase_deg']:.0f}° / ±{limits['sync_max_delta_v_pct']:.0f}%V | "
                f"W27 {limits['cdu_supply_allowable_min_c']:.0f}–{limits['cdu_supply_allowable_max_c']:.0f}°C (+{limits['cdu_dewpoint_margin_c']:.1f}°C DP) | "
                f"A1 {limits['hall_inlet_allowable_min_c']:.0f}–{limits['hall_inlet_allowable_max_c']:.0f}°C"
            ),
            ha="right",
            va="center",
            fontsize=6.5,
            color="#FDE68A",
            zorder=2,
        )

        # ------------------------------------------------------------------
        # Subsystem Zone Frames
        # ------------------------------------------------------------------
        zones = [
            (1.3, 47.0, 44.5, 44.6, "#FFFBEB", "#F59E0B", "#92400E", "1. 2N UTILITY, STANDBY GENERATION & 480 V SWITCHGEAR (WEST POWER YARD)"),
            (1.3, 9.2, 44.5, 36.6, "#FEF2F2", "#F87171", "#991B1B", "2. 2N CRITICAL UPS, ATS & ESSENTIAL / MECHANICAL BUS DISTRIBUTION"),
            (47.2, 60.5, 51.5, 31.1, "#ECFEFF", "#06B6D4", "#0E7490", "3. DIRECT-TO-CHIP GPU LIQUID COOLING (N+1 CDUs & POD_A / POD_B — ASHRAE W27)"),
            (47.2, 9.2, 32.5, 50.0, "#EFF6FF", "#3B82F6", "#1E40AF", "4. CENTRAL CHILLED WATER, 120 m³ TES-1 & CONDENSER TOWER PLANT"),
            (80.8, 9.2, 17.9, 50.0, "#EEF2FF", "#6366F1", "#3730A3", "5. AIR DATA HALL A (ASHRAE A1)"),
        ]
        for x0, y0, w, h, bg, border, title_c, title in zones:
            ax.add_patch(
                patches.FancyBboxPatch(
                    (x0, y0),
                    w,
                    h,
                    boxstyle="round,pad=0.2,rounding_size=0.6",
                    facecolor=bg,
                    edgecolor=border,
                    linewidth=1.2,
                    linestyle="--",
                    zorder=1,
                )
            )
            title_x = x0 + (3.2 if title.startswith("4.") else 0.9)
            ax.text(title_x, y0 + h - 1.05, title, ha="left", va="top", fontsize=6.9, fontweight="bold", color=title_c, zorder=2)

        # ==================================================================
        # ZONE 1: 2N ELECTRICAL POWER YARD (UTIL_A/B, GEN-1/2, SWGR_A/B, TIE_CB)
        # ==================================================================
        pwr_a = "#DC2626"  # Bus A crimson
        pwr_b = "#2563EB"  # Bus B royal blue
        pwr_gen = "#D97706"  # Generator amber
        pwr_ess = "#059669"  # UPS-backed essential emerald
        pwr_mech = "#7C3AED"  # Non-UPS mechanical violet

        # Utility Transformers UTIL_A & UTIL_B
        for uid, cx, col, side in [("UTIL_A", 12.2, pwr_a, "left"), ("UTIL_B", 34.8, pwr_b, "right")]:
            ax.add_patch(patches.Circle((cx, 85.4), 1.35, facecolor="#FFFFFF", edgecolor=col, lw=1.6, zorder=6))
            ax.add_patch(patches.Circle((cx, 83.4), 1.35, facecolor="#FFFFFF", edgecolor=col, lw=1.6, zorder=6))
            ax.text(cx, 88.2, f"{uid} (13.8kV/480V)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0F172A", zorder=8)
            tx = cx - 2.0 if side == "left" else cx + 2.0
            ha = "right" if side == "left" else "left"
            ax.text(tx, 84.4, "4,000 kW\nUtility Feeder", ha=ha, va="center", fontsize=5.3, color="#475569", zorder=8)

        # Compact Paralleling & Generator Protection Rules Card (center between UTIL_A & UTIL_B)
        ax.add_patch(
            patches.FancyBboxPatch(
                (16.6, 65.5),
                13.8,
                21.5,
                boxstyle="round,pad=0.2,rounding_size=0.4",
                facecolor="#FFFFFF",
                edgecolor="#F59E0B",
                lw=1.1,
                zorder=5,
            )
        )
        ax.text(23.5, 85.3, "PARALLELING & PROTECTION", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#92400E", zorder=7)
        ax.text(
            23.5,
            75.0,
            "LIVE SYNC WINDOW\n"
            "|Δf| ≤ 0.15 Hz\n"
            "|Δφ| ≤ 10 deg\n"
            "|ΔV| ≤ 3.0%\n\n"
            "GEN-1 / GEN-2 LIMITS\n"
            "1,650 kW Cont / 1,800 Peak\n"
            "Step-Load Cap ≤ 450 kW\n"
            "Droop 4% | Crank 45 s\n"
            "Trip <57.5 / >62.5 Hz\n\n"
            "CHILLER SOFT-START\n"
            "Use KW_LIMIT_CH* (30–100%)",
            ha="center",
            va="center",
            fontsize=5.0,
            color="#334155",
            zorder=7,
        )

        # Utility feeders down through CB_UTIL_A / CB_UTIL_B to SWGR_A / SWGR_B (at y=51.8)
        _draw_ortho_line(ax, [(12.2, 82.0), (12.2, 51.8)], color=pwr_a, lw=2.5)
        _draw_ortho_line(ax, [(34.8, 82.0), (34.8, 51.8)], color=pwr_b, lw=2.5)
        _draw_breaker(ax, patches, 12.2, 72.5, "CB_UTIL_A", default_closed=True, sync_check=True, label_side="left")
        _draw_breaker(ax, patches, 34.8, 72.5, "CB_UTIL_B", default_closed=True, sync_check=True, label_side="right")

        # Generators GEN-1 & GEN-2 + Fuel Day Tanks
        for gid, fuel_id, cx, bus_x, cb_id, info_x, info_ha in [
            ("GEN-1", "FUEL_DAY_1", 5.2, 8.2, "CB_GEN1", 2.0, "left"),
            ("GEN-2", "FUEL_DAY_2", 41.8, 38.8, "CB_GEN2", 45.0, "right"),
        ]:
            ax.add_patch(patches.Circle((cx, 70.8), 2.30, facecolor="#FEF08A", edgecolor="#B45309", lw=1.8, zorder=6))
            ax.text(cx, 71.35, gid, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0F172A", zorder=8)
            ax.text(cx, 69.75, "~ 480V", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#92400E", zorder=8)
            ax.text(info_x, 66.2, "1650 kW\n≤450 step", ha=info_ha, va="center", fontsize=4.8, color="#78350F", zorder=8)
            # Fuel day tank badge above generator
            ax.add_patch(
                patches.FancyBboxPatch(
                    (cx - 2.6, 75.6),
                    5.2,
                    2.6,
                    boxstyle="round,pad=0.1,rounding_size=0.25",
                    facecolor="#FFEDD5",
                    edgecolor="#C2410C",
                    lw=1.1,
                    zorder=6,
                )
            )
            ax.text(cx, 77.2, fuel_id, ha="center", va="center", fontsize=5.4, fontweight="bold", color="#9A3412", zorder=8)
            ax.text(cx, 76.15, "1500 L Day Tank", ha="center", va="center", fontsize=4.5, color="#9A3412", zorder=8)
            _draw_ortho_line(ax, [(cx, 75.6), (cx, 73.1)], color="#C2410C", lw=1.2, ls="--")
            # Generator feeder down through CB_GEN* to SWGR_*
            _draw_ortho_line(ax, [(cx, 68.5), (cx, 60.5), (bus_x, 60.5), (bus_x, 51.8)], color=pwr_gen, lw=2.2)
            _draw_breaker(ax, patches, bus_x, 57.5, cb_id, default_closed=False, sync_check=True, label_side="top")

        # Main 480V Switchgear Busbars SWGR_A and SWGR_B (at y=51.8)
        ax.plot([3.2, 20.4], [51.8, 51.8], color=pwr_a, lw=5.2, solid_capstyle="butt", zorder=6)
        ax.plot([26.6, 43.8], [51.8, 51.8], color=pwr_b, lw=5.2, solid_capstyle="butt", zorder=6)
        ax.text(
            11.8,
            49.5,
            "SWGR_A  (480 V / 60 Hz Bus A)",
            ha="center",
            va="center",
            fontsize=6.6,
            fontweight="bold",
            color=pwr_a,
            bbox={"boxstyle": "round,pad=0.18", "fc": "#FFFBEB", "ec": "none"},
            zorder=9,
        )
        ax.text(
            35.2,
            49.5,
            "SWGR_B  (480 V / 60 Hz Bus B)",
            ha="center",
            va="center",
            fontsize=6.6,
            fontweight="bold",
            color=pwr_b,
            bbox={"boxstyle": "round,pad=0.18", "fc": "#FFFBEB", "ec": "none"},
            zorder=9,
        )

        # Bus Tie Breaker TIE_CB
        _draw_ortho_line(ax, [(20.4, 51.8), (26.6, 51.8)], color="#334155", lw=2.8)
        _draw_breaker(ax, patches, 23.5, 51.8, "TIE_CB", default_closed=False, sync_check=True, label_side="top")

        # ==================================================================
        # ZONE 2: ATS_IT_A/B, UPS-1/2, ATS_MECH, BUS_COOL_ESS, BUS_MECH
        # ==================================================================
        # ATS_IT_A at (9.0, 39.2): Pri SWGR_A, Alt SWGR_B
        _draw_ortho_line(ax, [(7.8, 51.8), (7.8, 40.7)], color=pwr_a, lw=2.0)
        _draw_ortho_line(ax, [(28.8, 51.8), (28.8, 43.4), (10.2, 43.4), (10.2, 40.7)], color=pwr_b, lw=1.4, ls="--")
        _draw_ats(ax, patches, 9.0, 39.2, "ATS_IT_A", "Pri: SWGR_A | Alt: B")

        # ATS_MECH at (23.5, 39.2): Pri SWGR_A, Alt SWGR_B (Can Open)
        _draw_ortho_line(ax, [(16.8, 51.8), (16.8, 42.3), (22.3, 42.3), (22.3, 40.7)], color=pwr_a, lw=2.0)
        _draw_ortho_line(ax, [(30.8, 51.8), (30.8, 42.3), (24.7, 42.3), (24.7, 40.7)], color=pwr_b, lw=1.4, ls="--")
        _draw_ats(ax, patches, 23.5, 39.2, "ATS_MECH", "Pri: A | Alt: B | OPEN")

        # ATS_IT_B at (38.0, 39.2): Pri SWGR_B, Alt SWGR_A
        _draw_ortho_line(ax, [(39.2, 51.8), (39.2, 40.7)], color=pwr_b, lw=2.0)
        _draw_ortho_line(ax, [(18.2, 51.8), (18.2, 44.5), (36.8, 44.5), (36.8, 40.7)], color=pwr_a, lw=1.4, ls="--")
        _draw_ats(ax, patches, 38.0, 39.2, "ATS_IT_B", "Pri: SWGR_B | Alt: A")

        # UPS-1 & UPS-2
        for uid, cx, col in [("UPS-1", 9.0, pwr_a), ("UPS-2", 38.0, pwr_b)]:
            _draw_ortho_line(ax, [(cx, 37.7), (cx, 33.4)], color=col, lw=2.0)
            ax.add_patch(
                patches.FancyBboxPatch(
                    (cx - 4.4, 27.6),
                    8.8,
                    5.8,
                    boxstyle="round,pad=0.15,rounding_size=0.4",
                    facecolor="#ECFDF5",
                    edgecolor="#059669",
                    lw=1.6,
                    zorder=6,
                )
            )
            ax.text(cx, 31.8, uid, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#065F46", zorder=8)
            ax.text(cx, 30.0, "2,800 kW | 250 kWh Batt", ha="center", va="center", fontsize=5.3, color="#047857", zorder=8)
            ax.text(cx, 28.6, "2N Critical (~12m @ 2.5MW)", ha="center", va="center", fontsize=4.9, color="#334155", zorder=8)

        # UPS-1 & UPS-2 outputs feed Critical IT (POD_A/B + HALL_A) & BUS_COOL_ESS
        _draw_ortho_line(ax, [(9.0, 27.6), (9.0, 23.0), (38.0, 23.0), (38.0, 27.6)], color=pwr_ess, lw=2.2)

        # BUS_COOL_ESS (UPS-backed essential cooling)
        ax.plot([3.2, 21.8], [19.4, 19.4], color=pwr_ess, lw=4.5, solid_capstyle="butt", zorder=6)
        _draw_ortho_line(ax, [(12.5, 23.0), (12.5, 19.4)], color=pwr_ess, lw=2.2)
        ax.text(12.5, 20.6, "BUS_COOL_ESS (UPS-Backed Essential Cooling)", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#065F46", zorder=8)

        # CB_CDU1..3 & Essential Load Box (line stops cleanly at breaker top/bottom, clear of label!)
        for cb_id, bx in [("CB_CDU1", 6.0), ("CB_CDU2", 12.5), ("CB_CDU3", 19.0)]:
            _draw_ortho_line(ax, [(bx, 19.4), (bx, 16.9)], color=pwr_ess, lw=1.6)
            _draw_breaker(ax, patches, bx, 16.0, cb_id, default_closed=True, sync_check=False, label_side="bottom")
        ax.text(12.5, 10.6, "Feeds: CDU-1..3, CHWP-1..3, CRAH-1..4  |  2N UPS -> POD_A, POD_B, HALL_A", ha="center", va="center", fontsize=5.0, fontweight="bold", color="#065F46", zorder=8)

        # ATS_MECH -> BUS_MECH (Non-UPS Mechanical Bus)
        _draw_ortho_line(ax, [(23.5, 37.7), (23.5, 25.8), (34.5, 25.8), (34.5, 19.4)], color=pwr_mech, lw=2.4)
        ax.plot([25.2, 43.8], [19.4, 19.4], color=pwr_mech, lw=4.5, solid_capstyle="butt", zorder=6)
        ax.text(34.5, 20.6, "BUS_MECH (Non-UPS Mechanical)", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#5B21B6", zorder=8)

        for cb_id, bx in [("CB_CH1", 28.0), ("CB_CH2", 34.5), ("CB_CH3", 41.0)]:
            _draw_ortho_line(ax, [(bx, 19.4), (bx, 16.9)], color=pwr_mech, lw=1.6)
            _draw_breaker(ax, patches, bx, 16.0, cb_id, default_closed=True, sync_check=False, label_side="bottom")
        ax.text(34.5, 10.6, "Feeds: CH-1..3, CWP-1..3, CT-1..3 (Shed/Soft-Start on Gen via KW_LIMIT_CH*)", ha="center", va="center", fontsize=5.0, fontweight="bold", color="#5B21B6", zorder=8)

        # Power-to-Cooling Cross-Domain Dashed Couplings
        _draw_ortho_line(ax, [(43.8, 19.4), (47.2, 19.4)], color=pwr_mech, lw=1.6, ls="--", arrow=True, patches_mod=patches)
        _draw_ortho_line(ax, [(38.0, 27.6), (45.2, 27.6), (45.2, 74.0), (47.2, 74.0)], color=pwr_ess, lw=1.5, ls="--", arrow=True, patches_mod=patches)

        # ==================================================================
        # ZONE 3: DIRECT-TO-CHIP GPU LIQUID COOLING (CDU-1..3 & POD_A / POD_B)
        # ==================================================================
        glycol_sup = "#0891B2"  # Secondary glycol supply cyan
        glycol_ret = "#DB2777"  # Secondary glycol return magenta
        chw_sup = "#1D4ED8"
        chw_ret = "#0EA5E9"

        cdu_ys = [84.2, 74.8, 65.4]
        for idx, cy in enumerate(cdu_ys, start=1):
            cdu_id = f"CDU-{idx}"
            running_lbl = "RUN (Lead)" if idx <= 2 else "N+1 STBY"
            ax.add_patch(
                patches.FancyBboxPatch(
                    (50.2, cy - 3.3),
                    11.2,
                    6.6,
                    boxstyle="round,pad=0.15,rounding_size=0.4",
                    facecolor="#CFFAFE",
                    edgecolor="#0E7490",
                    lw=1.5,
                    zorder=6,
                )
            )
            ax.text(55.8, cy + 1.5, f"{cdu_id}  [{running_lbl}]", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#0F172A", zorder=8)
            ax.text(55.8, cy - 0.2, "900 kW | 34 kg/s Sec | 30 kg/s Pri", ha="center", va="center", fontsize=5.1, color="#155E75", zorder=8)
            ax.text(55.8, cy - 1.85, f"DP_CDU{idx}_FLT (18 kPa clean) | POS_V_CDU{idx}", ha="center", va="center", fontsize=4.8, color="#334155", zorder=8)
            # Supply to liquid header (x=67.2) & return from return header (x=70.0)
            _draw_ortho_line(ax, [(61.4, cy + 1.1), (67.2, cy + 1.1)], color=glycol_sup, lw=2.1, arrow=True, patches_mod=patches)
            _draw_ortho_line(ax, [(70.0, cy - 1.1), (61.4, cy - 1.1)], color=glycol_ret, lw=1.9, arrow=True, patches_mod=patches)

        # Common Secondary Glycol Supply & Return Headers
        ax.plot([67.2, 67.2], [64.0, 86.2], color=glycol_sup, lw=3.8, zorder=5)
        ax.plot([70.0, 70.0], [64.0, 86.2], color=glycol_ret, lw=3.4, zorder=5)
        ax.text(67.2, 87.3, "TT_CDU_HDR_SUP\n(W27 ≤35°C)", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=glycol_sup, zorder=8)
        ax.text(72.6, 63.0, "TT_CDU_HDR_RET", ha="center", va="top", fontsize=5.2, fontweight="bold", color=glycol_ret, zorder=8)

        # GPU Liquid Pods POD_A & POD_B
        for pod_id, py in [("POD_A", 81.2), ("POD_B", 68.8)]:
            ax.add_patch(
                patches.FancyBboxPatch(
                    (78.2, py - 4.4),
                    18.6,
                    8.8,
                    boxstyle="round,pad=0.2,rounding_size=0.45",
                    facecolor="#1E293B",
                    edgecolor="#06B6D4",
                    lw=1.8,
                    zorder=6,
                )
            )
            ax.text(87.5, py + 2.3, f"{pod_id} — Direct-to-Chip AI GPU Racks", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#F8FAFC", zorder=8)
            ax.text(87.5, py + 0.1, "750 kW IT | 6,750 kJ/K (~90 s W27 Cliff if uncooled)", ha="center", va="center", fontsize=5.2, color="#67E8F9", zorder=8)
            in_tag = f"TT_{pod_id}_IN"
            out_tag = f"TT_{pod_id}_OUT"
            ax.text(87.5, py - 2.1, f"{in_tag} / {out_tag}  |  2N Fed by UPS-1 & UPS-2", ha="center", va="center", fontsize=5.1, color="#FDE68A", zorder=8)
            # Supply & Return connections
            _draw_ortho_line(ax, [(67.2, py + 1.5), (78.2, py + 1.5)], color=glycol_sup, lw=2.3, arrow=True, patches_mod=patches)
            _draw_ortho_line(ax, [(78.2, py - 1.5), (70.0, py - 1.5)], color=glycol_ret, lw=2.1, arrow=True, patches_mod=patches)

        # Primary CHW vertical risers connecting Zone 4 CHW headers up to CDU-1..3
        _draw_ortho_line(ax, [(48.3, 53.6), (48.3, 85.2), (50.2, 85.2)], color=chw_sup, lw=2.2, arrow=True, patches_mod=patches)
        _draw_ortho_line(ax, [(48.3, 75.8), (50.2, 75.8)], color=chw_sup, lw=2.0)
        _draw_ortho_line(ax, [(48.3, 66.4), (50.2, 66.4)], color=chw_sup, lw=2.0)
        _draw_ortho_line(ax, [(50.2, 83.2), (49.3, 83.2), (49.3, 55.2)], color=chw_ret, lw=1.9, arrow=True, patches_mod=patches)
        _draw_ortho_line(ax, [(50.2, 73.8), (49.3, 73.8)], color=chw_ret, lw=1.7)
        _draw_ortho_line(ax, [(50.2, 64.4), (49.3, 64.4)], color=chw_ret, lw=1.7)

        # ==================================================================
        # ZONE 4: CENTRAL COOLING PLANT (CT-1..3, BASIN_1, CWP-1..3, CH-1..3, CHWP-1..3, TES-1)
        # ==================================================================
        cw_sup = "#0D9488"
        cw_ret = "#EA580C"

        # Cooling Towers CT-1..3 (bottom-left of Zone 4)
        for idx, cx in enumerate([51.2, 57.6, 64.0], start=1):
            ct_id = f"CT-{idx}"
            poly = patches.Polygon(
                [(cx - 2.3, 11.4), (cx + 2.3, 11.4), (cx + 1.7, 17.0), (cx - 1.7, 17.0)],
                closed=True,
                facecolor="#CCFBF1",
                edgecolor="#0F766E",
                lw=1.4,
                zorder=6,
            )
            ax.add_patch(poly)
            ax.text(cx, 14.8, ct_id, ha="center", va="center", fontsize=6.7, fontweight="bold", color="#0F172A", zorder=8)
            ax.text(cx, 12.9, "1500 kW", ha="center", va="center", fontsize=4.9, color="#115E59", zorder=8)

        # Common Basin BASIN_1 & Condenser Pumps CWP-1..3
        ax.add_patch(
            patches.FancyBboxPatch(
                (68.2, 11.2),
                10.2,
                6.0,
                boxstyle="round,pad=0.12,rounding_size=0.35",
                facecolor="#99F6E4",
                edgecolor="#0F766E",
                lw=1.5,
                zorder=6,
            )
        )
        ax.text(73.3, 15.4, "BASIN_1 & CWP-1..3", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#0F172A", zorder=8)
        ax.text(73.3, 13.5, "LT_BASIN_1 (2.0m / <0.25m Trip)", ha="center", va="center", fontsize=4.7, color="#115E59", zorder=8)
        ax.text(73.3, 12.0, "3×65 kg/s CWP | FT_CT_MAKEUP", ha="center", va="center", fontsize=4.7, color="#334155", zorder=8)

        # CW Supply & Return piping between Towers/Basin and Chillers (clean separation from CH-3!)
        _draw_ortho_line(ax, [(66.4, 14.2), (68.2, 14.2)], color=cw_sup, lw=2.0)
        _draw_ortho_line(ax, [(73.3, 17.2), (73.3, 20.3), (52.5, 20.3)], color=cw_sup, lw=2.2, arrow=True, patches_mod=patches)
        ax.text(65.0, 20.7, "CWS (TT_CWS)", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=cw_sup, zorder=8)
        _draw_ortho_line(ax, [(52.5, 23.6), (57.6, 23.6), (57.6, 17.0)], color=cw_ret, lw=2.0, arrow=True, patches_mod=patches)
        ax.text(64.5, 24.0, "CWR (TT_CWR_HDR ≤42°C)", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=cw_ret, zorder=8)

        # 3 Centrifugal Chillers CH-1..3 (middle of Zone 4, elevated cleanly above CW pipes)
        for idx, cy in enumerate([48.6, 39.4, 30.2], start=1):
            ch_id = f"CH-{idx}"
            role = "Lead" if idx <= 2 else "N+1 Stby"
            ax.add_patch(
                patches.FancyBboxPatch(
                    (50.6, cy - 3.2),
                    12.8,
                    6.4,
                    boxstyle="round,pad=0.15,rounding_size=0.4",
                    facecolor="#DBEAFE",
                    edgecolor="#1D4ED8",
                    lw=1.5,
                    zorder=6,
                )
            )
            ax.text(57.0, cy + 1.45, f"{ch_id}  ({role})", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#0F172A", zorder=8)
            ax.text(57.0, cy - 0.15, "1,200 kW | COP 5.5 | 300 s Ramp", ha="center", va="center", fontsize=5.0, color="#1E3A8A", zorder=8)
            ax.text(57.0, cy - 1.80, f"KW_LIMIT_CH{idx} (30–100%) | CB_CH{idx}", ha="center", va="center", fontsize=4.8, color="#4338CA", zorder=8)
            # CHW supply right into CHWP/header & CHW return
            _draw_ortho_line(ax, [(63.4, cy + 1.1), (67.4, cy + 1.1)], color=chw_sup, lw=2.0)
            _draw_ortho_line(ax, [(68.8, cy - 1.1), (63.4, cy - 1.1)], color=chw_ret, lw=1.8)

        # CHW Supply & Return Headers + CHWP-1..3
        ax.plot([67.4, 67.4], [28.4, 53.6], color=chw_sup, lw=3.6, zorder=5)
        ax.plot([68.8, 68.8], [28.4, 55.2], color=chw_ret, lw=3.2, zorder=5)
        ax.text(74.8, 53.8, "CHWS/CHWR HDR\nTT_CHWS_HDR | CHWP-1..3", ha="center", va="center", fontsize=5.0, fontweight="bold", color=chw_sup, zorder=8)

        # Connect CHW headers to Zone 3 vertical risers
        _draw_ortho_line(ax, [(67.4, 53.6), (48.3, 53.6)], color=chw_sup, lw=2.0)
        _draw_ortho_line(ax, [(49.3, 55.2), (68.8, 55.2)], color=chw_ret, lw=1.8)

        # Stratified Thermal Energy Storage Tank TES-1 (120 m³)
        ax.add_patch(
            patches.FancyBboxPatch(
                (71.2, 31.2),
                7.2,
                16.6,
                boxstyle="round,pad=0.15,rounding_size=0.8",
                facecolor="#E0F2FE",
                edgecolor="#0369A1",
                lw=1.7,
                zorder=6,
            )
        )
        # Cold lower stratified half
        ax.add_patch(
            patches.Rectangle((71.4, 31.4), 6.8, 9.2, facecolor="#38BDF8", edgecolor="none", alpha=0.55, zorder=6)
        )
        ax.plot([71.4, 78.2], [40.6, 40.6], color="#0369A1", lw=1.3, ls="--", zorder=7)
        ax.text(74.8, 45.3, "TES-1", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A", zorder=8)
        ax.text(74.8, 42.9, "120 m³", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#0369A1", zorder=8)
        ax.text(74.8, 37.8, "1,116 kWh_th\n7°C / 15°C\nSOC_TES1", ha="center", va="center", fontsize=5.2, color="#0C4A6E", zorder=8)
        ax.text(74.8, 33.2, "AUTO / CHG / DIS\n≤80 kg/s", ha="center", va="center", fontsize=4.8, color="#0C4A6E", zorder=8)
        _draw_ortho_line(ax, [(67.4, 35.0), (71.2, 35.0)], color=chw_sup, lw=2.0, bidirectional=True, patches_mod=patches)
        _draw_ortho_line(ax, [(68.8, 44.5), (71.2, 44.5)], color=chw_ret, lw=1.9, bidirectional=True, patches_mod=patches)

        # ==================================================================
        # ZONE 5: AIR DATA HALL A (CRAH-1..4 -> HALL_A / ZONE_1..4)
        # ==================================================================
        # CHW supply & return trunks into CRAH-1..4
        _draw_ortho_line(ax, [(67.4, 51.4), (82.0, 51.4), (82.0, 14.2)], color=chw_sup, lw=2.0)
        _draw_ortho_line(ax, [(83.0, 14.2), (83.0, 50.0), (68.8, 50.0)], color=chw_ret, lw=1.7)

        for idx, ry in enumerate([48.0, 38.2, 28.4, 18.6], start=1):
            crah_id = f"CRAH-{idx}"
            zone_id = f"ZONE_{idx}"
            ax.add_patch(
                patches.FancyBboxPatch(
                    (83.8, ry - 3.3),
                    6.2,
                    6.6,
                    boxstyle="round,pad=0.12,rounding_size=0.35",
                    facecolor="#E0E7FF",
                    edgecolor="#4F46E5",
                    lw=1.3,
                    zorder=6,
                )
            )
            ax.text(86.9, ry + 1.2, crah_id, ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A", zorder=8)
            ax.text(86.9, ry - 1.0, "400 kW\nSP_SAT", ha="center", va="center", fontsize=4.9, color="#3730A3", zorder=8)

            ax.add_patch(
                patches.FancyBboxPatch(
                    (91.6, ry - 3.3),
                    6.2,
                    6.6,
                    boxstyle="round,pad=0.12,rounding_size=0.35",
                    facecolor="#DCFCE7",
                    edgecolor="#15803D",
                    lw=1.3,
                    zorder=6,
                )
            )
            ax.text(94.7, ry + 1.2, zone_id, ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A", zorder=8)
            ax.text(94.7, ry - 1.0, "250 kW IT\n15–32°C", ha="center", va="center", fontsize=4.9, color="#166534", zorder=8)

            _draw_ortho_line(ax, [(90.0, ry), (91.6, ry)], color="#6366F1", lw=1.6, arrow=True, patches_mod=patches)

        ax.add_patch(
            patches.FancyBboxPatch(
                (82.4, 10.4),
                15.4,
                3.6,
                boxstyle="round,pad=0.1,rounding_size=0.3",
                facecolor="#312E81",
                edgecolor="#312E81",
                lw=1.0,
                zorder=6,
            )
        )
        ax.text(90.1, 12.2, "HALL_A (1,000 kW Air IT | TT_HALL_DEW | RH ≤80%)", ha="center", va="center", fontsize=5.3, fontweight="bold", color="#EEF2FF", zorder=8)

        # ==================================================================
        # Bottom Legend & Telemetry Reference Strip
        # ==================================================================
        ax.add_patch(
            patches.Rectangle((1.3, 1.4), 97.4, 6.7, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1, zorder=2)
        )
        legend_items = [
            (pwr_a, "-", "Bus A (480V / UTIL_A)"),
            (pwr_b, "-", "Bus B (480V / UTIL_B)"),
            (pwr_gen, "-", "GEN-1/2 Standby"),
            (pwr_ess, "-", "UPS / BUS_COOL_ESS"),
            (pwr_mech, "-", "BUS_MECH (Non-UPS)"),
            (glycol_sup, "-", "GPU Glycol Supply (W27)"),
            (glycol_ret, "-", "GPU Glycol Return"),
            (chw_sup, "-", "CHW Supply (CHWS)"),
            (chw_ret, "-", "CHW Return (CHWR)"),
            (cw_sup, "-", "Condenser Supply (CWS)"),
            (cw_ret, "-", "Condenser Return (CWR)"),
        ]
        lx = 2.4
        ly = 6.2
        for idx, (col, ls, lbl) in enumerate(legend_items):
            if idx == 6:
                lx = 2.4
                ly = 3.2
            ax.plot([lx, lx + 2.2], [ly, ly], color=col, lw=2.6, ls=ls, zorder=4)
            ax.text(lx + 2.6, ly, lbl, ha="left", va="center", fontsize=5.8, fontweight="bold", color="#1E293B", zorder=4)
            lx += 16.0

        svg_path.parent.mkdir(parents=True, exist_ok=True)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        FigureCanvasSVG(fig).print_svg(str(svg_path))
        FigureCanvasAgg(fig).print_png(str(png_path))


def generate_m1_sld(
    output_dir: Path | None = None,
    *,
    force: bool = False,
) -> tuple[Path, Path]:
    """Generate (or reuse cached) DC-M1-01 Single-Line Electrical & Cooling Diagram.

    Returns ``(svg_path, png_path)`` as resolved ``Path`` objects.
    """
    default_svg = GENERATED_DIR / SLD_SVG_FILENAME
    default_png = GENERATED_DIR / SLD_PNG_FILENAME

    if force or not (default_svg.exists() and default_png.exists()):
        _render_m1_sld(default_svg, default_png)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        dst_svg = out / SLD_SVG_FILENAME
        dst_png = out / SLD_PNG_FILENAME
        if default_svg.resolve() != dst_svg.resolve():
            shutil.copy2(default_svg, dst_svg)
        if default_png.resolve() != dst_png.resolve():
            shutil.copy2(default_png, dst_png)
        return dst_svg.resolve(), dst_png.resolve()

    return default_svg.resolve(), default_png.resolve()


__all__ = [
    "GENERATED_DIR",
    "SLD_PNG_FILENAME",
    "SLD_SVG_FILENAME",
    "generate_m1_sld",
]
