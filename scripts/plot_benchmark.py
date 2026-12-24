#!/usr/bin/env python3
"""Generate dark-mode publication charts & banner directly from `data/benchmark_results.json`.

Outputs:
  - `assets/curtailment_benchmark.png`: 4-panel dark-mode chart (>= 2400x1350 px):
      (1) Apple Silicon M5 Latency & Throughput Bar Chart (ARM64 vs NEON-C vs Scalar-C vs NumPy vs Python)
      (2) CAISO 2024 Diurnal Duck Curve (Net Load MW, Midday Solar Curtailment MWh & SP15 LMP $/MWh)
      (3) Hirth (2013) VRE Penetration & Value-Factor Cannibalization Curve (0.5x..3.0x Solar/Wind)
      (4) 1,024-Design Battery Curtailment Recovery Pareto Frontier (All Curtailment vs System-Only)
  - `assets/header.jpg`: Clean GitHub dark-mode social header banner (1600x520 px, NO premature badges).
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH_JSON = REPO_ROOT / "data" / "benchmark_results.json"
ASSETS_DIR = REPO_ROOT / "assets"

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"
GREEN = "#3fb950"
AMBER = "#f0883e"
CORAL = "#f85149"
PURPLE = "#bc8cff"
TEAL = "#39c5cf"


def _style_ax(ax: plt.Axes, title: str) -> None:
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=10.4, fontweight="bold", pad=9, loc="left")
    ax.tick_params(colors=MUTED, labelsize=8.8)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.6, alpha=0.6)
    for sp in ax.spines.values():
        sp.set_color(GRID)


def make_benchmark_png(data: dict) -> pathlib.Path:
    b24 = data["benchmarks"]["caiso_2024_full_year"]
    nat = b24["native"]
    sp = b24["speedups"]
    emp = data["empirical"]
    s24 = emp["caiso_2024_summary"]
    diur = np.array(emp["caiso_2024_diurnal"], dtype=np.float64)
    hirth = emp["hirth_diagonal_sweep_2024"]
    bh = emp["battery_highlights_2024"]
    arm_meta = data["binaries"]["arm64"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.2), dpi=220, facecolor=BG)
    fig.subplots_adjust(left=0.135, right=0.935, top=0.865, bottom=0.085, wspace=0.36, hspace=0.36)

    cpu = data["hardware"]["cpu"]
    fig.suptitle(
        f"curtailment-silicon  |  CAISO Renewable Curtailment, Cannibalization & 1,024-Design Battery Recovery ({cpu})",
        color=TEXT,
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        (
            f"Raw ARM64+NEON Mach-O ({arm_meta['total_bytes']:,} B, {arm_meta['neon_2d_count']} .2d ops, 0 libc imports)  |  "
            f"CAISO 2024: {s24['total_curt_mwh']/1e6:.2f} TWh curtailed ({s24['total_curt_rate']*100:.2f}% VRE)  |  "
            f"Class {data['parity']['caiso_2024_vs_oracle_class']} FP64 parity ({data['parity']['caiso_2024_vs_oracle_max_rel_err']:.2e})"
        ),
        color=MUTED,
        fontsize=9.3,
        ha="center",
    )

    # ---------------- Panel 1: Execution Latency (Log Scale) ----------------
    ax = axes[0, 0]
    _style_ax(ax, "1. Full-Year Latency (8,784h x 64 VRE + 1,024 Batt)")
    labels = [
        "Raw ARM64+NEON\n(8-design 4-pipe)",
        "Matched NEON-C\n(-O3 -mcpu=native)",
        "Matched Scalar-C\n(-fno-tree-vectorize)",
        "Vectorized NumPy\n(1,024-wide/hr)",
        "Pure Python Loop\n(batt-only, 32-des est.)",
    ]
    vals = [
        nat["arm64"]["median_ms"],
        nat["neon_c"]["median_ms"],
        nat["scalar_c"]["median_ms"],
        b24["numpy_vectorized"]["median_ms"],
        b24["python_per_design"]["extrapolated_full_1024_ms"],
    ]
    colors = [GREEN, CYAN, AMBER, PURPLE, CORAL]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.58, edgecolor="#0d1117", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color=TEXT, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel("Median Compute Latency (ms, log scale — lower is better)", color=MUTED, fontsize=8.8)
    ax.set_xlim(min(vals) * 0.65, max(vals) * 32.0)

    speed_tags = [
        f"{vals[0]:.2f} ms (1.00x)",
        f"{vals[1]:.2f} ms ({sp['arm64_vs_neon_c']:.2f}x)",
        f"{vals[2]:.2f} ms ({sp['arm64_vs_scalar_c']:.1f}x)",
        f"{vals[3]:.1f} ms ({sp['arm64_vs_numpy']:.0f}x)",
        f"{vals[4]:,.0f} ms ({sp['arm64_vs_python_loop']:,.0f}x, batt-only)",
    ]
    for bar, tag in zip(bars, speed_tags):
        ax.text(
            bar.get_width() * 1.14,
            bar.get_y() + bar.get_height() / 2.0,
            tag,
            color=TEXT,
            va="center",
            fontsize=8.0,
            fontweight="bold",
        )

    # ---------------- Panel 2: CAISO 2024 Diurnal Duck Curve & Midday Curtailment ----------------
    ax = axes[0, 1]
    _style_ax(ax, "2. CAISO 2024 Duck Curve: Net Load, Curtailment & LMP")
    hrs = np.arange(24)
    curt_gwh = (diur[:, 2] + diur[:, 3]) / 1e3  # GWh/year at each hour of day
    nl_gw = diur[:, 4] / 1e3
    lmp = diur[:, 5]

    ax.bar(hrs, curt_gwh, width=0.72, color=AMBER, alpha=0.55, label="Curtailment (GWh/yr)")
    ax.set_xlabel("Pacific Hour of Day (0 = HE1 ... 23 = HE24)", color=MUTED, fontsize=8.8)
    ax.set_ylabel("Annual Curtailment by Hour (GWh)", color=AMBER, fontsize=8.8)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(-0.7, 23.7)

    ax2 = ax.twinx()
    ax2.plot(hrs, nl_gw, color=CYAN, linewidth=2.2, marker="o", markersize=3.2, label="Mean Net Load (GW)")
    ax2.plot(hrs, lmp / 2.0, color=CORAL, linewidth=1.8, linestyle="--", label="Mean SP15 LMP ($/MWh / 2)")
    ax2.axhline(0.0, color=MUTED, linewidth=0.7, linestyle=":")
    ax2.set_ylabel("Net Load (GW)  /  SP15 LMP ($/2)", color=CYAN, fontsize=8.8)
    ax2.tick_params(colors=MUTED, labelsize=8.5)
    for spn in ax2.spines.values():
        spn.set_color(GRID)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.6)

    # ---------------- Panel 3: Hirth (2013) VRE Value-Factor Cannibalization ----------------
    ax = axes[1, 0]
    _style_ax(ax, "3. Hirth (2013) VRE Sweep: Value Factor & 3h Ramp")
    scales = [r["scale"] for r in hirth]
    vf_fix = [r["vf_fixed"] for r in hirth]
    vf_adj = [r["vf_merit_adj"] for r in hirth]
    curt_pct = [r["curt_rate_pct"] for r in hirth]
    ramp_gw = [r["max_ramp_3h_mw"] / 1e3 for r in hirth]

    ax.plot(scales, vf_fix, color=CYAN, linewidth=2.1, marker="o", markersize=4.5, label="Value Factor (Fixed Historical LMP)")
    ax.plot(scales, vf_adj, color=GREEN, linewidth=2.1, marker="s", markersize=4.5, label="Value Factor (Merit-Order Adj.)")
    ax.axhline(1.0, color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_xlabel("VRE Fleet Scale Multiplier (Solar & Wind x Historical 2024)", color=MUTED, fontsize=8.8)
    ax.set_ylabel("VRE Capture Value Factor (P_cap / P_base)", color=CYAN, fontsize=8.8)
    ax.set_ylim(-1.75, 1.68)

    ax3 = ax.twinx()
    ax3.plot(scales, curt_pct, color=CORAL, linewidth=2.0, linestyle="--", marker="^", markersize=4.5, label="Structural Surplus Curtailment (%)")
    ax3.plot(scales, ramp_gw, color=AMBER, linewidth=1.8, linestyle="-.", label="Max 3h Net-Load Ramp (GW/3h)")
    ax3.set_ylabel("Curtailment (%)  /  Max 3h Ramp (GW)", color=CORAL, fontsize=8.8)
    ax3.set_ylim(-2.0, 62.0)
    ax3.tick_params(colors=MUTED, labelsize=8.5)
    for spn in ax3.spines.values():
        spn.set_color(GRID)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax.legend(
        h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2,
        facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=6.7, framealpha=0.95,
        columnspacing=0.9, handlelength=1.8,
    )

    # ---------------- Panel 4: Battery Curtailment Recovery Pareto Frontier ----------------
    ax = axes[1, 1]
    _style_ax(ax, "4. Battery Capture Frontier (RTE=85%, P65 Discharge)")
    dur_styles = {2.0: (CYAN, "o", "2h Duration"), 4.0: (GREEN, "s", "4h Duration"), 8.0: (PURPLE, "^", "8h Duration")}
    for dur, (col, mk, lbl) in dur_styles.items():
        pts = sorted([r for r in bh if abs(r["duration_h"] - dur) < 1e-6], key=lambda x: x["e_max_mwh"])
        xs = [p["e_max_mwh"] / 1e3 for p in pts]  # GWh
        ys_all = [p["recovery_pct_all"] for p in pts]
        ys_sys = [p["recovery_pct_sysonly"] for p in pts]
        ax.plot(xs, ys_all, color=col, linewidth=2.1, marker=mk, markersize=5.0, label=f"{lbl} — All Curtailment")
        if dur == 4.0:
            ax.plot(xs, ys_sys, color=AMBER, linewidth=1.8, linestyle="--", marker="D", markersize=4.5, label="4h — System-Only Pool (271 GWh)")

    ax.set_xlabel("Battery Energy Capacity (GWh)", color=MUTED, fontsize=8.8)
    ax.set_ylabel("Curtailment Recovered (% of Accessible Pool)", color=GREEN, fontsize=8.8)
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.7)

    out_png = ASSETS_DIR / "curtailment_benchmark.png"
    fig.savefig(out_png, dpi=220, facecolor=BG)
    plt.close(fig)
    return out_png


def make_header_jpg(data: dict) -> pathlib.Path:
    b24 = data["benchmarks"]["caiso_2024_full_year"]
    sp = b24["speedups"]
    arm = data["binaries"]["arm64"]
    s24 = data["empirical"]["caiso_2024_summary"]

    fig = plt.figure(figsize=(16.0, 5.2), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Subtle background duck-curve silhouette from real CAISO 2024 diurnal profile
    diur = np.array(data["empirical"]["caiso_2024_diurnal"], dtype=np.float64)
    xs = np.linspace(0.5, 15.5, 24)
    nl_norm = (diur[:, 4] - diur[:, 4].min()) / max(float(np.ptp(diur[:, 4])), 1.0)
    curt_norm = (diur[:, 2] + diur[:, 3]) / max((diur[:, 2] + diur[:, 3]).max(), 1.0)
    ax.fill_between(xs, 0.25, 0.25 + 1.35 * curt_norm, color=AMBER, alpha=0.12)
    ax.plot(xs, 0.5 + 1.6 * nl_norm, color=CYAN, alpha=0.22, linewidth=3.0)

    # Top accent bar
    ax.add_patch(FancyBboxPatch((0.6, 4.45), 14.8, 0.06, boxstyle="round,pad=0.0", facecolor=CYAN, edgecolor="none"))

    # Title & subtitle (clean, zero premature audit badges)
    ax.text(0.65, 3.72, "curtailment-silicon", color=TEXT, fontsize=38, fontweight="bold", family="monospace")
    ax.text(
        0.68,
        3.12,
        "CAISO Renewable Curtailment Accounting, Hirth (2013) Value-Factor Cannibalization & 1,024-Design Battery Recovery",
        color=MUTED,
        fontsize=14.5,
    )
    ax.text(
        0.68,
        2.68,
        f"Hand-Emitted Apple Silicon ARM64+NEON Mach-O  |  Zero Compiler, Zero libc/libm, Direct XNU Syscalls  |  {data['hardware']['cpu']}",
        color=TEAL,
        fontsize=11.5,
    )

    # 4 clean metric cards directly from benchmark_results.json
    cards = [
        ("RAW ARM64+NEON", f"{b24['native']['arm64']['median_ms']:.2f} ms", f"{sp['arm64_vs_neon_c']:.2f}x NEON-C | {sp['arm64_vs_scalar_c']:.1f}x Scalar-C", GREEN),
        ("BINARY FOOTPRINT", f"{arm['total_bytes']:,} B", f"{arm['neon_2d_count']} NEON .2d ops | 0 libc", CYAN),
        ("CAISO 2024 CURTAILED", f"{s24['total_curt_mwh']/1e6:.2f} TWh", f"{s24['local_curt_share']*100:.1f}% Local | VF_sol={s24['solar_value_factor']:.2f}", AMBER),
        ("THROUGHPUT", f"{b24['throughput_m_battery_hours_per_sec']['arm64']:,.0f} M/s", f"{sp['arm64_vs_numpy']:.0f}x NumPy | {sp['arm64_vs_python_loop']:,.0f}x Py batt", PURPLE),
    ]
    for i, (k, val, sub, col) in enumerate(cards):
        x0 = 0.65 + i * 3.75
        ax.add_patch(
            FancyBboxPatch(
                (x0, 0.55), 3.48, 1.72,
                boxstyle="round,pad=0.08,rounding_size=0.14",
                facecolor=PANEL, edgecolor=GRID, linewidth=1.3,
            )
        )
        ax.text(x0 + 0.22, 1.92, k, color=MUTED, fontsize=9.5, fontweight="bold", family="monospace")
        ax.text(x0 + 0.22, 1.25, val, color=col, fontsize=23, fontweight="bold", family="monospace")
        ax.text(x0 + 0.22, 0.80, sub, color=TEXT, fontsize=9.8)

    out_jpg = ASSETS_DIR / "header.jpg"
    fig.savefig(out_jpg, dpi=100, facecolor=BG, pil_kwargs={"quality": 94})
    plt.close(fig)
    return out_jpg


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    png = make_benchmark_png(data)
    jpg = make_header_jpg(data)
    print(f"Generated {png} ({png.stat().st_size:,} B) and {jpg} ({jpg.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
