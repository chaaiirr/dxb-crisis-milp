"""
generate_poster_graphs.py
=========================
Generates all graphs used in the runway slot optimisation poster.
Place this file in the main project folder (same level as FinalOptimised/).

Output: a folder called  PosterGraphs/  containing individual .png files,
        one per chart, ready to drop into a poster or presentation.

Usage:
    python generate_poster_graphs.py

Requirements:
    pip install matplotlib pandas numpy
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

# ── Config ────────────────────────────────────────────────────────────────────
FINALOPT_DIR = os.path.join(os.path.dirname(__file__), "FinalOptimised")
OUT_DIR      = os.path.join(os.path.dirname(__file__), "PosterGraphs")
os.makedirs(OUT_DIR, exist_ok=True)

DPI   = 200
STYLE = "seaborn-v0_8-whitegrid"

C_AUH  = "#185FA5"
C_DWC  = "#0F6E56"
C_DXB  = "#A32D2D"
C_GOLD = "#BA7517"
C_GREY = "#888780"

# ── Load data ─────────────────────────────────────────────────────────────────
def load_combined() -> pd.DataFrame:
    """Load and concatenate all CombinedDay*.csv files."""
    paths = sorted(glob.glob(os.path.join(FINALOPT_DIR, "Combined*.csv")))
    if not paths:
        raise FileNotFoundError(
            f"No CombinedDay*.csv files found in {FINALOPT_DIR}.\n"
            "Make sure you run this script from the project root."
        )
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    # CRASHED rows carry the string "CRASHED" in AssignedSlot — coerce to NaN
    # so Hour is NaN for those rows (excluded from time-of-day charts).
    df["Hour"] = (
        pd.to_numeric(df["AssignedSlot"], errors="coerce")
        .sub(1).mul(5).floordiv(60)
    )
    return df


# ── Shared helpers ────────────────────────────────────────────────────────────
def apply_style(ax, title="", xlabel="", ylabel="", ygrid=True, xgrid=False):
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8, color="#1a1a1a")
    ax.set_xlabel(xlabel, fontsize=9, color=C_GREY)
    ax.set_ylabel(ylabel, fontsize=9, color=C_GREY)
    ax.tick_params(colors=C_GREY, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    if ygrid:
        ax.yaxis.grid(True, color="#eeeeee", linewidth=0.7, zorder=0)
    if xgrid:
        ax.xaxis.grid(True, color="#eeeeee", linewidth=0.7, zorder=0)
    ax.set_facecolor("#fafafa")


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {name}")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 1 — Stacked bar: flights per airport per day
# ═══════════════════════════════════════════════════════════════════════════════
def chart_flights_per_airport(df):
    days    = sorted(df["Day"].unique())
    auh     = [len(df[(df.Day==d) & (df.AssignedAirport=="AUH")])     for d in days]
    dwc     = [len(df[(df.Day==d) & (df.AssignedAirport=="DWC")])     for d in days]
    dxb     = [len(df[(df.Day==d) & (df.AssignedAirport=="DXB")])     for d in days]
    crashed = [len(df[(df.Day==d) & (df.AssignedAirport=="CRASHED")]) for d in days]
    x = np.arange(len(days))

    fig, ax = plt.subplots(figsize=(7, 4))
    w   = 0.55
    bot = np.zeros(len(days))
    ax.bar(x, auh,     w, bottom=bot, label="AUH — Abu Dhabi",  color=C_AUH,  zorder=3); bot += auh
    ax.bar(x, dwc,     w, bottom=bot, label="DWC — Al Maktoum", color=C_DWC,  zorder=3); bot += dwc
    ax.bar(x, dxb,     w, bottom=bot, label="DXB — Dubai",      color=C_DXB,  zorder=3); bot += dxb
    ax.bar(x, crashed, w, bottom=bot, label="Crashed",          color=C_GOLD, zorder=3); bot += crashed

    for i, d in enumerate(days):
        if dxb[i] == 0:
            ax.text(i, bot[i] + 8, "SHUTDOWN", ha="center", va="bottom",
                    fontsize=7, color=C_DXB, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Day {d}" for d in days])
    ax.set_ylim(0, max(bot) * 1.15 if len(bot) else 100)
    ax.legend(loc="lower right", fontsize=8, framealpha=0)
    apply_style(ax, title="Flight volume by airport per day", ylabel="Flights handled")
    fig.tight_layout()
    save(fig, "01_flights_per_airport.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 2 — Total displacement cost by day
# ═══════════════════════════════════════════════════════════════════════════════
def chart_cost_by_day(df):
    cost  = df.groupby("Day")["Cost"].sum().reset_index()
    days  = cost["Day"].tolist()
    vals  = cost["Cost"].tolist()
    x     = np.arange(len(days))
    colors = [C_DXB if v == max(vals) else C_AUH for v in vals]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x, vals, 0.55, color=colors, zorder=3)

    peak_i   = vals.index(max(vals))
    peak_day = days[peak_i]
    dxb_on_peak     = len(df[(df.Day == peak_day) & (df.AssignedAirport == "DXB")])
    crashed_on_peak = len(df[(df.Day == peak_day) & (df.AssignedAirport == "CRASHED")])
    if crashed_on_peak > 0:
        note = f"Day {peak_day}: {crashed_on_peak} crash(es)\n→ dominant cost"
    elif dxb_on_peak == 0:
        note = f"Day {peak_day}: DXB shutdown\n→ max diversion"
    else:
        note = f"Day {peak_day}: partial DXB\nreopening → cascading\nreoptimisation"

    # Offset annotation left when peak is in the right half to avoid going out of bounds
    x_off = x[peak_i] - 1.5 if peak_i >= len(days) // 2 else x[peak_i] + 1.1
    ax.annotate(
        note,
        xy=(x[peak_i], vals[peak_i]),
        xytext=(x_off, vals[peak_i] * 0.82),
        fontsize=7.5, color=C_DXB,
        arrowprops=dict(arrowstyle="->", color=C_DXB, lw=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"Day {d}" for d in days])
    apply_style(ax, title="Total displacement cost by day", ylabel="Displacement cost (a.u.)")
    fig.tight_layout()
    save(fig, "02_cost_by_day.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 3 — Displacement distribution (log y)
# ═══════════════════════════════════════════════════════════════════════════════
def chart_displacement_distribution(df):
    # Coerce to numeric — CRASHED rows carry the string "CRASHED", which becomes NaN
    disp   = pd.to_numeric(df["Displacement"], errors="coerce").dropna().astype(int)
    counts = disp.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values, color=C_AUH, zorder=3, width=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("Displacement (slots)", fontsize=9, color=C_GREY)
    ax.set_ylabel("Number of flights (log scale)", fontsize=9, color=C_GREY)

    zero_n = int(counts.get(0, 0))
    pct    = 100 * zero_n / len(disp)
    ax.text(0, zero_n * 1.5, f"{zero_n:,}\n({pct:.1f}%)", ha="center", va="bottom",
            fontsize=8, color=C_AUH, fontweight="bold")

    apply_style(ax, title="Displacement distribution — all flights")
    fig.tight_layout()
    save(fig, "03_displacement_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 4 — Fuel at landing histogram
# ═══════════════════════════════════════════════════════════════════════════════
def chart_fuel_histogram(df):
    # CRASHED rows carry the string "CRASHED" — to_numeric coerces these to NaN
    fuel = pd.to_numeric(df["FuelRemainingAtLandingMin"], errors="coerce").dropna()

    fig, ax = plt.subplots(figsize=(7, 4))
    n, bins, patches = ax.hist(fuel, bins=40, color=C_AUH, zorder=3,
                                edgecolor="white", linewidth=0.4)

    for patch, left in zip(patches, bins[:-1]):
        if left < 30:
            patch.set_facecolor(C_DXB)

    ax.axvline(30, color=C_DXB, linewidth=1.4, linestyle="--", zorder=4)
    ax.text(30.5, ax.get_ylim()[1] * 0.92, "30 min\nsafety limit",
            fontsize=8, color=C_DXB, va="top")

    apply_style(ax,
                title="Fuel remaining at landing — all flights",
                xlabel="Fuel at landing (min)",
                ylabel="Number of flights")
    fig.tight_layout()
    save(fig, "04_fuel_histogram.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 5 — Hourly slot utilisation (area chart, all airports)
# ═══════════════════════════════════════════════════════════════════════════════
def chart_hourly_utilisation(df):
    # CRASHED rows have NaN Hour — drop so they don't skew the groupby
    clean  = df.dropna(subset=["Hour"]).copy()
    clean["Hour"] = clean["Hour"].astype(int)
    n_days = clean["Day"].nunique()

    hourly = clean.groupby(["Hour", "AssignedAirport"]).size().unstack(fill_value=0)
    hours  = hourly.index.tolist()

    fig, ax = plt.subplots(figsize=(9, 4))
    for airport, color in [("AUH", C_AUH), ("DWC", C_DWC), ("DXB", C_DXB)]:
        if airport in hourly.columns:
            # Normalise by number of days → y-axis = average flights per hour
            vals = (hourly[airport] / n_days).tolist()
            ax.fill_between(hours, vals, alpha=0.18, color=color)
            ax.plot(hours, vals, color=color, linewidth=1.6, label=airport)

    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], fontsize=8)
    ax.legend(fontsize=9, framealpha=0)
    apply_style(ax,
                title="Average flights per hour per day — all airports",
                xlabel="Hour of day",
                ylabel="Avg flights / hour")
    fig.tight_layout()
    save(fig, "05_hourly_utilisation.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 6 — Airport redistribution flow (DXB shutdown)
# ═══════════════════════════════════════════════════════════════════════════════
def chart_redistribution_flow(df):
    """Sankey-style arrow diagram — all counts computed from actual data."""
    rerouted = df[df["OriginalAirport"] == "DXB"]
    to_auh   = int((rerouted["AssignedAirport"] == "AUH").sum())
    to_dwc   = int((rerouted["AssignedAirport"] == "DWC").sum())

    # Shutdown days: days where no flights are assigned to DXB
    dxb_active    = set(df[df["AssignedAirport"] == "DXB"]["Day"].unique())
    all_days      = sorted(df["Day"].unique())
    shutdown_days = [d for d in all_days if d not in dxb_active]
    if shutdown_days:
        d_min, d_max = min(shutdown_days), max(shutdown_days)
        shutdown_label = f"Days {d_min}–{d_max}" if d_min != d_max else f"Day {d_min}"
    else:
        shutdown_label = "None"

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_facecolor("white")

    def node(cx, cy, code, label, color, n):
        ax.add_patch(plt.Circle((cx, cy), 0.62, color=color, alpha=0.13, zorder=4))
        ax.add_patch(plt.Circle((cx, cy), 0.62, color=color, fill=False, lw=2, zorder=5))
        ax.text(cx, cy + 0.12, code, ha="center", va="center",
                fontsize=18, fontweight="bold", color=color, zorder=6)
        ax.text(cx, cy - 0.32, label, ha="center", va="center",
                fontsize=7.5, color=C_GREY, zorder=6)
        ax.text(cx, cy - 0.68, f"{n:,} flights\nredirected", ha="center", va="center",
                fontsize=8, fontweight="bold", color=color, zorder=6)

    ax.add_patch(plt.Circle((2.0, 2.5), 0.62, color=C_DXB, alpha=0.13, zorder=4))
    ax.add_patch(plt.Circle((2.0, 2.5), 0.62, color=C_DXB, fill=False,
                             lw=2, zorder=5, linestyle="--"))
    ax.text(2.0, 2.62, "DXB", ha="center", va="center",
            fontsize=18, fontweight="bold", color=C_DXB, zorder=6)
    ax.text(2.0, 2.18, "Dubai International", ha="center", va="center",
            fontsize=7.5, color=C_GREY, zorder=6)
    ax.text(2.0, 1.62, f"SHUTDOWN\n{shutdown_label}", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color=C_DXB, zorder=6)

    node(6.8, 3.6, "AUH", "Abu Dhabi International", C_AUH, to_auh)
    node(6.8, 1.4, "DWC", "Al Maktoum International", C_DWC, to_dwc)

    ax.annotate("", xy=(6.1, 3.3), xytext=(2.65, 2.75),
                arrowprops=dict(arrowstyle="->", color=C_AUH, lw=2.2,
                                connectionstyle="arc3,rad=-0.18"))
    ax.text(4.3, 3.35, f"{to_auh:,} flights", ha="center", fontsize=9,
            color=C_AUH, fontweight="bold")

    ax.annotate("", xy=(6.1, 1.7), xytext=(2.65, 2.25),
                arrowprops=dict(arrowstyle="->", color=C_DWC, lw=2.2,
                                connectionstyle="arc3,rad=0.18"))
    ax.text(4.3, 1.65, f"{to_dwc:,} flights", ha="center", fontsize=9,
            color=C_DWC, fontweight="bold")

    reopening_days = [d for d in all_days if d not in shutdown_days and d != min(all_days)]
    if reopening_days:
        d_min_r, d_max_r = min(reopening_days), max(reopening_days)
        reopen_label = f"DXB\npartial\nreopening\nDay {d_min_r}→{d_max_r}"
    else:
        reopen_label = "DXB\nfull\noperation"

    ax.text(9.3, 2.5, reopen_label, ha="center", va="center",
            fontsize=9, fontweight="bold", color=C_DXB,
            bbox=dict(boxstyle="round,pad=0.4", ec=C_DXB, fc="none", lw=1.4))
    ax.annotate("", xy=(7.45, 2.5), xytext=(8.7, 2.5),
                arrowprops=dict(arrowstyle="->", color=C_DXB, lw=1.5))

    ax.set_title(f"Flight redistribution during DXB shutdown ({shutdown_label})",
                 fontsize=11, fontweight="bold", color="#1a1a1a", pad=10)
    fig.tight_layout()
    save(fig, "06_redistribution_flow.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 7 — Cost by flight type and priority (grouped bar)
# ═══════════════════════════════════════════════════════════════════════════════
def chart_cost_by_type(df):
    # Exclude CRASHED rows — their crash-penalty costs (~1e6×) would dominate the mean
    clean = df[df["Status"] != "CRASHED"].copy()
    grp   = clean.groupby(["Type", "Priority"])["Cost"].mean().unstack(fill_value=0)
    types = ["Ultra", "Long", "Medium", "Short"]
    grp   = grp.reindex(types)

    x          = np.arange(len(types))
    w          = 0.35
    priorities = grp.columns.tolist()
    pal        = [C_AUH, C_GOLD]

    fig, ax = plt.subplots(figsize=(7, 4))
    for k, (col, color) in enumerate(zip(priorities, pal)):
        offset = (k - 0.5) * w
        ax.bar(x + offset, grp[col], w, label=col, color=color, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(types)
    ax.legend(fontsize=9, framealpha=0)
    apply_style(ax,
                title="Mean displacement cost by flight type and priority\n(crashed flights excluded)",
                ylabel="Mean cost (a.u.)")
    fig.tight_layout()
    save(fig, "07_cost_by_type.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 8 — Fuel safety scatter: fuel at landing vs displacement (Day 4 only)
# ═══════════════════════════════════════════════════════════════════════════════
def chart_fuel_vs_displacement(df):
    d4 = df[(df["Day"] == 4) & (df["Status"] != "CRASHED")].copy()
    d4["FuelRemainingAtLandingMin"] = pd.to_numeric(d4["FuelRemainingAtLandingMin"], errors="coerce")
    d4["Displacement"]              = pd.to_numeric(d4["Displacement"],              errors="coerce")
    d4 = d4.dropna(subset=["FuelRemainingAtLandingMin", "Displacement"])

    ok  = d4[d4["FuelRemainingAtLandingMin"] >= 30]
    vio = d4[d4["FuelRemainingAtLandingMin"] < 30]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(ok["Displacement"],  ok["FuelRemainingAtLandingMin"],
               color=C_AUH, alpha=0.45, s=22, label="Safe (≥ 30 min)", zorder=3)
    ax.scatter(vio["Displacement"], vio["FuelRemainingAtLandingMin"],
               color=C_DXB, alpha=0.9,  s=40, marker="X",
               label="Fuel violation (< 30 min)", zorder=4)
    ax.axhline(30, color=C_DXB, linewidth=1.2, linestyle="--", zorder=2)
    ax.text(ax.get_xlim()[1] * 0.98, 30.5, "30 min limit",
            ha="right", fontsize=8, color=C_DXB)

    ax.legend(fontsize=9, framealpha=0)
    apply_style(ax,
                title="Day 4: fuel at landing vs displacement (all flights)",
                xlabel="Displacement (slots)",
                ylabel="Fuel at landing (min)")
    fig.tight_layout()
    save(fig, "08_fuel_vs_displacement_day4.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 9 — Reoptimised vs Unchanged vs Crashed per day
# ═══════════════════════════════════════════════════════════════════════════════
def chart_status_by_day(df):
    pivot = df.groupby(["Day", "Status"]).size().unstack(fill_value=0)
    days  = pivot.index.tolist()
    x     = np.arange(len(days))
    w     = 0.55

    def _col(name):
        return pivot[name].tolist() if name in pivot.columns else [0] * len(days)

    unch    = np.array(_col("UNCHANGED"))
    reopt   = np.array(_col("REOPTIMISED"))
    crashed = np.array(_col("CRASHED"))

    fig, ax = plt.subplots(figsize=(7, 4))
    bot = np.zeros(len(days))
    ax.bar(x, unch,    w, bottom=bot, label="Unchanged",   color=C_AUH,  zorder=3); bot += unch
    ax.bar(x, reopt,   w, bottom=bot, label="Reoptimised", color=C_GOLD, zorder=3); bot += reopt
    ax.bar(x, crashed, w, bottom=bot, label="Crashed",     color=C_DXB,  zorder=3); bot += crashed

    # Percentage label: reoptimised / total (including crashed)
    for i, (r, u, c) in enumerate(zip(reopt, unch, crashed)):
        total = r + u + c
        if total:
            pct = 100 * r / total
            ax.text(i, bot[i] + 6, f"{pct:.0f}%", ha="center", va="bottom",
                    fontsize=8, color=C_GOLD, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Day {d}" for d in days])
    ax.legend(fontsize=9, framealpha=0)
    apply_style(ax, title="Flight status per day", ylabel="Flights")
    fig.tight_layout()
    save(fig, "09_status_by_day.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Chart 10 — Key summary metrics (text card — for poster key-numbers strip)
# ═══════════════════════════════════════════════════════════════════════════════
def chart_summary_card(df):
    total     = len(df)
    disp_num  = pd.to_numeric(df["Displacement"], errors="coerce")
    fuel_num  = pd.to_numeric(df["FuelRemainingAtLandingMin"], errors="coerce")
    displaced = int((disp_num > 0).sum())
    # Exclude crash-penalty costs so the total reflects displacement cost only
    total_cost = df[df["Status"] != "CRASHED"]["Cost"].sum()
    zero_disp  = 100 * (disp_num == 0).sum() / total
    fuel_vio   = int((fuel_num < 30).sum())
    emerg      = df[df["Emergency"] == 1].copy()
    emerg_disp = int((pd.to_numeric(emerg["Displacement"], errors="coerce") > 0).sum())

    metrics = [
        (f"{total:,}",          "total flights\nscheduled"),
        (f"{displaced:,}",      f"flights displaced\n({100*displaced/total:.1f}% of total)"),
        (f"{zero_disp:.1f}%",   "zero-displacement\nrate"),
        (f"{total_cost:,.0f}",  "total displacement\ncost (a.u.)"),
        (f"{fuel_vio}",         "fuel violations\n(< 30 min reserve)"),
        (f"{emerg_disp}",       "emergency flights\ndisplaced"),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 2.8))
    fig.patch.set_facecolor("white")

    for ax, (val, lbl) in zip(axes, metrics):
        ax.set_facecolor("#F4F2EE")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.text(0.5, 0.62, val, ha="center", va="center", transform=ax.transAxes,
                fontsize=20, fontweight="bold", color="#0F0F0F")
        ax.text(0.5, 0.20, lbl, ha="center", va="center", transform=ax.transAxes,
                fontsize=8.5, color=C_GREY, linespacing=1.5)

    fig.suptitle("Key results — all days combined", fontsize=10,
                 color=C_GREY, y=1.01, fontweight="normal")
    fig.tight_layout(pad=0.6)
    save(fig, "10_summary_card.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Loading data from FinalOptimised/...")
    df = load_combined()
    print(f"  {len(df):,} flights loaded across {df['Day'].nunique()} days.\n")

    print("Generating charts:")
    chart_flights_per_airport(df)
    chart_cost_by_day(df)
    chart_displacement_distribution(df)
    chart_fuel_histogram(df)
    chart_hourly_utilisation(df)
    chart_redistribution_flow(df)
    chart_cost_by_type(df)
    chart_fuel_vs_displacement(df)
    chart_status_by_day(df)
    chart_summary_card(df)

    print(f"\nDone. All charts saved to:  {OUT_DIR}/")
    print("Files:")
    for f in sorted(os.listdir(OUT_DIR)):
        print(f"  {f}")
