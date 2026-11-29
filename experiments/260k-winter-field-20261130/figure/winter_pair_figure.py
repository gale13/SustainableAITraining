"""Render the matched winter days and 07:00, 30-task GPU field comparison."""
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "s51-hour-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from days import CAP, SCALE, ROOT, capped_hours, day_data

DATES = ("2026-01-01", "2026-02-13")
LABELS = ("January 1", "February 13")
DATE_COLORS = ("#586875", "#216970")
COVER_FILL = "#adc9bf"
TASKS, START_HOUR = 30, 7
OUTPUT = ROOT / "winter_pair_colocation"


def task_results():
    path = ROOT.parent / "analysis/winter30_market_comparison.json"
    report = json.loads(path.read_text())
    records = []
    for date in DATES:
        pair = report[date]
        assert pair["seeds_initial_weights_and_epoch_orders_match"]
        for policy in ("Market", "LYA"):
            run = pair[policy]
            assert (run["completed_tasks"], run["completed_epochs"]) == (TASKS, 4*TASKS)
            curve = np.asarray(run["task_cumulative_carbon_kg"])
            assert len(curve) == TASKS + 1 and curve[0] == 0 and np.all(np.diff(curve) >= -1e-10)
            np.testing.assert_allclose(curve[-1], run["carbon_kg"], atol=1e-10, rtol=0)
            for n, carbon in enumerate(curve):
                records.append((date, policy, run["gpu"], n, carbon))
        gain = 100 * (1 - pair["LYA"]["carbon_kg"]/pair["Market"]["carbon_kg"])
        np.testing.assert_allclose(gain, pair["reduction_pct"])
    return pd.DataFrame(records, columns=["date", "policy", "gpu", "completed_tasks", "cumulative_kg"])


def solar_panel(ax, date, index, selected):
    pv, t, raw_w, *_ = day_data(date)
    watts = raw_w * SCALE
    energy = pv.energy(0, 86400) * SCALE / 3.6e6
    coverage = capped_hours(t, watts)
    np.testing.assert_allclose([energy, coverage], selected.loc[date, ["energy_kWh","matched_reference_hours"]].to_numpy(float))
    # Add exact cap crossings so the shaded polygon matches the coverage integral.
    jumps = np.flatnonzero((watts[1:] - CAP) * (watts[:-1] - CAP) < 0)
    crossing_t = t[jumps] + (CAP-watts[jumps]) * np.diff(t)[jumps] / np.diff(watts)[jumps]
    knots = np.sort(np.r_[t, crossing_t])
    clipped = np.minimum(CAP, np.interp(knots, t, watts))
    ax.fill_between(knots/3600, 0., clipped/1000, color=COVER_FILL, linewidth=0)
    ax.axhline(CAP/1000, color="#53675f", ls=(0,(3,2)), lw=.7)
    display = pv.sample(step_s=5)
    ax.plot(display.second_of_day/3600, display.pv_power_w*SCALE/1000, color=DATE_COLORS[index], lw=.8)
    ax.set(xlim=(0,24), ylim=(0,5.65), xticks=[0,6,12,18,24], yticks=[0,2,4],
           ylabel="PV power (kW)")
    ax.set_title(f"({'ab'[index]})  {LABELS[index]}", loc="left", fontsize=10.5, pad=5)
    ax.text(.99, .98, f"{energy:.3f} kWh generated\n{coverage:.2f} h of coverage",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, linespacing=1.25)
    if index == 0:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Local time (h)")
        ax.text(.35, CAP/1000+.13, "0.55 kW", fontsize=8, color="#44564d")


def main():
    stats = task_results()
    selected = pd.read_csv(ROOT / "matched_day_examples.csv").query("start_hour == @START_HOUR").set_index("date")
    stats.to_csv(ROOT / "winter_pair_task_emissions.csv", index=False)
    plt.rcParams.update({
        "font.family": ["Times New Roman", "STIXGeneral", "Arial"],
        "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9.5, "axes.linewidth": .7, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.major.width": .7, "ytick.major.width": .7,
        "xtick.major.size": 3, "ytick.major.size": 3, "pdf.fonttype": 42,
        "svg.fonttype": "none", "axes.unicode_minus": False, "path.simplify": False,
    })
    fig = plt.figure(figsize=(7.2, 3.2))
    grid = fig.add_gridspec(2, 2, width_ratios=(1,1.16), left=.077, right=.901,
                            top=.905, bottom=.15, wspace=.34, hspace=.50)
    for i, date in enumerate(DATES):
        solar_panel(fig.add_subplot(grid[i, 0]), date, i, selected)
    ax = fig.add_subplot(grid[:,1])
    ax.set_title("(c)  Emissions from GPU training", loc="left", fontsize=10.5, pad=5)
    ax.set(xlim=(0,30.8), ylim=(0,1.68), xticks=np.arange(0,31,5), yticks=[0,.4,.8,1.2,1.6],
           xlabel="Completed tasks (07:00 start)", ylabel=r"Cumulative emissions (kg CO$_2$)")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(axis="y", color="#e4e7e6", lw=.5, zorder=0)
    ax.set_axisbelow(True)
    handles = []
    for policy in ("Market", "LYA"):
        for i, date in enumerate(DATES):
            daily = stats[stats.date.eq(date)]
            result = daily[daily.policy.eq(policy)]
            market = daily[daily.policy.eq("Market")].cumulative_kg.iloc[-1]
            color = DATE_COLORS[i]
            marker = ("s", "o")[i]
            is_market = policy == "Market"
            marker_face = "white" if is_market else color
            # Stagger the open markers so both nearly coincident Market runs are visible.
            mark_at = [4+i*2, 12+i*2, 20+i*2, 28+i*2] if is_market else [10, 20, TASKS]
            style = (0, (4, 2)) if is_market else "-"
            line, = ax.plot(result.completed_tasks, result.cumulative_kg, color=color,
                            lw=1.05 if is_market else 1.35, linestyle=style, marker=marker,
                            markevery=mark_at, markersize=3, markerfacecolor=marker_face,
                            markeredgewidth=.7, label=f"{policy}, {LABELS[i]}")
            handles.append(line)
            if not is_market:
                end = result.cumulative_kg.iloc[-1]
                gain = 100*(1 - end/market)
                ax.annotate(f"{gain:.2f}% lower", xy=(TASKS, end), xytext=(4, 0),
                            textcoords="offset points", color=color, ha="left", va="center",
                            fontsize=8.2, clip_on=False)
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8.3,
              handlelength=2.2, borderaxespad=.22, labelspacing=.28)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    fig.savefig(OUTPUT.with_suffix(".svg"))
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=600)
    plt.close(fig)

if __name__ == "__main__":
    main()
