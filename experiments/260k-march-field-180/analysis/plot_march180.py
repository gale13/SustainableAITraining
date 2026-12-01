"""Make the paired cost and carbon panels from audited hardware measurements."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LABELS = ["Grid", "Market", "Market+DR (PV)", "Market+DR (firm)", "Co-location (LYA)"]
COLORS = [".86", ".75", ".62", ".46", "#456a7b"]


def main():
    report = json.loads((ROOT/"march180_field_audit.json").read_text())
    runs = report["runs"]
    assert [row["policy"] for row in runs] == [*LABELS[:4], "LYA"]
    assert all(row["tasks"] == 180 and row["epochs"] == 720 for row in runs)
    with (ROOT/"march180_field_totals.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy","gpu","tasks","epochs","hours","gpu_demand_kWh",
                         "matched_green_kWh","cost_CNY","market_based_kg_CO2","DWAE",
                         "physical_finish_beijing","replay_finish_beijing"])
        for r in runs:
            writer.writerow([r["policy"],r["gpu"],r["tasks"],r["epochs"],r["seconds"]/3600,
                             r["demand_j"]/3600000,r["green_kwh"],r["cost_cny"],r["carbon_kg"],
                             r["DWAE"],r["finish_beijing"],r["replay_finish"]])
    plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","STIXGeneral","DejaVu Serif"],
                         "font.size":10,"mathtext.fontset":"stix","pdf.fonttype":42,
                         "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.65})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.65), sharey=True)
    fig.subplots_adjust(left=.169, right=.989, top=.873, bottom=.215, wspace=.12)
    panels = [
        ("cost_cny","(a) Electricity cost","CNY per 180 tasks", [0,5,10,15]),
        ("carbon_kg","(b) Market-based emissions", r"kg CO$_2$ per 180 tasks",[0,3,6,9,12]),
    ]
    for ax,(key,title,unit,ticks) in zip(axes,panels):
        values = [r[key] for r in runs]
        ax.barh(range(5),values,color=COLORS,height=.62,zorder=2)
        ax.set_xlim(0,max(values)*1.22)
        ax.set_xticks(ticks)
        ax.set_xlabel(unit)
        ax.set_title(title,loc="left",fontsize=11,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=".89",lw=.55)
        ax.tick_params(length=3,width=.65)
        for i,v in enumerate(values):
            ax.text(v+max(values)*.017,i,f"{v:.3f}",va="center",fontsize=9)
    axes[0].set_yticks(range(5),LABELS)
    axes[0].set_ylim(4.55,-.55)
    axes[1].tick_params(axis="y",left=False,labelleft=False)
    for ext in ("pdf","png"):
        fig.savefig(ROOT/f"march180_field_bars.{ext}",dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
