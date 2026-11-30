"""Print paired winter field results as CSV from the two audited comparisons."""
import argparse
import csv
import json
import sys
from pathlib import Path


def write_table(dr_path, paired_path, output):
    dr = json.loads(dr_path.read_text())
    paired = json.loads(paired_path.read_text())
    if set(dr) != set(paired):
        raise ValueError("The two comparisons cover different dates")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["date", "policy", "load_source", "tasks", "gpu", "carbon_kg", "cost_cny"])
    for day in sorted(dr):
        baselines = dr[day]["baselines"]
        market = paired[day]["Market"]
        if market != baselines["Market"]:
            raise ValueError(f"Market records differ for {day}")
        for policy in ("Grid (matched load)", "Market", "Market+DR (PV)", "Market+DR (firm)", "LYA"):
            run = paired[day]["LYA"] if policy == "LYA" else baselines[policy]
            trace = market if policy == "Grid (matched load)" else run
            source = "Market trace, grid-only settlement" if policy == "Grid (matched load)" else "Independent GPU run"
            writer.writerow([day, policy, source, trace["completed_tasks"], trace["gpu"],
                             run["carbon_kg"], run["cost_cny"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dr_comparison", type=Path)
    parser.add_argument("market_lya_comparison", type=Path)
    args = parser.parse_args()
    write_table(args.dr_comparison, args.market_lya_comparison, sys.stdout)
