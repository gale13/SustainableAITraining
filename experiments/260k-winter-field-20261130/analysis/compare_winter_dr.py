"""Rank the winter baselines after both DR runs per date finish on hardware."""
import argparse
import json
from pathlib import Path

from compare_winter_market import audited_run, read, wait_for_workers

POLICIES = {0: "Market+DR (PV)", 1: "Market+DR (PV)", 2: "Market+DR (firm)", 3: "Market+DR (firm)"}
DATES = ("2026-01-01", "2026-02-13")


def compare(dr_results, market_results):
    configs = Path(__file__).resolve().parents[1] / "deployments/market-dr/ServerResult"
    budget = read(configs / "260k-section51-hourly-market-dr-dual/protocol.json")["green_budget_cny"]
    ppa = read(configs / "260k-section51-ppa-scan/protocol.json")["PPA"]
    share = ppa["share"]
    output = {}
    for index, date in enumerate(DATES):
        market, pairing = audited_run(market_results / f"gpu{index}", "Market", index, date)
        # Grid uses exactly the same B128 load. Undo the fixed PPA share at every interval.
        grid = dict(carbon_kg=market["demand_kwh"] * 0.6096,
                    cost_cny=(market["cost_cny"] - market["matched_green_kwh"] * ppa["delivered_flat_CNY_per_kWh"]) / (1-share),
                    within_DWAE=market["within_DWAE"], within_deadline=market["within_deadline"],
                    source="Grid settlement on the Market hardware trace")
        baselines = {"Market": market, "Grid (matched load)": grid}
        for gpu in (index, index+2):
            name = POLICIES[gpu]
            folder = dr_results / f"gpu{gpu}"
            run, dr_pairing = audited_run(folder, name, gpu, date)
            assert pairing == dr_pairing, (date, name, "training histories not paired")
            with (folder / "epochs.jsonl").open() as f:
                rows = [json.loads(line) for line in f]
            assert all(0 <= r["fraction"] <= 1 + 1e-12 and r["batch"] in (32,64,128,256,512) for r in rows)
            if name == "Market+DR (PV)":
                assert all(r["observation_s"] <= r["decision_s"] for r in rows)
            else:
                assert all(r["observation_s"] is None and r["observed_w"] == 9297 for r in rows)
            assert all(r["green_paid_cny"] >= -1e-12 for r in rows)
            run["green_paid_cny"] = rows[-1]["cumulative"]["green_paid_cny"]
            run["green_budget_cny"] = budget
            run["within_budget"] = max(r["cumulative"]["green_paid_cny"] for r in rows) <= budget+1e-9
            baselines[name] = run
        eligible = [name for name, r in baselines.items()
                    if r["within_DWAE"] and r["within_deadline"] and r.get("within_budget",True)]
        ranks = {}
        for metric in ("carbon_kg", "cost_cny"):
            order = sorted(baselines, key=lambda name: baselines[name][metric])
            ranks[metric] = dict(all=order, feasible=[name for name in order if name in eligible],
                                 market_strictly_lowest=all(market[metric] < r[metric] - 1e-10
                                                           for name,r in baselines.items() if name != "Market"),
                                 difference_from_market={name:r[metric]-market[metric] for name,r in baselines.items()})
        output[date] = dict(baselines=baselines, ranking=ranks, seeds_initial_weights_and_orders_match=True)
    return output


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dr_results", type=Path)
    parser.add_argument("market_results", type=Path)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    dr=args.dr_results.resolve()
    if args.wait:
        wait_for_workers(dr, set(POLICIES.items()))
    result=compare(dr, args.market_results.resolve())
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(args.output)
    for day, report in result.items():
        print(day,report["ranking"])
