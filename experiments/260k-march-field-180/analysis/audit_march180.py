"""Verify the first 180-task field trial from its on-server results directory."""
import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

POLICIES = ("Grid", "Market", "Market+DR (PV)", "Market+DR (firm)", "LYA")
ORIGIN = "2026-03-14T08:00:00+08:00"
BUDGET = 3.692215479779034
TZ = timezone(timedelta(hours=8))


def read(path):
    return json.loads(path.read_text())


def close(left, right):
    if not math.isclose(left, right, abs_tol=2e-7, rel_tol=1e-9):
        raise ValueError(f"Ledger mismatch: {left} vs {right}")


def audit(folder, gpu, policy):
    status, run = [read(folder/name) for name in ("status.json", "run.json")]
    assert status["phase"] == "complete" and run["calendar_origin"] == ORIGIN
    assert status["policy"] == run["policy"] == policy and status["gpu"] == run["gpu"] == gpu
    assert status["tasks"] == run["tasks"] == 180 and status["epochs"] == run["epochs"] == 720
    assert (run["seed_first"], run["seed_last"]) == (1337, 1516)
    assert not list(folder.glob("overlap*.json"))
    rows = [json.loads(line) for line in (folder/"epochs.jsonl").read_text().splitlines()]
    assert [(r["task"], r["epoch"]) for r in rows] == [(t,e) for t in range(1,181) for e in range(1,5)]
    pairings = []
    for task in range(1,181):
        task_dir = folder/f"task_{task:03d}"
        initial, done = [read(task_dir/name) for name in ("initial.json","complete.json")]
        assert done["task"] == initial["task"] == task and done["seed"] == initial["seed"] == 1336+task
        for r in rows[4*(task-1):4*task]:
            assert r["seed"] == initial["seed"] and r["initial_weights_sha256"] == initial["initial_weights_sha256"]
            pairings.append((r["seed"],r["initial_weights_sha256"],r["order_sha256"]))
            assert r["train_sequences"] == 3541812 and r["optimizer_steps"] == math.ceil(3541812/r["batch"])
            assert math.isfinite(r["train_loss"]) and math.isfinite(r["validation_loss"])
            kwh = r["demand_j"]/3600000
            close(r["carbon_kg"], (kwh-r["green_kwh"])*0.6096)
            if policy in ("Grid","Market"):
                assert r["batch"]==128
                close(r["green_kwh"], (0 if policy=="Grid" else .30)*kwh)
            if policy.startswith("Market+DR"):
                assert 0 <= r["cumulative"]["green_paid_cny"] <= BUDGET+1e-9
    totals = status["totals"]
    end = rows[-1]["epoch_end_s"]
    metered = dict.fromkeys(totals,0.)
    methods = Counter()
    with (folder/"power.csv").open() as f:
        samples = csv.DictReader(f)
        first = next(samples)
        close(float(first["calendar_s"]), 28800)
        for sample in samples:
            for key in metered:
                metered[key] += float(sample[key])
            methods[sample["energy_method"]] += 1
            if abs(float(sample["calendar_s"])-end)<1e-5:
                break
        else:
            raise ValueError(f"No final meter boundary on GPU {gpu}")
    for key, value in totals.items():
        close(value, metered[key])
        close(value, sum(r[key] for r in rows))
        close(value, rows[-1]["cumulative"][key])
    if set(methods)=={"counter"}:
        close(totals["demand_j"], (int(sample["nvml_energy_mj"])-int(first["nvml_energy_mj"]))/1000)
    close(totals["seconds"],float(sample["monotonic_s"])-float(first["monotonic_s"]))
    close(status["DWAE"],sum(r["seconds"]*r["J_next"] for r in rows)/totals["seconds"])
    assert status["within_deadline"] == (totals["seconds"]<=160*3600)
    assert status["within_DWAE"] == (status["DWAE"]<=.24)
    return dict(gpu=gpu,policy=policy,tasks=180,epochs=720,**totals,DWAE=status["DWAE"],
                within_DWAE=status["within_DWAE"],within_deadline=status["within_deadline"],
                finish_beijing=datetime.fromtimestamp(status["unix"],TZ).isoformat(timespec="seconds"),
                replay_finish=(datetime.fromisoformat(ORIGIN)+timedelta(seconds=totals["seconds"])).isoformat(timespec="seconds"),
                metered_intervals=dict(methods)),pairings


def main(results):
    reference = None
    summaries = []
    for gpu, policy in enumerate(POLICIES):
        row, pairing = audit(results/f"gpu{gpu}",gpu,policy)
        if reference is None:
            reference = pairing
        assert pairing == reference, f"Unpaired seed, initialization or order on GPU {gpu}"
        summaries.append(row)
    print(json.dumps(dict(calendar_origin=ORIGIN,market_dr_budget_cny=BUDGET,
                          same_seed_initial_weights_and_epoch_orders=True,runs=summaries),indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    main(parser.parse_args().results)
