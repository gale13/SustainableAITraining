"""Compare the two completed winter Market runs with their same-date LYA runs."""
import argparse
import csv
import json
import math
import os
import time
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def close(a, b):
    if not math.isclose(a, b, abs_tol=2e-7, rel_tol=1e-9):
        raise ValueError(f"Meter totals differ: {a} versus {b}")


def audited_run(folder, policy, gpu, date):
    status = read(folder / "status.json")
    run = read(folder / "run.json")
    origin = date + "T07:00:00+08:00"
    assert status["phase"] == "complete" and status["gpu"] == run["gpu"] == gpu
    assert status["policy"] == run["policy"] == policy
    assert status["calendar_origin"] == run["calendar_origin"] == origin
    assert run["tasks"] == status["tasks"] == 30 and run["epochs"] == status["epochs"] == 120
    assert not list(folder.glob("overlap*.json"))
    with (folder / "epochs.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    assert [(r["task"], r["epoch"]) for r in rows] == [
        (t, e) for t in range(1, 31) for e in range(1, 5)]
    totals = status["totals"]
    matched = []
    for task in range(1, 31):
        directory = folder / f"task_{task:03d}"
        initial = read(directory / "initial.json")
        complete = read(directory / "complete.json")
        assert complete["task"] == initial["task"] == task
        assert complete["seed"] == initial["seed"] == 1336 + task
        for r in rows[(task-1)*4:task*4]:
            assert r["seed"] == initial["seed"] and r["initial_weights_sha256"] == initial["initial_weights_sha256"]
            matched.append((r["seed"], r["initial_weights_sha256"], r["order_sha256"]))
            assert r["train_sequences"] == 3541812 and r["optimizer_steps"] == math.ceil(r["train_sequences"]/r["batch"])
            assert math.isfinite(r["train_loss"]) and math.isfinite(r["validation_loss"])
            energy = r["demand_j"] / 3.6e6
            if policy == "Market":
                assert r["batch"] == 128 and r["fraction"] == 0.30
                close(r["green_kwh"], 0.30 * energy)
                close(r["green_paid_cny"], r["green_kwh"] * 0.60056875)
            close(r["carbon_kg"], 0.6096 * (energy - r["green_kwh"]))
    close(sum(r["seconds"]*r["J_next"] for r in rows)/totals["seconds"], status["DWAE"])
    elapsed = totals["seconds"]
    assert status["within_deadline"] == (elapsed <= 86400)
    assert status["within_DWAE"] == (status["DWAE"] <= .24)
    metered = dict.fromkeys(totals, 0.0)
    methods = Counter()
    with (folder / "power.csv").open() as f:
        samples = csv.DictReader(f)
        first = next(samples)
        for sample in samples:
            for key in totals:
                metered[key] += float(sample[key])
            methods[sample["energy_method"]] += 1
            if abs(float(sample["calendar_s"]) - rows[-1]["epoch_end_s"]) < 1e-5:
                break
        else:
            raise ValueError("Missing final telemetry boundary")
    for key, total in totals.items():
        close(sum(r[key] for r in rows), total)
        close(metered[key], total)
        close(rows[-1]["cumulative"][key], total)
    if set(methods) == {"counter"}:
        close((int(sample["nvml_energy_mj"]) - int(first["nvml_energy_mj"]))/1000, totals["demand_j"])
    close(float(sample["monotonic_s"]) - float(first["monotonic_s"]), elapsed)
    summary = dict(gpu=gpu, gpu_uuid=run["uuid"], hours=elapsed/3600, demand_kwh=totals["demand_j"]/3.6e6,
                   matched_green_kwh=totals["green_kwh"], cost_cny=totals["cost_cny"], carbon_kg=totals["carbon_kg"],
                   DWAE=status["DWAE"], within_DWAE=status["within_DWAE"], within_deadline=status["within_deadline"],
                   energy_intervals=dict(methods), completed_tasks=30, completed_epochs=len(rows),
                   task_cumulative_carbon_kg=[0.0] + [r["cumulative"]["carbon_kg"] for r in rows if r["epoch"] == 4])
    return summary, matched


def compare(market_results, lya_results):
    output = {}
    for gpu, lya_gpu, date in [(0, 5, "2026-01-01"), (1, 6, "2026-02-13")]:
        market, m_hashes = audited_run(market_results / f"gpu{gpu}", "Market", gpu, date)
        lya, l_hashes = audited_run(lya_results / f"gpu{lya_gpu}", "LYA", lya_gpu, date)
        assert m_hashes == l_hashes, f"Workload pairing mismatch on {date}"
        saving = market["carbon_kg"] - lya["carbon_kg"]
        output[date] = dict(Market=market, LYA=lya, carbon_saved_kg=saving,
                            reduction_pct=100*saving/market["carbon_kg"],
                            seeds_initial_weights_and_epoch_orders_match=True)
    return output


def wait_for_workers(root, expected=None):
    jobs = read(root / "jobs.json")["jobs"]
    if expected is None:
        expected = {(0, "Market"), (1, "Market")}
    assert {(job["gpu"], job["policy"]) for job in jobs} == expected
    while True:
        finished = 0
        for job in jobs:
            path = root / f"gpu{job['gpu']}" / "status.json"
            state = read(path) if path.exists() else {}
            if state.get("phase") == "complete":
                finished += 1
            elif state.get("phase") == "failed":
                raise RuntimeError(str(state))
            else:
                os.kill(job["pid"], 0)
        if finished == len(jobs):
            return
        time.sleep(60)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("market_results", type=Path)
    p.add_argument("lya_results", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--wait", action="store_true", help="Wait for the two launched workers before auditing")
    args = p.parse_args()
    if args.wait:
        wait_for_workers(args.market_results)
    report = json.dumps(compare(args.market_results, args.lya_results), indent=2, allow_nan=False) + "\n"
    if args.output:
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(report)
        tmp.replace(args.output)
    print(report, end="")
