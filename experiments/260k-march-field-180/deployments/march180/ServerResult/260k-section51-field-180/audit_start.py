"""Independently reconcile the first completed field epoch with raw GPU telemetry."""
import csv
import json
import math
from pathlib import Path

from environment import ACTIONS, BUDGET, CFG, ENERGY, EPOCHS, EPS, POLICIES, ROOT, START_S, phase_after

def check(folder):
    run=json.loads((folder/"run.json").read_text())
    status=json.loads((folder/"status.json").read_text())
    with (folder/"epochs.jsonl").open() as f:
        first=f.readline()
    if not first:
        return dict(gpu=run["gpu"],phase=status["phase"],pending=True)
    row=json.loads(first)
    baseline=json.loads((folder/"task_001/initial.json").read_text())
    n=row["train_sequences"]
    assert n==3541812 and row["train_target_tokens"]==n*512
    assert row["batch"] in ACTIONS and row["optimizer_steps"]==math.ceil(n/row["batch"])
    assert row["J_next"]==min(row["J"],row["train_loss"]/(baseline["train_probe_loss"]+EPS))
    assert row["phase_next"]==phase_after(row["phase"],row["J"],row["J_next"],CFG)
    assert 0<=row["green_paid_cny"]<=BUDGET if run["gpu"] in (2,3) else True
    with (folder/"power.csv").open() as f:
        samples=csv.DictReader(f)
        origin=next(samples)
        totals={k:0. for k in row["cumulative"]}
        count=0
        for sample in samples:
            for k in totals:
                totals[k]+=float(sample[k])
            count+=1
            if abs(float(sample["calendar_s"])-row["epoch_end_s"])<1e-6:
                break
        else:
            raise ValueError("Missing end-of-epoch telemetry boundary")
    for key,val in totals.items():
        assert math.isclose(val,row["cumulative"][key],rel_tol=1e-9,abs_tol=1e-9),(key,val,row["cumulative"][key])
    measured_s=float(sample["monotonic_s"])-float(origin["monotonic_s"])
    assert abs(measured_s-row["seconds"])<1e-6
    assert abs(START_S+measured_s-row["epoch_end_s"])<1e-6
    if sample["nvml_energy_mj"] and origin["nvml_energy_mj"]:
        counter_j=(float(sample["nvml_energy_mj"])-float(origin["nvml_energy_mj"]))/1000
        assert abs(counter_j-row["demand_j"])<1e-5
    residual_kg=(row["demand_j"]/3.6e6-row["green_kwh"])*ENERGY.value("carbon.market_residual")
    assert abs(residual_kg-row["carbon_kg"])<1e-10
    return dict(gpu=run["gpu"],uuid=run["uuid"],pid=run["pid"],policy=run["policy"],
                first_init=baseline["initial_weights_sha256"],first_order=row["order_sha256"],
                batch=row["batch"],train_loss=row["train_loss"],validation_loss=row["validation_loss"],
                wall_s=measured_s,train_s=row["train_seconds"],demand_j=row["demand_j"],
                carbon_kg=row["carbon_kg"],cost_cny=row["cost_cny"],samples=count,
                current_task=status.get("task"),current_epoch=status.get("epoch"),current_batch=status.get("batch"))
if __name__=="__main__":
    rows=[check(ROOT/"results"/f"gpu{g}") for g in range(len(POLICIES))]
    finished=[r for r in rows if "first_init" in r]
    assert len({r["first_init"] for r in finished})<=1 and len({r["first_order"] for r in finished})<=1
    result=dict(task=1,epoch=1,verified_gpus=len(finished),workers=rows)
    print(json.dumps(result,indent=2))
