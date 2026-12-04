"""One independent Section 5.1 physical run on a UUID-pinned GPU."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from profiling.common import atomic_json, read_json
from stories260k import train as t
from environment import BUDGET, ACTIONS, CALENDAR_DATE, CFG, QUALITY_TIME_SCALE_S, EPOCHS, EPS, Environment, FIELDS, PAIRED_DATES, PAIRED_POLICY, POLICIES, ROOT, SIGMA, START, START_S, TASKS, phase_after
from meter import FieldMeter

PROFILE = Path("/data/experiments/tinystories-profile-04")
RESULTS = ROOT/"results"
cfg = read_json(t.CODE/"config.json")

def optimizer_for(raw):
    return raw.configure_optimizers(cfg["weight_decay"],cfg["learning_rate"],tuple(cfg["betas"]),"cuda")

def setup_model(policy, train, valid):
    raw = t.fresh_model(cfg["seeds"][0],cfg).cuda()
    model = torch.compile(raw)
    opt = optimizer_for(raw)
    actions = [128] if policy in (0,1) else ACTIONS
    sizes = sorted({size for b in actions for size in (b,len(train)%b)}-{0})
    for size in sizes:
        row=train[:size].long()
        t.loss_forward(model,raw,row[:,:-1].contiguous(),row[:,1:].contiguous()).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        for size in {cfg["eval_batch"],len(valid)%cfg["eval_batch"]}-{0}:
            row=valid[:size].long()
            t.loss_forward(model,raw,row[:,:-1].contiguous(),row[:,1:].contiguous())
    torch.cuda.synchronize()
    return raw,model

def run(gpu, uuid, folder):
    if CALENDAR_DATE and PAIRED_DATES[PAIRED_POLICY].get(gpu) != CALENDAR_DATE:
        raise ValueError("Physical GPU does not match the paired calendar")
    policy = POLICIES.index(PAIRED_POLICY)
    if not CALENDAR_DATE and {0: 2, 1: 3}.get(gpu) != policy:
        raise ValueError("Unexpected March GPU/policy mapping")
    def status(phase, **more):
        atomic_json(folder/"status.json", dict(phase=phase,pid=os.getpid(),gpu=gpu,uuid=uuid,
                    policy=POLICIES[policy],calendar_origin=START.isoformat(),unix=time.time(),**more))
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(cfg["threads"])
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    dev=torch.cuda.get_device_properties(0)
    if torch.cuda.device_count()!=1 or str(dev.uuid).lower().removeprefix("gpu-")!=uuid.lower().removeprefix("gpu-"):
        raise RuntimeError("Physical GPU mismatch")
    sensor=t.ExclusiveSensor(uuid,folder)
    sensor.read()
    status("loading")
    env=Environment(policy,ROOT/"field.so")
    manifest=read_json(PROFILE/"data/manifest.json")
    train=t.packed_on_gpu(PROFILE/"data/train.u16",manifest["train"])
    valid=t.packed_on_gpu(PROFILE/"data/valid.u16",manifest["valid"])
    n=len(train)
    valid_order=torch.arange(len(valid),device="cuda")
    probe_order=torch.as_tensor(np.random.default_rng(cfg["probe_seed"]).choice(
        n,cfg["initial_train_probe_sequences"],replace=False),device="cuda")
    status("warming_up")
    raw,model=setup_model(policy,train,valid)
    expected=read_json(PROFILE/"expected_initializations.json")
    status("ready")
    # Each worker maps its own metering origin to the start of the replay.
    meter=FieldMeter(sensor,env,folder,cfg["telemetry_seconds"])
    atomic_json(folder/"run.json",dict(policy=POLICIES[policy],gpu=gpu,uuid=uuid,pid=os.getpid(),
                torch=str(torch.__version__),origin_monotonic=meter.origin,origin_unix=meter.origin_unix,
                calendar_origin=START.isoformat(),pv_data_end_s=env.calendar_end_s, time_constraint=False,
                multiplier_names=["green_spend","DWAE"], quality_scale_s=QUALITY_TIME_SCALE_S,
                tasks=TASKS,epochs=EPOCHS,gpu_name=dev.name,
                seed_first=cfg["seeds"][0],seed_last=cfg["seeds"][0]+TASKS-1,config=cfg))
    previous=np.zeros(len(FIELDS))
    dwae_sum=0.
    try:
        with (folder/"epochs.jsonl").open("x", buffering=1) as rows:
            for task in range(1,TASKS+1):
                seed=cfg["seeds"][0]+task-1
                target=folder/f"task_{task:03d}"
                target.mkdir()
                meter.mark("initialization",task,0)
                initial=t.fresh_model(seed,cfg)
                initial_hash=t.weights_hash(initial)
                if task<=len(expected) and expected[task-1]["initial_weights_sha256"]!=initial_hash:
                    raise RuntimeError("Paired initialization differs from Profiling 04")
                raw.load_state_dict(initial.state_dict())
                del initial
                opt=optimizer_for(raw)
                probe,pm=t.evaluate(model,raw,train,probe_order,meter,"initial_train_probe",0,cfg["eval_batch"])
                validation,vm=t.evaluate(model,raw,valid,valid_order,meter,"initial_validation",0,cfg["eval_batch"])
                atomic_json(target/"initial.json",dict(task=task,seed=seed,initial_weights_sha256=initial_hash,
                            train_probe_loss=probe,validation_loss=validation,probe=pm,validation=vm))
                j,phase=probe/(probe+EPS),1
                last_loss,last_probe,last_validation=probe,probe,validation
                processed=0
                for epoch in range(1,5):
                    decision,_=meter.decision(j,phase,task,epoch)
                    batch=decision["batch"]
                    status("training",task=task,epoch=epoch,batch=batch,calendar_s=meter.cursor,sequences_done=0)
                    indices=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(n)
                    order_hash=hashlib.sha256(indices.tobytes()).hexdigest()
                    order=torch.as_tensor(indices,device="cuda")
                    model.train()
                    loss_sum=torch.zeros((),device="cuda",dtype=torch.float64)
                    torch.cuda.synchronize()
                    train_begin=meter.mark("train",task,epoch)
                    report_at=time.monotonic()
                    steps=0
                    for offset,x,y in t.batches(train,order,batch):
                        rate=t.learning_rate(processed,cfg,4*n)
                        for group in opt.param_groups:
                            group["lr"]=rate
                        loss=t.loss_forward(model,raw,x,y)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(raw.parameters(),cfg["grad_clip"])
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        loss_sum+=loss.detach().double()*len(x)
                        processed+=len(x)
                        steps+=1
                        if time.monotonic()-report_at>=30:
                            with meter.lock:
                                meter.sample()
                                status("training",task=task,epoch=epoch,batch=batch,calendar_s=meter.cursor,
                                       sequences_done=offset+len(x),mean_loss=loss_sum.item()/(offset+len(x)),
                                       energy_j=meter.totals[1],cost_cny=meter.totals[4],carbon_kg=meter.totals[5])
                            report_at=time.monotonic()
                    torch.cuda.synchronize()
                    train_stats=meter.mark("post_train",task,epoch)-train_begin
                    train_loss=loss_sum.item()/n
                    if not math.isfinite(train_loss) or steps!=math.ceil(n/batch) or processed!=epoch*n:
                        raise RuntimeError("Incomplete or nonfinite training epoch")
                    val,vm=t.evaluate(model,raw,valid,valid_order,meter,"validation",epoch,cfg["eval_batch"])
                    post_probe,pm=t.evaluate(model,raw,train,probe_order,meter,"train_probe",epoch,cfg["eval_batch"])
                    next_j=min(j,train_loss/(probe+EPS))
                    next_phase=phase_after(phase,j,next_j,CFG)
                    total=meter.mark("checkpoint",task,epoch)
                    actual=total-previous
                    previous=total
                    env.update(actual[0],actual[3],next_j)
                    dwae_sum+=actual[0]*next_j
                    row=dict(task=task,epoch=epoch,seed=seed,initial_weights_sha256=initial_hash,order_sha256=order_hash,
                             **decision,J_next=next_j,phase_next=next_phase,Q_next=env.queue,mu_next=env.mu.tolist(),
                             epoch_end_s=START_S+total[0],optimizer_steps=steps,learning_rate_end=rate,
                             train_sequences=n,train_target_tokens=n*512,train_loss_before=last_loss,train_loss=train_loss,
                             validation_loss_before=last_validation,validation_loss=val,
                             train_probe_loss_before=last_probe,train_probe_loss=post_probe,
                             train_seconds=train_stats[0],train_energy_j=train_stats[1],validation=vm,probe=pm,
                             cumulative_DWAE=dwae_sum/total[0],**dict(zip(FIELDS,actual)),
                             cumulative=dict(zip(FIELDS,total)))
                    rows.write(json.dumps(row,allow_nan=False)+"\n")
                    rows.flush()
                    os.fsync(rows.fileno())
                    t.checkpoint(target/"checkpoint.pt",raw,opt,
                                 dict(last_committed=row,sequences=processed,L0=probe),
                                 f"section51-{TASKS}:{gpu}:{task}:{seed}")
                    j,phase=next_j,next_phase
                    last_loss,last_probe,last_validation=train_loss,post_probe,val
                atomic_json(target/"complete.json",dict(task=task,seed=seed,final_weights_sha256=t.weights_hash(raw)))
        status("complete",tasks=TASKS,epochs=EPOCHS,totals=dict(zip(FIELDS,previous)),
               DWAE=dwae_sum/previous[0],within_DWAE=bool(dwae_sum/previous[0]<=SIGMA),
               within_budget=bool(env.paid<=BUDGET+1e-9))
    finally:
        meter.close()

if __name__=="__main__":
    gpu=int(sys.argv[1])
    folder=RESULTS/f"gpu{gpu}"
    try:
        run(gpu,sys.argv[2],folder)
    except BaseException:
        atomic_json(folder/"status.json",dict(phase="failed",gpu=gpu,error=traceback.format_exc(),unix=time.time()))
        raise
