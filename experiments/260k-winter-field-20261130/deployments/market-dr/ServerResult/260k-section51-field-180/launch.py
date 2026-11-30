"""Start exactly one worker per authorized physical GPU after checking all inputs."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from profiling.common import atomic_json, file_sha256, read_json
from stories260k.launch import gpu_inventory
from environment import PAIRED_DATES, POLICIES, ROOT
from train_field import PROFILE

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--paired-lya",action="store_const",dest="paired",const="LYA")
    group.add_argument("--paired-market",action="store_const",dest="paired",const="Market")
    group.add_argument("--paired-market-dr",action="store_const",dest="paired",const="dr")
    paired=parser.parse_args().paired
    if (ROOT/"paired_calendars.json").exists() != bool(paired):
        raise ValueError("Deployment type and launcher arguments differ")
    if any(k in os.environ for k in ("SECTION51_LYA_CALENDAR", "SECTION51_CALENDAR", "SECTION51_PAIRED_POLICY")):
        raise ValueError("Launcher assigns calendars to individual workers")
    policies = ("Market+DR (PV)", "Market+DR (firm)") if paired == "dr" else (paired,)
    assignments = ({gpu:policy for policy in policies for gpu in PAIRED_DATES[policy]}
                   if paired else dict(enumerate(POLICIES)))
    dates = {g:PAIRED_DATES[p][g] for g,p in assignments.items()} if paired else {}
    results = ROOT/"results"
    results.mkdir(exist_ok=True)
    with (results/"launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if any(results.glob("gpu*/worker.log")):
            raise RuntimeError("Run already exists. Inspect results before any recovery.")
        bundle=ROOT/"bundle_hashes.json"
        for name,expected in read_json(bundle).items():
            if file_sha256(ROOT.parent.parent/name)!=expected:
                raise ValueError(f"Deployment checksum mismatch: {name}")
        for name,info in read_json(PROFILE/"data/manifest.json").items():
            if name in ("train","valid") and file_sha256(PROFILE/"data"/(name+".u16"))!=info["sha256"]:
                raise ValueError("Training input checksum mismatch")
        subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC",str(ROOT/"field.cpp"),
                        str(ROOT.parent/"260k-section51-start-time-workload/controller.cpp"),
                        "-o",str(ROOT/"field.so")],check=True)
        for gpu in (dates if paired else [None]):
            check_env = (dict(os.environ, SECTION51_CALENDAR=dates[gpu], SECTION51_PAIRED_POLICY=assignments[gpu])
                         if paired else os.environ)
            subprocess.run([sys.executable,str(ROOT/"verify.py"),str(ROOT/"field.so")],check=True,env=check_env)
        inv=gpu_inventory()
        busy=[g for g in assignments if not inv[g]["idle"]]
        if busy:
            raise RuntimeError(f"Assigned GPUs busy: {busy}")
        jobs=[]
        for gpu,policy in assignments.items():
            folder=results/f"gpu{gpu}"
            folder.mkdir(exist_ok=True)
            uuid=inv[gpu]["uuid"]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                     TORCHINDUCTOR_COMPILE_THREADS="1",TORCHINDUCTOR_CACHE_DIR=str(folder/"inductor"),
                     TRITON_CACHE_DIR=str(folder/"triton"),PYTHONUNBUFFERED="1")
            if paired:
                env.update(SECTION51_CALENDAR=dates[gpu], SECTION51_PAIRED_POLICY=policy)
            with (folder/"worker.log").open("xb") as log:
                proc=subprocess.Popen([sys.executable,"-u",str(ROOT/"train_field.py"),str(gpu),uuid],
                        env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append(dict(gpu=gpu,uuid=uuid,policy=policy,pid=proc.pid,calendar=dates.get(gpu)))
            atomic_json(results/"jobs.json",dict(started=time.time(),jobs=jobs))
            print("Started",gpu,policy,proc.pid,flush=True)

if __name__=="__main__":
    main()
