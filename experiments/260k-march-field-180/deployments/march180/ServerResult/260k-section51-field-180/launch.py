"""Start exactly one worker per authorized physical GPU after checking all inputs."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from profiling.common import atomic_json, file_sha256, read_json
from stories260k.launch import gpu_inventory
from environment import POLICIES, ROOT
from train_field import PROFILE

def main():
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
        subprocess.run([sys.executable,str(ROOT/"verify.py"),str(ROOT/"field.so")],check=True)
        inv=gpu_inventory()
        busy=[g for g in range(5) if not inv[g]["idle"]]
        if busy:
            raise RuntimeError(f"Assigned GPUs busy: {busy}")
        jobs=[]
        for gpu,policy in enumerate(POLICIES):
            folder=results/f"gpu{gpu}"
            folder.mkdir(exist_ok=True)
            uuid=inv[gpu]["uuid"]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                     TORCHINDUCTOR_COMPILE_THREADS="1",TORCHINDUCTOR_CACHE_DIR=str(folder/"inductor"),
                     TRITON_CACHE_DIR=str(folder/"triton"),PYTHONUNBUFFERED="1")
            with (folder/"worker.log").open("xb") as log:
                proc=subprocess.Popen([sys.executable,"-u",str(ROOT/"train_field.py"),str(gpu),uuid],
                        env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append(dict(gpu=gpu,uuid=uuid,policy=policy,pid=proc.pid))
            atomic_json(results/"jobs.json",dict(started=time.time(),jobs=jobs))
            print("Started",gpu,policy,proc.pid,flush=True)

if __name__=="__main__":
    main()
