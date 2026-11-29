"""Build a checked transfer archive with a lossless PVDatabase window."""
from datetime import date,timedelta
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tarfile
import tempfile

import numpy as np
import pandas as pd
from environment import LOCK, ROOT, SR, PV, SIM, WEEK, read
from opencem_pv import PVDatabase
from opencem_pv.api import DEFAULT_DATABASE

def archive(output, paired=False):
    repo=SR.parent
    paths=[*ROOT.glob("*.py"),ROOT/"field.cpp",ROOT/"start.sh",
           *(SR/"260k-section51-start-time-workload"/x for x in ("engine.cpp","market.cpp","controller.cpp")),
           SR/"260k-section51-hourly-market-dr-dual/dual.cpp", SR/"260k-section51-hourly-market-dr-dual/protocol.json",
           SR/"260k-section51-ppa-scan/protocol.json",WEEK/"protocol.json",WEEK/"locked_week_checks.json",
           *(SIM/x for x in ("models.json","model_config.json","simulator.py")),
           *(SR/"section51-energy-calibration-20261125"/x for x in ("energy_costs.py","grid_baseline.py","parameters.json")),
           *PV.glob("*/*.py"),PV/"opencem_pv/data/manifest.json"]
    train_code=repo/"transformer_profiling"
    paths.extend(train_code/s for s in ["profiling/__init__.py","profiling/energy.py","profiling/common.py",
        "stories260k/__init__.py","stories260k/config.json","stories260k/train.py","stories260k/launch.py",
        "stories260k/upstream/model.py","stories260k/upstream/LICENSE"])
    weeks = [LOCK["week"]]
    if paired:
        paths.append(ROOT/"paired_calendars.json")
        weeks = [window["week"] for window in read(ROOT/"paired_calendars.json").values()]
    files={f.relative_to(repo).as_posix():f for f in paths}
    with tempfile.TemporaryDirectory() as temp:
        local=Path(temp)/"pv.sqlite"
        days=sorted({str(date.fromisoformat(week[0])+timedelta(days=i))
                     for week in weeks for i in range(-1,len(week)+1)})
        with PVDatabase() as db, sqlite3.connect(local) as dest:
            # Copy only the dated distribution; every measurement comes through the public API.
            for name in ("metadata","days","pv_observations"):
                sql=db.connection.execute("SELECT sql FROM sqlite_master WHERE name=?",(name,)).fetchone()[0]
                dest.execute(sql)
            meta=list(db.connection.execute("SELECT * FROM metadata"))
            dest.executemany("INSERT INTO metadata VALUES (?,?)",[tuple(row) for row in meta])
            catalog=db.days()
            catalog[catalog.date.isin(days)].to_sql("days",dest,if_exists="append",index=False)
            for day in days:
                raw=db.load_day(day,max_gap_s=None).observations().drop(columns="timestamp")
                raw.to_sql("pv_observations",dest,if_exists="append",index=False)
        with PVDatabase() as src, PVDatabase(local) as dst:
            for day in sorted({day for week in weeks for day in week}):
                a,b=[db.load_day(day,max_gap_s=None) for db in (src,dst)]
                pd.testing.assert_frame_equal(a.observations(),b.observations())
                assert a.energy(0,86400)==b.energy(0,86400)
                np.testing.assert_array_equal(a.power_at([0,43200,86400]),b.power_at([0,43200,86400]))
        files[DEFAULT_DATABASE.relative_to(repo).as_posix()]=local
        digest=Path(temp)/"hashes.json"
        digest.write_text(json.dumps({k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in files.items()},indent=2))
        files[(ROOT/"bundle_hashes.json").relative_to(repo).as_posix()]=digest
        with tarfile.open(output,"w:xz",preset=6) as out:
            for name,path in sorted(files.items()): out.add(path,arcname=name)
    print(output,output.stat().st_size,hashlib.sha256(output.read_bytes()).hexdigest())

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--paired-lya",action="store_true")
    args=parser.parse_args()
    archive(args.output,args.paired_lya)
