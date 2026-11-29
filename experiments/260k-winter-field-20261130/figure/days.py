"""Winter-pair figure inputs from the deployed OpenCEM database."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'deployments/lya/ServerResult/opencem-pv-final/src'))
from opencem_pv import PVDatabase
defaults=json.loads((ROOT/'section5_defaults.json').read_text())
CAP=defaults['reference_gpu_W']
SCALE=defaults['pv_scale']

def day_data(day):
    with PVDatabase() as db:pv=db.load_day(day,max_gap_s=None)
    report=pv.energy_report(0,86400)
    if not report.complete:raise ValueError(f'{day}: incomplete full calendar day')
    raw=pv.observations().dropna(subset=['pv_power_w'])
    times=raw.read_ts.to_numpy(float)-pv.start_timestamp
    power=raw.pv_power_w.to_numpy(float)
    inside=(times>0)&(times<86400)
    knots=np.r_[0,times[inside],86400.]
    values=np.r_[pv.power_at(0),power[inside],pv.power_at(86400)]
    return pv,knots,values,times,power


def capped_hours(t,p):
    """Integral min(P / reference,1), splitting every segment at its cap crossing."""
    a,b=p[:-1]/CAP,p[1:]/CAP
    low=np.minimum(a,b)
    high=np.maximum(a,b)
    height=.5*(np.minimum(a,1)+np.minimum(b,1))
    cross=(low<1)&(high>1)
    height[cross] = 1-.5*(1-low[cross])**2/(high[cross]-low[cross])
    return np.diff(t)@height/3600
