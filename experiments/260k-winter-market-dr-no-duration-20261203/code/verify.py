"""CPU-only checks at peak transition, midnight and away from boundaries."""
import sys
from pathlib import Path

import numpy as np
from environment import BUDGET, CALENDAR_DATE, END_S, ENERGY, EPOCHS, Environment, FIELDS, LOCK, PAIRED_POLICY, POLICIES, PPA, ROOT, SCALE, SR, START, START_S, QUALITY_TIME_SCALE_S, TASKS

def main(binary):
    from datetime import timedelta
    from opencem_pv import PVDatabase
    from grid_baseline import settle_interval
    with PVDatabase() as db:
        pv = db.load_day(LOCK["week"][0],scale=SCALE,max_gap_s=None)
        ref_green=pv.energy(35998,4)/3.6e6
    for index in (POLICIES.index(PAIRED_POLICY),):
        env=Environment(index,binary)
        if CALENDAR_DATE:
            assert START.hour == 7 and env.calendar_end_s-START_S > 86400 and (TASKS,EPOCHS) == (30,120)
        # A very long epoch at the quality target changes neither multiplier.
        env.update(10*QUALITY_TIME_SCALE_S,0.,.24)
        np.testing.assert_array_equal(env.mu,[0.,0.])
        env.update(QUALITY_TIME_SCALE_S,2*BUDGET/EPOCHS,.48)
        np.testing.assert_allclose(env.mu,[1/np.sqrt(EPOCHS),1/np.sqrt(EPOCHS)])
        env.mu[:]=0.
        original_limit = START_S + (86400. if CALENDAR_DATE else 160*3600.)
        assert env.calendar_end_s > original_limit + 10
        beyond=env.settle(original_limit+1,2.,600.,0.)
        assert beyond[0]==2.
        for a,b in [(35998.,4.),(86398.,4.),(END_S-60.,30.)]:
            watts=12000. if a==35998 else 302.
            joules=watts*b
            time=START+timedelta(seconds=a-START_S)
            grid=settle_interval(time,b,watts)
            paid_before=env.paid
            result = dict(zip(FIELDS,env.settle(a,b,joules,.55)))
            kwh=joules/3.6e6
            green=result["green_kwh"]
            assert 0<=green<=kwh+1e-13
            assert abs(result["carbon_kg"]-env.factor*(kwh-green))<1e-12
            if index==0:
                assert abs(result["cost_cny"]-grid["cost_cny"])<1e-12 and green==0
            if index==1:
                s=PPA["share"]
                assert abs(green-s*kwh)<1e-12
                assert abs(result["cost_cny"]-((1-s)*grid["cost_cny"]+s*kwh*PPA["delivered_flat_CNY_per_kWh"]))<1e-12
            if index==2 and a==35998:
                assert abs(green-ref_green)<1e-10
            if index in (2,3):
                assert abs(result["cost_cny"]-(grid["cost_cny"]+.04028*green))<1e-12
                assert abs(env.paid-paid_before-result["green_paid_cny"])<1e-12
            if index==3:
                assert abs(green-.55*kwh)<1e-12
            if index==4 and a==35998:
                assert abs(green-ref_green)<1e-10
                matched_cost=sum(pv.energy(s,2)/3.6e6*ENERGY.tariff(time+timedelta(seconds=s-a),critical_peak_day=False)["cny_per_kwh"] for s in [a,a+2])
                assert abs(result["cost_cny"]-(grid["cost_cny"]-matched_cost+ENERGY.pv_allocated_cost(green)))<1e-9
        if index in (2,3):
            env.paid = BUDGET-1e-8
            available = env.settle(43000.,10.,5000.,1.)
            assert env.paid<=BUDGET+1e-12 and available[3]<=1e-8+1e-12
        choice=env.decide(START_S,.999999,1)
        assert choice["batch"] in (32,64,128,256,512)
        if index == 1:
            assert choice["batch"] == 128 and choice["fraction"] == PPA["share"] == 0.30
        if index!=3: assert choice["observation_s"]<=START_S
        print(index, choice["batch"], "boundary settlement and calendar OK")

if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
