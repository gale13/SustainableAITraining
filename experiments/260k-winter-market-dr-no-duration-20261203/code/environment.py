"""Field controller and meter settlement on the locked Section 5.1 calendar."""
import ctypes
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SR = ROOT.parent
PV = SR / "opencem-pv-final" / "src"
SIM = SR / "tinystories-04-simulator-full-data"
WEEK = SR / "260k-section51-week-pv100" / "results"
sys.path[:0] = [str(PV), str(SIM), str(SR / "section51-energy-calibration-20261125")]
from energy_costs import EnergyCostLibrary, SHANGHAI
from opencem_pv import PVDatabase
from simulator import ACTIONS, EPS, features, phase_after, predict

def read(path):
    return json.loads(path.read_text())

ENERGY = EnergyCostLibrary()
PROTO = read(WEEK / "protocol.json")
LOCK = read(WEEK / "locked_week_checks.json")
PAIRED_DATES = {
    "Market+DR (PV)": {4: "2026-01-01"},
    "Market+DR (firm)": {2: "2026-01-01", 3: "2026-02-13"},
}
CALENDAR_DATE = os.environ.get("SECTION51_CALENDAR") or os.environ.get("SECTION51_LYA_CALENDAR")
PAIRED_POLICY = os.environ.get("SECTION51_PAIRED_POLICY", "LYA")
if CALENDAR_DATE:
    if CALENDAR_DATE not in PAIRED_DATES[PAIRED_POLICY].values():
        raise ValueError("Unknown paired calendar")
    calendar = read(ROOT / "paired_calendars.json")[CALENDAR_DATE]
    LOCK = calendar
PPA = read(SR / "260k-section51-ppa-scan" / "protocol.json")["PPA"]
DR = read(SR / "260k-section51-hourly-market-dr-dual" / "protocol.json")
START = datetime.fromisoformat(LOCK["start"])
START_S = START.hour * 3600.
END_S = len(LOCK["week"]) * 86400.
TASKS = DR["tasks"] if CALENDAR_DATE else 180
EPOCHS = TASKS * 4
BUDGET = DR["green_budget_cny"] if CALENDAR_DATE else LOCK["budget_cny"][str(TASKS)]
REF = DR["reference_kWh"] if CALENDAR_DATE else PROTO["reference_kWh"][str(TASKS)]
SIGMA = DR["sigma_e"]
STEP = 1 / np.sqrt(EPOCHS)
# Preserve the previous DWAE units; there is no per-epoch time target.
QUALITY_TIME_SCALE_S = 720. if CALENDAR_DATE else 800.
SCALE = PROTO["PV100_scale"]
POLICIES = ("Grid", "Market", "Market+DR (PV)", "Market+DR (firm)", "LYA")
ARR = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
D, I = ctypes.c_double, ctypes.c_int
CFG, MODELS = read(SIM / "model_config.json"), read(SIM / "models.json")
FIELDS = ("seconds", "demand_j", "green_kwh", "green_paid_cny", "cost_cny", "carbon_kg")

class Environment:
    def __init__(self, policy, binary):
        self.policy = policy
        self.lib = lib = ctypes.CDLL(str(binary))
        for name, args, result in [
            ("set_pv",[ARR,ARR,I],None), ("set_hourly_prices",[ARR,I,D,D],None),
            ("set_contract_share",[D],None), ("set_ppa_price",[D],None),
            ("field_order",[ARR,D,D,D,D,D,D,ARR,ARR],I),
            ("field_dr_bill",[D,D,D,D,D,ARR],None), ("account",[I,D,D,D,D,D,ARR],None),
            ("choose_action",[ARR,D,D,D,D,D,ARR,ARR],I), ("pv_energy",[D,D,D],D)
        ]:
            fn = getattr(lib,name)
            fn.argtypes, fn.restype = args, result
        times, powers, obs_t, obs_p, rates = [], [], [], [], []
        with PVDatabase() as db:
            for offset, day in enumerate(LOCK["week"]):
                pv = db.load_day(day, scale=SCALE, max_gap_s=None)
                raw = pv.observations().dropna(subset=["pv_power_w"])
                t = raw.read_ts.to_numpy(float) - pv.start_timestamp
                p = raw.pv_power_w.to_numpy(float) * SCALE
                obs_t.extend(t+86400*offset)
                obs_p.extend(p)
                sel = (t > 0) & (t < 86400)
                if not times:
                    times.append(0.)
                    powers.append(float(pv.power_at(0)))
                times.extend(t[sel]+86400*offset)
                powers.extend(p[sel])
                times.append((offset+1)*86400.)
                powers.append(float(pv.power_at(86400)))
                if not np.isclose(pv.energy(0,86400)/3.6e6, LOCK["daily_PV100_kWh"][offset], atol=1e-9):
                    raise ValueError("PV trajectory differs from locked week")
                midnight = datetime.fromisoformat(day).replace(tzinfo=SHANGHAI)
                rates.extend(ENERGY.tariff(midnight+timedelta(hours=h),critical_peak_day=False)["cny_per_kwh"]
                             for h in range(24))
            # The original excerpts also contain the next real day. Use its measured
            # support if a training run continues beyond the original study window.
            next_day = datetime.fromisoformat(LOCK["week"][-1]) + timedelta(days=1)
            extra = db.load_day(next_day.date().isoformat(), scale=SCALE, max_gap_s=None)
            extra_raw = extra.observations().dropna(subset=["pv_power_w"])
            extra_t = extra_raw.read_ts.to_numpy(float) - extra.start_timestamp
            extra_p = extra_raw.pv_power_w.to_numpy(float) * SCALE
            inside = (extra_t > 0) & (extra_t < 86400)
            times.extend(END_S + extra_t[inside])
            powers.extend(extra_p[inside])
            obs_t.extend(END_S + extra_t)
            obs_p.extend(extra_p)
            midnight = next_day.replace(tzinfo=SHANGHAI)
            rates.extend(ENERGY.tariff(midnight+timedelta(hours=h), critical_peak_day=False)["cny_per_kwh"]
                         for h in range(24))
        self.calendar_end_s = times[-1]
        self.obs_t, self.obs_p = np.array(obs_t), np.array(obs_p)
        self.firm_w = 9297.  # guaranteed_power_bound() from the locked experiment
        lib.set_pv(np.asarray(times),np.asarray(powers),len(times))
        for i, expected in enumerate(LOCK["daily_PV100_kWh"]):
            assert abs(lib.pv_energy(i*86400,86400,1.)/3.6e6-expected)<1e-8
        if CALENDAR_DATE:
            if POLICIES[policy] != PAIRED_POLICY or abs(lib.pv_energy(START_S, 86400., 1.)/3.6e6 - LOCK["window_kWh"]) > 1e-8:
                raise ValueError("Paired policy or historic PV window mismatch")
        if policy == 3:
            # The calendar above is historical. Firm procurement has a separate supply bound.
            lib.set_pv(np.array([0., self.calendar_end_s]), np.full(2, self.firm_w), 2)
        lib.set_hourly_prices(np.array(rates),len(rates),DR["green_premium"],ENERGY.pv_allocated_cost(1))
        lib.set_contract_share(PPA["share"])
        lib.set_ppa_price(PPA["delivered_flat_CNY_per_kWh"])
        self.queue = 0.
        self.mu = np.zeros(2)  # green spending, DWAE
        self.paid = 0.
        self.factor = ENERGY.value("carbon.market_residual")

    def decide(self, clock, j, phase):
        i = int(np.searchsorted(self.obs_t, clock, side="right"))-1
        if i<0 or not START_S<=clock<self.calendar_end_s:
            raise ValueError("Decision outside the observed calendar")
        obs = self.firm_w if self.policy==3 else float(self.obs_p[i])
        mean = np.ascontiguousarray(predict(MODELS,features(j,phase,ACTIONS,CFG),np.full(5,j)))
        fraction = np.zeros(1)
        if self.policy in (2,3):
            a = self.lib.field_order(mean,clock,obs,max(0.,BUDGET-self.paid),BUDGET/EPOCHS,
                                     REF/EPOCHS,QUALITY_TIME_SCALE_S,self.mu,fraction)
        elif self.policy==4:
            a = self.lib.choose_action(mean,.1,(100.,10.,1.)[phase-1],self.queue,SIGMA,obs,
                                       np.empty(5),np.empty(5))
            fraction[0] = 1.
        else:
            a = ACTIONS.index(128)
            fraction[0] = PPA["share"] if self.policy==1 else 0.
        return dict(batch=ACTIONS[a], fraction=float(fraction[0]), decision_s=clock,
                    observed_w=obs, observation_s=float(self.obs_t[i]) if self.policy!=3 else None,
                    J=j, phase=phase, Q=self.queue, mu=self.mu.tolist(), green_paid_before=self.paid,
                    mean_T_s=mean[a,0],mean_dem_j=mean[a,1],mean_epsilon_s=mean[a,2])

    def settle(self, clock, dt, joules, fraction):
        if dt<=0 or joules<0 or not START_S<=clock<clock+dt<=self.calendar_end_s:
            raise ValueError("Meter interval outside locked calendar or invalid energy")
        bill=np.zeros(5)
        if self.policy in (2,3):
            self.lib.field_dr_bill(clock,dt,joules,fraction,max(0.,BUDGET-self.paid),bill)
            cost, green, paid = bill[:3]
            self.paid += paid
            if self.paid > BUDGET+1e-9:
                raise RuntimeError("Green budget exceeded")
        else:
            native = 3 if self.policy==4 else self.policy
            self.lib.account(native,clock,dt,joules,1.,1.,bill)
            cost, green = bill[0],bill[1]/3.6e6
            paid = green*PPA["delivered_flat_CNY_per_kWh"] if self.policy==1 else 0.
        kg = (joules/3.6e6-green)*self.factor
        out=np.array([dt,joules,green,paid,cost,kg])
        if not np.isfinite(out).all() or out.min() < -1e-9:
            raise ValueError("Invalid settlement")
        return out

    def update(self, seconds, paid, j_next):
        self.queue = max(0., self.queue + seconds*(j_next-SIGMA))
        if self.policy in (2,3):
            deviations = [paid/(BUDGET/EPOCHS)-1, seconds*(j_next-SIGMA)/(SIGMA*QUALITY_TIME_SCALE_S)]
            self.mu = np.maximum(0.,self.mu+STEP*np.asarray(deviations))
