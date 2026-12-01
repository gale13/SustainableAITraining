"""Continuous physical GPU metering, including time between training phases."""
import csv
import threading
import time

import numpy as np

from environment import FIELDS, START_S

class FieldMeter:
    def __init__(self, sensor, env, folder, period):
        self.sensor, self.env, self.period = sensor, env, period
        self.file = (folder/"power.csv").open("x", newline="", buffering=1)
        self.writer = csv.writer(self.file)
        self.writer.writerow(["unix_s","monotonic_s","calendar_s","phase","task","epoch","order_fraction",
                              "nvml_power_w","nvml_energy_mj","energy_method",*FIELDS])
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.error = None
        self.totals = np.zeros(len(FIELDS))
        self.phase, self.block, self.epoch = "initialization", 1, 0
        self.fraction = 0.
        self.previous = sensor.read()
        self.origin = self.previous["monotonic_s"]
        self.origin_unix = self.previous["unix_s"]
        self.cursor = START_S
        self.writer.writerow([self.origin_unix,self.origin,START_S,self.phase,1,0,0,
                              self.previous["power_w"],self.previous["energy_mj"],"origin",*self.totals])
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while not self.stop.wait(self.period):
            try:
                with self.lock:
                    self.sample()
            except Exception as error:
                self.error = error
                return

    def sample(self):
        if self.error:
            raise RuntimeError("GPU metering stopped") from self.error
        after = self.sensor.read()
        before = self.previous
        dt = after["monotonic_s"]-before["monotonic_s"]
        if dt <= 0 or dt > max(5.,4*self.period):
            raise RuntimeError(f"Invalid physical metering gap {dt:.4f} s")
        c0, c1 = before["energy_mj"], after["energy_mj"]
        if c0 is None and c1 is None:
            energy, method = dt*.5*(before["power_w"]+after["power_w"]), "trapezoid"
        elif c0 is None or c1 is None or c1 < c0:
            raise RuntimeError("Energy counter lost or reset")
        else:
            energy, method = (c1-c0)/1000, "counter"
        values = self.env.settle(self.cursor,dt,energy,self.fraction)
        self.totals += values
        self.cursor = START_S + (after["monotonic_s"]-self.origin)
        self.writer.writerow([after["unix_s"],after["monotonic_s"],self.cursor,self.phase,self.block,self.epoch,
                              self.fraction,after["power_w"],c1,method,*values])
        self.previous = after
        return self.totals.copy()

    def mark(self, phase, task, epoch):
        with self.lock:
            snap = self.sample()
            self.phase, self.block, self.epoch = phase, task, epoch
            return snap

    def decision(self, j, phase, task, epoch):
        with self.lock:
            self.sample()
            self.phase,self.block,self.epoch = "decision",task,epoch
            decision = self.env.decide(self.cursor,j,phase)
            snap = self.sample()
            decision["applied_s"] = self.cursor
            self.fraction = decision["fraction"]
            self.phase = "batch_setup"
            return decision,snap

    # Matches Profiling 04 evaluate()'s meter API.
    def begin(self, phase, block, epoch):
        self.phase_start = self.mark(phase,block,epoch)

    def end(self):
        total = self.mark("between_phases",self.block,self.epoch) - self.phase_start
        return dict(seconds=float(total[0]),energy_j=float(total[1]))

    def close(self):
        self.stop.set()
        self.thread.join()
        self.file.close()
        self.sensor.close()
