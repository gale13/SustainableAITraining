"""Frozen research accounting inputs; not a live electricity billing service.

Prices use the November 2026 Shenzhen public-component benchmark. No simulator,
model, training process, network connection or credential is used by this module.
"""
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import math

ROOT = Path(__file__).resolve().parent
SHANGHAI = ZoneInfo("Asia/Shanghai")


def _finite_nonnegative(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


class EnergyCostLibrary:
    def __init__(self, path=None):
        self._data = json.loads(Path(path or ROOT / "parameters.json").read_text())
        self._rows = {r["id"]: r for r in self._data["parameters"]}

    @property
    def metadata(self):
        return deepcopy({k:v for k,v in self._data.items() if k not in ("parameters","sources")})

    def parameter(self, key):
        """Return a copy including value, unit, period, scope and source identifiers."""
        return deepcopy(self._rows[key])

    def value(self, key):
        value = self._rows[key]["value"]
        if value is None:
            raise ValueError(f"{key} is unavailable: {self._rows[key]['scope']}")
        return value

    def source(self, key):
        return deepcopy(self._data["sources"][key])

    @staticmethod
    def _local(when):
        if not isinstance(when, datetime) or when.tzinfo is None or when.utcoffset() is None:
            raise ValueError("Pass a timezone-aware datetime; the tariff clock is Asia/Shanghai")
        return when.astimezone(SHANGHAI)

    def tariff(self, when, *, critical_peak_day=None):
        """Frozen benchmark rate at a local clock time, with explicit weather evidence.

        July–September are critical-peak months. On other dates the caller must
        state whether the prescribed >=35°C forecast trigger applies. A False flag
        outside summer is a scenario choice unless supported by the forecast record.
        The reference month remains 2026-11 even when a different date is passed.
        """
        local = self._local(when)
        if critical_peak_day is not None and type(critical_peak_day) is not bool:
            raise TypeError("critical_peak_day must be bool or None")
        summer = local.month in self._data["tou"]["critical_months"]
        if summer and critical_peak_day is False:
            raise ValueError("July–September use the prescribed critical-peak calendar")
        if not summer and critical_peak_day is None:
            raise ValueError("Supply the non-summer daily forecast trigger explicitly")
        critical_day = summer or critical_peak_day
        h = local.hour + local.minute/60 + (local.second+local.microsecond/1e6)/3600
        inside = lambda bands: any(a <= h < b for a,b in bands)
        period = "flat"
        if inside(self._data["tou"]["valley"]):
            period = "valley"
        elif inside(self._data["tou"]["peak"]):
            period = "peak"
        if critical_day and inside(self._data["tou"]["critical"]):
            period = "critical"
        return dict(period=period, cny_per_kwh=self.value("grid."+period),
                    reference_month=self._data["tariff_reference_month"],
                    status=self._data["tariff_status"], source_ids=["S01","S02","S03","S04"])

    def constant_power_cost(self, start, duration_s, power_w, *, critical_days):
        """Integrate a constant-power interval over all tariff boundaries.

        critical_days maps ISO local dates to the prescribed forecast trigger.
        Summer days can be omitted. This helper is for piecewise-constant metering
        intervals; do not label epoch-average approximations as second-level data.
        Sum outputs over the measured intervals for a real power trace.
        """
        start = self._local(start)
        duration_s = _finite_nonnegative(duration_s, "duration_s")
        power_w = _finite_nonnegative(power_w, "power_w")
        end = start + timedelta(seconds=duration_s)
        cursor = start
        cost = 0.0
        while cursor < end:
            midnight = cursor.replace(hour=0, minute=0, second=0, microsecond=0)
            boundaries = [midnight+timedelta(hours=h) for h in (0,8,10,11,12,14,15,17,19,24)]
            stop = min(end, next(t for t in boundaries if t > cursor))
            rate = self.tariff(cursor, critical_peak_day=critical_days.get(cursor.date().isoformat()))
            cost += power_w*(stop-cursor).total_seconds()/3_600_000*rate["cny_per_kwh"]
            cursor = stop
        return dict(energy_kwh=power_w*duration_s/3_600_000, energy_charge_cny=cost,
                    basic_charge_included=False, reference_month="2026-11",
                    status="derived_research_benchmark_not_invoice")

    def carbon(self, *, grid_kwh, local_pv_kwh=0, matched_green_grid_kwh=0,
               eligible_attributes_confirmed=False):
        """Separate location, contractual and lifecycle-proxy accounts.

        matched_green_grid_kwh is an already-validated, non-overlapping attribution
        for the accounting year, never a physical reduction of grid imports. A
        positive claim requires confirmation of eligibility/retirement. This API
        does not perform certificate verification or issue a compliance statement.
        Local PV in the market account assumes its attributes are retained.
        """
        grid = _finite_nonnegative(grid_kwh, "grid_kwh")
        pv = _finite_nonnegative(local_pv_kwh, "local_pv_kwh")
        green = _finite_nonnegative(matched_green_grid_kwh, "matched_green_grid_kwh")
        if green > grid:
            raise ValueError("Matched green grid energy cannot exceed grid imports")
        if green and eligible_attributes_confirmed is not True:
            raise ValueError("Confirm eligible, retired, non-duplicated green attributes before crediting")
        return dict(
            location_based_kg_co2=grid*self.value("carbon.grid_guangdong"),
            market_based_reference_kg_co2=(grid-green)*self.value("carbon.market_residual"),
            lifecycle_national_mix_sensitivity_kg_co2e=(
                grid*self.value("carbon.grid_lifecycle_national")+pv*self.value("carbon.pv_lifecycle")),
            boundaries=dict(location="Guangdong annual-average operational CO2, data year 2023",
                market="National unallocated-grid factor reference; not hourly Shenzhen emissions or statutory certification",
                lifecycle="National physical-grid mix and PV LCA proxies, data year 2024; not Guangdong-specific LCA"))

    def pv_allocated_cost(self, kwh, *, annual_hours=1000):
        """Consumption allocation at published LCOE; not the plant's total cost."""
        kwh = _finite_nonnegative(kwh, "kwh")
        if annual_hours not in (1000,1200,1500,1800):
            raise ValueError("Choose a published CPIA scenario; no hidden interpolation")
        return kwh*self.value(f"pv.lcoe_{annual_hours}h")

    def gec_cost(self, matched_kwh, *, integer_purchase=False):
        """2026-vintage September-price benchmark; no physical energy supplied.

        integer_purchase=False allocates procurement cost across a larger pool.
        integer_purchase=True buys whole certificates; surplus must be tracked.
        """
        kwh = _finite_nonnegative(matched_kwh, "matched_kwh")
        n = kwh/self.value("gec.kwh_per_certificate")
        if integer_purchase:
            n = math.ceil(n)
        return dict(certificates=n, cny=n*self.value("gec.price_vintage_2026"),
                    purchased_attribute_kwh=n*1000, allocated_kwh=kwh,
                    surplus_attribute_kwh=n*1000-kwh, price_month="2026-09", vintage=2026)


if __name__ == "__main__":
    db = EnergyCostLibrary()
    print(json.dumps(dict(
        tariff=db.tariff(datetime(2026,11,25,10,tzinfo=SHANGHAI),critical_peak_day=False),
        metering_example=db.constant_power_cost(datetime(2026,11,25,7,30,tzinfo=SHANGHAI),
            3600,1000,critical_days={"2026-11-25":False}),
        carbon_example=db.carbon(grid_kwh=1,local_pv_kwh=1),
        pv_cost_per_kwh=db.pv_allocated_cost(1)),ensure_ascii=False,indent=2))
