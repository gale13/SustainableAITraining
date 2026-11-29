"""Section 5.1 Grid accounting for training at fixed batch size 128."""
from datetime import timedelta

from energy_costs import EnergyCostLibrary, _finite_nonnegative


GRID_BATCH_SIZE = 128
_db = EnergyCostLibrary()
_critical_months = frozenset(_db.metadata["tou"]["critical_months"])


def settle_interval(start, duration_s, power_w):
    """Settle a metered interval at its mean power. Sum intervals for a run."""
    start = _db._local(start)
    duration_s = _finite_nonnegative(duration_s, "duration_s")
    first_day = start.date()
    last_day = (start + timedelta(seconds=duration_s)).date()
    days = (first_day + timedelta(days=i) for i in range((last_day - first_day).days + 1))
    critical_days = {day.isoformat(): day.month in _critical_months for day in days}
    bill = _db.constant_power_cost(start, duration_s, power_w, critical_days=critical_days)
    kwh = bill["energy_kwh"]
    return dict(energy_kWh=kwh, cost_cny=bill["energy_charge_cny"],
                carbon_MB_kg=kwh * _db.value("carbon.market_residual"))
