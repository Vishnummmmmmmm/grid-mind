"""Battery physics, tariff and the vectorised fleet simulator used by every controller.

Tariff assumption (documented in the README): spot-price pass-through. Imports pay the AEMO price
plus a flat network and retail charge, exports earn the AEMO price.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DT = 0.5  # hours


@dataclass(frozen=True)
class Battery:
    capacity_kwh: float = 13.5
    power_kw: float = 5.0
    efficiency: float = 0.95        # each way, about 90% round trip
    wear_per_kwh: float = 0.03      # $ per kWh discharged
    network_charge: float = 0.12    # $ per kWh imported, on top of spot
    peak_target_kw: float = 0.5     # per home, 5-9 pm local time
    peak_penalty: float = 0.10      # $ per kWh imported above the target


BATTERY = Battery()


def peak_mask(index: pd.DatetimeIndex, tz="Australia/Sydney", utc_offset_h=10.0) -> np.ndarray:
    start = index - pd.Timedelta("30min") - pd.Timedelta(hours=utc_offset_h)
    hour = start.tz_localize("UTC").tz_convert(tz).hour
    return np.asarray((hour >= 17) & (hour < 21))


def step(soc, action_kw, load, solar, price_kwh, peak, b: Battery = BATTERY) -> dict:
    """Apply one half-hour. action_kw > 0 charges, < 0 discharges. Energies in kWh, soc in kWh.

    The action is clipped to what the battery can physically do, so no controller can cheat.
    """
    up = np.minimum(b.power_kw * DT, (b.capacity_kwh - soc) / b.efficiency)
    down = np.minimum(b.power_kw * DT, soc * b.efficiency)
    e = np.clip(action_kw * DT, -down, up)
    charge, discharge = np.maximum(e, 0), np.maximum(-e, 0)
    soc = np.clip(soc + charge * b.efficiency - discharge / b.efficiency, 0, b.capacity_kwh)
    return {"soc": soc, "discharge": discharge, "energy": e} | costs(load - solar + e, discharge, price_kwh, peak, b)


def costs(grid, discharge, price_kwh, peak, b: Battery = BATTERY) -> dict:
    imp, exp = np.maximum(grid, 0), np.maximum(-grid, 0)
    bill = imp * (price_kwh + b.network_charge) - exp * price_kwh
    penalty = peak * b.peak_penalty * np.maximum(grid - b.peak_target_kw * DT, 0)
    return {"grid": grid, "bill": bill, "objective": bill + penalty + b.wear_per_kwh * discharge}


def rollout(policy, load, solar, price_kwh, peak, soc0=None, b: Battery = BATTERY) -> dict:
    """policy(t, soc) -> kW per home. Arrays are [home, time]; price and peak are [time]."""
    n, T = load.shape
    soc = np.zeros(n) if soc0 is None else soc0.copy()
    keys = ("soc", "discharge", "grid", "bill", "objective")
    out = {k: np.empty((n, T), np.float32) for k in keys}
    for t in range(T):
        r = step(soc, policy(t, soc), load[:, t], solar[:, t], price_kwh[t], peak[t], b)
        soc = r["soc"]
        for k in keys:
            out[k][:, t] = r[k]
    return out


def summarise(run: dict, load, solar, price_kwh, peak, b: Battery = BATTERY) -> dict:
    """Compare a run with the same homes without batteries."""
    base = costs(load - solar, 0, price_kwh, peak, b)
    years = load.shape[1] / 17520
    fleet, fleet0 = run["grid"].mean(0) / DT, base["grid"].mean(0) / DT  # average kW per home
    top = np.argsort(-np.where(peak, fleet0, -np.inf))[: max(1, int(peak.sum() * 0.01))]
    bill0 = base["bill"].sum()
    return {
        "bill_saving_per_home_year": float((base["bill"] - run["bill"]).sum() / len(load) / years),
        "bill_saving_pct": float(100 * (bill0 - run["bill"].sum()) / bill0),
        "objective_gain_per_home_year": float((base["objective"] - run["objective"]).sum() / len(load) / years),
        "evening_peak_kw_per_home_before": float(fleet0[top].mean()),
        "evening_peak_kw_per_home_after": float(fleet[top].mean()),
        "mean_evening_import_kw_before": float(fleet0[peak].mean()),
        "mean_evening_import_kw_after": float(fleet[peak].mean()),
        "cycles_per_home_year": float(run["discharge"].sum() / len(load) / years / b.capacity_kwh),
    }
