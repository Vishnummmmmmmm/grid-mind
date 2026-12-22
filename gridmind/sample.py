"""Builds the homepage sample from a real held-out home: one replayed day, the accuracy table, and a made-up CSV to try."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from . import forecast, sim
from .champion import Forecaster
from .data import INDEX, ROOT
from .features import HOR
from .household import Household, tariff
from .optimise import schedule

WEB = ROOT / "gridmind" / "web"
DAY = pd.Timestamp("2012-09-19 00:30")  # AEST, before daylight saving, so clock time and market time agree
BUY, SELL = 30.0, 5.0


def made_up_home(days: int = 60) -> pd.DataFrame:
    """Invented readings for the download link, so no real household's data is shipped with the code."""
    rng = np.random.default_rng(4)
    t = pd.date_range("2024-08-01", periods=48 * days, freq="30min")
    hour = np.asarray(t.hour + t.minute / 60)
    sky = np.repeat(np.clip(rng.beta(4, 1.6, days), 0.12, 1), 48) * rng.uniform(0.82, 1, len(t))
    solar = 3.0 * 0.5 * 0.72 * np.clip(np.sin((hour - 6.3) / 11.4 * np.pi), 0, None) ** 1.3 * ((hour > 6.3) & (hour < 17.7)) * sky
    shape = 0.13 + 0.22 * np.exp(-((hour - 7.5) ** 2) / 1.6) + 0.55 * np.exp(-((hour - 19) ** 2) / 5)
    load = shape * np.repeat(rng.uniform(0.8, 1.25, days), 48) * rng.gamma(9, 1 / 9, len(t))
    return pd.DataFrame({"timestamp": t.strftime("%Y-%m-%d %H:%M"), "load_kwh": load.round(3), "solar_kwh": solar.round(3)})


def sunshine_year(a: dict) -> None:
    """The homepage picture: one column per day of 2012, one row per half-hour, brightness = average output of all homes."""
    from PIL import Image
    lo = INDEX.get_loc(pd.Timestamp("2012-01-01 00:30"))
    fleet = np.nanmean(a["solar"][:, lo:lo + 366 * 48] / a["kwp"][:, None], 0).reshape(366, 48).T
    alpha = (255 * np.clip(fleet / np.quantile(fleet, 0.997), 0, 1) ** 0.9).astype(np.uint8)
    rgba = np.dstack([np.full_like(alpha, c) for c in (255, 178, 26)] + [alpha])
    Image.fromarray(rgba, "RGBA").save(WEB / "sunshine-2012.png", optimize=True)


def main() -> None:
    a = forecast.load_arrays()
    panel, scale = forecast.home_panel(a)
    homes = forecast.fleet_split(a)[0]
    day = INDEX.get_loc(DAY)
    span = slice(day, day + 48)
    # The home whose day has the most midday surplus among systems of ordinary size: easy to read, still real.
    typical = homes[(a["kwp"][homes] >= 1.5) & (a["kwp"][homes] <= 4)]
    surplus = np.clip(a["solar"][typical, span] - a["load"][typical, span], 0, None).sum(1)
    h = int(typical[surplus.argmax()])
    m1 = Forecaster()
    b = replace(sim.BATTERY, peak_penalty=0.0)
    buy, sell = tariff(INDEX, Household("sydney", 1, b.capacity_kwh, BUY, BUY, SELL))
    soc, rows, start = np.zeros(1), [], day - 48 * 3
    for t in range(start, day + 48):
        if (t - start) % 12 == 0:
            enc, dec, st, level, _ = panel.windows(np.array([h]), np.array([t]), future=False)
            f = m1.predict("home", enc, dec, st, level)[0, :, :, 1].astype(float) * [a["kwp"][h], scale[h]]
            plan = schedule(f[None, :, 1], f[None, :, 0], sell[t:t + HOR], np.zeros(HOR, bool), soc, b, end_value=0.5 * (buy[0] + sell[0]), import_price=buy[t:t + HOR])[0]
        load, solar = a["load"][h, t:t + 1].astype(float), a["solar"][h, t:t + 1].astype(float)
        r = sim.step(soc, plan[(t - start) % 12][None], load, solar, sell[t], False, b)
        if t >= day:
            rows.append((load[0] * 2, solar[0] * 2, r["energy"][0] * 2, soc[0]))
        soc = r["soc"]
    load, solar, power, stored = np.round(np.array(rows).T, 3).tolist()
    sunshine_year(a)
    money = json.loads((ROOT / "reports" / "dispatch.json").read_text())
    home, price = (json.loads((ROOT / "reports" / f"forecast_{k}.json").read_text()) for k in ("home", "price"))
    rows = [{"name": n, "gridmind": round(r["live"]["nmae_pct"]), "naive": round(r["seasonal_naive"]["nmae_pct"])}
            for n, r in (("Solar output", home["solar"]), ("Electricity used in one home", home["load"]), ("Wholesale price", price["price"]))]
    out = {"day": {"t": [(x - pd.Timedelta("30min")).isoformat() for x in INDEX[span]], "load_kw": load, "solar_kw": solar, "battery_kw": power, "soc_kwh": stored},
           "note": f"A real day, {(DAY - pd.Timedelta('30min')).day} {DAY:%B %Y}, in a home in Ausgrid's area of New South Wales with {a['kwp'][h]:.1f} kW of solar. "
                   f"The {b.capacity_kwh:g} kWh battery is simulated, and power costs {BUY:.0f}c to buy and earns {SELL:.0f}c to sell.",
           "money": {"homes": money["homes"], **{k: round(money["controllers"][c]["bill_saving_per_home_year"]) for k, c in
                                                (("gridmind", "milp_with_m1_forecast"), ("rule", "rule"), ("perfect", "milp_perfect_foresight"))}},
           "accuracy": {"homes": int(len(a["load"])), "rows": rows,
                        "note": "Error is the average miss as a share of the average value, so lower is better. One home's use is hard to predict: people are irregular. "
                                "These tests used recorded weather, so solar will be less accurate with a real forecast."}}
    (WEB / "sample.json").write_text(json.dumps(out))
    made_up_home().to_csv(WEB / "sample-home.csv", index=False)
    print(out["note"], rows, "charge/discharge half-hours", sum(p > 0.05 for p in power), sum(p < -0.05 for p in power))


if __name__ == "__main__":
    main()
