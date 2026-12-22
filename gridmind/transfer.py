"""RQ4: does the model trained on Sydney homes work on German and Belgian grid data?

Zero-shot, then after fine-tuning on 8 weeks, against seasonal naive and a model trained from scratch on the same 8 weeks.
Hourly OPSD data is held constant within the hour to match the 30-minute model.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from . import forecast
from .baselines import seasonal_naive
from .data import RAW, ROOT, read_weather, require
from .features import HOR, Panel, known_features

START, END = "2018-10-08", "2020-09-28"
ZONES = {"germany": ("DE", "Europe/Berlin"), "belgium": ("BE", "Europe/Brussels")}


def panels() -> tuple[Panel, Panel | None, pd.DatetimeIndex]:
    df = pd.read_csv(RAW / "opsd_de_be.csv")
    df.index = pd.to_datetime(df.pop("utc_timestamp")).dt.tz_localize(None)
    hourly = pd.date_range(START, END, freq="1h", inclusive="left")
    df = df[~df.index.duplicated()].reindex(hourly).interpolate(limit=3)
    index = pd.date_range(hourly[0] + pd.Timedelta("30min"), periods=2 * len(hourly), freq="30min")  # interval ending
    ys, ks = [], []
    for name, (cc, tz) in ZONES.items():
        load, solar = df[f"{cc}_load_actual_entsoe_transparency"], df[f"{cc}_solar_generation_actual"]
        first = slice(0, 24 * 7 * 8)
        # 0.5 kWh per kWp is the panel unit: scale by installed capacity where known, else by a high quantile.
        cap = df["DE_solar_capacity"].ffill().bfill() if cc == "DE" and df["DE_solar_capacity"].notna().any() else solar.quantile(0.999) / 0.75
        y = np.stack([solar / cap * 0.5, load / load.iloc[first].mean()], -1)
        ys.append(np.repeat(y, 2, 0))
        w = read_weather(name, index, 0).to_numpy(np.float32)
        ks.append(known_features(index, w, tz=tz, utc_offset_h=0, country=cc, subdiv=None))
    y = np.stack(ys).astype(np.float32)
    require(np.isnan(y).mean() < 0.02, "too many gaps in the European series")
    home = Panel(y, np.stack(ks), np.arange(2), np.tile(np.array([[1.0, 0.0]], np.float32), (2, 1)))
    price = df.get("DE_LU_price_day_ahead")
    pp = None
    if price is not None and price.notna().mean() > 0.98:
        yy = np.stack([price.ffill().bfill(), df["DE_load_actual_entsoe_transparency"].interpolate() / df["DE_load_actual_entsoe_transparency"].mean() * 0.8], -1)
        pp = Panel(np.repeat(yy, 2, 0)[None].astype(np.float32), ks[0][None], np.zeros(1, int), np.zeros((1, 2), np.float32), True)
    return home, pp, index


def score(model, panel, s, o, channel):
    enc, dec, st, level, y = panel.windows(s, o)
    p = (seasonal_naive(dec, level, panel.relative, channel) if model is None else forecast.predict(model, enc, dec, st, level, panel.relative)[:, :, channel, 1])
    y = y[..., channel]
    return float(100 * np.nanmean(np.abs(p - y)) / np.nanmean(np.abs(y)))


def main(minutes: float, threads: int) -> dict:
    torch.set_num_threads(threads)
    home, price, index = panels()
    week = 48 * 7
    fit_end, tune_end, first_test = week * 13 // 2, week * 8, week * 9  # 6.5 weeks to fit, 1.5 to stop early, a gap, then test
    o = np.arange(first_test, len(index) - HOR, 48 + 7)
    out = {"metric": "nMAE % (lower is better)", "test_period": [str(index[first_test]), str(index[-1])], "windows_per_zone": len(o), "results": {}}
    for kind, panel in (("home", home), ("price", price)):
        if panel is None:
            continue
        zero = forecast.load(f"tft_{kind}")
        tuned, scratch = forecast.load(f"tft_{kind}"), forecast.new_model()
        quiet = dict(minutes=minutes, batch=64, every=25, patience=4, log=lambda *a, **k: None)
        forecast.fit(tuned, panel, 0, fit_end, tune_end, lr=5e-4, **quiet)
        forecast.fit(scratch, panel, 0, fit_end, tune_end, lr=2e-3, **quiet)
        for i in range(len(panel.y)):
            for ch, name in ((0, "solar"), (1, "load")) if kind == "home" else ((0, "price"),):
                key = f"{list(ZONES)[i]}_{name}"
                s = np.full(len(o), i)
                out["results"][key] = {n: round(score(m, panel, s, o, ch), 1) for n, m in
                                       (("seasonal_naive", None), ("zero_shot", zero), ("fine_tuned_8_weeks", tuned), ("from_scratch_8_weeks", scratch))}
    (ROOT / "reports" / "transfer.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=1.5)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    print(json.dumps(main(args.minutes, args.threads), indent=1))
