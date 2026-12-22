"""Test-period forecast accuracy (Jan 2012 - Jun 2013), in physical units, by horizon."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from . import baselines, forecast
from .champion import Forecaster
from .data import INDEX, ROOT
from .features import HOR, QUANTILES

BUCKETS = {"1h": (0, 2), "6h": (2, 12), "24h": (12, 48), "48h": (48, 96)}


def pinball(q_pred, y):
    e = y[..., None] - q_pred
    q = np.array(QUANTILES)
    return np.maximum(q * e, (q - 1) * e)


def score(p50, y, qpred=None) -> dict:
    ok = ~np.isnan(y)
    err, denom = np.where(ok, np.abs(p50 - np.nan_to_num(y)), np.nan), np.nanmean(np.abs(y))
    out = {"mae": np.nanmean(err), "nmae_pct": 100 * np.nanmean(err) / denom,
           "mae_by_horizon": {k: np.nanmean(err[:, a:b]) for k, (a, b) in BUCKETS.items()}}
    if qpred is not None:
        out["pinball"] = np.nanmean(pinball(qpred, y))
        out["p10_p90_coverage_pct"] = 100 * np.mean(((y >= qpred[..., 0]) & (y <= qpred[..., 2]))[ok])
    return out


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return round(float(x), 4) if isinstance(x, (float, np.floating)) else x


def bootstrap(a, b, blocks, n=2000):
    """95% interval for the % improvement of a over b, resampling whole origins (homes share weather)."""
    ids = np.unique(blocks)
    A, B = (np.array([e[blocks == i].sum() for i in ids]) for e in (a, b))
    pick = np.random.default_rng(0).integers(0, len(ids), (n, len(ids)))
    return np.percentile(100 * (1 - A[pick].sum(1) / B[pick].sum(1)), [2.5, 97.5]).round(1).tolist()


def run(which: str, threads: int) -> dict:
    torch.set_num_threads(threads)
    a = forecast.load_arrays()
    lo, hi = forecast.CUT_VALID, len(INDEX) - HOR
    if which == "home":
        panel, scale = forecast.home_panel(a)
        origins = np.arange(lo, hi, 48 * 9 + 7)  # odd step: every time of day is covered
        s, o = (g.ravel() for g in np.meshgrid(np.arange(0, len(panel.y), 3), origins, indexing="ij"))
        names, unit = ("solar", "load"), "kWh per half-hour"
        phys = [a["kwp"][s], scale[s]]
    else:
        panel = forecast.price_panel(a)
        o = np.arange(lo, hi, 7)
        s = np.zeros_like(o)
        names, unit, phys = ("price",), "$/MWh", [np.ones(len(o))]
    enc, dec, st, level, y = panel.windows(s, o)
    tft = forecast.predict(forecast.load(f"tft_{which}"), enc, dec, st, level, panel.relative)
    champion = Forecaster(threads=threads)
    result = {"windows": len(s), "unit": unit}
    for c, name in enumerate(names):
        k = phys[c][:, None]
        truth = y[..., c] * k
        q = tft[:, :, c] * k[..., None]
        options = champion.candidates(which, c, enc, dec, st, tft, level)
        x, live = options["xgboost"] * k[..., None], options[champion.choice[name]] * k[..., None]
        naive = baselines.seasonal_naive(dec, level, panel.relative, c) * k
        ae = {n: np.nan_to_num(np.abs(p - truth)).sum(1) for n, p in (("live", live[..., 1]), ("tft", q[..., 1]), ("xgb", x[..., 1]), ("naive", naive))}
        block = o if which == "home" else o // (48 * 7)
        result[name] = {"live_model": champion.choice[name], "live": score(live[..., 1], truth, live), "tft": score(q[..., 1], truth, q), "xgboost": score(x[..., 1], truth, x), "seasonal_naive": score(naive, truth),
                        "live_vs_naive_improvement_pct_95ci": bootstrap(ae["live"], ae["naive"], block),
                        "tft_vs_naive_improvement_pct_95ci": bootstrap(ae["tft"], ae["naive"], block),
                        "tft_vs_xgboost_improvement_pct_95ci": bootstrap(ae["tft"], ae["xgb"], block)}
    if which == "home":  # weather inputs are observed, not forecast: how much does that flatter solar?
        lagged = panel.known.copy()
        lagged[:, 48:, :3] = panel.known[:, :-48, :3]
        t = o[:, None] + np.arange(HOR)
        worse = dec.copy()
        worse[:, :, :3] = lagged[panel.site[s][:, None], t][:, :, :3]
        q = forecast.predict(forecast.load("tft_home"), enc, worse, st, level, False)
        result["solar_mae_if_weather_forecast_is_just_yesterday"] = np.nanmean(np.abs(q[:, :, 0, 1] - y[..., 0]) * phys[0][:, None])
    return rounded(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["home", "price"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    res = run(args.which, args.threads)
    (ROOT / "reports" / f"forecast_{args.which}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
