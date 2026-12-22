"""RQ2: what does the anomaly gate (M2) do to money and peak when telemetry is faulty?

Real homes keep consuming normally; only the readings the controller sees are corrupted. Every home gets a multi-day
fault about once every eight weeks, so results describe a deliberately fault-heavy fleet.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from . import anomaly, forecast, sim
from .champion import Forecaster
from .data import ROOT
from .dispatch import REFRESH, _mpc_homes, problem
from .engine import RELEASE_AFTER
from .features import ENC, HOR, make_inputs


def corrupt(y, sun, lo, hi, rng):
    """Returns corrupted copy and a mask of corrupted half-hours. y: [home, time, 2] in kWh."""
    bad, mask = y.copy(), np.zeros(y.shape[:2], bool)
    for h in range(len(y)):
        t = lo + int(rng.integers(0, 48 * 28))
        while t + 48 * 7 < hi:
            n = int(rng.integers(48, 48 * 5))
            seg = slice(t - 48, t + n)
            bad[h, seg] = anomaly.inject(y[h:h + 1, seg], np.array([rng.choice(anomaly.FAULTS)]), np.array([n]), sun, rng)[0]
            mask[h, t:t + n] = True
            t += 48 * 56
    return bad, mask


def main(weeks: int, threads: int, workers: int) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    torch.set_num_threads(threads)
    p = problem("test")
    a, homes, org_all = p["a"], p["fc"]["homes"], p["fc"]["org"]
    lo, hi = p["lo"], min(p["hi"] - HOR, p["lo"] + 48 * 7 * weeks)
    panel, scale = forecast.home_panel(a)
    unit = np.stack([a["kwp"][homes], scale[homes]], -1)[:, None]
    true = np.stack([p["solar"], p["load"]], -1)
    seen, mask = corrupt(true, None, lo, hi, np.random.default_rng(5))
    m1, (ae, clf, threshold) = Forecaster(threads=threads), anomaly.load()
    tft = m1.tft["home"]
    pick = np.flatnonzero((org_all >= lo - REFRESH) & (org_all < hi))
    org = org_all[pick]
    clean_f = p["fc"]["home"][:, pick]
    dirty_f, flag = clean_f.copy(), np.zeros((len(homes), len(org)), bool)
    need = ENC + anomaly.DAY
    for i, h in enumerate(homes):
        known = panel.known[panel.site[h]]
        t = org[:, None] + np.arange(-need, HOR)
        y = seen[i][t[:, :need]] / unit[i]
        k = known[t]
        static = np.repeat(panel.static[h:h + 1], len(org), 0)
        touched = np.flatnonzero(mask[i][t[:, :need]].any(1))
        enc, dec, st, level = make_inputs(y[touched, -ENC:], k[touched, -(ENC + HOR):], static[touched], False)
        if len(touched):
            dirty_f[i, touched] = m1.predict("home", enc, dec, st, level) * unit[i][None, :, :, None]
        X, _ = anomaly.score_windows(static, tft, ae, y.astype(np.float32), k[:, :ENC + HOR])
        flag[i] = 1 - clf.predict_proba(X)[:, 0] > threshold
    held = flag.copy()
    for j in range(1, 1 + RELEASE_AFTER // REFRESH):
        held[:, j:] |= flag[:, :-j]
    peak, price, fp = p["peak"], p["price"], p["fc"]["price"][pick]
    L, S, P, K = p["load"][:, lo:hi], p["solar"][:, lo:hi], price[lo:hi], peak[lo:hi]

    def plan(f):
        groups = np.array_split(np.arange(len(homes)), workers)
        with ProcessPoolExecutor(workers) as ex:
            return np.concatenate(list(ex.map(_mpc_homes, [(p["load"][g], p["solar"][g], price, peak, f[g], fp, org, lo, hi) for g in groups])))

    act_clean, act_dirty = plan(clean_f), plan(dirty_f)
    gate = np.repeat(held, REFRESH, 1)[:, lo - org[0]:][:, : hi - lo]
    runs = {"no_faults": lambda t, soc: act_clean[:, t], "faults_gate_off": lambda t, soc: act_dirty[:, t],
            "faults_gate_on": lambda t, soc: np.where(gate[:, t], 0, act_dirty[:, t])}
    out = {"weeks": weeks, "homes": len(homes), "corrupted_time_pct": round(100 * float(mask[:, lo:hi].mean()), 1),
           "time_in_safe_mode_pct": round(100 * float(gate.mean()), 1), "results": {}}
    for name, pol in runs.items():
        r = sim.summarise(sim.rollout(pol, L, S, P, K), L, S, P, K)
        out["results"][name] = {k: round(r[k], 2) for k in ("bill_saving_per_home_year", "objective_gain_per_home_year", "evening_peak_kw_per_home_after", "mean_evening_import_kw_after")}
    g = out["results"]
    out["gate_value_per_home_year"] = round(g["faults_gate_on"]["objective_gain_per_home_year"] - g["faults_gate_off"]["objective_gain_per_home_year"], 2)
    (ROOT / "reports" / "gating.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=52)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    print(json.dumps(main(args.weeks, args.threads, args.workers), indent=1))
