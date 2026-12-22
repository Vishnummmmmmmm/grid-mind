"""M2: LSTM autoencoder + forecast residuals -> ok / fault / suspected tampering."""
from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score
from torch import nn

from . import forecast
from .data import INDEX, ROOT
from .features import ENC, HOR
from .forecast import ART, CUT_TRAIN, CUT_VALID

DAY = 48
FAULTS = ("flat_line", "inverter_trip", "spikes", "clock_shift", "meter_bypass")
CLASSES = ("ok", "fault", "tampering")
ELAPSED = (2, 6, 12, 24, 48, 96)  # half-hours since the fault began
FEATURES = ("ae_solar", "ae_load", "ae_solar_max", "ae_load_max", "resid_solar", "resid_load", "bias_solar", "bias_load",
            "bias_load_last6h", "outside_band_solar", "outside_band_load", "load_vs_week", "load_vs_week_last6h",
            "solar_per_sun", "solar_per_sun_last6h", "solar_per_sun_vs_week", "repeat_run", "max_jump", "load_shape_corr",
            "solar_shape_corr")


class Autoencoder(nn.Module):
    """Reconstructs one day of [solar, load] given sun and time of day, through a small bottleneck."""

    def __init__(self, d=32, latent=8, ctx=3):
        super().__init__()
        self.enc, self.dec = nn.LSTM(2 + ctx, d, batch_first=True), nn.LSTM(latent + ctx, d, batch_first=True)
        self.z, self.out = nn.Linear(d, latent), nn.Linear(d, 2)

    def forward(self, x, ctx):
        z = self.z(self.enc(torch.cat([x, ctx], -1))[0][:, -1])
        return self.out(self.dec(torch.cat([z[:, None].expand(-1, x.shape[1], -1), ctx], -1))[0])


def context(known):  # ghi, hour_sin, hour_cos
    return known[..., [1, 3, 4]]


def longest_repeat(load: np.ndarray) -> np.ndarray:
    same = (np.abs(np.diff(load, axis=1)) < 1e-6) & (load[:, 1:] > 1e-3)
    run = best = np.zeros(len(load))
    for t in range(same.shape[1]):
        run = np.where(same[:, t], run + 1, 0)
        best = np.maximum(best, run)
    return best


def corr(a, b):
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.sqrt((a**2).sum(1) * (b**2).sum(1)) + 1e-6)


@torch.inference_mode()
def features(ae: Autoencoder, week: np.ndarray, day: np.ndarray, known_week, known_day, band: np.ndarray) -> np.ndarray:
    """week [B,336,2] history before the day, day [B,48,2], band [B,48,2,3] = M1 forecast made at the day's start."""
    x = np.clip(day, 0, 20)
    ae.eval()
    err = np.abs(ae(torch.from_numpy(x).float(), torch.from_numpy(context(known_day)).float()).numpy() - x)
    mid, res = band[..., 1], day - band[..., 1]
    outside = ((day < band[..., 0]) | (day > band[..., 2])).mean(1)
    sun, sun_w = known_day[..., 1], known_week[..., 1]
    typical = week.reshape(len(week), 7, DAY, 2).mean(1)
    per_sun = day[..., 0].sum(1) / (sun.sum(1) + 0.5)
    f = [err[..., 0].mean(1), err[..., 1].mean(1), err[..., 0].max(1), err[..., 1].max(1),
         np.abs(res[..., 0]).mean(1), np.abs(res[..., 1]).mean(1), res[..., 0].mean(1),
         res[..., 1].mean(1) / (mid[..., 1].mean(1) + 0.1), res[:, -12:, 1].mean(1) / (mid[:, -12:, 1].mean(1) + 0.1),
         outside[:, 0], outside[:, 1],
         day[..., 1].mean(1) / (typical[..., 1].mean(1) + 0.05), day[:, -12:, 1].mean(1) / (typical[:, -12:, 1].mean(1) + 0.05),
         per_sun, day[:, -12:, 0].sum(1) / (sun[:, -12:].sum(1) + 0.5),
         per_sun / (week[..., 0].sum(1) / (sun_w.sum(1) + 0.5) + 1e-3),
         longest_repeat(day[..., 1]), np.abs(np.diff(day[..., 1], axis=1)).max(1),
         corr(day[..., 1], typical[..., 1]), corr(day[..., 0], sun)]
    return np.stack(f, -1).astype(np.float32)


def solar_is_dead(solar_per_kwp: np.ndarray, sun: np.ndarray) -> np.ndarray:
    """[B, time] covering whole days: practically no output although there was real sunshine.

    The learned detector compares with the last week, so it stops noticing a failure older than that. This does not.
    """
    light = sun.sum(1)
    return (light > 2 * solar_per_kwp.shape[1] / DAY) & (np.nansum(solar_per_kwp, 1) < 0.005 * light)


def inject(series: np.ndarray, kind: np.ndarray, elapsed: np.ndarray, sun: np.ndarray, rng) -> np.ndarray:
    """Corrupt [B,T,2] (solar, load) from T-elapsed onwards. sun is used only to keep trips on daylight."""
    out, T = series.copy(), series.shape[1]
    for i, (k, e) in enumerate(zip(kind, elapsed)):
        a = T - e
        if k == "flat_line":
            out[i, a:, 1] = out[i, a - 1, 1] + 0.01
        elif k == "inverter_trip":
            out[i, a:, 0] = 0
        elif k == "spikes":
            n = max(1, e // 8)
            out[i, rng.integers(a, T, n), rng.integers(0, 2, n)] += rng.uniform(5, 15, n)
        elif k == "clock_shift":
            shift = int(rng.integers(4, 13)) * int(rng.choice([-1, 1]))
            out[i, a:] = np.roll(series[i], shift, 0)[a:]
        elif k == "meter_bypass":
            out[i, a:, 1] *= rng.uniform(0.4, 0.7)
    return out


def make_set(panel, tft, ae, lo: int, hi: int, n_ok: int, n_each: int, seed: int):
    """Balanced-by-fault test windows. The fault also contaminates history when it began before the day."""
    rng = np.random.default_rng(seed)
    kind = np.array(["ok"] * n_ok + [f for f in FAULTS for _ in range(n_each)])
    elapsed = np.where(kind == "ok", 0, rng.choice(ELAPSED, len(kind)))
    need = ENC + DAY
    s, end = rng.integers(0, len(panel.y), len(kind)), rng.integers(max(lo, need), hi, len(kind))
    # An inverter trip at night is invisible and harmless: only score trips that covered daylight.
    for i in np.flatnonzero(kind == "inverter_trip"):
        while panel.known[panel.site[s[i]], end[i] - elapsed[i]:end[i], 1].sum() < 0.6:
            end[i] = rng.integers(max(lo, need), hi)
    t = end[:, None] + np.arange(-need, 0)
    clean = np.nan_to_num(panel.y[s[:, None], t])
    known_all = panel.known[panel.site[s][:, None], end[:, None] + np.arange(-need, HOR - DAY)]
    bad = inject(clean, kind, elapsed, known_all[:, :need, 1], rng)
    X, _ = score_windows(panel.static[s], tft, ae, bad, known_all)
    return X, kind, elapsed


def score_windows(static, tft, ae, hist, known):
    """hist [B,384,2] ending now; known [B,432,F] covering the same week plus the 48 h after its start day."""
    from .features import make_inputs
    week, day = hist[:, :ENC], hist[:, ENC:]
    enc, dec, st, level = make_inputs(week, known, static, False)
    band = forecast.predict(tft, enc, dec, st, level, False)[:, :DAY]
    return features(ae, week, day, known[:, :ENC], known[:, ENC:ENC + DAY], band), band


def label(kind):
    return np.where(kind == "ok", 0, np.where(kind == "meter_bypass", 2, 1))


def train_ae(panel, minutes, log=print) -> Autoencoder:
    torch.manual_seed(0)
    rng, ae = np.random.default_rng(0), Autoencoder()
    opt = torch.optim.Adam(ae.parameters(), 3e-3)

    def batch(lo, hi, n, r):
        s, o = r.integers(0, len(panel.y), n), r.integers(lo, hi - DAY, n)
        t = o[:, None] + np.arange(DAY)
        return (torch.from_numpy(np.nan_to_num(panel.y[s[:, None], t])).float(),
                torch.from_numpy(context(panel.known[panel.site[s][:, None], t])).float())

    vx, vc = batch(CUT_TRAIN, CUT_VALID, 4000, np.random.default_rng(1))
    best, state, bad, t0 = np.inf, None, 0, time.time()
    while bad < 6 and time.time() - t0 < minutes * 60:
        ae.train()
        for _ in range(150):
            x, c = batch(0, CUT_TRAIN, 256, rng)
            loss = (ae(x, c) - x).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.inference_mode():
            val = (ae(vx, vc) - vx).abs().mean().item()
        log(f"autoencoder valid MAE {val:.4f} {time.time() - t0:.0f}s", flush=True)
        if val < best - 1e-4:
            best, bad, state = val, 0, {k: v.clone() for k, v in ae.state_dict().items()}
        else:
            bad += 1
    ae.load_state_dict(state)
    return ae.eval()


def evaluate(score, kind, elapsed, threshold, predicted=None) -> dict:
    flag, sick = score > threshold, kind != "ok"
    tp, fp = (flag & sick).sum(), (flag & ~sick).sum()
    precision, recall = tp / max(tp + fp, 1), (flag & sick).sum() / sick.sum()
    out = {"f1": 2 * precision * recall / max(precision + recall, 1e-9), "precision": precision, "recall": recall,
           "false_alarm_rate_pct": 100 * fp / (~sick).sum(), "average_precision": average_precision_score(sick, score),
           "detected_pct_by_fault": {f: 100 * flag[kind == f].mean() for f in FAULTS},
           "detected_pct_by_hours_since_onset": {f"{e / 2:g}h": 100 * flag[elapsed == e].mean() for e in ELAPSED}}
    if predicted is not None:
        hit = flag & sick
        out["right_type_when_flagged_pct"] = 100 * (predicted[hit] == label(kind)[hit]).mean()
    return {k: ({a: round(float(b), 1) for a, b in v.items()} if isinstance(v, dict) else round(float(v), 4)) for k, v in out.items()}


def main(minutes: float, threads: int) -> dict:
    torch.set_num_threads(threads)
    panel, _ = forecast.home_panel(forecast.load_arrays())
    tft = forecast.load("tft_home")
    ae = train_ae(panel, minutes)
    # Classifier: Jul-Oct 2011. Threshold: Nov-Dec 2011, clean windows only. Test: 2012 onwards.
    split = CUT_TRAIN + int((CUT_VALID - CUT_TRAIN) * 2 / 3)
    Xtr, ktr, _ = make_set(panel, tft, ae, CUT_TRAIN, split, 4000, 800, 1)
    Xca, _, _ = make_set(panel, tft, ae, split, CUT_VALID, 4000, 0, 2)
    Xte, kte, ete = make_set(panel, tft, ae, CUT_VALID, len(INDEX) - HOR, 5000, 600, 3)
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
    clf.fit(Xtr, label(ktr))

    def risk(X):
        return 1 - clf.predict_proba(X)[:, 0]

    threshold = float(np.quantile(risk(Xca), 0.99))
    P = clf.predict_proba(Xte)
    result = {"model": evaluate(1 - P[:, 0], kte, ete, threshold, 1 + P[:, 1:].argmax(1))}
    iso = IsolationForest(n_estimators=300, random_state=0, n_jobs=threads).fit(Xtr[ktr == "ok"])
    result["isolation_forest"] = evaluate(-iso.score_samples(Xte), kte, ete, np.quantile(-iso.score_samples(Xca), 0.99))
    cols = [FEATURES.index(c) for c in ("load_vs_week", "solar_per_sun_vs_week", "max_jump")]
    mu, sd = Xtr[ktr == "ok"][:, cols].mean(0), Xtr[ktr == "ok"][:, cols].std(0)

    def z(X):
        return np.abs((X[:, cols] - mu) / sd).max(1)

    result["z_score"] = evaluate(z(Xte), kte, ete, np.quantile(z(Xca), 0.99))
    result["autoencoder_only"] = evaluate(Xte[:, :2].sum(1), kte, ete, np.quantile(Xca[:, :2].sum(1), 0.99))
    result["threshold"], result["test_windows"] = threshold, len(kte)
    with open(ART / "anomaly.pkl", "wb") as f:
        pickle.dump({"ae": {k: v.numpy() for k, v in ae.state_dict().items()}, "clf": clf, "threshold": threshold}, f)
    (ROOT / "reports" / "anomaly.json").write_text(json.dumps(result, indent=2))
    return result


def load():
    with open(ART / "anomaly.pkl", "rb") as f:  # our own artifact, hash-checked by registry.verify()
        blob = pickle.load(f)
    ae = Autoencoder()
    ae.load_state_dict({k: torch.from_numpy(v) for k, v in blob["ae"].items()})
    return ae.eval(), blob["clf"], blob["threshold"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=4)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    print(json.dumps(main(args.minutes, args.threads), indent=1))
