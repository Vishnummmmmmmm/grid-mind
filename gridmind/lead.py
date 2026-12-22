"""External check on LEAD: real meters from commercial buildings with human-labelled anomalies.

M2 itself needs solar and weather, so this evaluates its method (autoencoder reconstruction error on a normalised day)
against the same simple baselines, on buildings never used for training. Scores are per building-day.
"""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import nn

from .data import RAW, ROOT


class DayAE(nn.Module):
    def __init__(self, d=32, z=6):
        super().__init__()
        self.enc, self.dec = nn.LSTM(3, d, batch_first=True), nn.LSTM(z + 2, d, batch_first=True)
        self.z, self.out = nn.Linear(d, z), nn.Linear(d, 1)
        h = torch.arange(24) * 2 * np.pi / 24
        self.register_buffer("clock", torch.stack([h.sin(), h.cos()], -1).float())

    def forward(self, x):
        c = self.clock.expand(len(x), -1, -1)
        z = self.z(self.enc(torch.cat([x[..., None], c], -1))[0][:, -1])
        return self.out(self.dec(torch.cat([z[:, None].expand(-1, 24, -1), c], -1))[0])[..., 0]


def main() -> dict:
    torch.set_num_threads(3)
    torch.manual_seed(0)
    with zipfile.ZipFile(next((RAW / "lead").glob("*.zip"))) as z, z.open(z.namelist()[0]) as f:
        df = pd.read_csv(f, parse_dates=["timestamp"])
    p = df.pivot(index="timestamp", columns="building_id", values=["meter_reading", "anomaly"]).asfreq("1h")
    x, a = p["meter_reading"].to_numpy(np.float32).T, p["anomaly"].fillna(0).to_numpy().T
    days = x.shape[1] // 24
    x, a = x[:, : days * 24], a[:, : days * 24]
    med = np.nanmedian(np.where(x > 0, x, np.nan), 1, keepdims=True)
    x = np.log1p(np.clip(x / med, 0, 50)).reshape(len(x), days, 24)
    lab, full = a.reshape(len(a), days, 24).max(2) > 0, ~np.isnan(x).any(2)
    b = np.random.default_rng(0).permutation(len(x))
    parts = {"train": b[: len(b) // 2], "valid": b[len(b) // 2: int(len(b) * 0.7)], "test": b[int(len(b) * 0.7):]}

    def take(name):
        m = full[parts[name]]
        return x[parts[name]][m], lab[parts[name]][m]

    (xt, yt), (xv, yv), (xe, ye) = map(take, parts)
    clean = torch.from_numpy(xt[~yt])
    ae = DayAE()
    opt = torch.optim.Adam(ae.parameters(), 4e-3)
    for _ in range(900):
        batch = clean[torch.randint(0, len(clean), (256,))]
        loss = (ae(batch) - batch).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    ae.eval()

    def ae_score(v):
        with torch.inference_mode():
            t = torch.from_numpy(v)
            return (ae(t) - t).abs().max(1).values.numpy()

    iso = IsolationForest(n_estimators=200, random_state=0).fit(xt[~yt])
    mu, sd = xt[~yt].mean(0), xt[~yt].std(0)
    out = {"test_buildings": len(parts["test"]), "test_days": len(ye), "anomalous_days_pct": round(100 * float(ye.mean()), 2)}
    scorers = {"lstm_autoencoder": ae_score, "isolation_forest": lambda v: -iso.score_samples(v), "z_score": lambda v: np.abs((v - mu) / sd).max(1)}
    for name, fn in scorers.items():
        sv, se = fn(xv), fn(xe)
        cuts = np.quantile(sv, np.linspace(0.8, 0.999, 60))
        best = max(cuts, key=lambda c: f1_score(yv, sv > c))
        out[name] = {"average_precision": round(average_precision_score(ye, se), 3),
                     "roc_auc": round(roc_auc_score(ye, se), 3), "f1": round(f1_score(ye, se > best), 3)}
    (ROOT / "reports" / "lead.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
