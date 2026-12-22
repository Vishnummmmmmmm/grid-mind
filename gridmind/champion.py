"""Picks the forecaster used in production, per target, on the validation period (Jul-Dec 2011) only.

Candidates: the TFT, XGBoost, and their average. The test period plays no part in the choice.
"""
from __future__ import annotations

import json

import numpy as np
import torch
import xgboost as xgb

from . import baselines, forecast
from .features import HOR, from_relative, to_relative

TARGETS = {"home": ("solar", "load"), "price": ("price",)}
CANDIDATES = ("tft", "xgboost", "average")


class Forecaster:
    def __init__(self, choice: dict[str, str] | None = None, threads: int = 2):
        self.choice = choice or json.loads((forecast.ART / "champion.json").read_text())["choice"]
        self.tft = {k: forecast.load(f"tft_{k}") for k in TARGETS}
        self.xgb = {(k, c): xgb.Booster({"nthread": threads}, model_file=forecast.ART / f"xgb_{k}_{c}.ubj") for k, names in TARGETS.items() for c in range(len(names))}

    def candidates(self, which, channel, enc, dec, st, tft_out, level) -> dict[str, np.ndarray]:
        """All in panel units (price in $/MWh)."""
        relative = which == "price"
        x = np.sort(self.xgb[which, channel].inplace_predict(baselines.tabular(enc, dec, st, channel)).reshape(len(enc), HOR, 3), -1)
        t = tft_out[:, :, channel]
        if relative:  # average on the model's own scale so a spike cannot dominate
            lv = level[:, None, None]
            return {"tft": t, "xgboost": from_relative(x, lv), "average": from_relative((x + to_relative(t, lv)) / 2, lv)}
        x = np.maximum(x, 0)
        return {"tft": t, "xgboost": x, "average": (x + t) / 2}

    def predict(self, which: str, enc, dec, st, level, batch: int = 512) -> np.ndarray:
        """[B, 96, 2, 3]; for price only channel 0 is meaningful."""
        parts = []
        for i in range(0, len(enc), batch):
            e, d, s, lv = (v[i:i + batch] for v in (enc, dec, st, level))
            out = forecast.predict(self.tft[which], e, d, s, lv, which == "price")
            for c, name in enumerate(TARGETS[which]):
                if self.choice[name] != "tft":
                    out[:, :, c] = self.candidates(which, c, e, d, s, out, lv)[self.choice[name]]
            parts.append(out)
        return np.concatenate(parts)


def select() -> dict:
    torch.set_num_threads(4)
    a = forecast.load_arrays()
    f = Forecaster({n: "tft" for names in TARGETS.values() for n in names}, threads=4)
    result: dict = {"choice": {}, "validation_pinball": {}}
    for which, names in TARGETS.items():
        panel = forecast.home_panel(a)[0] if which == "home" else forecast.price_panel(a)
        rng = np.random.default_rng(99)
        n = 3000 if which == "home" else 1500
        s, o = rng.integers(0, len(panel.y), n), rng.integers(forecast.CUT_TRAIN, forecast.CUT_VALID - HOR, n)
        enc, dec, st, level, y = panel.windows(s, o)
        tft = forecast.predict(f.tft[which], enc, dec, st, level, panel.relative)
        for c, name in enumerate(names):
            truth = y[..., c, None]
            q = np.array([0.1, 0.5, 0.9])
            loss = {k: float(np.nanmean(np.maximum(q * (truth - p), (q - 1) * (truth - p)))) for k, p in f.candidates(which, c, enc, dec, st, tft, level).items()}
            result["validation_pinball"][name] = {k: round(v, 5) for k, v in loss.items()}
            result["choice"][name] = min(loss, key=loss.get)
    (forecast.ART / "champion.json").write_text(json.dumps(result, indent=2), newline="\n")  # hashed at release, so the bytes must not depend on the platform
    return result


if __name__ == "__main__":
    print(json.dumps(select(), indent=1))
