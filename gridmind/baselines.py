"""Seasonal-naive and XGBoost baselines using exactly the same inputs as the TFT."""
from __future__ import annotations

import argparse

import numpy as np
import xgboost as xgb

from .features import HOR, QUANTILES, Panel, from_relative
from .forecast import ART, CUT_TRAIN, CUT_VALID, home_panel, load_arrays, price_panel, sample


def tabular(enc, dec, st, channel: int) -> np.ndarray:
    """One row per (window, horizon step)."""
    B, H = len(enc), HOR
    y = enc[:, :, -2 + channel]
    context = np.stack([y[:, -1], y[:, -3:].mean(1), y[:, -24:].mean(1), y.mean(1), y.std(1)], -1)
    context = np.concatenate([context, st], -1)
    step = np.broadcast_to(np.arange(H, dtype=np.float32)[None, :, None], (B, H, 1))
    return np.concatenate([dec, np.broadcast_to(context[:, None], (B, H, context.shape[1])), step], -1).reshape(B * H, -1)


def train(panel: Panel, name: str, threads: int, windows: int = 9000, rounds: int = 500) -> None:
    rng = np.random.default_rng(0)
    tr = [x.numpy() for x in sample(panel, rng, 0, CUT_TRAIN, windows)]
    va = [x.numpy() for x in sample(panel, rng, CUT_TRAIN, CUT_VALID, 1200)]
    pick = rng.random((windows, HOR)) < 0.5  # neighbouring horizon steps are near-duplicates
    for channel in ((0, 1) if name == "home" else (0,)):
        x = tabular(*tr[:3], channel)[pick.ravel()]
        dtrain = xgb.QuantileDMatrix(x, tr[3][..., channel].ravel()[pick.ravel()], nthread=threads, max_bin=128)
        dvalid = xgb.QuantileDMatrix(tabular(*va[:3], channel), va[3][..., channel].ravel(), ref=dtrain, nthread=threads, max_bin=128)
        params = dict(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES), learning_rate=0.08, max_depth=7,
                      min_child_weight=50, subsample=0.8, colsample_bytree=0.8, tree_method="hist", nthread=threads, seed=0, max_bin=128)
        model = xgb.train(params, dtrain, rounds, [(dvalid, "valid")], early_stopping_rounds=30, verbose_eval=100)
        model = model[: model.best_iteration + 1]
        model.save_model(ART / f"xgb_{name}_{channel}.ubj")
        print(name, channel, "trees", model.num_boosted_rounds(), flush=True)


def seasonal_naive(dec, level, relative: bool, channel: int) -> np.ndarray:
    """Same time last week."""
    y = dec[:, :, -4 + channel]
    return from_relative(y, level[:, None]) if relative else y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["home", "price"])
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    a = load_arrays()
    panel = home_panel(a)[0] if args.which == "home" else price_panel(a)
    train(panel, args.which, args.threads)
