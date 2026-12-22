"""M1 forecaster: build panels, train the TFTs, load them for inference."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .data import INDEX, PROCESSED, ROOT, TRAIN_END, VALID_END
from .features import ENC, HOR, KNOWN, Panel, from_relative, known_features, to_relative
from .tft import TFT, pinball

ART = Path(os.environ.get("GRIDMIND_ARTIFACTS", ROOT / "artifacts"))
CUT_TRAIN, CUT_VALID = int(INDEX.searchsorted(TRAIN_END, "right")), int(INDEX.searchsorted(VALID_END, "right"))
DEMAND_SCALE = 10_000.0
N_TEST, N_TRAIN = 30, 60  # dispatch back-test homes and agent-training homes never overlap


def load_arrays() -> dict[str, np.ndarray]:
    with np.load(PROCESSED / "homes.npz") as z:
        return {k: z[k] for k in z.files}


def fleet_split(a) -> tuple[np.ndarray, np.ndarray]:
    ok = np.flatnonzero(~np.isnan(a["load"]).any(1) & ~np.isnan(a["solar"]).any(1))
    ids = np.random.default_rng(7).permutation(ok)
    return np.sort(ids[:N_TEST]), np.sort(ids[N_TEST:N_TEST + N_TRAIN])


def home_panel(a: dict) -> tuple[Panel, np.ndarray]:
    """Solar is divided by panel size, load by the home's mean load in the TRAINING year only."""
    scale = np.nanmean(a["load"][:, :CUT_TRAIN], 1).astype(np.float32)
    y = np.stack([a["solar"] / a["kwp"][:, None], a["load"] / scale[:, None]], -1)
    known = np.stack([known_features(INDEX, w) for w in a["weather"]])
    static = np.stack([np.log1p(a["kwp"]), np.log(scale)], -1)
    return Panel(y, known, a["site"], static), scale


def price_panel(a: dict) -> Panel:
    y = np.stack([a["price"], a["demand"] / DEMAND_SCALE], -1)[None]
    known = known_features(INDEX, a["weather"][-1])[None]  # last site is Sydney
    return Panel(y, known, np.zeros(1, int), np.zeros((1, 2), np.float32), relative=True)


def normal_target(target, level, relative):
    if not relative:
        return target
    out = target.copy()
    out[..., 0] = to_relative(out[..., 0], level[:, None])
    return out


def sample(panel: Panel, rng, lo: int, hi: int, n: int):
    """Random windows whose whole horizon lies in [lo, hi); windows with missing targets are redrawn."""
    s, o = rng.integers(0, len(panel.y), 2 * n), rng.integers(max(lo, ENC), hi - HOR, 2 * n)
    ok = ~np.isnan(panel.y[s, o]).any(1) & ~np.isnan(panel.y[s, o + HOR - 1]).any(1)
    s, o = s[ok][:n], o[ok][:n]
    enc, dec, st, level, tgt = panel.windows(s, o)
    tgt = np.nan_to_num(normal_target(tgt, level, panel.relative))
    return [torch.from_numpy(x) for x in (enc, dec, st, tgt.astype(np.float32))]


def fit(model: TFT, panel: Panel, lo, cut, hi, *, minutes, batch=64, lr=2e-3, seed=0, patience=8, every=100, log=print):
    """Train on [lo, cut), early-stop on [cut, hi). Best weights are restored."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vx = sample(panel, np.random.default_rng(123), cut, hi, 768)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    best, best_state, bad, step, t0, history = np.inf, None, 0, 0, time.time(), []
    while bad < patience and time.time() - t0 < minutes * 60:
        model.train()
        for _ in range(every):
            enc, dec, st, tgt = sample(panel, rng, lo, cut, batch)
            loss = pinball(model(enc, dec, st), tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        val = float(np.mean([pinball(p, t).item() for p, t in
                             ((predict_t(model, *[v[i:i + 256] for v in vx[:3]]), vx[3][i:i + 256]) for i in range(0, 768, 256))]))
        history.append(round(val, 5))
        log(f"step {step} valid pinball {val:.5f} {time.time() - t0:.0f}s", flush=True)
        if val < best - 1e-5:
            best, bad, best_state = val, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad % 3 == 0:
                for g in opt.param_groups:
                    g["lr"] *= 0.5
    model.load_state_dict(best_state)
    return {"valid_pinball": best, "steps": step, "minutes": round((time.time() - t0) / 60, 1),
            "stopped": "early" if bad >= patience else "time limit", "history": history}


@torch.inference_mode()
def predict_t(model, enc, dec, st):
    model.eval()
    return model(enc, dec, st)


def predict(model: TFT, enc, dec, st, level, relative: bool, batch=256) -> np.ndarray:
    """Returns [B, 96, 2, 3] in panel units (price in $/MWh)."""
    parts = [predict_t(model, *(torch.from_numpy(x[i:i + batch]) for x in (enc, dec, st))).numpy()
             for i in range(0, len(enc), batch)]
    out = np.concatenate(parts)
    if relative:
        out[:, :, 0] = from_relative(out[:, :, 0], level[:, None, None])
        out[:, :, 1] = np.maximum(out[:, :, 1], 0)
        return out
    return np.maximum(out, 0)


def save(model: TFT, name: str, meta: dict) -> None:
    ART.mkdir(exist_ok=True)
    torch.save({"cfg": model.cfg, "state": model.state_dict()}, ART / f"{name}.pt")
    (ART / f"{name}.json").write_text(json.dumps(meta, indent=2))


def load(name: str) -> TFT:
    blob = torch.load(ART / f"{name}.pt", weights_only=True)
    model = TFT(**blob["cfg"])
    model.load_state_dict(blob["state"])
    return model.eval()


def new_model(d=32, drop=0.1) -> TFT:
    return TFT(len(KNOWN) + 2, len(KNOWN) + 4, 2, 2, d=d, drop=drop)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["home", "price"])
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="continue from the saved weights at a lower learning rate")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    arrays = load_arrays()
    panel = home_panel(arrays)[0] if args.which == "home" else price_panel(arrays)
    model = load(f"tft_{args.which}") if args.resume else new_model(drop=0.1 if args.which == "home" else 0.25)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    meta = fit(model, panel, 0, CUT_TRAIN, CUT_VALID, minutes=args.minutes, seed=int(args.resume), lr=1.2e-3 if args.resume else 2e-3)
    save(model, f"tft_{args.which}", meta | {"train_end": str(TRAIN_END), "valid_end": str(VALID_END)})
    print({k: v for k, v in meta.items() if k != "history"})
