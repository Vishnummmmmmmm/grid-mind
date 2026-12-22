"""Feed real historical readings through the live system, half-hour by half-hour (demo and end-to-end test).

Faults can be injected so the health check has something to catch.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import store as db
from .config import Settings
from .data import INDEX, PROCESSED
from .engine import HISTORY, Engine
from .features import HOR
from .forecast import fleet_split, home_panel, load_arrays


def seed(store: db.Store, start: str, steps: int, homes: int, faults: bool) -> list[pd.Timestamp]:
    """Load history before `start` and return the half-hours to replay together with their data writer."""
    a = load_arrays()
    _, scale = home_panel(a)
    pick = fleet_split(a)[0][:homes]
    names = ["central_coast", "hunter", "sydney"]
    first = INDEX.get_loc(pd.Timestamp(start))
    lo, hi = first - HISTORY - 1, first + steps
    load, solar = a["load"][pick].copy(), a["solar"][pick].copy()
    if faults and homes >= 4:
        load[1, first + 20:first + 80] = load[1, first + 20]
        solar[2, first + 30:first + 90] = 0
        load[3, first + 10:first + 14] = 40
    sites = sorted({names[a["site"][h]] for h in pick} | {"sydney"})
    store.upsert(db.HOMES, [dict(home_id=int(a["home"][h]), kwp=float(a["kwp"][h]), mean_load=float(scale[h]), site=names[a["site"][h]]) for h in pick])
    stamp = [t.to_pydatetime() for t in INDEX]
    store.upsert(db.WEATHER, [dict(site=s, ts=stamp[t], temp=float(w[0]), ghi=float(w[1]), cloud=float(w[2])) for s in sites
                              for t, w in zip(range(lo, min(hi + HOR, len(INDEX))), a["weather"][names.index(s), lo:hi + HOR])])

    def write(t0, t1):
        store.upsert(db.TELEMETRY, [dict(home_id=int(a["home"][h]), ts=stamp[t], load=float(load[i, t]), solar=float(solar[i, t]))
                                    for t in range(t0, t1) for i, h in enumerate(pick)])
        store.upsert(db.MARKET, [dict(ts=stamp[t], price=float(a["price"][t]), demand=float(a["demand"][t])) for t in range(t0, t1)])
    write(lo, first)
    return [(INDEX[t], lambda t=t: write(t, t + 1)) for t in range(first, hi)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--database-url", default=Settings.model_fields["database_url"].default)
    ap.add_argument("--start", default="2013-01-14 00:30")
    ap.add_argument("--steps", type=int, default=144)
    ap.add_argument("--homes", type=int, default=30)
    ap.add_argument("--controller", default="milp")
    ap.add_argument("--no-faults", action="store_true")
    args = ap.parse_args()
    if not (PROCESSED / "homes.npz").exists():
        raise SystemExit("run `python -m gridmind.data` first")
    store = db.Store(args.database_url)
    todo = seed(store, args.start, args.steps, args.homes, not args.no_faults)
    engine, took = Engine(store, args.controller), []
    for now, push in todo:
        push()
        out = engine.cycle(now)
        took.append(out["seconds"])
        if len(took) % 24 == 0:
            print(now, f"controlled {out['controlled']}/{out['homes']}", out["controller"], f"{np.mean(took):.2f}s per cycle", flush=True)


if __name__ == "__main__":
    main()
