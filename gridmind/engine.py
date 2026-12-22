"""The live 30-minute cycle: settle -> forecast (M1) -> health check (M2) -> dispatch (M3)."""
from __future__ import annotations

import logging
import threading
import time

import numpy as np
import pandas as pd
import sqlalchemy as sa

from . import anomaly, forecast, registry, sim, store as db
from .champion import Forecaster
from .features import ENC, HOR, known_features, make_inputs
from .optimise import schedule

log = logging.getLogger("gridmind")
STEP = pd.Timedelta("30min")
HISTORY = ENC + anomaly.DAY
RELEASE_AFTER = 12      # clean half-hours before a flagged home is controlled again
MIN_COVERAGE = 0.9      # share of the last week that must be present
LIMITS = {"load": (0.0, 25.0), "solar": (0.0, 12.0)}  # kWh per half-hour, physical plausibility
CHUNK = 50              # homes per optimiser call


class NotReady(RuntimeError):
    """Not enough data to run a cycle."""


class Engine:
    def __init__(self, store: db.Store, controller: str = "milp", max_staleness_minutes: int = 90):
        self.manifest = registry.verify()
        self.store, self.controller = store, controller
        self.max_stale = pd.Timedelta(minutes=max_staleness_minutes)
        self.m1 = Forecaster()
        self.ae, self.clf, self.threshold = anomaly.load()
        self.agent = None
        if controller == "ppo":
            from stable_baselines3 import PPO
            self.agent = PPO.load(forecast.ART / "agent", device="cpu")
        self.lock = threading.Lock()

    # ---- data access ----
    def _known(self, sites: list[str], index: pd.DatetimeIndex) -> np.ndarray:
        """Weather and calendar per site. Hours without a weather forecast reuse the day before."""
        w = self.store.panel(db.WEATHER, "site", sites, ["temp", "ghi", "cloud"], index)
        for t in range(48, len(index)):
            gap = np.isnan(w[:, t])
            if gap.any():
                w[:, t][gap] = w[:, t - 48][gap]
        if np.isnan(w).any():
            raise NotReady("weather history is incomplete")
        return np.stack([known_features(index, x) for x in w])

    def context(self, now: pd.Timestamp) -> dict:
        homes = self.store.homes()
        if homes.empty:
            raise NotReady("no homes registered")
        index = pd.date_range(now - (HISTORY - 1) * STEP, now + HOR * STEP, freq=STEP)
        past = index[:HISTORY]
        sites = sorted(homes["site"].unique())
        raw = self.store.panel(db.TELEMETRY, "home_id", list(homes["home_id"]), ["solar", "load"], past)
        market = self.store.panel(db.MARKET, None, [0], ["price", "demand"], past)
        if np.isnan(market).mean() > 1 - MIN_COVERAGE:
            raise NotReady("market history is incomplete")
        scale = homes[["kwp", "mean_load"]].to_numpy(np.float32)
        return dict(now=now, homes=homes, index=index, raw=raw, y=raw / scale[:, None], scale=scale, market=market,
                    site=homes["site"].map(sites.index).to_numpy(), known=self._known(sites, index),
                    static=np.stack([np.log1p(scale[:, 0]), np.log(scale[:, 1])], -1), sites=sites)

    # ---- models ----
    def forecast(self, c: dict) -> tuple[np.ndarray, np.ndarray]:
        """Home bands [home, 96, 2, 3] in kWh per half-hour, price bands [96, 3] in $/MWh."""
        known = c["known"][c["site"]][:, anomaly.DAY:]
        enc, dec, st, level = make_inputs(c["y"][:, anomaly.DAY:], known, c["static"], False)
        home = self.m1.predict("home", enc, dec, st, level) * c["scale"][:, None, :, None]
        m = c["market"][:, anomaly.DAY:].copy()
        m[..., 1] /= forecast.DEMAND_SCALE
        site = c["sites"].index("sydney") if "sydney" in c["sites"] else 0
        enc, dec, st, level = make_inputs(m, c["known"][site:site + 1, anomaly.DAY:], np.zeros((1, 2), np.float32), True)
        return home, self.m1.predict("price", enc, dec, st, level)[0, :, 0]

    def health(self, c: dict) -> pd.DataFrame:
        raw, now, n = c["raw"], c["now"], len(c["homes"])
        status, reason, score = np.full(n, "ok", object), np.full(n, "", object), np.zeros(n)
        known = c["known"][c["site"]][:, :ENC + HOR]
        X, _ = anomaly.score_windows(c["static"], self.m1.tft["home"], self.ae, np.nan_to_num(c["y"]), known)
        p = self.clf.predict_proba(X)
        score = 1 - p[:, 0]
        hit = score > self.threshold
        status[hit] = np.array(["fault", "tampering"], object)[p[hit, 1:].argmax(1)]
        reason[hit] = "unusual pattern"
        dead = anomaly.solar_is_dead(np.nan_to_num(c["y"][:, -2 * anomaly.DAY:, 0]), known[:, HISTORY - 2 * anomaly.DAY:HISTORY, 1])
        status[dead], reason[dead], score[dead] = "fault", "no solar output in two days of sun", 1.0
        lo, hi = np.array([LIMITS["solar"], LIMITS["load"]]).T
        with np.errstate(invalid="ignore"):
            impossible = ((raw[:, -48:] < lo) | (raw[:, -48:] > hi)).any((1, 2))
        status[impossible], reason[impossible], score[impossible] = "fault", "reading outside physical limits", 1.0
        gone = np.isnan(raw).any(2)
        late = gone[:, -max(1, int(self.max_stale / STEP)):].all(1)
        sparse = gone.mean(1) > 1 - MIN_COVERAGE
        status[sparse], reason[sparse] = "no_data", "too many missing readings"
        status[late], reason[late] = "no_data", "telemetry is late"
        return pd.DataFrame({"home_id": c["homes"]["home_id"], "ts": now, "status": status, "score": score, "reason": reason})

    def controllable(self, health: pd.DataFrame, now: pd.Timestamp) -> np.ndarray:
        """A home must be healthy now and have stayed healthy since any recent flag."""
        t = db.HEALTH.c
        since = (now - RELEASE_AFTER * STEP).to_pydatetime()
        recent = self.store.frame(sa.select(t.home_id).where(t.ts > since, t.ts < now.to_pydatetime(), t.status != "ok").distinct())
        return ((health["status"] == "ok") & ~health["home_id"].isin(recent["home_id"])).to_numpy()

    def setpoints(self, c, home, price, soc) -> tuple[np.ndarray, str]:
        future = c["index"][HISTORY:]
        peak, load, solar = sim.peak_mask(future), home[:, :, 1, 1].astype(float), home[:, :, 0, 1].astype(float)
        try:
            if self.agent is not None:
                from .dispatch import agent_action, binned, observe, squash
                now = c["index"].get_loc(c["now"])
                hb = binned(home[:, :48, :, 1]).transpose(0, 2, 1).reshape(len(soc), -1)
                pb = squash(binned(price[None, :48] / 1000)).transpose(0, 2, 1).reshape(1, -1)
                last = np.nan_to_num(c["raw"][:, -1])
                k = c["known"][0, now + 1]
                obs = observe(last[:, 1], last[:, 0], np.nan_to_num(c["market"][0, -1, 0]) / 1000, peak[0], k[3], k[4], hb, pb)
                return agent_action(self.agent, obs, soc), "ppo"
            parts = [schedule(load[i:i + CHUNK], solar[i:i + CHUNK], price[:, 1].astype(float) / 1000, peak, soc[i:i + CHUNK], time_limit=20)[:, 0]
                     for i in range(0, len(soc), CHUNK)]
            return np.concatenate(parts), "milp"
        except Exception:  # never leave the fleet without a plan
            log.exception("controller failed, using the rule-based fallback")
            net = (load[:, 0] - solar[:, 0]) / sim.DT
            return np.where(peak[0], -np.maximum(net, 0), np.maximum(-net, 0)), "rule"

    # ---- bookkeeping ----
    def settle(self, now: pd.Timestamp) -> None:
        """Score earlier setpoints against what really happened and advance state of charge, oldest first."""
        d, t, m, h = db.DISPATCH, db.TELEMETRY, db.MARKET, db.HOMES
        q = (sa.select(d.c.home_id, d.c.ts, d.c.setpoint_kw, d.c.mode, t.c.load, t.c.solar, t.c.soc_kwh.label("reported"), m.c.price, h.c.soc_kwh)
             .join(t, (t.c.home_id == d.c.home_id) & (t.c.ts == d.c.ts)).join(m, m.c.ts == d.c.ts).join(h, h.c.home_id == d.c.home_id)
             .where(d.c.saving.is_(None), d.c.ts <= now.to_pydatetime()).order_by(d.c.ts))
        soc: dict[int, float] = {}
        rows = []
        for ts, g in self.store.frame(q).groupby("ts"):
            peak = sim.peak_mask(pd.DatetimeIndex([ts]))[0]
            start = np.array([soc.get(i, s) for i, s in zip(g["home_id"], g["soc_kwh"])])
            # An impossible reading says nothing about real demand: keep it out of savings and fleet totals.
            real = (g["load"].between(*LIMITS["load"]) & g["solar"].between(*LIMITS["solar"])).to_numpy()
            load, solar = np.where(real, g["load"], 0.0), np.where(real, g["solar"], 0.0)
            r = sim.step(start, g["setpoint_kw"].to_numpy(), load, solar, g["price"].to_numpy() / 1000, peak)
            base = sim.costs(load - solar, 0, g["price"].to_numpy() / 1000, peak)
            saving = np.where(real, base["bill"] - r["bill"], 0.0)
            with_kw, without_kw = (np.where(real, x["grid"] / sim.DT, np.nan) for x in (r, base))
            after = np.where(g["reported"].notna(), g["reported"], r["soc"]).astype(float)
            soc |= dict(zip(g["home_id"].tolist(), after.tolist()))
            rows += [dict(home_id=int(i), ts=ts.to_pydatetime(), setpoint_kw=float(p), mode=mode, saving=float(s),
                          grid_kw=float(a) if ok else None, base_grid_kw=float(b) if ok else None)
                     for i, p, mode, s, a, b, ok in zip(g["home_id"], g["setpoint_kw"], g["mode"], saving, with_kw, without_kw, real)]
        self.store.upsert(db.DISPATCH, rows)
        if soc:
            with self.store.engine.begin() as conn:
                conn.execute(sa.update(h).where(h.c.home_id == sa.bindparam("i")).values(soc_kwh=sa.bindparam("s")),
                             [{"i": i, "s": s} for i, s in soc.items()])

    def cycle(self, now: pd.Timestamp | None = None) -> dict:
        """Run one full cycle. Safe to repeat for the same timestamp."""
        with self.lock:
            t0 = time.perf_counter()
            latest = self.store.latest()
            if latest is None:
                raise NotReady("no market data")
            now = pd.Timestamp(now or latest)
            self.settle(now)
            c = self.context(now)
            home, price = self.forecast(c)
            health = self.health(c)
            ok = self.controllable(health, now)
            soc = c["homes"]["soc_kwh"].to_numpy(float)
            power, mode = np.zeros(len(soc)), "hold"
            if ok.any():
                power[ok], mode = self.setpoints(c, home, price, soc) if ok.all() else self._subset(c, home, price, soc, ok)
            nxt = (now + STEP).to_pydatetime()
            ids = c["homes"]["home_id"].tolist()
            modes = np.where(ok, mode, "safe")
            self.store.upsert(db.HEALTH, [dict(home_id=int(r.home_id), ts=now.to_pydatetime(), status=r.status, score=float(r.score), reason=r.reason)
                                          for r in health.itertuples()])
            self.store.upsert(db.DISPATCH, [dict(home_id=int(i), ts=nxt, setpoint_kw=round(float(p), 3), mode=str(m)) for i, p, m in zip(ids, power, modes)])
            if (now.hour * 2 + now.minute // 30) % 12 == 0:  # keep one forecast every 6 h for accuracy monitoring
                bands = [dict(home_id=int(i), issued=now.to_pydatetime(), bands=b.astype(np.float32).tobytes()) for i, b in zip(ids, home)]
                pb = np.stack([price, np.zeros_like(price)], 1).astype(np.float32)
                self.store.upsert(db.FORECASTS, bands + [dict(home_id=0, issued=now.to_pydatetime(), bands=pb.tobytes())])
            return {"ts": now, "applies_to": pd.Timestamp(nxt), "homes": len(ids), "controlled": int(ok.sum()), "controller": mode,
                    "setpoints": [{"home_id": i, "setpoint_kw": round(float(p), 3), "mode": str(m)} for i, p, m in zip(ids, power, modes)],
                    "seconds": round(time.perf_counter() - t0, 3)}

    def _subset(self, c, home, price, soc, ok):
        s = c | {"raw": c["raw"][ok]}
        return self.setpoints(s, home[ok], price, soc[ok])


def accuracy(store: db.Store, days: int = 7) -> dict:
    """Live forecast error over recent days, for drift detection."""
    latest = store.latest()
    if latest is None:
        return {}
    f, now = db.FORECASTS, pd.Timestamp(latest)
    df = store.frame(sa.select(f).where(f.c.issued >= (now - pd.Timedelta(days=days)).to_pydatetime(), f.c.issued < now.to_pydatetime()))
    if df.empty:
        return {}
    ids = sorted(i for i in df["home_id"].unique() if i)
    index = pd.date_range(pd.Timestamp(df["issued"].min()) + STEP, now, freq=STEP)
    actual = store.panel(db.TELEMETRY, "home_id", ids, ["solar", "load"], index)
    price = store.panel(db.MARKET, None, [0], ["price"], index)[0, :, 0]
    err, size, inside, count = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    row = {h: i for i, h in enumerate(ids)}
    for r in df.itertuples():
        b = np.frombuffer(r.bands, np.float32).reshape(HOR, 2, 3)[:48]
        a = index.get_loc(pd.Timestamp(r.issued) + STEP)
        for ch, y in ([(2, price[a:a + 48])] if r.home_id == 0 else [(0, actual[row[r.home_id], a:a + 48, 0]), (1, actual[row[r.home_id], a:a + 48, 1])]):
            q, ok = b[:len(y), 0 if ch == 2 else ch], ~np.isnan(y)
            err[ch] += np.abs(q[ok, 1] - y[ok]).sum()
            size[ch] += np.abs(y[ok]).sum()
            inside[ch] += ((y[ok] >= q[ok, 0]) & (y[ok] <= q[ok, 2])).sum()
            count[ch] += ok.sum()
    return {n: {"nmae_pct": round(100 * err[i] / max(size[i], 1e-6), 1), "coverage_pct": round(100 * inside[i] / max(count[i], 1), 1)}
            for i, n in enumerate(("solar", "load", "price")) if count[i]}
