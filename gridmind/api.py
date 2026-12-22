"""HTTP API and dashboard."""
from __future__ import annotations

import logging
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import sqlalchemy as sa
import torch
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from . import __version__, accounts
from . import store as db
from .config import Settings, settings
from .engine import Engine, NotReady, accuracy
from .household import Analyser

log = logging.getLogger("gridmind")
WEB = Path(__file__).parent / "web"
header = APIKeyHeader(name="X-API-Key", auto_error=False)


def half_hour(ts: datetime) -> datetime:
    if ts.tzinfo is not None:
        ts = (ts - ts.utcoffset()).replace(tzinfo=None) + timedelta(hours=10)  # store as AEST
    if ts.minute % 30 or ts.second or ts.microsecond:
        raise ValueError("timestamp must fall on a half-hour")
    return ts


Stamp = Annotated[datetime, AfterValidator(half_hour)]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Home(Body):
    home_id: int = Field(gt=0)
    kwp: float = Field(gt=0, le=100)
    mean_load: float = Field(gt=0, le=25, description="average kWh per half-hour")
    site: str = Field(pattern=r"^[a-z_]{1,40}$")


class Reading(Body):
    home_id: int = Field(gt=0)
    ts: Stamp
    load: float = Field(ge=-1000, le=1000, description="kWh; implausible values are stored and flagged, not hidden")
    solar: float = Field(ge=-1000, le=1000)
    soc_kwh: float | None = Field(None, ge=0, le=1000)


class Market(Body):
    ts: Stamp
    price: float = Field(ge=-1000, le=25000, description="$/MWh")
    demand: float = Field(ge=0, le=50000, description="MW")


class Weather(Body):
    site: str = Field(pattern=r"^[a-z_]{1,40}$")
    ts: Stamp
    temp: float = Field(ge=-60, le=60)
    ghi: float = Field(ge=0, le=1500)
    cloud: float = Field(ge=0, le=100)


class Batch(Body):
    homes: list[Home] = Field([], max_length=10_000)
    telemetry: list[Reading] = Field([], max_length=20_000)
    market: list[Market] = Field([], max_length=5_000)
    weather: list[Weather] = Field([], max_length=20_000)


class ForecastRequest(Body):
    home_ids: list[int] = Field(min_length=1, max_length=500)
    horizon_hours: int = Field(48, ge=1, le=48)


class HealthRequest(Body):
    home_ids: list[int] | None = Field(None, max_length=10_000)


def create_app(cfg: Settings | None = None) -> FastAPI:
    cfg = cfg or settings()
    reg = CollectorRegistry()
    requests = Counter("gridmind_requests_total", "Requests", ["route", "status"], registry=reg)
    latency = Histogram("gridmind_request_seconds", "Latency", ["route"], registry=reg)
    cycles = Counter("gridmind_cycles_total", "Dispatch cycles", ["result"], registry=reg)
    controlled = Gauge("gridmind_homes_controlled", "Homes under control in the last cycle", registry=reg)
    last_cycle = Gauge("gridmind_last_cycle_timestamp_seconds", "When the last cycle finished", registry=reg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(2)
        app.state.store = db.Store(cfg.database_url)
        e = app.state.engine = Engine(app.state.store, cfg.controller, cfg.max_staleness_minutes)
        app.state.analyser = Analyser(e.m1, e.ae, e.clf, e.threshold)
        yield
        app.state.store.engine.dispose()

    app = FastAPI(title="GridMind", version=__version__, lifespan=lifespan,
                  docs_url="/docs" if cfg.docs and cfg.env != "production" else None, redoc_url=None,
                  openapi_url="/openapi.json" if cfg.env != "production" else None)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        if "transfer-encoding" in request.headers:  # a chunked body has no declared size to check
            return JSONResponse({"detail": "send a Content-Length"}, 411)
        size = request.headers.get("content-length", "0")
        if not size.isdigit() or int(size) > 10_000_000:
            return JSONResponse({"detail": "body too large"}, 413)
        t0 = time.perf_counter()
        response = await call_next(request)
        route = getattr(request.scope.get("route"), "path", "other")
        requests.labels(route, response.status_code).inc()
        latency.labels(route).observe(time.perf_counter() - t0)
        response.headers.update({"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"})
        if not request.url.path.startswith("/docs"):
            response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
        return response

    @app.exception_handler(NotReady)
    async def not_ready(_, exc):
        return JSONResponse({"detail": str(exc)}, 409)

    def allow(*names: str):
        keys = [getattr(cfg, n).get_secret_value() for n in names]

        def check(key: Annotated[str | None, Depends(header)]):
            if cfg.env != "production" and not cfg.operator_key.get_secret_value():
                return  # local development with no keys configured
            if not key or not any(k and secrets.compare_digest(key.encode(), k.encode()) for k in keys):
                raise HTTPException(401, "missing or invalid API key")
        return Depends(check)

    read, write = [allow("operator_key", "viewer_key")], [allow("operator_key")]

    def now_or_409(store) -> pd.Timestamp:
        latest = store.latest()
        if latest is None:
            raise NotReady("no market data")
        return pd.Timestamp(latest)

    def known_ids(store, ids):
        have = set(store.homes()["home_id"])
        missing = sorted(set(ids) - have)
        if missing:
            raise HTTPException(404, f"unknown homes: {missing[:10]}")

    @app.post("/ingest", dependencies=write)
    def ingest(batch: Batch, request: Request):
        store = request.app.state.store
        if batch.telemetry:
            known_ids(store, [r.home_id for r in batch.telemetry if r.home_id not in {h.home_id for h in batch.homes}])

        def rows(items, *key):  # the last value wins if a batch repeats a key
            return list({tuple(getattr(i, k) for k in key): i.model_dump() for i in items}.values())
        return {"homes": store.upsert(db.HOMES, rows(batch.homes, "home_id")),
                "telemetry": store.upsert(db.TELEMETRY, rows(batch.telemetry, "home_id", "ts")),
                "market": store.upsert(db.MARKET, rows(batch.market, "ts")),
                "weather": store.upsert(db.WEATHER, rows(batch.weather, "site", "ts"))}

    @app.post("/forecast", dependencies=read)
    def forecast_(body: ForecastRequest, request: Request):
        s = request.app.state
        known_ids(s.store, body.home_ids)
        c = s.engine.context(now_or_409(s.store))
        home, price = s.engine.forecast(c)
        n, row = body.horizon_hours * 2, {h: i for i, h in enumerate(c["homes"]["home_id"])}

        def bands(x):
            return {k: np.round(x[:n, i], 4).tolist() for i, k in enumerate(("p10", "p50", "p90"))}
        return {"issued": c["now"], "timestamps": [t.isoformat() for t in c["index"][-96:][:n]], "price_per_mwh": bands(price),
                "homes": [{"home_id": h, "solar_kwh": bands(home[row[h], :, 0]), "load_kwh": bands(home[row[h], :, 1])} for h in body.home_ids]}

    @app.post("/health", dependencies=read)
    def health(body: HealthRequest, request: Request):
        s = request.app.state
        if body.home_ids:
            known_ids(s.store, body.home_ids)
        df = s.engine.health(s.engine.context(now_or_409(s.store)))
        if body.home_ids:
            df = df[df["home_id"].isin(body.home_ids)]
        return {"threshold": round(s.engine.threshold, 4), "homes": df.round({"score": 4}).to_dict("records")}

    @app.post("/dispatch", dependencies=write)
    def dispatch(request: Request):
        try:
            out = request.app.state.engine.cycle()
        except Exception:
            cycles.labels("failed").inc()
            raise
        cycles.labels("ok").inc()
        controlled.set(out["controlled"])
        last_cycle.set_to_current_time()
        return out

    @app.get("/fleet/summary", dependencies=read)
    def summary(request: Request):
        store = request.app.state.store
        d, h = db.DISPATCH, db.HEALTH
        homes = store.homes()
        totals = store.frame(sa.select(sa.func.sum(d.c.saving).label("saving"), sa.func.count(sa.distinct(d.c.ts)).label("n")).where(d.c.saving.is_not(None)))
        by_ts = store.frame(sa.select(d.c.ts, sa.func.sum(d.c.grid_kw).label("with_kw"), sa.func.sum(d.c.base_grid_kw).label("without_kw"))
                            .where(d.c.saving.is_not(None)).group_by(d.c.ts))
        last = store.frame(sa.select(h).where(h.c.ts == sa.select(sa.func.max(h.c.ts)).scalar_subquery()))
        cap = 13.5 * len(homes)
        peak = {"without_kw": None, "with_kw": None, "reduction_pct": None}
        if len(by_ts):
            a, b = float(by_ts["without_kw"].max()), float(by_ts["with_kw"].max())
            peak = {"without_kw": round(a, 1), "with_kw": round(b, 1), "reduction_pct": round(100 * (1 - b / a), 1) if a > 0 else None}
        return {"homes": len(homes), "as_of": store.latest(), "stored_kwh": round(float(homes["soc_kwh"].sum()), 1), "capacity_kwh": cap,
                "savings_to_date": round(float(totals["saving"].iloc[0] or 0), 2), "half_hours_settled": int(totals["n"].iloc[0]), "peak_import": peak,
                "status": last["status"].value_counts().to_dict() if len(last) else {}, "model_version": request.app.state.engine.manifest["version"],
                "controller": cfg.controller}

    @app.get("/fleet/homes", dependencies=read)
    def homes(request: Request):
        store = request.app.state.store
        d, h = db.DISPATCH, db.HEALTH
        out = store.homes()
        hs = store.frame(sa.select(h).where(h.c.ts == sa.select(sa.func.max(h.c.ts)).scalar_subquery()))
        ds = store.frame(sa.select(d.c.home_id, d.c.setpoint_kw, d.c.mode).where(d.c.ts == sa.select(sa.func.max(d.c.ts)).scalar_subquery()))
        sv = store.frame(sa.select(d.c.home_id, sa.func.sum(d.c.saving).label("saving")).group_by(d.c.home_id))
        out = out.merge(hs[["home_id", "status", "score", "reason"]], "left", "home_id").merge(ds, "left", "home_id").merge(sv, "left", "home_id")
        out = out.astype(object).where(out.notna(), None)
        return out.to_dict("records")

    @app.get("/fleet/history", dependencies=read)
    def history(request: Request, hours: Annotated[int, Query(ge=1, le=168)] = 48):
        store = request.app.state.store
        now, d, m = now_or_409(store), db.DISPATCH, db.MARKET
        since = (now - pd.Timedelta(hours=hours)).to_pydatetime()
        df = store.frame(sa.select(d.c.ts, sa.func.sum(d.c.grid_kw).label("with_kw"), sa.func.sum(d.c.base_grid_kw).label("without_kw"),
                                   sa.func.sum(d.c.saving).label("saving")).where(d.c.ts > since, d.c.saving.is_not(None)).group_by(d.c.ts).order_by(d.c.ts))
        price = store.frame(sa.select(m.c.ts, m.c.price).where(m.c.ts > since).order_by(m.c.ts))
        return {"grid": df.round(3).to_dict("records"), "price": price.to_dict("records")}

    @app.get("/fleet/outlook", dependencies=read)
    def outlook(request: Request):
        """Fleet totals of the latest M1 forecast. Bands are sums of per-home bands, so they are conservative."""
        s = request.app.state
        c = s.engine.context(now_or_409(s.store))
        home, price = s.engine.forecast(c)
        kw = home.sum(0) * 2
        return {"timestamps": [t.isoformat() for t in c["index"][-96:]], "solar_kw": kw[:, 0].round(2).tolist(), "load_kw": kw[:, 1].round(2).tolist(),
                "price_per_mwh": price.round(2).tolist()}

    @app.get("/monitoring/accuracy", dependencies=read)
    def monitoring(request: Request):
        live, ref = accuracy(request.app.state.store), request.app.state.engine.manifest["metrics"].get("nmae_pct", {})
        alerts = [k for k, v in live.items() if k in ref and v["nmae_pct"] > 1.3 * ref[k]]
        return {"last_7_days": live, "at_release_nmae_pct": ref, "retrain_recommended": bool(alerts), "drifting": alerts}

    @app.get("/livez", include_in_schema=False)
    def livez():
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    def readyz(request: Request):
        try:
            request.app.state.store.ping()
        except sa.exc.SQLAlchemyError:
            raise HTTPException(503, "database unavailable") from None
        return {"status": "ready", "model_version": request.app.state.engine.manifest["version"]}

    @app.get("/metrics", include_in_schema=False, dependencies=read)
    def metrics():
        return Response(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    def page(name: str):
        return lambda: FileResponse(WEB / name)

    for path, name in {"/": "home.html", "/signup": "signup.html", "/login": "login.html", "/my-home": "my-home.html", "/privacy": "privacy.html", "/ops": "ops.html"}.items():
        app.get(path, include_in_schema=False)(page(name))

    @app.get("/api/site", include_in_schema=False)
    def site():
        return {"contact": cfg.contact_email}

    app.include_router(accounts.build(cfg.env == "production", lambda request: request.app.state.analyser))

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
