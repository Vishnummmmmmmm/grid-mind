"""Persistence. Portable SQLAlchemy Core: SQLite for development, PostgreSQL/TimescaleDB in production.

Timestamps are naive interval-ending AEST (NEM market time), matching the models.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite

META = sa.MetaData()
HOMES = sa.Table("homes", META, sa.Column("home_id", sa.Integer, primary_key=True), sa.Column("kwp", sa.Float, nullable=False),
                 sa.Column("mean_load", sa.Float, nullable=False), sa.Column("site", sa.String(40), nullable=False),
                 sa.Column("soc_kwh", sa.Float, nullable=False, server_default="0"))
TELEMETRY = sa.Table("telemetry", META, sa.Column("home_id", sa.Integer, sa.ForeignKey("homes.home_id"), primary_key=True),
                     sa.Column("ts", sa.DateTime, primary_key=True), sa.Column("load", sa.Float, nullable=False),
                     sa.Column("solar", sa.Float, nullable=False), sa.Column("soc_kwh", sa.Float),
                     sa.Index("ix_telemetry_ts", "ts"))
MARKET = sa.Table("market", META, sa.Column("ts", sa.DateTime, primary_key=True), sa.Column("price", sa.Float, nullable=False),
                  sa.Column("demand", sa.Float, nullable=False))
WEATHER = sa.Table("weather", META, sa.Column("site", sa.String(40), primary_key=True), sa.Column("ts", sa.DateTime, primary_key=True),
                   sa.Column("temp", sa.Float, nullable=False), sa.Column("ghi", sa.Float, nullable=False),
                   sa.Column("cloud", sa.Float, nullable=False))
HEALTH = sa.Table("health", META, sa.Column("home_id", sa.Integer, primary_key=True), sa.Column("ts", sa.DateTime, primary_key=True),
                  sa.Column("status", sa.String(20), nullable=False), sa.Column("score", sa.Float, nullable=False),
                  sa.Column("reason", sa.String(80), nullable=False, server_default=""))
DISPATCH = sa.Table("dispatch", META, sa.Column("home_id", sa.Integer, primary_key=True), sa.Column("ts", sa.DateTime, primary_key=True),
                    sa.Column("setpoint_kw", sa.Float, nullable=False), sa.Column("mode", sa.String(20), nullable=False),
                    sa.Column("saving", sa.Float), sa.Column("grid_kw", sa.Float), sa.Column("base_grid_kw", sa.Float),
                    sa.Index("ix_dispatch_ts", "ts"))
FORECASTS = sa.Table("forecasts", META, sa.Column("home_id", sa.Integer, primary_key=True), sa.Column("issued", sa.DateTime, primary_key=True),
                     sa.Column("bands", sa.LargeBinary, nullable=False))  # float32 [96, 2, 3]; home 0 holds price
_KEYS = {t.name: [c.name for c in t.primary_key] for t in META.sorted_tables}


class Store:
    def __init__(self, url: str):
        self.engine = sa.create_engine(url, pool_pre_ping=True)
        self.pg = self.engine.dialect.name == "postgresql"
        if not self.pg:
            sa.event.listen(self.engine, "connect", lambda c, _: c.execute("PRAGMA journal_mode=WAL"))
        META.create_all(self.engine)

    def upsert(self, table: sa.Table, rows: list[dict]) -> int:
        """Idempotent write: replaying the same batch changes nothing."""
        if not rows:
            return 0
        make = (postgresql if self.pg else sqlite).insert
        size = max(1, (30_000 if self.pg else 900) // len(rows[0]))
        with self.engine.begin() as c:
            for i in range(0, len(rows), size):
                q = make(table).values(rows[i:i + size])
                new = {k: q.excluded[k] for k in rows[0] if k not in _KEYS[table.name]}
                c.execute(q.on_conflict_do_update(index_elements=_KEYS[table.name], set_=new))
        return len(rows)

    def frame(self, query) -> pd.DataFrame:
        with self.engine.connect() as c:
            return pd.read_sql(query, c)

    def ping(self) -> bool:
        with self.engine.connect() as c:
            return c.execute(sa.select(1)).scalar() == 1

    def homes(self) -> pd.DataFrame:
        return self.frame(sa.select(HOMES).order_by(HOMES.c.home_id))

    def latest(self) -> datetime | None:
        with self.engine.connect() as c:
            return c.execute(sa.select(sa.func.max(MARKET.c.ts))).scalar()

    def panel(self, table: sa.Table, key: str | None, ids: list, cols: list[str], index: pd.DatetimeIndex) -> np.ndarray:
        """[id, time, column] with NaN where nothing was reported."""
        q = sa.select(table).where(table.c.ts.between(index[0].to_pydatetime(), index[-1].to_pydatetime()))
        if key:
            q = q.where(table.c[key].in_([i.item() if hasattr(i, "item") else i for i in ids]))
        df = self.frame(q)
        out = np.full((len(ids), len(index), len(cols)), np.nan, np.float32)
        if len(df):
            row = df[key].map({v: i for i, v in enumerate(ids)}).to_numpy() if key else np.zeros(len(df), int)
            col = index.get_indexer(pd.to_datetime(df["ts"]))
            ok = col >= 0
            out[row[ok], col[ok]] = df.loc[ok, cols].to_numpy(np.float32)
        return out
