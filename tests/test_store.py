"""Storage behaviour. Runs on SQLite by default and on PostgreSQL when GRIDMIND_TEST_DATABASE_URL is set (as CI does)."""
import os
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from gridmind import store as db

T0 = datetime(2013, 1, 1, 0, 30)


@pytest.fixture
def store(tmp_path):
    s = db.Store(os.environ.get("GRIDMIND_TEST_DATABASE_URL") or f"sqlite:///{(tmp_path / 's.db').as_posix()}")
    yield s
    db.META.drop_all(s.engine)
    s.engine.dispose()


def home(i):
    return {"home_id": i, "kwp": 2.0, "mean_load": 0.4, "site": "sydney"}


def test_upsert_is_idempotent_and_updates(store):
    store.upsert(db.HOMES, [home(1)])
    row = {"home_id": 1, "ts": T0, "load": 1.0, "solar": 0.0, "soc_kwh": None}
    store.upsert(db.TELEMETRY, [row])
    store.upsert(db.TELEMETRY, [row | {"load": 2.0}])
    df = store.frame(sa.select(db.TELEMETRY))
    assert len(df) == 1 and df["load"][0] == 2.0


def test_large_batches_are_split(store):
    index = pd.date_range(T0, periods=9000, freq="30min")
    assert store.upsert(db.MARKET, [{"ts": t.to_pydatetime(), "price": float(i), "demand": 1.0} for i, t in enumerate(index)]) == 9000
    out = store.panel(db.MARKET, None, [0], ["price"], index)[0, :, 0]
    assert np.array_equal(out, np.arange(9000)) and pd.Timestamp(store.latest()) == index[-1]


def test_reregistering_a_home_keeps_its_battery_level(store):
    store.upsert(db.HOMES, [home(1)])
    with store.engine.begin() as c:
        c.execute(sa.update(db.HOMES).values(soc_kwh=7.0))
    store.upsert(db.HOMES, [home(1) | {"kwp": 3.0}])
    df = store.homes()
    assert df["soc_kwh"][0] == 7.0 and df["kwp"][0] == 3.0


def test_missing_readings_become_nan_and_blobs_survive(store):
    store.upsert(db.HOMES, [home(1), home(2)])
    store.upsert(db.TELEMETRY, [{"home_id": 2, "ts": T0, "load": 1.0, "solar": 0.5, "soc_kwh": 3.0}])
    out = store.panel(db.TELEMETRY, "home_id", [1, 2], ["load", "solar"], pd.date_range(T0, periods=2, freq="30min"))
    assert np.isnan(out[0]).all() and out[1, 0].tolist() == [1.0, 0.5] and np.isnan(out[1, 1]).all()
    blob = np.arange(576, dtype=np.float32).tobytes()
    store.upsert(db.FORECASTS, [{"home_id": 1, "issued": T0, "bands": blob}])
    assert bytes(store.frame(sa.select(db.FORECASTS))["bands"][0]) == blob


def test_schema_and_upserts_compile_for_postgres():
    pg = postgresql.dialect()
    for t in db.META.sorted_tables:
        assert "CREATE TABLE" in str(sa.schema.CreateTable(t).compile(dialect=pg))
        q = postgresql.insert(t).values({c.name: None for c in t.columns})
        q = q.on_conflict_do_update(index_elements=[c.name for c in t.primary_key], set_={c.name: q.excluded[c.name] for c in t.columns})
        assert "ON CONFLICT" in str(q.compile(dialect=pg))
