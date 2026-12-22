"""The running service on real replayed readings. Needs `python -m gridmind.pipeline` to have been run once."""
import os

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa

from gridmind import registry, store as db
from gridmind.config import Settings
from gridmind.data import PROCESSED
from gridmind.forecast import ART

pytestmark = pytest.mark.skipif(not (ART / "manifest.json").exists() or not (PROCESSED / "homes.npz").exists(), reason="models not trained")
OP, VIEW = "operator-" + "x" * 24, "viewer-" + "y" * 24


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from gridmind.api import create_app
    from gridmind.replay import seed
    url = os.environ.get("GRIDMIND_TEST_DATABASE_URL") or f"sqlite:///{(tmp_path_factory.mktemp('db') / 't.db').as_posix()}"
    app = create_app(Settings(database_url=url, operator_key=OP, viewer_key=VIEW, _env_file=None))
    with TestClient(app) as c:
        c.todo = seed(app.state.store, "2013-01-14 00:30", 40, 6, True)
        c.headers["X-API-Key"] = OP
        c.svc = app.state
        yield c
        db.META.drop_all(app.state.store.engine)


def test_auth(client):
    assert client.get("/fleet/summary", headers={"X-API-Key": ""}).status_code == 401
    assert client.get("/fleet/summary", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/fleet/summary", headers={"X-API-Key": VIEW}).status_code == 200
    assert client.post("/dispatch", headers={"X-API-Key": VIEW}).status_code == 401
    assert client.post("/ingest", json={}, headers={"X-API-Key": VIEW}).status_code == 401
    assert client.get("/livez", headers={"X-API-Key": ""}).status_code == 200


def test_full_day_of_cycles(client):
    flagged = set()
    for _, push in client.todo:
        push()
        out = client.post("/dispatch")
        assert out.status_code == 200, out.text
        body = out.json()
        assert len(body["setpoints"]) == 6 and all(abs(s["setpoint_kw"]) <= 5 for s in body["setpoints"])
        assert all(s["setpoint_kw"] == 0 for s in body["setpoints"] if s["mode"] == "safe")
        flagged |= {s["home_id"] for s in body["setpoints"] if s["mode"] == "safe"}
    homes = client.svc.store.homes()["home_id"].tolist()
    assert homes[3] in flagged, "a 40 kWh half-hour reading must put the home in safe mode"
    s = client.get("/fleet/summary").json()
    assert s["peak_import"]["without_kw"] < 60, "an impossible 80 kW reading must not count as demand"
    assert s["half_hours_settled"] == 39 and 0 <= s["stored_kwh"] <= s["capacity_kwh"]
    assert len(client.get("/fleet/homes").json()) == 6
    assert len(client.get("/fleet/history?hours=24").json()["grid"]) == 39


def test_repeating_a_cycle_changes_nothing(client):
    client.post("/dispatch")
    before = client.svc.store.frame(sa.select(db.DISPATCH)), client.svc.store.homes()
    client.post("/dispatch")
    after = client.svc.store.frame(sa.select(db.DISPATCH)), client.svc.store.homes()
    for a, b in zip(before, after):
        pd.testing.assert_frame_equal(a, b)


def test_forecast(client):
    ids = client.svc.store.homes()["home_id"].tolist()[:2]
    r = client.post("/forecast", json={"home_ids": ids, "horizon_hours": 24}).json()
    assert len(r["timestamps"]) == 48 and len(r["homes"]) == 2
    p = r["homes"][0]["load_kwh"]
    assert all(a <= b <= c for a, b, c in zip(p["p10"], p["p50"], p["p90"]))
    assert client.post("/forecast", json={"home_ids": [999999]}).status_code == 404
    assert client.post("/forecast", json={"home_ids": []}).status_code == 422


def test_bad_input_is_rejected(client):
    ok = dict(home_id=1, ts="2013-01-01T00:30:00", load=1, solar=0)
    assert client.post("/ingest", json={"telemetry": [ok | {"ts": "2013-01-01T00:31:00"}]}).status_code == 422
    assert client.post("/ingest", json={"telemetry": [ok | {"extra": 1}]}).status_code == 422
    assert client.post("/ingest", json={"telemetry": [ok | {"home_id": 999999}]}).status_code == 404
    assert client.post("/ingest", content=b"x" * 10_000_001).status_code == 413


def test_utc_timestamps_are_stored_as_market_time(client):
    r = client.post("/ingest", json={"market": [{"ts": "2012-06-01T00:00:00Z", "price": 40, "demand": 8000}]})
    assert r.json()["market"] == 1
    got = client.svc.store.frame(sa.select(db.MARKET.c.ts).order_by(db.MARKET.c.ts).limit(1))
    assert pd.Timestamp(got.iloc[0, 0]) == pd.Timestamp("2012-06-01 10:00")


def test_silent_home_goes_to_safe_mode(client):
    home = client.svc.store.homes()["home_id"].tolist()[0]
    t = db.TELEMETRY.c
    with client.svc.store.engine.begin() as c:
        c.execute(sa.delete(db.TELEMETRY).where(t.home_id == home, t.ts > (pd.Timestamp(client.svc.store.latest()) - pd.Timedelta("3h")).to_pydatetime()))
    r = client.post("/health", json={"home_ids": [home]}).json()["homes"][0]
    assert r["status"] == "no_data"
    assert next(s for s in client.post("/dispatch").json()["setpoints"] if s["home_id"] == home)["mode"] == "safe"


def test_controller_failure_falls_back_to_rule(client, monkeypatch):
    monkeypatch.setattr("gridmind.engine.schedule", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("solver down")))
    assert client.post("/dispatch").json()["controller"] in ("rule", "hold")


def test_tampered_model_file_is_refused(tmp_path, monkeypatch):
    import shutil
    for f in (*registry.FILES, "manifest.json"):
        shutil.copy(ART / f, tmp_path)
    monkeypatch.setattr(registry, "ART", tmp_path)
    registry.verify()
    with open(tmp_path / "anomaly.pkl", "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="manifest"):
        registry.verify()


def test_metrics_and_dashboard(client):
    assert "gridmind_cycles_total" in client.get("/metrics").text
    assert all(client.get(p).status_code == 200 for p in ("/", "/signup", "/login", "/my-home", "/privacy", "/ops"))
    page = client.get("/")
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert np.isin(["last_7_days", "retrain_recommended"], list(client.get("/monitoring/accuracy").json())).all()
