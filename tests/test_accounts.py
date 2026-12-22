"""Accounts, consent and uploads on real models. Weather is stubbed, so no network is needed."""
import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa

from gridmind import accounts, household
from gridmind.config import Settings
from gridmind.forecast import ART

from .test_parse import make, raw

pytestmark = pytest.mark.skipif(not (ART / "manifest.json").exists(), reason="models not trained")
Q = "?region=sydney&kwp=2"
PW = "correct horse battery"


def weather(region, first, last):
    t = pd.date_range(first, pd.Timestamp(last) + pd.Timedelta(hours=23), freq="1h")
    hour = (t.hour + 10) % 24
    return pd.DataFrame({"temp": 18.0, "ghi": np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * 600.0 * ((hour >= 6) & (hour < 18)), "cloud": 20.0}, index=t)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from fastapi.testclient import TestClient

    from gridmind.api import create_app
    app = create_app(Settings(database_url=f"sqlite:///{(tmp_path_factory.mktemp('db') / 'a.db').as_posix()}", _env_file=None))
    with TestClient(app):
        run = app.state.analyser.run
        app.state.analyser.run = lambda df, info, h: run(df, info, h, weather)
        yield app


def visitor(app, email=None, **extra):
    from fastapi.testclient import TestClient
    c = TestClient(app)
    if email:
        r = c.post("/api/signup", json={"email": email, "password": PW, "accept_privacy": True} | extra)
        assert r.status_code == 201, r.text
    return c


def test_signup_login_logout(app):
    c = visitor(app, "Ann@Example.com")
    cookie = c.cookies.jar._cookies["testserver.local"]["/"][accounts.COOKIE]
    assert cookie.has_nonstandard_attr("HttpOnly")
    assert c.get("/api/me").json() == {"email": "ann@example.com", "improve_consent": False, "uploads": []}
    with app.state.store.engine.connect() as db:
        stored = db.execute(sa.select(accounts.USERS.c.password)).scalar()
        assert PW not in stored and cookie.value not in db.execute(sa.select(accounts.SESSIONS.c.token)).scalars().all()
    c.post("/api/logout")
    assert c.get("/api/me").status_code == 401
    assert c.post("/api/login", json={"email": "ann@example.com", "password": "wrong password"}).status_code == 401
    assert c.post("/api/login", json={"email": "ann@example.com", "password": PW}).status_code == 200


def test_signup_rules(app):
    c = visitor(app)
    ok = {"email": "x@example.com", "password": PW, "accept_privacy": True}
    assert c.post("/api/signup", json=ok | {"password": "short"}).status_code == 422
    assert c.post("/api/signup", json=ok | {"accept_privacy": False}).status_code == 422
    assert c.post("/api/signup", json=ok | {"email": "nope"}).status_code == 422
    visitor(app, "taken@example.com")
    assert c.post("/api/signup", json=ok | {"email": "TAKEN@example.com"}).status_code == 409


def test_cross_site_requests_are_blocked(app):
    c = visitor(app, "csrf@example.com")
    assert c.put("/api/consent", json={"improve_consent": True}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.put("/api/consent", json={"improve_consent": True}, headers={"Origin": "http://testserver"}).status_code == 200


def test_upload_results_privacy_consent_and_deletion(app):
    a, b = visitor(app, "a@example.com"), visitor(app, "b@example.com")
    assert visitor(app).post("/api/uploads" + Q, content=raw(make())).status_code == 401
    r = a.post("/api/uploads" + Q, content=raw(make()))
    assert r.status_code == 201, r.text
    uid, res = r.json()["id"], r.json()["result"]
    assert len(res["forecast"]["load_kwh"]) == 96 and res["battery"]["cost_without"] > 0
    assert res["battery"]["saving_gridmind"] > 0 and res["battery"]["saving_simple"] > 0
    # Someone else's account cannot see, download or delete it.
    assert [b.get(f"/api/uploads/{uid}").status_code, b.get(f"/api/uploads/{uid}/readings.csv").status_code, b.delete(f"/api/uploads/{uid}").status_code] == [404] * 3
    assert a.get(f"/api/uploads/{uid}").json()["result"] == res
    # Only people who currently agree are exported for training, and never with their email.
    store = app.state.store
    assert accounts.consented_readings(store).empty
    a.put("/api/consent", json={"improve_consent": True})
    out = accounts.consented_readings(store)
    assert out["home"].nunique() == 1 and "example.com" not in out.to_csv()
    a.put("/api/consent", json={"improve_consent": False})
    assert accounts.consented_readings(store).empty
    assert a.post("/api/account/delete", json={"password": "wrong"}).status_code == 403
    assert a.post("/api/account/delete", json={"password": PW}).status_code == 200
    with store.engine.connect() as db:
        assert db.execute(sa.select(sa.func.count()).select_from(accounts.UPLOADS)).scalar() == 0
        assert db.execute(sa.select(sa.func.count()).where(accounts.USERS.c.email == "a@example.com")).scalar() == 0


def test_dead_solar_is_reported_for_as_long_as_it_lasts(app):
    c = visitor(app, "dead@example.com")
    df = make(days=40)
    df.loc[20 * 48:, "solar_kwh"] = 0
    flagged = c.post("/api/uploads" + Q, content=raw(df)).json()["result"]["faults"]["flagged"]
    assert sum(f["kind"] == "no_solar" for f in flagged) >= 19
    healthy = c.post("/api/uploads" + Q, content=raw(make(days=40))).json()["result"]["faults"]["flagged"]
    assert not [f for f in healthy if f["kind"] == "no_solar"]


def test_upload_errors_reach_the_user(app):
    c = visitor(app, "err@example.com")
    r = c.post("/api/uploads" + Q, content=b"a,b\n1,2\n")
    assert r.status_code == 422 and "load_kwh" in r.json()["detail"]
    assert "feed-in" in c.post("/api/uploads" + Q + "&feed_in_cents=90", content=raw(make())).json()["detail"]
    assert c.post("/api/uploads?region=paris&kwp=2", content=raw(make())).status_code == 422


def test_login_attempts_are_limited(app):
    c = visitor(app)
    codes = [c.post("/api/login", json={"email": "victim@example.com", "password": "guess"}).status_code for _ in range(12)]
    assert codes[-1] == 429


def test_unit_labels():
    assert set(household.REGIONS) == {"sydney", "central_coast", "hunter"}
