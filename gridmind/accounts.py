"""Household accounts: sign-up, sessions, consent, uploads, export and deletion."""
import gzip
import hashlib
import json
import re
import secrets
import time
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal
from urllib.parse import urlsplit

import pandas as pd
import sqlalchemy as sa
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from . import household as hh
from .store import META, Store

COOKIE, SESSION_DAYS, MAX_UPLOADS = "gm_session", 14, 10
CONSENT_VERSION = "2026-12-22"  # change whenever the wording people agree to changes
USERS = sa.Table("users", META, sa.Column("id", sa.Integer, primary_key=True), sa.Column("email", sa.String(254), nullable=False, unique=True),
                 sa.Column("password", sa.String(200), nullable=False), sa.Column("created", sa.DateTime, nullable=False),
                 sa.Column("improve_consent", sa.Boolean, nullable=False), sa.Column("consent_changed", sa.DateTime, nullable=False),
                 sa.Column("consent_version", sa.String(20), nullable=False))
SESSIONS = sa.Table("sessions", META, sa.Column("token", sa.String(64), primary_key=True), sa.Column("expires", sa.DateTime, nullable=False),
                    sa.Column("user_id", sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True))
UPLOADS = sa.Table("uploads", META, sa.Column("id", sa.String(32), primary_key=True), sa.Column("created", sa.DateTime, nullable=False),
                   sa.Column("user_id", sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
                   sa.Column("settings", sa.JSON, nullable=False), sa.Column("result", sa.JSON, nullable=False), sa.Column("readings", sa.LargeBinary, nullable=False))


def now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    return f"{salt.hex()}${hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=3, maxmem=2**27).hex()}"


def check_password(password: str, stored: str) -> bool:
    return secrets.compare_digest(hash_password(password, bytes.fromhex(stored.split("$")[0])), stored)


DUMMY = hash_password(secrets.token_hex())  # so unknown emails take as long as wrong passwords


def clean_email(v: str) -> str:
    v = v.strip().lower()
    if len(v) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s.]+", v):
        raise ValueError("Enter a full email address, such as sam@example.com.")
    return v


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Credentials(Body):
    email: Annotated[str, AfterValidator(clean_email)]
    password: str = Field(max_length=200)


class SignUp(Credentials):
    password: str = Field(min_length=10, max_length=200)
    accept_privacy: Literal[True]
    improve_consent: bool = False


class Consent(Body):
    improve_consent: bool


class Password(Body):
    password: str = Field(max_length=200)


class Limiter:
    """Sliding window per key, in memory. The service runs as one process."""

    def __init__(self, limit: int, seconds: int):
        self.limit, self.seconds, self.hits = limit, seconds, defaultdict(deque)

    def check(self, *keys: str) -> None:
        t = time.monotonic()
        for k in keys:
            q = self.hits[k]
            while q and q[0] < t - self.seconds:
                q.popleft()
            if len(q) >= self.limit:
                raise HTTPException(429, "Too many attempts. Wait 15 minutes and try again.")
        for k in keys:
            self.hits[k].append(t)
        if len(self.hits) > 50_000:
            self.hits = defaultdict(deque, {k: q for k, q in self.hits.items() if q and q[-1] > t - self.seconds})


def build(secure: bool, analyser_of) -> APIRouter:
    router = APIRouter(prefix="/api")
    logins, signups, uploads = Limiter(10, 900), Limiter(20, 900), Limiter(20, 900)

    def store(request: Request) -> Store:
        return request.app.state.store

    def same_origin(request: Request) -> None:
        """Blocks cross-site form posts. Browsers always send Origin on these requests."""
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            raise HTTPException(403, "cross-site request blocked")

    def user(request: Request) -> sa.Row:
        token = request.cookies.get(COOKIE, "")
        q = sa.select(USERS).join(SESSIONS).where(SESSIONS.c.token == hashlib.sha256(token.encode()).hexdigest(), SESSIONS.c.expires > now())
        with store(request).engine.connect() as c:
            row = c.execute(q).first() if token else None
        if row is None:
            raise HTTPException(401, "Please log in.")
        return row

    User = Annotated[sa.Row, Depends(user)]
    safe = [Depends(same_origin)]

    def start_session(request, response, user_id: int) -> None:
        token = secrets.token_urlsafe(32)
        with store(request).engine.begin() as c:
            c.execute(sa.delete(SESSIONS).where(SESSIONS.c.expires < now()))
            c.execute(sa.insert(SESSIONS).values(token=hashlib.sha256(token.encode()).hexdigest(), user_id=user_id, expires=now() + timedelta(days=SESSION_DAYS)))
        response.set_cookie(COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax", secure=secure, path="/")

    def ip(request: Request) -> str:
        return request.client.host if request.client else "?"

    @router.post("/signup", dependencies=safe, status_code=201)
    def signup(body: SignUp, request: Request, response: Response):
        signups.check("s:" + ip(request))
        try:
            with store(request).engine.begin() as c:
                uid = c.execute(sa.insert(USERS).values(email=body.email, password=hash_password(body.password), created=now(), improve_consent=body.improve_consent,
                                                        consent_changed=now(), consent_version=CONSENT_VERSION)).inserted_primary_key[0]
        except sa.exc.IntegrityError:
            raise HTTPException(409, "An account with this email already exists. Log in instead.") from None
        start_session(request, response, uid)
        return {"email": body.email}

    @router.post("/login", dependencies=safe)
    def login(body: Credentials, request: Request, response: Response):
        logins.check("i:" + ip(request), "e:" + body.email)
        with store(request).engine.connect() as c:
            row = c.execute(sa.select(USERS).where(USERS.c.email == body.email)).first()
        if not check_password(body.password, row.password if row else DUMMY) or row is None:
            raise HTTPException(401, "The email or password is not right.")
        start_session(request, response, row.id)
        return {"email": row.email}

    @router.post("/logout", dependencies=safe)
    def logout(request: Request, response: Response):
        with store(request).engine.begin() as c:
            c.execute(sa.delete(SESSIONS).where(SESSIONS.c.token == hashlib.sha256(request.cookies.get(COOKIE, "").encode()).hexdigest()))
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @router.get("/me")
    def me(who: User, request: Request):
        with store(request).engine.connect() as c:
            rows = c.execute(sa.select(UPLOADS.c.id, UPLOADS.c.created, UPLOADS.c.settings).where(UPLOADS.c.user_id == who.id).order_by(UPLOADS.c.created.desc())).all()
        return {"email": who.email, "improve_consent": who.improve_consent, "uploads": [{"id": r.id, "created": r.created, "settings": r.settings} for r in rows]}

    @router.put("/consent", dependencies=safe)
    def consent(body: Consent, who: User, request: Request):
        with store(request).engine.begin() as c:
            c.execute(sa.update(USERS).where(USERS.c.id == who.id).values(improve_consent=body.improve_consent, consent_changed=now(), consent_version=CONSENT_VERSION))
        return {"improve_consent": body.improve_consent}

    @router.post("/uploads", dependencies=safe, status_code=201, openapi_extra={"requestBody": {"content": {"text/csv": {}}, "required": True}})
    async def upload(who: User, request: Request, region: Literal["sydney", "central_coast", "hunter"], kwp: Annotated[float, Query(gt=0.3, le=30)],
                     battery_kwh: Annotated[float, Query(ge=2, le=60)] = 13.5, import_cents: Annotated[float, Query(ge=0, le=200)] = 30,
                     peak_cents: Annotated[float, Query(ge=0, le=300)] = 30, feed_in_cents: Annotated[float, Query(ge=0, le=100)] = 5,
                     stamps: Literal["start", "end"] = "start"):
        from starlette.concurrency import run_in_threadpool
        uploads.check(f"u:{who.id}")
        raw = await request.body()
        h = hh.Household(region, kwp, battery_kwh, import_cents, peak_cents, feed_in_cents)

        def work():
            if feed_in_cents > min(import_cents, peak_cents):
                raise hh.UploadError("The feed-in rate is higher than your electricity rate. Check the two numbers.")
            df, info = hh.parse(raw, stamps)
            result = analyser_of(request).run(df, info, h)
            uid = secrets.token_hex(16)
            with store(request).engine.begin() as c:
                old = c.execute(sa.select(UPLOADS.c.id).where(UPLOADS.c.user_id == who.id).order_by(UPLOADS.c.created.desc()).offset(MAX_UPLOADS - 1)).scalars().all()
                if old:
                    raise hh.UploadError(f"You have {MAX_UPLOADS} saved files. Delete one first.")
                c.execute(sa.insert(UPLOADS).values(id=uid, user_id=who.id, created=now(), settings=vars(h), result=result,
                                                    readings=gzip.compress(df.round(4).to_csv(index_label="interval_end_aest").encode())))
            return {"id": uid, "settings": vars(h), "result": result}
        try:
            return await run_in_threadpool(work)
        except hh.UploadError as e:
            return JSONResponse({"detail": str(e)}, 422)

    def mine(request, who, uid) -> sa.Row:
        with store(request).engine.connect() as c:
            row = c.execute(sa.select(UPLOADS).where(UPLOADS.c.id == uid, UPLOADS.c.user_id == who.id)).first()
        if row is None:
            raise HTTPException(404, "That file was not found.")
        return row

    @router.get("/uploads/{uid}")
    def result(uid: str, who: User, request: Request):
        r = mine(request, who, uid)
        return {"id": r.id, "settings": r.settings, "result": r.result}

    @router.get("/uploads/{uid}/readings.csv")
    def readings(uid: str, who: User, request: Request):
        return PlainTextResponse(gzip.decompress(mine(request, who, uid).readings).decode(), media_type="text/csv",
                                 headers={"Content-Disposition": 'attachment; filename="gridmind-readings.csv"'})

    @router.delete("/uploads/{uid}", dependencies=safe)
    def remove(uid: str, who: User, request: Request):
        mine(request, who, uid)
        with store(request).engine.begin() as c:
            c.execute(sa.delete(UPLOADS).where(UPLOADS.c.id == uid, UPLOADS.c.user_id == who.id))
        return {"ok": True}

    @router.post("/account/delete", dependencies=safe)
    def delete_account(body: Password, who: User, request: Request, response: Response):
        logins.check(f"d:{who.id}")
        if not check_password(body.password, who.password):
            raise HTTPException(403, "The password is not right.")
        with store(request).engine.begin() as c:
            for t in (UPLOADS, SESSIONS):
                c.execute(sa.delete(t).where(t.c.user_id == who.id))
            c.execute(sa.delete(USERS).where(USERS.c.id == who.id))
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    return router


def consented_readings(store: Store) -> pd.DataFrame:
    """Readings from people who currently agree to model improvement, without email, account id or exact settings."""
    with store.engine.connect() as c:
        rows = c.execute(sa.select(UPLOADS.c.readings, UPLOADS.c.settings).join(USERS).where(USERS.c.improve_consent.is_(True))).all()
    parts = [pd.read_csv(pd.io.common.BytesIO(gzip.decompress(r.readings))).assign(home=i, region=r.settings["region"], kwp=round(r.settings["kwp"])) for i, r in enumerate(rows)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


if __name__ == "__main__":
    from .config import ROOT, settings
    df = consented_readings(Store(settings().database_url))
    path = ROOT / "data" / "consented_readings.csv"
    df.to_csv(path, index=False)
    print(json.dumps({"homes": int(df["home"].nunique()) if len(df) else 0, "rows": len(df), "file": str(path)}))
