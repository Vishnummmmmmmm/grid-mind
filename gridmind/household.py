"""Turns one household's uploaded readings into a data check, fault days, a 48-hour forecast and battery savings."""
from __future__ import annotations

import base64
import csv
import io
import threading
from dataclasses import dataclass, replace
from datetime import date, timedelta

import httpx
import numpy as np
import pandas as pd

from . import anomaly, sim
from .champion import Forecaster
from .features import ENC, HOR, known_features, make_inputs
from .optimise import schedule

STEP = pd.Timedelta("30min")
REGIONS = {"sydney": ("Sydney", -33.87, 151.21), "central_coast": ("Central Coast", -33.43, 151.34), "hunter": ("Newcastle and Hunter", -32.93, 151.70)}
COLUMNS = ("timestamp", "load_kwh", "solar_kwh")
MIN_DAYS, MAX_DAYS, BACKTEST_DAYS = 14, 400, 60
MAX_BYTES = 5_000_000


class UploadError(ValueError):
    """A problem the user can fix, worded for them."""


@dataclass(frozen=True)
class Household:
    region: str
    kwp: float
    battery_kwh: float
    import_cents: float
    peak_cents: float       # 3 pm to 9 pm local time
    feed_in_cents: float


def parse(raw: bytes, stamps_are: str = "start") -> tuple[pd.DataFrame, dict]:
    """CSV -> half-hourly [solar, load] in kWh, indexed by interval-ending AEST. Also returns what was fixed."""
    if len(raw) > MAX_BYTES:
        raise UploadError("The file is larger than 5 MB. Export a shorter period.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise UploadError("The file is not plain text. In Excel, choose Save as, then CSV UTF-8.") from None
    rows = csv.reader(io.StringIO(text))
    head = [h.strip().lower() for h in next(rows, [])]
    missing = [c for c in COLUMNS if c not in head]
    if missing:
        raise UploadError(f"The first row must name the columns timestamp, load_kwh and solar_kwh. Missing: {', '.join(missing)}.")
    at = [head.index(c) for c in COLUMNS]
    body = [r for r in rows if any(c.strip() for c in r)]
    if len(body) > 150_000:
        raise UploadError("The file has more than 150,000 rows. Export a shorter period.")
    short = next((i for i, r in enumerate(body, 2) if len(r) <= max(at)), None)
    if short:
        raise UploadError(f"Row {short} has fewer columns than the first row.")
    ts = pd.Series([r[at[0]].strip() for r in body])
    for fmt in ("ISO8601", "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S"):
        when = pd.to_datetime(ts, format=fmt, errors="coerce")
        if when.notna().all():
            break
    else:
        bad = int(pd.to_datetime(ts, format="ISO8601", errors="coerce").isna().idxmax())
        raise UploadError(f"Row {bad + 2} has a time that could not be read. Use 2024-07-01 13:30.")
    if when.dt.tz is not None:
        raise UploadError("Use local clock times without a time zone, such as 2024-07-01 13:30.")
    values = []
    for i in at[1:]:
        v = pd.to_numeric(pd.Series([r[i].strip() or "nan" for r in body]), errors="coerce").replace([np.inf, -np.inf], np.nan)
        values.append(v)
    df = pd.DataFrame({"t": when, "load": values[0], "solar": values[1]})
    gap = df["t"].drop_duplicates().sort_values().diff().median()
    if pd.isna(gap) or not pd.Timedelta("5min") <= gap <= pd.Timedelta("1h"):
        raise UploadError("Readings must be 5 to 60 minutes apart.")
    info = {"rows": len(df), "minutes_between_readings": int(gap.total_seconds() // 60), "repeated_rows_removed": int(df.duplicated("t").sum()),
            "blank_or_unreadable": int(df[["load", "solar"]].isna().any(axis=1).sum()), "negative_values_set_to_zero": int((df[["load", "solar"]] < 0).sum().sum())}
    df = df.drop_duplicates("t", keep="last")
    df[["load", "solar"]] = df[["load", "solar"]].clip(lower=0)
    start = df["t"] if stamps_are == "start" else df["t"] - gap
    aware = pd.DatetimeIndex(start).tz_localize("Australia/Sydney", ambiguous=False, nonexistent="NaT")
    df.index = aware.tz_convert("Etc/GMT-10").tz_localize(None)
    df = df[df.index.notna()][["solar", "load"]].sort_index()
    if gap > STEP:  # spread hourly energy over its two half-hours
        half = df / 2
        df = pd.concat([half, half.set_axis(half.index + STEP)]).sort_index()
        df = df[~df.index.duplicated()]
    else:
        need = int(STEP / gap)
        df = df.resample(STEP).sum(min_count=need)
    df.index = df.index + STEP
    full = pd.date_range(df.index[0].ceil(STEP), df.index[-1], freq=STEP)
    df = df.reindex(full)
    if len(df) > MAX_DAYS * 48:
        df = df.iloc[-MAX_DAYS * 48:]
        info["kept_last_days"] = MAX_DAYS
    days = len(df) / 48
    if days < MIN_DAYS:
        raise UploadError(f"The file covers {days:.0f} days. At least {MIN_DAYS} days are needed to learn your pattern.")
    info |= {"days": round(days, 1), "missing_pct": round(100 * float(df.isna().any(axis=1).mean()), 1),
             "from": str(df.index[0] - STEP), "to": str(df.index[-1])}
    if info["missing_pct"] > 10:
        raise UploadError(f"{info['missing_pct']}% of the half-hours are missing. No more than 10% can be missing.")
    if df["load"].mean() < 0.01 or df["load"].quantile(0.99) > 25:
        raise UploadError("The load_kwh values do not look like kWh per reading. Check that they are not watts or running totals.")
    if df["solar"].sum() < 1:
        raise UploadError("There is no solar output in the file. GridMind currently supports homes with solar panels.")
    hour = (df.index - pd.Timedelta("15min")).hour
    if df["solar"][(hour >= 21) | (hour < 4)].sum() > 0.05 * df["solar"].sum():
        raise UploadError("Solar output appears at night. Check that load_kwh and solar_kwh are not swapped and that times are local.")
    return df, info


def fetch_weather(region: str, first: date, last: date, today: date | None = None) -> pd.DataFrame:
    """Hourly UTC weather for the region's city centre. Nothing about the household is sent."""
    today = today or date.today()
    _, lat, lon = REGIONS[region]
    q = {"latitude": lat, "longitude": lon, "hourly": "temperature_2m,shortwave_radiation,cloud_cover"}
    edge = today - timedelta(days=8)  # the archive lags by a few days; the forecast service covers the rest
    calls = []
    if first <= edge:
        calls.append(("https://archive-api.open-meteo.com/v1/archive", q | {"start_date": first, "end_date": min(last, edge)}))
    if last > edge:
        calls.append(("https://api.open-meteo.com/v1/forecast", q | {"start_date": max(first, edge + timedelta(days=1)), "end_date": min(last, today + timedelta(days=14))}))
    parts = []
    for url, params in calls:
        h = httpx.get(url, params={k: str(v) for k, v in params.items()}, timeout=25).raise_for_status().json()["hourly"]
        parts.append(pd.DataFrame({"temp": h["temperature_2m"], "ghi": h["shortwave_radiation"], "cloud": h["cloud_cover"]}, index=pd.to_datetime(h["time"]), dtype=float))
    return pd.concat(parts)


def weather_on(index: pd.DatetimeIndex, hourly: pd.DataFrame) -> np.ndarray:
    w = hourly.copy()
    w.index = w.index + pd.Timedelta(hours=10)
    fine = pd.date_range(w.index[0], w.index[-1], freq=STEP)
    w = pd.DataFrame({"temp": w["temp"].reindex(fine).interpolate(), "ghi": w["ghi"].reindex(fine).bfill(), "cloud": w["cloud"].reindex(fine).interpolate()})
    w = w.reindex(index).ffill(limit=6).bfill(limit=6)
    if w.isna().any().any():
        raise RuntimeError("weather does not cover the period")
    return w.to_numpy(np.float32)


def tariff(index: pd.DatetimeIndex, h: Household) -> tuple[np.ndarray, np.ndarray]:
    start = (index - STEP - pd.Timedelta(hours=10)).tz_localize("UTC").tz_convert("Australia/Sydney").hour
    peak = (start >= 15) & (start < 21)
    return np.where(peak, h.peak_cents, h.import_cents) / 100, np.full(len(index), h.feed_in_cents / 100)


class Analyser:
    def __init__(self, m1: Forecaster, ae, clf, threshold):
        self.m1, self.ae, self.clf, self.threshold = m1, ae, clf, threshold
        self.lock = threading.Semaphore(2)

    def run(self, df: pd.DataFrame, info: dict, h: Household, weather=fetch_weather) -> dict:
        with self.lock:
            return self._run(df, info, h, weather)

    def _run(self, df, info, h, weather) -> dict:
        n = len(df)
        index = df.index.append(pd.date_range(df.index[-1] + STEP, periods=HOR, freq=STEP))
        try:
            hourly = weather(h.region, (index[0] - pd.Timedelta(days=2)).date(), (index[-1] + pd.Timedelta(days=1)).date())
        except httpx.HTTPError:
            raise UploadError("The weather service is not responding. Your file was fine: please try again in a few minutes.") from None
        known = known_features(index, weather_on(index, hourly))
        raw = df.to_numpy(np.float32)
        unit = np.array([h.kwp, max(float(np.nanmean(raw[:, 1])), 0.05)], np.float32)
        y = raw / unit
        static = np.array([[np.log1p(unit[0]), np.log(unit[1])]], np.float32)

        def bands(origin: np.ndarray) -> np.ndarray:
            t = origin[:, None]
            enc, dec, st, level = make_inputs(y[t + np.arange(-ENC, 0)], known[t + np.arange(-ENC, HOR)], np.repeat(static, len(origin), 0), False)
            return self.m1.predict("home", enc, dec, st, level) * unit[None, None, :, None]
        ahead = bands(np.array([n]))[0]
        out = {"data": info, "forecast": {"timestamps": self._local(index[n:]), "solar_kwh": ahead[:, 0].round(3).tolist(), "load_kwh": ahead[:, 1].round(3).tolist()}}
        out["faults"] = self._faults(y, known, static, df.index)
        out["battery"] = self._battery(raw, bands, index, h, n)
        # Every whole day as a column of 48 brightness values, for the page's sunshine picture.
        first = int(np.flatnonzero(df.index.hour * 2 + df.index.minute // 30 == 1)[0])
        days = raw[first:first + (n - first) // 48 * 48, 0].reshape(-1, 48)
        top = max(float(np.nanquantile(days, 0.995)), 1e-3)
        out["sunshine"] = {"first_day": str(df.index[first].date()), "days": len(days),
                           "levels": base64.b64encode((255 * np.clip(np.nan_to_num(days) / top, 0, 1)).astype(np.uint8).tobytes()).decode()}
        last = slice(max(0, n - 48 * 14), n)
        out["history"] = {"timestamps": self._local(df.index[last]), "solar_kwh": self._clean(raw[last, 0]), "load_kwh": self._clean(raw[last, 1])}
        return out

    @staticmethod
    def _clean(v):
        return [None if np.isnan(x) else round(float(x), 3) for x in v]

    @staticmethod
    def _local(index) -> list[str]:
        return [t.isoformat(timespec="minutes") for t in (index - pd.Timedelta(hours=10)).tz_localize("UTC").tz_convert("Australia/Sydney").tz_localize(None)]

    def _faults(self, y, known, static, index) -> dict:
        need = ENC + anomaly.DAY
        ends = np.arange(need, len(y) + 1, 48)
        t = ends[:, None]
        hist, k = np.nan_to_num(y[t + np.arange(-need, 0)]), known[t + np.arange(-need, HOR - anomaly.DAY)]
        X, _ = anomaly.score_windows(np.repeat(static, len(ends), 0), self.m1.tft["home"], self.ae, hist, k)
        p = self.clf.predict_proba(X)
        dead = anomaly.solar_is_dead(hist[:, -anomaly.DAY:, 0], k[:, ENC:ENC + anomaly.DAY, 1])
        hit = np.flatnonzero((1 - p[:, 0] > self.threshold) | dead)
        days = [{"day_ending": self._local(index[[ends[i] - 1]])[0], "kind": "no_solar" if dead[i] else "tampering" if p[i, 2] > p[i, 1] else "fault"} for i in hit]
        return {"days_checked": len(ends), "flagged": days}

    def _battery(self, raw, bands, index, h: Household, n: int) -> dict:
        b = replace(sim.BATTERY, capacity_kwh=h.battery_kwh, power_kw=min(5.0, h.battery_kwh / 2), peak_penalty=0.0)
        lo = max(ENC, n - BACKTEST_DAYS * 48)
        org = np.arange(lo, n, 12)
        f = bands(org)[..., 1].astype(float)
        buy, sell = tariff(index, h)
        actual = np.nan_to_num(raw)
        solar, load = actual[:, 0:1].T.astype(float), actual[:, 1:2].T.astype(float)
        off = np.zeros(len(index), bool)

        def money(grid):
            return np.maximum(grid, 0) * buy[lo:n] - np.maximum(-grid, 0) * sell[lo:n]

        def follow(policy):
            soc, grid = np.zeros(1), np.empty(n - lo)
            for t in range(lo, n):
                r = sim.step(soc, policy(t, soc), load[:, t], solar[:, t], sell[t], False, b)
                soc, grid[t - lo] = r["soc"], r["grid"][0]
            return grid
        state: dict = {}

        def smart(t, soc):
            i = (t - lo) // 12
            if state.get("i") != i:
                state["i"] = i
                state["plan"] = schedule(f[i, :, 1][None], f[i, :, 0][None], sell[org[i]:org[i] + HOR], off[:HOR], soc, b,
                                         end_value=0.5 * float(buy[lo:n].mean() + sell[0]), import_price=buy[org[i]:org[i] + HOR])[0]
            return state["plan"][t - org[i]][None]
        none = money(load[0, lo:n] - solar[0, lo:n]).sum()
        simple = money(follow(lambda t, soc: -(load[:, t - 1] - solar[:, t - 1]) / sim.DT)).sum()
        gm = money(follow(smart)).sum()
        return {"days": round((n - lo) / 48, 1), "cost_without": round(float(none), 2), "cost_simple": round(float(simple), 2), "cost_gridmind": round(float(gm), 2),
                "saving_simple": round(float(none - simple), 2), "saving_gridmind": round(float(none - gm), 2), "battery_kwh": h.battery_kwh}
