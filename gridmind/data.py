"""Raw files -> clean, quality-checked, time-aligned 30-minute arrays.

All timestamps are interval-ending in AEST (UTC+10, no daylight saving), which is NEM market time.
Ausgrid meters report local clock time, so summer readings are shifted back one hour here.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "processed"
START, END = pd.Timestamp("2010-07-01 00:30"), pd.Timestamp("2013-07-01 00:00")
INDEX = pd.date_range(START, END, freq="30min")
# Chronological split. The dispatch and forecast results are reported on TEST only.
TRAIN_END, VALID_END = pd.Timestamp("2011-07-01"), pd.Timestamp("2012-01-01")
MAX_FILL = 2  # half-hours: gaps up to one hour are forward filled, longer gaps stay missing
# Published in "Ausgrid solar home electricity data notes (Aug 2014)".
PUBLISHED = {2010: (6980, 2119), 2011: (6596, 2083), 2012: (6387, 2181)}


class DataQualityError(RuntimeError):
    pass


def require(ok: bool, message: str) -> None:
    if not ok:
        raise DataQualityError(message)


def site_for_postcode(pc: int) -> str:
    if 2250 <= pc <= 2263:
        return "central_coast"
    return "hunter" if 2264 <= pc <= 2490 else "sydney"


def local_to_aest(day: pd.Series, half_hours: np.ndarray) -> pd.DatetimeIndex:
    """Map a local date and a 1..48 half-hour-ending column to AEST. Nonexistent hours become NaT."""
    # Localise the interval start: 00:00 endings then stay attached to the right day.
    start = pd.DatetimeIndex(day + pd.to_timedelta((half_hours - 1) * 30, unit="min"))
    aware = start.tz_localize("Australia/Sydney", ambiguous=False, nonexistent="NaT")
    return aware.tz_convert("Etc/GMT-10").tz_localize(None) + pd.Timedelta("30min")


def read_ausgrid(year: int) -> pd.DataFrame:
    with zipfile.ZipFile(RAW / f"ausgrid_{year}.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(name) as f:
            df = pd.read_csv(f, skiprows=1)
    df = df.rename(columns={"Generator Capacity": "kwp", "Consumption Category": "channel", "date": "day"})
    fmt = "%d-%b-%y" if "-" in str(df["day"].iloc[0]) else "%d/%m/%Y"
    df["day"] = pd.to_datetime(df["day"], format=fmt)
    return df


def build_homes() -> tuple[dict[str, np.ndarray], pd.DataFrame, dict]:
    frames, report = [], {}
    for year in PUBLISHED:
        df = read_ausgrid(year)
        slots = list(df.columns[5:53])
        require(len(slots) == 48 and df["Customer"].nunique() == 300, f"{year}: unexpected layout")
        annual = df.groupby("channel")[slots].sum().sum(axis=1) / 300
        use, gen = annual.get("GC", 0) + annual.get("CL", 0), annual["GG"]
        want_use, want_gen = PUBLISHED[year]
        require(abs(use / want_use - 1) < 0.01, f"{year}: consumption {use:.0f} != published {want_use}")
        require(abs(gen / want_gen - 1) < 0.01, f"{year}: generation {gen:.0f} != published {want_gen}")
        report[str(year)] = {"consumption_kwh": round(use), "published_consumption_kwh": want_use,
                             "generation_kwh": round(gen), "published_generation_kwh": want_gen}
        frames.append(df[["Customer", "kwp", "Postcode", "channel", "day", *slots]].set_axis(
            ["home", "kwp", "postcode", "channel", "day", *range(1, 49)], axis=1))
    df = pd.concat(frames, ignore_index=True)
    dupes = int(df.duplicated(["home", "channel", "day"]).sum())
    df = df.drop_duplicates(["home", "channel", "day"])
    homes = df.groupby("home").agg(kwp=("kwp", "last"), postcode=("postcode", "last"))
    ids = homes.index.to_numpy()
    out = {c: np.full((len(ids), len(INDEX)), np.nan, np.float32) for c in ("GC", "CL", "GG")}
    slot = np.arange(1, 49)
    for channel, g in df.groupby("channel"):
        stamps = local_to_aest(pd.Series(np.repeat(g["day"].to_numpy(), 48)), np.tile(slot, len(g)))
        pos = INDEX.get_indexer(stamps)
        row = np.repeat(np.searchsorted(ids, g["home"].to_numpy()), 48)
        ok = pos >= 0
        out[channel][row[ok], pos[ok]] = g[list(slot)].to_numpy(np.float32).ravel()[ok]
    # A home with no controlled-load circuit reports no CL rows: that is zero, not missing.
    out["CL"] = np.where(np.isnan(out["CL"]) & ~np.isnan(out["GC"]), 0, out["CL"])
    raw = {"load": out["GC"] + out["CL"], "solar": out["GG"]}
    negatives = int(sum((v < 0).sum() for v in raw.values()))
    clean = {k: pd.DataFrame(np.clip(v, 0, None).T).ffill(limit=MAX_FILL).to_numpy(np.float32).T
             for k, v in raw.items()}
    # Drop homes with long gaps, swapped channels (output at night) or implausible yield.
    hour = (INDEX - pd.Timedelta("15min")).hour
    night = (hour >= 21) | (hour < 4)
    missing = np.maximum(np.isnan(clean["load"]).mean(1), np.isnan(clean["solar"]).mean(1))
    total = np.nansum(clean["solar"], 1)
    night_share = np.nansum(clean["solar"][:, night], 1) / np.maximum(total, 1e-6)
    yield_kwp = total / 3 / homes["kwp"].to_numpy()
    homes["reason"] = np.select(
        [missing > 0.02, night_share > 0.01, (yield_kwp < 400) | (yield_kwp > 2000)],
        ["missing", "swapped_or_night_output", "implausible_yield"], "")
    keep = (homes["reason"] == "").to_numpy()
    homes["site"] = homes["postcode"].map(site_for_postcode)
    report |= {"duplicates_removed": dupes, "negative_values_clipped": negatives, "homes_kept": int(keep.sum()),
               "homes_dropped": homes.loc[~keep, "reason"].value_counts().to_dict()}
    return {k: v[keep] for k, v in clean.items()}, homes[keep].drop(columns="reason").reset_index(), report


def read_price() -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in sorted(RAW.glob("aemo_*.csv"))])
    df["t"] = pd.to_datetime(df["SETTLEMENTDATE"])
    df = df.drop_duplicates("t").set_index("t").sort_index()
    df = df.rename(columns={"RRP": "price", "TOTALDEMAND": "demand"})[["price", "demand"]].reindex(INDEX)
    require(df.notna().all().all(), "AEMO price series has gaps")
    require(df["price"].between(-1000, 14500).all(), "AEMO price outside market limits")
    return df  # $/MWh and MW


def read_weather(site: str, index: pd.DatetimeIndex, utc_offset_h: float) -> pd.DataFrame:
    """Open-Meteo is hourly UTC. Radiation is the mean of the preceding hour, the rest is instantaneous."""
    df = pd.read_csv(RAW / f"weather_{site}.csv", skiprows=3)
    df.columns = ["t", "temp", "ghi", "cloud"]
    df.index = pd.to_datetime(df.pop("t")) + pd.Timedelta(hours=utc_offset_h)
    step = index[1] - index[0]
    if step < pd.Timedelta("1h"):
        fine = pd.date_range(df.index[0], df.index[-1], freq=step)
        df = pd.DataFrame({"temp": df["temp"].reindex(fine).interpolate(), "ghi": df["ghi"].reindex(fine).bfill(),
                           "cloud": df["cloud"].reindex(fine).interpolate()})
    df = df.reindex(index)
    require(df.notna().all().all(), f"weather {site} has gaps")
    require(df["ghi"].between(0, 1400).all() and df["temp"].between(-40, 55).all(), f"weather {site} out of range")
    return df


def build() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    values, homes, report = build_homes()
    price = read_price()
    sites = sorted(homes["site"].unique())
    weather = np.stack([read_weather(s, INDEX, 10).to_numpy(np.float32) for s in sites])
    np.savez(PROCESSED / "homes.npz", load=values["load"], solar=values["solar"], weather=weather,
             price=price["price"].to_numpy(np.float32), demand=price["demand"].to_numpy(np.float32),
             home=homes["home"].to_numpy(), kwp=homes["kwp"].to_numpy(np.float32),
             site=homes["site"].map(sites.index).to_numpy(), time=INDEX.to_numpy())
    # Alignment check: solar must follow irradiance best with no time shift.
    fleet = np.nanmean(values["solar"], 0)
    ghi = weather[sites.index("sydney"), :, 1]
    lags = {k: float(np.corrcoef(fleet[4:-4], np.roll(ghi, k)[4:-4])[0, 1]) for k in range(-3, 4)}
    best = max(lags, key=lags.get)
    require(abs(best) <= 1, f"solar and irradiance are misaligned by {best} half-hours")
    report |= {"solar_irradiance_correlation_by_lag": {str(k): round(v, 4) for k, v in lags.items()},
               "rows": int(values["load"].size), "period": [str(START), str(END)], "sites": sites}
    (ROOT / "reports" / "data_quality.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
