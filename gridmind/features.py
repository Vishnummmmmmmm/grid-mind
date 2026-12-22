"""Window construction shared by training, evaluation and the live API (no train/serve skew).

A window is 7 days of history (336 half-hours) plus a 48-hour horizon (96 half-hours).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

ENC, HOR = 336, 96
QUANTILES = (0.1, 0.5, 0.9)
WEATHER_SCALE = np.array([40.0, 1000.0, 100.0], np.float32)  # temp C, irradiance W/m2, cloud %
KNOWN = ["temp", "ghi", "cloud", "hour_sin", "hour_cos", "year_sin", "year_cos", "day_off"]


@lru_cache(maxsize=16)
def _holidays(country: str, subdiv: str | None, years: tuple[int, ...]):
    return holidays.country_holidays(country, subdiv=subdiv, years=years)


def known_features(index: pd.DatetimeIndex, weather: np.ndarray, tz: str = "Australia/Sydney",
                   utc_offset_h: float = 10, country: str = "AU", subdiv: str | None = "NSW") -> np.ndarray:
    """Inputs known ahead of time. `index` is interval-ending; people follow local clock time."""
    step = pd.Timedelta("15min")
    local = (index - step - pd.Timedelta(hours=utc_offset_h)).tz_localize("UTC").tz_convert(tz)
    hour = (local.hour + local.minute / 60).to_numpy() * 2 * np.pi / 24
    year = local.dayofyear.to_numpy() * 2 * np.pi / 365.25
    hol = _holidays(country, subdiv, tuple(sorted(set(local.year))))
    days, inverse = np.unique(np.array(local.date), return_inverse=True)
    off = np.array([d.weekday() >= 5 or d in hol for d in days])[inverse]
    cal = np.stack([np.sin(hour), np.cos(hour), np.sin(year), np.cos(year), off], -1).astype(np.float32)
    return np.concatenate([np.asarray(weather, np.float32) / WEATHER_SCALE, cal], -1)


@dataclass
class Panel:
    """y: [series, time, 2]; known: [site, time, features]; static: [series, k]; relative=price mode."""
    y: np.ndarray
    known: np.ndarray
    site: np.ndarray
    static: np.ndarray
    relative: bool = False

    def windows(self, series: np.ndarray, origin: np.ndarray, future: bool = True):
        """origin = index of the first forecast step. Returns model inputs, targets and price level."""
        t = origin[:, None] + np.arange(-ENC, HOR)
        past = self.y[series[:, None], t[:, :ENC]]
        target = self.y[series[:, None], t[:, ENC:]] if future else None
        return *make_inputs(past, self.known[self.site[series][:, None], t], self.static[series], self.relative), target


def make_inputs(past: np.ndarray, known: np.ndarray, static: np.ndarray, relative: bool):
    """past [B,336,2], known [B,432,F] -> encoder inputs, decoder inputs, static, level."""
    level = np.ones(len(past), np.float32)
    past = fill_gaps(past)
    if relative:  # price channel is expressed relative to its own 7-day median
        level = np.maximum(np.abs(np.median(past[..., 0], 1)), 10).astype(np.float32)
        past = past.copy()
        past[..., 0] = to_relative(past[..., 0], level[:, None])
    lag_week = past[:, :HOR]                      # same time last week
    lag_day = np.tile(past[:, -48:], (1, 2, 1))   # most recent full day, repeated
    # History is averaged to hourly steps (168 instead of 336): half the compute, same week of context.
    enc = np.concatenate([known[:, :ENC], past], -1).astype(np.float32)
    enc = enc.reshape(len(enc), ENC // 2, 2, -1).mean(2)
    dec = np.concatenate([known[:, ENC:], lag_week, lag_day], -1).astype(np.float32)
    return enc, dec, static.astype(np.float32), level


def fill_gaps(past: np.ndarray) -> np.ndarray:
    """Fill missing history with the same slot a day later/earlier, then zero."""
    if not np.isnan(past).any():
        return past
    past = past.copy()
    for shift in (48, -48, 96, -96, 144, -144):
        gap = np.isnan(past)
        moved = np.roll(past, shift, 1)
        past[gap] = moved[gap]
    return np.nan_to_num(past)


def to_relative(price, level):
    return np.arcsinh((price - level) / level)


def from_relative(value, level):
    return level + level * np.sinh(np.clip(value, -8, 8))
