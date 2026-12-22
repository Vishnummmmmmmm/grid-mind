import numpy as np
import pandas as pd
import pytest

from gridmind.household import UploadError, parse


def make(freq="30min", days=20, start="2024-05-01", fmt="%Y-%m-%d %H:%M", scale=1.0):
    t = pd.date_range(start, periods=int(pd.Timedelta(days=days) / pd.Timedelta(freq)), freq=freq)
    sun = np.clip(np.sin((t.hour + t.minute / 60 - 6) / 12 * np.pi), 0, None) * ((t.hour >= 6) & (t.hour < 18))
    return pd.DataFrame({"timestamp": t.strftime(fmt), "load_kwh": 0.4 * scale, "solar_kwh": (sun * scale).round(5)})


def raw(df):
    return df.to_csv(index=False).encode()


@pytest.mark.parametrize(("freq", "scale"), [("5min", 1 / 6), ("15min", 0.5), ("30min", 1), ("1h", 2)])
def test_every_spacing_gives_the_same_energy(freq, scale):
    df = make(freq, scale=scale)
    out, info = parse(raw(df))
    assert out["load"].sum() == pytest.approx(df["load_kwh"].sum(), rel=1e-3) and out["solar"].sum() == pytest.approx(df["solar_kwh"].sum(), rel=1e-3)
    assert info["missing_pct"] == 0 and len(out) == 20 * 48


def test_start_and_end_stamps_and_summer_time():
    winter, _ = parse(raw(make(start="2024-06-01")))
    assert winter.index[0] == pd.Timestamp("2024-06-01 00:30")
    end, _ = parse(raw(make(start="2024-06-01")), "end")
    assert end.index[0] == pd.Timestamp("2024-06-01 00:00")
    summer, _ = parse(raw(make(start="2024-01-01")))
    assert summer.index[0] == pd.Timestamp("2023-12-31 23:30")


def test_clock_change_does_not_break_upload():
    for start in ("2024-03-28", "2024-09-28"):
        out, info = parse(raw(make(start=start)))
        assert out.index.is_unique and info["missing_pct"] < 1


def test_australian_dates_and_messy_values():
    df = make(fmt="%d/%m/%Y %H:%M").astype(object)
    df.loc[5, "load_kwh"], df.loc[6, "load_kwh"], df.loc[7, "load_kwh"] = "", "n/a", -1
    out, info = parse(raw(pd.concat([df, df.iloc[[3]]])))
    assert info["blank_or_unreadable"] == 2 and info["negative_values_set_to_zero"] == 1 and info["repeated_rows_removed"] == 1
    assert out.index[0].month == 5


@pytest.mark.parametrize(("data", "message"), [
    (b"", "first row"), (b"a,b\n1,2\n", "Missing"), (b"\xff\xfe\x00", "not plain text"), (raw(make(days=5)), "14 days"),
    (b"timestamp,load_kwh,solar_kwh\nhello,1,1\nworld,1,1\n", "could not be read"), (b"timestamp,load_kwh,solar_kwh\n2024-01-01 00:00,1\n", "Row 2"),
    (raw(make().assign(solar_kwh=0)), "no solar"), (raw(make().assign(load_kwh=500)), "do not look like kWh"),
    (raw(make().iloc[::2].sample(frac=0.7, random_state=0).sort_index()), "missing"), (raw(make("1D", 40)), "minutes apart")])
def test_problems_are_explained(data, message):
    with pytest.raises(UploadError, match=message):
        parse(data)
