"""Physics, optimiser, time handling and leakage. No trained models or downloaded data needed."""
import itertools

import numpy as np
import pandas as pd
import pytest
import torch

from gridmind import sim
from gridmind.config import Settings
from gridmind.data import local_to_aest, site_for_postcode
from gridmind.features import ENC, HOR, Panel, fill_gaps, from_relative, known_features, to_relative
from gridmind.optimise import schedule
from gridmind.tft import TFT

B = sim.BATTERY


def test_battery_respects_limits_and_loses_energy():
    soc = np.array([0.0, B.capacity_kwh, 5.0])
    r = sim.step(soc, np.array([-99.0, 99.0, 99.0]), np.zeros(3), np.zeros(3), 0.1, False)
    assert r["soc"][0] == 0 and r["soc"][1] == B.capacity_kwh
    assert r["soc"][2] == pytest.approx(5 + B.power_kw * 0.5 * B.efficiency)
    out = sim.step(r["soc"][2:], np.array([-5.0]), np.zeros(1), np.zeros(1), 0.1, False)
    assert out["soc"][0] < 5.0 and out["grid"][0] == pytest.approx(-2.5)


def test_bill_import_export_and_peak():
    c = sim.costs(np.array([1.0, -1.0]), 0, 0.10, np.array([True, True]))
    assert c["bill"] == pytest.approx([0.10 + B.network_charge, -0.10])
    assert c["objective"][0] - c["bill"][0] == pytest.approx(B.peak_penalty * (1 - B.peak_target_kw / 2))


def test_schedule_beats_every_simple_plan():
    rng = np.random.default_rng(0)
    load, solar, price = rng.uniform(0, 1, (1, 6)), rng.uniform(0, 1, (1, 6)), rng.uniform(-0.3, 0.6, 6)
    peak = np.array([0, 0, 0, 1, 1, 0], bool)

    def total(plan):
        r = sim.rollout(lambda t, s: plan[:, t], load, solar, price, peak, np.array([4.0]))
        return r["objective"].sum()
    best = total(schedule(load, solar, price, peak, np.array([4.0]), end_value=0))
    grid = min(total(np.array([p])) for p in itertools.product((-5, -1.5, 0, 1.5, 5), repeat=6))
    assert best <= grid + 1e-4


def test_homes_do_not_interact_in_joint_solve():
    rng = np.random.default_rng(1)
    load, solar, price, soc = rng.uniform(0, 1, (3, 12)), rng.uniform(0, 1, (3, 12)), rng.uniform(0, 0.5, 12), np.array([0, 5.0, 13.5])
    peak = np.zeros(12, bool)

    def cost(plan, i):
        return sim.rollout(lambda t, s: plan[:, t], load[i], solar[i], price, peak, soc[i])["objective"].sum()
    joint = schedule(load, solar, price, peak, soc, end_value=0)
    alone = np.concatenate([schedule(load[[i]], solar[[i]], price, peak, soc[[i]], end_value=0) for i in range(3)])
    assert cost(joint, slice(None)) == pytest.approx(cost(alone, slice(None)), abs=1e-3)


def test_daylight_saving_is_removed():
    winter = local_to_aest(pd.Series(pd.to_datetime(["2012-07-01"])), np.array([24]))
    summer = local_to_aest(pd.Series(pd.to_datetime(["2012-01-01"])), np.array([24]))
    assert winter[0] == pd.Timestamp("2012-07-01 12:00") and summer[0] == pd.Timestamp("2012-01-01 11:00")
    midnight = local_to_aest(pd.Series(pd.to_datetime(["2012-07-01"])), np.array([48]))
    assert midnight[0] == pd.Timestamp("2012-07-02 00:00")


def test_peak_window_follows_local_clock():
    idx = pd.DatetimeIndex(["2012-07-02 17:30", "2012-07-02 17:00", "2012-07-02 21:00", "2012-07-02 21:30", "2012-01-02 16:30"])
    assert sim.peak_mask(idx).tolist() == [True, False, True, False, True]


def test_postcodes():
    assert [site_for_postcode(p) for p in (2076, 2257, 2300)] == ["sydney", "central_coast", "hunter"]


def test_model_inputs_never_contain_future_readings():
    rng = np.random.default_rng(0)
    T = ENC + HOR + 10
    idx = pd.date_range("2012-01-01 00:30", periods=T, freq="30min")
    known = known_features(idx, rng.uniform(0, 1, (T, 3)))[None]
    y = rng.uniform(0, 1, (2, T, 2)).astype(np.float32)
    z = y.copy()
    z[:, ENC + 5:] = 99
    for relative in (False, True):
        a, b = (Panel(v, known, np.zeros(2, int), np.zeros((2, 2)), relative).windows(np.arange(2), np.full(2, ENC + 5)) for v in (y, z))
        for p, q in zip(a[:4], b[:4]):
            assert np.array_equal(p, q)


def test_attention_is_causal_and_quantiles_are_ordered():
    torch.manual_seed(0)
    m = TFT(10, 12, 2, 2).eval()
    enc, dec, st = torch.randn(2, 168, 10), torch.randn(2, 96, 12), torch.randn(2, 2)
    a = m(enc, dec, st)
    dec2 = dec.clone()
    dec2[:, 50:] += 5
    b = m(enc, dec2, st)
    assert torch.allclose(a[:, :50], b[:, :50], atol=1e-5) and not torch.allclose(a[:, 50:], b[:, 50:])
    assert (a.diff(dim=-1) >= 0).all()


def test_gap_filling_and_price_transform():
    x = np.tile(np.arange(48, dtype=np.float32), 7)[None, :, None].repeat(2, -1)
    y = x.copy()
    y[0, 100:110] = np.nan
    assert np.array_equal(fill_gaps(y), x)
    p = np.array([-500.0, 0, 50, 12000])
    assert from_relative(to_relative(p, 40.0), 40.0) == pytest.approx(p, rel=1e-6, abs=1e-6)


def test_production_refuses_weak_settings():
    pg = "postgresql+psycopg://u:p@db/x"
    with pytest.raises(ValueError, match="API keys"):
        Settings(env="production", database_url=pg, _env_file=None)
    with pytest.raises(ValueError, match="PostgreSQL"):
        Settings(env="production", operator_key="a" * 32, viewer_key="b" * 32, contact_email="privacy@example.com", _env_file=None)
    assert Settings(env="production", database_url=pg, operator_key="a" * 32, viewer_key="b" * 32, contact_email="privacy@example.com", _env_file=None).env == "production"


def test_optimiser_falls_back_to_linear_when_integer_solve_times_out(monkeypatch):
    from types import SimpleNamespace

    from gridmind import optimise
    real, calls = optimise.milp, []

    def flaky(*a, **k):
        calls.append("integrality" in k)
        return SimpleNamespace(x=None, message="time limit") if "integrality" in k else real(*a, **k)
    monkeypatch.setattr(optimise, "milp", flaky)
    plan = schedule(np.full((1, 8), 0.5), np.zeros((1, 8)), np.full(8, -0.5), np.zeros(8, bool), np.array([1.0]))
    assert calls == [True, False] and plan.shape == (1, 8) and (np.abs(plan) <= B.power_kw + 1e-6).all()
