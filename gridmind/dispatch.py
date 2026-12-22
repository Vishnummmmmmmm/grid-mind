"""M3: controllers and back-test. Forecasts refresh every 6 hours, setpoints are issued every 30 minutes.

Controllers only ever see telemetry up to the previous half-hour plus M1 forecasts.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from . import forecast, sim
from .champion import Forecaster
from .data import INDEX, PROCESSED, ROOT
from .features import ENC, HOR
from .forecast import ART, CUT_TRAIN, CUT_VALID, fleet_split
from .optimise import schedule

REFRESH = 12               # half-hours between forecast refreshes
BINS = 8                   # 3-hour blocks covering the next 24 h
OBS = 7 + 5 * BINS


def origins(lo: int, hi: int) -> np.ndarray:
    return np.arange(max(lo, ENC), hi, REFRESH)


def home_forecasts(panel, scale, kwp, model: Forecaster, homes, org) -> np.ndarray:
    """[home, origin, 96, 2, 3] in kWh per half-hour."""
    out = np.empty((len(homes), len(org), HOR, 2, 3), np.float16)
    known = np.pad(panel.known, ((0, 0), (0, HOR), (0, 0)), mode="edge")  # only pads past the end of the data
    p = forecast.Panel(panel.y, known, panel.site, panel.static)
    for i, h in enumerate(homes):
        enc, dec, st, level, _ = p.windows(np.full(len(org), h), org, future=False)
        q = model.predict("home", enc, dec, st, level)
        out[i] = q * np.array([kwp[h], scale[h]], np.float32)[None, None, :, None]
    return out


def price_forecasts(panel, model: Forecaster, org) -> np.ndarray:
    """[origin, 96, 3] in $ per kWh."""
    p = forecast.Panel(panel.y, np.pad(panel.known, ((0, 0), (0, HOR), (0, 0)), mode="edge"), panel.site, panel.static, True)
    enc, dec, st, level, _ = p.windows(np.zeros(len(org), int), org, future=False)
    return (model.predict("price", enc, dec, st, level)[:, :, 0] / 1000).astype(np.float32)


def observe(last_load, last_solar, last_price, peak_now, hour_sin, hour_cos, home_bins, price_bins) -> np.ndarray:
    """Agent observation without state of charge (column 0 is filled in at decision time)."""
    n = len(last_load)
    o = np.zeros((n, OBS), np.float32)
    o[:, 1], o[:, 2], o[:, 3] = last_load, last_solar, squash(last_price)
    o[:, 4], o[:, 5], o[:, 6] = peak_now, hour_sin, hour_cos
    o[:, 7:7 + 2 * BINS] = home_bins
    o[:, 7 + 2 * BINS:] = price_bins
    return o


def squash(price):
    return np.arcsinh(np.asarray(price) / 0.05)


def binned(x: np.ndarray) -> np.ndarray:
    """Mean over 3-hour blocks along axis 1 (length 48)."""
    return x.reshape(x.shape[0], BINS, 6, *x.shape[2:]).mean(2)


def build_obs(load, solar, price, peak, known, fc_home, fc_price, org, lo, hi) -> np.ndarray:
    """[home, time, OBS] for time in [lo, hi). fc_* are indexed by origin."""
    n, T = len(load), hi - lo
    out = np.empty((n, T, OBS), np.float32)
    for j, t in enumerate(range(lo, hi)):
        k = np.searchsorted(org, t, "right") - 1
        lead = t - org[k]
        f = fc_home[:, k, lead:lead + 48].astype(np.float32)
        hb = binned(f[..., 1]).transpose(0, 2, 1).reshape(n, -1)
        pb = squash(binned(fc_price[k][None, lead:lead + 48])).transpose(0, 2, 1).reshape(1, -1)
        out[:, j] = observe(load[:, t - 1], solar[:, t - 1], price[t - 1], peak[t], known[t, 3], known[t, 4], hb, pb)
    return out


class FleetEnv(VecEnv):
    """Week-long episodes on random homes and start dates, stepped as one batch."""

    def __init__(self, obs, load, solar, price, peak, n_envs=128, length=336, seed=0):
        self.data = (obs, load, solar, price, peak)
        self.length, self.rng = length, np.random.default_rng(seed)
        super().__init__(n_envs, gym.spaces.Box(-np.inf, np.inf, (OBS,), np.float32), gym.spaces.Box(-1, 1, (1,), np.float32))
        self.h, self.t, self.end, self.soc = (np.zeros(n_envs, int) for _ in range(4))

    def _start(self, idx):
        obs, *_ = self.data
        self.h[idx] = self.rng.integers(0, len(obs), len(idx))
        self.t[idx] = self.rng.integers(0, obs.shape[1] - self.length - 1, len(idx))
        self.end[idx] = self.t[idx] + self.length
        self.soc = self.soc.astype(float)
        self.soc[idx] = self.rng.uniform(0, sim.BATTERY.capacity_kwh, len(idx))

    def _obs(self):
        o = self.data[0][self.h, self.t].copy()
        o[:, 0] = self.soc / sim.BATTERY.capacity_kwh
        return o

    def reset(self):
        self._start(np.arange(self.num_envs))
        return self._obs()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        obs, load, solar, price, peak = self.data
        use, s, p, k = load[self.h, self.t], solar[self.h, self.t], price[self.t], peak[self.t]
        last = obs[self.h, self.t]
        r = sim.step(self.soc, to_power(self.actions[:, 0], last[:, 1], last[:, 2]), use, s, p, k)
        gain = sim.costs(use - s, 0, p, k)["objective"] - r["objective"]
        # Stored energy is credited at a typical value so charging is not punished before it pays off.
        gain += 0.12 * (r["soc"] - self.soc)
        self.soc, self.t = r["soc"], self.t + 1
        done = self.t >= self.end
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            last, idx = self._obs(), np.flatnonzero(done)
            for i in idx:
                infos[i] = {"terminal_observation": last[i], "TimeLimit.truncated": True}
            self._start(idx)
        return self._obs(), np.clip(10 * gain, -10, 10).astype(np.float32), done, infos

    def close(self): ...
    def get_attr(self, name, indices=None): return [getattr(self, name, None)] * self.num_envs
    def set_attr(self, name, value, indices=None): setattr(self, name, value)
    def env_method(self, name, *a, indices=None, **k): return [None] * self.num_envs
    def env_is_wrapped(self, cls, indices=None): return [False] * self.num_envs


def rule_action(soc, last_load, last_solar, peak_now):
    """Charge from surplus solar, cover the home's own load 5-9 pm."""
    net = (last_load - last_solar) / sim.DT
    return np.where(peak_now, -np.maximum(net, 0), np.maximum(-net, 0))


def to_power(action, last_load, last_solar):
    """The agent adjusts plain self-consumption. Squaring gives fine control near zero, where homes usually operate:
    with a direct -5..5 kW action, exploration noise dwarfs the ~1 kW a home has to shift and the agent learns to do nothing."""
    return (last_solar - last_load) / sim.DT + sim.BATTERY.power_kw * action * np.abs(action)


def agent_action(agent, obs, soc):
    obs = obs.copy()
    obs[:, 0] = soc / sim.BATTERY.capacity_kwh
    return to_power(agent.predict(obs, deterministic=True)[0][:, 0], obs[:, 1], obs[:, 2])


# ---- stages: each writes its own file so independent parts can run side by side ----

def cache(which: str) -> None:
    a = forecast.load_arrays()
    panel, scale = forecast.home_panel(a)
    test, train = fleet_split(a)
    homes, lo, hi = (test, CUT_VALID, len(INDEX)) if which == "test" else (train, 0, CUT_TRAIN)
    org, m1 = origins(lo - REFRESH, hi), Forecaster(threads=4)
    np.savez(PROCESSED / f"fc_{which}.npz", homes=homes, org=org, home=home_forecasts(panel, scale, a["kwp"], m1, homes, org),
             price=price_forecasts(forecast.price_panel(a), m1, org))


def problem(which: str) -> dict:
    a = forecast.load_arrays()
    with np.load(PROCESSED / f"fc_{which}.npz") as z:
        fc = {k: z[k] for k in z.files}
    lo, hi = (CUT_VALID, len(INDEX)) if which == "test" else (int(fc["org"][0]) + 1, CUT_TRAIN)
    h = fc["homes"]
    return dict(load=a["load"][h], solar=a["solar"][h], price=a["price"] / 1000, peak=sim.peak_mask(INDEX),
                known=forecast.home_panel(a)[0].known[-1], fc=fc, lo=lo, hi=hi, a=a)


def view(p):
    s = slice(p["lo"], p["hi"])
    return p["load"][:, s], p["solar"][:, s], p["price"][s], p["peak"][s]


def train_agent(steps: int, threads: int) -> None:
    torch.set_num_threads(threads)
    p = problem("train")
    p["price"] = np.clip(p["price"], -0.3, 2.0)  # rare $10+/kWh spikes would swamp learning; tests keep them
    obs = build_obs(p["load"], p["solar"], p["price"], p["peak"], p["known"], p["fc"]["home"], p["fc"]["price"], p["fc"]["org"], p["lo"], p["hi"])
    env = FleetEnv(obs, *view(p))
    agent = PPO("MlpPolicy", env, n_steps=128, batch_size=2048, n_epochs=8, learning_rate=lambda f: 6e-4 * f + 3e-5, gamma=0.99,
                gae_lambda=0.95, ent_coef=0.0, seed=0, device="cpu", policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.2))
    agent.learn(steps)
    agent.save(ART / "agent")
    print("trained", steps, flush=True)


def _mpc(args):
    load, solar, price, peak, soc = args
    return schedule(load, solar, price, peak, soc)


def _perfect(args):
    load, solar, price, peak, keep = args
    return schedule(load, solar, price, peak, np.zeros(len(load)))[:, keep]


def backtest_perfect(workers: int) -> None:
    """Upper bound: the MILP sees the true future. Six-week blocks with a two-day overlap each side."""
    p = problem("test")
    L, S, P, K = view(p)
    T, block, pad = L.shape[1], 2016, 96
    jobs = []
    for g in range(0, len(L), 5):
        for a in range(0, T, block):
            i, j = max(0, a - pad), min(T, a + block + pad)
            jobs.append((L[g:g + 5, i:j], S[g:g + 5, i:j], P[i:j], K[i:j], slice(a - i, min(a + block, T) - i)))
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_perfect, jobs))
    per = len(range(0, T, block))
    act = np.concatenate([np.concatenate(res[g * per:(g + 1) * per], 1) for g in range(len(res) // per)])
    np.save(PROCESSED / "act_perfect.npy", act.astype(np.float32))


def _mpc_homes(args):
    """Closed loop for a few homes: re-plan every 6 hours from the true state of charge."""
    load, solar, price, peak, fh, fp, org, lo, hi = args
    act, soc = np.zeros((len(load), hi - lo), np.float32), np.zeros(len(load))
    for k, o in enumerate(org):
        a, b = max(o, lo), min(o + REFRESH, hi)
        if a >= b:
            continue
        lead = a - o
        f = fh[:, k, lead:, :, 1].astype(float)
        n = min(HOR - lead, len(peak) - a)
        plan = schedule(f[:, :n, 1], f[:, :n, 0], fp[k, lead:lead + n, 1].astype(float), peak[a:a + n], soc)
        for t in range(a, b):
            act[:, t - lo] = plan[:, t - a]
            soc = sim.step(soc, plan[:, t - a], load[:, t], solar[:, t], price[t], peak[t])["soc"]
    return act


def backtest_mpc(workers: int) -> None:
    p = problem("test")
    f, n = p["fc"], len(p["load"])
    groups = np.array_split(np.arange(n), workers)
    jobs = [(p["load"][g], p["solar"][g], p["price"], p["peak"], f["home"][g], f["price"], f["org"], p["lo"], p["hi"]) for g in groups]
    with ProcessPoolExecutor(workers) as ex:
        np.save(PROCESSED / "act_mpc.npy", np.concatenate(list(ex.map(_mpc_homes, jobs))))


def report(threads: int) -> dict:
    torch.set_num_threads(threads)
    p = problem("test")
    L, S, P, K = view(p)
    obs = build_obs(p["load"], p["solar"], p["price"], p["peak"], p["known"], p["fc"]["home"], p["fc"]["price"], p["fc"]["org"], p["lo"], p["hi"])
    agent = PPO.load(ART / "agent", device="cpu")
    fixed = {k: np.load(PROCESSED / f"act_{k}.npy") for k in ("perfect", "mpc")}
    policies = {
        "rule": lambda t, soc: rule_action(soc, obs[:, t, 1], obs[:, t, 2], K[t]),
        "ppo": lambda t, soc: agent_action(agent, obs[:, t], soc),
        "milp_with_m1_forecast": lambda t, soc: fixed["mpc"][:, t],
        "milp_perfect_foresight": lambda t, soc: fixed["perfect"][:, t],
    }
    out = {"homes": len(L), "half_hours": L.shape[1], "battery": vars(sim.BATTERY), "controllers": {}}
    for name, pol in policies.items():
        out["controllers"][name] = sim.summarise(sim.rollout(pol, L, S, P, K), L, S, P, K)
    best = out["controllers"]["milp_perfect_foresight"]
    for r in out["controllers"].values():
        r["pct_of_perfect_objective"] = 100 * r["objective_gain_per_home_year"] / best["objective_gain_per_home_year"]
        r["pct_of_perfect_bill_saving"] = 100 * r["bill_saving_per_home_year"] / best["bill_saving_per_home_year"]
        for k in r:
            r[k] = round(r[k], 2)
    (ROOT / "reports" / "dispatch.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cache-train", "cache-test", "train", "perfect", "mpc", "report"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2_000_000)
    args = ap.parse_args()
    torch.set_num_threads(args.workers)
    match args.stage:
        case "cache-train": cache("train")
        case "cache-test": cache("test")
        case "train": train_agent(args.steps, args.workers)
        case "perfect": backtest_perfect(args.workers)
        case "mpc": backtest_mpc(args.workers)
        case "report": print(json.dumps(report(args.workers), indent=1))
