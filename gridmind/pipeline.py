"""Rebuild everything from raw data to a released model bundle: `python -m gridmind.pipeline`.

Independent stages run side by side. A new bundle is released only if it passes the gates below; otherwise
the previous bundle stays live.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time

from . import registry
from .data import ROOT
from .forecast import ART

STAGES = [
    [["gridmind.download"]],
    [["gridmind.data"]],
    [["gridmind.forecast", "home", "--minutes", "40"], ["gridmind.forecast", "price", "--minutes", "15", "--threads", "3"]],
    [["gridmind.baselines", "home"], ["gridmind.baselines", "price"], ["gridmind.anomaly"]],
    [["gridmind.champion"]],
    [["gridmind.evaluate_forecast", "home"], ["gridmind.evaluate_forecast", "price"], ["gridmind.dispatch", "cache-train"], ["gridmind.dispatch", "cache-test"]],
    [["gridmind.dispatch", "train"], ["gridmind.dispatch", "perfect"]],
    [["gridmind.dispatch", "mpc"], ["gridmind.dispatch", "report"]],
    [["gridmind.gating"], ["gridmind.transfer"], ["gridmind.lead"]],
]
SEQUENTIAL = {7}  # the report needs the MPC result


def read(name: str) -> dict:
    return json.loads((ROOT / "reports" / f"{name}.json").read_text())


def gates() -> tuple[dict, list[str]]:
    """Release criteria, measured on the held-out test period."""
    home, price, anomaly, dispatch = read("forecast_home"), read("forecast_price"), read("anomaly"), read("dispatch")
    problems = []
    for name, r in (("solar", home["solar"]), ("load", home["load"]), ("price", price["price"])):
        if r["live"]["mae"] >= r["seasonal_naive"]["mae"]:
            problems.append(f"{name} forecast does not beat seasonal naive")
    if anomaly["model"]["false_alarm_rate_pct"] > 3:
        problems.append("anomaly false alarms above 3%")
    c = dispatch["controllers"]
    if c["milp_with_m1_forecast"]["objective_gain_per_home_year"] <= c["rule"]["objective_gain_per_home_year"]:
        problems.append("dispatch does not beat the simple rule")
    nmae = {"solar": home["solar"]["live"]["nmae_pct"], "load": home["load"]["live"]["nmae_pct"], "price": price["price"]["live"]["nmae_pct"]}
    return {"nmae_pct": {k: round(v, 1) for k, v in nmae.items()}, "anomaly_f1": anomaly["model"]["f1"],
            "dispatch_pct_of_perfect": c["milp_with_m1_forecast"]["pct_of_perfect_objective"]}, problems


def run(first: int) -> None:
    for i, stage in enumerate(STAGES[first:], first):
        t0 = time.time()
        if i in SEQUENTIAL:
            codes = [subprocess.run([sys.executable, "-m", *job]).returncode for job in stage]
        else:
            codes = [p.wait() for p in [subprocess.Popen([sys.executable, "-m", *job]) for job in stage]]
        print(f"stage {i}: {[' '.join(j) for j in stage]} exit {codes} in {time.time() - t0:.0f}s", flush=True)
        if any(codes):
            raise SystemExit(f"stage {i} failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-stage", type=int, default=0)
    ap.add_argument("--release-only", action="store_true")
    args = ap.parse_args()
    backup = ART.with_name("artifacts_previous")
    if not args.release_only:
        if (ART / "manifest.json").exists():
            shutil.rmtree(backup, ignore_errors=True)
            shutil.copytree(ART, backup)
        run(args.from_stage)
    metrics, problems = gates()
    if problems:
        if backup.exists() and not args.release_only:
            shutil.rmtree(ART)
            backup.rename(ART)
        raise SystemExit("not released: " + "; ".join(problems))
    print(json.dumps(registry.release(metrics), indent=2))


if __name__ == "__main__":
    main()
