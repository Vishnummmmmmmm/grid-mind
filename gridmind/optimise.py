"""Battery scheduling as a mixed-integer linear program, solved with HiGHS."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .sim import BATTERY, DT, Battery


def schedule(load, solar, price_kwh, peak, soc0, b: Battery = BATTERY, end_value: float | None = None,
             time_limit: float = 20, import_price: np.ndarray | None = None) -> np.ndarray:
    """Optimal battery power [home, time] in kW. Homes share no constraint, so they stack into one program.

    Variables per half-hour: charge c, discharge d, import m, export x, peak excess p, stored energy s, and a
    binary u only where the import price is negative (otherwise charging while discharging never pays).
    """
    n, T = load.shape
    N = n * T
    price, pk = np.tile(price_kwh, n), np.tile(peak.astype(float), n)
    # Default tariff: spot plus a flat charge. A household tariff passes its own import price; price_kwh is then the feed-in rate.
    buy = price + b.network_charge if import_price is None else np.tile(import_price, n)
    if (buy < price).any():
        raise ValueError("export price above import price would allow endless arbitrage")
    if end_value is None:  # value leftover energy so the horizon end does not force a full discharge
        end_value = max(0.0, float(np.median(price_kwh)) + 0.5 * b.network_charge) * b.efficiency
    cost = np.zeros(7 * N)
    c, d, m, x, p, s, u = (slice(i * N, (i + 1) * N) for i in range(7))
    cost[d], cost[m], cost[x], cost[p] = b.wear_per_kwh, buy, -price, pk * b.peak_penalty
    last = np.arange(T - 1, N, T)
    cost[5 * N + last] = -end_value

    eye, zero = sp.identity(N, format="csr"), sp.csr_matrix((N, N))
    first = np.arange(N) % T == 0
    shift = sp.diags(np.where(first[1:], 0.0, -1.0), -1, shape=(N, N), format="csr")
    net = (load - solar).ravel()
    start = np.where(first, np.repeat(soc0, T), 0.0)
    neg = buy < 0
    limit = b.power_kw * DT
    balance = sp.hstack([-eye, eye, eye, -eye, zero, zero, zero])                       # m - x - c + d = net
    storage = sp.hstack([-b.efficiency * eye, eye / b.efficiency, zero, zero, zero, eye + shift, zero])
    excess = sp.hstack([zero, zero, eye, zero, -eye, zero, zero])                       # m - p <= target
    A = [LinearConstraint(balance, net, net), LinearConstraint(storage, start, start),
         LinearConstraint(excess, -np.inf, b.peak_target_kw * DT)]
    if neg.any():
        pick = eye[neg]
        z = sp.csr_matrix(pick.shape)
        A += [LinearConstraint(sp.hstack([pick, z, z, z, z, z, -limit * pick]), -np.inf, 0),
              LinearConstraint(sp.hstack([z, pick, z, z, z, z, limit * pick]), -np.inf, limit)]
    hi = np.full(7 * N, np.inf)
    hi[c] = hi[d] = limit
    hi[s], hi[u] = b.capacity_kwh, neg.astype(float)
    integrality = np.zeros(7 * N)
    integrality[u] = neg
    res = milp(cost, constraints=A, bounds=Bounds(0, hi), integrality=integrality, options={"time_limit": time_limit})
    if res.x is None and neg.any():
        # No plan in time. Without the on/off variables the problem is linear and always quick; the net power is still valid.
        res = milp(cost, constraints=A, bounds=Bounds(0, hi), options={"time_limit": time_limit})
    if res.x is None:
        raise RuntimeError(f"optimiser failed: {res.message}")
    return ((res.x[c] - res.x[d]) / DT).reshape(n, T)
