"""Shared survival estimation, confidence bands and constrained transport."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm
P = Path(__file__).resolve().parent / 'results'
GRID = np.array([0, 3, 6, 9, 12, 15, 18, np.inf], float)
KNOTS = GRID[1:-1]

def km(times, event, knots):
    times = np.asarray(times)
    event = np.asarray(event)
    t, inv, cnt = np.unique(times, return_inverse=True, return_counts=True)
    deaths = np.bincount(inv, weights=event, minlength=len(t))
    risk = len(times) - np.r_[0, np.cumsum(cnt)[:-1]]
    surv = np.r_[1, np.cumprod(1 - deaths / risk)]
    return 1 - surv[np.searchsorted(t, knots, side='right')]

def raw_bands(t, e, knots, alpha=0.05):
    r = np.sqrt(np.log(8 / alpha) / (2 * len(t)))
    a = ((t[:, None] <= knots) & (e[:, None] == 1)).mean(0)
    b = (t[:, None] <= knots).mean(0)
    return (np.maximum(0, a - r), np.minimum(1, b + r), r)

def boot_km(t, e, knots, rng, B=2000, alpha=0.05):
    f = km(t, e, knots)
    n = len(t)
    ss = np.array([km(t[ix], e[ix], knots) for ix in rng.integers(0, n, (B, n))])
    q = np.quantile(np.max(np.abs(ss - f), axis=1), 1 - alpha / 2, method='higher')
    return (f, np.maximum(0, f - q), np.minimum(1, f + q), q)

def transport(edges, I, d, eps, cb, rb, local=None):
    n = len(edges) - 1
    states = []
    for i in range(n):
        for j in range(n):
            lo = edges[i] - edges[j + 1]
            hi = edges[i + 1] - edges[j]
            for k, ok in enumerate([lo < 0, hi > 0 and lo < d, hi > d]):
                if ok:
                    states.append((i, j, k))
    states = np.array(states)
    i, j, k = states.T
    N = len(i)
    p = np.isin(j, I).astype(float)
    h = (k == 0).astype(float)
    c = (k == 2) * p
    E = np.array([np.r_[np.ones(N), -1], np.r_[p, 0]])
    A = []
    b = []
    for idx, (l, u) in [(i, cb), (j, rb)]:
        for a, (low, up) in enumerate(zip(l, u)):
            row = (idx <= a).astype(float)
            A.extend([np.r_[row, -up], np.r_[-row, low]])
            b.extend([0, 0])
    A.append(np.r_[h, -eps])
    b.append(0)
    if local is not None:
        A.append(np.r_[h * p, 0])
        b.append(local)
    vals = []
    for sign in [1, -1]:
        sol = linprog(sign * np.r_[c, 0], A_ub=np.asarray(A), b_ub=b, A_eq=E, b_eq=[0, 1], bounds=(0, None), method='highs')
        if sol.status == 2:
            return None
        if not sol.success:
            raise RuntimeError(sol.message)
        vals.append(float(np.clip(sign * sol.fun, 0, 1)))
    return vals
