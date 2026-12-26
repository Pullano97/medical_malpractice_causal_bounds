"""Monte Carlo experiments: five main scenarios and differential censoring stress test."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
from inference import km, raw_bands, boot_km, transport
P = Path(__file__).resolve().parent / 'results'


def main_scenarios():
    rng = np.random.default_rng(2026122307)
    BASE = np.array([0, 3, 6, 9, 12, 15, 18, 24, np.inf])

    def exps(a):
        m = [24, 12][a]
        return (lambda t: 1 - np.exp(-np.asarray(t) / m), lambda n: rng.exponential(m, n))

    def weib(a):
        m = [24, 14][a]
        k = 1.6
        return (lambda t: 1 - np.exp(-(np.asarray(t) / m) ** k), lambda n: m * rng.weibull(k, n))

    def crossing(a):
        l1, l2 = [(0.13, 0.03), (0.08, 0.08)][a]
        cut = 4

        def F(t):
            t = np.asarray(t)
            return 1 - np.exp(-l1 * np.minimum(t, cut) - l2 * np.maximum(t - cut, 0))

        def draw(n):
            z = rng.exponential(1, n)
            return np.where(z <= cut * l1, z / l1, cut + (z - cut * l1) / l2)
        return (F, draw)

    def mixture(a):
        centers = np.array([6, 12, 18, 24])
        masses = np.array([[0.3, 0.06, 0.24, 0.4], [0.3, 0.3, 0.4, 0]])[a]
        return (lambda t: np.clip(np.asarray(t)[:, None] - centers[None, :] + 0.5, 0, 1) @ masses, lambda n: rng.choice(centers, n, p=masses) + rng.uniform(-0.5, 0.5, n))
    scenarios = [('Weibull_independent', weib, BASE, 0, 12, 12, 0, 20, False), ('crossing_curves', crossing, np.array([0, 3, 4, 6, 9, 12, 15, 18, 24, np.inf]), 0, 12, 12, 0.16, 36, False), ('rare_observed_interval', exps, np.array([0, 3, 6, 9, 11, 12, 15, 18, 24, np.inf]), 11, 12, 6, 0, 36, False), ('informative_censoring', exps, BASE, 0, 12, 12, 0, 36, True), ('positive_lower_bound', mixture, np.array([0, 5.5, 6.5, 11.5, 12.5, 17.5, 18.5, 23.5, 24.5, np.inf]), 11.5, 12.5, 5, 0.03, 100, False)]
    rows = []
    targets = []
    for name, law, edges, a, b, d, eps, cens, dependent in scenarios:
        knots = edges[1:-1]
        I = np.flatnonzero((edges[:-1] >= a) & (edges[1:] <= b))
        fs = [law(k)[0](knots) for k in range(2)]
        target = transport(edges, I, d, eps, *[(f, f) for f in fs])
        assert target is not None
        mass = float(law(1)[0](np.array([b]))[0] - law(1)[0](np.array([a]))[0])
        targets.append([name, a, b, d, eps, mass, *target])
        print('target', targets[-1], flush=True)
        for n in [150, 600]:
            for rep in range(100):
                pairs = {'KM_plugin': [], 'KM_bootstrap': [], 'DKW': []}
                cr = []
                for k in range(2):
                    _, draw = law(k)
                    t = draw(n)
                    if dependent:
                        cutoff = [24, 12][k]
                        early = (t > cutoff) & (rng.random(n) < 0.85)
                        c = np.where(early, 0.5 * t, t + 1)
                    else:
                        c = rng.exponential(cens, n)
                    y = np.minimum(t, c)
                    e = (t <= c).astype(int)
                    cr.append(1 - e.mean())
                    f, l, u, _ = boot_km(y, e, knots, rng, B=199)
                    dl, du, _ = raw_bands(y, e, knots)
                    pairs['KM_plugin'].append((f, f))
                    pairs['KM_bootstrap'].append((l, u))
                    pairs['DKW'].append((dl, du))
                for typ, pair in pairs.items():
                    vals = transport(edges, I, d, eps, *pair)
                    feasible = vals is not None
                    l, u = vals if feasible else (np.nan, np.nan)
                    rows.append([name, n, rep, typ, l, u, feasible, feasible and l <= target[0] + 1e-08 and (u >= target[1] - 1e-08), np.mean(cr)])
            print(name, n, 'done', flush=True)
        pd.DataFrame(rows, columns=['scenario', 'n', 'rep', 'method', 'L', 'U', 'feasible', 'covers', 'censor']).to_csv(P / 'extended_simulations.csv', index=False)
        pd.DataFrame(targets, columns=['scenario', 'a', 'b', 'd', 'eps', 'p', 'L', 'U']).to_csv(P / 'simulation_targets.csv', index=False)
    res = pd.read_csv(P / 'extended_simulations.csv')
    res['width'] = res.U - res.L
    agg = res.groupby(['scenario', 'n', 'method']).agg(R=('covers', 'size'), feasible=('feasible', 'sum'), covered=('covers', 'sum'), width=('width', 'mean'), censor=('censor', 'mean')).reset_index()
    agg['coverage'] = agg.covered / agg.R
    agg['ci_low'] = [0 if k == 0 else beta.ppf(0.025, k, n - k + 1) for k, n in zip(agg.covered, agg.R)]
    agg['ci_high'] = [1 if k == n else beta.ppf(0.975, k + 1, n - k) for k, n in zip(agg.covered, agg.R)]
    agg.to_csv(P / 'simulation_summary.csv', index=False)
    print(agg.to_string(index=False), flush=True)


def differential_censoring():
    rng = np.random.default_rng(2026122377)
    edges = np.array([0, 0.25, 2, 2.25, np.inf])
    knots = edges[1:-1]
    I = np.array([0])
    d = 1.5
    eps = 0
    f = np.array([0.8, 0.8, 1])
    target = transport(edges, I, d, eps, (f, f), (f, f))
    assert target == [0.0, 0.0], target
    rows = []
    for n in [150, 600]:
        for rep in range(100):
            pairs = {'KM_plugin': [], 'KM_bootstrap': [], 'DKW': []}
            for arm in [0, 1]:
                early = rng.random(n) < 0.8
                t = np.where(early, rng.uniform(0.1, 0.2, n), rng.uniform(2.05, 2.2, n))
                c = np.where(early & (arm == 0) & (rng.random(n) < 0.95), 0.5 * t, t + 1)
                y = np.minimum(t, c)
                e = (t <= c).astype(int)
                f, l, u, _ = boot_km(y, e, knots, rng, B=199)
                dl, du, _ = raw_bands(y, e, knots)
                for k, v in [('KM_plugin', (f, f)), ('KM_bootstrap', (l, u)), ('DKW', (dl, du))]:
                    pairs[k].append(v)
            for typ, pa in pairs.items():
                val = transport(edges, I, d, eps, *pa)
                l, u = val if val is not None else (np.nan, np.nan)
                rows.append([n, rep, typ, l, u, val is not None and l <= 1e-08, val is not None and l > 0.5])
    res = pd.DataFrame(rows, columns=['n', 'rep', 'method', 'L', 'U', 'covers', 'false_robust_positive'])
    res.to_csv(P / 'stress_censoring.csv', index=False)
    res['width'] = res.U - res.L
    print(res.groupby(['n', 'method']).agg(coverage=('covers', 'mean'), false_robust_positive=('false_robust_positive', 'mean'), mean_L=('L', 'mean'), mean_U=('U', 'mean'), width=('width', 'mean')).to_string())


def simulation(R=250):
    rng = np.random.default_rng(86231)
    edges = np.array([0, 3, 6, 9, 12, 18, 24, np.inf])
    knots = edges[1:-1]
    I = np.array([0, 1, 2, 3])
    d = 12.0
    eps = 0.0
    fc = 1 - np.exp(-knots / 24)
    fr = 1 - np.exp(-knots / 12)
    target = transport(edges, I, d, eps, (fc, fc), (fr, fr))
    print('true coarsened target', target)
    out = []
    for n in [100, 300, 1000]:
        for rep in range(R):
            bs = []
            ks = []
            boot = []
            censor = []
            for mean in [24, 12]:
                t = rng.exponential(mean, n)
                c = rng.exponential(36, n)
                y = np.minimum(t, c)
                e = (t <= c).astype(int)
                censor.append(1 - e.mean())
                l, u, _ = raw_bands(y, e, knots)
                bs.append((l, u))
                f = km(y, e, knots)
                ks.append((f, f))
                if rep < 100:
                    _, bl, bu, _ = boot_km(y, e, knots, rng, B=399)
                    boot.append((bl, bu))
            for typ, pairs in [('DKW', bs), ('KM_plugin', ks)] + ([('KM_bootstrap', boot)] if rep < 100 else []):
                v = transport(edges, I, d, eps, *pairs)
                out.append([n, rep, typ, *([np.nan, np.nan] if v is None else v), v is not None and v[0] <= target[0] + 1e-08 and (v[1] >= target[1] - 1e-08), np.mean(censor)])
    dat = pd.DataFrame(out, columns=['n_per_arm', 'rep', 'type', 'L', 'U', 'covers', 'censor_rate'])
    dat['width'] = dat.U - dat.L
    dat.to_csv(P / 'simulation.csv', index=False)
    print(dat.groupby(['n_per_arm', 'type']).agg(feasible=('L', 'count'), coverage=('covers', 'mean'), width=('width', 'mean'), censor=('censor_rate', 'mean')).to_string())


if __name__ == '__main__':
    P.mkdir(exist_ok=True)
    main_scenarios()
    differential_censoring()
