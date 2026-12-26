"""CheckMate 057 reconstruction audit, bounds and sensitivity analysis."""
from pathlib import Path
import numpy as np
import pandas as pd
from inference import km, transport, boot_km, raw_bands, GRID, KNOTS
P = Path(__file__).resolve().parent / 'results'

def clinical():
    df = pd.read_csv(P / 'checkmate057_reconstructed.csv')
    rng = np.random.default_rng(20261223)
    bands = {}
    rows = []
    summary = []
    for arm in ['nivolumab', 'docetaxel']:
        a = df[df.arm == arm]
        t = a.time.to_numpy()
        e = a.event.to_numpy()
        f, l, u, q = boot_km(t, e, KNOTS, rng)
        dl, du, r = raw_bands(t, e, KNOTS)
        bands[arm] = {'nominal': (f, f), 'KM_bootstrap': (l, u), 'censor_DKW': (dl, du)}
        med = min(np.unique(t)[km(t, e, np.unique(t)) >= 0.5])
        summary.append([arm, len(t), sum(e), max(t), med, q, r])
        for j, s in enumerate(KNOTS):
            rows.append([arm, s, 1 - f[j], 1 - u[j], 1 - l[j], 1 - du[j], 1 - dl[j], int(sum(t >= s))])
    pd.DataFrame(summary, columns=['arm', 'n', 'events', 'max_followup', 'median_KM', 'bootstrap_radius', 'DKW_radius']).to_csv(P / 'clinical_summary.csv', index=False)
    pd.DataFrame(rows, columns=['arm', 'month', 'KM_survival', 'bootstrap_lo', 'bootstrap_hi', 'censor_DKW_lo', 'censor_DKW_hi', 'at_risk']).to_csv(P / 'clinical_bands.csv', index=False)
    results = []
    for a, b in [(0, 12), (6, 12), (12, 18), (9, 15)]:
        I = np.flatnonzero((GRID[:-1] >= a) & (GRID[1:] <= b))
        for d in [3.0, 6.0, 12.0]:
            for eps in [0.0, 0.03, 0.1, 1.0]:
                for typ in ['nominal', 'KM_bootstrap', 'censor_DKW']:
                    v = transport(GRID, I, d, eps, bands['nivolumab'][typ], bands['docetaxel'][typ])
                    results.append([a, b, d, eps, typ, *([np.nan, np.nan] if v is None else v)])
    pd.DataFrame(results, columns=['a', 'b', 'd', 'eps', 'type', 'L', 'U']).to_csv(P / 'clinical_identification.csv', index=False)
    print(pd.read_csv(P / 'clinical_summary.csv').to_string(index=False))
    print(pd.read_csv(P / 'clinical_bands.csv').query('month in [3,6,9,12,15,18]').to_string(index=False))
    print(pd.read_csv(P / 'clinical_identification.csv').query('a==0 and b==12 and d==12').to_string(index=False))



def clinical_audit():
    D = P
    df = pd.read_csv(D / 'checkmate057_reconstructed.csv')
    bands = pd.read_csv(D / 'clinical_bands.csv')
    knots = np.arange(0, 28, 3)
    pub = {'nivolumab': [292, 232, 194, 169, 146, 123, 62, 32, 9, 0], 'docetaxel': [290, 244, 194, 150, 111, 88, 34, 10, 5, 0]}
    pubdeaths = {'nivolumab': 190, 'docetaxel': 223}
    rows = []
    for arm in pub:
        a = df[df.arm == arm]
        print(arm, 'events', sum(a.event), 'vs published', pubdeaths[arm])
        for t, n in zip(knots, pub[arm]):
            nr = int((a.time >= t).sum())
            rows.append([arm, t, n, nr, nr - n])
    pd.DataFrame(rows, columns=['arm', 'month', 'published_at_risk', 'reconstructed_at_risk', 'difference']).to_csv(P / 'at_risk_audit.csv', index=False)
    try:
        from statsmodels.duration.hazard_regression import PHReg
        m = PHReg(df.time, (df.arm == 'nivolumab').astype(int).to_numpy()[:, None], status=df.event, ties='efron').fit()
        print('unstratified Cox HR', np.exp(m.params)[0], np.exp(m.conf_int())[0])
    except ImportError:
        pass
    edges = np.array([0, 3, 6, 9, 12, 15, 18, np.inf])
    I = np.array([0, 1, 2, 3])
    d = 12
    rows = []
    for rho in [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1]:
        for method in ['nominal', 'bootstrap']:
            pairs = []
            for arm in pub:
                a = bands[bands.arm == arm]
                lo = 1 - (a.KM_survival if method == 'nominal' else a.bootstrap_hi).to_numpy()
                hi = 1 - (a.KM_survival if method == 'nominal' else a.bootstrap_lo).to_numpy()
                pairs.append((np.maximum(0, lo - rho), np.minimum(1, hi + rho)))
            emin = max(0, np.max(pairs[0][0] - pairs[1][1]))
            for eps in [0, 0.03, 0.06, 0.1, 1.0]:
                val = transport(edges, I, d, eps, *pairs)
                rows.append([rho, method, eps, emin, *([np.nan, np.nan] if val is None else val)])
    pd.DataFrame(rows, columns=['rho', 'method', 'eps', 'min_feasible_eps', 'L', 'U']).to_csv(P / 'reconstruction_sensitivity.csv', index=False)
    rows = []
    for label, cb, rb in [('primary_nominal', ([0.49], [0.49]), ([0.61], [0.61])), ('primary_reported_CIs', ([0.44], [0.55]), ([0.55], [0.67]))]:
        for eps in [0, 0.03, 0.06, 0.1, 1.0]:
            val = transport(np.array([0, 12, np.inf]), np.array([0]), 12, eps, tuple((np.array(x) for x in cb)), tuple((np.array(x) for x in rb)))
            rows.append([label, eps, *val])
    pd.DataFrame(rows, columns=['source', 'eps', 'L', 'U']).to_csv(P / 'published_point_bounds.csv', index=False)
    print(pd.read_csv(P / 'published_point_bounds.csv').to_string(index=False))
    print(pd.read_csv(P / 'reconstruction_sensitivity.csv').query('eps==0.10 or eps==0').to_string(index=False))


def clinical_recomputed():
    p = P
    bands = pd.read_csv(p / 'clinical_bands.csv')
    edges = np.r_[0, np.arange(3, 19, 3), np.inf]
    knots = edges[1:-1]
    results = []
    for a, b, d in [(0, 12, 12), (6, 12, 6)]:
        I = np.flatnonzero((edges[:-1] >= a) & (edges[1:] <= b))
        for eps in [0, 0.03, 0.1, 1]:
            for method, lo, hi in [('nominal', 'KM_survival', 'KM_survival'), ('KM_bootstrap', 'bootstrap_lo', 'bootstrap_hi'), ('DKW', 'censor_DKW_lo', 'censor_DKW_hi')]:
                pair = []
                for arm in ['nivolumab', 'docetaxel']:
                    s = bands[bands.arm == arm].sort_values('month')
                    pair.append((1 - s[hi].to_numpy(), 1 - s[lo].to_numpy()))
                v = transport(edges, I, d, eps, *pair)
                results.append([a, b, d, eps, method, *(v if v is not None else [np.nan, np.nan])])
    res = pd.DataFrame(results, columns=['a', 'b', 'd', 'eps', 'method', 'L', 'U'])
    res.to_csv(p / 'clinical_recomputed.csv', index=False)
    print(res.to_string(index=False))


if __name__ == '__main__':
    P.mkdir(exist_ok=True)
    clinical()
    clinical_audit()
    clinical_recomputed()
