"""Continuous uniform-mixture experiment and grid refinement."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix
import csv
from pathlib import Path
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)

def uniform_masses(edges, components):
    lo, hi = (edges[:-1], edges[1:])
    return sum((w * np.maximum(0, np.minimum(hi, b) - np.maximum(lo, a)) / (b - a) for a, b, w in components))

def solve(edges, mu, nu, I, d, eps, local=None):
    """Grid bounds for aligned cells with uniform marginal densities within each cell.

    The diagonal capacity min(mu_j, nu_j) is exact in this setting only;
    arbitrary within-cell distributions require the general ordered capacity.
    """
    l, r = (edges[:-1], edges[1:])
    rows = np.flatnonzero(mu > 1e-14)
    cols = np.flatnonzero(nu > 1e-14)
    i, j = np.meshgrid(rows, cols, indexing='ij')
    i = i.ravel()
    j = j.ravel()
    n = len(i)
    diag = np.flatnonzero(i == j)
    k = len(diag)
    p = nu[(l >= I[0]) & (r <= I[1])].sum()
    assert p > 0
    inside = (l[j] >= I[0]) & (r[j] <= I[1])
    cminus = (inside & (l[i] - r[j] >= d - 1e-12)).astype(float) / p
    cplus = (inside & (r[i] - l[j] >= d - 1e-12)).astype(float) / p
    Aeq = lil_matrix((len(rows) + len(cols), n + k))
    for a, z in enumerate(rows):
        Aeq[a, np.flatnonzero(i == z)] = 1
    for a, z in enumerate(cols):
        Aeq[len(rows) + a, np.flatnonzero(j == z)] = 1
    Aub = lil_matrix((1 + k + (local is not None), n + k))
    bub = np.empty(Aub.shape[0])
    harm = (i < j).astype(float)
    Aub[0, :n] = harm
    Aub[0, n:] = 1
    bub[0] = eps
    for a, z in enumerate(diag):
        Aub[a + 1, z] = 1
        Aub[a + 1, n + a] = -1
        bub[a + 1] = min(mu[i[z]], nu[j[z]])
    if local is not None:
        Aub[-1, :n] = harm * inside
        Aub[-1, n:] = inside[diag]
        bub[-1] = p * local

    def opt(c, sign):
        x = linprog(sign * np.r_[c, np.zeros(k)], A_ub=Aub.tocsr(), b_ub=bub, A_eq=Aeq.tocsr(), b_eq=np.r_[mu[rows], nu[cols]], bounds=(0, None), method='highs')
        if not x.success:
            raise RuntimeError(x.message)
        return float(np.clip(sign * x.fun, 0, 1))
    return [opt(cminus, 1), opt(cplus, 1), opt(cminus, -1), opt(cplus, -1)]


def main():
    C = [(5.5, 6.5, 0.3), (11.5, 12.5, 0.06), (17.5, 18.5, 0.24), (23.5, 24.5, 0.4)]
    R = [(5.5, 6.5, 0.3), (11.5, 12.5, 0.3), (17.5, 18.5, 0.4)]
    I = (11.5, 12.5)
    results = []
    for d in (5.5, 6.0, 6.5):
        for eps in (0.0, 0.03, 0.09):
            for h in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                edges = np.arange(5.5, 24.5 + h / 2, h)
                res = solve(edges, uniform_masses(edges, C), uniform_masses(edges, R), I, d, eps)
                results.append([d, eps, h, *res])
    for d in (5.5, 6.0, 6.5):
        print('d=', d, 'eps=.03')
        for row in results:
            if row[0] == d and row[1] == 0.03:
                print(row[2], np.round(row[3:], 6))
    with open(OUT / 'continuous_bounds.csv', 'w') as f:
        w = csv.writer(f)
        w.writerow(['d', 'eps_global', 'mesh', 'L_lower', 'L_upper', 'U_lower', 'U_upper'])
        w.writerows(results)
    localrows = []
    edges = np.arange(5.5, 24.5 + 0.125, 0.25)
    for e in (0, 0.03, 0.09, 0.24):
        for ell in (None, 0.03, 0.1):
            res = solve(edges, uniform_masses(edges, C), uniform_masses(edges, R), I, 5.0, e, ell)
            localrows.append([e, ell, *res])
            print('local', e, ell, np.round(res, 6))
    with open(OUT / 'local_bounds.csv', 'w') as f:
        w = csv.writer(f)
        w.writerow(['eps_global', 'eps_local', 'L_lower', 'L_upper', 'U_lower', 'U_upper'])
        w.writerows(localrows)


if __name__ == '__main__':
    main()
