"""Numerical validation: discrete bounds, projection, simultaneous extrema, and robustness."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, kron, eye, vstack
from scipy.stats import expon
import json
from pathlib import Path

def system(u, v, mu, nu):
    n, m = (len(u), len(v))
    A = vstack([kron(eye(n), np.ones((1, m))), kron(np.ones((1, n)), eye(m))], format='csr')
    return (A, np.r_[mu, nu])

def solve(u, v, mu, nu, I, d, eps=None, M=None, critical_q=None, ret=False):
    A, b = system(u, v, mu, nu)
    D = u[:, None] - v[None, :]
    sel = (v >= I[0]) & (v <= I[1])
    p = nu[sel].sum()
    assert p > 0
    c = ((D >= d) & sel[None, :]).ravel().astype(float)
    h = (D < 0).ravel().astype(float)
    constraints = []
    rhs = []
    if eps is not None:
        constraints.append(h)
        rhs.append(eps)
    if critical_q is not None:
        constraints.append(c)
        rhs.append(critical_q * p)
    bounds = (0, None) if M is None else [(0, 0) if z > M else (0, None) for z in D.ravel()]

    def lp(obj):
        return linprog(obj, A_eq=A, b_eq=b, A_ub=csr_matrix(np.array(constraints)) if constraints else None, b_ub=rhs if constraints else None, bounds=bounds, method='highs')
    if critical_q is not None:
        r = lp(h)
        return r.fun if r.success else None
    r, s = (lp(c), lp(-c))
    if not (r.success and s.success):
        return None
    return (r.fun / p, -s.fun / p) if not ret else (r.fun / p, -s.fun / p, r.x.reshape(D.shape), s.x.reshape(D.shape))

def exact(u, v, mu, nu, I, d):
    sel = (v >= I[0]) & (v <= I[1])
    p = nu[sel].sum()
    w = v[sel]
    a = max([0] + [nu[sel & (v <= t)].sum() - mu[u < t + d].sum() for t in w])
    b = max([0] + [nu[sel & (v >= t)].sum() - mu[u >= t + d].sum() for t in w])
    return (a / p, 1 - b / p)

def marg(mean, step=3, cap=120):
    t = np.arange(0, cap + 1, step)
    p = np.exp(-t / mean) * -np.expm1(-step / mean)
    p[-1] = np.exp(-cap / mean)
    return (t, p)

def validate_unrestricted():
    rng = np.random.default_rng(20261223)
    errors = []
    for k in range(400):
        u = np.sort(rng.choice(np.arange(0, 31), size=rng.integers(2, 9), replace=False))
        v = np.sort(rng.choice(np.arange(0, 31), size=rng.integers(2, 9), replace=False))
        mu = rng.dirichlet(np.ones(len(u)))
        nu = rng.dirichlet(np.ones(len(v)))
        a, b = sorted(rng.choice(v, size=2, replace=True))
        d = int(rng.integers(-10, 16))
        res = solve(u, v, mu, nu, (a, b), d)
        theory = exact(u, v, mu, nu, (a, b), d)
        errors.append(max(abs(np.array(res) - theory)))
    print('random', len(errors), max(errors))
    t, mu = marg(36)
    _, nu = marg(18)
    for I in [(0, 120), (0, 9), (6, 18), (12, 24), (18, 30), (24, 36), (30, 42), (36, 48), (12, 12)]:
        print('I', I, 'p', nu[(t >= I[0]) & (t <= I[1])].sum())
        for d in [3, 6, 12, 18]:
            print(d, solve(t, t, mu, nu, I, d), solve(t, t, mu, nu, I, d, eps=0), solve(t, t, mu, nu, I, d, eps=0.02))
    for step in [12, 6, 3, 1]:
        t, mu = marg(36, step)
        _, nu = marg(18, step)
        print('narrow', step, nu[t == 24].sum(), exact(t, t, mu, nu, (24, 24), 6))

def singleton_lower(u, v, mu, nu, t, d, eps):
    p = nu[v == t].sum()
    b = max([0] + [mu[u <= s].sum() - nu[v <= s].sum() for s in np.union1d(u, v) if s >= t])
    a = max([0] + [mu[u <= s].sum() - nu[v <= s].sum() for s in np.union1d(u, v) if s < t])
    hmax = min(p, mu[u < t].sum(), eps - b)
    hmin = max(0, p - mu[u >= t].sum())
    if eps + 1e-10 < a or hmax + 1e-10 < hmin:
        return None
    return max(0, p - hmax - mu[(u >= t) & (u < t + d)].sum()) / p

def validate_benchmarks():
    rng = np.random.default_rng(42)
    errs = []
    count = 0
    for k in range(500):
        u = np.sort(rng.choice(np.arange(20), size=rng.integers(2, 8), replace=False))
        v = np.sort(rng.choice(np.arange(20), size=rng.integers(2, 8), replace=False))
        mu = rng.dirichlet(np.ones(len(u)))
        nu = rng.dirichlet(np.ones(len(v)))
        t = rng.choice(v)
        d = int(rng.integers(1, 10))
        eps = float(rng.random())
        r = solve(u, v, mu, nu, (t, t), d, eps=eps)
        z = singleton_lower(u, v, mu, nu, t, d, eps)
        assert (r is None) == (z is None), (r, z, u, v, mu, nu, t, d, eps)
        if r is not None:
            errs.append(abs(r[0] - z))
    print('singleton 500', len(errs), max(errs))
    errors = []
    for k in range(100):
        pc, pr = rng.uniform(0.01, 0.99, 2)
        u = v = np.array([0, 1])
        mu = np.array([1 - pc, pc])
        nu = np.array([1 - pr, pr])
        r = solve(u, v, mu, nu, (0, 0), 1)
        z = (max(0, pc - pr) / (1 - pr), min(pc, 1 - pr) / (1 - pr))
        errors.append(max(abs(np.array(r) - z)))
    print('binary', max(errors))
    errors = []
    for k in range(100):
        u = np.arange(10)
        v = np.arange(10)
        mu = rng.dirichlet(np.ones(10))
        nu = rng.dirichlet(np.ones(10))
        d = int(rng.integers(-5, 8))
        r = solve(u, v, mu, nu, (0, 9), d)
        z = exact(u, v, mu, nu, (0, 9), d)
        errors.append(max(abs(np.array(r) - z)))
    print('full', max(errors))
    u = np.array([6, 12, 18, 24])
    v = np.array([6, 12, 18])
    mu = np.array([0.3, 0.06, 0.24, 0.4])
    nu = np.array([0.3, 0.3, 0.4])
    print('synthetic robustness')
    for e in [0, 0.01, 0.03, 0.06, 0.09, 0.12, 0.18, 0.24, 0.3]:
        print(e, solve(u, v, mu, nu, (12, 12), 6, eps=e))
    print('crit', solve(u, v, mu, nu, (12, 12), 6, critical_q=0.5))
    print('robust durations')
    for e in [0, 0.03, 0.09, 0.12]:
        print(e, [(d, solve(u, v, mu, nu, (12, 12), d, eps=e)[0]) for d in [1, 6, 7, 12, 13]])
    print('narrow fixed distributions')
    t, mu = marg(36, 1)
    _, nu = marg(18, 1)
    for i in [(0, 120), (0, 48), (0, 36), (6, 42), (12, 36), (18, 30), (21, 27), (24, 24)]:
        print(i, nu[(t >= i[0]) & (t <= i[1])].sum(), exact(t, t, mu, nu, i, 6))


def validate_narrow_intervals():
    t, mu = marg(36, 1)
    _, nu = marg(18, 1)
    print('narrow fixed distributions, monotonicity and relaxed monotonicity')
    for I in [(0, 120), (6, 42), (12, 36), (18, 30), (21, 27), (24, 24)]:
        print(I, solve(t, t, mu, nu, I, 6, eps=0), solve(t, t, mu, nu, I, 6, eps=0.02))


def validate_projection():
    rng = np.random.default_rng(20261224)
    maxerr = 0
    for rep in range(300):
        n = int(rng.integers(3, 10))
        m = int(rng.integers(3, 10))
        u = np.sort(rng.choice(20, n, replace=False))
        v = np.sort(rng.choice(20, m, replace=False))
        raw = rng.random((n, m))
        raw[rng.random((n, m)) < 0.2] = 0
        if raw.sum() == 0:
            raw[0, 0] = 1
        raw /= raw.sum()
        mu = raw.sum(axis=1)
        nu = raw.sum(axis=0)
        cuts = np.r_[-np.inf, np.sort(rng.choice(np.arange(1, 20), int(rng.integers(1, 6)), replace=False)), np.inf]
        ui = np.searchsorted(cuts, u, side='right') - 1
        vj = np.searchsorted(cuts, v, side='right') - 1
        K = len(cuts) - 1
        X = np.zeros((K, K))
        np.add.at(X, (ui[:, None], vj[None, :]), raw)
        V = np.sum(np.triu(X, k=1))
        for k in range(K):
            kap = min((sum(mu[(ui == k) & (u > s)]) + sum(nu[(vj == k) & (v <= s)]) for s in np.r_[-np.inf, np.union1d(u, v), np.inf]))
            V += max(0, X[k, k] - kap)
        A = []
        rhs = []
        for i in range(n):
            A.append(np.repeat(np.arange(n) == i, m))
            rhs.append(mu[i])
        for j in range(m):
            A.append(np.tile(np.arange(m) == j, n))
            rhs.append(nu[j])
        for k in range(K):
            for l in range(K):
                A.append(((ui[:, None] == k) & (vj[None, :] == l)).ravel())
                rhs.append(X[k, l])
        res = linprog((u[:, None] < v[None, :]).astype(float).ravel(), A_eq=np.array(A), b_eq=rhs, bounds=(0, None), method='highs')
        assert res.success
        err = abs(V - res.fun)
        maxerr = max(maxerr, err)
        assert err < 1e-08
    print(f'300 projection LP tests; max absolute discrepancy {maxerr:.3g}')


def validate_atomic():
    rng = np.random.default_rng(20261223071)
    feas = 0
    bad = 0
    err = 0
    simerr = 0
    for rep in range(600):
        u = np.sort(rng.choice(15, rng.integers(1, 9), replace=False))
        v = np.sort(rng.choice(15, rng.integers(1, 9), replace=False))
        mu = rng.dirichlet(np.ones(len(u)))
        nu = rng.dirichlet(np.ones(len(v)))
        t = int(rng.choice(v))
        p = nu[v == t].sum()
        eg = rng.random()
        el = rng.random()
        z = np.unique(np.r_[u, v])
        G = np.array([mu[u <= s].sum() - nu[v <= s].sum() for s in z])
        A = max([0, *G[z < t]])
        B = max([0, *G[z >= t]])
        a = mu[u < t].sum()
        hmin = max(0, p + a - 1)
        hmax = min(p, a, eg - B, p * el)
        n, m = (len(u), len(v))
        H = (u[:, None] < v[None, :]).ravel().astype(float)
        local = H * np.tile(v == t, n)
        E = np.vstack([np.repeat(np.eye(n), m, axis=1), np.tile(np.eye(m), (1, n))])
        kw = dict(A_eq=E, b_eq=np.r_[mu, nu], A_ub=np.stack([H, local]), b_ub=[eg, p * el], bounds=(0, None), method='highs')
        r = linprog(np.zeros(n * m), **kw)
        ok = eg + 1e-10 >= max(A, B) and hmin <= hmax + 1e-10
        assert r.success == ok, (rep, ok, r.message)
        if not ok:
            bad += 1
            continue
        feas += 1
        ds = np.arange(1, 16)
        obj = np.array([((v[None, :] == t) & (u[:, None] - v[None, :] >= d)).ravel().astype(float) / p for d in ds])
        ls = []
        us = []
        for d, c in zip(ds, obj):
            md = mu[(u >= t) & (u < t + d)].sum()
            rd = mu[u >= t + d].sum()
            C = max(G[(z >= t) & (z < t + d)])
            L = max(0, 1 - (md + hmax) / p)
            U = min(1 - hmin / p, rd / p, (eg - C - hmin) / p)
            ls.append(L)
            us.append(U)
            r = linprog(c, **kw)
            s = linprog(-c, **kw)
            assert r.success and s.success
            err = max(err, abs(r.fun - L), abs(-s.fun - U))
            assert err < 1e-08
        r = linprog(obj.sum(axis=0), **kw)
        s = linprog(-obj.sum(axis=0), **kw)
        assert r.success and s.success
        simerr = max(simerr, np.max(np.abs(obj @ r.x - ls)), np.max(np.abs(obj @ s.x - us)))
        assert simerr < 1e-08
    print(f'600 global/local cases, {feas} feasible, {bad} infeasible; {feas * 15} pointwise pairs; max discrepancy {err:.3g}; simultaneous max discrepancy {simerr:.3g}')


def validate_sensitivity():
    u = np.array([6, 12, 18, 24])
    v = np.array([6, 12, 18])
    mu = np.array([0.3, 0.06, 0.24, 0.4])
    nu = np.array([0.3, 0.3, 0.4])
    p = nu[1]
    shape = (len(u), len(v))
    harm = (u[:, None] < v[None, :]).astype(float)
    local = harm * (v[None, :] == 12)
    event = ((u[:, None] - v[None, :] >= 6) & (v[None, :] == 12)).astype(float)
    Aeq = []
    for i in range(len(u)):
        a = np.zeros(shape)
        a[i, :] = 1
        Aeq.append(a.ravel())
    for j in range(len(v)):
        a = np.zeros(shape)
        a[:, j] = 1
        Aeq.append(a.ravel())
    Aeq = np.array(Aeq)
    beq = np.r_[mu, nu]
    Aub = np.stack([harm.ravel(), local.ravel()])
    c = event.ravel() / p

    def solve(g, l):
        a = linprog(c, A_ub=Aub, b_ub=[g, p * l], A_eq=Aeq, b_eq=beq, bounds=(0, None), method='highs')
        b = linprog(-c, A_ub=Aub, b_ub=[g, p * l], A_eq=Aeq, b_eq=beq, bounds=(0, None), method='highs')
        assert a.success and b.success
        return (a.fun, -b.fun)

    def analytical(g, l):
        return (max(0, 0.8 - min(g / 0.3, l)), min(1, 0.8 + g / 0.3))
    gs = np.linspace(0, 0.3, 151)
    base = np.array([solve(g, 1) for g in gs])
    restricted = np.array([solve(g, 0.03) for g in gs])
    check = max(np.max(np.abs(base - np.array([analytical(g, 1) for g in gs]))), np.max(np.abs(restricted - np.array([analytical(g, 0.03) for g in gs]))))
    for g in np.linspace(0, 0.3, 21):
        for l in np.linspace(0, 1, 21):
            check = max(check, np.max(np.abs(np.array(solve(g, l)) - analytical(g, l))))
    print('LP vs formula max error', check, 'points', len(gs) * 2 + 21 * 21)
    assert check < 1e-08

    output = Path(__file__).resolve().parent / 'results'
    output.mkdir(exist_ok=True)
    np.savez(output / 'monotonicity_sensitivity.npz', gs=gs, base=base, restricted=restricted)


if __name__ == '__main__':
    validate_unrestricted()
    validate_benchmarks()
    validate_narrow_intervals()
    validate_projection()
    validate_atomic()
    validate_sensitivity()
