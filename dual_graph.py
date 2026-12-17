#!/usr/bin/env python3
"""Bayesian dual-graph modeling of information loss in spatio-temporal monitoring networks.

Run python dual_graph.py --help for the independent simulation and Tehran workflows.
The numerical routines below are self-contained. No local modules or network access
are required. Execution is explicit and writes only to the selected working directory.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
import argparse
import functools
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path.cwd() / "run"
RAW = Path.cwd() / "raw"
OUT = ROOT / "results"
YEARS = (1401, 1402, 1403)


# Shared state-space calculations and station selection
# ------------------------------------------------------------------------
import hashlib
import json
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr, stdtr, stdtrit, gammaln, logsumexp
from scipy.stats import qmc
from scipy.spatial.distance import cdist
from itertools import product
POL = ['CO', 'O3', 'NO2', 'SO2', 'PM10', 'PM2.5']

def sym(a):
    return (a + a.T) / 2

def corr(a):
    s = np.sqrt(np.diag(a))
    return a / s[:, None] / s[None, :]

def floor(a):
    v, u = np.linalg.eigh(sym(a))
    return u * np.maximum(v, 0.015) @ u.T

def graph(q, n, e):
    """Select the e strongest absolute partial correlations among n primary stations."""
    c = -corr(np.linalg.inv(q[:n, :n]))
    i, j = np.triu_indices(n, 1)
    ix = np.argsort(np.abs(c[i, j]))[-e:]
    a = np.zeros((n, n), bool)
    a[i[ix], j[ix]] = 1
    return a | a.T

def mask_cov(q, a):
    c = corr(q) * a
    np.fill_diagonal(c, 1)
    alpha = min(1.0, 0.96 / max(1 - np.linalg.eigvalsh(c)[0], 1e-12))
    s = np.sqrt(np.diag(q))
    return ((1 - alpha) * np.eye(len(q)) + alpha * c) * s[:, None] * s[None, :]

def kf(z, b, q, r, smooth=False, full=False):
    """Filter a partially observed panel, optionally retaining covariances or smoothing backward."""
    T, d = z.shape
    m = np.zeros(d)
    p = q / (1 - b[:, None] * b[None, :])
    mf = np.empty((T, d))
    vf = np.empty((T, d))
    mp = np.empty_like(mf)
    vp = np.empty_like(vf)
    sse = np.zeros(T)
    ld = np.zeros(T)
    counts = np.isfinite(z).sum(1)
    pf = np.empty((T, d, d)) if smooth or full else None
    pp = np.empty((T, d, d)) if smooth else None
    for t, y in enumerate(z):
        m = b * m
        p = sym(p * b[:, None] * b[None, :] + q)
        mp[t] = m
        vp[t] = np.diag(p)
        if smooth:
            pp[t] = p
        ix = np.flatnonzero(np.isfinite(y))
        if len(ix):
            c = p[:, ix]
            cf = cho_factor(p[np.ix_(ix, ix)] + r * np.eye(len(ix)), check_finite=False)
            v = y[ix] - m[ix]
            u = cho_solve(cf, v, check_finite=False)
            k = cho_solve(cf, c.T, check_finite=False).T
            m = m + k @ v
            p = sym(p - k @ c.T)
            sse[t] = v @ u
            ld[t] = 2 * np.log(np.diag(cf[0])).sum()
        mf[t] = m
        vf[t] = np.diag(p)
        if pf is not None:
            pf[t] = p
    if not smooth:
        return (mp, vp, mf, vf, sse, ld, counts, pf)
    ms = mf.copy()
    ps = pf.copy()
    cross = np.zeros_like(pf)
    for t in range(T - 2, -1, -1):
        j = cho_solve(cho_factor(pp[t + 1], check_finite=False), (pf[t] * b[None, :]).T, check_finite=False).T
        ms[t] = mf[t] + j @ (ms[t + 1] - mp[t + 1])
        ps[t] = sym(pf[t] + j @ (ps[t + 1] - pp[t + 1]) @ j.T)
        cross[t + 1] = ps[t + 1] @ j.T
    return (ms, ps, cross, -0.5 * (counts.sum() * np.log(2 * np.pi) + sse.sum() + ld.sum()))

def fit_em(z, steps=12):
    """Estimate diagonal autoregression and innovation covariance from the training panel."""
    r = 0.05
    d = z.shape[1]
    b = []
    for j in range(d):
        a, c = (z[:-1, j], z[1:, j])
        ok = np.isfinite(a) & np.isfinite(c)
        b.append(np.clip(np.dot(a[ok], c[ok]) / max(np.dot(a[ok], a[ok]), 1e-08), 0.02, 0.97))
    b = np.array(b)
    q = np.diag(np.maximum(1 - b * b - r, 0.05))
    trace = []
    for it in range(steps):
        m, p, c, ll = kf(z, b, q, r, True)
        den = len(z) - 1
        s00 = (p[:-1].sum(0) + m[:-1].T @ m[:-1]) / den
        s11 = (p[1:].sum(0) + m[1:].T @ m[1:]) / den
        s10 = (c[1:].sum(0) + m[1:].T @ m[:-1]) / den
        prec = np.linalg.inv(q)
        b = np.clip(np.linalg.solve(prec * s00, (prec * s10).sum(0)), -0.97, 0.97)
        q = floor(s11 - b[:, None] * s10.T - s10 * b[None, :] + b[:, None] * s00 * b[None, :])
        trace.append((it, ll, np.linalg.eigvalsh(q)[0], np.max(abs(b))))
    return (b, q, trace)

@functools.lru_cache(maxsize=1)
def load():
    """Validate the original AQCC panel and return dates and Solar Hijri years."""
    raw = pd.read_excel(RAW / 'AQI_93_1403_final.xlsx')
    z = raw.set_index(['Stations', 'تاریخ'])
    assert z.loc['Sharif', POL + ['AQI']].equals(z.loc['Shahrdari-2', POL + ['AQI']])
    assert not raw.duplicated(['Stations', 'تاریخ']).any()
    assert raw.groupby('تاریخ').size().eq(38).all()
    raw = raw[raw.Stations != 'Shahrdari-2']
    dates = np.array(sorted(raw['تاریخ'].unique()))
    years = np.array([int(x[:4]) for x in dates])
    for yr in np.unique(years):
        d = dates[years == yr]
        expected = [f'{yr}/{m:02d}/{j:02d}' for m in range(1, 13) for j in range(1,
            (31 if m <= 6 else 30 if m <= 11 else int(d[-1][-2:])) + 1)]
        assert list(d) == expected
    return (raw, dates, years)

def data_fold(raw, dates, years, yr):
    """Construct training, validation and test masks and the eligible station panel."""
    tr = years < yr - 1
    va = years == yr - 1
    te = years == yr
    train = raw[raw['تاریخ'] < str(yr - 1)].groupby('Stations')['PM2.5'].count()
    names = sorted(train.index[train >= 1000])
    n = len(names)
    idx = pd.MultiIndex.from_product([dates, names], names=['تاریخ', 'Stations'])
    xx = raw.set_index(['تاریخ', 'Stations'])[POL].reindex(idx).to_numpy().reshape(len(dates), n, 6)
    y = np.c_[xx[:, :, 5], xx[:, :, 2]]
    r = np.isfinite(y)
    day = np.arange(len(dates))
    design = np.column_stack([np.ones(len(day))] + [f(2 * np.pi * k * day / 365.2425) for k in (1, 2,
        3) for f in (np.sin, np.cos)])
    mu = np.zeros_like(y)
    scale = np.ones(2 * n)
    for j in range(2 * n):
        ix = tr & r[:, j]
        assert ix.sum() > 7, (yr, names[j % n], ix.sum())
        coef = np.linalg.lstsq(design[ix], y[ix, j], rcond=None)[0]
        mu[:, j] = design @ coef
        scale[j] = np.std(y[ix, j] - mu[ix, j])
        assert scale[j] > 0
    coords = pd.read_csv(RAW / 'Stations38_final.csv').set_index('Stations').loc[names, ['long', 'lat']].to_numpy()
    dist = cdist(coords * np.array([111.32 * np.cos(np.deg2rad(coords[:, 1].mean())), 111.32]),
        coords * np.array([111.32 * np.cos(np.deg2rad(coords[:, 1].mean())), 111.32]))
    np.fill_diagonal(dist, np.inf)
    geo = np.zeros((n, n), bool)
    geo[np.arange(n)[:, None], np.argsort(dist, axis=1)[:, :3]] = 1
    geo |= geo.T
    return (names, xx, y, r, mu, scale, (y - mu) / scale, tr, va, te, geo)

def score_gauss(y, m, v):
    sd = np.sqrt(v)
    z = (y - m) / sd
    pit = ndtr(z)
    cr = sd * (z * (2 * pit - 1) + 2 * np.exp(-z * z / 2) / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))
    return (m, v, cr, (pit >= 0.05) & (pit <= 0.95), (ndtr((m - 100) / sd) - (y > 100)) ** 2, pit)


# Graphical lasso and forecast covariates
# ------------------------------------------------------------------------


def glasso(S, alpha, maxiter=3000, tol=1e-06):
    """Estimate a sparse precision matrix by alternating direction updates."""
    d = len(S)
    X = Z = np.eye(d)
    U = np.zeros_like(S)
    rho = 1.0
    ok = False
    for it in range(maxiter):
        e, V = np.linalg.eigh(rho * (Z - U) - S)
        X = V * ((e + np.sqrt(e * e + 4 * rho)) / (2 * rho)) @ V.T
        prev = Z
        Y = X + U
        Z = np.sign(Y) * np.maximum(abs(Y) - alpha / rho, 0)
        np.fill_diagonal(Z, np.diag(Y))
        Z = (Z + Z.T) / 2
        U += X - Z
        primal = np.linalg.norm(X - Z)
        dual = rho * np.linalg.norm(Z - prev)
        if max(primal, dual) < tol:
            ok = True
            break
        if (it + 1) % 25 == 0:
            if primal > 10 * dual:
                rho *= 2
                U /= 2
            elif dual > 10 * primal:
                rho /= 2
                U *= 2
    mine = np.linalg.eigvalsh(Z)[0]
    C = np.linalg.inv(Z) if mine > 0 else np.full_like(S, np.nan)
    G = S - C
    active = abs(Z) > 1e-10
    np.fill_diagonal(active, False)
    off = ~active
    np.fill_diagonal(off, False)
    kkt = max(np.max(abs(np.diag(G))), np.max(abs((G + alpha * np.sign(Z))[active]), initial=0),
        np.max(np.maximum(abs(G[off]) - alpha, 0), initial=0))
    ok = ok and mine > 0 and (kkt < 1e-05)
    return (C, Z, [it + 1, primal, dual, mine, kkt, ok])

def roll(a, d):
    return pd.DataFrame(a).rolling(d, min_periods=1).mean().to_numpy()

def features(z, b, Q, psi, mu, scale, o, h, gx, gr):
    """Build forecast inputs using information available at each origin."""
    n = len(b) // 2
    _, _, mf, vf, *_ = kf(z, b, Q, psi)
    c = np.clip(mf[:, :n], -3, 3)
    u = np.clip(mf[:, n:], -3, 3)
    v = c[o]
    w = u[o]
    gap = ~np.isfinite(z[o, :n])
    phi = b[:n] ** h
    m = mu[o + h, :n] + scale[:n] * phi * mf[o, :n]
    s = scale[:n] * np.sqrt(phi ** 2 * vf[o, :n] + np.diag(Q)[:n] * (1 - phi ** 2) / (1 - b[:n] ** 2) + psi)
    d = np.clip((mu[o + h, :n] - 90) / 30, -3, 3)
    broadcast = lambda x: np.broadcast_to(x[:, None], v.shape)
    net = broadcast(v.mean(1))
    change = v - c[o - 1]
    recent = roll(c, 30)[o]
    X = [np.ones_like(v), d, v, w, change, recent, net, broadcast(w.mean(1)), gap]
    Z = [s / 30, np.ones_like(v), np.maximum(v, 0), abs(change), abs(net), gap]
    av = gap @ gr.T
    G = [v @ gx.T, w @ gx.T, av, v @ gx.T * av]
    H = [abs(v - v @ gx.T), av]
    return (m, s, X, Z, G, H)

def design(m, s, X, Z, G, H, kind):
    if kind == 'graph':
        X = X + G
        Z = Z + H
    return (np.stack(X, axis=-1), np.stack(Z, axis=-1))


# Hamiltonian Monte Carlo, rank diagnostics, and conditional posteriors
# ------------------------------------------------------------------------

from scipy.special import ndtri, expit
from scipy.stats import rankdata


def diagnostics(A):
    """Summarize split-chain convergence and bulk and tail effective sample sizes."""
    n = A.shape[1] // 2

    def split(x):
        return np.concatenate([x[:, :n], x[:, n:]])

    def rhat(x):
        x = split(x)
        r = rankdata(x.reshape(-1, x.shape[-1]), axis=0)
        x = ndtri((r - 0.375) / (len(r) + 0.25)).reshape(x.shape)
        return np.sqrt((n - 1) / n + np.var(x.mean(1), axis=0, ddof=1) / np.var(x, axis=1, ddof=1).mean(0))

    def ess(x):
        x = split(x)
        m = len(x)
        w = x.var(1, ddof=1).mean(0)
        v = w * (1 - 1 / n) + x.mean(1).var(0, ddof=1)
        t = np.fft.rfft(x - x.mean(1, keepdims=True), n=2 * n, axis=1)
        ac = np.fft.irfft(abs(t) ** 2, axis=1)[:, :n].mean(0) / n
        rho = 1 - (w - ac) / v
        rho[0] = 1
        pairs = rho[::2] + rho[1::2]
        tau = -1 + 2 * np.maximum(0, np.minimum.accumulate(pairs, axis=0)).sum(0)
        return m * n / np.maximum(tau, 1 / np.log10(m * n))
    ra = np.maximum(rhat(A), rhat(abs(A - np.median(A, axis=(0, 1)))))
    flat = A.reshape(-1, A.shape[-1])
    z = ndtri((rankdata(flat, axis=0) - 0.375) / (len(flat) + 0.25)).reshape(A.shape)
    tail = np.minimum(*[ess((A <= u).astype(float)) for u in np.quantile(flat, [0.05, 0.95], axis=0)])
    return (ra, ess(z), tail)

def hmc(val, grad, transform, p, seed, tag, step=0.2, keep=2000, warm=400):
    """Run Hamiltonian Monte Carlo and save transformed draws and chain diagnostics."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4, p)) * 1.6
    U = val(x)
    draws = []
    acc = []
    de = []
    for it in range(keep + warm):
        v = rng.normal(size=x.shape)
        old = U + 0.5 * (v * v).sum(1)
        dt = step * rng.uniform(0.7, 1.3)
        w = x.copy()
        v -= 0.5 * dt * grad(w)
        for j in range(8):
            w += dt * v
            v -= (0.5 if j == 7 else 1.0) * dt * grad(w)
        V = val(w)
        delta = V + 0.5 * (v * v).sum(1) - old
        ok = np.log(rng.uniform(size=4)) < -delta
        x[ok] = w[ok]
        U[ok] = V[ok]
        if it >= warm:
            draws.append(transform(x.copy()))
            acc.extend(ok)
            de.extend(delta)
    A = np.stack(draws, axis=1)
    rh, bu, ta = diagnostics(A)
    np.savez_compressed(OUT / (tag + '.npz'), draws=A)
    pd.DataFrame(dict(model=tag, param=np.arange(A.shape[-1]), mean=A.mean((0, 1)), sd=A.std((0, 1)), rhat=rh,
        bulk=bu, tail=ta, accept=np.mean(acc), delta=max(abs(np.array(de))))).to_csv(OUT / (tag + '.csv'), index=False)
    print(tag, np.mean(acc), max(rh), min(bu), min(ta), flush=True)
    return A.reshape(-1, A.shape[-1])

def report(X, pl, pg, yr):
    from scipy.interpolate import CubicSpline
    d = pg / pl - 1
    a = np.arange(-32, 32.01, 0.125)
    co = CubicSpline(a, np.array([np.log1p(expit(u) * d).mean(1) for u in a])).c
    idx = np.arange(len(X))
    sd = np.array([1.5, 0.75, 0.75])
    base = np.array([-3.0, 0.0, 0.0])

    def trans(t):
        return t * sd + base

    def val(t):
        return 0.5 * (t * t).sum(1) - np.array([np.log1p(v[:, None] * d).mean(1).sum() for v in expit(trans(t) @ X.T)])

    def grad(t):
        a0 = trans(t) @ X.T
        ix = np.clip(((a0 + 32) * 8).astype(int), 0, len(a) - 2)
        u = a0 - a[ix]
        dv = (3 * co[0, ix, idx] * u + 2 * co[1, ix, idx]) * u + co[2, ix, idx]
        return t - dv @ X * sd
    return hmc(val, grad, trans, 3, 83000 + yr, 'gate' + str(yr), 0.155)

def proc(sse, count, yr):
    """Sample the conditional variance scale for one evaluation year."""
    a = 3 + count / 2
    c = 2 + sse / 2

    def v(t):
        return a * (np.expm1(t[:, 0] / np.sqrt(a)) - t[:, 0] / np.sqrt(a))

    def g(t):
        return np.sqrt(a) * np.expm1(t / np.sqrt(a))
    return hmc(v, g, lambda x: c / a * np.exp(-x / np.sqrt(a)), 1, 85000 + yr, 'scale' + str(yr)).mean()


# Copula probabilities and covariance loss for a given reporting mask
# ------------------------------------------------------------------------
"""Rolling matched-margin reporting validation, process-risk and measured-outcome masking."""

from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from numpy.polynomial.legendre import leggauss
from scipy.stats import spearmanr
nodes, weights = leggauss(12)

def biv(a, b, r):
    s = r * (nodes + 1) / 2
    return ndtr(a) * ndtr(b) + r / 2 * np.sum(weights * np.exp(-(a[..., None] ** 2 - 2 * s * a[...,
        None] * b[..., None] + b[..., None] ** 2) / (2 * (1 - s * s))) / np.sqrt(1 - s * s), axis=-1) / (2 * np.pi)

def top(c, e):
    n = len(c)
    i, j = np.triu_indices(n, 1)
    ix = np.argsort(np.abs(c[i, j]))[-e:]
    g = np.zeros((n, n), bool)
    g[i[ix], j[ix]] = 1
    return g | g.T

def project(base, delta):
    lo, hi = (0.0, 1.0)
    for _ in range(24):
        mid = (lo + hi) / 2
        if np.linalg.eigvalsh(base + mid * delta)[0] >= 0.04:
            lo = mid
        else:
            hi = mid
    return base + lo * delta

def risk(P, b, scale, noise, masks, active):
    """Compute next-step variance loss once per unique pattern of missing primary reports."""
    n = len(b) // 2
    ix = np.flatnonzero(active)
    S = P[np.ix_(ix, ix)]
    K = S + noise * np.eye(len(ix))
    Ki = np.linalg.inv(K)
    H = b[:n, None] * P[:n, ix] @ Ki
    G = H.T @ ((scale[:n] ** 2 * active / max(active.sum(), 1))[:, None] * H)
    missing = ~np.atleast_2d(masks)[:, ix]
    unq, back = np.unique(missing, axis=0, return_inverse=True)
    ans = np.zeros(len(unq))
    ks = unq.sum(1)
    for k in np.unique(ks):
        if not k:
            continue
        rows = np.flatnonzero(ks == k)
        ids = np.where(unq[rows])[1].reshape(-1, k)
        ans[rows] = np.trace(np.linalg.solve(Ki[ids[:, :, None], ids[:, None, :]],
            G[ids[:, :, None], ids[:, None, :]]), axis1=1, axis2=2)
    return ans[back]

def crps(x, y):
    """Evaluate the empirical continuous ranked probability score along the last axis."""
    m = x.shape[-1]
    return np.mean(abs(x - y), axis=-1) - np.sort(x, axis=-1) @ ((2 * np.arange(1, m + 1) - m - 1) / m ** 2)


def exact_probabilities():
    """Section 5.1. Enumerate losses with rational arithmetic."""
    from fractions import Fraction as F
    import itertools, numpy as np
    from math import prod
    p = F(4, 5)

    def var(k):
        if not k:
            return F(0)
        return (k - 1) * F(1, 5) ** 2 / F(9,
            20) + (1 + F(4, 5) * (k - 1) + F(16, 25) * (4 - k) * k / (1 + F(4, 5) * (k - 1))) * (1 + F(4,
            5) * (k - 1)) / (F(5, 4) + F(4, 5) * (k - 1))
    x = list(itertools.product([0, 1], repeat=8))

    def loss(z):
        return p * p * (2 * var(4) - var(sum(z[:4])) - var(sum(z[4:]))) / 8

    def mass(z):
        return p ** sum(z) * (1 - p) ** (len(z) - sum(z))
    L = list(map(loss, x))
    q = list(map(mass, x))
    T = next((t for t in sorted(set(L)) if sum((w for w, l in zip(q, L) if l <= t)) >= F(9, 10)))
    print(float(T), float(sum((w for l, w in zip(L, q) if l == T))))
    for gs in [[[0, 1, 2, 3], [4, 5, 6, 7]], [[i, i + 4] for i in range(4)]]:

        def gm(z):
            return prod(((p if z[g[0]] else 1 - p) if len(set((z[i] for i in g))) == 1 else 0 for g in gs))
        m = [F(2, 5) * a + F(3, 5) * gm(z) for a, z in zip(q, x)]
        print(*[float(sum((w for l, w in zip(L, a) if l > T))) for a in [q, m]], float(sum((w * l for l, w in zip(L, m)))))
        print(float(sum((sum((w * (z[i] - p) * (z[j] - p) for z, w, l in zip(x, q, L) if l > T)) * F(3,
            5) / (p * (1 - p)) for g in gs for i, j in itertools.combinations(g, 2)))))


def simulate_partitions():
    """Table 2A. Fit likelihood benchmarks for eight stations."""
    """Grid maximum likelihood for two partitions families, no posterior."""
    import os
    from pathlib import Path
    import numpy as np, pandas as pd
    from itertools import combinations
    from scipy.special import logsumexp
    from scipy.stats import beta
    out = ROOT / 'results'
    rng = np.random.default_rng(59121)
    n = 8
    p = 0.8
    M = 2 ** n
    A = (np.arange(M)[:, None] >> np.arange(n) & 1).astype(bool)
    count = A.sum(1)
    ind = p ** count * (1 - p) ** (n - count)
    partitions = []
    for first in combinations(range(n), 4):
        if 0 not in first:
            continue
        partitions.append((first, tuple((i for i in range(n) if i not in first))))

    def pairs(xs):
        if not xs:
            yield ()
            return
        for j in xs[1:]:
            for pp in pairs(tuple((x for x in xs[1:] if x != j))):
                yield (((xs[0], j),) + pp)
    partitions += list(pairs(tuple(range(n))))

    def groupmass(part):
        z = np.ones(M)
        k = np.zeros(M, int)
        for g in part:
            x = A[:, g]
            z *= np.all(x == x[:, :1], axis=1)
            k += x[:, 0]
        return z * p ** k * (1 - p) ** (len(part) - k)
    G = np.array([groupmass(x) for x in partitions])
    grid = np.linspace(0.025, 0.975, 39)
    P = (1 - grid[None, :, None]) * ind + grid[None, :, None] * G[:, None, :]
    assert np.max(abs(P @ A - p)) < 1e-12
    flat = P.reshape(-1, M)
    logflat = np.log(flat)
    shared = P[0]
    sharedlog = np.log(shared)
    S = np.eye(n)
    for g in partitions[0]:
        for i in g:
            for j in g:
                if i != j:
                    S[i, j] = 0.8
    b = 0.8
    Q = (1 - b * b) * S
    base = np.trace(b * b * S + Q) / n
    risks = []
    for mask in A:
        ids = np.flatnonzero(mask)
        C = b * S[:, ids]
        risks.append(base - np.trace(C @ np.linalg.solve(S[np.ix_(ids, ids)] + 0.25 * np.eye(len(ids)),
            C.T)) / n if len(ids) else base)
    risk = np.array(risks)
    L = risk - risk[-1]
    order = np.argsort(L)
    u = L[order][np.searchsorted(np.cumsum(ind[order]), 0.9)]
    tail = L > u
    assert np.all(L >= -1e-10)
    D = np.abs(L[:, None] - L[None, :])
    scens = {'independent': ind, 'aligned': 0.4 * ind + 0.6 * G[0],
        'misaligned': 0.4 * ind + 0.6 * groupmass(((0, 2, 4, 6), (1, 3, 5, 7))),
        'pairs': 0.4 * ind + 0.6 * groupmass(((0, 4), (1, 5), (2, 6), (3, 7))),
        'misspecified_global': 0.4 * ind + 0.6 * groupmass((tuple(range(n)),))}
    rows = []
    for label, truth in scens.items():
        true_mean = truth @ L
        true_tail = truth @ tail
        oracle_crps = 0.5 * truth @ D @ truth
        for rep in range(200):
            counts = rng.multinomial(365, truth)
            l = logflat @ counts
            ix = np.argmax(l)
            ps = np.argmax(sharedlog @ counts)
            preds = {'independent': ind, 'shared_graph': shared[ps], 'dual_graph': flat[ix],
                'empirical': (counts + 10 * ind) / (365 + 10)}
            for model, v in preds.items():
                mean = v @ L
                tp = v @ tail
                crps = v @ D @ truth - 0.5 * v @ D @ v
                bs = true_tail * (1 - tp) ** 2 + (1 - true_tail) * tp * tp
                ss = np.cumsum(v[order])
                lo = L[order][np.searchsorted(ss, 0.05)]
                hi = L[order][np.searchsorted(ss, 0.95)]
                cover = truth[(L >= lo - 1e-12) & (L <= hi + 1e-12)].sum()
                rows.append([label, rep, model, true_mean, mean, true_tail, tp, crps,
                    crps - oracle_crps, bs, (tp - true_tail) ** 2, abs(mean - true_mean), cover, l[ix], ix // 39])
        print(label, 'done', flush=True)
    d = pd.DataFrame(rows, columns=['scenario', 'rep', 'model', 'true_mean', 'mean_risk', 'true_tail',
        'tail_prob', 'CRPS', 'excess_CRPS', 'Brier', 'tail_squared_error', 'mean_abs_error', 'coverage', 'loglik',
        'ML_graph'])
    d.to_csv(out / 'simulation_known_risk_reps.csv', index=False)
    s = d.groupby(['scenario', 'model']).agg(true_mean=('true_mean', 'mean'), mean_risk=('mean_risk', 'mean'),
        true_tail=('true_tail', 'mean'), tail_prob=('tail_prob', 'mean'), CRPS=('CRPS', 'mean'),
        excess_CRPS=('excess_CRPS', 'mean'), Brier=('Brier', 'mean'),
        tail_RMSE=('tail_squared_error', lambda x: np.sqrt(x.mean())), mean_abs_error=('mean_abs_error', 'mean'),
        coverage=('coverage', 'mean')).reset_index()
    s.to_csv(out / 'simulation_known_risk_scores.csv', index=False)
    print('threshold', u)
    print(s.to_string(index=False))


def simulate_persistence(size):
    """Table 2B. Compare fixed and time-varying disruption probabilities."""
    """Training ML for block/regime benchmarks."""
    import os
    import sys, numpy as np, pandas as pd
    from pathlib import Path
    from scipy.special import logsumexp
    from scipy.stats import beta
    out = ROOT / 'results'
    n = size
    rng = np.random.default_rng(4137 + n)
    p = 0.8
    G = 5
    g = np.arange(n) % G
    g2 = np.arange(n) * 3 // G % G
    groups = [np.flatnonzero(g == i) for i in range(G)]
    groups2 = [np.flatnonzero(g2 == i) for i in range(G)]
    sz = np.array([len(j) for j in groups])
    b = 0.8
    q = 1 - b * b
    noise = 0.35
    train = 300
    test = 150
    T = train + test
    M = 256
    reps = 200

    def iid(shape):
        return rng.random(shape) < p

    def draw_block(num, groups, prob=0.65):
        a = iid((num, n))
        for ix in groups:
            sh = rng.random(num) < prob
            v = iid(num)
            a[np.ix_(sh, ix)] = v[sh, None]
        return a

    def draw_global(num):
        a = iid((num, n))
        sh = rng.random(num) < 0.8
        a[sh] = iid(sh.sum())[:, None]
        return a

    def logind(A):
        return A.sum(-1) * np.log(p) + (n - A.sum(-1)) * np.log(1 - p)

    def logblock(A, groups):
        x = np.zeros(A.shape[:-1])
        for ix in groups:
            k = A[..., ix].sum(-1)
            m = len(ix)
            lp = k * np.log(p) + (m - k) * np.log(1 - p)
            z = 0.35 * np.exp(lp) + 0.65 * (p * (k == m) + (1 - p) * (k == 0))
            x += np.log(z)
        return x

    def logglobal(A):
        k = A.sum(-1)
        return np.log(0.2 * np.exp(logind(A)) + 0.8 * (p * (k == n) + (1 - p) * (k == 0)))
    counts = lambda A: np.stack([A[..., ix].sum(-1) for ix in groups], axis=-1)
    vals1 = np.array([0.005, 0.02, 0.06, 0.12, 0.25])
    vals2 = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
    u, v = np.meshgrid(vals1, vals2, indexing='ij')
    a01 = u.ravel()
    a10 = v.ravel()
    K = len(a01)
    grid = np.linspace(0, 1, 41)
    rows = []
    for sc in ['no_shock', 'persistent_global', 'persistent_global_aligned']:
        for rep in range(reps):
            actual_groups = groups if sc.endswith('aligned') else groups2
            idx0 = 1 if sc.endswith('aligned') else 2
            z = np.zeros(T, bool)
            if sc != 'no_shock':
                z[0] = rng.random() < 0.06 / (0.06 + 0.2)
                for t in range(1, T):
                    z[t] = rng.random() < (1 - 0.2 if z[t - 1] else 0.06)
            A = draw_block(T, actual_groups)
            A[z] = draw_global(z.sum())
            cnt = counts(A)
            P = np.empty((T, G))
            post = np.ones(G)
            for t in range(T):
                P[t] = b * b * post + q
                post = 1 / (1 / P[t] + cnt[t] / noise)
            le = np.stack([logblock(A, groups), logblock(A, groups2)], axis=1)
            lg = logglobal(A)
            sh = np.broadcast_to(a01 / (a01 + a10), (2, K)).copy()
            ll = np.zeros_like(sh)
            w_dyn = []
            w_fixed = []
            w_graph = []
            w_shared = []
            for t in range(train):
                mx = max(le[t].max(), lg[t])
                e = np.exp(le[t] - mx)[:, None]
                h = np.exp(lg[t] - mx)
                lik = (1 - sh) * e + sh * h
                ll += np.log(lik)
                sh = a01 + (1 - a01 - a10) * sh * h / lik
            i, j = np.unravel_index(ll.argmax(), ll.shape)
            v0 = sh[i, j]
            e = np.exp(le[:train])
            h = np.exp(lg[:train])
            ls = np.log(e[:, :, None] * (1 - grid) + h[:, None, None] * grid).sum(0)
            r, s = np.unravel_index(ls.argmax(), ls.shape)
            ix = le[:train].sum(0).argmax()

            def wt(u, d):
                return [0, (1 - u) * (d == 0), (1 - u) * (d == 1), u]
            for t in range(train, T):
                w_dyn.append(wt(v0, i))
                w_fixed.append(wt(grid[s], r))
                w_graph.append(wt(0.0, ix))
                w_shared.append(wt(0.0, 0))
                shock = v0 * np.exp(lg[t])
                v0 = a01[j] + (1 - a01[j] - a10[j]) * shock / ((1 - v0) * np.exp(le[t, i]) + shock)
            P0 = P[train:]
            full = 1 / (1 / P0 + sz / noise)
            truth = (b * b * (1 / (1 / P0 + cnt[train:] / noise) - full) * sz / n).sum(1)
            S = [counts(iid((M, n))), counts(draw_block(M, groups)), counts(draw_block(M, groups2)), counts(draw_global(M))]
            L = np.stack([(b * b * (1 / (1 / P0[:, None, :] + cc[None, :, :] / noise) - full[:, None,
                :]) * sz / n).sum(2) for cc in S], axis=1)
            threshold = np.quantile(L[:, 0, :], 0.9, axis=1)
            event = truth > threshold
            flat = L.reshape(test, -1)
            order = np.argsort(flat, axis=1)
            sortedL = np.take_along_axis(flat, order, axis=1)
            cmp = order // M
            abs_error = np.mean(abs(L - truth[:, None, None]), axis=2)
            tails = np.mean(L > threshold[:, None, None], axis=2)
            for model, W in [('independent', np.tile([1, 0, 0, 0], (test, 1))), ('shared', w_shared),
                ('distinct_graph', w_graph), ('static_shock', w_fixed), ('dynamic_shock', w_dyn)]:
                W = np.array(W)
                assert np.max(abs(W.sum(1) - 1)) < 1e-08
                ww = np.take_along_axis(W, cmp, axis=1) / M
                c = np.cumsum(ww, axis=1)
                crps = (W * abs_error).sum(1) - np.sum(np.diff(sortedL, axis=1) * c[:, :-1] * (1 - c[:, :-1]), axis=1)
                tp = (W * tails).sum(1)
                bs = (tp - event) ** 2
                rows.append([n, sc, rep, model, crps.mean(), bs.mean(), tp.mean(), event.mean(), z[train:].mean()])
        print(n, sc, 'done', flush=True)
    d = pd.DataFrame(rows, columns=['N', 'scenario', 'rep', 'model', 'CRPS', 'tail_Brier', 'pred_tail',
        'observed_tail', 'shock_frequency'])
    d.to_csv(out / f'dynamic_sim_{n}_reps.csv', index=False)
    s = d.groupby(['N', 'scenario', 'model']).mean(numeric_only=True).reset_index().drop(columns='rep')
    s.to_csv(out / f'dynamic_sim_{n}_scores.csv', index=False)
    print(s.to_string(index=False), flush=True)


def simulate_ring():
    """Table 2C. Fit the generalized posterior for the ring experiment."""
    """Misspecified clustered shock stress test, fixed margins, 150 independent reps/scenario.
    Known process covariance and candidate reporting templates; true block shock absent from candidates.
    """
    OUT = ROOT / 'results'
    from scipy.special import expit, ndtri
    from scipy.integrate import quad
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(5509)
    n = 12
    p = 0.75
    cut = ndtri(p)
    tri = np.triu_indices(n, 1)
    N = 2 ** n
    bits = (np.arange(N)[:, None] >> np.arange(n) & 1).astype(bool)
    Q = 0.7 ** np.minimum(abs(np.arange(n)[:, None] - np.arange(n)), n - abs(np.arange(n)[:, None] - np.arange(n)))
    Q += 0.15 * np.eye(n)
    C = Q
    S = Q + 0.1 * np.eye(n)
    base = np.trace(Q) / n
    loss = np.empty(N)
    for i, a in enumerate(bits):
        ix = np.flatnonzero(a)
        loss[i] = base - np.trace(C[:, ix] @ np.linalg.solve(S[np.ix_(ix, ix)], C[ix, :])) / n if len(ix) else base
    loss -= loss[-1]
    I = np.eye(n)
    globalC = 0.3 * I + 0.7 * np.ones((n, n))
    localC = 0.65 * I + 0.35 * np.equal.outer(np.arange(n) // 3, np.arange(n) // 3)
    blockC = 0.15 * I + 0.85 * np.equal.outer(np.arange(n) // 6, np.arange(n) // 6)
    models = {'independent': I, 'local': localC, 'global': globalC}
    bank = {}
    probs = {}
    for k, c in models.items():
        u = qmc.Sobol(n, scramble=True, seed=5509).random_base2(15)
        m = ndtri(u) @ np.linalg.cholesky(c).T < cut
        ids = m @ (1 << np.arange(n))
        freq = np.bincount(ids, minlength=N) / len(ids)
        bank[k] = freq
        rho = c[tri]
        j = np.array([p * p + quad(lambda rho: np.exp(-cut * cut / (1 + rho)) / (2 * np.pi * np.sqrt(1 - rho * rho)), 0, v, epsabs=1e-12)[0] for v in rho])
        probs[k] = np.stack([1 - 2 * p + j, p - j, p - j, j], axis=1)
    order = np.argsort(loss)
    l = loss[order]
    delta = np.diff(l)
    F = {k: np.cumsum(v[order])[:-1] for k, v in bank.items()}
    idx = np.argsort(order)
    keys = list(models)
    A = np.array([[np.sum(delta * F[k] * F[j]) for j in keys] for k in keys])
    B = np.array([np.r_[np.cumsum((delta * F[k])[::-1])[::-1], 0][idx] for k in keys])
    tail = loss.max() - loss
    th = np.quantile(loss[np.repeat(np.arange(N), np.maximum((bank['local'] * 32768).astype(int), 0))], 0.9)
    tailp = np.array([v[loss > th].sum() for v in bank.values()])
    rows = []
    cases = []
    for scenario in ['independent', 'global_persistent', 'unseen_block_persistent']:
        for rep in range(150):
            T = 360
            reg = np.zeros(T, dtype=int)
            for t in range(1, T):
                reg[t] = rng.random() < (0.88 if reg[t - 1] else 0.06)
            cov0 = I if scenario == 'independent' else localC
            cov1 = I if scenario == 'independent' else globalC if scenario == 'global_persistent' else blockC
            noise = rng.normal(size=(T, n))
            m = np.where(reg[:, None] > 0, noise @ np.linalg.cholesky(cov1).T, noise @ np.linalg.cholesky(cov0).T) < cut
            ids = m @ (1 << np.arange(n))
            ix = np.r_[9, m.sum(1)[:-1]]
            obs = m[:, tri[0]].astype(int) * 2 + m[:, tri[1]].astype(int)
            pi = np.arange(len(tri[0]))[None, :]
            ratios, group = np.unique(probs['global'] / probs['local'] - 1, return_inverse=True)
            gg = group.reshape(len(tri[0]), 4)[pi, obs]
            counts = np.zeros((13, len(ratios)))
            np.add.at(counts, (ix[:240, None], gg[:240]), 1 / len(tri[0]))
            cases.append((scenario, rep, ix, ids, counts))
    C0 = np.stack([r0[-1] for r0 in cases])
    X = np.c_[np.ones(13), (9 - np.arange(13)) / 1.5]
    N0 = len(cases)
    sd = np.array([1.5, 1.0])
    mu = np.array([-3.0, 0])

    def evaluate(t, energy=False):
        g = expit((t * sd + mu) @ X.T)
        z = 1 + g[..., None] * ratios
        if energy:
            return 0.5 * (t * t).sum(-1) - np.einsum('icjk,ijk->ic', np.log(z), C0)
        d = np.einsum('icjk,ijk->icj', ratios / z, C0)
        return t - d * g * (1 - g) @ X * sd
    x = rng.normal(size=(N0, 4, 2)) * 1.6
    U = evaluate(x, True)
    chain = []
    acc = []
    de = []
    for it in range(1200):
        v = rng.normal(size=x.shape)
        old = U + 0.5 * (v * v).sum(-1)
        dt = 0.14 * rng.uniform(0.7, 1.3)
        w = x.copy()
        v -= 0.5 * dt * evaluate(w)
        for j in range(9):
            w += dt * v
            v -= (0.5 if j == 8 else 1.0) * dt * evaluate(w)
        V = evaluate(w, True)
        delta = V + 0.5 * (v * v).sum(-1) - old
        ok = np.log(rng.uniform(size=delta.shape)) < -delta
        x[ok] = w[ok]
        U[ok] = V[ok]
        if it >= 200:
            chain.append(x * sd + mu)
            acc.append(ok)
            de.append(abs(delta))
        if it % 200 == 0:
            print(it, flush=True)
    chain = np.stack(chain, axis=2)
    np.savez_compressed(OUT / 'ring_draws.npz', draws=chain)
    diag = []
    for k, (scenario, rep, ix, ids, _) in enumerate(cases):
        a, b0, c0 = diagnostics(chain[k])
        diag.append([scenario, rep, a.max(), b0.min(), c0.min(), np.mean(np.array(acc)[:, k]), np.max(np.array(de)[:, k])])
        gate = expit(chain[k].reshape(-1, 2) @ X.T).mean(0)[ix]
        static = np.full(120, gate[:240].mean())
        test = ids[240:]
        obs_tail = loss[test] > th
        for model, ww in [('independent', np.tile([1, 0, 0], (120, 1))),
            ('local', np.tile([0, 1, 0], (120, 1))), ('static', np.c_[np.zeros(120), 1 - static, static]),
            ('dynamic', np.c_[np.zeros(120), 1 - gate[240:], gate[240:]])]:
            cr = np.einsum('ti,ij,tj->t', ww, A, ww) - 2 * np.sum(ww * B[:, test].T, 1) + tail[test]
            br = (ww @ tailp - obs_tail) ** 2
            rows.append([scenario, rep, model, cr.mean(), br.mean()])
    df = pd.DataFrame(rows, columns=['scenario', 'rep', 'model', 'CRPS', 'tail_Brier'])
    df.to_csv(OUT / 'misspec_reps.csv', index=False)
    df.groupby(['scenario', 'model'])[['CRPS',
        'tail_Brier']].mean().reset_index().to_csv(OUT / 'misspec_scores.csv', index=False)
    r = []
    for scenario, d in df.groupby('scenario'):
        for metric in ['CRPS', 'tail_Brier']:
            x = d.pivot(index='rep', columns='model', values=metric)
            for ref in ['independent', 'local', 'static']:
                v = x[ref] - x.dynamic
                r.append([scenario, metric, ref, v.mean(),
                    v.mean() - 1.96 * v.std(ddof=1) / np.sqrt(len(v)),
                    v.mean() + 1.96 * v.std(ddof=1) / np.sqrt(len(v))])
    pd.DataFrame(r, columns=['scenario', 'metric', 'reference', 'gain', 'lo',
        'hi']).to_csv(OUT / 'misspec_gains.csv', index=False)
    print(pd.read_csv(OUT / 'misspec_scores.csv').to_string(index=False))
    pd.DataFrame(diag, columns='scenario rep rhat bulk tail acc delta'.split()).to_csv(OUT / 'ring_diag.csv', index=False)


def describe_network():
    """Section 2. Compare availability within and between stations."""
    """Compute coverage and co-missingness summaries for Figure 1."""
    import os
    from pathlib import Path
    import numpy as np, pandas as pd, hashlib, json
    from scipy.special import comb
    from scipy.integrate import quad
    from scipy.stats import norm
    root = ROOT
    out = OUT
    x = pd.read_excel(RAW / 'AQI_93_1403_final.xlsx')
    print(x.shape, x.columns)
    assert not x.duplicated(['Stations', 'تاریخ']).any()
    print('raw', x.shape)
    pol = ['CO', 'O3', 'NO2', 'SO2', 'PM10', 'PM2.5']
    for k in pol + ['AQI']:
        a = x.pivot(index='تاریخ', columns='Stations', values=k)
        assert a['Sharif'].equals(a['Shahrdari-2'])
    x = x[x.Stations != 'Shahrdari-2'].copy()
    x['year'] = x['تاریخ'].str[:4].astype(int)
    x['ym'] = x['تاریخ'].str[:7]
    print('dates', x['تاریخ'].nunique(), x['تاریخ'].min(), x['تاریخ'].max())
    print(x[pol].describe())
    names = x.groupby('Stations')['PM2.5'].count().loc[lambda y: y >= 2000].index
    z = x[x.Stations.isin(names)].sort_values(['Stations', 'تاریخ']).copy()

    def span(s):
        t = s.notna()
        return t.cummax() & t.iloc[::-1].cummax().iloc[::-1] & (t.sum() >= 180)
    E = z.groupby('Stations')[pol].transform(span)
    R = z[pol].notna()
    gap = E['PM2.5'] & ~R['PM2.5']
    K = E.sum(axis=1)
    M = (E & ~R).sum(axis=1)
    print('cohort', len(names), E['PM2.5'].sum(), R['PM2.5'].sum(), gap.sum(), (gap & R.NO2).sum())
    print('counts', [(gap & m).sum() for m in ((M == 1) & (K > 1), (M > 1) & (M < K), (M == K) & (K > 1), K == 1)])
    zc = z.dropna(subset=['PM2.5', 'NO2'])
    pairs = zc[['PM2.5', 'NO2']]
    y = pairs - zc.groupby(['Stations', 'ym'])[['PM2.5', 'NO2']].transform('mean')
    print('pairs and corr', len(zc), pairs.corr().iloc[0, 1], y.corr().iloc[0, 1])
    print('all-centered', (z[['PM2.5', 'NO2']] - z.groupby(['Stations', 'ym'])[['PM2.5',
        'NO2']].transform('mean')).corr().iloc[0, 1])
    gaps = gap.groupby([z.Stations, (~gap).cumsum()]).sum()
    print('runs', (gaps >= 3).sum(), gaps.max())
    Epm = E['PM2.5']
    by = z.Stations
    stat = pd.DataFrame({'expected': Epm.groupby(by).sum(), 'gap': gap.groupby(by).sum()})
    stat['rate'] = stat.gap / stat.expected
    stat.to_csv(out / 'eda_rates.csv')
    gap.astype(float).where(Epm).groupby([z['تاریخ'], by]).first().unstack().corr().to_csv(out / 'phi.csv')
    print('gap range', stat.rate.min(), stat.rate.max())


def train_filters():
    """Section 3. Estimate each expanding training window and all candidate filters."""
    O = ROOT / 'results'
    O.mkdir(exist_ok=True)

    def main():
        raw, dates, years = load()
        cases = []
        post = []
        diags = []
        for yr in (1401, 1402, 1403):
            end = np.flatnonzero(years == yr)[-1] + 1
            ds = dates[:end]
            names, xx, y, r, mu, scale, z, tr, va, te, geo = data_fold(raw, ds, years[:end], yr)
            n = len(names)
            nt = tr.sum()
            nv = va.sum()
            b, q, _ = fit_em(z[:nt])
            np.savez_compressed(OUT / f'fold_{yr}', names=names, b=b, q=q, graph=graph(q, n, int(geo.sum() / 2)))
            d = len(b)
            s = np.sqrt(np.diag(q))
            c = corr(q)
            ev, u = np.linalg.eigh(c)
            templates = {'dense': q, 'local': np.diag(np.diag(q))}
            for rank in (0, 1, 3):
                L = u[:, -rank:] * np.sqrt(np.maximum(ev[-rank:] - np.median(ev), 0)) if rank else np.zeros((d, 0))
                F = L @ L.T
                R = sym(c - F)
                rs = np.sqrt(np.diag(R))
                rc, P, checks = glasso(corr(R), 0.1)
                diags.append([yr, rank, *checks])
                assert checks[-1], (yr, rank, checks)
                templates[f'rank{rank}'] = (F + rc * rs[:, None] * rs[None, :]) * s[:, None] * s[None, :]
            cfg = list(product(templates, [1.0, 1.05], [0.02, 0.05, 0.15]))
            mp = []
            vp = []
            ss = []
            ld = []
            for name, ar, noise in cfg:
                m, v, _, _, sse, ld0, counts, _ = kf(z, np.clip(b * ar, -0.985, 0.985), templates[name], noise)
                mp.append(m[:, :n])
                vp.append(v[:, :n] + noise)
                ss.append(sse)
                ld.append(ld0)
            mp = np.array(mp)
            vp = np.array(vp)
            ss = np.array(ss)
            ld = np.array(ld)
            tv, sv = np.where(va[:, None] & r[:, :n])
            for k in range(len(cfg)):
                ret = score_gauss(y[tv, sv], mp[k, tv, sv] * scale[sv] + mu[tv, sv], vp[k, tv, sv] * scale[sv] ** 2)
                post.append([yr, *cfg[k], ret[2].mean()])
            np.savez_compressed(O / f'finite_{yr}.npz', names=names, b=b, cfg=np.array(cfg, dtype=str),
                templates=np.array(list(templates.values())), template_names=list(templates))
        pd.DataFrame(post, columns=['year', 'shape', 'ar', 'noise',
            'validation_CRPS']).to_csv(O / 'choices.csv', index=False)
    main()


def forecast_loss(year):
    """Fit the reporting gate and process scale for one evaluation year."""
    FITS = OUT
    QMC_POWER = 9
    FOLDS = (year,)

    def main():
        raw, dates, years = load()
        allrows = []
        graphrows = []
        maskrows = []
        gateout = []
        back = []
        ensembles = []
        mass = []
        for yr in FOLDS:
            end = np.flatnonzero(years == yr)[-1] + 1
            ds = dates[:end]
            names, xx, y, r, mu, scale, z, tr, va, te, geo = data_fold(raw, ds, years[:end], yr)
            n = len(names)
            nt = tr.sum()
            nv = va.sum()
            start = nt + nv
            fit = np.load(FITS / f'fold_{yr}.npz')
            assert list(fit['names']) == names
            b = fit['b']
            q = fit['q']
            gx = fit['graph']
            e = int(gx.sum() / 2)
            rp = r[:, :n]
            no = r[:, n:]
            gap = np.zeros((end, n), int)
            for t in range(end):
                gap[t] = np.where(rp[t], 0, (gap[t - 1] if t else 0) + 1)
            roll = lambda x, w: pd.DataFrame(x.astype(float)).rolling(w, min_periods=1).mean().to_numpy()
            rr = roll(rp, 365)
            globalr = rp.mean(1)
            day = np.arange(end)
            f = np.stack([rp[:-1], no[:-1], np.log1p(gap[:-1]), roll(rp, 7)[:-1], roll(rp, 30)[:-1],
                rr[:-1], np.isfinite(xx[:-1]).sum(2) / 6, np.broadcast_to(globalr[:-1, None], (end - 1, n)),
                np.broadcast_to(np.sin(2 * np.pi * day[1:] / 365.2425)[:, None], (end - 1, n)),
                np.broadcast_to(np.cos(2 * np.pi * day[1:] / 365.2425)[:, None], (end - 1, n))], axis=2)
            p = np.zeros((end - 1, n))
            train = tr[1:] & (day[1:] >= 90)
            B = rp[1:]
            for j in range(n):
                p[:, j] = LogisticRegression(C=1, max_iter=500).fit(f[train, j], B[train, j]).predict_proba(f[:, j])[:, 1]
            p = np.clip(p, 0.005, 0.995)
            a = ndtri(p)
            ii, jj = np.triu_indices(n, 1)
            C = np.eye(n)
            for i, j in zip(ii, jj):
                ai, aj = (a[train, i], a[train, j])
                pi, pj = (p[train, i], p[train, j])
                u, v = (B[train, i], B[train, j])

                def loss(rho):
                    joint = biv(ai, aj, rho)
                    pr = np.where(u, np.where(v, joint, pi - joint), np.where(v, pj - joint, 1 - pi - pj + joint))
                    return -np.log(np.clip(pr, 1e-12, 1)).mean()
                C[i, j] = C[j, i] = minimize_scalar(loss, bounds=(-0.8, 0.93), method='bounded', options={'xatol': 0.015}).x
            gr = top(C, e)
            gr2 = top(C, 2 * e)
            base = float(np.clip(C[ii, jj].mean(), 0, 0.85))
            common = (1 - base) * np.eye(n) + base * np.ones((n, n))
            templates = {'independent': np.eye(n), 'common': common,
                'distinct': project(common, (C - common) * gr), 'distinct_double': project(common, (C - common) * gr2),
                'shared': project(common, (C - common) * gx), 'dense': project(common, C - common),
                'shock40': 0.6 * np.eye(n) + 0.4 * np.ones((n, n)), 'shock70': 0.3 * np.eye(n) + 0.7 * np.ones((n, n)),
                'shock90': 0.1 * np.eye(n) + 0.9 * np.ones((n, n))}
            graphrows.append([yr, n, e, int(np.triu(gr & gx, 1).sum()), base])
            print('reporting', yr, graphrows[-1], flush=True)
            sel = ~tr[1:]
            aa = a[sel]
            pp = p[sel]
            BB = B[sel]
            P = {}
            J = {}
            for k, c in templates.items():
                r0 = c[ii, jj]
                s = r0[:, None] * (nodes + 1) / 2
                u = aa[:, ii, None]
                v = aa[:, jj, None]
                joint = pp[:, ii] * pp[:,
                    jj] + r0 / 2 * np.sum(weights * np.exp(-(u * u - 2 * s * u * v + v * v) / (2 * (1 - s * s))) / np.sqrt(1 - s * s), axis=2) / (2 * np.pi)
                pr = np.where(BB[:, ii], np.where(BB[:, jj], joint, pp[:, ii] - joint),
                    np.where(BB[:, jj], pp[:, jj] - joint, 1 - pp[:, ii] - pp[:, jj] + joint))
                P[k] = np.clip(pr, 1e-12, 1)
            residual = np.r_[0, (p.sum(1) - B.sum(1)) / np.sqrt((p * (1 - p)).sum(1))]
            x = np.c_[1 - globalr[:-1], np.clip(residual[:-1], -5, 5)]
            x = np.clip((x - x[train].mean(0)) / np.maximum(x[train].std(0), 1e-08), -4, 4)[sel]
            gates = []
            pars = []
            lp = []
            X = np.c_[np.ones(len(x)), x]
            pl = (P['distinct'] + P['distinct_double']) / 2
            pg = (P['shock40'] + P['shock70'] + P['shock90']) / 3
            draws = report(X[:nv], pl[:nv], pg[:nv], yr)
            g = expit(X @ draws.T).mean(1)
            W = {k: np.zeros(len(pp)) for k in templates}
            for k in ['distinct', 'distinct_double']:
                W[k] = (1 - g) / 2
            for k in ['shock40', 'shock70', 'shock90']:
                W[k] = g / 3
            np.savez_compressed(OUT / f'inputs{yr}', X=X, pl=pl, pg=pg, nv=nv, names=names, gr=gr, gx=gx, geo=geo, g=g)
            Ws = {k: np.full(len(pp), v[:nv].mean()) for k, v in W.items()}
            models = ['independent', 'common', 'shared', 'distinct', 'distinct_double', 'dense', 'static', 'dynamic']
            P['static'] = sum((Ws[k][:, None] * P[k] for k in templates))
            P['dynamic'] = sum((W[k][:, None] * P[k] for k in templates))
            noise = 0.05
            qref = q
            bref = np.clip(b * 1.05, -0.985, 0.985)
            _, _, _, _, sse, _, counts, pf = kf(z, bref, qref, noise, full=True)
            sm = proc(sse[va].sum(), counts[va].sum(), yr)
            print('scale', sm, flush=True)
            scale_mean = np.full(end - nt, sm)
            Ls = {k: np.linalg.cholesky(c) for k, c in templates.items()}
            daily = []
            for t in range(nt, end):
                i = t - nt
                P0 = pf[t - 1] * bref[:, None] * bref[None, :] + qref
                P0 = P0 * 1
                if i % 100 == 0:
                    print(yr, i, flush=True)
                u = qmc.Sobol(n + 1, scramble=True, seed=55000 + t).random_base2(QMC_POWER)
                eps = ndtri(u[:, :n])
                masks = {k: eps @ L.T < a[t - 1] for k, L in Ls.items()}
                for name, W0 in [('static', Ws), ('dynamic', W)]:
                    ids = np.minimum(np.searchsorted(np.cumsum([W0[k][i] for k in templates]), u[:, -1]), len(templates) - 1)
                    masks[name] = np.stack([masks[k] for k in templates])[ids, np.arange(len(u))]
                for mode, active in [('fixed', np.ones(n, bool)),
                    ('active90', rr[t - 1] >= 90 / 365), ('active180', rr[t - 1] >= 180 / 365)]:
                    if not active.any():
                        continue
                    truth = risk(P0, bref, scale, noise, rp[t], active)[0] * scale_mean[i]
                    arr = risk(P0, bref, scale, noise,
                        np.concatenate([masks[m] for m in models]), active).reshape(len(models), -1) * scale_mean[i]
                    count = rp[t, active].sum()
                    for j, m in enumerate(models):
                        x0 = arr[j]
                        cc = masks[m][:, active].sum(1)
                        daily.append([yr, ds[t], mode, m, 'val' if t < start else 'test',
                            truth, x0, crps(x0, truth), count, crps(cc, count), -np.log(P[m][i]).mean()])
            for mode in ['fixed', 'active90', 'active180']:
                v = [x[5] for x in daily if x[2] == mode and x[3] == 'dynamic' and (x[4] == 'val')]
                threshold = np.quantile(v, 0.9)
                for row in daily:
                    if row[2] != mode:
                        continue
                    yr0, date, mode0, m, split, truth, x, cr, cnt, cc, pair = row
                    prob = (x > threshold).mean()
                    lo, hi = np.quantile(x, [0.05, 0.95])
                    allrows.append([yr0, date, mode0, m, split, truth, threshold, cr, prob,
                        (prob - (truth > threshold)) ** 2, lo <= truth <= hi, cc, pair])
            for row in daily:
                yr0, date, mode0, m, split, truth, x, cr, cnt, cc, pair = row
                if mode0 == 'fixed':
                    ensembles.append((yr0, date, m, split, truth, x))
            print('completed', yr, flush=True)
        df = pd.DataFrame(allrows,
            columns=['fold', 'date', 'eligibility', 'model', 'split', 'risk_truth', 'threshold', 'CRPS',
            'tail_probability', 'tail_Brier', 'cover90', 'count_CRPS', 'pair_NLL'])
        df.to_csv(OUT / f'reporting_daily{yr}.csv.gz', index=False)
        test = df[df.split == 'test'].copy()
        test['tail_observed'] = test.risk_truth > test.threshold
        test.groupby(['fold', 'eligibility', 'model'])[['CRPS', 'tail_Brier', 'cover90', 'count_CRPS',
            'pair_NLL', 'tail_probability',
            'tail_observed']].mean().reset_index().to_csv(OUT / f'reporting_scores{yr}.csv', index=False)
        np.savez_compressed(OUT / f'risk_ensembles{yr}.npz', fold=[x[0] for x in ensembles],
            date=[x[1] for x in ensembles], model=[x[2] for x in ensembles], split=[x[3] for x in ensembles],
            truth=[x[4] for x in ensembles], samples=np.stack([x[5] for x in ensembles]))
    main()


def summarize_loss():
    """Table 3. Pool scores, resample time blocks, and assess calibration."""
    """Pooled paired block inference, calibration, and QMC sensitivity for completion results."""
    from pathlib import Path
    import numpy as np, pandas as pd
    O = ROOT / 'results'
    rng = np.random.default_rng(20261216)

    def boot_arrays(diffs, counts, block=30, B=2000):
        sums = np.zeros(B)
        ns = np.zeros(B)
        num = den = 0.0
        for d, n in zip(diffs, counts):
            N = len(d)
            ix = ((rng.integers(N, size=(B, int(np.ceil(N / block)), 1)) + np.arange(block)) % N).reshape(B, -1)[:, :N]
            sums += d[ix].sum(1)
            ns += n[ix].sum(1)
            num += d.sum()
            den += n.sum()
        return (num / den, *np.quantile(sums[ns > 0] / ns[ns > 0], [0.025, 0.975]))

    def weights_score(x, y, u, w):
        c = np.cumsum(w, axis=1)
        prev = c - w
        cr = (w * abs(x - y[:, None])).sum(1) - (w * x * (2 * prev + w - 1)).sum(1)
        q = lambda p: x[np.arange(len(x)), np.minimum((c < p).sum(1), x.shape[1] - 1)]
        p = (w * (x > u)).sum(1)
        return (cr, p, (p - (y > u)) ** 2, (q(0.05) <= y) & (y <= q(0.95)))
    fs = [np.load(O / f'risk_ensembles{yr}.npz') for yr in [1401, 1402, 1403]]
    np.savez_compressed(O / 'risk_ensembles.npz', **{k: np.concatenate([f[k] for f in fs]) for k in fs[0].files})
    pd.concat([pd.read_csv(O / f'reporting_daily{yr}.csv.gz') for yr in [1401, 1402,
        1403]]).to_csv(O / 'reporting_daily.csv.gz', index=False)
    for yr in [1401, 1402, 1403]:
        a = np.load(O / f'inputs{yr}.npz')
        for k, g in [('geo', 'geographic'), ('gx', 'process'), ('gr', 'reporting')]:
            pd.DataFrame(a[k].astype(int), index=a['names'], columns=a['names']).to_csv(O / f'{g}_{yr}.csv')
    r = pd.read_csv(O / 'reporting_daily.csv.gz')
    r = r[r.split == 'test'].copy()
    r['tail_observed'] = r.risk_truth > r.threshold
    metrics = ['CRPS', 'tail_Brier', 'cover90', 'count_CRPS', 'pair_NLL', 'tail_probability', 'tail_observed']
    r.groupby(['eligibility', 'model'])[metrics].mean().reset_index().to_csv(O / 'risk_pooled.csv', index=False)
    rows = []
    for mode, d in r.groupby('eligibility'):
        for metric in ['CRPS', 'tail_Brier']:
            for ref in ['independent', 'shared', 'distinct', 'dense', 'static']:
                ds = []
                ns = []
                for yr, dd in d.groupby('fold'):
                    v = dd.pivot(index='date', columns='model', values=metric)
                    ds.append((v[ref] - v.dynamic).to_numpy())
                    ns.append(np.ones(len(v)))
                for l in [14, 30, 60]:
                    rows.append([mode, metric, ref, l, *boot_arrays(ds, ns, l)])
    pd.DataFrame(rows, columns=['eligibility', 'metric', 'reference', 'block', 'gain_dynamic', 'lo',
        'hi']).to_csv(O / 'risk_bootstrap.csv', index=False)
    e = np.load(O / 'risk_ensembles.npz')
    cal = []
    qmcrows = []
    for yr in np.unique(e['fold']):
        for m in np.unique(e['model']):
            va = (e['fold'] == yr) & (e['model'] == m) & (e['split'] == 'val')
            te = (e['fold'] == yr) & (e['model'] == m) & (e['split'] == 'test')
            xv = e['samples'][va]
            yv = e['truth'][va]
            xt = e['samples'][te]
            yt = e['truth'][te]
            threshold = np.quantile(yv, 0.9)
            N = xt.shape[1]
            assert N == 512
            pit = ((xv < yv[:, None]).sum(1) + rng.random(len(yv)) * (xv == yv[:, None]).sum(1)) / N
            pit = np.clip(pit, 1e-10, 1 - 1e-10)
            ps = np.sort(pit)
            u, ix, ct = np.unique(ps, return_index=True, return_counts=True)
            pp = (ix + ct / 2) / len(ps)
            knots = np.r_[0, u, 1]
            cdf = np.r_[0, pp, 1]
            wc = np.diff(np.interp(np.arange(N + 1) / N, knots, cdf))
            wc = np.maximum(wc, 0)
            wc /= wc.sum()
            x = np.sort(xt, axis=1)
            for label, wt in [('raw', np.full(N, 1 / N)), ('PIT_calibrated', wc)]:
                cr, p, br, cv = weights_score(x, yt, threshold, np.broadcast_to(wt, x.shape))
                cal.extend(zip([yr] * len(yt), e['date'][te], [m] * len(yt), [label] * len(yt), cr,
                    p, br, cv, yt > threshold))
            for nn in [128, 256, 512]:
                x = np.sort(xt[:, :nn], axis=1)
                cr, p, br, cv = weights_score(x, yt, threshold, np.full(x.shape, 1 / nn))
                qmcrows.append([yr, m, nn, cr.mean(), br.mean(), cv.mean()])
    c = pd.DataFrame(cal, columns=['year', 'date', 'model', 'version', 'CRPS', 'tail_probability', 'tail_Brier',
        'cover90', 'tail_observed'])
    c.to_csv(O / 'risk_calibration_cases.csv.gz', index=False)
    c.groupby(['year', 'model', 'version'])[['CRPS', 'tail_probability', 'tail_Brier', 'cover90',
        'tail_observed']].mean().reset_index().to_csv(O / 'risk_calibration_scores.csv', index=False)
    c.groupby(['model', 'version'])[['CRPS', 'tail_probability', 'tail_Brier', 'cover90',
        'tail_observed']].mean().reset_index().to_csv(O / 'risk_calibration_pooled.csv', index=False)
    pd.DataFrame(qmcrows, columns=['year', 'model', 'samples', 'CRPS', 'tail_Brier',
        'cover90']).to_csv(O / 'qmc_sensitivity.csv', index=False)
    src = out = O
    e = np.load(src / 'risk_ensembles.npz')
    ix = e['split'] == 'test'
    d = pd.DataFrame({k: e[k][ix] for k in ['fold', 'date', 'model', 'truth']})
    x = np.sort(e['samples'][ix], axis=1)
    N = x.shape[1]
    assert N == 512
    d['mean'] = x.mean(axis=1)
    d['sd'] = x.std(axis=1)
    d['q05'] = x[:, 25]
    d['q95'] = x[:, 486]
    d['width'] = d.q95 - d.q05
    d['pitlo'] = (x < d.truth.to_numpy()[:, None]).mean(1)
    d['pithi'] = (x <= d.truth.to_numpy()[:, None]).mean(1)
    d['cover'] = (d.q05 <= d.truth) & (d.truth <= d.q95)
    r = pd.read_csv(src / 'reporting_daily.csv.gz')
    r = r.query("split=='test' and eligibility=='fixed'").copy()
    d = d.merge(r[['fold', 'date', 'model', 'threshold', 'tail_probability', 'CRPS', 'tail_Brier', 'pair_NLL',
        'count_CRPS']], on=['fold', 'date', 'model'], validate='one_to_one')
    d['event'] = d.truth > d.threshold
    d.to_csv(out / 'fixed_days.csv.gz', index=False)
    keys = ['mean', 'sd', 'q05', 'q95', 'width', 'cover', 'truth', 'threshold', 'event', 'tail_probability',
        'CRPS', 'tail_Brier', 'pair_NLL', 'count_CRPS']
    a = d.groupby(['fold', 'model'])[keys].mean()
    a.to_csv(out / 'annual.csv')
    b = d.groupby('model')[keys].mean()
    b.to_csv(out / 'pooled.csv')
    cal = pd.read_csv(src / 'risk_calibration_pooled.csv')
    raw = cal.query('version=="raw"').set_index('model').loc[b.index]
    assert np.allclose(b.cover, raw.cover90) and np.allclose(b.CRPS, raw.CRPS)
    print(b.round(6).to_string())
    print(a.loc[(slice(None), ['independent', 'dynamic', 'static']), :].round(5).to_string())
    print('per-day shift, dynamic minus independent, fixed network')
    for m in ['mean', 'sd', 'width', 'tail_probability', 'q95']:
        v = d.pivot(index=['fold', 'date'], columns='model', values=m)
        delta = v.dynamic - v.independent
        print(m, 'signed', delta.mean(), 'abs', abs(delta).mean(), 'quantiles',
            np.quantile(delta, [0.05, 0.5, 0.95]), 'maxabs', abs(delta).max())


def backup_information():
    """Compute directional variance contributions when a target is missing."""
    from scipy.stats import spearmanr
    O = OUT
    raw, dates, years = load()
    rows = []
    counts = []
    stability = []
    for yr in (1401, 1402, 1403):
        end = np.flatnonzero(years == yr)[-1] + 1
        ds = dates[:end]
        names, xx, y, r, mu, scale, z, tr, va, te, geo = data_fold(raw, ds, years[:end], yr)
        n = len(names)
        nt = tr.sum()
        nv = va.sum()
        origins = np.arange(nt + nv, end)
        fit = np.load(OUT / f'finite_{yr}.npz')
        cfg = fit['cfg']
        k0 = list(map(tuple, cfg)).index(('dense', '1.05', '0.05'))
        val = pd.read_csv(OUT / 'choices.csv')
        val = val[val.year == yr]
        kv = int(np.argmin(val.validation_CRPS))
        roll = pd.DataFrame(r[:, :n].astype(int)).rolling(365, min_periods=365).sum().to_numpy()
        gap = ~r[origins, :n] & (roll[origins - 1] >= 90)
        den = gap.sum(0)
        available = gap.T.astype(float) @ r[origins].astype(float)
        scores = {}
        sm = np.load(OUT / f'scale{yr}.npz')['draws'].mean()
        for model, k in [('HMC', k0), ('validation_CRPS', kv)]:
            name, ar, noise = cfg[k]
            bt = np.clip(fit['b'] * float(ar), -0.985, 0.985)
            noise = float(noise)
            qt = fit['templates'][list(fit['template_names']).index(name)]
            _, _, _, _, _, _, _, pf = kf(z, bt, qt, noise, full=True)
            out = np.zeros((n, 2 * n))
            for i, t in enumerate(origins):
                missing = np.flatnonzero(gap[i])
                A = np.flatnonzero(r[t])
                if len(missing) == 0 or len(A) == 0:
                    continue
                P = sym(pf[t - 1] * bt[:, None] * bt[None, :] + qt)
                J = np.linalg.inv(P[np.ix_(A, A)] + noise * np.eye(len(A)))
                H = bt[missing, None] * P[np.ix_(missing, A)] @ J
                sm = sm if model == 'HMC' else 1.0
                out[np.ix_(missing, A)] += H ** 2 / np.diag(J)[None, :] * scale[missing, None] ** 2 * sm
            scores[model] = np.divide(out, den[:, None], out=np.zeros_like(out), where=den[:, None] > 0)
            for i in np.flatnonzero(den):
                for j in range(2 * n):
                    if i == j:
                        continue
                    rows.append([yr, model, names[i], names[j % n], 'PM2.5' if j < n else 'NO2',
                        den[i], available[i, j], out[i, j], scores[model][i, j]])
        for i in np.flatnonzero(den):
            ids = np.array([j for j in range(2 * n) if j != i and available[i, j] > 0])
            a = scores['HMC'][i, ids]
            b = scores['validation_CRPS'][i, ids]
            if len(ids) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
                continue
            stability.append([yr, names[i], den[i], len(ids), spearmanr(a, b).statistic,
                int(ids[np.argmax(a)] == ids[np.argmax(b)]),
                len(set(ids[np.argsort(-a)[:3]]) & set(ids[np.argsort(-b)[:3]]))])
        counts.append([yr, int(den.sum()), int((gap & r[origins, n:]).sum()), int((den > 0).sum())])
        print('completed', yr, counts[-1], flush=True)
    pd.DataFrame(rows, columns=['year', 'model', 'target', 'source', 'pollutant', 'gap_days', 'available_days',
        'sum_gain', 'effective_score']).to_csv(O / 'backup_scores.csv', index=False)
    pd.DataFrame(stability,
        columns=['year', 'target', 'gap_days', 'candidate_sources', 'spearman', 'top1_agreement',
        'top3_overlap']).to_csv(O / 'backup_stability.csv', index=False)
    pd.DataFrame(counts, columns=['year', 'eligible_gap_days', 'local_NO2_available',
        'targets']).to_csv(O / 'backup_counts.csv', index=False)


def noise_sensitivity():
    """Vary the relative measurement variance at the reference scale."""
    raw, dates, years = load()
    yr = 1402
    end = np.flatnonzero(years == yr)[-1] + 1
    ds = dates[:end]
    names, xx, y, r, mu, scale, z, tr, va, te, geo = data_fold(raw, ds, years[:end], yr)
    f = np.load(OUT / f'fold_{yr}.npz')
    b = np.clip(f['b'] * 1.05, -0.985, 0.985)
    q = f['q']
    sm = np.load(OUT / f'scale{yr}.npz')['draws'].mean()
    n = len(names)
    rows = []
    for noise in [0.02, 0.05, 0.15]:
        pf = kf(z, b, q, noise, full=True)[-1]
        for t in np.flatnonzero(te)[::14]:
            P = pf[t - 1] * b[:, None] * b[None, :] + q
            rows.append([ds[t], noise, sm * risk(P, b, scale, noise, r[t, :n], np.ones(n, bool))[0]])
    x = pd.DataFrame(rows, columns=['date', 'psi', 'loss'])
    x.to_csv(OUT / 'sensitivity.csv', index=False)
    print(x.groupby('psi').loss.agg(['mean', 'size']))


def prepare_forecasts():
    """Construct the regression designs, benchmarks, and controlled withdrawals."""
    from scipy.optimize import minimize
    penalty = 0.05

    def solve(X, Z, E):
        """CRPS plus ridge with nonnegative scale coefficients and a positive floor."""
        p = X.shape[1]
        anchor = np.zeros(p + Z.shape[1])
        anchor[p] = 0.9

        def objective(t):
            m = X @ t[:p]
            s = 0.1 * Z[:, 0] + Z @ t[p:]
            e = (E - m) / s
            a = 2 * ndtr(e) - 1
            b = np.sqrt(2 / np.pi) * np.exp(-0.5 * e ** 2) - 1 / np.sqrt(np.pi)
            reg = t - anchor
            val = np.mean(s * (e * a + b)) + 0.5 * penalty * (reg @ reg)
            grad = np.r_[-X.T @ a, Z.T @ b] / len(E) + penalty * reg
            return (val, grad)
        opt = minimize(objective, anchor, method='L-BFGS-B', jac=True,
            bounds=[(None, None)] * p + [(0, None)] * Z.shape[1],
            options={'ftol': 1e-14, 'gtol': 1e-09, 'maxiter': 500})
        assert opt.success and opt.fun <= objective(anchor)[0] + 1e-10
        kkt = np.max(abs(opt.x - np.maximum(np.r_[np.full(p, -np.inf), np.zeros(Z.shape[1])], opt.x - opt.jac)))
        assert kkt < 1e-06
        return (opt.x, objective(anchor)[0], opt.fun, kkt)
    raw, dates, years = load()
    rows = []
    for yr in (1401, 1402, 1403):
        end = np.flatnonzero(years == yr)[-1] + 1
        ds = dates[:end]
        names, xx, y, r, mu, scale, z, tr, va, te, geo = data_fold(raw, ds, years[:end], yr)
        oth = raw[~raw.Stations.isin(names) & (raw['تاریخ'].str[:4] == str(yr))][['تاریخ', 'Stations', 'PM2.5']].dropna()
        oth.to_csv(OUT / f'unseen{yr}.csv', index=False)
        nt = tr.sum()
        nv = va.sum()
        start = nt + nv
        n = len(names)
        fit = np.load(OUT / f'finite_{yr}.npz')
        ref = pd.read_csv(OUT / 'choices.csv').query('year==@yr')
        choice = fit['cfg'][np.argmin(ref.validation_CRPS.values)]
        Q = fit['templates'][0]
        b = np.clip(1.05 * fit['b'], -0.985, 0.985)
        graphs = np.load(OUT / f'inputs{yr}.npz')
        assert list(graphs['names']) == names

        def norm(A):
            return A / np.maximum(A.sum(1, keepdims=True), 1)
        gx = norm(graphs['gx'])
        gr = norm(graphs['gr'])
        rp = r[:, :n]
        past = pd.DataFrame(rp.astype(int)).rolling(365, min_periods=365).sum().to_numpy()
        C = np.nan_to_num(np.corrcoef(rp[tr].T))
        rng = np.random.default_rng(20261215 + yr)
        selected = np.zeros((end, n), bool)
        for t in range(start, end, 7):
            eligible = np.flatnonzero(past[t - 1] >= 90)
            if len(eligible) < 5:
                continue
            anchor = rng.choice(eligible)
            others = eligible[eligible != anchor]
            ids = np.r_[anchor, others[np.argsort(-C[anchor, others])[:4]]]
            selected[t:min(t + 7, end), ids] = True
        theta = {}
        for mode, h in [('natural', 1), ('natural', 3), ('natural', 7), ('both_masked', 1)]:
            zz = z.copy()
            if mode == 'both_masked':
                zz[np.c_[selected, selected]] = np.nan
            o = np.arange(nt - 1, end - h)
            f = features(zz, b, Q, 0.05, mu, scale, o, h, gx, gr)
            X, Z = design(*f, 'graph')
            Y = y[o + h, :n]
            np.savez_compressed(OUT / f'input{yr}_{mode}{h}', m=f[0], s=f[1], X=X, Y=Y, names=names,
                origin=ds[o], date=ds[o + h], tune=o + h < start, test=o >= start - 1, sel=selected[o + h])
            tune = (o + h < start)[:, None] & np.isfinite(Y)
            if mode == 'natural':
                theta[h] = solve(X[tune], Z[tune], (Y[tune] - f[0][tune]) / 30)[0]
            test = (o >= start - 1)[:, None] & np.isfinite(Y)
            if mode == 'both_masked':
                test &= selected[o + h]
            u, j = np.where(test)
            ti = o[u] + h
            t = theta[h]
            g = (f[0] + 30 * (X @ t[:13]), 0.1 * f[1] + 30 * (Z @ t[13:]))
            for mdl, (m, s) in [('graph', g),
                ('validation_CRPS', features(zz, np.clip(float(choice[1]) * fit['b'], -0.985, 0.985),
                fit['templates'][list(fit['template_names']).index(choice[0])], float(choice[2]), mu, scale, o, h, gx,
                gr)[:2]), ('dense', features(zz, fit['b'], Q, 0.05, mu, scale, o, h, gx, gr)[:2])]:
                A = m[test]
                B = s[test]
                v = Y[test]
                cr, cv = score_gauss(v, A, B ** 2)[2:4]
                rows.append(pd.DataFrame(dict(year=yr, scenario=mode, horizon=h, date=ds[ti],
                    station=np.array(names)[j], slot=(ti - start) % 7 + 1, model=mdl, CRPS=cr, SE=(A - v) ** 2,
                    cover90=cv)))
    g = pd.concat(rows)
    late = g[(g.scenario == 'both_masked') & (g.slot >= 4)].copy()
    late['scenario'] = 'both_masked_late'
    pd.concat([g, late]).to_csv(OUT / 'competitors.csv.gz', index=False)


def forecast_subindex():
    """Tables 4 and 5. Fit HMC regressions and score measured targets."""
    from pathlib import Path
    import numpy as np, pandas as pd
    from scipy.special import stdtr, stdtrit, betaln, gammaln
    r = ROOT / 'results'
    from scipy.special import ndtr, ndtri

    def posterior(f, p, yr, h, mode):
        m, s, y = (f['m'], f['s'], f['Y'])
        X = f['X'][:, :, :p] * 30 / s[:, :, None]
        ok = f['tune'][:, None] & np.isfinite(y)
        D = X[ok]
        v = ((y - m) / s)[ok]
        L = 25 * np.eye(p) + D.T @ D
        b = np.linalg.solve(L, D.T @ v)
        a = 3 + len(v) / 2
        c = 2 + 0.5 * ((v - D @ b) @ (v - D @ b) + 25 * b @ b)
        R = np.linalg.inv(np.linalg.cholesky(L))

        def tr(w):
            l = w[:, -1] / np.sqrt(a)
            return np.c_[b + w[:, :p] @ R * np.sqrt(c / a) * np.exp(-0.5 * l[:, None]), c / a * np.exp(-l)]

        def U(w):
            t = w[:, -1] / np.sqrt(a)
            return 0.5 * (w[:, :p] ** 2).sum(1) + a * (np.expm1(t) - t)

        def grad(w):
            g = w.copy()
            g[:, -1] = np.sqrt(a) * np.expm1(w[:, -1] / np.sqrt(a))
            return g
        tag = f'reg{yr}_{h}_{p}'
        if mode == 'natural':
            draw = hmc(U, grad, tr, p + 1, yr * 1000 + h * 100 + p, tag)
        else:
            draw = np.load(r / (tag + '.npz'))['draws'].reshape(-1, p + 1)
        B = draw[:, :-1]
        V = draw[:, -1]
        M = m + s * (X @ B.mean(0))
        S = s * np.sqrt(V.mean() + np.einsum('ijk,kl,ijl->ij', X, np.cov(B.T, bias=True), X))
        keep = f['test'][:, None] & (f['sel'] if mode != 'natural' else np.ones_like(y, bool))
        cr, prob, pit = [np.full_like(m, np.nan) for _ in range(3)]
        i, j = np.where(keep)

        def fun(e, sd):
            z = e / sd
            return e * (2 * ndtr(z) - 1) + sd * np.sqrt(2 / np.pi) * np.exp(-0.5 * z * z)
        for lo in range(0, len(i), 96):
            u = (i[lo:lo + 96], j[lo:lo + 96])
            cent = m[u][:, None] + s[u][:, None] * (X[u] @ B.T)
            sd = s[u][:, None] * np.sqrt(V)
            err = y[u][:, None] - cent
            pit[u] = ndtr(err / sd).mean(1)
            prob[u] = ndtr((cent - 100) / sd).mean(1)
            diff = cent[:, :4000] - cent[:, 4000:]
            d = s[u][:, None] * np.sqrt(V[:4000] + V[4000:])
            cr[u] = fun(err, sd).mean(1) - 0.5 * fun(diff, d).mean(1)
        return (M, S, cr, prob, pit)

    def run():
        rows = []
        for yr in [1401, 1402, 1403]:
            for mode, h in [('natural', 1), ('natural', 3), ('natural', 7), ('both_masked', 1)]:
                f = dict(np.load(r / f'input{yr}_{mode}{h}.npz'))
                test = f['test']
                names = f['names']
                n = len(names)
                assert max(f['date'][f['tune']]) <= min(f['origin'][test])
                mask = f['sel'][test] if mode != 'natural' else np.ones_like(f['sel'][test])
                y = f['Y'][test]
                for p in (9, 13):
                    M, S, cr, prob, pit = [u[test] for u in posterior(f, p, yr, h, mode)]
                    e = (y - M) / S
                    lim = ndtri(0.95)
                    q = np.full(len(y), lim)
                    if mode == 'natural':
                        for i in range(h, len(y)):
                            j = i - h
                            assert f['date'][test][j] == f['origin'][test][i]
                            q[i] = max(0, q[i - 1] + 0.2 * ((abs(e[j]) > q[j]).sum() - 0.1 * np.isfinite(e[j]).sum()) / n)
                    ii, jj = np.where(mask)
                    d = pd.DataFrame(dict(year=yr, mode=mode, h=h, model=p,
                        origin=f['origin'][test][ii], date=f['date'][test][ii], station=names[jj],
                        slot=(ii + h - 1) % 7 + 1, y=y[mask], mean=M[mask], scale=S[mask], pit=pit[mask],
                        prob=prob[mask], crps=cr[mask], raw_width=2 * lim * S[mask], width=2 * q[ii] * S[mask],
                        q=q[ii]))
                    rows.append(d)
        allp = pd.concat(rows, ignore_index=True)
        allp.to_csv(r / 'station.csv.gz', index=False)
        d = allp.dropna().copy()
        d['err'] = abs(d.y - d['mean'])
        d['sq'] = d.err ** 2
        for key in ['', 'raw_']:
            w = d[key + 'width']
            d[key + 'cov'] = 100 * (2 * d.err <= w)
            d[key + 'IS'] = w + 20 * np.maximum(0, d.err - w / 2)
        d['raw_cov'] = 100 * d.pit.between(0.05, 0.95)
        d['bs'] = (d.prob - (d.y > 100)) ** 2
        old = pd.read_csv(r / 'competitors.csv.gz')
        old = old[old.model.isin(['graph', 'validation_CRPS'])].pivot(index=['year', 'scenario', 'horizon',
            'date', 'station'], columns='model',
            values='CRPS').reset_index().rename(columns={'scenario': 'mode', 'horizon': 'h'})
        d = pd.concat([d, d[(d['mode'] == 'both_masked') & (d.slot >= 4)].assign(mode='both_masked_late')])
        k = len(d)
        d = d.merge(old, validate='many_to_one')
        assert len(d) == k
        for group in [[], ['year']]:
            g = d.groupby(group + ['mode', 'h', 'model']).agg(n=('y', 'size'),
                **{x: (x, 'mean') for x in ['crps', 'validation_CRPS', 'graph', 'sq', 'err', 'bs', 'raw_cov', 'cov',
                'raw_width', 'width', 'raw_IS', 'IS']})
            g['rmse'] = np.sqrt(g.pop('sq'))
            g.to_csv(r / ('byyear.csv' if group else 'scores.csv'))
            if not group:
                print(g.round(4).to_string())
        rng = np.random.default_rng(815)
        res = []
        for (mode, h), v in d.groupby(['mode', 'h']):
            x = v.pivot(index=['year', 'date', 'station'], columns='model', values='crps')
            x = x.join(v[v.model == 13].set_index(['year', 'date', 'station'])[['validation_CRPS', 'graph']])
            for L in [14, 30, 60]:
                sums = 0
                den = 0
                for yr, b in x.groupby(level=0):
                    dates = np.unique(allp[(allp.year == yr) & (allp.h == h)].date)
                    ix = ((rng.integers(len(dates),
                        size=(2000, int(np.ceil(len(dates) / L)), 1)) + np.arange(L)) % len(dates)).reshape(2000, -1)[:,
                        :len(dates)]
                    u = b.groupby(level=1)
                    sums += u.sum().reindex(dates, fill_value=0).values[ix].sum(1)
                    den += u.size().reindex(dates, fill_value=0).values[ix].sum(1)
                z = pd.DataFrame(sums / den[:, None], columns=x.columns)
                for ref in [9, 'graph', 'validation_CRPS']:
                    res.append([mode, h, L, ref, (x[ref] - x[13]).mean(), *np.quantile(z[ref] - z[13], [0.025, 0.975])])
        pd.DataFrame(res, columns=['mode', 'h', 'block', 'ref', 'gain', 'lo', 'hi']).to_csv(r / 'paired.csv', index=False)
    run()


def archive_forecasts():
    """Check temporal ordering and issue forecasts at the end of the record."""
    from scipy.special import ndtri
    from hashlib import sha256
    r = OUT

    def rowgraph(yr, names, g):
        a = pd.read_csv(r / f'{g}_{yr}.csv', index_col=0).loc[names, names].to_numpy(dtype=float)
        return a / np.maximum(a.sum(1, keepdims=True), 1)
    raw, dates, years = load()
    yr = 1403

    def issue(extra=None, check=False):
        hist = raw.copy()
        ds = list(dates)
        if extra:
            x = pd.read_csv(extra)
            assert {'Stations', 'تاریخ', 'PM2.5', 'NO2'} <= set(x)
            assert not x.duplicated(['Stations', 'تاریخ']).any()
            x = x[x.Stations != 'Shahrdari-2']
            assert x['تاریخ'].min() > ds[-1]
            assert x.groupby('تاریخ').size().eq(37).all() and set(x.Stations) == set(hist.Stations)
            ds += sorted(x['تاریخ'].unique())
            hist = pd.concat([hist, x], ignore_index=True)
        if check:
            ds = ds[:-7]
            hist = hist[hist['تاریخ'] <= ds[-1]]

        def day(i):
            if i < 0:
                return dates[i]
            if i == 0:
                return '1403/12/30'
            assert i <= 365, 'Extend calendar beyond 1404 before use.'
            i -= 1
            m, j = divmod(i, 31) if i < 186 else divmod(i - 186, 30)
            return f'1404/{m + (1 if i < 186 else 7):02d}/{j + 1:02d}'
        d = len(ds) - len(dates)
        if d > 0:
            assert list(ds[len(dates):]) == [day(i) for i in range(d)]
        o = len(ds) - 1
        ds = np.array(ds + [day(i) for i in range(d, d + 7)])
        names, xx, y, R, mu, scale, z, tr, va, te, geo = data_fold(hist, ds, np.array([int(t[:4]) for t in ds]), yr)
        n = len(names)
        st = sum(tr) + sum(va)
        fit = np.load(r / 'finite_1403.npz')
        Q = fit['templates'][list(fit['template_names']).index('dense')]
        b = np.clip(1.05 * fit['b'], -0.985, 0.985)
        gx = rowgraph(yr, names, 'process')
        gr = rowgraph(yr, names, 'reporting')
        rows = []
        for h in (1, 3, 7):
            orig = np.arange(st - 1, o + 1)
            f = features(z[:o + 1], b, Q, 0.05, mu, scale, orig, h, gx, gr)
            X = design(*f, 'graph')[0] * 30 / f[1][:, :, None]
            dr = np.load(r / f'reg1403_{h}_13.npz')['draws'].reshape(-1, 14)
            B = dr[:, :13]
            V = dr[:, 13]
            M = f[0] + f[1] * (X @ B.mean(0))
            S = f[1] * np.sqrt(V.mean() + np.einsum('ijk,kl,ijl->ij', X, np.cov(B.T, bias=True), X))
            q = np.full(len(orig), ndtri(0.955))
            for i in range(h, len(orig)):
                j = i - h
                e = abs(y[orig[i], :n] - M[j]) / S[j]
                q[i] = max(0, q[i - 1] + 0.2 * ((e > q[j]).sum() - 0.09 * np.isfinite(e).sum()) / n)
            m = M[-1]
            s = S[-1]
            rows.append(pd.DataFrame(dict(origin=ds[o], date=ds[o + h], h=h, station=names, mean=m,
                scale=s, lower=m - q[-1] * s, upper=m + q[-1] * s,
                p100=ndtr((f[0][-1, :, None] + f[1][-1, :, None] * (X[-1] @ B.T) - 100) / (f[1][-1, :,
                None] * np.sqrt(V))).mean(1))))
        return pd.concat(rows, ignore_index=True)
    t = issue(check=True)
    a = pd.read_csv(r / 'station.csv.gz').query("model==13 and year==1403 and mode=='natural'")
    u = t.merge(a, on=['origin', 'date', 'h', 'station'])
    assert len(u) == 87 and np.allclose(u.mean_x, u.mean_y) and np.allclose(u.scale_x, u.scale_y)
    fb = pd.read_csv(r / 'feedback.csv').query('year==1403 and target==0.91 and step==0.2')
    u = u.merge(fb[['h', 'date', 'q']].rename(columns={'q': 'buffer'}), on=['h', 'date'])
    assert np.allclose(u.upper, u.mean_x + u.scale_x * u.buffer)
    print('87 prefix checks passed')
    g = issue(None)
    path = r / ('issue_' + g.origin.iloc[0].replace('/', '') + '.csv')
    data = g.to_csv(index=False).encode()
    if path.exists():
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
    print(path.name, sha256(data).hexdigest())


def diagnostic_checks():
    """Verify chain summaries, gate weights, forecast dates, and calibration."""
    from pathlib import Path
    import numpy as np, pandas as pd
    r = ROOT / 'results'
    a = pd.concat([pd.read_csv(x) for k in ['gate', 'scale',
        'reg'] for x in sorted(r.glob(k + '*.csv')) if x.stem[0:3] in ['gat', 'sca', 'reg']])
    assert len(a) == 3 * 3 + 3 + 9 * (14 + 10)
    a.to_csv(r / 'chain_checks.csv', index=False)
    print(a.groupby(a.model.str[:3])[['rhat', 'bulk', 'tail', 'accept', 'delta']].agg({'rhat': 'max',
        'bulk': 'min', 'tail': 'min', 'accept': ['min', 'max'], 'delta': 'max'}))
    if (r / 'ring_diag.csv').exists():
        print('ring', pd.read_csv(r / 'ring_diag.csv').agg({'rhat': 'max', 'bulk': 'min', 'tail': 'min'}))
    for year in [1401, 1402, 1403]:
        a = np.load(r / f'inputs{year}.npz')
        g = a['g']
        d = np.load(r / f'gate{year}.npz')['draws']
        from scipy.special import expit
        assert np.allclose(g, expit(a['X'] @ d.reshape(-1, 3).T).mean(1))
        print('gate', year, np.quantile(d.reshape(-1, 3), [0.025, 0.975], axis=0))
        for h in (1, 3, 7):
            f = np.load(r / f'input{year}_natural{h}.npz')
            assert max(f['date'][f['tune']]) <= min(f['origin'][f['test']])
            for p in (9, 13):
                dr = np.load(r / f'reg{year}_{h}_{p}.npz')['draws']
                assert (dr[:, :, -1] > 0).all()
    s = pd.read_csv(r / 'station.csv.gz')
    assert (s.date > s.origin).all() and (s.scale > 0).all()
    s = s[(s.model == 13) & (s['mode'] == 'natural')].dropna()
    fb = pd.read_csv(r / 'feedback.csv').query('target==.91 and step==.2')
    d = s.merge(fb[['date', 'h', 'q']].rename(columns={'q': 'buffer'}), on=['date', 'h'], validate='many_to_one')
    d['hit'] = abs(d.y - d['mean']) <= d.scale * d.buffer
    print(d.groupby(['year', 'h']).hit.mean())
    print(d.groupby('h').agg({'hit': 'mean', 'crps': 'mean', 'y': 'size'}))
    print('winter', d[d.date.eq('1403/10/01') & d.h.eq(1)].eval('mean-y', engine='python').mean())


def draw_figures():
    """Generate manuscript Figures 1 to 4 and the backup heat map (Figure 6)."""
    """Generate vector publication figures from audited scores and training summaries."""
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcdefaults()
    import matplotlib.pyplot as plt
    import matplotlib.colors as mc
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import numpy as np, pandas as pd
    root = ROOT
    src = checks = root / 'results'
    out = root / 'figures'
    out.mkdir(exist_ok=True)
    ink = '#142f49'
    teal = '#00756e'
    blue = '#285a91'
    orange = '#ae5111'
    light = '#e1e9ed'
    mid = '#547184'
    slate = '#3c576a'
    plt.rcParams.update({'font.size': 9.2, 'axes.titlesize': 10.2, 'axes.titleweight': 'bold',
        'axes.labelcolor': ink, 'axes.edgecolor': mid, 'axes.spines.right': False, 'axes.spines.top': False,
        'axes.linewidth': 0.6, 'text.color': ink, 'xtick.color': slate, 'ytick.color': slate, 'xtick.major.size': 2,
        'ytick.major.size': 2, 'xtick.labelsize': 8.3, 'ytick.labelsize': 8.3, 'pdf.fonttype': 42,
        'font.family': 'DejaVu Sans', 'legend.frameon': False, 'axes.titlelocation': 'left', 'axes.titlepad': 7})

    def save(fig, i):
        fig.savefig(out / f'Figure{i}.pdf', dpi=800, bbox_inches='tight', pad_inches=0.05,
            metadata={'Title': f'Tehran monitoring study | Figure {i}'})
        plt.close(fig)

    def lbl(idx):
        return [str(s).replace('Shahrdari-', 'District ').replace('parkSalamat', 'Park Salamat') for s in idx]
    coords = pd.read_csv(RAW / 'Stations38_final.csv').set_index('Stations')
    boundary = pd.read_csv(RAW / 'boundary.csv')

    def mapbase(ax, detail=False):
        ax.fill(boundary.long, boundary.lat, facecolor='#f2f5f6', edgecolor='#8199a6', lw=0.72, zorder=1)
        ax.set_aspect(1 / np.cos(np.deg2rad(35.7)))
        ax.set_xlim(51.078, 51.624)
        ax.set_ylim(35.548, 35.849)
        ax.set_xticks([51.1, 51.2, 51.3, 51.4, 51.5, 51.6])
        ax.set_yticks([35.6, 35.7, 35.8])
        ax.set_ylabel('Latitude (°N)')
        if detail:
            ax.set_xlabel('Longitude (°E)')
    rates = pd.read_csv(checks / 'eda_rates.csv', index_col=0)
    phi = pd.read_csv(checks / 'phi.csv', index_col=0)
    names = list(pd.read_csv(checks / 'process_1402.csv', index_col=0).columns)
    labels = {s: i + 1 for i, s in enumerate(names)}

    def numbers(ax, nm, sz=7):
        offsets = {'Shahrdari-10': (5, -9), 'TarbiatModares': (-10, 6), 'Tehran-uni': (8, -7),
            'Sharif': (-10, -3), 'ParkRazi': (-10, 4), 'Shahrdari-11': (9, -5), 'Alm-o-Sanat': (7, 7),
            'Golbarg': (9, -5), 'Ponak': (-6, 8), 'Shahrak-cheshme': (-9, 6), 'ParkRoz': (7, -7), 'Geofizik': (-9, 7),
            'Shahr-rey-20': (-10, -3), 'Midan-Emam': (5, 8), 'Shahid-Beheshti': (7, 6), 'Pasdaran': (7, -7),
            'SetadBohran': (8, 5), 'Shahrdari-4': (-9, 6), 'ParkShokofeh': (-2, 9), 'Pirozi': (9, -6),
            'Shahrdari-15': (7, -6)}
        for name in nm:
            u = coords.loc[name]
            ax.annotate(str(labels[name]), (u.long, u.lat), xytext=offsets.get(name, (8, 6)),
                textcoords='offset points', ha='center', va='center', color=ink, weight='medium', size=sz, zorder=4)
    fig = plt.figure(figsize=(7, 8.35))
    ax = fig.add_axes([0.09, 0.61, 0.77, 0.37])
    mapbase(ax)
    ax.set_title('(a)   Fraction of expected PM reports missing')
    p = coords.loc[rates.index]
    mark = ax.scatter(p.long, p.lat, c=rates.rate * 100, cmap='viridis_r', s=46, edgecolors=ink, lw=0.55,
        vmin=10, vmax=40, zorder=3)
    numbers(ax, p.index, 7.6)
    ax.set_xlabel('Longitude (°E)', labelpad=1.5)
    cb = fig.colorbar(mark, cax=fig.add_axes([0.89, 0.66, 0.017, 0.24]), ticks=[10, 20, 30, 40])
    cb.ax.set_title('%', fontsize=8)
    order = [s for s in names if s in rates.index]
    g = phi.loc[order, order].to_numpy()
    np.fill_diagonal(g, np.nan)
    ax = fig.add_axes([0.235, 0.055, 0.615, 0.431])
    ax.set_title('(b)   Pairwise association of reporting gaps', pad=8)
    cmap = mc.LinearSegmentedColormap.from_list('custom', ['#a44310', '#f4bd8c', '#f9f9f4', '#74b1bc', '#113967'])
    m = ax.pcolormesh(g, cmap=cmap, norm=mc.TwoSlopeNorm(vmin=-0.3, vcenter=0, vmax=0.65), edgecolor='none')
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(g)) + 0.5, [labels[s] for s in order], fontsize=7.6)
    ax.set_yticks(np.arange(len(g)) + 0.5, [f'{labels[s]:02d}   {l}' for s, l in zip(order, lbl(order))], fontsize=7.45)
    ax.tick_params(length=0)
    ax.set_xlabel('Station number')
    ax.set_facecolor('#d4dfe3')
    cb = fig.colorbar(m, cax=fig.add_axes([0.89, 0.116, 0.017, 0.31]), ticks=[-0.3, 0, 0.2, 0.4, 0.6])
    cb.ax.set_title('φ', fontsize=10)
    save(fig, 1)
    a, b, c = [pd.read_csv(checks / f'{k}_1402.csv', index_col=0).loc[names,
        names].to_numpy().astype(bool) for k in ['geographic', 'process', 'reporting']]
    xy = coords.loc[names, ['long', 'lat']].to_numpy()
    common = b & c
    fig, axs = plt.subplots(3, 1, figsize=(6.3, 9.5), gridspec_kw={'hspace': 0.31})
    for j, (ax, g, title) in enumerate(zip(axs, [a, b, c],
        ['(a)   Geographic neighbors', '(b)   PM innovation partial correlations',
        '(c)   Latent reporting correlations'])):
        mapbase(ax, j == 2)
        ax.set_title(title, pad=3, fontsize=11.4)
        if j < 2:
            ax.tick_params(labelbottom=False)
        for group, col, w, ls in [(g if not j else g & ~common, [slate, blue, teal][j], 0.82, '-'),
            (common if j else np.zeros_like(g), orange, 1.55, (0, (3, 1.2)))]:
            for u, v in zip(*np.where(np.triu(group, 1))):
                ax.plot(*xy[[u, v]].T, color=col, lw=w, ls=ls, zorder=2)
        ax.scatter(*xy.T, s=17, edgecolors='white', linewidths=0.5, color=ink, zorder=3)
        if j == 0:
            numbers(ax, ['Farmandari-rey', 'Shahr-rey-20', 'Sharif', 'Sohanak'], 8.5)
        if j > 0:
            ax.plot([51.095, 51.15], [35.585] * 2, color=orange, lw=1.55, ls=(0, (3, 1.2)))
            ax.text(51.093, 35.565, '11 shared edges', size=9, va='center', color=orange)
    save(fig, 2)
    d = pd.read_csv(checks / 'fixed_days.csv.gz')
    sub = d[d.model == 'dynamic'].sort_values(['fold', 'date'])
    fig, axs = plt.subplots(3, 1, figsize=(6.65, 7.1), sharex=True, sharey=True, gridspec_kw={'hspace': 0.35})
    for ax, (yr, g) in zip(axs, sub.groupby('fold')):
        xx = np.arange(1, len(g) + 1)
        ax.fill_between(xx, g.q05, g.q95, facecolor='#acd8d6', edgecolor='none')
        ax.plot(xx, g.truth, color=ink, lw=0.8)
        ax.axhline(g.threshold.iloc[0], color=orange, lw=1.35, ls=(0, (5, 2.5)))
        ax.set_title(f'{yr}   /   {g.event.sum()} exceedances', pad=4)
        ax.set(ylim=(0, 180), xlim=(1, 365), yticks=[0, 50, 100, 150], xticks=[1, 60, 120, 180, 240, 300, 365])
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=light, lw=0.5)
    axs[1].set_ylabel('Excess loss  (squared subindex units)')
    axs[-1].set_xlabel('Day in evaluation window')
    axs[0].legend(handles=[Line2D([0], [0], color=ink, label='Observed mask'),
        Patch(color='#acd8d6', label='Dynamic 90% interval'),
        Line2D([0], [0], color=orange, ls='--', label='Tuning threshold')], loc='lower center',
        bbox_to_anchor=(0.5, 1.17), ncol=3, fontsize=8.5, handlelength=1.6, columnspacing=1.4)
    save(fig, 3)

    def pitdev(g, u):
        l = g.pitlo.to_numpy()[:, None]
        h = g.pithi.to_numpy()[:, None]
        w = np.divide(u - l, h - l, where=h != l, out=(u >= l).astype(float))
        return np.clip(w, 0, 1).mean(0) - u
    fig = plt.figure(figsize=(7, 7.25))
    ax = fig.add_axes([0.1, 0.595, 0.84, 0.345])
    u = np.linspace(0, 1, 501)
    for model, col, ls, lab in [('independent', orange, '--', 'Independent'), ('static', blue, ':', 'Static'),
        ('dynamic', teal, '-', 'Dynamic')]:
        ax.plot(u, pitdev(d[d.model == model], u), color=col, ls=ls, label=lab, lw=1.6)
    ax.axhline(0, color=ink, lw=0.65)
    ax.set_title('(a)   Risk distribution calibration before adjustment')
    ax.set(xlim=(0, 1), xlabel='PIT level', ylabel='Empirical CDF minus level')
    ax.legend(loc='lower left', ncol=1, fontsize=8.6)
    ax.grid(axis='y', color=light)
    v = pd.read_csv(src / 'risk_bootstrap.csv').query("metric=='CRPS' and block==30")
    fig.text(0.1, 0.473, '(b)   Paired CRPS gains by eligibility rule', weight='bold', size=10.2)
    for j, (ref, lab) in enumerate([('independent', 'Independent'), ('shared', 'Shared'), ('dense', 'Dense'),
        ('static', 'Static')]):
        ax = fig.add_axes([0.22, 0.345 - j * 0.107, 0.72, 0.098])
        ax.axvline(0, color=ink, lw=0.7)
        for k, (mode, col, mar,
            title) in enumerate([('fixed', ink, 'o', 'Fixed'), ('active90', teal, 'D', '90 days'),
            ('active180', orange, 's', '180 days')]):
            row = v[(v.eligibility == mode) & (v.reference == ref)].iloc[0]
            y = 1 - k
            ax.plot([row.lo, row.hi], [y, y], lw=1.15, color=col)
            ax.plot(row.gain_dynamic, y, mar, ms=4, color=col, label=title)
        ax.set_xlim(-0.04, 0.8)
        ax.set_ylim(-1.6, 1.6)
        ax.set_yticks([0], [lab], fontsize=9)
        ax.grid(axis='x', color=light, lw=0.6)
        ax.tick_params(left=False)
        ax.spines['left'].set_visible(False)
        if j != 3:
            ax.tick_params(labelbottom=False, bottom=False)
        else:
            ax.set_xlabel('Comparator minus dynamic  (squared subindex units)')
            ax.legend(bbox_to_anchor=(0.47, -0.77), loc='upper center', ncol=3, fontsize=9)
    save(fig, 4)
    df = pd.read_csv(src / 'backup_scores.csv').query("model=='HMC' and year==1403 and pollutant=='PM2.5'")
    mat = df.pivot(index='target', columns='source', values='effective_score').reindex(index=names, columns=names).to_numpy()
    assert np.isnan(mat).sum() == 2 * 29 + 27
    fig = plt.figure(figsize=(7.1, 6.8))
    ax = fig.add_axes([0.22, 0.2, 0.73, 0.75])
    cmap = mc.LinearSegmentedColormap.from_list('bup', ['#f6f7f6', '#b1d8d6', '#448c9a', '#18385a', '#100f2b'])
    m = ax.pcolormesh(mat, cmap=cmap, norm=mc.PowerNorm(gamma=0.245, vmin=0, vmax=26), edgecolors='#ffffff', lw=0.22)
    ax.set_facecolor('#c5cbd0')
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.set_yticks(np.arange(len(names)) + 0.5, [f'{labels[s]:02d}  {l}' for s, l in zip(names, lbl(names))], fontsize=8.15)
    ax.set_xticks(np.arange(len(names)) + 0.5, np.arange(1, 30), fontsize=8)
    ax.set_xlabel('PM source number')
    ax.set_title('Target station with a PM gap   /   1403')
    cb = fig.colorbar(m, cax=fig.add_axes([0.22, 0.063, 0.73, 0.024]), orientation='horizontal',
        ticks=[0, 0.01, 0.1, 1, 5, 10, 26])
    cb.ax.set_xticklabels(['0', '0.01', '0.1', '1', '5', '10', '26'])
    cb.set_label('Mean conditional variance reduction  (squared subindex units)')
    save(fig, 6)


def spatial_analysis(draw=False):
    """Evaluate spatial transfer and interval coverage, or generate Figure 5 and the atlas."""
    from pathlib import Path
    import numpy as np, pandas as pd
    from scipy.spatial.distance import cdist, pdist
    from scipy.spatial import Delaunay
    from scipy.special import ndtri
    base = ROOT
    r = base / 'results'
    root = base

    def xy(v):
        return (np.array(v) - [51.09, 35.56]) * [111.32 * np.cos(np.deg2rad(35.7)), 111.32]
    sites = pd.read_csv(RAW / 'Stations38_final.csv').set_index('Stations')[['long', 'lat']]
    edge = xy(pd.read_csv(RAW / 'boundary.csv')[['long', 'lat']])

    def weights(x, t):
        D = cdist(t, x)
        R = np.median(pdist(x))
        C = np.exp(-cdist(x, x) / R)
        inv = np.linalg.inv(C)
        w = np.exp(-D / R) @ inv
        w += (1 - w.sum(1, keepdims=True)) * inv.sum(0) / inv.sum()
        assert np.allclose(w.sum(1), 1)
        return (w, D.min(1), Delaunay(x).find_simplex(t) >= 0)

    def records():
        return pd.read_csv(r / 'station.csv.gz').query("model==13 and mode=='natural'")

    def evaluate():
        d = records()
        rows = []
        sens = []
        for (yr, h), g in d.groupby(['year', 'h']):
            A = g.pivot(index='date', columns='station', values='mean')
            x = xy(sites.loc[A.columns])
            assert np.allclose(weights(x, x)[0], np.eye(len(x)))
            u = pd.read_csv(r / f'unseen{yr}.csv')
            u.columns = ['date', 'station', 'y']
            u = u[u.date.isin(A.index)].copy()
            assert not set(u.station) & set(A.columns)
            t = xy(sites.loc[u.station])
            W, dist, inside = weights(x, t)
            V = A.loc[u.date].values
            u['year'] = yr
            u['h'] = h
            u['pred'] = (W * V).sum(1)
            u['nearest'] = V[np.arange(len(t)), cdist(t, x).argmin(1)]
            u['avg'] = V.mean(1)
            u['km'] = dist
            u['inside'] = inside
            rows.append(u)
            for target in [0.9, 0.91]:
                for step in [0, 0.2]:
                    y = g.pivot(index='date', columns='station', values='y').values
                    S = g.pivot(index='date', columns='station', values='scale').values
                    q = np.full(len(y), ndtri((1 + target) / 2))
                    e = abs(y - A.values)
                    for i in range(h, len(y)):
                        j = i - h
                        q[i] = max(0,
                            q[i - 1] + step * ((e[j] > q[j] * S[j]).sum() - (1 - target) * np.isfinite(e[j]).sum()) / len(x))
                    if target == 0.9 and step:
                        assert np.allclose(q, g.groupby('date').q.first())
                    w = q[:, None] * S
                    for date, obs, Q, E, B in zip(A.index, y, q, e, w):
                        ok = np.isfinite(obs)
                        sens.append([yr, h, target, step, date, Q, ok.sum(), (E <= B).sum(),
                            2 * B[ok].sum(), (2 * B + 20 * np.maximum(E - B, 0))[ok].sum()])
        z = pd.concat(rows)
        z.to_csv(r / 'unseen.csv', index=False)
        for c in ['pred', 'nearest', 'avg']:
            z[c + 'sq'] = (z[c] - z.y) ** 2
            z[c + 'abs'] = abs(z[c] - z.y)
        for group in [['h'], ['h', 'year', 'station']]:
            a = z.groupby(group).agg(n=('y', 'size'), km=('km', 'mean'), inside=('inside', 'mean'),
                **{k: (k, 'mean') for k in z.columns if k.endswith(('sq', 'abs'))})
            for c in ['pred', 'nearest', 'avg']:
                a[c + 'sq'] = np.sqrt(a[c + 'sq'])
            print(a.round(3).head(11))
            a.to_csv(r / f'spatial{len(group)}.csv')
        d = pd.DataFrame(sens, columns=['year', 'h', 'target', 'step', 'date', 'q', 'n', 'hits', 'width', 'score'])
        d.to_csv(r / 'feedback.csv', index=False)
        a = d.groupby(['target', 'step', 'h'])[['n', 'hits', 'width', 'score']].sum()
        a[['hits', 'width', 'score']] = a[['hits', 'width', 'score']].div(a.n, axis=0)
        print(a)
        a.to_csv(r / 'interval.csv')
    if draw:
        import matplotlib as mpl
        mpl.use('Agg')
        mpl.rcdefaults()
        import matplotlib.pyplot as plt
        from matplotlib.path import Path as Polygon
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from matplotlib.patches import Polygon as Patch
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.lines import Line2D
        mpl.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
            'axes.spines.right': False, 'axes.edgecolor': '#ccd9dc', 'hatch.linewidth': 0.34})
        ink = '#102f43'
        teal = '#00766e'
        muted = '#496779'
        gold = '#be4927'
        pal = LinearSegmentedColormap.from_list('air',
            ['#173969', '#1267a2', '#299dad', '#8cd1c4', '#f2e7a4', '#f9b561', '#ee7140', '#bd3242', '#6c194b'])
        norm = Normalize(20, 180)
        data = records().query('year==1403')
        names = sorted(data.station.unique())
        x = xy(sites.loc[names])
        xx = np.linspace(-0.5, 47, 476)
        yy = np.linspace(-0.5, 31, 316)
        X, Y = np.meshgrid(xx, yy)
        pts = np.c_[X.ravel(), Y.ravel()]
        valid = Polygon(edge).contains_points(pts).reshape(X.shape)
        W, dist, inside = weights(x, pts)
        days = ['1403/%02d/01' % i for i in [1, 4, 7, 10]]
        seas = ['Spring', 'Summer', 'Autumn', 'Winter']

        def get(i, h=1):
            t = data[(data.date == days[i]) & (data.h == 1)].origin.iloc[0]
            return data[(data.origin == t) & (data.h == h)].set_index('station').loc[names]

        def add(fig, x0, y, s, fs=10, col=ink, b=False, ha='left'):
            fig.text(x0, y, s, size=fs, color=col, weight='bold' if b else 'normal', ha=ha)

        def rule(fig, y):
            fig.add_artist(Line2D([0.052, 0.948], [y, y], lw=0.8, color='#abbfc2', transform=fig.transFigure))

        def paint(ax, z=None, obs=None, far=False, fs=9):
            ax.set_xlim(-1, 48)
            ax.set_ylim(-1, 31.6)
            ax.set_aspect('equal')
            ax.axis('off')
            ax.add_patch(Patch(edge, facecolor='#e4edf0', lw=0))
            clip = Patch(edge, transform=ax.transData)
            if z is not None:
                f = z.reshape(X.shape)
                im = ax.imshow(f, origin='lower',
                    extent=(xx[0] - 0.05, xx[-1] + 0.05, yy[0] - 0.05, yy[-1] + 0.05), cmap=pal, norm=norm,
                    interpolation='bilinear', zorder=1.1)
                im.set_clip_path(clip)
                lv = np.arange(20, 181, 10)
                cs = ax.contour(X, Y, np.where(valid, f, np.nan), levels=lv, linewidths=0.48,
                    colors='white', alpha=0.64, zorder=2)
                if not far:
                    sh = ax.contourf(X, Y,
                        np.where(valid, (~inside.reshape(X.shape)).astype(float), np.nan), levels=[0.5, 1.5],
                        colors='none', hatches=['////'], zorder=2)
                    sh.set_edgecolor('#172f4855')
                    sh.set_linewidth(0.0)
                ax.scatter(*x.T, s=fs * 1.85, c=ink, edgecolors='white', linewidth=0.65, zorder=5)
            if obs is not None:
                ok = obs.notna()
                ax.scatter(*x[ok].T, c=obs[ok], s=fs * 12, cmap=pal, norm=norm, edgecolors=ink, lw=0.7, zorder=4)
                ax.scatter(*x[~ok].T, marker='x', s=fs * 4, color='#788f98', lw=1)
            ax.plot(*np.vstack([edge, edge[0]]).T, color=ink, lw=0.72, zorder=3)
            ax.fill([1, 1.85, 1, 0.15], [27, 23.5, 24.3, 23.5], color=ink)
            ax.text(1, 27.7, 'N', fontsize=fs * 0.86, color=ink, ha='center', weight='bold')
            ax.plot([1, 11], [2, 2], lw=1, color=ink)
            ax.plot([1, 6, 11], [2, 2, 2], '|', ms=4, color=ink)
            ax.text(6, 2.9, '10 km', ha='center', color=ink, size=fs * 0.8)

        def bar(fig, y):
            c = fig.colorbar(mpl.cm.ScalarMappable(cmap=pal, norm=norm),
                cax=fig.add_axes([0.245, y, 0.64, 0.014]), orientation='horizontal', ticks=np.arange(20, 181, 20))
            c.ax.tick_params(labelsize=9, length=2, colors=ink)
            c.outline.set_visible(False)
            add(fig, 0.065, y, 'PM₂.₅  subindex', 10, ink, True)

        def title(fig, no, a, b):
            add(fig, 0.052, 0.955,
                'TEHRAN     /     AIR QUALITY                                         SPATIAL FORECASTS', 9, teal, True)
            add(fig, 0.948, 0.955, '%02d' % no, 10, teal, True, 'right')
            rule(fig, 0.94)
            add(fig, 0.052, 0.892, a, 21, ink, True)
            add(fig, 0.052, 0.862, b, 10, muted)

        def savegrid():
            g = {'x_km': xx, 'y_km': yy, 'domain': valid, 'hull': inside.reshape(X.shape),
                'distance_km': dist.reshape(X.shape), 'lon': 51.09 + xx / (111.32 * np.cos(np.deg2rad(35.7))),
                'lat': 35.56 + yy / 111.32}
            for i in range(4):
                for h in [1, 3, 7]:
                    t = get(i, h)
                    g[t.date.iloc[0].replace('/', '_') + '_lead' + str(h)] = np.where(valid,
                        (W @ t['mean']).reshape(X.shape), np.nan)
            np.savez_compressed(r / 'grids.npz', **g)
            print('distance', dist[valid.ravel()].max(), 'outside', 1 - inside[valid.ravel()].mean())
        savegrid()
        fig = plt.figure(figsize=(9.4, 8.35))
        add(fig, 0.04, 0.953, 'Tehran   /   One-day forecasts', 18, ink, True)
        add(fig, 0.958, 0.956, '1403    •    Solar Hijri', 11, teal, True, 'right')
        rule(fig, 0.933)
        for i in range(4):
            t = get(i)
            l = 0.033 + i % 2 * 0.486
            top = 0.879 - i // 2 * 0.377
            add(fig, l + 0.015, top, seas[i], 13, ink, True)
            add(fig, l + 0.437, top, days[i], 10, teal, True, 'right')
            paint(fig.add_axes([l, top - 0.346, 0.45, 0.34]), W @ t['mean'], fs=10)
        bar(fig, 0.108)
        add(fig, 0.06, 0.025,
            '●   Forecast site           ////   Outside the station hull           White contours every 10 units', 10,
            muted)
        fig.savefig(base / 'figures/Figure5.pdf', dpi=660)
        fig.savefig(base / 'Tehran_HMC.png', dpi=240)
        plt.close(fig)
        with PdfPages(base / 'Tehran_HMC_Atlas.pdf') as doc:
            for i in range(4):
                fig = plt.figure(figsize=(9.2, 11.8))
                t = get(i)
                title(fig, i + 1, seas[i] + '    /    ' + days[i],
                    'Forecast origin   ' + t.origin.iloc[0] + '      •      Solar Hijri dates      •      All three leads use the same origin')
                add(fig, 0.052, 0.821, '01   /   Next-day mean', 12, ink, True)
                paint(fig.add_axes([0.1, 0.425, 0.8, 0.39]), W @ t['mean'], fs=11)
                for j, h in enumerate([3, 7]):
                    u = get(i, h)
                    left = 0.05 + j * 0.467
                    add(fig, left, 0.401, '0%d   /   ' % h + u.date.iloc[0], 11, ink, True)
                    paint(fig.add_axes([left, 0.175, 0.427, 0.22]), W @ u['mean'], fs=8)
                bar(fig, 0.165)
                rule(fig, 0.115)
                add(fig, 0.052, 0.086,
                    'One-day check    /    %d reports      •      Mean error  %+.1f      •      Mean absolute error  %.1f' % (t.y.count(), (t['mean'] - t.y).mean(), abs(t['mean'] - t.y).mean()), 10, teal, True)
                add(fig, 0.052, 0.055,
                    'Dots mark forecast sites. Hatching indicates extrapolation beyond their convex hull.', 9, muted)
                add(fig, 0.052, 0.035,
                    'Contours are 10 subindex units apart. The grid depicts interpolated means, with no pointwise coverage claim.', 9, muted)
                doc.savefig(fig, dpi=240)
                plt.close(fig)
            fig = plt.figure(figsize=(9.2, 11.8))
            title(fig, 5, 'Forecasts and reported values',
                'Observed subindices at reporting sites on season-opening dates in 1403')
            for i in range(4):
                t = get(i)
                left = 0.05 + i % 2 * 0.47
                top = 0.802 - i // 2 * 0.335
                add(fig, left, top, seas[i] + '    /    ' + days[i], 12, ink, True)
                paint(fig.add_axes([left, top - 0.248, 0.43, 0.239]), obs=t.y, fs=7)
                add(fig, left, top - 0.268,
                    '%d reports    •    Mean error  %+.1f' % (t.y.count(), (t['mean'] - t.y).mean()), 10, teal, True)
            bar(fig, 0.145)
            rule(fig, 0.1)
            add(fig, 0.052, 0.065,
                'Circles show recorded subindices. Crosses mark sites without a report. Errors are forecast minus report.', 9, muted)
            add(fig, 0.052, 0.04,
                'The winter forecast overstates the reported mean. No missing observations were imputed for verification.', 9, muted)
            doc.savefig(fig)
            plt.close(fig)
            fig = plt.figure(figsize=(9.2, 11.8))
            title(fig, 6, 'How far does the network reach?',
                'Distance to the nearest forecast site in 1403     /     Spatial evaluation uses all three years')
            ax = fig.add_axes([0.1, 0.445, 0.8, 0.395])
            paint(ax, fs=10)
            im = ax.imshow(dist.reshape(X.shape), extent=[-0.55, 47.05, -0.55, 31.05], origin='lower',
                cmap='YlGnBu', vmin=0, vmax=16, zorder=1.1)
            im.set_clip_path(Patch(edge, transform=ax.transData))
            ax.scatter(*x.T, c=ink, edgecolor='white', s=32, lw=0.7, zorder=4)
            g = pd.read_csv(r / 'unseen.csv').query('h==1 and year==1403')
            ax.scatter(*xy(sites.loc[g.station.unique()]).T, marker='D', s=68, c='#ee6940', edgecolor='white', zorder=5)
            fig.colorbar(im, cax=fig.add_axes([0.22, 0.432, 0.56, 0.012]), orientation='horizontal',
                ticks=np.arange(0, 17, 2))
            add(fig, 0.05, 0.43, 'Distance (km)', 10, ink, True)
            add(fig, 0.052, 0.374,
                'Dark circles denote forecast sites. Orange diamonds mark the three outside-cohort test sites in 1403.',
                10, muted)
            rule(fig, 0.348)
            add(fig, 0.052, 0.305, 'Forecast RMSE at excluded sites', 15, ink, True)
            for j, row in enumerate([['Lead', 'Cases', 'Kriging', 'Nearest site',
                'Network mean']] + [[str(int(t.h)) + ' day' + ('s' if t.h > 1 else ''), str(int(t.n)),
                '%.2f' % t.predsq, '%.2f' % t.nearestsq,
                '%.2f' % t.avgsq] for t in pd.read_csv(r / 'spatial1.csv').itertuples()]):
                for k, v in enumerate(row):
                    add(fig, [0.052, 0.2, 0.365, 0.55, 0.749][k], 0.266 - 0.038 * j, v, 10,
                        teal if k == 2 else ink, k == 2 or j == 0)
            rule(fig, 0.126)
            add(fig, 0.052, 0.087,
                'Six sites were outside annual cohorts. One, Sorkhe Hesar, lies beyond the eastern boundary.', 10,
                muted)
            add(fig, 0.052, 0.06,
                'All were within 3.65 km of a forecast site. The remote western margin lacks a comparable validation site.', 10, muted)
            doc.savefig(fig, dpi=240)
            plt.close(fig)
    else:
        evaluate()
        from matplotlib.path import Path as Polygon
        z = pd.read_csv(r / 'unseen.csv')
        z['domain'] = Polygon(edge).contains_points(xy(sites.loc[z.station]))
        print(z.groupby('station').domain.first())
        for c in ['pred', 'nearest', 'avg']:
            z[c] = (z[c] - z.y) ** 2
        g = z.groupby(['domain', 'h'])
        t = np.sqrt(g[['pred', 'nearest', 'avg']].mean())
        t['n'] = g.size()
        print(t)
        t.to_csv(r / 'domain.csv')


def graph_sensitivity():
    """Supplement S6. Refit the scale under the graph precision constraint."""
    FITS = OUT
    QMC_POWER = 9

    def sparse(Q, G):
        n = len(G)
        A = Q[:n, :n]
        W = A.copy()
        for it in range(5000):
            for j in range(n):
                u = np.flatnonzero(G[j])
                b = np.linalg.solve(W[np.ix_(u, u)], A[u, j])
                W[:, j] = W[j, :] = W[:, u] @ b
                W[j, j] = A[j, j]
            P = np.linalg.inv(W)
            if np.max(abs(corr(P)[~(G | np.eye(n, dtype=bool))])) < 1e-10:
                break
        else:
            raise ValueError('covariance selection')
        assert np.max(abs(W[G] - A[G])) < 1e-09
        L = np.linalg.solve(A, Q[:n, n:]).T
        V = Q[n:, n:] - L @ Q[:n, n:]
        out = np.block([[W, W @ L.T], [L @ W, V + L @ W @ L.T]])
        assert np.linalg.eigvalsh(out).min() > 0
        return sym(out)

    def run(yr):
        raw, dates, years = load()
        end = np.flatnonzero(years == yr)[-1] + 1
        ds = dates[:end]
        names, xx, y, r, mu, scale, z, tr, va, te, geo = data_fold(raw, ds, years[:end], yr)
        n = len(names)
        nt = tr.sum()
        nv = va.sum()
        start = nt + nv
        fit = np.load(FITS / f'fold_{yr}.npz')
        assert list(fit['names']) == names
        b = fit['b']
        q = fit['q']
        gx = fit['graph']
        e = int(gx.sum() / 2)
        rp = r[:, :n]
        no = r[:, n:]
        gap = np.zeros((end, n), int)
        for t in range(end):
            gap[t] = np.where(rp[t], 0, (gap[t - 1] if t else 0) + 1)
        roll = lambda x, w: pd.DataFrame(x.astype(float)).rolling(w, min_periods=1).mean().to_numpy()
        rr = roll(rp, 365)
        globalr = rp.mean(1)
        day = np.arange(end)
        f = np.stack([rp[:-1], no[:-1], np.log1p(gap[:-1]), roll(rp, 7)[:-1], roll(rp, 30)[:-1], rr[:-1],
            np.isfinite(xx[:-1]).sum(2) / 6, np.broadcast_to(globalr[:-1, None], (end - 1, n)),
            np.broadcast_to(np.sin(2 * np.pi * day[1:] / 365.2425)[:, None], (end - 1, n)),
            np.broadcast_to(np.cos(2 * np.pi * day[1:] / 365.2425)[:, None], (end - 1, n))], axis=2)
        p = np.zeros((end - 1, n))
        train = tr[1:] & (day[1:] >= 90)
        B = rp[1:]
        for j in range(n):
            p[:, j] = LogisticRegression(C=1, max_iter=500).fit(f[train, j], B[train, j]).predict_proba(f[:, j])[:, 1]
        p = np.clip(p, 0.005, 0.995)
        a = ndtri(p)
        ii, jj = np.triu_indices(n, 1)
        C = np.eye(n)
        for i, j in zip(ii, jj):
            ai, aj = (a[train, i], a[train, j])
            pi, pj = (p[train, i], p[train, j])
            u, v = (B[train, i], B[train, j])

            def loss(rho):
                joint = biv(ai, aj, rho)
                pr = np.where(u, np.where(v, joint, pi - joint), np.where(v, pj - joint, 1 - pi - pj + joint))
                return -np.log(np.clip(pr, 1e-12, 1)).mean()
            C[i, j] = C[j, i] = minimize_scalar(loss, bounds=(-0.8, 0.93), method='bounded', options={'xatol': 0.015}).x
        gr = top(C, e)
        gr2 = top(C, 2 * e)
        base = float(np.clip(C[ii, jj].mean(), 0, 0.85))
        common = (1 - base) * np.eye(n) + base * np.ones((n, n))
        templates = {'independent': np.eye(n), 'common': common,
            'distinct': project(common, (C - common) * gr), 'distinct_double': project(common, (C - common) * gr2),
            'shared': project(common, (C - common) * gx), 'dense': project(common, C - common),
            'shock40': 0.6 * np.eye(n) + 0.4 * np.ones((n, n)), 'shock70': 0.3 * np.eye(n) + 0.7 * np.ones((n, n)),
            'shock90': 0.1 * np.eye(n) + 0.9 * np.ones((n, n))}
        print('reporting', yr, e, flush=True)
        inp = np.load(FITS / f'inputs{yr}.npz')
        assert np.array_equal(inp['gr'], gr) and np.array_equal(inp['gx'], gx)
        g = inp['g']
        mean = g[:nv].mean()
        names = ['independent', 'shared', 'distinct', 'static', 'dynamic']
        bref = np.clip(1.05 * b, -0.985, 0.985)
        filt = []
        for tag, Q in [('dense', q), ('sparse', sparse(q, gx))]:
            _, _, _, _, sse, _, counts, pf = kf(z, bref, Q, 0.05, full=True)
            sm = (2 + sse[va].sum() / 2) / (2 + counts[va].sum() / 2)
            if tag == 'dense':
                sm = np.load(FITS / f'scale{yr}.npz')['draws'].mean()
            filt.append((tag, Q, sm, pf))
        Ls = {k: np.linalg.cholesky(c) for k, c in templates.items()}
        rows = []
        for t in range(start, end):
            u = qmc.Sobol(n + 1, scramble=True, seed=55000 + t).random_base2(9)
            eps = ndtri(u[:, :n])
            masks = {k: eps @ L.T < a[t - 1] for k, L in Ls.items()}
            for model, w in [('static', mean), ('dynamic', g[t - nt])]:
                ids = np.minimum(np.searchsorted(np.cumsum([(1 - w) / 2] * 2 + [w / 3] * 3), u[:, -1]), 4)
                masks[model] = np.stack([masks[k] for k in ['distinct', 'distinct_double',
                    'shock40', 'shock70', 'shock90']])[ids, np.arange(512)]
            for tag, Q, sm, pf in filt:
                P = pf[t - 1] * bref[:, None] * bref[None, :] + Q
                loss = risk(P, bref, scale, 0.05, np.vstack([rp[t]] + [masks[k] for k in names]), np.ones(n, bool)) * sm
                rows.append([yr, ds[t], tag, sm, loss[0], *crps(loss[1:].reshape(-1, 512), loss[0])])
        df = pd.DataFrame(rows, columns=['year', 'date', 'process', 'scale', 'loss'] + names)
        df.to_csv(OUT / f'check{yr}.csv', index=False)
        print(df.groupby('process')[names].mean().to_string())
    for year in YEARS:
        run(year)
    root = OUT
    df = pd.concat([pd.read_csv(root / f'check{y}.csv') for y in (1401, 1402, 1403)])
    assert len(df) == 2190 and (not df.duplicated(['year', 'date', 'process']).any()) and (not df.isna().any().any())
    print(df.groupby(['year', 'process'])[['scale', 'loss']].mean())
    cols = ['loss', 'independent', 'shared', 'distinct', 'static', 'dynamic']
    p = df.groupby('process')[cols].mean()
    p.to_csv(root / 's6_pooled.csv')
    print(p.to_string())
    print((1 - p.dynamic / p.independent) * 100)
    print((1 - p.dynamic / p.static) * 100)
    print('differences', p.shared - p.distinct)


def audit_scale():
    """Compare HMC estimates with the conjugate posterior and check graph overlap."""
    from scipy.special import expit
    raw = load()[0]
    raw = raw[raw.Stations != 'Shahrdari-2']
    dates = np.array(sorted(raw['تاریخ'].unique()))
    years = np.array([int(x[:4]) for x in dates])
    for yr in (1401, 1402, 1403):
        names, xx, y, r, mu, scale, z, tr, va, te, geo = data_fold(raw, dates, years, yr)
        n = len(names)
        f = np.load(OUT / f'fold_{yr}.npz')
        g = np.load(OUT / f'inputs{yr}.npz')
        b = np.clip(f['b'] * 1.05, -0.985, 0.985)
        q = f['q']
        assert np.array_equal(graph(q, n, int(geo.sum() / 2)), g['gx'])
        _, _, _, _, sse, _, d, _ = kf(z, b, q, 0.05)
        a = 3 + d[va].sum() / 2
        c = 2 + sse[va].sum() / 2
        h = np.load(OUT / f'scale{yr}.npz')['draws'].mean()
        theta = np.load(OUT / f'gate{yr}.npz')['draws'].reshape(-1, 3)
        err = np.max(abs(expit(g['X'] @ theta.T).mean(1) - g['g']))
        print(yr, n, geo.sum() // 2, g['gr'].sum() // 2, (g['gx'] & g['gr']).sum() // 2, a, c, c / (a - 1),
            h, err, np.sum(abs(1.05 * f['b']) > 0.985))


# Command-line interface
# ------------------------------------------------------------------------
def make_figures():
    draw_figures()
    spatial_analysis(draw=True)


def verify_tables(collection):
    """Compare a completed workflow with the released CSV reference tables."""
    directory = Path(__file__).resolve().parent / "data" / collection
    tables = sorted(directory.glob("*.csv"))
    if not tables:
        raise FileNotFoundError(f"No bundled tables in {directory}. Extract the full repository.")
    failures = []
    for expected in tables:
        result = OUT / expected.name
        if not result.is_file():
            failures.append(f"Missing output: {result}")
            continue
        try:
            pd.testing.assert_frame_equal(
                pd.read_csv(result), pd.read_csv(expected),
                check_exact=False, rtol=1e-6, atol=1e-8,
            )
        except AssertionError as error:
            failures.append(f"{expected.name}: {str(error)[:350]}")
    if failures:
        raise AssertionError("\n".join(failures))
    print(f"Verified {len(tables)} {collection} tables against the bundled results.")


def reporting():
    for year in YEARS:
        print("Evaluation year", year, flush=True)
        forecast_loss(year)


STAGES = {
    "exact": exact_probabilities,
    "small": simulate_partitions,
    "blocks": lambda: [simulate_persistence(n) for n in (29, 50)],
    "ring": simulate_ring,
    "eda": describe_network,
    "train": train_filters,
    "risk": reporting,
    "report": summarize_loss,
    "backup": backup_information,
    "noise": noise_sensitivity,
    "prepare": prepare_forecasts,
    "predict": forecast_subindex,
    "spatial": spatial_analysis,
    "plots": make_figures,
    "issue": archive_forecasts,
    "s6": graph_sensitivity,
    "audit": audit_scale,
    "check": diagnostic_checks,
}
SIMULATION = list(STAGES)[:4]
TEHRAN = list(STAGES)[4:]


def main():
    global RAW, ROOT, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="exact",
                        choices=["simulations", "tehran", "all", "verify-simulations", "verify-tehran"] + list(STAGES))
    parser.add_argument("--data", type=Path, default=RAW, help="Local authorized inputs")
    parser.add_argument("--work", type=Path, default=ROOT, help="Output directory")
    parser.add_argument("--start", choices=list(STAGES), help="Resume at a stage using existing results")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use normal Python mode to keep all reproducibility checks enabled.")
    RAW, ROOT = args.data.resolve(), args.work.resolve()
    OUT = ROOT / "results"
    if args.task.startswith("verify-"):
        if args.start:
            parser.error("--start is only valid for a computational workflow.")
        verify_tables(args.task.removeprefix("verify-"))
        return
    steps = {"simulations": SIMULATION, "tehran": TEHRAN,
             "all": SIMULATION + TEHRAN}.get(args.task, [args.task])
    if args.start:
        if args.start not in steps:
            parser.error("The requested start stage is outside the chosen workflow.")
        steps = steps[steps.index(args.start):]
    if set(steps).intersection(TEHRAN) and args.task not in {"check", "report", "predict"}:
        missing = [name for name in ("AQI_93_1403_final.xlsx", "Stations38_final.csv", "boundary.csv")
                   if not (RAW / name).is_file()]
        if missing:
            parser.error(f"Missing authorized inputs in {RAW}: {', '.join(missing)}")
    if RAW in (ROOT, OUT, ROOT / "figures"):
        parser.error("Use separate data and output directories.")
    OUT.mkdir(exist_ok=True, parents=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    load.cache_clear()
    for stage in steps:
        print(f"\n[{stage}] {ROOT}", flush=True)
        start = time.monotonic()
        STAGES[stage]()
        print(f"Finished {stage} in {time.monotonic() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
