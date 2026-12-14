"""Scaling of pairwise and leave-one-out constraints for equal-weight systems."""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd
from envelopes import derivative_bound
from moments import constraints, exact_unnormalized_L2
from numba import njit
from projection_compiler import compile_constraints
from threadpoolctl import threadpool_limits
from triplet import BOUND, move

DIMENSIONS = (3, 4, 5, 10, 20, 50)
S = 0.65
ETA = 0.95
# The first two inputs contribute the antisymmetric factor and six products.
# Each tuple gives the sign, the two derivative orders and the order on e.
BASE = [
    (1, 1, 2, 6),
    (-1, 2, 1, 6),
    (1, 3, 1, 5),
    (-1, 1, 3, 5),
    (1, 2, 3, 4),
    (-1, 3, 2, 4),
]


def univariate_limit(k):
    mp.iv.dps = 75
    return derivative_bound(k)[0]


@lru_cache(None)
def gram(j, k):
    """Integral of two Gaussian derivatives divided by the unit Gaussian."""
    if (j + k) % 2:
        return mp.mpf(0)
    s = mp.mpf("0.65")
    b = 1 / (2 - s * s)
    v = s * mp.sqrt(b)
    value = 0
    # Generating function of products of probabilists' Hermite polynomials
    # under the narrower normalized Gaussian arising after division.
    for l in range(j % 2, min(j, k) + 1, 2):
        a, c = (j - l) // 2, (k - l) // 2
        value += (
            ((b - 1) / 2) ** (a + c)
            * b**l
            / (math.factorial(a) * math.factorial(c) * math.factorial(l))
        )
    return v * math.factorial(j) * math.factorial(k) * value / s ** (2 + j + k)


def dense(d, limits):
    """Group exchangeable derivative indices to avoid expanding 6*2**(d-3) terms."""
    r = d - 3
    scale = mp.sqrt(mp.mpf(d - 1) / 2)
    envelope = mp.mpf(0)
    energy = mp.mpf(0)
    for k in range(r + 1):
        m = r - k
        multiplicity = math.comb(r, k)
        # k of the extra coordinates have order two, the rest order one.
        # Distinct subsets have a zero cross term by parity on a differing coordinate.
        L1 = mp.mpf(0)
        squared = mp.mpf(0)
        for sign, i, j, a in BASE:
            coeff = sign * scale ** (6 - a)
            L1 += abs(coeff) * limits[i] * limits[j] * limits[a + m]
            for other, x, y, b in BASE:
                squared += (
                    coeff
                    * other
                    * scale ** (6 - b)
                    * gram(i, x)
                    * gram(j, y)
                    * gram(a + m, b + m)
                )
        envelope += multiplicity * scale**k * limits[1] ** m * limits[2] ** k * L1
        energy += (
            multiplicity
            * scale ** (2 * k)
            * gram(1, 1) ** m
            * gram(2, 2) ** k
            * squared
        )
    return float(envelope), float(energy / envelope**2)


def certify_pairs(d):
    # Y = sum of all inputs + E. The base polynomial acts on U1, U2, E.
    observed = np.eye(d, dtype=np.int64)
    observed[-1, :] = 1
    forecast = np.array([np.r_[np.ones(d - 1, dtype=int), 0], np.eye(d, dtype=int)[-1]])
    maps = [observed[list(pair)] for pair in combinations(range(d), 2)]
    maps.append(forecast)
    normals = np.array(
        [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 0, -1], [0, 1, -1], [1, -1, 0]]
    )
    for P in maps:
        assert np.any(np.all(P[:, [0, 1, -1]] @ normals.T == 0, axis=0))
    return len(maps)


@njit(nogil=True)
def dense_ratio(z, normalizer, base):
    """Polynomial dynamic program for all leave-one-out factors."""
    d = z.shape[1]
    result = np.empty(len(z))
    v = math.sqrt((d - 1) / 2)
    P = np.zeros((d, d + 4))
    a = np.empty(d)
    for row in range(len(z)):
        sq = 0.0
        for j in range(d):
            x = z[row, j]
            sq += x * x
            P[j, 0] = 1 / S
            P[j, 1] = -x / S**3
            last = d + 3 if j == d - 1 else 3
            for k in range(2, last + 1):
                P[j, k] = -(x * P[j, k - 1] + (k - 1) * P[j, k - 2]) / S**2
        a[0] = 1.0
        for j in range(2, d - 1):
            # Multiply by P_1(x_j) t - v P_2(x_j).
            a[j - 1] = a[j - 2] * P[j, 1]
            for k in range(j - 2, 0, -1):
                a[k] = P[j, 1] * a[k - 1] - v * P[j, 2] * a[k]
            a[0] *= -v * P[j, 2]
        value = 0.0
        for b in range(6):
            sign, i, j, order = base[b]
            term = 0.0
            for k in range(d - 2):
                term += a[k] * P[d - 1, order + k]
            value += sign * v ** (6 - order) * P[0, i] * P[1, j] * term
        result[row] = value * math.exp(-sq * (1 / S**2 - 1) / 2) / normalizer
    return result


def bench(d, mode, M, seed, n=10000):
    rng = np.random.default_rng(seed)
    n_proposed = 0
    n_accepted = 0
    chunks = []
    base = np.array(BASE, dtype=np.int64)
    start = time.perf_counter()
    while n_accepted < n:
        count = math.ceil((n - n_accepted) * (1 + ETA)) + 32
        if mode == "local":
            z = rng.normal(size=(count, 3))
            val = move(z)
        elif mode == "isotropic":
            z = rng.normal(size=(count, d))
            val = move(z[:, [0, 1, -1]]) * np.exp(
                -0.5 * (1 / S**2 - 1) * np.sum(z[:, 2:-1] ** 2, axis=1)
            )
        else:
            z = rng.normal(size=(count, d))
            val = dense_ratio(z, M, base)
        assert np.isfinite(val).all() and np.max(np.abs(val)) <= 1
        accept = rng.random(count) < (1 + ETA * val) / (1 + ETA)
        n_proposed += count
        n_accepted += accept.sum()
        chunks.append(z[accept])
    sample = np.concatenate(chunks)[:n]
    if mode == "local":
        sample = np.column_stack(
            (sample[:, :2], rng.normal(size=(n, d - 3)), sample[:, 2])
        )
    assert sample.shape == (n, d)
    return 1000 * (time.perf_counter() - start), n_accepted / n_proposed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    mp.mp.dps = 80
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        limits = list(pool.map(univariate_limit, range(max(DIMENSIONS) + 4)))
    (args.out / "derivative_bounds.json").write_text(json.dumps(limits, indent=2))
    limits = [mp.mpf(v) * (1 + mp.mpf("1e-12")) for v in limits]
    m3, chi3 = dense(3, limits)
    assert math.isclose(BOUND, m3, rel_tol=1.0e-12)
    out = []
    for d in DIMENSIONS:
        n_maps = certify_pairs(d)
        M, chi = dense(d, limits)
        if d <= 5:
            compiled = compile_constraints(
                d, d - 1, 3, constraints(np.repeat(np.sqrt(2 / (d - 1)), d - 1))
            )
            assert math.isclose(compiled.normalizer, M, rel_tol=1.0e-12)
            ref = float(exact_unnormalized_L2(compiled)) / compiled.normalizer**2
            assert math.isclose(chi, ref, rel_tol=1.0e-12)
            z = np.random.default_rng(108 + d).normal(size=(1000, d))
            np.testing.assert_allclose(
                dense_ratio(z, M, np.array(BASE)),
                compiled.move(z),
                rtol=1.0e-10,
                atol=2.0e-14,
            )
        print(d, "leave-one-out", M, chi, flush=True)
        for mode, normalizer, limit, degree, maps, terms in [
            ("local", m3, chi3, 9, n_maps, 6),
            (
                "isotropic",
                m3 / S ** (d - 3),
                chi3 * (S / math.sqrt(2 - S * S)) ** (d - 3),
                9,
                n_maps,
                6,
            ),
            ("leave-one-out", M, chi, 2 * d + 3, 2 * d, 6 * 2 ** (d - 3)),
        ]:
            bench(d, mode, normalizer, [101, d], 100)
            runtimes, acceptance = zip(
                *(bench(d, mode, normalizer, [20261212, 91, d, i]) for i in range(11))
            )
            out.append(
                dict(
                    d=d,
                    mode=mode,
                    degree=degree,
                    maps=maps,
                    terms=terms,
                    M=normalizer,
                    sup_chi2=limit,
                    chi2=ETA**2 * limit,
                    acceptance=np.mean(acceptance),
                    median_ms_per_10000=np.median(runtimes),
                )
            )
    df = pd.DataFrame(out)
    df.to_csv(args.out / "scale.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
