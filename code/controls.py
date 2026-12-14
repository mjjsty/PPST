"""Matched-divergence controls and paired window AUROCs (Table 1)."""

import argparse
import json
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd
import sympy as sp
from envelopes import derivative_bound
from moments import exact_unnormalized_L2
from projection_compiler import Compiled, compile_constraints, restrict, specs
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri, roots_hermitenorm
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from triplet import BOUND, move
from triplet import sample as sample_ppst

WINDOWS = 128
SEEDS = range(71101, 71106)
ETA = 0.95
RHO0 = np.sqrt(2 / 3)
# Constants used in the original deterministic simulation, verified in design().
CHI2 = 0.012826685230580712
BETA = np.sqrt(CHI2)
THETA = np.sqrt(27 * CHI2)
RHO = 0.7875285270750665


def even_projection_control(target):
    ppst = compile_constraints(3, 2, 3, specs(parents=True))
    operator = sp.expand(ppst.operator * ppst.variables[2])
    polynomial = sp.Poly(operator, *ppst.variables)
    assert polynomial.total_degree() % 2 == 0
    assert all(order[2] >= 4 for order, _ in polynomial.terms())
    for projection in specs(parents=True):
        assert restrict(operator, ppst.variables, projection["matrix"])[0] == 0
    terms = [(coefficient, order) for order, coefficient in polynomial.terms()]
    model = Compiled(3, 2, ppst.width, operator, ppst.variables, terms, [], [])
    mp.iv.dps = 60
    envelope = mp.iv.mpf(0)
    for coefficient, orders in terms:
        term = mp.iv.mpf(abs(int(coefficient)))
        for order in orders:
            term *= mp.iv.mpf(derivative_bound(order)[0])
        envelope += term
    assert model.normalizer >= float(np.nextafter(float(envelope.b), np.inf))
    unit_divergence = float(exact_unnormalized_L2(model)) / model.normalizer**2
    eta = np.sqrt(target / unit_divergence)
    assert 0 < eta < 1
    return model, eta, unit_divergence


def fgm_factor(z):
    return 2 * ndtr(z) - 1


def fgm_delta(z, theta):
    return theta * np.prod(fgm_factor(z), axis=1)


def sample_fgm(rng, size, theta):
    chunks = []
    remaining = size
    while remaining:
        proposal = rng.normal(size=(int((1 + theta) * remaining) + 64, 3))
        keep = rng.random(len(proposal)) < (1 + fgm_delta(proposal, theta)) / (
            1 + theta
        )
        accepted = proposal[keep][:remaining]
        chunks.append(accepted)
        remaining -= len(accepted)
    return np.concatenate(chunks)


def fgm_retained_fraction(order):
    points, weights = roots_hermitenorm(order)
    weights /= np.sqrt(2 * np.pi)
    a = fgm_factor((points[:, None] + points[None, :]) / np.sqrt(2))
    b = fgm_factor((points[:, None] - points[None, :]) / np.sqrt(2))
    conditional_product = (a * b) @ weights
    return 9 * np.dot(weights, conditional_product**2)


def rng(seed, size, role):
    return np.random.default_rng(np.random.SeedSequence([seed, size, role]))


def score_moment(z, size):
    forecast = (z[:, 0] + z[:, 1]) / np.sqrt(2)
    return abs(((forecast**2 - 1) * z[:, 2]).reshape(-1, size).mean(axis=1))


def score_lr(delta, size):
    return np.log1p(delta).reshape(-1, size).sum(axis=1)


def rate_at_five(calibration, normal, anomaly):
    rank = int(np.ceil((len(calibration) + 1) * 0.95))
    threshold = np.sort(calibration)[rank - 1]
    return np.count_nonzero(normal > threshold), np.count_nonzero(anomaly > threshold)


SQRT_TWO_PI = np.sqrt(2 * np.pi)


def phi(x):
    return np.exp(-x * x / 2) / SQRT_TWO_PI


def make_band(lo, hi):
    """Odd sign function on lo < |x| < hi, with Gaussian moments 0 through 3 zero."""
    half_first = (phi(lo) - phi(hi)) / 2
    half_third = ((lo * lo + 2) * phi(lo) - (hi * hi + 2) * phi(hi)) / 2

    def inverse_phi(value):
        return np.sqrt(max(0.0, -2 * np.log(value * SQRT_TWO_PI)))

    def right(left):
        return inverse_phi(phi(left) - half_first)

    def third_residual(left):
        end = right(left)
        return (left * left + 2) * phi(left) - (end * end + 2) * phi(end) - half_third

    left = brentq(third_residual, lo, inverse_phi(phi(hi) + half_first), xtol=1e-14)
    end = right(left)
    assert lo < left < end < hi
    assert abs(phi(left) - phi(end) - half_first) < 1e-13
    assert abs(third_residual(left)) < 1e-13
    return lo, left, end, hi


def apply_band(x, band):
    lo, left, right, hi = band
    absolute = np.abs(x)
    support = (lo < absolute) & (absolute < hi)
    return np.sign(x) * support * (1 - 2 * ((left < absolute) & (absolute < right)))


def nguyen(target):
    midpoint = ndtri((ndtr(1) + 0.5) / 2)
    bands = [make_band(lo, hi) for lo, hi in ((0, midpoint), (midpoint, 1), (0, 1))]
    masses = [2 * (ndtr(hi) - ndtr(lo)) for lo, _, _, hi in bands]
    coefficient = np.sqrt(target / (2 * np.prod(masses)))
    assert 0 < coefficient < 1

    def delta(points):
        u1, u2, error = points.T
        antisymmetric = apply_band(u1, bands[0]) * apply_band(
            u2, bands[1]
        ) - apply_band(u2, bands[0]) * apply_band(u1, bands[1])
        return coefficient * antisymmetric * apply_band(error, bands[2])

    def sample(generator, size):
        generator = np.random.default_rng(generator.integers(2**63))
        chunks = []
        remaining = size
        while remaining:
            proposal = generator.normal(
                size=(int((1 + coefficient) * remaining) + 64, 3)
            )
            keep = generator.random(len(proposal)) < (1 + delta(proposal)) / (
                1 + coefficient
            )
            accepted = proposal[keep][:remaining]
            chunks.append(accepted)
            remaining -= len(accepted)
        return np.concatenate(chunks)

    check = np.random.default_rng(61772).normal(size=(8192, 3))
    np.testing.assert_array_equal(delta(check), -delta(check[:, [1, 0, 2]]))
    assert np.max(np.abs(delta(check))) == coefficient

    return delta, sample, coefficient, bands


def conditional_fgm(c, order):
    # Under the null the discarded contrast D is standard normal independently of C,E.
    nodes, weights = roots_hermitenorm(order)
    weights /= np.sqrt(2 * np.pi)
    values = np.empty_like(c)
    for start in range(0, len(c), 4096):
        point = c[start : start + 4096, None]
        left = 2 * ndtr((point + nodes) / np.sqrt(2)) - 1
        right = 2 * ndtr((point - nodes) / np.sqrt(2)) - 1
        values[start : start + len(point)] = (left * right) @ weights
    return values


def auc(normal, anomaly):
    return roc_auc_score(np.repeat([0, 1], WINDOWS), np.r_[normal, anomaly])


LABELS = ("Gaussian", "Romano-Siegel", "FGM", "Nguyen", "Even Fourier", "PPST")


def design(out):
    m = compile_constraints(3, 2, 3, specs(parents=True))
    reference = ETA**2 * float(exact_unnormalized_L2(m)) / BOUND**2
    assert abs(reference - CHI2) < 5e-13  # quadrature vs analytic moment calculation
    v = np.array([(1 + RHO) / (1 + RHO0), (1 - RHO) / (1 - RHO0)])
    assert abs(1 / np.sqrt(np.prod(v * (2 - v))) - 1 - CHI2) < 1e-13
    even, eta_even, _ = even_projection_control(CHI2)
    ng_delta, ng_sample, coef, bands = nguyen(CHI2)
    f = fgm_retained_fraction(96)
    assert abs(f - fgm_retained_fraction(64)) < 1e-12
    (out / "controls_design.json").write_text(
        json.dumps(
            dict(
                chi2=CHI2,
                eta=ETA,
                rho=RHO,
                theta=THETA,
                beta=BETA,
                nguyen_lambda=coef,
                nguyen_bands=bands,
                even_eta=eta_even,
                even_envelope=even.normalizer,
                even_polynomial=str(even.operator),
                retained=dict(zip(LABELS, (1, 1 / 3, f, 0, 0, 0))),
                seeds=list(SEEDS),
                windows_per_class=WINDOWS,
            ),
            indent=2,
        )
    )
    return even, eta_even, ng_delta, ng_sample


def generate(seed, t, params):
    even, eta_even, _, ng_sample = params
    generator = rng(seed, t, 3)
    gaussian = []
    signs = []
    for _ in range(WINDOWS):
        x = generator.normal(size=(t, 3))
        v = x.copy()
        idx = generator.random(t) < BETA
        v[idx, 2] = np.sign(v[idx, 0] * v[idx, 1]) * abs(v[idx, 2])
        signs.append(v)
        c = x[:, :2].sum(1) / np.sqrt(2)
        y = np.sqrt(3) * (RHO * c + np.sqrt(1 - RHO * RHO) * x[:, 2])
        x[:, 2] = y - x[:, :2].sum(1)
        gaussian.append(x)
        generator.integers(2**31)  # preserve the simulation stream
    yield np.concatenate(gaussian)
    yield np.concatenate(signs)
    yield sample_fgm(rng(seed, t, 6), WINDOWS * t, THETA)
    yield ng_sample(rng(seed, t, 7), WINDOWS * t)
    yield even.sample(rng(seed, t, 7), WINDOWS * t, eta_even)
    driver = rng(seed, t, 4)
    yield np.concatenate([sample_ppst(driver, t, ETA) for i in range(WINDOWS)])


def log_scores(x, kind, t, params):
    even, eta_even, ng_delta, _ = params
    c = x[:, :2].sum(1) / np.sqrt(2)
    e = x[:, 2]
    pair = np.zeros(WINDOWS)
    if kind == "Gaussian":
        y = x.sum(1) / np.sqrt(3)

        def log_density(r):
            return -0.5 * (np.log(1 - r * r) + (y - r * c) ** 2 / (1 - r * r))

        full = pair = (log_density(RHO) - log_density(RHO0)).reshape(-1, t).sum(1)
    if kind == "Romano-Siegel":
        # The integer count is monotone in the full LR and preserves exact ties.
        full = (np.prod(x, axis=1) > 0).reshape(-1, t).sum(1)
        pair = score_lr(BETA * np.sign(e) * (4 * ndtr(abs(c)) - 3), t)
    if kind == "FGM":
        full = score_lr(fgm_delta(x, THETA), t)
        check = np.sort(c)[np.linspace(0, len(c) - 1, 257, dtype=int)]
        np.testing.assert_allclose(
            conditional_fgm(check, 48), conditional_fgm(check, 80), rtol=0, atol=2e-14
        )
        pair = score_lr(THETA * (2 * ndtr(e) - 1) * conditional_fgm(c, 48), t)
    if kind == "Nguyen":
        # This LR takes three possible values per time point. Combine their counts before taking sums.
        z = ng_delta(x).reshape(-1, t)
        full = np.sum(z > 0, axis=1) * np.log1p(abs(z).max()) + np.sum(
            z < 0, axis=1
        ) * np.log1p(-abs(z).max())
    if kind == "Even Fourier":
        full = score_lr(eta_even * even.move(x), t)
    if kind == "PPST":
        full = score_lr(ETA * move(x), t)
    return dict(full=full, pair=pair, moment=score_moment(x, t))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    params = design(args.out)
    details = []
    saved = []
    for t in (512, 2048):
        for seed in SEEDS:
            cal, neg = [
                rng(seed, t, role).normal(size=(WINDOWS * t, 3)) for role in (1, 2)
            ]
            for kind, pos in zip(LABELS, generate(seed, t, params), strict=True):
                scores = [log_scores(x, kind, t, params) for x in (cal, neg, pos)]
                row = dict(T=t, seed=seed, control=kind)
                for key in ("full", "pair", "moment"):
                    vals = [s[key] for s in scores]
                    row[key] = auc(vals[1], vals[2])
                    row[key + "_fa"], row[key + "_hits"] = rate_at_five(*vals)
                details.append(row)
                for group, s in zip(("calibration", "normal", "anomaly"), scores):
                    saved.append(
                        pd.DataFrame(
                            dict(
                                T=t,
                                seed=seed,
                                control=kind,
                                group=group,
                                window=np.arange(WINDOWS),
                                **s,
                            )
                        )
                    )
    df = pd.DataFrame(details)
    df.to_csv(args.out / "controls.csv", index=False)
    pd.concat(saved).to_csv(args.out / "controls_windows.csv.gz", index=False)
    print(
        df.groupby(["T", "control"], sort=False)[["full", "pair", "moment"]]
        .agg(["mean", "std"])
        .to_string()
    )
    print(
        df.groupby(["T", "control"], sort=False)[["full_fa", "full_hits"]]
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
