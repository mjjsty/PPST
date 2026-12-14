"""Conditional sign intervention on disjoint SMD training windows.

The measured covariates are the forecast, signed residual and absolute
contrast of a fitted linear monitor. The reference sign experiment is
randomized. The measured comparison keeps the original unmodified baseline.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from triplet import move

LENGTHS = (64, 128, 512, 2048)
DRAWS = 32


def pick(x):
    """High resolution first, screening out pairs with absolute correlation >= .95."""
    order = np.argsort([-len(np.unique(v)) for v in x.T], kind="stable")
    chosen = []
    for j in order:
        if np.std(x[:, j]) > 1.0e-8 and all(
            abs(np.corrcoef(x[:, j], x[:, k])[0, 1]) < 0.95 for k in chosen
        ):
            chosen.append(int(j))
        if len(chosen) == 3:
            return chosen
    raise ValueError("Fewer than three eligible channels")


def cdf(train, x):
    s = np.sort(train)
    rank = (np.searchsorted(s, x, "left") + np.searchsorted(s, x, "right")) / 2
    return (rank + 0.5) / (len(s) + 1)


def prepare(raw, extended=False):
    split = len(raw) // 2
    selected = pick(raw[:split])
    x = raw[:, selected]
    # The first selected channel is the target. Fit on the first half only.
    inputs = x[:-1, 1:]
    y = x[1:, 0]
    fit = slice(0, split - 1)
    held = slice(split, None)
    center = inputs[fit].mean(0)
    chol = np.linalg.cholesky(np.cov(inputs[fit].T, ddof=0))
    u = np.linalg.solve(chol, (inputs - center).T).T
    intercept = y[fit].mean()
    coef = np.linalg.lstsq(u[fit], y[fit] - intercept, rcond=None)[0]
    forward = coef / np.linalg.norm(coef)
    side = np.array([-forward[1], forward[0]])
    prediction = u @ coef + intercept
    residual = y - prediction
    contrast = u @ side
    # Rank transforms enter the tilt only. The measured levels need not be Gaussian.
    c = ndtri(cdf(prediction[fit], prediction[held]))
    e = ndtri(cdf(residual[fit], residual[held]))
    magnitude = abs(contrast[held])
    a = ndtri(0.5 + 0.5 * cdf(abs(contrast[fit]), magnitude))
    a[magnitude == 0] = 0.0
    plus = np.column_stack(((c + a) / np.sqrt(2), (c - a) / np.sqrt(2), e))
    tilt = 0.95 * move(plus)
    np.testing.assert_allclose(tilt, -0.95 * move(plus[:, [1, 0, 2]]), atol=2.0e-15)
    assert abs(tilt).max() <= 0.95
    # Reconstruct the two original input channels after reflecting the contrast.
    reflected = (u[held] - 2 * contrast[held, None] * side) @ chol.T + center
    verify = np.linalg.solve(chol, (reflected - center).T).T @ coef + intercept
    error = np.max(abs(verify - prediction[held]))
    assert error < 1.0e-10
    # Stay inside the [0,1] measurement scale. A proposed reflection outside
    # the range is disabled, without clipping or changing the predictor.
    eligible = ((reflected >= 0) & (reflected <= 1)).all(axis=1)
    assert raw.min() >= 0 and raw.max() <= 1
    tilt = tilt * eligible
    details = dict(
        channels_zero_based=selected,
        train_end=split,
        observations=len(tilt),
        mean=center.tolist(),
        chol=chol.tolist(),
        intercept=float(intercept),
        weights=coef.tolist(),
        max_forecast_change=float(error),
        eligible_fraction=eligible.mean(),
    )
    result = np.sign(contrast[held]), tilt, details
    return (*result, reflected, contrast[held]) if extended else result


def auroc(negative, positive):
    """Rank each draw within its machine and comparison, including half credit for ties."""
    n = negative.shape[1]
    ranks = rankdata(np.column_stack((negative, positive)), axis=1)
    return (ranks[:, n:].sum(1) - n * (n + 1) / 2) / n**2


def run_machine(file, machine_id):
    x = np.loadtxt(file, delimiter=",")
    original, b, metadata, reflected, contrast = prepare(x, extended=True)
    metadata["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    rng = np.random.default_rng([20261212, 77, machine_id])
    # A shared uniform variate couples the reference and alternative signs.
    u = rng.random((DRAWS, len(b)))
    null = np.where(u < 0.5, 1.0, -1.0)
    alt = np.where(u < (0.5 + 0.5 * b), 1.0, -1.0)
    # Minimal sign-flip coupling applied directly to unmodified SMD.
    flip = (original * b < 0) & (rng.random(u.shape) < abs(b))
    altered = np.where(flip, -original, original)
    metadata["observed_flip_rate"] = float(flip.mean())
    output = []
    for t in LENGTHS:
        n = len(b) // t

        def score(sign):
            return (
                np.log1p(sign[:, : n * t] * b[: n * t]).reshape(DRAWS, n, t).sum(axis=2)
            )

        controlled = auroc(score(null), score(alt))
        measured = auroc(score(np.broadcast_to(original, u.shape)), score(altered))

        # Direction and absolute scale fit on the first half, no tilt in this score.
        def variation(values):
            return np.abs(np.diff(values[:, : n * t].reshape(DRAWS, n, t), axis=2)).sum(
                2
            )

        original_d = np.broadcast_to(contrast, u.shape)
        delta = auroc(
            variation(original_d), variation(np.where(flip, -original_d, original_d))
        )
        for i in range(DRAWS):
            output.append(
                dict(
                    machine=file.stem,
                    T=t,
                    windows=n,
                    draw=i,
                    randomized=controlled[i],
                    observed=measured[i],
                    variation=delta[i],
                    flipped=flip[i, : n * t].mean(),
                )
            )
    return metadata, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    files = sorted(args.train.glob("machine-*.txt"))
    assert len(files) == 28
    audit = {}
    rows = []
    for i, f in enumerate(files):
        audit[f.stem], results = run_machine(f, i)
        rows.extend(results)
    (args.out / "smd_fits.json").write_text(json.dumps(audit, indent=2))
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "smd_runs.csv", index=False)
    machines = df.groupby(["T", "machine"])[
        ["windows", "randomized", "observed", "variation", "flipped"]
    ].mean()
    machines.to_csv(args.out / "smd_hosts.csv")
    print(machines.groupby("T").agg(["mean", "std", "min", "max"]).to_string())
    print("windows per draw", machines.groupby("T").windows.sum())
    print(
        "largest forecast change", max(v["max_forecast_change"] for v in audit.values())
    )
    print(
        "mean fraction flipped",
        np.mean([v["observed_flip_rate"] for v in audit.values()]),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
