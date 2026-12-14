"""Reproduce Table 4 including all fitted coefficients, frequency banks and window scores."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from projection_compiler import compile_constraints, specs
from scipy.special import ndtri
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

SEED = 20261029
ANGLES = (15, 30, 45, 60, 75, 105, 120, 135, 150, 165, 210, 300)
EDGES = ndtri(np.arange(1, 8) / 8)


def chi(a, b):
    counts = np.bincount(a * 8 + b, minlength=64).reshape(8, 8)
    exp = counts.sum(1)[:, None] * counts.sum(0)[None, :] / len(a)
    return float(((counts - exp) ** 2 / (exp + 1e-8)).sum())


METHODS = (
    "forecast_NLL",
    "forecast_parallel",
    "forecast_orthogonal",
    "full_context_GOF",
    "random_projection_max",
    "full_context_RFF_HSIC",
)
LENGTHS = (1024, 2048, 4096, 8192)


def banks(rng):
    dirs = rng.normal(size=(8, 2))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    scale = np.repeat([0.25, 0.5, 1, 2], 16)
    return (
        dirs,
        rng.normal(size=(2, 64)) / scale,
        rng.normal(size=64) / scale,
        rng.uniform(0, 2 * np.pi, 64),
        rng.uniform(0, 2 * np.pi, 64),
    )


def score(x, fit, features):
    dirs, wx, we, px, pe = features
    inputs = x[:, :2]
    y = x @ np.array([*fit["weights"], 1.0])
    coef = np.array(fit["normal_fit_weights"])
    error = (y - (inputs @ coef + fit["normal_fit_intercept"])) / np.sqrt(
        fit["normal_target_MSE"]
    )
    bins = np.searchsorted(EDGES, error)
    direction = coef / np.linalg.norm(coef)
    orthogonal = np.array([-direction[1], direction[0]])

    def context(v):
        return chi(np.searchsorted(EDGES, inputs @ v), bins)

    ib = np.searchsorted(EDGES, inputs)
    counts = np.bincount(ib[:, 0] * 64 + ib[:, 1] * 8 + bins, minlength=512)
    expected = len(x) / 512
    fx = np.sqrt(2 / 64) * np.cos(inputs @ wx + px)
    fe = np.sqrt(2 / 64) * np.cos(error[:, None] * we + pe)
    cov = fx.T @ fe / len(x) - fx.mean(0)[:, None] * fe.mean(0)[None, :]
    return dict(
        zip(
            METHODS,
            (
                np.mean(error**2),
                context(direction),
                context(orthogonal),
                np.sum((counts - expected) ** 2 / expected),
                max(map(context, dirs)),
                len(x) * np.sum(cov**2),
            ),
        )
    )


def main():
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    stream = np.random.default_rng(SEED + 3501)
    features = banks(stream)
    labels = np.repeat([0, 1], 128)
    rows, window_scores, fits = [], [], []
    for angle in ANGLES:
        rad = np.deg2rad(angle)
        w = np.sqrt(2) * np.array([np.cos(rad), np.sin(rad)])
        model = compile_constraints(3, 2, 3, specs(*w, True))
        train = model.sample(stream, 30000, 0)
        y = train @ np.r_[w, 1.0]
        reg = LinearRegression().fit(train[:, :2], y)
        error = y - reg.predict(train[:, :2])
        fit = dict(
            weights=w.tolist(),
            angle=angle,
            normal_fit_weights=reg.coef_.tolist(),
            normal_fit_intercept=reg.intercept_,
            normal_target_MSE=np.mean(error**2),
            compiler=model.as_dict(),
        )
        fits.append(fit)
        for t in LENGTHS:
            values = {}
            for role, (group, eta) in enumerate(
                (("calibration", 0), ("normal", 0), ("anomaly", 0.95))
            ):
                rng = (
                    stream
                    if t in (2048, 8192)
                    else np.random.default_rng([SEED, 3501, angle, t, role])
                )
                group_scores = [
                    score(model.sample(rng, t, eta), fit, features) for _ in range(128)
                ]
                for i, entry in enumerate(group_scores):
                    window_scores.append(
                        dict(angle=angle, length=t, group=group, window=i, **entry)
                    )
                values[group] = {m: [v[m] for v in group_scores] for m in METHODS}
            for m in METHODS:
                n, a = [np.array(values[g][m]) for g in ("normal", "anomaly")]
                au = roc_auc_score(labels, np.r_[n, a])
                direct = np.mean((a[:, None] > n) + 0.5 * (a[:, None] == n))
                assert au == direct
                rows.append(dict(angle=angle, length=t, method=m, auroc=au))
        print("Finished system", angle, flush=True)
    result = pd.DataFrame(rows)
    assert len(result) == 12 * 4 * 6
    (out / "direction_fits.json").write_text(json.dumps(fits, indent=2))
    result.to_csv(out / "directions.csv", index=False)
    pd.DataFrame(window_scores).to_csv(out / "direction_windows.csv.gz", index=False)
    table = result.pivot_table(index="method", columns="length", values="auroc").loc[
        list(METHODS)
    ]
    table.to_csv(out / "directions_mean.csv")
    print(table.round(3).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
