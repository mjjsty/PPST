"""Four-input LR experiment and operating-point check at three window lengths."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from moments import constraints, exact_unnormalized_L2, projected
from numba import njit
from projection_compiler import compile_constraints
from threadpoolctl import threadpool_limits

WIDTH = 0.65
ETA = 0.95
LENGTHS = (512, 2048, 8192)
CHUNK = 64
N_CHUNKS = 2048
DIRECTIONS = {
    "H": sp.Matrix([-3, 5, -1, -1]) / 6,
    "B": sp.Matrix([1, -1, 1, -1]) / 2,
    "S": sp.Matrix([1, -1, 0, 0]) / sp.sqrt(2),
}


def coefficients(model, normalizer):
    orders = np.array([order for _, order in model.terms], dtype=np.int64)
    coeff = np.array([float(c) * ETA / normalizer for c, _ in model.terms])
    return orders, coeff


@njit(nogil=True)
def delta(points, orders, coefficients):
    """Compute q/p - 1 with a Hermite recurrence, sharing the Gaussian factor."""
    rows, dim = points.shape
    out = np.empty(rows)
    max_order = np.max(orders)
    polynomials = np.empty((dim, max_order + 1))
    falloff = (1 / WIDTH**2 - 1) / 2
    for i in range(rows):
        norm2 = 0.0
        for j in range(dim):
            x = points[i, j]
            norm2 += x * x
            polynomials[j, 0] = 1 / WIDTH
            polynomials[j, 1] = -x / WIDTH**3
            for k in range(2, max_order + 1):
                polynomials[j, k] = (
                    -(x * polynomials[j, k - 1] + (k - 1) * polynomials[j, k - 2])
                    / WIDTH**2
                )
        value = 0.0
        for k in range(len(coefficients)):
            term = coefficients[k]
            for j in range(dim):
                term *= polynomials[j, orders[k, j]]
            value += term
        out[i] = math.exp(-falloff * norm2) * value
    return out


def draw(rng, n, alternative, full):
    if not alternative:
        x = rng.standard_normal((n, 5))
        return x, delta(x, *full)
    data = np.empty((n, 5))
    values = np.empty(n)
    start = 0
    while start < n:
        count = int((n - start) * (1 + ETA) * 1.01) + 64
        z = rng.standard_normal((count, 5))
        move = delta(z, *full)
        assert np.max(np.abs(move)) <= ETA
        take = np.flatnonzero(rng.random(count) < (1 + move) / (1 + ETA))[: n - start]
        end = start + len(take)
        data[start:end] = z[take]
        values[start:end] = move[take]
        start = end
    return data, values


def run_block(i, full, reductions):
    rows = []
    for group in (0, 1):
        rng = np.random.default_rng([20261212, 208, group, i])
        for offset in range(0, CHUNK, 4):
            x, values = draw(rng, 4 * max(LENGTHS), group, full)
            all_deltas = {"Full": values}
            for name, direction, coeff in reductions:
                pair = np.column_stack((x[:, :4] @ direction, x[:, 4]))
                all_deltas[name] = delta(pair, *coeff)
            for name, changes in all_deltas.items():
                logs = np.log1p(changes).reshape(4, -1)
                for t in LENGTHS:
                    for j, score in enumerate(logs[:, :t].sum(axis=1)):
                        rows.append((i * CHUNK + offset + j, group, name, t, score))
    return rows


def ranking_stats(a, n):
    """AUROC and a 95% normal interval from the two independent placement variances."""

    def placements(x, y):
        y = np.sort(y)
        return (np.searchsorted(y, x, "left") + np.searchsorted(y, x, "right")) / (
            2 * len(y)
        )

    pa = placements(a, n)
    pn = placements(-n, -a)
    auc = pa.mean()
    assert abs(pn.mean() - auc) < 1e-12
    se = math.sqrt(pa.var(ddof=1) / len(a) + pn.var(ddof=1) / len(n))
    return auc, max(0.0, auc - 1.959964 * se), min(1.0, auc + 1.959964 * se)


def bounds(chi, a, t, alpha=0.05):
    factor = math.atanh(a) / a if a else 1.0
    auc = min(1.0, 0.5 + 0.5 * math.sqrt(t * chi * factor / 2))
    power = min(
        1.0, alpha + math.sqrt(alpha * (1 - alpha) * math.expm1(t * math.log1p(chi)))
    )
    rank = min(1.0, 0.5 + math.sqrt(math.expm1(t * math.log1p(chi)) / 12))
    # Mixture-reference rank: Var(midrank) <= 1/12 and J >= 4 E(f^2).
    mixture_rank = min(1.0, 0.5 + math.sqrt(t * chi * factor / 12))
    return mixture_rank, power, rank, auc, mixture_rank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--chunks", type=int, default=N_CHUNKS)
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Recompute all bounds and intervals from saved LR windows",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    model = compile_constraints(5, 4, 3, constraints([sp.sqrt(2) / 2] * 4), WIDTH)
    normalizer = model.normalizer
    assert abs(normalizer - 1700109.0740986774) < 1.0e-7
    full = coefficients(model, normalizer)
    reductions = []
    info = {}
    check = np.random.default_rng(9987)
    for name in ["Full", *DIRECTIONS]:
        if name == "Full":
            m = model
        else:
            d = DIRECTIONS[name]
            m = projected(model, list(d))
            if m is None:
                assert name == "S"
                info[name] = (0.0, 0.0)
                continue
            reductions.append(
                (name, np.array(d, float).ravel(), coefficients(m, normalizer))
            )
        x = check.normal(size=(1024, m.dimension))
        np.testing.assert_allclose(
            delta(x, *coefficients(m, normalizer)),
            ETA * m.move(x) * m.normalizer / normalizer,
            rtol=2e-10,
            atol=1e-14,
        )
        info[name] = (
            ETA**2 * float(exact_unnormalized_L2(m)) / normalizer**2,
            min(ETA, ETA * m.normalizer / normalizer),
        )
    print("chi-square and envelope", info, flush=True)
    model_info = model.as_dict()
    model_info["parameters"] = {
        "eta": ETA,
        "width": WIDTH,
        "lengths": LENGTHS,
        "windows_per_law": args.chunks * CHUNK,
    }
    (args.out / "four_input_certificate.json").write_text(
        json.dumps(model_info, indent=2)
    )
    if args.rescore:
        data = pd.read_csv(
            args.out / "four_input_windows.csv.gz", float_precision="round_trip"
        )
    else:
        with (
            threadpool_limits(limits=1),
            ThreadPoolExecutor(max_workers=args.threads) as pool,
        ):
            blocks = pool.map(
                lambda i: run_block(i, full, reductions), range(args.chunks)
            )
            rows = []
            for i, block in enumerate(blocks):
                rows.extend(block)
                if (i + 1) % 16 == 0:
                    print((i + 1) * CHUNK, "windows per law", flush=True)
        data = pd.DataFrame(rows, columns=["index", "anomaly", "view", "T", "lr"])
        data.to_csv(args.out / "four_input_windows.csv.gz", index=False)
    results = []
    for t in LENGTHS:
        for name, (v, a) in info.items():
            b, p, rank, kl, joint = bounds(v, a, t)
            if name == "S":
                auc = lo = hi = 0.5
                fa = hit = float("nan")
            else:
                g = data[(data["T"] == t) & (data["view"] == name)]
                assert g.groupby("anomaly").size().tolist() == [args.chunks * CHUNK] * 2
                pos = g.loc[g.anomaly == 1, "lr"].values
                neg = g.loc[g.anomaly == 0, "lr"].values
                auc, lo, hi = ranking_stats(pos, neg)
                # Additional operating-point check. All negatives are used for AUROC.
                # For thresholding only, half calibrate and half test false alarms.
                calibration, holdout = np.split(neg, 2)
                k = math.ceil(0.95 * (len(calibration) + 1))
                threshold = np.sort(calibration)[k - 1]
                fa = np.mean(holdout > threshold)
                hit = np.mean(pos > threshold)
            results.append(
                [
                    t,
                    name,
                    v,
                    v / info["Full"][0],
                    a,
                    b,
                    p,
                    auc,
                    lo,
                    hi,
                    rank,
                    kl,
                    joint,
                    fa,
                    hit,
                ]
            )
    table = pd.DataFrame(
        results,
        columns=[
            "T",
            "view",
            "chi2",
            "retention",
            "a",
            "auc_bound",
            "power_bound",
            "LR",
            "low",
            "high",
            "rank_bound",
            "pinsker_bound",
            "mixture_bound",
            "lr_fpr",
            "lr_tpr",
        ],
    )
    table.to_csv(args.out / "four_input.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
