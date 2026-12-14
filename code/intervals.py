"""Conditional, paired stratified bootstrap for fixed streams and fixed systems."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPLICATES = 10000


def placements(positive, negative, wp, wn):
    # Each row of wp and wn is one bootstrap sample in multiplicity form.
    idx = np.argsort(negative)
    sorted_neg = negative[idx]
    lo = np.searchsorted(sorted_neg, positive, side="left")
    hi = np.searchsorted(sorted_neg, positive, side="right")
    cumulative = np.zeros((len(wp), len(negative) + 1), dtype=np.int16)
    np.cumsum(wn[:, idx], axis=1, out=cumulative[:, 1:])
    wins = cumulative[:, lo] + cumulative[:, hi]
    return np.einsum("ij,ij->i", wp, wins, dtype=np.int64) / (
        2 * len(positive) * len(negative)
    )


def summaries(frame, unit, columns, rng):
    result = []
    samples = []
    for _, g in frame.groupby(unit):
        pos = g[g.group == "anomaly"].sort_values("window")
        neg = g[g.group == "normal"].sort_values("window")
        n = len(neg)
        assert len(pos) == n and n in (64, 128)
        prob = np.repeat(1 / n, n)
        wp = rng.multinomial(n, prob, size=REPLICATES).astype("int16")
        wn = rng.multinomial(n, prob, size=REPLICATES).astype("int16")
        original = []
        boots = []
        for key in columns:
            x, y = pos[key].to_numpy(), neg[key].to_numpy()
            value = roc_auc_score(np.repeat([0, 1], n), np.r_[y, x])
            assert (
                placements(
                    x, y, np.ones((1, n), dtype=int), np.ones((1, n), dtype=int)
                )[0]
                == value
            )
            original.append(value)
            boots.append(placements(x, y, wp, wn))
        result.append(original)
        samples.append(boots)
    result = np.array(result)
    reps = np.mean(samples, axis=0)

    def row(scores, s, method):
        lo, hi = np.percentile(s, [2.5, 97.5])
        return dict(
            method=method,
            mean=np.mean(scores),
            sd=np.std(scores, ddof=1) if len(scores) > 1 else np.nan,
            lower=lo,
            upper=hi,
        )

    output = [row(vals, sim, name) for vals, sim, name in zip(result.T, reps, columns)]
    if columns == ["full", "pair", "moment"]:
        for i, j, name in [(0, 1, "restriction_gap"), (1, 2, "rescoring_gap")]:
            output.append(row(result[:, i] - result[:, j], reps[i] - reps[j], name))
    if unit == "angle":
        i, j = columns.index("forecast_orthogonal"), columns.index("forecast_parallel")
        output.append(
            row(result[:, i] - result[:, j], reps[i] - reps[j], "orthogonal_gain")
        )
    if unit == "seed" and "DeepAnT_context" in columns:
        for model in ("DeepAnT", "FlightAD", "GDN", "Decimate"):
            i = columns.index(model + "_context")
            j = columns.index(model + "_forecast")
            output.append(
                row(result[:, i] - result[:, j], reps[i] - reps[j], model + "_gain")
            )
    if unit == "seed" and "lag_0" in columns:
        i, j = columns.index("selected"), columns.index("lag_0")
        output.append(
            row(result[:, i] - result[:, j], reps[i] - reps[j], "estimated_lag_gain")
        )
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    rng = np.random.default_rng([20261212, 91])
    data = []
    for (t, name), g in pd.read_csv(
        out / "controls_windows.csv.gz", float_precision="round_trip"
    ).groupby(["T", "control"]):
        for row in summaries(g, "seed", ["full", "pair", "moment"], rng):
            data.append(dict(study="controls", T=t, control=name, **row))
    for study, file in [
        ("directions", "direction_windows.csv.gz"),
        ("autoregression", "ar_windows.csv"),
    ]:
        for t, g in pd.read_csv(out / file, float_precision="round_trip").groupby(
            "length"
        ):
            unit = "angle" if study == "directions" else "length"
            cols = list(g.columns[4 if study == "directions" else 3 :])
            for row in summaries(g, unit, cols, rng):
                data.append(dict(study=study, T=t, control="all", **row))
    all_seeds = pd.concat(
        [
            pd.read_csv(out / f"model_scores_{s}.csv", float_precision="round_trip")
            for s in (101, 202, 303, 404, 505)
        ]
    )
    for row in summaries(all_seeds, "seed", list(all_seeds.columns[3:]), rng):
        data.append(dict(study="forecasters", T=8192, control="all", **row))
    lag = pd.read_csv(out / "lag_windows.csv.gz", float_precision="round_trip")
    for row in summaries(lag, "seed", list(lag.columns[3:]), rng):
        data.append(dict(study="lag", T=8192, control="all", **row))
    df = pd.DataFrame(data)
    df.to_csv(out / "intervals.csv", index=False)
    print(
        df.query(
            "method in ['orthogonal_gain','DeepAnT_gain','Decimate_gain','GDN_gain','FlightAD_gain'] or study=='autoregression'"
        )
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
