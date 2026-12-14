"""Verify the frozen results on CPU. Only NumPy, pandas and SciPy are needed."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def match(a, b):
    np.testing.assert_allclose(a, b, rtol=2.0e-11, atol=2.0e-13)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def auroc(neg, pos):
    r = rankdata(np.r_[neg, pos])
    n, m = len(neg), len(pos)
    return (r[n:].sum() - m * (m + 1) / 2) / (n * m)


def auc(frame, col):
    return auroc(
        frame.loc[frame.group == "normal", col],
        frame.loc[frame.group == "anomaly", col],
    )


def controls(d):
    ref = read(d / "controls.csv").set_index(["T", "seed", "control"])
    assert len(ref) == 60
    scores = read(d / "controls_windows.csv.gz")
    for key, g in scores.groupby(["T", "seed", "control"]):
        for col in ("full", "pair", "moment"):
            match(auc(g, col), ref.loc[key, col])
            calibration = np.sort(g.loc[g.group == "calibration", col])
            assert len(calibration) == 128
            threshold = calibration[math.ceil(129 * 0.95) - 1]
            for label, metric in [("normal", "_fa"), ("anomaly", "_hits")]:
                assert (g.loc[g.group == label, col] > threshold).sum() == ref.loc[
                    key, col + metric
                ]
    x = ref.loc[2048]
    print("Table 1. Means and sample SDs")
    print(
        x.groupby("control")[["full", "pair", "moment"]]
        .agg(["mean", "std"])
        .round(5)
        .to_string()
    )
    hits = x.groupby("control")[["full_fa", "full_hits"]].sum().loc["PPST"]
    assert list(hits) == [22, 640]
    print("Full PPST LR. Nominal flags and detections", hits.tolist())


def projected(d):
    info = read(d / "four_input.csv").set_index(["T", "view"])
    # The paper reports the mixture-rank bound in Eq. (4) for all views.
    match(info.auc_bound, info.mixture_bound)
    data = read(d / "four_input_windows.csv.gz")
    assert (data.groupby(["T", "view", "anomaly"]).size() == 131072).all()
    assert len(data) == 131072 * 2 * 3 * 3
    for (t, view), row in info.iterrows():
        if view == "S":
            assert row.chi2 == 0 and row.LR == row.low == row.high == 0.5
            assert row.power_bound == 0.05
            continue
        x = data.loc[(data["T"] == t) & (data["view"] == view)]
        n, p = [
            x.loc[x.anomaly == i].sort_values("index").lr.to_numpy() for i in [0, 1]
        ]
        a = auroc(n, p)
        match(a, row.LR)

        def influence(x, y):
            y = np.sort(y)
            v = (
                np.searchsorted(y, x, side="left") + np.searchsorted(y, x, side="right")
            ) / (2 * len(y))
            return v.var(ddof=1) / len(x)

        half = 1.959964 * math.sqrt(influence(p, n) + influence(-n, -p))
        match([a - half, a + half], [row.low, row.high])
        m = len(n) // 2
        k = math.ceil(0.95 * (m + 1))
        z = np.partition(n[:m], k - 1)[k - 1]
        match([(n[m:] > z).mean(), (p > z).mean()], [row.lr_fpr, row.lr_tpr])
        js = t * math.atanh(row.a) / row.a * row.chi2
        match(min(1.0, 0.5 + math.sqrt(js / 12)), row.mixture_bound)
        wt = math.expm1(t * math.log1p(row.chi2))
        match(min(1.0, 0.5 + math.sqrt(wt / 12)), row.rank_bound)
        match(min(1.0, 0.5 + math.sqrt(js / 8)), row.pinsker_bound)
        match(min(1.0, 0.05 + math.sqrt(0.05 * 0.95 * wt)), row.power_bound)
        match(row.chi2 / info.loc[(t, "Full"), "chi2"], row.retention)
    print("Table 2. Mixture-rank ceiling, LR and nominal level 5%")
    print(
        info.loc[
            8192,
            [
                "retention",
                "mixture_bound",
                "LR",
                "low",
                "high",
                "power_bound",
                "lr_tpr",
                "lr_fpr",
            ],
        ]
        .round(6)
        .to_string()
    )


def learned(d):
    ref = read(d / "neural_summary.csv").set_index("seed")
    models = ["DeepAnT", "FlightAD", "GDN", "Decimate"]
    assert len(ref) == 5
    for seed, stats in ref.iterrows():
        scores = read(d / f"model_scores_{seed}.csv")
        assert len(scores) == 128
        for key in scores.columns[3:]:
            match(auc(scores, key), stats[key])
        for kind in models:
            match(
                stats[kind + "_context"] - stats[kind + "_forecast"],
                stats[kind + "_gain"],
            )
    print("Table 3 and Appendix S4. Forecasting components and pooling control")
    cols = [m + "_" + k for m in models for k in ("forecast", "context", "gain")]
    print(ref[cols].agg(["mean", "std"]).T.round(5).to_string())
    assert (ref.Decimate_gain > ref.DeepAnT_gain).all()
    for col, value, sd in [("Decimate_forecast", 0.533, 0.062), ("Decimate_context", 0.926, 0.048)]:
        assert round(ref[col].mean(), 3) == value and round(ref[col].std(), 3) == sd
    diagnostics = pd.concat([read(d / f"model_diagnostics_{seed}.csv") for seed in ref.index])
    for name, gain, sd, mse in [("DeepAnT", 0.101, 0.092, 1.126), ("Decimate", 0.392, 0.065, 1.015)]:
        model = diagnostics[diagnostics.kind == name]
        assert sorted(model.seed) == sorted(ref.index)
        assert round(model.resid_mse.mean(), 3) == mse
        assert round(ref[name + "_gain"].mean(), 3) == gain
        assert round(ref[name + "_gain"].std(), 3) == sd
        if name == "DeepAnT":
            assert model.contrast_corr.abs().max() < 0.012
    g = read(d / "lag.csv").set_index("seed")
    for seed, z in read(d / "lag_windows.csv.gz").groupby("seed"):
        row = g.loc[seed]
        for col in z.columns[3:]:
            match(auc(z, col), row[col])
        k = np.argmax([row["nominal_" + str(i)] for i in range(17)])
        assert k == row.estimate == 4
        match(row.selected, row["lag_" + str(k)])
        match(row.selected - row.lag_0, row.gain)
        match(row.native, ref.loc[seed, "GDN_native_max"])
    print("Scoring the fixed GDN error matrix")
    print(
        g[["native", "lag_0", "selected", "gain", "absolute"]]
        .agg(["mean", "std"])
        .round(5)
        .to_string()
    )


def directions(d):
    ref = read(d / "directions.csv").set_index(["angle", "length", "method"])
    assert len(ref) == 288
    for (angle, t), scores in read(d / "direction_windows.csv.gz").groupby(
        ["angle", "length"]
    ):
        assert len(scores) == 384
        for col in scores.columns[4:]:
            match(auc(scores, col), ref.loc[(angle, t, col), "auroc"])
    print("Table 4. Mean across fixed directions")
    print(ref.groupby(["method", "length"]).auroc.mean().unstack().round(4).to_string())
    ar = read(d / "ar.csv").set_index(["length", "method"])
    for t, g in read(d / "ar_windows.csv").groupby("length"):
        for col in g.columns[3:]:
            match(auc(g, col), ar.loc[(t, col), "auroc"])
    print("Autoregressive experiment")
    print(ar.auroc.unstack().round(4).to_string())


def scale(d):
    ref = read(d / "scale.csv")
    assert len(ref) == 18
    base = ref.loc[ref["mode"] == "local"].iloc[0]
    for _, r in ref.iterrows():
        match(r.chi2, 0.95**2 * r.sup_chi2)
        assert abs(r.acceptance - 1 / 1.95) < 0.01
        if r["mode"] == "leave-one-out":
            assert r.degree == 2 * r.d + 3 and r.terms == 6 * 2 ** (r.d - 3)
            assert r.maps == 2 * r.d
        else:
            assert r.degree == 9 and r.maps == r.d * (r.d - 1) // 2 + 1
            rpower = 0 if r["mode"] == "local" else r.d - 3
            match(r.M, base.M * 0.65 ** (-rpower))
            match(r.sup_chi2 / (0.65 / math.sqrt(2 - 0.65**2)) ** rpower, base.sup_chi2)
    print("Table S5. Derivative envelope and divergence")
    ref["log10M"] = np.log10(ref.M)
    for count, log_m, supremum in [(4, 4.12, "7.36e-03"), (20, 7.12, "1.95e-07")]:
        iso = ref.loc[(ref["mode"] == "isotropic") & (ref.d == count)].iloc[0]
        assert round(iso.log10M, 2) == log_m
        assert f"{iso.sup_chi2:.2e}" == supremum
    print(
        ref[ref.d.isin([4, 5, 20, 50])][
            ["d", "mode", "maps", "degree", "log10M", "sup_chi2", "median_ms_per_10000"]
        ].to_string(index=False)
    )
    cert = json.loads((d / "certificates.json").read_text())
    for name, obj in cert["cases"].items():
        if name == "S":
            assert obj["operator"] == "0"
            continue
        assert obj["M"] >= obj["upper"]
        assert all(z["restriction"] == "0" for z in obj["projections"])
    curve = read(d / "angular_retention.csv")
    assert (curve.percent.iloc[[0, 180]] < 1.0e-10).all() and round(
        curve.percent.iloc[-1], 1
    ) == 47.3


def machines(d):
    x = read(d / "smd_runs.csv")
    assert len(x) == 28 * 32 * 4
    m = x.groupby(["T", "machine"])[
        ["windows", "randomized", "observed", "variation", "flipped"]
    ].mean()
    match(
        m.to_numpy(),
        read(d / "smd_hosts.csv").set_index(["T", "machine"]).sort_index().to_numpy(),
    )
    assert not x.duplicated(["machine", "T", "draw"]).any()
    assert x.groupby(["machine", "T"]).size().eq(32).all()
    fits = json.loads((d / "smd_fits.json").read_text())
    assert len(fits) == 28 and set(fits) == set(x.machine)
    expected = {
        64:   (5529, 0.608, 0.084),
        128:  (2755, 0.629, 0.100),
        512:  (688, 0.672, 0.128),
        2048: (157, 0.769, 0.150),
    }
    for length, (windows, mean, sd) in expected.items():
        scores = m.loc[length]
        assert len(scores) == 28 and scores.windows.sum() == windows
        assert round(scores.variation.mean(), 3) == mean
        assert round(scores.variation.std(), 3) == sd
        for machine, row in scores.iterrows():
            assert row.windows == fits[machine]["observations"] // length
    flip_percent = 100 * np.mean([item["observed_flip_rate"] for item in fits.values()])
    assert round(flip_percent, 1) == 3.6
    max_difference = max(item["max_forecast_change"] for item in fits.values())
    assert max_difference < 4e-15
    print(f"SMD reflected fraction {flip_percent:.3f}%, maximum forecast change {max_difference:.3g}")
    print("SMD contrast variation. Average draws within each machine first")
    print(m.groupby("T").variation.agg(["mean", "std"]).round(5).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    results = parser.parse_args().results
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for f in (controls, projected, learned, directions, scale, machines):
        f(results)
    print("All checks passed.")


if __name__ == "__main__":
    main()
