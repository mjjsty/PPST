"""Alignment within an unchanged GDN error window.

The lag is selected from nominal training sensor correlations. All 17
comparisons use the same target times, the same signed errors and an ECF
bank with the same frequencies. Each lag uses its own nominal moments.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from forecasters import batch_edges, ecf, gdn, reference, set_device
from neural_study import HISTORY, LAG, SEEDS, build, fit, native_gdn, sequence, views
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from triplet import sample

LAGS = tuple(range(HISTORY + 1))


def choose_lag(train):
    values = train[1].cpu().numpy().astype("float64")
    y = values[HISTORY:, 2]
    strength = []
    for lag in LAGS:
        u = values[HISTORY - lag : len(values) - lag, :2]
        r = np.corrcoef(u.T, y)[2, :2]
        strength.append(float(r @ r))
    return np.array(strength)


def triple(errors, k):
    return np.column_stack(
        (errors[HISTORY - k : len(errors) - k, :2], errors[HISTORY:, 2])
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_device(torch.device("cuda"))
    gdn.get_batch_edge_index = batch_edges
    edge = torch.tensor(
        [[i, j] for i in range(3) for j in range(3) if i != j], device="cuda"
    ).T.contiguous()
    runs = []
    records = []
    for seed in SEEDS:
        rng = np.random.default_rng([seed, 8115])
        train, valid = sequence(rng, 30000, 0), sequence(rng, 6000, 0)
        strengths = choose_lag(train)
        estimated = int(np.argmax(strengths))
        model = build("GDN", edge, seed)
        path = args.weights / f"GDN_{seed}.pt"
        if not path.exists():
            raise FileNotFoundError("Run neural_study.py before the lag study")
        predict = fit("GDN", model, edge, train, valid, path)
        nominal = sequence(rng, 32768, 0)
        p, y, _, _ = views(predict, nominal)
        banks = [reference(triple(y - p, lag), 0) for lag in LAGS]
        mag = reference(np.abs(triple(y - p, estimated)), 0)
        # Reproduce the original data streams across lengths and classes.
        scores = []
        for t in (2048, 8192):
            for group, eta in [
                ("calibration", 0),
                ("normal", 0),
                ("null_repeat", 0),
                ("anomaly", 0.95),
            ]:
                for index in range(64):
                    if t != 8192 or group not in ("normal", "anomaly"):
                        sample(rng, t + HISTORY + LAG, eta)
                        continue
                    data = sequence(rng, t, eta)
                    p, y, _, _ = views(predict, data)
                    record = dict(seed=seed, group=group, window=index)
                    for lag in LAGS:
                        record["lag_" + str(lag)] = ecf(triple(y - p, lag), banks[lag])
                    record["absolute"] = ecf(np.abs(triple(y - p, estimated)), mag)
                    record["native"] = native_gdn(p, y).max()
                    record["selected"] = record["lag_" + str(estimated)]
                    scores.append(record)
        df = pd.DataFrame(scores)
        records.append(df)
        stats = {k: roc_auc_score(df.group == "anomaly", df[k]) for k in df.columns[3:]}
        stats.update(
            seed=seed, estimate=estimated, gain=stats["selected"] - stats["lag_0"]
        )
        stats.update({"nominal_" + str(i): v for i, v in enumerate(strengths)})
        print(
            seed,
            estimated,
            stats["lag_0"],
            stats["selected"],
            stats["gain"],
            flush=True,
        )
        runs.append(stats)
    all_scores = pd.concat(records)
    all_scores.to_csv(args.out / "lag_windows.csv.gz", index=False)
    summary = pd.DataFrame(runs)
    summary.to_csv(args.out / "lag.csv", index=False)
    print(
        summary[["lag_0", "selected", "absolute", "native", "gain"]].agg(
            ["mean", "std"]
        )
    )
    print(summary[["lag_" + str(i) for i in LAGS]].mean())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
