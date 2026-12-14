"""Reproduce the lagged-sensor study, native graph score, and pooling control."""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from forecasters import (
    DeepAnT,
    FlightADForecast,
    batch_edges,
    ecf,
    gdn,
    get_err_scores,
    reference,
    set_device,
    tensor,
)
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from torch import nn
from triplet import sample

HISTORY = 16
LAG = 4
SEEDS = (101, 202, 303, 404, 505)
KINDS = ("DeepAnT", "FlightAD", "GDN", "Decimate")


class LastInPair(nn.Module):
    """Select the second position of each complete pair instead of its maximum."""

    def forward(self, x):
        return x[:, :, 1::2]


def sequence(rng, n, eta):
    z = sample(rng, n + HISTORY + LAG, eta)
    obs = np.column_stack((z[LAG:, :2], z[:-LAG].sum(1)))
    x = np.lib.stride_tricks.sliding_window_view(obs, HISTORY, axis=0)[:-1]
    return (
        tensor(x.copy()),
        tensor(obs[HISTORY:]),
        z[HISTORY : HISTORY + n].astype("float32"),
    )


def build(kind, edge, seed):
    torch.manual_seed(seed)
    if kind == "GDN":
        return gdn.GDN([edge], 3, dim=64, input_dim=16, topk=2).cuda()
    if kind == "FlightAD":
        return FlightADForecast().cuda()
    model = DeepAnT()
    if kind == "Decimate":
        model.net[2] = LastInPair()
        model.net[5] = LastInPair()
    return model.cuda()


def fit(kind, model, edge, train, valid, filename):
    def predict(x):
        return model(x, edge) if kind == "GDN" else model(x)

    if filename.exists():
        model.load_state_dict(
            torch.load(filename, weights_only=True, map_location="cuda")
        )
        model.eval()
        return predict
    x, y, _ = train
    vx, vy, _ = valid
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    best = float("inf")
    for _ in range(18):
        model.train()
        for ids in torch.randperm(len(x), device="cuda").split(256):
            opt.zero_grad()
            nn.functional.mse_loss(predict(x[ids]), y[ids]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([predict(part)[:, 2] for part in vx.split(512)])
            mse = (pred - vy[:, 2]).square().mean().item()
            if mse < best:
                checkpoint = copy.deepcopy(model.state_dict())
                best = mse
    model.load_state_dict(checkpoint)
    torch.save(checkpoint, filename)
    return predict


def native_gdn(pred, y, check=False):
    """Channel errors, median/IQR per evaluation sequence, then four-step average and max."""
    err = np.abs(pred.astype("float64") - y.astype("float64"))
    q1, med, q3 = np.percentile(np.abs(pred - y), [25, 50, 75], axis=0)
    z = (err - med) / (q3 - q1 + 0.01)
    smoothed = np.zeros_like(z)
    smoothed[3:] = (z[:-3] + z[1:-2] + z[2:-1] + z[3:]) / 4
    if check:
        for j in range(3):
            values = [pred[:, j], y[:, j]]
            expected = get_err_scores(values, values)
            np.testing.assert_allclose(smoothed[:, j], expected, atol=2e-6, rtol=2e-6)
    return smoothed.max(axis=1)


@torch.no_grad()
def views(predict, data):
    x, y, z = data
    pred = torch.cat([predict(part) for part in x.split(512)]).cpu().numpy()
    truth = y.cpu().numpy()
    residual = truth[:, 2] - pred[:, 2]
    return (
        pred,
        truth,
        np.column_stack((z[:, :2], residual)),
        np.column_stack((pred[:, 2], residual)),
    )


def errors(pred, y):
    # All three rules start with exactly the same signed error matrix.
    # The true lag is given by the design and is never fitted on test cases.
    error = y - pred
    aligned = np.column_stack((error[:-LAG, :2], error[LAG:, 2]))
    return dict(
        concurrent=error[LAG:], aligned=aligned, absolute_aligned=np.abs(aligned)
    )


def diagnostic(seed, kind, ref, pred, context):
    z = ref[2].astype(float)
    design = np.column_stack((z[:, :2], np.ones(len(z))))
    fit = np.linalg.lstsq(design, pred[:, 2], rcond=None)[0]
    remainder = pred[:, 2] - design @ fit
    contrast = (z[:, 0] - z[:, 1]) / np.sqrt(2)
    return dict(
        seed=seed,
        kind=kind,
        resid_mse=np.mean(context[:, 2] ** 2),
        input_unexplained_rmse=np.sqrt(np.mean(remainder**2)),
        contrast_corr=np.corrcoef(contrast, pred[:, 2])[0, 1],
        loading1=fit[0],
        loading2=fit[1],
    )


def experiment(args, seed):
    rng = np.random.default_rng([seed, 8115])
    train, valid = sequence(rng, 30000, 0), sequence(rng, 6000, 0)
    edge = torch.tensor(
        [[i, j] for i in range(3) for j in range(3) if i != j], device="cuda"
    ).T.contiguous()
    predictions = {}
    for kind in KINDS:
        model = build(kind, edge, seed)
        path = args.weights / f"{kind}_{seed}.pt"
        predictions[kind] = fit(kind, model, edge, train, valid, path)
    ref = sequence(rng, 32768, 0)
    banks = {}
    diagnostics = []
    for kind, predict in predictions.items():
        pred, y, context, pair = views(predict, ref)
        if kind == "GDN":
            error_banks = {
                name: reference(val, 0) for name, val in errors(pred, y).items()
            }
        diagnostics.append(diagnostic(seed, kind, ref, pred, context))
        banks[kind] = (reference(context, 0), reference(pair, 2))
    true_bank = reference(ref[2], 0)
    rows = []
    for length in (2048, 8192):
        for group, eta in [
            ("calibration", 0),
            ("normal", 0),
            ("null_repeat", 0),
            ("anomaly", 0.95),
        ]:
            for index in range(64):
                if length != 8192 or group not in ("normal", "anomaly"):
                    sample(rng, length + HISTORY + LAG, eta)
                    continue
                data = sequence(rng, length, eta)
                record = dict(
                    seed=seed,
                    group=group,
                    window=index,
                    true_ecf=ecf(data[2], true_bank),
                )
                for kind, predict in predictions.items():
                    pred, y, context, pair = views(predict, data)
                    record[kind + "_context"] = ecf(context, banks[kind][0])
                    record[kind + "_forecast"] = ecf(pair, banks[kind][1])
                    if kind == "GDN":
                        for name, val in errors(pred, y).items():
                            record["GDN_errors_" + name] = ecf(val, error_banks[name])
                        gn = native_gdn(pred, y, index == 0)
                        record["GDN_native_max"] = gn.max()
                        record["GDN_native_mean"] = gn.mean()
                        record["GDN_all_abs_max"] = np.abs(pred - y).max()
                    if kind == "DeepAnT":
                        norm = np.linalg.norm(pred - y, axis=1)
                        record["DeepAnT_norm_max"] = norm.max()
                        record["DeepAnT_norm_mean"] = norm.mean()
                rows.append(record)
    return pd.DataFrame(diagnostics), pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    args.weights.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_device(torch.device("cuda"))
    gdn.get_batch_edge_index = batch_edges
    all_runs = []
    for seed in SEEDS:
        diagnostic_file = args.out / f"model_diagnostics_{seed}.csv"
        score_file = args.out / f"model_scores_{seed}.csv"
        if not (diagnostic_file.exists() and score_file.exists()):
            diagnostics, scores = experiment(args, seed)
            diagnostics.to_csv(diagnostic_file, index=False)
            scores.to_csv(score_file, index=False)
        scores = pd.read_csv(score_file)
        stats = {
            k: roc_auc_score(scores.group == "anomaly", scores[k])
            for k in scores.columns[3:]
        }
        stats["seed"] = seed
        for model in KINDS:
            stats[model + "_gain"] = (
                stats[model + "_context"] - stats[model + "_forecast"]
            )
        all_runs.append(stats)
        print("Completed run", seed, flush=True)
    table = pd.DataFrame(all_runs).set_index("seed")
    table.to_csv(args.out / "neural_summary.csv")
    print(table.agg(["mean", "std"]).T)
    diags = pd.concat(
        pd.read_csv(args.out / f"model_diagnostics_{seed}.csv") for seed in SEEDS
    )
    print(diags.groupby("kind").mean().to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
