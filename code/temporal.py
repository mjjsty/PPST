"""Independent windows of autoregressive observations with latent PPST innovations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from projection_compiler import compile_constraints, specs
from scipy.signal import lfilter
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score

SEED = 20261029
BURN = 128
LAG = 3
AR = (0.7, -0.4, 0.6)
EDGES = ndtri(np.arange(1, 8) / 8)


def observe(latent, pre):
    n = len(latent)
    u, v, e = latent.T
    x = lfilter([1.0], [1.0, -AR[0]], u)
    z = lfilter([1.0], [1.0, -AR[1]], v)
    vsum = u + v + e
    innov = np.r_[pre, vsum[:-LAG]]
    y = lfilter([1.0], [1.0, -AR[2]], innov)
    # Reconstruct every scored quantity from observed histories, not hidden innovations.
    t = np.arange(BURN, n)
    px = AR[0] * x[t - 1]
    pz = AR[1] * z[t - 1]
    cx = x[t - LAG] - AR[0] * x[t - LAG - 1]
    cz = z[t - LAG] - AR[1] * z[t - LAG - 1]
    target_self = AR[2] * y[t - 1]
    target_joint = target_self + cx + cz
    err = y[t] - target_joint
    selferr = y[t] - target_self
    return {
        "x": x[t],
        "z": z[t],
        "y": y[t],
        "ux": x[t] - px,
        "uz": z[t] - pz,
        "C": cx + cz,
        "D": (cx - cz) / 2**0.5,
        "E": err,
        "V": selferr,
        "forecast": target_joint,
    }


def chi(a, b):
    c = np.bincount(a * 8 + b, minlength=64).reshape(8, 8)
    ex = c.sum(1)[:, None] * c.sum(0)[None, :] / len(a)
    return float(((c - ex) ** 2 / (ex + 1e-8)).sum())


def scores(o):
    vf = 2 + AR[2] ** 2 * 3 / (1 - AR[2] ** 2)
    bins = np.searchsorted(EDGES, o["E"])
    return {
        name: chi(np.searchsorted(EDGES, x), bins)
        for name, x in [
            ("issued_forecast_innovation", o["forecast"] / np.sqrt(vf)),
            ("forecast_orthogonal_innovation", o["D"]),
        ]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(SEED + 3701)
    model = compile_constraints(3, 2, 3, specs(1, 1, True))
    rows = []
    for T in (512, 2048, 8192):
        for label, eta in (("calibration", 0), ("normal", 0), ("anomaly", 0.95)):
            for idx in range(128):
                latent = model.sample(rng, T + BURN, eta)
                pre = rng.normal(size=LAG)
                o = observe(latent, pre)
                np.testing.assert_allclose(
                    o["E"], latent[BURN - LAG : -LAG, -1], atol=1.0e-13
                )
                rows.append(dict(length=T, group=label, window=idx, **scores(o)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "ar_windows.csv", index=False)
    report = []
    for length, frame in df.query("group!='calibration'").groupby("length"):
        for col in df.columns[3:]:
            report.append(
                dict(
                    length=length,
                    method=col,
                    auroc=roc_auc_score(frame.group == "anomaly", frame[col]),
                )
            )
    pd.DataFrame(report).to_csv(out / "ar.csv", index=False)
    print(pd.DataFrame(report))


if __name__ == "__main__":
    main()
