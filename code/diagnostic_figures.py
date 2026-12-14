"""Supplementary figures from frozen run and machine-level estimates."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#264FA4"
RED = "#B73523"


def save(fig, path, title):
    fig.savefig(path, metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def lags(folder, out):
    frame = pd.read_csv(folder / "lag.csv")
    x = np.arange(17)
    y = frame[["lag_" + str(k) for k in x]].to_numpy()
    fig = plt.figure(figsize=(7, 1.96))
    ax = fig.add_axes([.071, .229, .915, .723])
    assert frame.estimate.eq(4).all()
    ax.axhline(.5,ls=(0,(3,2.4)),color='0.45',lw=.62,zorder=1)
    ax.scatter(
        (x[None, :] + np.linspace(-0.19, 0.19, 5)[:, None]).ravel(),
        y.ravel(), s=9, marker='o', facecolor='white', edgecolors='#353535',
        linewidths=.6, label='Individual runs', zorder=2,
    )
    ax.plot(x, y.mean(0), marker="o", ms=4.2, color=BLUE, lw=1.05,
            markeredgewidth=.4, markeredgecolor='white', label="Mean AUROC", zorder=3)
    ax.plot(4, y.mean(0)[4], marker="o", ms=5.5, color=RED,
            markeredgewidth=.45, markeredgecolor='white', zorder=4)
    ax.annotate("Lag selected on nominal data", xy=(4.2, y.mean(0)[4]),
                xytext=(5.55, .845), ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=.65, color='#202020'))
    ax.set_xticks(x)
    ax.set_yticks([.3, .4, .5, .6, .7, .8, .9, 1.])
    ax.set_ylim(.27, 1.04)
    ax.set_xlim(-.48, 16.48)
    ax.set_ylabel("AUROC")
    ax.set_xlabel("Lag applied to the two predictor errors (steps)")
    ax.legend(loc="upper right",bbox_to_anchor=(.98,.96))
    save(fig, out / "lag_profile.pdf", "GDN residual alignment on fixed target times")


def machines(folder, out):
    runs = pd.read_csv(folder / "smd_runs.csv").query("T == 128")
    assert not runs.duplicated(["machine", "draw"]).any()
    m = runs.groupby("machine").variation.agg(["mean", "std", "count"])
    assert len(m) == 28 and m["count"].eq(32).all()
    order = sorted(m.index, key=lambda t: tuple(map(int, t.split("-")[1:])))
    m = m.loc[order]
    x = np.arange(len(m))
    with plt.rc_context({
        "font.family": "STIXGeneral",
        "font.size": 10,
        "axes.spines.right": True,
        "axes.spines.top": True,
    }):
        fig, ax = plt.subplots(figsize=(7, 2.0))
        fig.subplots_adjust(left=.071, right=.986, bottom=.298, top=.947)
        ax.axhline(0.5, ls=(0, (3, 2.4)), lw=.62, color="0.45")
        ax.errorbar(
            x, m["mean"], yerr=m["std"], fmt="o", markersize=3.6,
            color=BLUE, ecolor="0.15", elinewidth=0.8, capsize=2.3,
            markeredgewidth=0.7,
        )
        ax.set_xticks(x, [name.removeprefix("machine-") for name in order],
                      rotation=50, fontsize=9)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
        ax.set_ylim(0.47, 0.923)
        ax.set_xlim(-0.7, len(m) - 0.3)
        ax.tick_params(direction="in", top=True, right=True)
        ax.set_ylabel("AUROC")
        ax.set_xlabel("SMD machine", labelpad=2)
        save(fig, out / "machine_scores.pdf", "Contrast variation on 28 SMD machines")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({
        'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
        'pdf.fonttype': 42, 'font.size': 10, 'axes.labelsize': 10.8,
        'axes.linewidth': 0.55, 'axes.edgecolor': '#202020',
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.major.size': 3.2, 'ytick.major.size': 3.2,
        'xtick.major.width': 0.55, 'ytick.major.width': 0.55,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'xtick.major.pad': 3, 'ytick.major.pad': 3,
        'xtick.top': True, 'ytick.right': True, 'axes.labelpad': 2.4,
        'legend.frameon': False, 'legend.fontsize': 9.8,
        'legend.handlelength': 1.65, 'legend.handletextpad': 0.48,
        'legend.borderaxespad': 0.4, 'legend.columnspacing': 1.65,
        'legend.labelspacing': 0.23,
    })
    lags(args.results, args.out)
    machines(args.results, args.out)


if __name__ == "__main__":
    main()
