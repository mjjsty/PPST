"""Figure 1. PPST upper bound and LR estimates across nested window lengths."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def make(folder, out):
    study = pd.read_csv(folder/'window_curve.csv', float_precision='round_trip').pivot(
        index='T', columns='view')
    tab = pd.read_csv(folder/'four_input.csv', float_precision='round_trip')
    restricted = tab.loc[tab.view == 'B'].iloc[-1]
    full = study.LR.Full.to_numpy()
    reduced = study.LR.B.to_numpy()
    steps = study.index.to_numpy()
    assert np.array_equal(steps, np.arange(512, 8193, 512))
    grid = np.arange(1,8193)
    k = np.arctanh(restricted.a) / restricted.a
    bound = 0.5 + np.sqrt(grid * k * restricted.chi2/12)
    np.testing.assert_allclose(bound[steps-1], study.upper.B, rtol=0, atol=1e-12)
    for row in tab.query("view == 'B' or view == 'Full'").itertuples():
        np.testing.assert_allclose(study.LR.loc[row.T,row.view],row.LR,rtol=0,atol=1.e-12)
    assert study.low.Full.iloc[0] > bound[-1]
    assert bound[-1] < .604
    assert np.max(abs(reduced - bound[steps - 1])) < .003
    print('Max absolute discrepancy between a projected LR estimate and the ceiling:',
          np.max(abs(reduced - bound[steps - 1])))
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
    ink = '#161616'
    theory = '#264FA4'
    obs = '#B73523'
    time_ticks = [512,2048,4096,6144,8192]
    fig = plt.figure(figsize=(7,2.1))
    ax = fig.add_axes([.071,.223,.915,.731])
    ax.set_ylim(.466, 1.026)
    ax.set_xlim(128, 8576)
    ax.set_xticks(time_ticks)
    ax.set_yticks([.5,.6,.7,.8,.9,1.0])
    ax.set_ylabel('AUROC')
    ax.set_xlabel(r'Window length $T$')
    ax.axhline(.5,ls=(0,(3,2.4)),color='0.45',lw=.62,zorder=1)
    ax.plot(steps,full,ls='none',marker='D',ms=3.85,mew=.75,mfc='white',mec=ink,
            label='Full data (LR)',zorder=4)
    ax.plot(steps,reduced,ls='none',marker='o',ms=4.8,mew=.55,
            mec='white',mfc=obs,label='Restricted input (LR)',zorder=4)
    ax.plot(grid,bound,lw=1.1,color=theory,zorder=2,label='PPST upper bound')
    ax.legend(loc='center right',bbox_to_anchor=(.964,.492),fontsize=10.05,
              borderaxespad=0,labelspacing=.27)
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/'projection.pdf',metadata={'Title':'Window length and the PPST bound','CreationDate':None})
    fig.savefig(out/'projection.png',dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    make(args.results,args.out)
