"""Figures S3 and S4. Analytic (D,E) densities and divergence of a rotating input."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scale import gram
from scipy.special import roots_hermitenorm
from triplet import BOUND, basis, move

ETA = 0.95
K = (3, 4, 5)


def coeffs(theta):
    # A(a t,b t,e) = e^4 t^3 a b (a-b) [e^2 - (a+b)te + a b t^2].
    a = (np.cos(theta) + np.sin(theta)) / np.sqrt(2)
    b = (np.cos(theta) - np.sin(theta)) / np.sqrt(2)
    return (ETA / BOUND * a * b * (a - b))[..., None] * np.stack(
        (np.ones_like(a), -a - b, a * b), axis=-1
    )


def compute():
    theta = np.linspace(0.0, 90.0, 361)
    M = np.array([[float(gram(j, k) * gram(9 - j, 9 - k)) for j in K] for k in K])
    a = coeffs(np.deg2rad(theta))
    numerator = np.sum((a @ M) * a, axis=-1)
    # Independent quadrature check of the full-data divergence.
    x, w = roots_hermitenorm(112)
    w /= np.sqrt(2 * np.pi)
    pts = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
    v = (ETA * move(pts)).reshape(len(w), len(w), len(w))
    full = np.einsum("i,j,k,ijk->", w, w, w, v**2, optimize=True)
    assert abs(full - 0.01282668523058) < 5.0e-12
    pct = 100 * numerator / full
    np.testing.assert_allclose(pct[[0, 180]], 0, atol=1.0e-11)
    u = np.linspace(-2.2, 2.2, 501)
    d, e = np.meshgrid(u, u)
    p = np.exp(-(d * d + e * e) / 2) / (2 * np.pi)
    change = sum(basis(k, d) * basis(9 - k, e) * b for k, b in zip(K, a[-1]))
    q = p * (1 + change)
    assert np.min(q) > 0
    np.testing.assert_allclose((q - p)[:, ::-1], p - q, atol=1.0e-13)
    # Marginalize over the independent nominal C for a sign and scale check.
    for h in (47, 145, 250, 375):
        sel = np.linspace(0, 500, 11, dtype=int)
        l, r = np.broadcast_arrays(x[None, :], d[h, sel, None])
        z = np.stack(
            ((l + r) / np.sqrt(2), (l - r) / np.sqrt(2), np.full_like(l, e[h, 0])),
            axis=-1,
        )
        np.testing.assert_allclose(
            change[h, sel],
            ETA * (move(z.reshape(-1, 3)).reshape(l.shape) @ w),
            atol=1e-12,
        )
    return u, p, q, theta, pct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    u, p, q, theta, pct = compute()
    print(
        "retention at 0,45,90 degrees",
        pct[::180],
        "max perturbation",
        np.max(abs(p - q)),
    )
    pd.DataFrame({"degrees": theta, "percent": pct}).to_csv(
        out / "angular_retention.csv", index=False
    )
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
    blue = "#264FA4"
    cmap = LinearSegmentedColormap.from_list(
        "ink", ["#ffffff", "#cce6ee", "#6fa8bc", "#336e8e", "#092e54"]
    )
    sym = LinearSegmentedColormap.from_list(
        "signed", ["#984214", "#dd8c45", "#ffffff", "#5b9abc", "#103c64"]
    )
    fig = plt.figure(figsize=(7,2.44))
    axes = [fig.add_axes([l,.255,.245,.635]) for l in [.073,.384,.695]]
    vmax = np.ceil(max(p.max(),q.max())*100)/100
    lim = np.ceil(np.max(abs(q-p))*100)/100
    for i, (ax, v, title) in enumerate(zip(axes,[p,q,q-p],
        ['Nominal density','PPST density','PPST minus nominal'])):
        a=ax.imshow(v,origin='lower',extent=(u[0],u[-1],u[0],u[-1]),
            vmin=-lim if i==2 else 0,vmax=lim if i==2 else vmax,
            cmap=sym if i==2 else cmap,interpolation='bilinear')
        if i==2:
            ax.contour(u,u,v,levels=[-.015,.015],colors='#19252b',linestyles=['dashed','solid'],linewidths=.78)
        else:
            ax.contour(u,u,v,levels=[.025,.075,.125,.175],colors='white',linewidths=.7)
        ax.set_xticks([-2,0,2])
        ax.set_yticks([-2,0,2])
        if i==0: ax.set_ylabel(r'Residual $E$')
        ax.set_title(title, pad=4.0, fontsize=10.6)
        cax=fig.add_axes([ax.get_position().x0,.091,ax.get_position().width,.035])
        bar=fig.colorbar(a,cax=cax,orientation='horizontal',ticks=[-lim,0,lim] if i==2 else [0,vmax/2,vmax])
        bar.ax.tick_params(labelsize=9.0,pad=1, direction='out', top=False, length=1.9)
    fig.savefig(out/'density.pdf',dpi=340,metadata={'Title':'Densities of the contrast and residual','CreationDate':None})
    plt.close(fig)
    fig = plt.figure(figsize=(7, 1.95))
    ax = fig.add_axes([.089, .238, .897, .704])
    ax.plot(theta, pct, lw=1.15, color=blue, zorder=3)
    ax.set_xticks([0,15,30,45,60,75,90])
    ax.set_yticks([0,10,20,30,40,50],[f'{k}%' for k in range(0,51,10)])
    ax.set_xlabel(r'Angle $\theta$ from the forecast direction (degrees)')
    ax.set_ylabel('Divergence retained')
    ax.set_xlim(-2,92)
    ax.set_ylim(-3,54)
    for i, lab, x, y, align in [
            (0, r'Sum $C$ (0%)', 2, 22, 'left'),
            (180, r'First sensor $U_1$ (0%)', 43, 19, 'center'),
            (360, r'Difference $D$ (47.3%)', 71, 46, 'right')]:
        ax.plot(theta[i],pct[i],marker='o',ms=4.8,markeredgewidth=.4,
                markeredgecolor='white',color='#B73523',zorder=4)
        ax.annotate(lab,xy=(theta[i],pct[i]),xytext=(x,y),ha=align,va='center',
                    fontsize=10.15,
                    arrowprops=dict(arrowstyle='-',lw=.65,color='0.18',shrinkB=3.8,
                                    relpos=((0 if i==0 else .5 if i==180 else 1),.5)))
    fig.savefig(out/'retention.pdf',metadata={'Title':'Divergence retained by a rotating input','CreationDate':None})
    plt.close(fig)


if __name__ == "__main__":
    main()
