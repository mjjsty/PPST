"""Three-sensor PPST sampler with the sign, strength and RNG batching used in Table 1."""

import numpy as np
from numpy.polynomial import Polynomial as Poly
from numpy.polynomial.hermite_e import HermiteE

S = 0.65
K = (1 / S**2 - 1) / 2


def makepoly(k):
    h = HermiteE.basis(k).convert(kind=Poly)
    return Poly([c * (-1) ** k / S ** (k + 1 + i) for i, c in enumerate(h.coef)])


P = [makepoly(i) for i in range(7)]


def bound(p):
    roots = (p.deriv() - Poly([0, 2 * K]) * p).roots()
    xx = np.r_[0, roots[np.abs(roots.imag) < 1e-8].real]
    return max(abs(p(xx) * np.exp(-K * xx**2))) * (1 + 1e-12)


M = [bound(p) for p in P]


def basis(k, x):
    return P[k](x) * np.exp(-K * x * x)


TERMS = [
    (1, 2, 1, 4),
    (-1, 1, 2, 4),
    (-1, 2, 0, 5),
    (1, 0, 2, 5),
    (1, 1, 0, 6),
    (-1, 0, 1, 6),
]
TERMS_B = [(sgn, a + 1, b + 1, c) for sgn, a, b, c in TERMS]
BOUND = 2 * (M[3] * M[2] * M[4] + M[3] * M[1] * M[5] + M[2] * M[1] * M[6])


def move(x):
    u, v, e = x.T
    return (
        sum(s * basis(a, u) * basis(b, v) * basis(c, e) for s, a, b, c in TERMS_B)
        / BOUND
    )


def sample(rng, N, eta):
    out = []
    have = 0
    while have < N:
        n = int((N - have) * (1 + abs(eta)) * 1.03) + 64
        x = rng.normal(size=(n, 3))
        p = move(x)
        assert abs(p).max() < 1 + 1e-9
        take = rng.random(n) < (1 + eta * p) / (1 + abs(eta))
        out.append(x[take])
        have += int(take.sum())
    return np.concatenate(out)[:N]
