"""Independent exact root-isolation + interval envelope check for the published Gaussian operators."""

from functools import lru_cache

import mpmath as mp
import numpy as np
import sympy as sp


def ivr(q):
    q = sp.Rational(q)
    return mp.iv.mpf(int(q.p)) / int(q.q)


@lru_cache(None)
def derivative_bound(k, width=sp.Rational(13, 20)):
    x = sp.Symbol("x")
    K = (1 / width**2 - 1) / 2
    polynomial = sp.Poly(
        (-1) ** k * sp.hermite_prob(k, x / width) / width ** (k + 1), x
    )
    stationary = polynomial.diff() - sp.Poly(2 * K * x, x) * polynomial
    intervals = sp.polys.polytools.intervals(stationary, eps=sp.Rational(1, 10**40))
    maximum = mp.iv.mpf(0)
    records = []
    for (a, b), mult in intervals:
        xx = mp.iv.mpf([ivr(a).a, ivr(b).b])
        value = mp.iv.mpf(0)
        for c in polynomial.all_coeffs():
            value = value * xx + ivr(c)
        value = abs(value * mp.iv.exp(-ivr(K) * xx**2))
        if float(value.b) > float(maximum.b):
            maximum = value
        records.append(
            {
                "lo": str(a),
                "hi": str(b),
                "multiplicity": mult,
                "absolute_value_upper": str(value.b),
            }
        )
    upper = float(np.nextafter(float(maximum.b), np.inf))
    return upper, records


def ivexpr(q):
    q = sp.simplify(q)
    if q.is_Rational:
        return ivr(q)
    if q.func == sp.Add:
        return sum((ivexpr(v) for v in q.args), mp.iv.mpf(0))
    if q.func == sp.Mul:
        result = mp.iv.mpf(1)
        for v in q.args:
            result *= ivexpr(v)
        return result
    if q.func == sp.Pow:
        base, exponent = q.args
        return ivexpr(base) ** (
            int(exponent) if exponent.is_Integer else ivexpr(exponent)
        )
    raise TypeError(str(q))
