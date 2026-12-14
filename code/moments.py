"""Projected Gaussian derivatives and Gaussian moment integrals for PPST."""

from functools import lru_cache

import numpy as np
import sympy as sp
from projection_compiler import Compiled


@lru_cache(None)
def gram_rational(j, k, width):
    x = sp.Symbol("x")
    s = sp.Rational(width)
    v2 = s * s / (2 - s * s)
    a = (-1) ** j * sp.hermite_prob(j, x / s) / s ** (j + 1)
    b = (-1) ** k * sp.hermite_prob(k, x / s) / s ** (k + 1)
    poly = sp.Poly(sp.expand(a * b), x)
    result = sp.Integer(0)
    for (degree,), coefficient in poly.terms():
        if degree % 2 == 0:
            result += coefficient * sp.factorial2(degree - 1) * v2 ** (degree // 2)
    return result


def exact_unnormalized_L2(model):
    s = sp.Rational(str(model.width))
    v = sp.sqrt(s * s / (2 - s * s))
    total = sp.Integer(0)
    for c, orders in model.terms:
        for d, other in model.terms:
            term = c * d
            for j, k in zip(orders, other):
                term *= gram_rational(j, k, str(model.width))
            total += term
    return sp.simplify(v**model.dimension * total)


def projected(model, direction):
    n = model.dimension - 1
    t = sp.symbols("a b")
    replace = {model.variables[j]: direction[j] * t[0] for j in range(n)}
    replace[model.variables[-1]] = t[1]
    op = sp.expand(model.operator.subs(replace, simultaneous=True))
    op = sp.Poly(op, *t)
    terms = [(c, orders) for orders, c in op.terms() if c != 0]
    if not terms:
        return None
    return Compiled(2, 1, model.width, op.as_expr(), t, terms, [], [])


def constraints(w):
    n = len(w)
    d = n + 1
    raw = np.eye(d, dtype=object)
    raw[-1] = list(w) + [1]
    spec = []
    for j in range(d):
        spec.append(
            {
                "name": "raw_sensor_all_except_" + str(j),
                "matrix": np.delete(raw, j, axis=0).tolist(),
            }
        )
    spec.append(
        {"name": "issued_forecast_innovation", "matrix": [list(w) + [0], [0] * n + [1]]}
    )
    for j in range(n):
        spec.append(
            {
                "name": "latent_all_except_parent_" + str(j),
                "matrix": np.delete(np.eye(d), j, axis=0).tolist(),
            }
        )
    return spec
