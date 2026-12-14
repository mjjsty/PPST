"""PPST polynomial construction and Gaussian rejection sampler."""

from dataclasses import dataclass

import numpy as np
import sympy as sp
from numpy.polynomial import Polynomial as Poly
from numpy.polynomial.hermite_e import HermiteE


@dataclass
class Compiled:
    dimension: int
    target: int
    width: float
    operator: object
    variables: tuple
    terms: list
    certificates: list
    factors: list

    def __post_init__(self):
        if not 0 < self.width < 1:
            raise ValueError("Narrow Gaussian width must be in (0,1)")
        self.K = (1 / self.width**2 - 1) / 2
        maximum = max(max(order) for coeff, order in self.terms)
        self.polynomials = []
        self.bounds = []
        for k in range(maximum + 1):
            hp = HermiteE.basis(k).convert(kind=Poly)
            p = Poly(
                [
                    c * (-1) ** k / self.width ** (k + 1 + i)
                    for i, c in enumerate(hp.coef)
                ]
            )
            roots = (p.deriv() - Poly([0, 2 * self.K]) * p).roots()
            xx = np.r_[0, roots[abs(roots.imag) < 1e-8].real]
            bound = float(abs(p(xx) * np.exp(-self.K * xx**2)).max()) * (1 + 1e-12)
            self.polynomials.append(p)
            self.bounds.append(bound)
        self.normalizer = sum(
            abs(float(coeff)) * np.prod([self.bounds[k] for k in order])
            for coeff, order in self.terms
        )

    def move(self, x):
        x = np.asarray(x)
        N = len(x)
        cache = {}
        out = np.zeros(N)
        for coeff, orders in self.terms:
            term = np.full(N, float(coeff) / self.normalizer)
            for j, k in enumerate(orders):
                if (j, k) not in cache:
                    cache[j, k] = self.polynomials[k](x[:, j]) * np.exp(
                        -self.K * x[:, j] ** 2
                    )
                term *= cache[j, k]
            out += term
        return out

    def sample(self, rng, n, eta):
        if not abs(eta) < 1:
            raise ValueError("Strict positivity requires |eta| < 1")
        if eta == 0:
            return rng.normal(size=(n, self.dimension))
        parts = []
        have = 0
        while have < n:
            N = int((n - have) * (1 + abs(eta)) * 1.02) + 64
            x = rng.normal(size=(N, self.dimension))
            l = self.move(x)
            if abs(l).max() > 1 + 1e-9:
                raise ArithmeticError("Computed bound violated")
            keep = rng.random(N) < (1 + eta * l) / (1 + abs(eta))
            parts.append(x[keep])
            have += int(keep.sum())
        return np.concatenate(parts)[:n]

    def as_dict(self):
        return {
            "dimension": self.dimension,
            "target_coordinate": self.target,
            "width": self.width,
            "operator": str(self.operator),
            "total_order": int(sp.Poly(self.operator, *self.variables).total_degree()),
            "terms": [
                {"coefficient": str(c), "orders": list(o)} for c, o in self.terms
            ],
            "projection_certificates": self.certificates,
            "added_tangent_factors": self.factors,
            "normalizer_triangle_bound": float(self.normalizer),
            "one_dimensional_bounds": self.bounds,
            "scope": "Standard Gaussian latent coordinates. Exact identities for supplied maps. For published parameter values, certificates.py checks numerical envelopes against independent interval upper bounds.",
        }


def restrict(poly, variables, matrix):
    mat = sp.Matrix(
        [
            [
                x
                if isinstance(x, sp.Expr) and not x.has(sp.Float)
                else sp.Rational(str(x))
                for x in row
            ]
            for row in matrix
        ]
    )
    if mat.cols != len(variables):
        raise ValueError("Projection column count must match dimension")
    s = sp.symbols("s0:" + str(mat.rows))
    replacement = {
        variables[j]: sum(mat[i, j] * s[i] for i in range(mat.rows))
        for j in range(mat.cols)
    }
    return sp.expand(poly.subs(replacement, simultaneous=True)), mat


def compile_constraints(dimension, target, moment_order, projections, width=0.65):
    if not isinstance(dimension, int) or dimension < 1:
        raise ValueError("Dimension must be a positive integer")
    if not isinstance(target, int) or not 0 <= target < dimension:
        raise ValueError("Target index outside dimension")
    if not isinstance(moment_order, int) or moment_order < 0:
        raise ValueError("Moment order must be a nonnegative integer")
    if not 0 < width < 1:
        raise ValueError("Width must be in(0,1)")
    projections = list(projections)
    variables = sp.symbols("t0:" + str(dimension))
    operator = variables[target] ** (moment_order + 1)
    factors = []
    for spec in projections:
        r, mat = restrict(operator, variables, spec["matrix"])
        if mat.cols != dimension or mat.rank() >= dimension:
            raise ValueError("Each preserved projection must have a nonempty kernel")
        if r == 0:
            continue
        vec = mat.nullspace()[0]
        factor = sum(vec[j] * variables[j] for j in range(dimension))
        operator = sp.expand(operator * factor)
        factors.append(
            {
                "projection": spec["name"],
                "direction": [str(x) for x in vec],
                "factor": str(factor),
            }
        )
    if sp.Poly(operator, *variables).total_degree() % 2 == 0:
        operator = sp.expand(operator * variables[target])
        factors.append(
            {"purpose": "central odd parity", "factor": str(variables[target])}
        )
    certificates = []
    for spec in projections:
        r, _ = restrict(operator, variables, spec["matrix"])
        assert r == 0
        certificates.append(
            {
                "name": spec["name"],
                "restricted_fourier_polynomial": str(r),
                "exact": True,
            }
        )
    terms = [(coeff, order) for order, coeff in sp.Poly(operator, *variables).terms()]
    assert terms and min(order[target] for coeff, order in terms) >= moment_order + 1
    return Compiled(
        dimension, target, width, operator, variables, terms, certificates, factors
    )


def specs(a=1, b=1, parents=False):
    p = [
        {"name": "raw_parent_pair", "matrix": [[1, 0, 0], [0, 1, 0]]},
        {"name": "raw_parent1_target", "matrix": [[1, 0, 0], [a, b, 1]]},
        {"name": "raw_parent2_target", "matrix": [[0, 1, 0], [a, b, 1]]},
        {"name": "forecast_mean_innovation", "matrix": [[a, b, 0], [0, 0, 1]]},
    ]
    if parents:
        p += [
            {"name": "parent1_innovation", "matrix": [[1, 0, 0], [0, 0, 1]]},
            {"name": "parent2_innovation", "matrix": [[0, 1, 0], [0, 0, 1]]},
        ]
    return p
