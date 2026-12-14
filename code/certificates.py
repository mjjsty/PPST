"""Verify the exact projection equations and enclosures for the paper's operators."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp
from directions import ANGLES
from envelopes import derivative_bound, ivexpr
from moments import constraints, exact_unnormalized_L2, projected
from projection_compiler import Compiled, compile_constraints, restrict, specs
from projection_study import DIRECTIONS
from triplet import BOUND, move


@lru_cache(None)
def limit(k):
    return derivative_bound(k)[0]


def check(m, maps=(), conditional_order=None):
    total = mp.iv.mpf(0)
    eqs = []
    for spec in maps:
        g, _ = restrict(m.operator, m.variables, spec["matrix"])
        assert sp.simplify(g) == 0
        eqs.append(
            dict(
                name=spec["name"],
                matrix=[[str(v) for v in row] for row in spec["matrix"]],
                restriction="0",
            )
        )
    assert m.width == 0.65
    if conditional_order is not None:
        assert min(order[m.target] for _, order in m.terms) > conditional_order
    for coeff, orders in m.terms:
        v = abs(ivexpr(coeff))
        for order in orders:
            v *= mp.iv.mpf(limit(order))
        total += v
    upper = float(np.nextafter(float(total.b), np.inf))
    assert m.normalizer >= upper
    return dict(
        operator=sp.sstr(sp.factor(m.operator)),
        degree=int(sp.Poly(m.operator, *m.variables).total_degree()),
        conditional_order=conditional_order,
        projections=eqs,
        upper=upper,
        M=float(m.normalizer),
        integral=str(exact_unnormalized_L2(m)),
    )


def operator_like(original, op):
    poly = sp.Poly(op, *original.variables)
    return Compiled(
        original.dimension,
        original.target,
        original.width,
        poly.as_expr(),
        original.variables,
        [(c, k) for k, c in poly.terms()],
        [],
        [],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    mp.iv.dps = 75
    maps = specs(1, 1, True)
    base = compile_constraints(3, 2, 3, maps)
    x, y, e = base.variables
    A = e**4 * x * y * (x - e) * (y - e) * (x - y)
    assert sp.expand(base.operator + A) == 0
    three = operator_like(base, A)
    assert np.isclose(three.normalizer, BOUND, rtol=1.0e-14)
    points = np.random.default_rng(1083).normal(size=(8192, 3))
    np.testing.assert_allclose(move(points), three.move(points), atol=2.0e-15)
    np.testing.assert_allclose(move(points), -base.move(points), atol=2.0e-15)
    per_case = {
        "Table 1 PPST and neural study": check(three, maps, 3),
        "autoregression": check(base, maps, 3),
        "even Fourier": check(operator_like(base, -e * A), maps, 3),
    }
    c = projected(three, [sp.sqrt(2) / 2] * 2)
    d = projected(three, [sp.sqrt(2) / 2, -sp.sqrt(2) / 2])
    assert c is None
    per_case["Figures S3 and S4 contrast"] = check(d)
    m5 = constraints([sp.sqrt(2) / 2] * 4)
    five = compile_constraints(5, 4, 3, m5)
    *v, e = five.variables
    A5 = e**4 * (v[1] - v[0]) * sp.prod(u * (e - u * sp.sqrt(2)) for u in v)
    assert sp.expand(five.operator - A5) == 0
    per_case["Table 2"] = check(five, m5, 3)
    for name, direction in DIRECTIONS.items():
        assert sp.simplify(direction.dot(direction)) == 1 and sum(direction) == 0
        part = projected(five, list(direction))
        if part is None:
            assert name == "S"
            per_case[name] = dict(operator="0", chi2=0.0, a=0.0)
            continue
        check_part = check(part)
        bound = 0.95 * part.normalizer / five.normalizer
        assert bound <= dict(B=0.03262, H=0.00856)[name]
        check_part.update(
            a=bound,
            chi2=0.95**2 * float(exact_unnormalized_L2(part)) / five.normalizer**2,
        )
        per_case[name] = check_part
    for angle in ANGLES:
        w = np.sqrt(2) * np.array(
            [np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))]
        )
        maps = specs(*w, True)
        case = compile_constraints(3, 2, 3, maps)
        per_case["Direction " + str(angle)] = check(case, maps, 3)
    max_order = max(max(orders) for _, orders in five.terms)
    # Include higher derivative orders introduced by projecting a multivariate monomial.
    max_order = max(max_order, 13)
    root_bounds = {
        k: dict(upper=limit(k), stationary=derivative_bound(k)[1])
        for k in range(max_order + 1)
    }
    report = dict(
        convention="A and -A are distinguished. The sign of a kernel direction can be chosen freely.",
        width="13/20",
        root_enclosures=root_bounds,
        cases=per_case,
    )
    (args.out / "certificates.json").write_text(json.dumps(report, indent=2))
    print(len(per_case), "operator and projection checks passed")
    print(
        sum(len(c.get("projections", [])) for c in per_case.values()),
        "exact zero restrictions",
    )


if __name__ == "__main__":
    main()
