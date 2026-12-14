"""Small CPU example. Specify a joint input, sample a change and bound a second view."""

import math

import numpy as np
import sympy as sp
from moments import exact_unnormalized_L2, projected
from projection_compiler import compile_constraints, specs


def main():
    # The joint input stacks the forecast (1,1,0) and the residual (0,0,1).
    # specs adds the three observed pairs and both predictor-innovation pairs.
    model = compile_constraints(
        dimension=3,
        target=2,
        moment_order=3,
        projections=specs(1, 1, parents=True),
        width=0.65,
    )
    print("Operator", sp.factor(model.operator))
    print("Six restriction checks", model.certificates)
    # The arbitrary kernel orientation in this call gives minus Eq. (2).
    # Reverse eta to sample the same signed alternative as in the main example.
    eta = -0.95
    z = model.sample(np.random.default_rng(1391), 10000, eta)
    sensors = np.column_stack((z[:, :2], z.sum(1)))
    print("Simulated sensor matrix", sensors.shape)
    c = sp.sqrt(2) / 2
    assert projected(model, [c, c]) is None
    print("Forecast and residual. AUROC = 0.5. Power at size 0.05 = 0.05.")
    # An additional example away from an exact zero, using an orthogonal contrast.
    d = projected(model, [c, -c])
    full = eta**2 * float(exact_unnormalized_L2(model)) / model.normalizer**2
    div = eta**2 * float(exact_unnormalized_L2(d)) / model.normalizer**2
    print("Divergence retained by contrast and innovation", div / full)
    assert round(100 * div / full, 1) == 47.3
    a = min(abs(eta), abs(eta) * d.normalizer / model.normalizer)
    alpha = 0.05
    for t in (8, 32, 128):
        max_auc = min(1.0, 0.5 + math.sqrt(t * div * math.atanh(a) / (12 * a)))
        max_power = min(
            1.0,
            alpha + math.sqrt(alpha * (1 - alpha) * math.expm1(t * math.log1p(div))),
        )
        print("T", t, "AUROC upper bound", max_auc, "Power upper bound", max_power)


if __name__ == "__main__":
    main()
