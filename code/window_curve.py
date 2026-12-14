"""Replay the Table 2 simulation, computing both LRs on 16 prefixes of each window."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from threadpoolctl import threadpool_limits

import projection_study as ps


def prefix_scores(i, full, direction, pair):
    n = ps.CHUNK
    scores = np.empty((n, 2, 2, 16))
    for label in (0, 1):
        rng = np.random.default_rng([20261212, 208, label, i])
        for j in range(0, n, 4):
            x, values = ps.draw(rng, 4 * max(ps.LENGTHS), label, full)
            reduced = np.column_stack((x[:, :4] @ direction, x[:, 4]))
            for k, changes in enumerate([values, ps.delta(reduced, *pair)]):
                logs = np.log1p(changes).reshape(4, -1)
                for m, t in enumerate(range(512, 8193, 512)):
                    scores[j:j+4, label, k, m] = logs[:, :t].sum(axis=1)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ref = pd.read_csv(args.results / 'four_input.csv',float_precision='round_trip')
    ref = ref.set_index(['T','view'])
    model = ps.compile_constraints(5, 4, 3, ps.constraints([sp.sqrt(2)/2]*4), ps.WIDTH)
    full = ps.coefficients(model, model.normalizer)
    d = ps.DIRECTIONS['B']
    pair = ps.coefficients(ps.projected(model, list(d)), model.normalizer)
    direction = np.array(d, float).ravel()
    assert ps.CHUNK == 64 and ps.N_CHUNKS == 2048 and max(ps.LENGTHS) == 8192
    data = np.empty((ps.N_CHUNKS * ps.CHUNK, 2, 2, 16))
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.threads) as pool:
        def score(i):
            return prefix_scores(i, full, direction, pair)
        data[:ps.CHUNK] = score(0)
        for i, block in enumerate(pool.map(score, range(1, ps.N_CHUNKS)), start=1):
            data[i * ps.CHUNK:(i+1) * ps.CHUNK] = block
            if (i+1) % 256 == 0:
                print((i+1)*ps.CHUNK, 'windows per law', flush=True)
    rows = []
    for m, t in enumerate(range(512,8193,512)):
        for k, view in enumerate(['Full','B']):
            a, lo, hi = ps.ranking_stats(data[:,1,k,m],data[:,0,k,m])
            par = ref.loc[(8192,view)]
            bound = ps.bounds(par.chi2,par.a,t)[-1]
            if t in ps.LENGTHS:
                np.testing.assert_allclose([a,lo,hi,bound],
                    ref.loc[(t,view),['LR','low','high','mixture_bound']].values,
                    rtol=0,atol=1.e-12)
            rows.append((t,view,a,lo,hi,bound))
    table = pd.DataFrame(rows,columns=['T','view','LR','low','high','upper'])
    table.to_csv(args.out/'window_curve.csv', index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
