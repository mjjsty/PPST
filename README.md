# Projection-Preserving Stress Test (PPST)

**When an anomaly detector misses a change in sensor dependence, could a different score recover it from the same readings?**

PPST constructs a change that preserves the distribution of a specified linear input. It then quantifies what a detector can recover from that input. If the entire input window has the same law in both regimes, every score has population AUROC 0.5. If some signal remains, the projected divergence gives upper bounds on AUROC and detection power.

This repository accompanies *Evaluating Anomaly Detectors under Changes in Sensor Dependence with the Projection-Preserving Stress Test (PPST)* by **Roman Pakhomov and Grigory Demidov**, accepted at the ASTAD workshop at AAAI 2027.

[Run the example](code/example.py) · [Reproduce the experiments](docs/reproduction.md) · [Inspect the certificates](results/certificates.json)

## Quick start

Use Python 3.12. Run the following commands from a terminal on Linux or macOS.

```bash
git clone https://github.com/mjjsty/PPST.git
cd PPST
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy pandas sympy
python code/example.py
python code/verify.py --results results
```

The example samples 10,000 three-sensor observations and checks six projection constraints. The verifier recomputes the reported metrics from saved scores on a CPU. It ends with `All checks passed.` Neither step requires model weights, a GPU or a separate dataset.

## What the example tests

Two sensors predict a target $Y = U_1 + U_2 + E$. A monitor that logs the forecast and signed residual knows the sum $U_1 + U_2$ and the innovation $E$. It cannot reconstruct the difference $U_1 - U_2$.

The example constructs a change that cancels when the difference is integrated out. The forecast and residual retain their **joint** distribution. Pairing the difference with the residual instead retains about 47.3% of the full single-observation chi-squared divergence in this example. Detection probability also depends on the window length and false-alarm level.

To test another detector, edit the matrices passed to [`compile_constraints`](code/projection_compiler.py). Stack all rows available to a single score in one matrix. Preserving separate projections individually does not guarantee their joint preservation.

## Reading the bound

![Figure 1. Empirical AUROC of likelihood-ratio scores on full and restricted readings, with the PPST upper bound for the restricted input.](docs/projection.png)

In the four-predictor experiment, the full-data likelihood ratio attained AUROC **0.665** at 512 observations. Even at 8,192 observations, every score on the balanced contrast and residual has population AUROC below **0.604**. The blue curve bounds the restricted input for this particular change. The points are empirical estimates.

## Find a result

| Paper result | Experiment | Saved estimates |
| --- | --- | --- |
| Table 1 · Matched alternatives | [controls.py](code/controls.py) | [AUROCs and alarm counts](results/controls.csv) |
| Table 2 · Information retained by each projection | [projection_study.py](code/projection_study.py) | [Bounds, intervals and LR scores](results/four_input.csv) |
| Figure 1 · Window length | [overview.py](code/overview.py) | [16 window lengths](results/window_curve.csv) |
| Table 3 · DeepAnT, FlightAD and GDN | [neural_study.py](code/neural_study.py) | [Paired gains by seed](results/neural_summary.csv) |
| Table 4 · Sensor contrasts | [directions.py](code/directions.py) | [Per-system AUROCs](results/directions.csv) |
| GDN error alignment | [lag_study.py](code/lag_study.py) | [Lag selection and AUROCs](results/lag.csv) |
| Autoregressive sensors | [temporal.py](code/temporal.py) | [Window results](results/ar.csv) |
| Server Machine Dataset | [smd_study.py](code/smd_study.py) | [Per-machine estimates](results/smd_hosts.csv) |
| Scaling | [scale.py](code/scale.py) | [Divergence and timing](results/scale.csv) |

The [reproduction guide](docs/reproduction.md) covers the exact settings, bootstrap intervals, figure generation, GPU retraining and external SMD inputs. The server experiment evaluates controlled interventions on recorded traces. It does not measure accuracy on naturally occurring failures.

## Credits

The included [GDN implementation](code/gdn/) is derived from [Deng and Hooi's repository](https://github.com/d-ailin/GDN). Its [MIT license](code/gdn/LICENSE) and [compatibility changes](code/gdn/PATCHES.json) are included. The [Server Machine Dataset](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset/train) is distributed by the OmniAnomaly authors.
