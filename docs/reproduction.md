# Reproducing PPST

Run commands from the [repository root](../README.md) with Python 3.12. Choose the fastest route that answers your question.

| Goal | Requirements | Starting point |
| --- | --- | --- |
| Check reported numbers | CPU and saved scores | Section 1 |
| Verify the construction or change the input maps | CPU and the pinned scientific packages | Section 2 |
| Simulate fresh windows | CPU | Section 3 |
| Retrain the forecasters | CUDA and PyTorch Geometric | Section 4 |
| Repeat the injections | CPU and the original SMD training traces | Section 5 |
| Regenerate intervals and plots | CPU and saved scores | Section 6 |

The [environment record](../environment.txt) lists the versions used for the paper. Keep `results/` unchanged and write new calculations to a separate directory. On Linux, run `sha256sum -c SHA256SUMS` from the root to check the code, configuration and saved results.

## 1. Check the paper on a CPU

Use Python 3.12. The verifier only needs NumPy, pandas and SciPy. It reads a compressed file of roughly 30 MB for Table 2. Use normal Python with assertions enabled.

```sh
python -m pip install numpy pandas scipy
python code/verify.py --results results
```

Appendix S9 gives the verification protocol. The script recomputes AUROCs, the calibration decisions, the Table 2 intervals and bounds, paired neural gains, the ranking over lags, the AR results, and machine-level averages. It checks the analytic identities in the scaling experiment and the stored restriction and envelope records. It prints a compact summary for each main table. Rounded values in the paper refer to the unrounded scores in the CSV files.

## 2. Compile a stress test and verify the mathematics

```sh
python -m pip install -r requirements.txt
python code/example.py
python code/certificates.py --out replay
python code/figure.py --out replay
```

The example specifies the two rows of the joint forecast and residual map, the sensor pairs and the input–innovation pairs. The compiler tests each row space separately. For a joint input, stack the maps first. A full-column-rank map cannot be hidden by this construction. The example uses the sign convention of Eq. (2) and returns bounds for a different projection.

The certificate script verifies all restrictions supplied for the reported examples. It isolates the stationary points of one-dimensional Gaussian derivative ratios and encloses their absolute values using interval arithmetic. The exact four-predictor maps include the algebraic weight 1/sqrt(2). For the twelve fitted systems, trigonometric coordinates are the decimal values used by the simulations, represented as rationals. A different choice of null-space vector can reverse the orientation of a polynomial. The signs in the scripts and the individual certificates identify the alternatives used for each experiment.

For additional configurations, the numerical bounds returned by the compiler should be checked independently with the interval routines before being treated as certificates. The supplied interval verifier uses the paper's width 13/20.

## 3. Reproduce the synthetic experiments

Write new experiments to a separate directory such as `replay`. The table scripts create it if required.

```sh
python code/controls.py --out replay
python code/projection_study.py --threads 6 --out replay
python code/directions.py --out replay
python code/temporal.py --out replay
python code/scale.py --workers 5 --out replay
```

* Table 1 uses five streams of 128 windows per law. The Romano–Siegel and Nguyen LRs use counts to avoid spurious tie breaking. The controls are matched to the common single-observation full-data divergence within 5e-13 in absolute value.
* Table 2 uses 2,048 independent blocks of 64 windows per law. This requires more than two billion simulated observations. The same windows provide prefixes for T = 512, 2048 and 8192. For a quick functionality check only, use `--chunks 2` and a different output directory. The columns `auc_bound` and `mixture_bound` both use Eq. (4), `rank_bound` uses nominal ranks, and `pinsker_bound` uses the ordered-pair reduction. A constant LR for the sparse case is handled analytically, without storing redundant zeros.
* Table 4 uses twelve fixed directions. Two original lengths share a fixed simulation stream. The additional lengths use independent streams keyed by the angle and length. Within a system and length, every score uses the same windows.
* The temporal experiment reconstructs the forecast, signed innovation and contrast from the autoregressive paths. Earlier history is simulated independently for each window.
* Table S5 in Appendix S8 includes equal-weight designs with local or isotropic pair preservation, and a stronger all-but-one family with weights sqrt(2/(d-1)). The timings exclude compilation and setup. They vary with hardware and load. Median times refer to eleven batches, each returning 10,000 rows. The last family uses a recurrence to avoid explicit polynomial expansion. The maps column counts one joint forecast and residual map plus all observed pairs for the local and isotropic designs. For the all-but-one family it counts the d observed subsets and the d latent subsets of size d minus one.

## 4. Train the forecasting components and replay the alignment comparison

Install the packages in Section 2 first. The training scripts use a CUDA device. Install a compatible PyTorch build and PyTorch Geometric. The environment used for the reported runs is listed in `environment.txt`. The [GDN directory](../code/gdn/) includes the upstream license and compatibility notes.

```sh
python code/neural_study.py --weights local_models/synthetic --out replay
python code/lag_study.py --weights local_models/synthetic --out replay
```

The first command fits the three forecasters in Table 3 and the fixed-subsampling control in Appendix S4. Files under `--weights` cache learned parameters. Existing completed runs are reused. Start in empty directories for a new training experiment. The second command reuses the fitted GDNs. Training may differ numerically across GPUs, library versions and repeated executions. The supplied score arrays reproduce the reported fixed-model estimates without GPU training.

The all-channel window maximum follows the published normalization and smoothing of the GDN point score. The main lag comparison uses `lag.csv` and `lag_windows.csv.gz`. Every lag has exactly T-16 target positions. Columns named `GDN_errors_*` in the general per-model score files are a separate four-step check that discards only four target positions. Use the lag study for the alignment comparison in the paper. The row label `Decimate` refers to fixed subsampling in both DeepAnT pooling layers.

## 5. Reproduce the semi-synthetic study

Obtain the public [Server Machine Dataset training files](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset/train). Supply the directory containing 28 machine-*.txt files. The source-file SHA-256 digests, selected channel indices, whitening matrices and linear fits are listed in `results/smd_fits.json`.

```sh
python code/smd_study.py --train /path/to/ServerMachineDataset/train --out replay
```

The CPU script disables reflections outside [0,1]. It compares the original sign path to its modified copy. The auxiliary randomized-sign experiment uses the same magnitudes and a conditionally fair baseline sign. For the SMD results in the paper, use the variation column of smd_runs.csv at T = 128 and T = 512. Figure S2 uses T = 128. Appendix S6 also reports T = 64 and T = 2048. Average the 32 injections for each machine, then average the 28 machine estimates with equal weights. The plot reports one sample standard deviation across injections for each machine. The paper reports the sample standard deviation of the 28 machine means. For the 3.6% reflection rate, average the observed_flip_rate field over the 28 entries of smd_fits.json. This includes all held-out steps, even those discarded from incomplete windows. The intervention targets the orthogonal contrast measured by this score. Natural SMD faults are outside this experiment.

## 6. Intervals and figures

Install the CPU dependencies from Section 2. To regenerate all figures and the 10,000 paired, stratified bootstrap replicates from saved scores, start with a fresh `rescore/` directory.

```bash
cp -R results rescore
python code/intervals.py --out rescore
python code/projection_study.py --rescore --out rescore
python code/overview.py --results results --out rescore
python code/diagnostic_figures.py --results results --out rescore
python code/figure.py --out rescore
```

| Output in `rescore/` | Content |
| --- | --- |
| `intervals.csv` | Paired confidence intervals from the saved windows |
| `four_input.csv` | Table 2 and Table S2, including placement-based AUROC intervals |
| `projection.pdf` | Figure 1, using `window_curve.csv` and `four_input.csv` |
| `lag_profile.pdf` and `machine_scores.pdf` | Figures S1 and S2 |
| `density.pdf` and `retention.pdf` | Figures S3 and S4 |

The optional command below repeats the full simulation for Figure 1. It reuses the Table 2 seeds at 16 lengths in increments of 512, using paired prefixes of the same 131,072 windows per law. It checks the estimates at the three lengths stored in Table 2 and Table S2.

```bash
python code/window_curve.py --results results --out rescore --threads 6
```

## Provenance

GDN by Deng and Hooi is used under the license in [code/gdn/LICENSE](../code/gdn/LICENSE). The implementation is derived from [d-ailin/GDN](https://github.com/d-ailin/GDN). The sensor data are from the OmniAnomaly repository of Su et al. The main paper cites the original Fourier, probability and forecasting constructions. The SHA-256 manifest covers the scientific code, environment records and results.
