# Experiment design

## Controlled distributions

The NumPy experiment implements a neural noise predictor, its gradients and parameter updates. Ground truth permits direct comparison of conditional moments and noise predictions.

| Experiment | Target | Diagnostic question |
|---|---|---|
| 1 | Linear Gaussian | How does perturbing a useful condition affect prediction? |
| 2 | Two-component Gaussian mixture | Can the sampler recover distinct modes with condition-dependent weights? |
| 3 | Three correlated outputs given 23 inputs | Can different noise speeds suppress nuisance variables? |

M0 leaves conditioning inputs clean. M1 diffuses them at unit speed. M2 searches a predefined grid using validation energy score. These labels are local to the synthetic experiment.

## Market panel

Supply a CSV with a unique, ascending date index in the first column and finite numeric values in the following columns.

| Group | Column names |
|---|---|
| OIS forwards | `f_1W`, `f_1M`, `f_3M`, `f_6M`, `f_1Y`, `f_2Y`, `f_3Y`, `f_5Y` |
| Spread state | `logQ_3M`, `eta_3M_3M`, `eta_3M_6M`, `eta_3M_12M`, `eta_3M_18M` |
| Additional conditioning inputs | `HICP_YOY`, `PMI_COMPOSITE`, `VSTOXX` |

Align macro releases to the information available at each forecast origin before running the script. Revised historical values can introduce look-ahead bias. The script assumes that alignment is already complete.

1. Split rows chronologically into 70% training, 15% validation and 15% development holdout. Estimate scaling parameters on training data. Form ten-observation changes within each split.
2. Fit the time-conditioned noise predictor on standardized changes. Cross state-only (M0) and state plus macro (M3) conditioning with uniform and blockwise noise schedules.
3. Sample reverse SDE trajectories and reconstruct future states. Compare against persistence and a conditional linear Gaussian model. Full runs use 200 scenarios and 200 reverse steps per holdout origin.
4. Evaluate energy score on standardized changes and CRPS by coordinate. Inspect empirical interval coverage and point errors separately.

## Interpreting the results

The archived panel spans 30 January 2020 through 10 August 2026. Validation began on 21 August 2024. The development holdout began on 15 August 2025. Variables named `test` in the original implementation refer to that last segment. Repeated comparison on this segment limits claims about generalization.

Energy-score skill equals one minus the ratio of the model's mean energy score to that of persistence. The preferred model scored 1.777723 against 2.481386 for persistence and 2.453910 for the Gaussian benchmark. Positive skill indicates improvement. Overlapping forecast horizons induce dependent errors. The reported differences are descriptive and carry no claim of statistical significance.

The simulated panel uses three Gaussian drivers, noisy linear changes and cumulative sums. It exercises data handling and sampling without reproducing the financial dynamics. Recreating the historical results requires the same licensed series, transformations, release alignment and training environment.
