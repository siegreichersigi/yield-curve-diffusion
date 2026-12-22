# Conditional diffusion for yield curve forecasting

**Elias Siegmund · Mathematics · University of Vienna**

How well can a model forecast the *joint distribution* of changes across a yield curve? This project trains a conditional score-based diffusion model in PyTorch to generate 13-dimensional interest rate scenarios ten observations ahead. A separate NumPy implementation tests the same modelling ideas on distributions with known ground truth.

[Run the models](#quickstart) · [Study design](docs/methods.md) · [PyTorch experiment](market.py) · [NumPy experiments](synthetic.py)

![Energy score skill on the development holdout. The macro-conditioned uniform model leads at 28.36 percent.](docs/skill.png)

## What the experiment found

Adding three macro variables to the uniform diffusion model raised energy-score skill from **27.00% to 28.36%**. Switching to a blockwise noise schedule then lowered skill to 27.53%. The two changes did not produce additive gains.

The preferred model improved marginal CRPS for **11 of 13** series but improved point RMSE for only **6 of 13**. The one-week and one-month forwards remained difficult. A better distributional forecast does not guarantee a better point forecast.

These are archived thesis results on a **development holdout** used for model comparison. The chart uses the recorded aggregate scores in [docs/plot.py](docs/plot.py). The original market panel is excluded. No trading performance is inferred.

## Quickstart

Use Python 3.12. The two short runs generate their own inputs, require no credentials and work on CPU. Choose fresh output directories for each run.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python synthetic.py --smoke --output runs/controlled
python market.py --smoke --output runs/curves
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For the controlled experiments alone, only NumPy and Matplotlib are needed.

The short runs check execution and array shapes. Their scores have no scientific interpretation. The PyTorch demo generates 400 artificial rows, trains all four specifications for two epochs and produces eight scenarios per forecast origin. Inspect `runs/curves/final_combo_H10_energy_results.csv` for the six-model comparison.

## Research runs

To compare conditioning strategies on the bimodal target over five seeds, run

```bash
python synthetic.py --experiments 2 --sizes 2000 --seeds 0 1 2 3 4 --steps 2000 --output runs/mixture
```

For the longer training budget, change `--steps` to `20000` and use a new output directory. Inspect `summary.csv` and the per-seed metrics. The training budget and the number of reverse sampling steps are separate parameters.

To use your own aligned panel, follow the [data contract](docs/methods.md#market-panel) and run

```bash
python market.py --panel data/panel.csv --output runs/private
```

Keep these outputs private. The scenario archive contains input states and realized targets. The repository excludes raw data, credentials, trained weights and saved notebook outputs.

## Provenance

Adapted from the research notebooks accompanying *A Conditional Score-Based Diffusion Framework for Probabilistic Yield Curve Forecasting* (2026). The command-line interface, simulated market panel, automated checks and documentation were prepared with AI assistance. This repository covers the controlled experiments and final four-way comparison. Data acquisition and historical rolling backtests are outside this release.
