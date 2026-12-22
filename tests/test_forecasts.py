import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from synthetic import energy_score, mixture

ROOT = Path(__file__).resolve().parents[1]


class ForecastTests(unittest.TestCase):
    def test_energy_for_point_forecast(self):
        samples = np.zeros((1, 4, 2))
        np.testing.assert_allclose(energy_score(samples, np.array([[3.0, 4.0]])), [5.0])

    def test_mixture_symmetry(self):
        weights, means, covariance = mixture(2, np.zeros((1, 1)))
        np.testing.assert_allclose(weights, [[0.5, 0.5]])
        np.testing.assert_allclose(means.ravel(), [-1.5, 1.5])
        np.testing.assert_allclose(covariance, [[0.04]])

    def test_nuisance_invariance(self):
        conditions = np.zeros((2, 23))
        conditions[1, 3:] = 10
        _, means, _ = mixture(3, conditions)
        np.testing.assert_allclose(means[0], means[1])

    def test_pipelines(self):
        with tempfile.TemporaryDirectory() as work:
            for name in ("market", "synthetic"):
                out = Path(work) / name
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / (name + ".py")),
                        "--smoke",
                        "--output",
                        str(out),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    env={
                        **os.environ,
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "MPLBACKEND": "Agg",
                        "CUDA_VISIBLE_DEVICES": "",
                    },
                )
            table = pd.read_csv(Path(work) / "synthetic/all_metrics.csv")
            self.assertEqual(set(table.experiment), {1, 2, 3})
            self.assertTrue(np.isfinite(table.energy_score).all())
            scores = pd.read_csv(
                Path(work) / "market/final_combo_H10_energy_results.csv"
            ).set_index("model")
            self.assertEqual(len(scores), 6)
            np.testing.assert_allclose(
                scores.skill_vs_persistence,
                1
                - scores.mean_energy_score
                / scores.loc["Persistence", "mean_energy_score"],
            )
            with np.load(
                Path(work) / "market/final_M3_uniform_H10_scenarios.npz"
            ) as run:
                self.assertEqual(run["samples"].shape, (50, 8, 13))
                self.assertTrue(np.isfinite(run["samples"]).all())
                self.assertTrue(np.all(run["dates"] < run["target_dates"]))
