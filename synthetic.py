"""Controlled conditional-diffusion experiments. See README.md for interpretation."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass
class Config:
    experiments: tuple = (1, 2, 3)
    sizes: tuple = (2000,)
    seeds: tuple = (0, 1, 2, 3, 4)
    steps: int = 2000
    batch: int = 128
    width: int = 64
    sampling_steps: int = 100
    scenarios: int = 256
    origins: int = 64
    validation_origins: int = 32
    checkpoint_every: int = 100
    sigma: float = 0.2
    learning_rate: float = 0.001


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def conditions(experiment, n, rng):
    if experiment == 1:
        return rng.normal(size=(n, 1))
    if experiment == 2:
        return rng.uniform(-2, 2, size=(n, 1))
    return rng.normal(size=(n, 23))  # recent, distant, macro, 20 nuisance


def mixture(experiment, y, sigma=0.2):
    """Return weights [N,K], means [N,K,D], and common covariance [D,D]."""
    n = len(y)
    if experiment == 1:
        return np.ones((n, 1)), (2 * y[:, :1])[:, None], np.eye(1) * sigma**2
    if experiment == 2:
        p = sigmoid(3 * y[:, 0])
        center = np.sin(2 * y[:, 0])
        means = np.stack((center - 1.5, center + 1.5), axis=1)[..., None]
        return np.stack((1 - p, p), axis=1), means, np.eye(1) * 0.2**2
    recent, distant, macro = y[:, 0], y[:, 1], y[:, 2]
    mean = np.stack(
        (
            1.5 * recent + 0.8 * macro,
            0.5 * recent + 0.2 * distant,
            np.sin(recent) + 0.8 * np.tanh(macro),
        ),
        axis=1,
    )
    L = np.array([[0.30, 0, 0], [0.12, 0.25, 0], [0.08, -0.05, 0.20]])
    return np.ones((n, 1)), mean[:, None], L @ L.T


def draw(experiment, y, rng, sigma=0.2):
    weights, means, cov = mixture(experiment, y, sigma)
    k = (rng.random(len(y))[:, None] > np.cumsum(weights, axis=1)).sum(axis=1)
    k = np.minimum(k, means.shape[1] - 1)
    return (
        means[np.arange(len(y)), k]
        + rng.normal(size=(len(y), means.shape[-1])) @ np.linalg.cholesky(cov).T
    )


class Scaler:
    def __init__(self, x):
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 1e-6)

    def transform(self, x):
        return (x - self.mean) / self.scale

    def inverse(self, x):
        return x * self.scale + self.mean


def integrated_beta(t):
    return 0.1 * t + 0.5 * (20 - 0.1) * t**2


def alpha_bar(t, speeds):
    """Speed multiplies diffusion amplitude; drift scales with speed squared."""
    return np.exp(
        -integrated_beta(np.asarray(t).reshape(-1, 1)) * np.asarray(speeds)[None] ** 2
    )


def perturb(z, t, speeds, noise):
    a = alpha_bar(t, speeds)
    return np.sqrt(a) * z + np.sqrt(1 - a) * noise


def embedding(t):
    phase = np.asarray(t).reshape(-1, 1) * np.array([1, 2, 4, 8]) * np.pi
    return np.concatenate((np.sin(phase), np.cos(phase)), axis=1)


class MLP:
    """Two tanh hidden layers, exact backpropagation, Adam, gradient clipping."""

    def __init__(self, input_dim, output_dim, width, seed):
        rng = np.random.default_rng(seed)
        dims = [input_dim + 8, width, width, output_dim]
        self.params = []
        for a, b in zip(dims[:-1], dims[1:]):
            self.params.extend([rng.normal(size=(a, b)) * np.sqrt(1 / a), np.zeros(b)])
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.iteration = 0

    def forward(self, z, t, cache=False):
        h = np.concatenate((z, embedding(t)), axis=1)
        activations = [h]
        for i in range(0, 6, 2):
            h = h @ self.params[i] + self.params[i + 1]
            if i < 4:
                h = np.tanh(h)
            activations.append(h)
        return (h, activations) if cache else h

    def loss_grad(self, z, t, target, weights):
        pred, hs = self.forward(z, t, cache=True)
        residual = pred - target
        loss = np.mean(np.sum(residual**2 * weights, axis=1))
        grad = 2 * residual * weights / len(z)
        grads = [None] * 6
        for layer in reversed(range(3)):
            i = 2 * layer
            grads[i] = hs[layer].T @ grad
            grads[i + 1] = grad.sum(axis=0)
            if layer:
                grad = (grad @ self.params[i].T) * (1 - hs[layer] ** 2)
        return float(loss), grads

    def update(self, grads, lr):
        norm = np.sqrt(sum(np.sum(g**2) for g in grads))
        factor = min(1.0, 5 / max(norm, 1e-12))
        self.iteration += 1
        for p, m, v, g in zip(self.params, self.m, self.v, grads):
            g = g * factor
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g**2
            p -= (
                lr
                * (m / (1 - 0.9**self.iteration))
                / (np.sqrt(v / (1 - 0.999**self.iteration)) + 1e-8)
            )


def specifications(experiment, dy):
    specs = {"M0": np.zeros(dy), "M1": np.ones(dy)}
    if experiment < 3:
        for speed in (0.2, 0.5, 0.8):
            specs[f"M2_{speed:.1f}"] = np.full(dy, speed)
    else:
        # A prespecified grid, selected using validation energy score only.
        for informative in (0.0, 0.2, 0.5, 1.0):
            for nuisance in (0.0, 0.5, 1.0):
                speeds = np.full(dy, nuisance)
                speeds[[0, 2]] = informative
                speeds[1] = 0.5
                specs[f"M2_i{informative:.1f}_n{nuisance:.1f}"] = speeds
        specs["M2_reversed"] = np.array([1.0, 0.5, 1.0] + [0.0] * 20)
    return specs


def oracle_epsilon(experiment, raw_y, noisy_x, t, scaler, sigma):
    """Exact E[epsilon_x | X_t, clean Y] for the standardized target."""
    weights, means, cov = mixture(experiment, raw_y, sigma)
    means = (means - scaler.mean) / scaler.scale
    cov = cov / scaler.scale[:, None] / scaler.scale[None, :]
    a = alpha_bar(t, np.ones(noisy_x.shape[1]))[:, 0]
    ct = a[:, None, None] * cov + (1 - a[:, None, None]) * np.eye(noisy_x.shape[1])
    inv = np.linalg.inv(ct)
    residual = noisy_x[:, None] - np.sqrt(a)[:, None, None] * means
    logp = np.log(np.maximum(weights, 1e-30)) - 0.5 * np.einsum(
        "nkd,nde,nke->nk", residual, inv, residual
    )
    responsibilities = np.exp(logp - logp.max(axis=1, keepdims=True))
    responsibilities /= responsibilities.sum(axis=1, keepdims=True)
    score = -np.einsum("nk,nde,nke->nd", responsibilities, inv, residual)
    return -np.sqrt(1 - a)[:, None] * score


def score_error(model, experiment, y, x, xs, ys, speeds, seed, sigma):
    """Common clean-condition oracle error; NOT the model's training loss."""
    rng = np.random.default_rng(seed)
    z = np.concatenate((xs.transform(x), ys.transform(y)), axis=1)
    t = rng.uniform(0.02, 0.98, len(z))
    noisy = perturb(z, t, speeds, rng.normal(size=z.shape))
    dx = x.shape[1]
    truth = oracle_epsilon(experiment, y, noisy[:, :dx], t, xs, sigma)
    return float(np.mean((model.forward(noisy, t)[:, :dx] - truth) ** 2))


def sample(model, y, xs, ys, condition_speeds, count, steps, seed):
    """Ancestral VP/DDPM sampler with a coherent forward-noised Y path.

    M0 is the ordinary conditional sampler. For positive condition speeds,
    forward-path clamping is an APPROXIMATION, not exact conditional reversal.
    """
    rng = np.random.default_rng(seed)
    dx = len(xs.mean)
    clean_y = np.repeat(ys.transform(y), count, axis=0)
    times = np.linspace(0, 1, steps + 1)
    ay = alpha_bar(times, condition_speeds)
    path = [clean_y]
    for j in range(1, steps + 1):
        ratio = ay[j] / ay[j - 1]
        path.append(
            np.sqrt(ratio) * path[-1]
            + np.sqrt(1 - ratio) * rng.normal(size=clean_y.shape)
        )
    x = rng.normal(size=(len(clean_y), dx))
    ax = alpha_bar(times, np.ones(dx))
    for j in range(steps, 0, -1):
        ratio = ax[j] / ax[j - 1]
        beta = 1 - ratio
        eps = model.forward(
            np.concatenate((x, path[j]), axis=1), np.full(len(x), times[j])
        )[:, :dx]
        mean = (x - beta * eps / np.sqrt(1 - ax[j])) / np.sqrt(ratio)
        posterior_var = beta * (1 - ax[j - 1]) / (1 - ax[j])
        x = mean + np.sqrt(np.maximum(posterior_var, 0)) * rng.normal(size=x.shape)
    return xs.inverse(x).reshape(len(y), count, dx)


def energy_score(samples, observed):
    first = np.linalg.norm(samples - observed[:, None], axis=-1).mean(axis=1)
    # Full unbiased U-statistic, processed by origin to bound memory.
    m = samples.shape[1]
    pair = np.array(
        [
            np.linalg.norm(s[:, None] - s[None, :], axis=-1).sum() / (m * (m - 1))
            for s in samples
        ]
    )
    return first - 0.5 * pair


def metrics(experiment, y, observed, samples, xs, sigma, seed):
    standardized = xs.transform(samples)
    es = energy_score(standardized, xs.transform(observed))
    weights, means, cov = mixture(experiment, y, sigma)
    mean = np.sum(weights[..., None] * means, axis=1)
    deviations = means - mean[:, None]
    true_cov = cov[None] + np.einsum("nk,nkd,nke->nde", weights, deviations, deviations)
    sample_cov = np.stack([np.atleast_2d(np.cov(s, rowvar=False)) for s in samples])
    low, high = np.quantile(samples, [0.05, 0.95], axis=1)
    result = {
        "energy_score": float(es.mean()),
        "mean_rmse": float(
            np.sqrt(np.mean(((samples.mean(axis=1) - mean) / xs.scale) ** 2))
        ),
        "covariance_rmse": float(
            np.sqrt(
                np.mean(
                    ((sample_cov - true_cov) / xs.scale[:, None] / xs.scale[None]) ** 2
                )
            )
        ),
        "coverage90": float(np.mean((observed >= low) & (observed <= high))),
        "interval_width90": float(np.mean((high - low) / xs.scale)),
    }
    if samples.shape[-1] == 1:
        rng = np.random.default_rng(seed)
        reference = draw(
            experiment, np.repeat(y, samples.shape[1], axis=0), rng, sigma
        ).reshape(samples.shape)
        result["wasserstein1_mc"] = float(
            np.mean(np.abs(np.sort(samples, axis=1) - np.sort(reference, axis=1)))
            / xs.scale[0]
        )
    return result, es


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_one(config, experiment, n, seed, root):
    out = root / f"exp{experiment}_n{n}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    y = conditions(experiment, n, rng)
    x = draw(experiment, y, rng, config.sigma)
    xs, ys = Scaler(x), Scaler(y)
    z = np.concatenate((xs.transform(x), ys.transform(y)), axis=1)
    dx, dy = x.shape[1], y.shape[1]
    vrng, trng = np.random.default_rng(seed + 10000), np.random.default_rng(
        seed + 20000
    )
    vy = conditions(experiment, config.validation_origins, vrng)
    vx = draw(experiment, vy, vrng, config.sigma)
    sy = conditions(experiment, max(128, config.validation_origins), vrng)
    sx = draw(experiment, sy, vrng, config.sigma)
    ty = conditions(experiment, config.origins, trng)
    tx = draw(experiment, ty, trng, config.sigma)
    histories, rows, samples_by_name = [], [], {}
    for name, cs in specifications(experiment, dy).items():
        print(f"exp={experiment} N={n} seed={seed} {name}", flush=True)
        speeds = np.concatenate((np.ones(dx), cs))
        model = MLP(dx + dy, dx + dy, config.width, seed + 30000)
        # Equal parameter counts, including inactive M0 condition heads.
        # Equal average weight for target and active condition blocks.
        weights = np.concatenate((np.ones(dx) / dx, (cs > 0) / max(1, np.sum(cs > 0))))
        train_rng = np.random.default_rng(seed + 40000)
        elapsed, best_error, best_params = 0.0, np.inf, None
        for step in range(config.steps + 1):
            if step % config.checkpoint_every == 0 or step == config.steps:
                error = score_error(
                    model,
                    experiment,
                    sy,
                    sx,
                    xs,
                    ys,
                    speeds,
                    seed + 50000,
                    config.sigma,
                )
                histories.append(
                    dict(
                        model=name,
                        step=step,
                        train_seconds=elapsed,
                        oracle_epsilon_mse=error,
                    )
                )
                if error < best_error:
                    best_error = error
                    best_params = [p.copy() for p in model.params]
            if step == config.steps:
                break
            tick = time.perf_counter()
            idx = train_rng.integers(0, n, config.batch)
            t = train_rng.uniform(0.001, 1, config.batch)
            eps = train_rng.normal(size=(config.batch, dx + dy))
            noisy = perturb(z[idx], t, speeds, eps)
            loss, grads = model.loss_grad(noisy, t, eps, weights)
            if not np.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss for {name}")
            model.update(grads, config.learning_rate)
            elapsed += time.perf_counter() - tick
        model.params = best_params
        val_samples = sample(
            model, vy, xs, ys, cs, config.scenarios, config.sampling_steps, seed + 60000
        )
        val_energy = float(
            energy_score(xs.transform(val_samples), xs.transform(vx)).mean()
        )
        forecasts = sample(
            model, ty, xs, ys, cs, config.scenarios, config.sampling_steps, seed + 70000
        )
        result, origin_scores = metrics(
            experiment, ty, tx, forecasts, xs, config.sigma, seed + 80000
        )
        row = dict(
            experiment=experiment,
            n=n,
            seed=seed,
            model=name,
            validation_energy=val_energy,
            oracle_epsilon_mse=best_error,
            train_seconds=elapsed,
            **result,
        )
        rows.append(row)
        samples_by_name[name] = forecasts
        np.savez_compressed(
            out / f"{name}.npz",
            **{f"p{i}": p for i, p in enumerate(model.params)},
            x_mean=xs.mean,
            x_scale=xs.scale,
            y_mean=ys.mean,
            y_scale=ys.scale,
            condition_speeds=cs,
            y=ty,
            observed=tx,
            samples=forecasts,
            energy_by_origin=origin_scores,
        )
    # Reversed-speed control is excluded from candidate selection.
    selected = min(
        (
            r
            for r in rows
            if r["model"].startswith("M2_") and r["model"] != "M2_reversed"
        ),
        key=lambda r: r["validation_energy"],
    )["model"]
    for row in rows:
        row["selected_m2"] = row["model"] == selected
    save_csv(out / "metrics.csv", rows)
    save_csv(out / "learning.csv", histories)
    (out / "selection.json").write_text(
        json.dumps(
            {"selected_m2": selected, "criterion": "validation energy score"}, indent=2
        )
    )
    return rows


def analytic_gap(root):
    """Exact Gaussian score-gap expectation, before any neural training.

    X0=2Y+sigma*epsilon, Y~N(0,1), with unstandardized target diffusion.
    Integrate the gap over the true joint law of (X_t,Y,Y_t).
    """
    rows = []
    for sigma in (0.1, 0.5, 1.0):
        for speed in (0.0, 0.2, 0.5, 0.8, 1.0):
            for t in np.linspace(0.01, 1, 100):
                a, b = alpha_bar([t], [1, speed])[0]
                vx = a * sigma**2 + 1 - a
                noisy_vx = vx + 4 * a * (1 - b)
                cross = 2 * np.sqrt(a * b)
                covariance = np.array(
                    [
                        [4 * a + vx, 2 * np.sqrt(a), cross],
                        [2 * np.sqrt(a), 1, np.sqrt(b)],
                        [cross, np.sqrt(b), 1],
                    ]
                )
                # s_clean - s_noisy: coefficients of [X_t,Y,Y_t].
                d = np.array(
                    [-1 / vx + 1 / noisy_vx, 2 * np.sqrt(a) / vx, -cross / noisy_vx]
                )
                gap = max(0.0, float(d @ covariance @ d))
                rows.append(
                    dict(
                        sigma=sigma,
                        speed=speed,
                        time=t,
                        score_gap_mse=gap,
                        epsilon_gap_mse=(1 - a) * gap,
                    )
                )
    save_csv(root / "analytic_gap.csv", rows)


def plot_results(root):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib: python -m pip install -r requirements.txt"
        ) from exc
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )

    def read(path):
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    def save(fig, path):
        fig.tight_layout()
        fig.savefig(path.with_suffix(".png"), dpi=160)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)

    gap = read(root / "analytic_gap.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, sigma in zip(axes, (0.1, 0.5, 1.0)):
        for speed in (0, 0.2, 0.5, 0.8, 1):
            r = [
                r
                for r in gap
                if float(r["sigma"]) == sigma and float(r["speed"]) == speed
            ]
            ax.plot(
                [float(v["time"]) for v in r],
                [float(v["epsilon_gap_mse"]) for v in r],
                label=f"speed={speed}",
            )
        ax.set(title=f"Gaussian noise sigma={sigma}", xlabel="Diffusion time")
    axes[0].set_ylabel("Exact clean/noisy-condition epsilon gap")
    axes[-1].legend(fontsize=8)
    save(fig, root / "analytic_gap")
    for folder in sorted(root.glob("exp*_n*_seed*")):
        rows = read(folder / "metrics.csv")
        selected = json.loads((folder / "selection.json").read_text())["selected_m2"]
        names = ["M0", "M1", selected]
        if int(rows[0]["experiment"]) == 3:
            names += ["M2_reversed"]
        history = read(folder / "learning.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for name in names:
            h = [h for h in history if h["model"] == name]
            for ax, field in zip(axes, ("step", "train_seconds")):
                ax.plot(
                    [float(v[field]) for v in h],
                    [float(v["oracle_epsilon_mse"]) for v in h],
                    label=name,
                )
        axes[0].set(
            xlabel="Training updates", ylabel="Clean-condition oracle epsilon MSE"
        )
        axes[1].set(xlabel="Training seconds (validation excluded)")
        axes[1].legend(fontsize=8)
        save(fig, folder / "learning")
        # Fixed first test origin; never select a flattering forecast.
        fig, axes = plt.subplots(
            1, len(names), figsize=(4 * len(names), 3.4), squeeze=False
        )
        experiment = int(rows[0]["experiment"])
        for ax, name in zip(axes[0], names):
            data = np.load(folder / f"{name}.npz")
            s = data["samples"][0]
            yy = data["y"][:1]
            weights, means, cov = mixture(
                experiment,
                yy,
                float(json.loads((root / "config.json").read_text())["sigma"]),
            )
            if experiment < 3:
                lo = min(s.min(), means.min() - 1)
                hi = max(s.max(), means.max() + 1)
                grid = np.linspace(lo, hi, 400)
                density = sum(
                    w
                    * np.exp(-0.5 * (grid - m[0]) ** 2 / cov[0, 0])
                    / np.sqrt(2 * np.pi * cov[0, 0])
                    for w, m in zip(weights[0], means[0])
                )
                ax.hist(s[:, 0], bins=25, density=True, alpha=0.5, label="Generated")
                ax.plot(grid, density, color="black", label="True density")
                ax.set_xlabel("Target X")
            else:
                ax.scatter(s[:, 0], s[:, 1], s=5, alpha=0.25, label="Generated")
                eig, vec = np.linalg.eigh(cov[:2, :2])
                angle = np.linspace(0, 2 * np.pi, 200)
                circle = np.stack((np.cos(angle), np.sin(angle)))
                ellipse = (
                    means[0, 0, :2, None]
                    + vec @ np.diag(np.sqrt(eig * 4.60517)) @ circle
                )
                ax.plot(ellipse[0], ellipse[1], color="black", label="True 90% ellipse")
                ax.set(xlabel="X1", ylabel="X2", aspect="equal")
            ax.set_title(name)
            ax.legend(fontsize=8)
        save(fig, folder / "conditional_forecast")
        if experiment < 3:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            for name in names:
                data = np.load(folder / f"{name}.npz")
                order = np.argsort(data["y"][:, 0])
                yy, ss = data["y"][order, 0], data["samples"][order, :, 0]
                axes[0].plot(yy, ss.mean(axis=1), label=name)
                axes[1].plot(
                    yy, (ss > np.sin(2 * yy)[:, None]).mean(axis=1), label=name
                )
            w, m, _ = mixture(
                experiment,
                yy[:, None],
                float(json.loads((root / "config.json").read_text())["sigma"]),
            )
            axes[0].plot(yy, np.sum(w * m[:, :, 0], axis=1), "k--", label="True mean")
            axes[0].set(xlabel="Condition Y", ylabel="Conditional mean")
            if experiment == 2:
                # Exact threshold exceedance is effectively the mixture weight (7.5 SD separation).
                axes[1].plot(yy, sigmoid(3 * yy), "k--", label="True upper-mode weight")
                axes[1].set(xlabel="Condition Y", ylabel="P(X > sin(2Y) | Y)")
            else:
                axes[1].clear()
                for name in names:
                    data = np.load(folder / f"{name}.npz")
                    order = np.argsort(data["y"][:, 0])
                    yy = data["y"][order, 0]
                    q = np.quantile(data["samples"][order, :, 0], [0.05, 0.95], axis=1)
                    axes[1].plot(yy, q[1] - q[0], label=name)
                sigma = float(json.loads((root / "config.json").read_text())["sigma"])
                axes[1].axhline(
                    2 * 1.644853626951 * sigma,
                    color="black",
                    ls="--",
                    label="True width",
                )
                axes[1].set(xlabel="Condition Y", ylabel="90% interval width")
            for ax in axes:
                ax.legend(fontsize=8)
            save(fig, folder / "conditional_response")
        else:
            fig, ax = plt.subplots(figsize=(6, 4))
            grid = np.empty((4, 3))
            for i, a in enumerate((0.0, 0.2, 0.5, 1.0)):
                for j, b in enumerate((0.0, 0.5, 1.0)):
                    grid[i, j] = float(
                        next(
                            r["validation_energy"]
                            for r in rows
                            if r["model"] == f"M2_i{a:.1f}_n{b:.1f}"
                        )
                    )
            im = ax.imshow(grid, aspect="auto", origin="lower")
            ax.set(
                xticks=range(3),
                xticklabels=["0", ".5", "1"],
                yticks=range(4),
                yticklabels=["0", ".2", ".5", "1"],
                xlabel="Nuisance speed",
                ylabel="Informative speed",
                title="Validation energy score (lower is better)",
            )
            fig.colorbar(im, ax=ax)
            save(fig, folder / "speed_grid")
    summary = read(root / "summary.csv") if (root / "summary.csv").exists() else []
    for exp in sorted({r["experiment"] for r in summary}):
        fig, ax = plt.subplots(figsize=(6, 4))
        for name in ("M0", "M1", "M2_selected"):
            rr = [r for r in summary if r["experiment"] == exp and r["model"] == name]
            rr.sort(key=lambda r: int(r["n"]))
            ax.errorbar(
                [int(r["n"]) for r in rr],
                [float(r["energy_mean"]) for r in rr],
                yerr=[float(r["energy_seed_sd"]) for r in rr],
                marker="o",
                capsize=3,
                label=name,
            )
        ax.set(
            xlabel="Training sample size",
            ylabel="Test energy score (mean +/- seed SD)",
            title=f"Experiment {exp}",
        )
        ax.legend()
        save(fig, root / f"exp{exp}_summary")


def summarize(rows, root):
    summary = []
    for experiment, n in sorted({(r["experiment"], r["n"]) for r in rows}):
        group = [r for r in rows if r["experiment"] == experiment and r["n"] == n]
        baseline = {r["seed"]: r["energy_score"] for r in group if r["model"] == "M0"}
        for name in ("M0", "M1", "M2_selected"):
            rr = [
                r
                for r in group
                if (r["selected_m2"] if name == "M2_selected" else r["model"] == name)
            ]
            values = np.array([r["energy_score"] for r in rr])
            diff = np.array([r["energy_score"] - baseline[r["seed"]] for r in rr])
            summary.append(
                dict(
                    experiment=experiment,
                    n=n,
                    model=name,
                    seeds=len(rr),
                    energy_mean=values.mean(),
                    energy_seed_sd=values.std(ddof=1) if len(rr) > 1 else 0,
                    paired_energy_minus_M0=diff.mean(),
                    paired_difference_seed_sd=diff.std(ddof=1) if len(rr) > 1 else 0,
                )
            )
    save_csv(root / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--experiments", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3]
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[2000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny pipeline check; not scientific results",
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot_results(args.output)
        return
    cfg = Config(
        experiments=tuple(args.experiments),
        sizes=tuple(args.sizes),
        seeds=tuple(args.seeds),
        steps=args.steps,
        sigma=args.sigma,
    )
    if args.smoke:
        cfg = Config(
            experiments=tuple(args.experiments),
            sizes=(128,),
            seeds=(0,),
            steps=20,
            batch=32,
            width=16,
            sampling_steps=12,
            scenarios=16,
            origins=8,
            validation_origins=8,
            checkpoint_every=10,
            sigma=args.sigma,
        )
    if cfg.sigma <= 0 or cfg.steps < 1 or min(cfg.sizes) < 2:
        parser.error(
            "sigma and steps must be positive; sample sizes must be at least 2"
        )
    if (args.output / "config.json").exists():
        parser.error(
            "Output already contains a run. Choose a new --output directory; use --plot-only to replot."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    analytic_gap(args.output)
    rows = []
    for experiment in cfg.experiments:
        for n in cfg.sizes:
            for seed in cfg.seeds:
                rows.extend(run_one(cfg, experiment, n, seed, args.output))
                save_csv(args.output / "all_metrics.csv", rows)
                summarize(rows, args.output)
    if not args.no_plots:
        plot_results(args.output)
    print(f"Finished. Outputs: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
