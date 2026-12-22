"""Forecast joint yield curve changes. Default input is simulated."""

import copy
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist
from torch.utils.data import TensorDataset, DataLoader

SEED = 123
H = 10

np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("PyTorch:", torch.__version__)
print("Device:", device)
print("Forecast horizon H:", H)


# 1. Load the aligned state + macro panel
import argparse
from pathlib import Path
import os

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--panel", type=Path, help="Aligned CSV. Omit for simulated data.")
parser.add_argument(
    "--output", type=Path, required=True, help="New directory for all outputs"
)
parser.add_argument(
    "--smoke",
    action="store_true",
    help="Minimal training and sampling for testing only",
)
args = parser.parse_args()
panel = args.panel.resolve() if args.panel else None
args.output.mkdir(parents=True, exist_ok=False)
os.chdir(args.output)
Path("run.json").write_text(
    json.dumps(
        {"synthetic": panel is None, "smoke": args.smoke, "seed": SEED, "horizon": H}
    )
)
X_macro = (
    pd.read_csv(
        panel,
        index_col=0,
        parse_dates=True,
    )
    if panel
    else None
)

STATE_COLS = [
    "f_1W",
    "f_1M",
    "f_3M",
    "f_6M",
    "f_1Y",
    "f_2Y",
    "f_3Y",
    "f_5Y",
    "logQ_3M",
    "eta_3M_3M",
    "eta_3M_6M",
    "eta_3M_12M",
    "eta_3M_18M",
]

M3_COLS = [
    "HICP_YOY",
    "PMI_COMPOSITE",
    "VSTOXX",
]

required = STATE_COLS + M3_COLS

if panel is None:
    print("SIMULATED PANEL • pipeline demonstration only")
    rng = np.random.default_rng(SEED)
    drivers = rng.normal(size=(400, 3))
    changes = drivers @ rng.normal(size=(3, 13)) + rng.normal(size=(400, 13))
    X_macro = pd.DataFrame(
        np.column_stack([changes.cumsum(axis=0), drivers]),
        columns=required,
        index=pd.bdate_range("2000-01-03", periods=400),
    )
if (
    not isinstance(X_macro.index, pd.DatetimeIndex)
    or not X_macro.index.is_monotonic_increasing
    or not X_macro.index.is_unique
):
    raise ValueError("Expected unique dates in chronological order")
missing = [c for c in required if c not in X_macro.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

X_clean = X_macro[STATE_COLS].copy()
M3_clean = X_macro[M3_COLS].copy()

assert X_clean.index.equals(M3_clean.index)
assert np.isfinite(X_clean.to_numpy()).all()
assert np.isfinite(M3_clean.to_numpy()).all()

print("State shape:", X_clean.shape)
print("M3 macro shape:", M3_clean.shape)
print("Date range:", X_clean.index.min(), "->", X_clean.index.max())


# 2. Chronological split and training-only scalers
N = len(X_clean)

train_end = int(0.70 * N)
val_end = int(0.85 * N)

X_train_state = X_clean.iloc[:train_end].copy()
X_val_state = X_clean.iloc[train_end:val_end].copy()
X_test_state = X_clean.iloc[val_end:].copy()

M3_train = M3_clean.iloc[:train_end].copy()
M3_val = M3_clean.iloc[train_end:val_end].copy()
M3_test = M3_clean.iloc[val_end:].copy()

state_mean = X_train_state.mean()
state_std = X_train_state.std(ddof=0)
state_std = state_std.mask(
    state_std.abs() < 1e-12,
    1.0,
)

macro_mean = M3_train.mean()
macro_std = M3_train.std(ddof=0)
macro_std = macro_std.mask(
    macro_std.abs() < 1e-12,
    1.0,
)

print("Train:", X_train_state.index.min(), "->", X_train_state.index.max())
print("Val:  ", X_val_state.index.min(), "->", X_val_state.index.max())
print("Test: ", X_test_state.index.min(), "->", X_test_state.index.max())


def make_change_forecast_pairs(
    X_segment,
    horizon,
):
    if len(X_segment) <= horizon:
        raise ValueError("Segment too short for requested horizon.")

    current = X_segment.iloc[:-horizon].copy()
    future = X_segment.iloc[horizon:].copy()

    change = pd.DataFrame(
        future.to_numpy() - current.to_numpy(),
        index=current.index,
        columns=X_segment.columns,
    )

    return (
        current,
        future,
        change,
        current.index,
        future.index,
    )


(
    current_train_raw,
    future_train_raw,
    dx_train_raw,
    train_origin_dates,
    train_target_dates,
) = make_change_forecast_pairs(
    X_train_state,
    H,
)

(
    current_val_raw,
    future_val_raw,
    dx_val_raw,
    val_origin_dates,
    val_target_dates,
) = make_change_forecast_pairs(
    X_val_state,
    H,
)

(
    current_test_raw,
    future_test_raw,
    dx_test_raw,
    test_origin_dates,
    test_target_dates,
) = make_change_forecast_pairs(
    X_test_state,
    H,
)

change_mean = dx_train_raw.mean()
change_std = dx_train_raw.std(ddof=0)
change_std = change_std.mask(
    change_std.abs() < 1e-12,
    1.0,
)

dx_train = ((dx_train_raw - change_mean) / change_std).to_numpy(dtype=np.float32)

dx_val = ((dx_val_raw - change_mean) / change_std).to_numpy(dtype=np.float32)

dx_test = ((dx_test_raw - change_mean) / change_std).to_numpy(dtype=np.float32)

print(
    "Pair counts:",
    len(dx_train),
    len(dx_val),
    len(dx_test),
)

print(
    "max |training standardized change mean|:",
    np.abs(dx_train.mean(axis=0)).max(),
)

print(
    "max |training standardized change std - 1|:",
    np.abs(dx_train.std(axis=0) - 1.0).max(),
)


# 3. Construct \(M_0\) and \(M_3\) conditions
state_train_std = ((current_train_raw - state_mean) / state_std).to_numpy(
    dtype=np.float32
)

state_val_std = ((current_val_raw - state_mean) / state_std).to_numpy(dtype=np.float32)

state_test_std = ((current_test_raw - state_mean) / state_std).to_numpy(
    dtype=np.float32
)


def macro_at_origins(
    M_segment,
    origin_dates,
):
    return ((M_segment.loc[origin_dates, M3_COLS] - macro_mean) / macro_std).to_numpy(
        dtype=np.float32
    )


macro_train_std = macro_at_origins(
    M3_train,
    train_origin_dates,
)

macro_val_std = macro_at_origins(
    M3_val,
    val_origin_dates,
)

macro_test_std = macro_at_origins(
    M3_test,
    test_origin_dates,
)


CONDITIONS = {
    "M0": {
        "train": state_train_std,
        "val": state_val_std,
        "test": state_test_std,
    },
    "M3": {
        "train": np.concatenate(
            [
                state_train_std,
                macro_train_std,
            ],
            axis=1,
        ),
        "val": np.concatenate(
            [
                state_val_std,
                macro_val_std,
            ],
            axis=1,
        ),
        "test": np.concatenate(
            [
                state_test_std,
                macro_test_std,
            ],
            axis=1,
        ),
    },
}

print(
    "M0 condition dim:",
    CONDITIONS["M0"]["train"].shape[1],
)

print(
    "M3 condition dim:",
    CONDITIONS["M3"]["train"].shape[1],
)


# 4. Financial blocks and fixed diffusion schedules
variable_names = list(X_clean.columns)

f_idx = [i for i, name in enumerate(variable_names) if name.startswith("f_")]

q_idx = [i for i, name in enumerate(variable_names) if name.startswith("logQ")]

eta_idx = [i for i, name in enumerate(variable_names) if name.startswith("eta_")]

BLOCKS = {
    "f": f_idx,
    "q": q_idx,
    "eta": eta_idx,
}

assert len(f_idx) == 8
assert len(q_idx) == 1
assert len(eta_idx) == 4

DIFFUSION_SCHEDULES = {
    "uniform": {
        "f": 1.00,
        "q": 1.00,
        "eta": 1.00,
    },
    "blockwise": {
        "f": 0.50,
        "q": 1.25,
        "eta": 1.00,
    },
}


def speed_vector_from_schedule(
    schedule,
):
    vec = np.ones(
        len(variable_names),
        dtype=np.float32,
    )

    vec[f_idx] = schedule["f"]
    vec[q_idx] = schedule["q"]
    vec[eta_idx] = schedule["eta"]

    return torch.tensor(
        vec,
        dtype=torch.float32,
        device=device,
    )


for name, schedule in DIFFUSION_SCHEDULES.items():
    print(name, schedule)


# 5. Coordinate-wise VP SDE
BETA_MIN = 0.1
BETA_MAX = 20.0
U_EPS = 1e-4


def base_beta(u):
    return BETA_MIN + u * (BETA_MAX - BETA_MIN)


def base_integrated_beta(u):
    return BETA_MIN * u + 0.5 * (BETA_MAX - BETA_MIN) * u**2


def beta_vector(
    u,
    speed_vector,
):
    return base_beta(u).view(-1, 1) * speed_vector.view(1, -1)


def integrated_beta_vector(
    u,
    speed_vector,
):
    return base_integrated_beta(u).view(-1, 1) * speed_vector.view(1, -1)


def alpha_vector(
    u,
    speed_vector,
):
    return torch.exp(
        -0.5
        * integrated_beta_vector(
            u,
            speed_vector,
        )
    )


def sigma_vector(
    u,
    speed_vector,
):
    a = alpha_vector(
        u,
        speed_vector,
    )

    return torch.sqrt(
        torch.clamp(
            1.0 - a**2,
            min=1e-12,
        )
    )


def perturb_target(
    x0,
    u,
    speed_vector,
):
    a = alpha_vector(
        u,
        speed_vector,
    )

    s = sigma_vector(
        u,
        speed_vector,
    )

    eps = torch.randn_like(x0)

    xu = a * x0 + s * eps

    return xu, eps, a, s


# Check that both schedules are sufficiently close to N(0, I) at u=1.
u_terminal = torch.tensor(
    [1.0],
    dtype=torch.float32,
    device=device,
)

terminal_rows = []

for name, schedule in DIFFUSION_SCHEDULES.items():
    speed = speed_vector_from_schedule(schedule)

    aT = (
        alpha_vector(
            u_terminal,
            speed,
        )
        .detach()
        .cpu()
        .numpy()[0]
    )

    sT = (
        sigma_vector(
            u_terminal,
            speed,
        )
        .detach()
        .cpu()
        .numpy()[0]
    )

    terminal_rows.append(
        {
            "schedule": name,
            "max_alpha_T": aT.max(),
            "min_sigma_T": sT.min(),
        }
    )

terminal_diagnostics = pd.DataFrame(terminal_rows)

print(terminal_diagnostics)

assert terminal_diagnostics["max_alpha_T"].max() < 0.10


# 6. Conditional epsilon network
class TimeEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim=32,
    ):
        super().__init__()

        if embed_dim % 2 != 0:
            raise ValueError("embed_dim must be even.")

        half_dim = embed_dim // 2

        frequencies = (
            2.0
            ** torch.arange(
                half_dim,
                dtype=torch.float32,
            )
        ) * np.pi

        self.register_buffer(
            "frequencies",
            frequencies,
        )

    def forward(self, u):
        angles = u.unsqueeze(1) * self.frequencies.unsqueeze(0)

        return torch.cat(
            [
                torch.sin(angles),
                torch.cos(angles),
            ],
            dim=1,
        )


class ConditionalEpsilonNet(nn.Module):
    def __init__(
        self,
        target_dim,
        condition_dim,
        time_dim=32,
        hidden_dim=128,
    ):
        super().__init__()

        self.time_embedding = TimeEmbedding(embed_dim=time_dim)

        input_dim = target_dim + condition_dim + time_dim

        self.net = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                target_dim,
            ),
        )

    def forward(
        self,
        xu,
        u,
        condition,
    ):
        t_emb = self.time_embedding(u)

        z = torch.cat(
            [
                xu,
                condition,
                t_emb,
            ],
            dim=1,
        )

        return self.net(z)


# 7. Training helpers
def make_loaders(
    condition_train,
    condition_val,
    batch_size=64,
    seed=SEED,
):
    train_dataset = TensorDataset(
        torch.tensor(
            dx_train,
            dtype=torch.float32,
        ),
        torch.tensor(
            condition_train,
            dtype=torch.float32,
        ),
    )

    val_dataset = TensorDataset(
        torch.tensor(
            dx_val,
            dtype=torch.float32,
        ),
        torch.tensor(
            condition_val,
            dtype=torch.float32,
        ),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, val_loader


def epsilon_prediction_loss(
    model,
    x0,
    condition,
    speed_vector,
):
    batch_size = x0.shape[0]

    u = U_EPS + (1.0 - U_EPS) * torch.rand(
        batch_size,
        device=x0.device,
    )

    xu, eps, _, _ = perturb_target(
        x0,
        u,
        speed_vector,
    )

    eps_pred = model(
        xu,
        u,
        condition,
    )

    return torch.mean((eps_pred - eps) ** 2)


def train_one_epoch(
    model,
    loader,
    optimizer,
    speed_vector,
):
    model.train()

    total = 0.0
    n_total = 0

    for x0, condition in loader:
        x0 = x0.to(device)
        condition = condition.to(device)

        optimizer.zero_grad()

        loss = epsilon_prediction_loss(
            model,
            x0,
            condition,
            speed_vector,
        )

        loss.backward()
        optimizer.step()

        n = x0.shape[0]

        total += loss.item() * n

        n_total += n

    return total / n_total


@torch.no_grad()
def evaluate_loss(
    model,
    loader,
    speed_vector,
    n_mc=10,
    seed=9000,
):
    model.eval()

    total = 0.0
    n_total = 0

    with torch.random.fork_rng():
        torch.manual_seed(seed)

        for x0, condition in loader:
            x0 = x0.to(device)
            condition = condition.to(device)

            batch_loss = 0.0

            for _ in range(n_mc):
                batch_loss += epsilon_prediction_loss(
                    model,
                    x0,
                    condition,
                    speed_vector,
                ).item()

            batch_loss /= n_mc

            n = x0.shape[0]

            total += batch_loss * n

            n_total += n

    return total / n_total


def fit_specification(
    spec_name,
    condition_train,
    condition_val,
    schedule,
    max_epochs=220,
    patience=30,
    batch_size=64,
):
    # Use the same seed across specifications for cleaner comparison.
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    speed_vector = speed_vector_from_schedule(schedule)

    train_loader, val_loader = make_loaders(
        condition_train,
        condition_val,
        batch_size=batch_size,
        seed=SEED,
    )

    model = ConditionalEpsilonNet(
        target_dim=dx_train.shape[1],
        condition_dim=condition_train.shape[1],
        time_dim=32,
        hidden_dim=128,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-5,
    )

    best_val = float("inf")
    best_state = None
    wait = 0

    train_losses = []
    val_losses = []

    for epoch in range(
        1,
        max_epochs + 1,
    ):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            speed_vector,
        )

        val_loss = evaluate_loss(
            model,
            val_loader,
            speed_vector,
            n_mc=10,
            seed=9000,
        )

        train_losses.append(train_loss)

        val_losses.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if epoch == 1 or epoch % 20 == 0:
            print(
                f"{spec_name:>15} | "
                f"epoch={epoch:>3} | "
                f"train={train_loss:.6f} | "
                f"val={val_loss:.6f}"
            )

        if wait >= patience:
            print(f"{spec_name}: " f"early stopping at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError(f"No best state stored for {spec_name}.")

    model.load_state_dict(best_state)

    return {
        "spec_name": spec_name,
        "schedule": schedule.copy(),
        "speed_vector": (speed_vector.detach().clone()),
        "model": model,
        "best_val_loss": best_val,
        "epochs_run": len(train_losses),
        "train_losses": train_losses,
        "val_losses": val_losses,
    }


# 8. Reverse sampler
@torch.no_grad()
def sample_reverse_sde(
    model,
    condition,
    speed_vector,
    n_samples=100,
    n_steps=100,
    eps=1e-3,
    final_denoise=True,
):
    model.eval()

    if condition.ndim == 1:
        condition = condition.unsqueeze(0)

    condition = condition.to(
        device=device,
        dtype=torch.float32,
    ).repeat(
        n_samples,
        1,
    )

    d = dx_train.shape[1]

    x = torch.randn(
        n_samples,
        d,
        device=device,
    )

    grid = torch.linspace(
        1.0,
        eps,
        n_steps + 1,
        device=device,
    )

    for i in range(n_steps):
        u_now = grid[i]
        u_next = grid[i + 1]

        dt = u_now - u_next

        u = torch.full(
            (n_samples,),
            u_now.item(),
            device=device,
        )

        b = beta_vector(
            u,
            speed_vector,
        )

        s = sigma_vector(
            u,
            speed_vector,
        )

        eps_pred = model(
            x,
            u,
            condition,
        )

        score = -eps_pred / s

        reverse_drift = 0.5 * b * x + b * score

        x = x + reverse_drift * dt

        if i < n_steps - 1:
            x = x + torch.sqrt(b * dt) * torch.randn_like(x)

    if final_denoise:
        u = torch.full(
            (n_samples,),
            eps,
            device=device,
        )

        a = alpha_vector(
            u,
            speed_vector,
        )

        s = sigma_vector(
            u,
            speed_vector,
        )

        eps_pred = model(
            x,
            u,
            condition,
        )

        score = -eps_pred / s

        x = (x + s**2 * score) / a

    return x


@torch.no_grad()
def sample_dataset(
    model,
    conditions,
    speed_vector,
    seed,
    n_samples,
    n_steps,
    label,
):
    torch.manual_seed(seed)

    output = []

    for i in range(len(conditions)):
        condition = torch.tensor(
            conditions[i],
            dtype=torch.float32,
        )

        samples_i = sample_reverse_sde(
            model=model,
            condition=condition,
            speed_vector=speed_vector,
            n_samples=n_samples,
            n_steps=n_steps,
        )

        output.append(samples_i.cpu().numpy())

        if (i + 1) % 50 == 0 or i + 1 == len(conditions):
            print(f"{label}: " f"{i+1}/{len(conditions)}")

    return np.stack(
        output,
        axis=0,
    )


# 9. Proper-score helpers
def empirical_crps(
    samples,
    observations,
):
    N, M, d = samples.shape

    term1 = np.mean(
        np.abs(samples - observations[:, None, :]),
        axis=1,
    )

    sorted_samples = np.sort(
        samples,
        axis=1,
    )

    i = np.arange(
        1,
        M + 1,
    ).reshape(
        1,
        M,
        1,
    )

    weights = 2 * i - M - 1

    term2 = (
        np.sum(
            weights * sorted_samples,
            axis=1,
        )
        / M**2
    )

    return term1 - term2


def energy_score(
    samples,
    observations,
):
    N, M, d = samples.shape

    scores = np.empty(N)

    for n in range(N):
        X = samples[n]
        y = observations[n]

        term1 = np.mean(
            np.linalg.norm(
                X - y[None, :],
                axis=1,
            )
        )

        pair_sum = pdist(
            X,
            metric="euclidean",
        ).sum()

        term2 = pair_sum / M**2

        scores[n] = term1 - term2

    return scores


SPECIFICATIONS = {
    "M0_uniform": {
        "condition": "M0",
        "schedule": "uniform",
    },
    "M3_uniform": {
        "condition": "M3",
        "schedule": "uniform",
    },
    "M0_blockwise": {
        "condition": "M0",
        "schedule": "blockwise",
    },
    "M3_blockwise": {
        "condition": "M3",
        "schedule": "blockwise",
    },
}

FAST_MODE = False

if FAST_MODE:
    MAX_EPOCHS = 40
    PATIENCE = 10
    VAL_SAMPLES = 40
    VAL_STEPS = 50
else:
    MAX_EPOCHS = 220
    PATIENCE = 30
    VAL_SAMPLES = 100
    VAL_STEPS = 100


if args.smoke:
    MAX_EPOCHS, PATIENCE, VAL_SAMPLES, VAL_STEPS = 2, 1, 8, 10
spec_objects = {}
validation_rows = []

for spec_name, config in SPECIFICATIONS.items():

    condition_name = config["condition"]

    schedule_name = config["schedule"]

    print("\n" + "=" * 80)

    print(
        "TRAINING",
        spec_name,
        "| condition =",
        condition_name,
        "| schedule =",
        DIFFUSION_SCHEDULES[schedule_name],
    )

    print("=" * 80)

    fit = fit_specification(
        spec_name=spec_name,
        condition_train=CONDITIONS[condition_name]["train"],
        condition_val=CONDITIONS[condition_name]["val"],
        schedule=DIFFUSION_SCHEDULES[schedule_name],
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        batch_size=64,
    )

    val_samples_std = sample_dataset(
        model=fit["model"],
        conditions=CONDITIONS[condition_name]["val"],
        speed_vector=fit["speed_vector"],
        seed=SEED + 5000,
        n_samples=VAL_SAMPLES,
        n_steps=VAL_STEPS,
        label=f"{spec_name} validation",
    )

    val_es = energy_score(
        val_samples_std,
        dx_val,
    ).mean()

    val_crps = empirical_crps(
        val_samples_std,
        dx_val,
    ).mean()

    validation_rows.append(
        {
            "spec": spec_name,
            "condition": condition_name,
            "schedule": schedule_name,
            "condition_dim": CONDITIONS[condition_name]["train"].shape[1],
            "epochs_run": fit["epochs_run"],
            "best_epsilon_val_loss": fit["best_val_loss"],
            "validation_energy_score": val_es,
            "validation_mean_CRPS_std": val_crps,
        }
    )

    fit["val_samples_std"] = val_samples_std

    fit["validation_energy_score"] = val_es

    fit["validation_mean_CRPS_std"] = val_crps

    spec_objects[spec_name] = fit


factorial_validation = (
    pd.DataFrame(validation_rows)
    .sort_values(
        [
            "validation_energy_score",
            "validation_mean_CRPS_std",
        ]
    )
    .reset_index(drop=True)
)

print(factorial_validation.round(6))


# 11. Generate held-out test scenarios
TEST_SAMPLES = 8 if args.smoke else 200
TEST_STEPS = 10 if args.smoke else 200

test_samples_std = {}

for spec_name, config in SPECIFICATIONS.items():

    condition_name = config["condition"]

    fit = spec_objects[spec_name]

    print("\nGenerating test scenarios:", spec_name)

    test_samples_std[spec_name] = sample_dataset(
        model=fit["model"],
        conditions=CONDITIONS[condition_name]["test"],
        speed_vector=fit["speed_vector"],
        seed=SEED + 7000,
        n_samples=TEST_SAMPLES,
        n_steps=TEST_STEPS,
        label=f"{spec_name} test",
    )


# 12. Reconstruct future financial states
state_mean_np = state_mean.to_numpy()
state_std_np = state_std.to_numpy()

change_mean_np = change_mean.to_numpy()
change_std_np = change_std.to_numpy()

conditions_test_state = state_test_std * state_std_np[None, :] + state_mean_np[None, :]

changes_test = dx_test * change_std_np[None, :] + change_mean_np[None, :]

targets_test = conditions_test_state + changes_test


def reconstruct_future_states(
    samples_std,
):
    sampled_changes = (
        samples_std * change_std_np[None, None, :] + change_mean_np[None, None, :]
    )

    return conditions_test_state[:, None, :] + sampled_changes


test_samples = {
    spec_name: reconstruct_future_states(samples_std)
    for spec_name, samples_std in test_samples_std.items()
}


# 13. Conditional Gaussian \(M_3\) benchmark
condition_train_M3 = CONDITIONS["M3"]["train"]

condition_test_M3 = CONDITIONS["M3"]["test"]

Z_train = np.column_stack(
    [
        np.ones(len(condition_train_M3)),
        condition_train_M3,
    ]
)

Z_test = np.column_stack(
    [
        np.ones(len(condition_test_M3)),
        condition_test_M3,
    ]
)

gaussian_coef, *_ = np.linalg.lstsq(
    Z_train,
    dx_train,
    rcond=None,
)

gaussian_mu_train = Z_train @ gaussian_coef

gaussian_mu_test = Z_test @ gaussian_coef

gaussian_residuals = dx_train - gaussian_mu_train

gaussian_cov = np.cov(
    gaussian_residuals,
    rowvar=False,
    ddof=1,
)

gaussian_cov += 1e-8 * np.eye(gaussian_cov.shape[0])

rng = np.random.default_rng(SEED + 8000)

gaussian_samples_std = np.empty(
    (
        len(condition_test_M3),
        TEST_SAMPLES,
        dx_train.shape[1],
    )
)

for i in range(len(condition_test_M3)):
    gaussian_samples_std[i] = rng.multivariate_normal(
        mean=gaussian_mu_test[i],
        cov=gaussian_cov,
        size=TEST_SAMPLES,
    )

gaussian_samples = reconstruct_future_states(gaussian_samples_std)

gaussian_change_mean = (
    gaussian_mu_test * change_std_np[None, :] + change_mean_np[None, :]
)

gaussian_point = conditions_test_state + gaussian_change_mean


# 14. Point metrics
def rmse(pred, actual):
    return np.sqrt(np.mean((pred - actual) ** 2))


def mae(pred, actual):
    return np.mean(np.abs(pred - actual))


point_rows = []

for j, variable in enumerate(variable_names):
    pers_rmse = rmse(
        conditions_test_state[:, j],
        targets_test[:, j],
    )

    pers_mae = mae(
        conditions_test_state[:, j],
        targets_test[:, j],
    )

    for spec_name in SPECIFICATIONS:
        samples = test_samples[spec_name]

        mean_pred = samples[:, :, j].mean(axis=1)

        median_pred = np.median(
            samples[:, :, j],
            axis=1,
        )

        model_rmse = rmse(
            mean_pred,
            targets_test[:, j],
        )

        model_mae = mae(
            median_pred,
            targets_test[:, j],
        )

        point_rows.append(
            {
                "variable": variable,
                "model": spec_name,
                "RMSE": model_rmse,
                "RMSE_skill_vs_persistence": (1.0 - model_rmse / pers_rmse),
                "MAE": model_mae,
                "MAE_skill_vs_persistence": (1.0 - model_mae / pers_mae),
            }
        )

    gauss_rmse = rmse(
        gaussian_point[:, j],
        targets_test[:, j],
    )

    gauss_mae = mae(
        gaussian_point[:, j],
        targets_test[:, j],
    )

    point_rows.append(
        {
            "variable": variable,
            "model": "Gaussian_M3",
            "RMSE": gauss_rmse,
            "RMSE_skill_vs_persistence": (1.0 - gauss_rmse / pers_rmse),
            "MAE": gauss_mae,
            "MAE_skill_vs_persistence": (1.0 - gauss_mae / pers_mae),
        }
    )


factorial_point_results = pd.DataFrame(point_rows)

print(factorial_point_results.round(6))


# 15. CRPS
persistence_crps = np.mean(
    np.abs(conditions_test_state - targets_test),
    axis=0,
)

crps_rows = []

for spec_name in SPECIFICATIONS:

    crps_values = empirical_crps(
        test_samples[spec_name],
        targets_test,
    ).mean(axis=0)

    for j, variable in enumerate(variable_names):
        crps_rows.append(
            {
                "variable": variable,
                "model": spec_name,
                "CRPS": crps_values[j],
                "CRPS_skill_vs_persistence": (
                    1.0 - crps_values[j] / persistence_crps[j]
                ),
            }
        )


gaussian_crps = empirical_crps(
    gaussian_samples,
    targets_test,
).mean(axis=0)

for j, variable in enumerate(variable_names):
    crps_rows.append(
        {
            "variable": variable,
            "model": "Gaussian_M3",
            "CRPS": gaussian_crps[j],
            "CRPS_skill_vs_persistence": (1.0 - gaussian_crps[j] / persistence_crps[j]),
        }
    )


factorial_crps_results = pd.DataFrame(crps_rows)

print(factorial_crps_results.round(6))


# 16. Energy score
persistence_change_std = -change_mean_np / change_std_np

es_persistence = np.linalg.norm(
    dx_test - persistence_change_std[None, :],
    axis=1,
)

energy_rows = []

for spec_name in SPECIFICATIONS:

    es = energy_score(
        test_samples_std[spec_name],
        dx_test,
    )

    energy_rows.append(
        {
            "model": spec_name,
            "mean_energy_score": (es.mean()),
            "median_energy_score": (np.median(es)),
            "skill_vs_persistence": (1.0 - es.mean() / es_persistence.mean()),
        }
    )


es_gaussian = energy_score(
    gaussian_samples_std,
    dx_test,
)

energy_rows.append(
    {
        "model": "Gaussian_M3",
        "mean_energy_score": (es_gaussian.mean()),
        "median_energy_score": (np.median(es_gaussian)),
        "skill_vs_persistence": (1.0 - es_gaussian.mean() / es_persistence.mean()),
    }
)

energy_rows.append(
    {
        "model": "Persistence",
        "mean_energy_score": (es_persistence.mean()),
        "median_energy_score": (np.median(es_persistence)),
        "skill_vs_persistence": 0.0,
    }
)


factorial_energy_results = pd.DataFrame(energy_rows).sort_values("mean_energy_score")

print(factorial_energy_results.round(6))


# 17. Marginal calibration
calibration_rows = []

all_probabilistic_samples = {
    **test_samples,
    "Gaussian_M3": gaussian_samples,
}

for model_name, samples in all_probabilistic_samples.items():

    for level in [
        0.50,
        0.80,
        0.90,
        0.95,
    ]:
        alpha_level = (1.0 - level) / 2.0

        lower = np.quantile(
            samples,
            alpha_level,
            axis=1,
        )

        upper = np.quantile(
            samples,
            1.0 - alpha_level,
            axis=1,
        )

        covered = (targets_test >= lower) & (targets_test <= upper)

        for j, variable in enumerate(variable_names):
            empirical = covered[:, j].mean()

            calibration_rows.append(
                {
                    "variable": variable,
                    "model": model_name,
                    "nominal": level,
                    "empirical": empirical,
                    "calibration_error": (empirical - level),
                    "mean_width": (upper[:, j] - lower[:, j]).mean(),
                }
            )


factorial_calibration_results = pd.DataFrame(calibration_rows)

factorial_calibration_summary = (
    factorial_calibration_results.assign(
        abs_calibration_error=lambda x: np.abs(x["calibration_error"])
    )
    .groupby(
        [
            "model",
            "nominal",
        ],
        as_index=False,
    )
    .agg(
        empirical_coverage=(
            "empirical",
            "mean",
        ),
        mean_abs_calibration_error=(
            "abs_calibration_error",
            "mean",
        ),
        mean_interval_width=(
            "mean_width",
            "mean",
        ),
    )
)

print(factorial_calibration_summary.round(6))


# 18. Block-level probabilistic diagnostics
block_rows = []

model_samples_std = {
    **test_samples_std,
    "Gaussian_M3": gaussian_samples_std,
}

model_samples_original = {
    **test_samples,
    "Gaussian_M3": gaussian_samples,
}

for block_name, idx in BLOCKS.items():

    persistence_change_std_block = -change_mean_np[idx] / change_std_np[idx]

    persistence_es_block = np.linalg.norm(
        dx_test[:, idx] - persistence_change_std_block[None, :],
        axis=1,
    )

    persistence_crps_block = np.mean(
        np.abs(conditions_test_state[:, idx] - targets_test[:, idx])
    )

    for model_name in model_samples_std:

        es_block = energy_score(
            model_samples_std[model_name][:, :, idx],
            dx_test[:, idx],
        )

        crps_block = empirical_crps(
            model_samples_original[model_name][:, :, idx],
            targets_test[:, idx],
        ).mean()

        block_rows.append(
            {
                "block": block_name,
                "model": model_name,
                "energy_score": (es_block.mean()),
                "energy_skill_vs_persistence": (
                    1.0 - es_block.mean() / persistence_es_block.mean()
                ),
                "mean_CRPS": crps_block,
                "mean_CRPS_skill_vs_persistence": (
                    1.0 - crps_block / persistence_crps_block
                ),
            }
        )


factorial_block_results = pd.DataFrame(block_rows)

print(factorial_block_results.round(6))


# 19. Factorial effect decomposition
energy_lookup = factorial_energy_results[
    factorial_energy_results["model"].isin(SPECIFICATIONS.keys())
].set_index("model")["mean_energy_score"]

E00 = energy_lookup["M0_uniform"]

E10 = energy_lookup["M3_uniform"]

E01 = energy_lookup["M0_blockwise"]

E11 = energy_lookup["M3_blockwise"]

macro_gain = E00 - E10

blockwise_gain = E00 - E01

combined_gain = E00 - E11

interaction = combined_gain - macro_gain - blockwise_gain

factorial_effects = pd.DataFrame(
    {
        "effect": [
            "macro_gain",
            "blockwise_gain",
            "combined_gain",
            "interaction",
        ],
        "energy_score_reduction": [
            macro_gain,
            blockwise_gain,
            combined_gain,
            interaction,
        ],
        "relative_to_M0_uniform": [
            macro_gain / E00,
            blockwise_gain / E00,
            combined_gain / E00,
            interaction / E00,
        ],
    }
)

print(factorial_effects.round(6))


# 20. Compact model comparison
summary_rows = []

for model_name in [
    *SPECIFICATIONS.keys(),
    "Gaussian_M3",
]:

    crps_model = factorial_crps_results[factorial_crps_results["model"] == model_name]

    point_model = factorial_point_results[
        factorial_point_results["model"] == model_name
    ]

    energy_model = factorial_energy_results[
        factorial_energy_results["model"] == model_name
    ].iloc[0]

    summary_rows.append(
        {
            "model": model_name,
            "mean_energy_score": (energy_model["mean_energy_score"]),
            "energy_skill_vs_persistence": (energy_model["skill_vs_persistence"]),
            "mean_CRPS_skill_vs_persistence": (
                crps_model["CRPS_skill_vs_persistence"].mean()
            ),
            "CRPS_wins_vs_persistence": int(
                (crps_model["CRPS_skill_vs_persistence"] > 0).sum()
            ),
            "RMSE_wins_vs_persistence": int(
                (point_model["RMSE_skill_vs_persistence"] > 0).sum()
            ),
        }
    )


factorial_comparison_summary = pd.DataFrame(summary_rows).sort_values(
    "mean_energy_score"
)

print(factorial_comparison_summary.round(6))


# 21. Plots
plt.figure(figsize=(9, 5))

plot_energy = factorial_energy_results[
    factorial_energy_results["model"].isin(
        [
            *SPECIFICATIONS.keys(),
            "Gaussian_M3",
            "Persistence",
        ]
    )
]

plt.bar(
    plot_energy["model"],
    plot_energy["mean_energy_score"],
)

plt.xticks(
    rotation=30,
    ha="right",
)

plt.ylabel("Mean energy score")

plt.title("Final combined H=10 model comparison")

plt.tight_layout()
plt.savefig("energy.png", bbox_inches="tight")


plt.figure(figsize=(8, 5))

plt.bar(
    factorial_effects["effect"],
    factorial_effects["energy_score_reduction"],
)

plt.axhline(
    0.0,
    linestyle="--",
)

plt.ylabel("Energy-score reduction")

plt.title("Factorial decomposition: macros and blockwise diffusion")

plt.tight_layout()
plt.savefig("comparison.png", bbox_inches="tight")


# 22. Save outputs, preferred M3-uniform checkpoint, and forecast scenarios
# ============================================================

# ============================================================

FINAL_SPEC = "M3_uniform"

if FINAL_SPEC not in spec_objects:
    raise KeyError(f"{FINAL_SPEC} not found in spec_objects.")

if FINAL_SPEC not in test_samples:
    raise KeyError(f"{FINAL_SPEC} not found in test_samples.")

if FINAL_SPEC not in test_samples_std:
    raise KeyError(f"{FINAL_SPEC} not found in test_samples_std.")


# ------------------------------------------------------------
# 1. Save all final result tables
# ------------------------------------------------------------

factorial_validation.to_csv(
    "final_combo_H10_validation.csv",
    index=False,
)

factorial_point_results.to_csv(
    "final_combo_H10_point_results.csv",
    index=False,
)

factorial_crps_results.to_csv(
    "final_combo_H10_crps_results.csv",
    index=False,
)

factorial_energy_results.to_csv(
    "final_combo_H10_energy_results.csv",
    index=False,
)

factorial_calibration_results.to_csv(
    "final_combo_H10_calibration_results.csv",
    index=False,
)

factorial_calibration_summary.to_csv(
    "final_combo_H10_calibration_summary.csv",
    index=False,
)

factorial_block_results.to_csv(
    "final_combo_H10_block_results.csv",
    index=False,
)

factorial_effects.to_csv(
    "final_combo_H10_factorial_effects.csv",
    index=False,
)

factorial_comparison_summary.to_csv(
    "final_combo_H10_comparison_summary.csv",
    index=False,
)


# ------------------------------------------------------------
# 2. Save preferred trained-model checkpoint
# ------------------------------------------------------------

final_model = spec_objects[FINAL_SPEC]

checkpoint = {
    "H": H,
    "specification": FINAL_SPEC,
    "macro_columns": M3_COLS,
    "state_columns": STATE_COLS,
    "diffusion_schedule": DIFFUSION_SCHEDULES["uniform"],
    "beta_min": BETA_MIN,
    "beta_max": BETA_MAX,
    "seed": SEED,
    "test_samples": TEST_SAMPLES,
    "test_steps": TEST_STEPS,
    "state_mean": state_mean.to_numpy(),
    "state_std": state_std.to_numpy(),
    "macro_mean": macro_mean.to_numpy(),
    "macro_std": macro_std.to_numpy(),
    "change_mean": change_mean.to_numpy(),
    "change_std": change_std.to_numpy(),
    "train_start_date": str(X_train_state.index.min()),
    "train_end_date": str(X_train_state.index.max()),
    "validation_start_date": str(X_val_state.index.min()),
    "validation_end_date": str(X_val_state.index.max()),
    "test_start_date": str(X_test_state.index.min()),
    "test_end_date": str(X_test_state.index.max()),
    "model_state_dict": final_model["model"].state_dict(),
}

torch.save(
    checkpoint,
    "final_M3_uniform_H10.pt",
)


# ------------------------------------------------------------
# 3. Save final forecast-scenario bundle
# ------------------------------------------------------------

origin_dates_np = np.asarray(
    test_origin_dates,
    dtype="datetime64[ns]",
)

target_dates_np = np.asarray(
    test_target_dates,
    dtype="datetime64[ns]",
)

macros_test_raw = M3_test.loc[test_origin_dates, M3_COLS].to_numpy(dtype=np.float64)

np.savez_compressed(
    "final_M3_uniform_H10_scenarios.npz",
    # Generated future states x_{t+H} in original financial units
    samples=test_samples[FINAL_SPEC],
    # Current state x_t in original financial units
    conditions=conditions_test_state,
    # Realized x_{t+H} in original financial units
    targets=targets_test,
    # Forecast-origin and target dates
    dates=origin_dates_np,
    target_dates=target_dates_np,
    # State names
    columns=np.asarray(variable_names),
    # Generated and realized standardized H-step changes
    samples_change_std=test_samples_std[FINAL_SPEC],
    realized_change_std=dx_test,
    # Raw M3 macro information available at the forecast origin
    macros=macros_test_raw,
    macro_columns=np.asarray(M3_COLS),
    # Scaling parameters
    state_mean=state_mean.to_numpy(),
    state_std=state_std.to_numpy(),
    change_mean=change_mean.to_numpy(),
    change_std=change_std.to_numpy(),
)


# ------------------------------------------------------------
# 4. Sanity checks
# ------------------------------------------------------------

assert test_samples[FINAL_SPEC].shape[0] == len(test_origin_dates)
assert test_samples[FINAL_SPEC].shape[2] == len(STATE_COLS)

assert conditions_test_state.shape == targets_test.shape
assert conditions_test_state.shape[1] == len(STATE_COLS)

assert macros_test_raw.shape[0] == len(test_origin_dates)
assert macros_test_raw.shape[1] == len(M3_COLS)


# ------------------------------------------------------------
# 5. Confirmation
# ------------------------------------------------------------

print("Saved all final-combination result tables.")
print("Saved preferred model checkpoint: final_M3_uniform_H10.pt")
print("Saved scenario bundle: final_M3_uniform_H10_scenarios.npz")
print()
print("Final specification:", FINAL_SPEC)
print("Horizon:", H)
print("Macros:", M3_COLS)
print("Diffusion schedule:", DIFFUSION_SCHEDULES["uniform"])
print("Scenario shape:", test_samples[FINAL_SPEC].shape)
print("Test origins:", len(test_origin_dates))
print(
    "Test period:",
    test_origin_dates.min(),
    "->",
    test_target_dates.max(),
)
