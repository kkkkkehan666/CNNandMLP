from __future__ import annotations

import os
import sys
import copy
import csv
import argparse
import numpy as np

# Add project root to sys.path so "models" can be imported.
# This assumes this file is placed in TLforTS/train/.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from models.mlp import MLP512, freeze_first_two_linear_layers
from models.CNN import CNN1D, freeze_first_two_conv_layers


# ----------------------------
# Basic utilities
# ----------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(model_name: str, input_dim: int, device: torch.device) -> nn.Module:
    model_name = model_name.lower()
    if model_name == "mlp":
        return MLP512(input_dim=input_dim).to(device)
    if model_name == "cnn":
        return CNN1D(input_dim=input_dim).to(device)
    raise ValueError("model_name must be 'mlp' or 'cnn'")


def freeze_for_transfer(model: nn.Module, model_name: str) -> None:
    model_name = model_name.lower()
    if model_name == "mlp":
        freeze_first_two_linear_layers(model)
    elif model_name == "cnn":
        freeze_first_two_conv_layers(model)
    else:
        raise ValueError("model_name must be 'mlp' or 'cnn'")


def moving_average_1d(X: np.ndarray, window: int = 10) -> np.ndarray:
    """Moving average along the last axis."""
    if window <= 1:
        return X.astype(np.float32)

    kernel = np.ones(window, dtype=np.float64) / window
    Y = np.zeros_like(X, dtype=np.float64)

    for i in range(X.shape[0]):
        Y[i] = np.convolve(X[i], kernel, mode="same")

    return Y.astype(np.float32)


class MinMaxScaler1D:
    """Min-max scaler for 1D arrays."""
    def __init__(self):
        self.xmin = None
        self.xmax = None

    def fit(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.xmin = float(np.min(x))
        self.xmax = float(np.max(x))
        if self.xmax <= self.xmin:
            self.xmax = self.xmin + 1e-12

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return ((x - self.xmin) / (self.xmax - self.xmin)).astype(np.float32)

    def inverse_transform(self, x_scaled: np.ndarray) -> np.ndarray:
        x_scaled = np.asarray(x_scaled, dtype=np.float64)
        return (x_scaled * (self.xmax - self.xmin) + self.xmin).astype(np.float64)


def random_split_indices(N: int, train_frac: float, val_frac: float, seed: int = 11):
    rng = np.random.default_rng(seed)
    idx = np.arange(N)
    rng.shuffle(idx)

    n_train = int(round(train_frac * N))
    n_val = int(round(val_frac * N))

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    return train_idx, val_idx, test_idx


class SpectraDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


# ----------------------------
# Training / prediction
# ----------------------------
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float,
    epochs: int,
    verbose_every: int = 25,
):
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
    )
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    for ep in range(1, epochs + 1):
        model.train()
        train_losses = []

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        model.eval()
        val_losses = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                val_losses.append(loss_fn(pred, yb).item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        if ep == 1 or ep == epochs or ep % verbose_every == 0:
            print(f"epoch {ep:4d}/{epochs} | train_loss={train_loss:.6g} | val_loss={val_loss:.6g}")

    model.load_state_dict(best_state)
    return model, history


def predict_scaled(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    dummy_y = np.zeros((X.shape[0], 2), dtype=np.float32)
    loader = DataLoader(
        SpectraDataset(X, dummy_y),
        batch_size=batch_size,
        shuffle=False,
    )

    model.eval()
    preds = []

    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)

    return np.vstack(preds).astype(np.float32)


def scaled_to_physical(
    y_scaled: np.ndarray,
    ne_scaler: MinMaxScaler1D,
    Te_scaler: MinMaxScaler1D,
):
    log10_ne = ne_scaler.inverse_transform(y_scaled[:, 0])
    Te = Te_scaler.inverse_transform(y_scaled[:, 1])
    ne = 10.0 ** log10_ne
    return log10_ne, ne, Te


def compute_metrics(
    y_pred_scaled: np.ndarray,
    ne_true_cm3: np.ndarray,
    Te_true_eV: np.ndarray,
    ne_scaler: MinMaxScaler1D,
    Te_scaler: MinMaxScaler1D,
) -> dict:
    pred_log10_ne, pred_ne, pred_Te = scaled_to_physical(y_pred_scaled, ne_scaler, Te_scaler)

    true_ne = ne_true_cm3.astype(np.float64)
    true_log10_ne = np.log10(true_ne)
    true_Te = Te_true_eV.astype(np.float64)

    return {
        "mse_log10ne": float(np.mean((pred_log10_ne - true_log10_ne) ** 2)),
        "mae_log10ne": float(np.mean(np.abs(pred_log10_ne - true_log10_ne))),
        "mse_Te": float(np.mean((pred_Te - true_Te) ** 2)),
        "mae_Te": float(np.mean(np.abs(pred_Te - true_Te))),
        "mae_ne_cm3": float(np.mean(np.abs(pred_ne - true_ne))),
        "mre_ne_percent": float(np.mean(np.abs(pred_ne - true_ne) / (np.abs(true_ne) + 1e-12)) * 100.0),
        "mre_Te_percent": float(np.mean(np.abs(pred_Te - true_Te) / (np.abs(true_Te) + 1e-12)) * 100.0),
    }


# ----------------------------
# Plotting
# ----------------------------
def save_loss_plot(histories: dict, out_path: str) -> None:
    plt.figure(figsize=(8, 5))

    for model_name, history in histories.items():
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        plt.plot(epochs, history["train_loss"], label=f"{model_name.upper()} train")
        plt.plot(epochs, history["val_loss"], linestyle="--", label=f"{model_name.upper()} val")

    plt.xlabel("Epoch")
    plt.ylabel("MSE loss on scaled targets")
    plt.title("Fine-tuning loss curves at n = 200")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_metric_bar_plot(results: list[dict], metric_key: str, ylabel: str, title: str, out_path: str) -> None:
    names = [row["model"].upper() for row in results]
    values = [row[metric_key] for row in results]

    plt.figure(figsize=(6, 5))
    plt.bar(names, values)
    plt.xlabel("Model")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.show()


# ----------------------------
# Main experiment
# ----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Train MLP and CNN at fixed n=200 and compare test MSE/MAE."
    )
    parser.add_argument("--n-train", type=int, default=200, help="Number of experimental training samples.")
    parser.add_argument("--pretrain-epochs", type=int, default=500, help="Synthetic pretraining epochs.")
    parser.add_argument("--finetune-epochs", type=int, default=100, help="Experimental fine-tuning epochs.")
    parser.add_argument("--lr", type=float, default=1.301e-3, help="Learning rate.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--seed", type=int, default=11, help="Random seed.")
    parser.add_argument("--no-show", action="store_true", help="Close figures after saving.")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    os.makedirs("results", exist_ok=True)

    device = get_device()
    print("Project root:", PROJECT_ROOT)
    print("Device:", device)

    # ----------------------------
    # Load data
    # ----------------------------
    X_synth = np.load("data/synthetic/ts_synth_X.npy")
    y_synth = np.load("data/synthetic/ts_synth_y.npy")
    ne_synth = y_synth[:, 0]
    Te_synth = y_synth[:, 1]

    X_exp = np.load("data/experimental/TS_spectra.npy")
    ne_exp = np.load("data/experimental/ne.npy")
    Te_exp = np.load("data/experimental/Te.npy")

    print("Synthetic:", X_synth.shape, y_synth.shape)
    print("Experimental:", X_exp.shape, ne_exp.shape, Te_exp.shape)

    if X_synth.shape[1] != X_exp.shape[1]:
        raise ValueError(
            f"Bin mismatch: synthetic has {X_synth.shape[1]} bins, "
            f"but experimental has {X_exp.shape[1]} bins."
        )

    input_dim = X_exp.shape[1]

    # ----------------------------
    # Preprocess and split
    # ----------------------------
    X_exp_sm = moving_average_1d(X_exp, window=10)

    exp_train_idx, exp_val_idx, exp_test_idx = random_split_indices(
        N=X_exp_sm.shape[0],
        train_frac=0.80,
        val_frac=0.10,
        seed=args.seed,
    )

    X_exp_train_raw = X_exp_sm[exp_train_idx]
    X_exp_val_raw = X_exp_sm[exp_val_idx]
    X_exp_test_raw = X_exp_sm[exp_test_idx]

    ne_train = ne_exp[exp_train_idx]
    Te_train = Te_exp[exp_train_idx]
    ne_val = ne_exp[exp_val_idx]
    Te_val = Te_exp[exp_val_idx]
    ne_test = ne_exp[exp_test_idx]
    Te_test = Te_exp[exp_test_idx]

    n_train = min(args.n_train, X_exp_train_raw.shape[0])
    rng = np.random.default_rng(args.seed)
    perm = np.arange(X_exp_train_raw.shape[0])
    rng.shuffle(perm)
    sub_idx = perm[:n_train]

    # Scale spectra using experimental train max only.
    spec_scale = float(np.max(X_exp_train_raw))
    if spec_scale <= 0:
        spec_scale = 1.0

    X_synth_scaled = (X_synth / spec_scale).astype(np.float32)
    X_exp_train = (X_exp_train_raw / spec_scale).astype(np.float32)
    X_exp_val = (X_exp_val_raw / spec_scale).astype(np.float32)
    X_exp_test = (X_exp_test_raw / spec_scale).astype(np.float32)

    # Target scaling: fit on experimental train set only.
    ne_scaler = MinMaxScaler1D()
    Te_scaler = MinMaxScaler1D()
    ne_scaler.fit(np.log10(ne_train))
    Te_scaler.fit(Te_train)

    def make_targets(ne_cm3: np.ndarray, Te_eV: np.ndarray) -> np.ndarray:
        ne_log10 = np.log10(ne_cm3.astype(np.float64))
        ne_scaled = ne_scaler.transform(ne_log10)
        Te_scaled = Te_scaler.transform(Te_eV.astype(np.float64))
        return np.stack([ne_scaled, Te_scaled], axis=1).astype(np.float32)

    y_synth_scaled = make_targets(ne_synth, Te_synth)
    y_exp_train = make_targets(ne_train, Te_train)
    y_exp_val = make_targets(ne_val, Te_val)

    # Synthetic train/val split for pretraining.
    syn_train_idx, syn_val_idx, _ = random_split_indices(
        N=X_synth_scaled.shape[0],
        train_frac=0.675,
        val_frac=0.075,
        seed=args.seed,
    )

    syn_train_loader = DataLoader(
        SpectraDataset(X_synth_scaled[syn_train_idx], y_synth_scaled[syn_train_idx]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    syn_val_loader = DataLoader(
        SpectraDataset(X_synth_scaled[syn_val_idx], y_synth_scaled[syn_val_idx]),
        batch_size=args.batch_size,
        shuffle=False,
    )

    exp_train_loader = DataLoader(
        SpectraDataset(X_exp_train[sub_idx], y_exp_train[sub_idx]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    exp_val_loader = DataLoader(
        SpectraDataset(X_exp_val, y_exp_val),
        batch_size=args.batch_size,
        shuffle=False,
    )

    print(f"\nUsing n = {n_train} experimental samples for fine-tuning.")

    # ----------------------------
    # Train MLP and CNN
    # ----------------------------
    results = []
    finetune_histories = {}

    for model_name in ["mlp", "cnn"]:
        model_label = model_name.upper()
        print(f"\n==============================")
        print(f"Training {model_label}")
        print(f"==============================")

        # Pretrain on synthetic data.
        print(f"\n--- Pretraining {model_label} on synthetic data ---")
        base_model = build_model(model_name, input_dim, device)
        base_model, _ = train_model(
            base_model,
            syn_train_loader,
            syn_val_loader,
            device=device,
            lr=args.lr,
            epochs=args.pretrain_epochs,
            verbose_every=max(1, args.pretrain_epochs // 10),
        )

        # Fine-tune on n=200 experimental data.
        print(f"\n--- Fine-tuning {model_label} on experimental data, n = {n_train} ---")
        model = build_model(model_name, input_dim, device)
        model.load_state_dict(copy.deepcopy(base_model.state_dict()))
        freeze_for_transfer(model, model_name)

        model, ft_history = train_model(
            model,
            exp_train_loader,
            exp_val_loader,
            device=device,
            lr=args.lr,
            epochs=args.finetune_epochs,
            verbose_every=max(1, args.finetune_epochs // 10),
        )

        finetune_histories[model_name] = ft_history

        # Evaluate on experimental test set.
        pred_test_scaled = predict_scaled(model, X_exp_test, device=device)
        metrics = compute_metrics(
            pred_test_scaled,
            ne_true_cm3=ne_test,
            Te_true_eV=Te_test,
            ne_scaler=ne_scaler,
            Te_scaler=Te_scaler,
        )

        row = {"model": model_name, "n_train": n_train}
        row.update(metrics)
        results.append(row)

        print(f"\n{model_label} test metrics:")
        print(f"  MSE log10(ne): {metrics['mse_log10ne']:.6g}")
        print(f"  MAE log10(ne): {metrics['mae_log10ne']:.6g}")
        print(f"  MSE Te:        {metrics['mse_Te']:.6g}")
        print(f"  MAE Te:        {metrics['mae_Te']:.6g}")
        print(f"  MRE ne (%):    {metrics['mre_ne_percent']:.6g}")
        print(f"  MRE Te (%):    {metrics['mre_Te_percent']:.6g}")

        torch.save(model.state_dict(), f"results/{model_name}_tl_n{n_train}.pt")

    # ----------------------------
    # Save metrics
    # ----------------------------
    csv_path = f"results/mlp_cnn_tl_n{n_train}_metrics.csv"
    npz_path = f"results/mlp_cnn_tl_n{n_train}_metrics.npz"

    fieldnames = [
        "model",
        "n_train",
        "mse_log10ne",
        "mae_log10ne",
        "mse_Te",
        "mae_Te",
        "mae_ne_cm3",
        "mre_ne_percent",
        "mre_Te_percent",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    np.savez(
        npz_path,
        results=np.array(results, dtype=object),
        mlp_train_loss=np.array(finetune_histories["mlp"]["train_loss"], dtype=np.float64),
        mlp_val_loss=np.array(finetune_histories["mlp"]["val_loss"], dtype=np.float64),
        cnn_train_loss=np.array(finetune_histories["cnn"]["train_loss"], dtype=np.float64),
        cnn_val_loss=np.array(finetune_histories["cnn"]["val_loss"], dtype=np.float64),
    )

    print(f"\nSaved metrics to: {csv_path}")
    print(f"Saved arrays to:  {npz_path}")

    print("\nSummary:")
    for row in results:
        print(
            f"{row['model'].upper():>3s} | "
            f"MSE log10(ne)={row['mse_log10ne']:.6g}, "
            f"MAE log10(ne)={row['mae_log10ne']:.6g}, "
            f"MSE Te={row['mse_Te']:.6g}, "
            f"MAE Te={row['mae_Te']:.6g}"
        )

    # ----------------------------
    # Plots
    # ----------------------------
    loss_plot_path = f"results/mlp_cnn_tl_n{n_train}_loss_curves.png"
    save_loss_plot(finetune_histories, loss_plot_path)

    save_metric_bar_plot(
        results,
        metric_key="mse_log10ne",
        ylabel="MSE log10(ne)",
        title=f"Density MSE comparison, n = {n_train}",
        out_path=f"results/mlp_cnn_tl_n{n_train}_mse_log10ne.png",
    )

    save_metric_bar_plot(
        results,
        metric_key="mae_log10ne",
        ylabel="MAE log10(ne)",
        title=f"Density MAE comparison, n = {n_train}",
        out_path=f"results/mlp_cnn_tl_n{n_train}_mae_log10ne.png",
    )

    save_metric_bar_plot(
        results,
        metric_key="mse_Te",
        ylabel="MSE Te (eV$^2$)",
        title=f"Temperature MSE comparison, n = {n_train}",
        out_path=f"results/mlp_cnn_tl_n{n_train}_mse_Te.png",
    )

    save_metric_bar_plot(
        results,
        metric_key="mae_Te",
        ylabel="MAE Te (eV)",
        title=f"Temperature MAE comparison, n = {n_train}",
        out_path=f"results/mlp_cnn_tl_n{n_train}_mae_Te.png",
    )

    if args.no_show:
        plt.close("all")


if __name__ == "__main__":
    main()
