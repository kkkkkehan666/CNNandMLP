from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader


# -------------------------------------------------------
# Locate project root and results directory
# This file can be run either from:
#   1) project root: python plot_true_vs_pred.py
#   2) results folder: python plot_true_vs_pred.py
# -------------------------------------------------------
def find_project_root() -> Path:
    here = Path.cwd().resolve()

    if (here / "data").exists() and (here / "models").exists():
        return here

    if here.name == "results" and (here.parent / "data").exists() and (here.parent / "models").exists():
        return here.parent

    # fallback: location of this script
    script_dir = Path(__file__).resolve().parent
    if (script_dir / "data").exists() and (script_dir / "models").exists():
        return script_dir
    if script_dir.name == "results" and (script_dir.parent / "data").exists() and (script_dir.parent / "models").exists():
        return script_dir.parent

    raise FileNotFoundError(
        "Cannot find project root. Put this file either in the project root or inside the results folder."
    )


PROJECT_ROOT = find_project_root()
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.mlp import MLP512
from models.CNN import CNN1D


# -------------------------------------------------------
# Helpers copied to match the training preprocessing
# -------------------------------------------------------
class SpectraDataset(Dataset):
    def __init__(self, X: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx]


class MinMaxScaler1D:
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


def moving_average_1d(X: np.ndarray, window: int = 10) -> np.ndarray:
    if window <= 1:
        return X.astype(np.float32)

    kernel = np.ones(window, dtype=np.float64) / window
    Y = np.zeros_like(X, dtype=np.float64)

    for i in range(X.shape[0]):
        Y[i] = np.convolve(X[i], kernel, mode="same")

    return Y.astype(np.float32)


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


def predict_scaled(model: torch.nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []

    loader = DataLoader(SpectraDataset(X), batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)

    return np.vstack(preds).astype(np.float32)


def scaled_to_physical(y_scaled: np.ndarray, ne_scaler: MinMaxScaler1D, Te_scaler: MinMaxScaler1D):
    logne = ne_scaler.inverse_transform(y_scaled[:, 0])
    Te = Te_scaler.inverse_transform(y_scaled[:, 1])
    ne = 10 ** logne
    return logne, ne, Te


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def mse(a, b) -> float:
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def load_model(model_name: str, input_dim: int, device: torch.device):
    model_name = model_name.lower()

    if model_name == "mlp":
        model = MLP512(input_dim=input_dim).to(device)
        path = RESULTS_DIR / "mlp_tl_n200.pt"
    elif model_name == "cnn":
        model = CNN1D(input_dim=input_dim).to(device)
        path = RESULTS_DIR / "cnn_tl_n200.pt"
    else:
        raise ValueError(model_name)

    if not path.exists():
        raise FileNotFoundError(f"Cannot find model checkpoint: {path}")

    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    return model


# -------------------------------------------------------
# Main plotting
# -------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="Show plots interactively.")
    parser.add_argument("--use-ne", action="store_true", help="Also make a physical ne plot with log y-axis.")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Project root:", PROJECT_ROOT)
    print("Results dir:", RESULTS_DIR)
    print("Device:", device)

    # Load experimental data
    X_exp = np.load(PROJECT_ROOT / "data/experimental/TS_spectra.npy")
    ne_exp = np.load(PROJECT_ROOT / "data/experimental/ne.npy")
    Te_exp = np.load(PROJECT_ROOT / "data/experimental/Te.npy")

    input_dim = X_exp.shape[1]

    # Same preprocessing and split as training
    X_exp_sm = moving_average_1d(X_exp, window=10)

    train_idx, val_idx, test_idx = random_split_indices(
        N=X_exp_sm.shape[0],
        train_frac=0.80,
        val_frac=0.10,
        seed=11,
    )

    X_train_raw = X_exp_sm[train_idx]
    X_test_raw = X_exp_sm[test_idx]

    ne_train = ne_exp[train_idx]
    Te_train = Te_exp[train_idx]

    ne_true = ne_exp[test_idx].astype(np.float64)
    Te_true = Te_exp[test_idx].astype(np.float64)
    logne_true = np.log10(ne_true)

    spec_scale = float(np.max(X_train_raw))
    if spec_scale <= 0:
        spec_scale = 1.0

    X_test = (X_test_raw / spec_scale).astype(np.float32)

    ne_scaler = MinMaxScaler1D()
    Te_scaler = MinMaxScaler1D()
    ne_scaler.fit(np.log10(ne_train))
    Te_scaler.fit(Te_train)

    # Load models and predict
    mlp = load_model("mlp", input_dim=input_dim, device=device)
    cnn = load_model("cnn", input_dim=input_dim, device=device)

    mlp_scaled = predict_scaled(mlp, X_test, device=device)
    cnn_scaled = predict_scaled(cnn, X_test, device=device)

    mlp_logne, mlp_ne, mlp_Te = scaled_to_physical(mlp_scaled, ne_scaler, Te_scaler)
    cnn_logne, cnn_ne, cnn_Te = scaled_to_physical(cnn_scaled, ne_scaler, Te_scaler)

    # Print metrics
    print("\nTest metrics:")
    print(f"MLP log10(ne): MSE={mse(mlp_logne, logne_true):.6g}, MAE={mae(mlp_logne, logne_true):.6g}")
    print(f"CNN log10(ne): MSE={mse(cnn_logne, logne_true):.6g}, MAE={mae(cnn_logne, logne_true):.6g}")
    print(f"MLP Te:        MSE={mse(mlp_Te, Te_true):.6g}, MAE={mae(mlp_Te, Te_true):.6g}")
    print(f"CNN Te:        MSE={mse(cnn_Te, Te_true):.6g}, MAE={mae(cnn_Te, Te_true):.6g}")

    # Save prediction arrays for later use
    np.savez(
        RESULTS_DIR / "mlp_cnn_true_vs_pred_test.npz",
        test_idx=test_idx,
        logne_true=logne_true,
        ne_true=ne_true,
        Te_true=Te_true,
        mlp_logne_pred=mlp_logne,
        mlp_ne_pred=mlp_ne,
        mlp_Te_pred=mlp_Te,
        cnn_logne_pred=cnn_logne,
        cnn_ne_pred=cnn_ne,
        cnn_Te_pred=cnn_Te,
    )

    # Save CSV
    csv_path = RESULTS_DIR / "mlp_cnn_true_vs_pred_test.csv"
    header = "test_sample,logne_true,mlp_logne_pred,cnn_logne_pred,ne_true,mlp_ne_pred,cnn_ne_pred,Te_true,mlp_Te_pred,cnn_Te_pred"
    table = np.column_stack([
        np.arange(len(test_idx)),
        logne_true,
        mlp_logne,
        cnn_logne,
        ne_true,
        mlp_ne,
        cnn_ne,
        Te_true,
        mlp_Te,
        cnn_Te,
    ])
    np.savetxt(csv_path, table, delimiter=",", header=header, comments="")
    print(f"\nSaved prediction CSV to: {csv_path}")

    x = np.arange(len(test_idx))

    # -------------------------------------------------------
    # 1. log10(ne) vs test sample index
    # -------------------------------------------------------
    plt.figure(figsize=(12, 5))
    plt.scatter(x, logne_true, s=18, alpha=0.65, label="True log10(ne)")
    plt.plot(x, mlp_logne, linewidth=2, label="MLP predicted log10(ne)")
    plt.plot(x, cnn_logne, linewidth=2, label="CNN predicted log10(ne)")
    plt.xlabel("Test sample index")
    plt.ylabel("log10(ne)")
    plt.title("True vs Predicted log10(ne) on Test Set")
    plt.grid(True, alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "true_vs_pred_logne_index.png", dpi=300)
    if args.show:
        plt.show()
    plt.close()

    # -------------------------------------------------------
    # 2. Te vs test sample index
    # -------------------------------------------------------
    plt.figure(figsize=(12, 5))
    plt.scatter(x, Te_true, s=18, alpha=0.65, label="True Te")
    plt.plot(x, mlp_Te, linewidth=2, label="MLP predicted Te")
    plt.plot(x, cnn_Te, linewidth=2, label="CNN predicted Te")
    plt.xlabel("Test sample index")
    plt.ylabel("Te (eV)")
    plt.title("True vs Predicted Te on Test Set")
    plt.grid(True, alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "true_vs_pred_Te_index.png", dpi=300)
    if args.show:
        plt.show()
    plt.close()

    # -------------------------------------------------------
    # 3. log10(ne) parity plot
    # -------------------------------------------------------
    lo = min(logne_true.min(), mlp_logne.min(), cnn_logne.min())
    hi = max(logne_true.max(), mlp_logne.max(), cnn_logne.max())

    plt.figure(figsize=(6, 6))
    plt.scatter(logne_true, mlp_logne, s=20, alpha=0.65, label="MLP")
    plt.scatter(logne_true, cnn_logne, s=20, alpha=0.65, label="CNN")
    plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=2, label="Perfect prediction")
    plt.xlabel("True log10(ne)")
    plt.ylabel("Predicted log10(ne)")
    plt.title("Prediction Accuracy: log10(ne)")
    plt.grid(True, alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "parity_logne_mlp_cnn.png", dpi=300)
    if args.show:
        plt.show()
    plt.close()

    # -------------------------------------------------------
    # 4. Te parity plot
    # -------------------------------------------------------
    lo = min(Te_true.min(), mlp_Te.min(), cnn_Te.min())
    hi = max(Te_true.max(), mlp_Te.max(), cnn_Te.max())

    plt.figure(figsize=(6, 6))
    plt.scatter(Te_true, mlp_Te, s=20, alpha=0.65, label="MLP")
    plt.scatter(Te_true, cnn_Te, s=20, alpha=0.65, label="CNN")
    plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=2, label="Perfect prediction")
    plt.xlabel("True Te (eV)")
    plt.ylabel("Predicted Te (eV)")
    plt.title("Prediction Accuracy: Te")
    plt.grid(True, alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "parity_Te_mlp_cnn.png", dpi=300)
    if args.show:
        plt.show()
    plt.close()

    # -------------------------------------------------------
    # Optional physical ne plot
    # -------------------------------------------------------
    if args.use_ne:
        plt.figure(figsize=(12, 5))
        plt.scatter(x, ne_true, s=18, alpha=0.65, label="True ne")
        plt.plot(x, mlp_ne, linewidth=2, label="MLP predicted ne")
        plt.plot(x, cnn_ne, linewidth=2, label="CNN predicted ne")
        plt.yscale("log")
        plt.xlabel("Test sample index")
        plt.ylabel("ne (cm$^{-3}$)")
        plt.title("True vs Predicted ne on Test Set")
        plt.grid(True, which="both", alpha=0.35)
        plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "true_vs_pred_ne_index.png", dpi=300)
        if args.show:
            plt.show()
        plt.close()

    print("\nSaved figures:")
    print("  results/true_vs_pred_logne_index.png")
    print("  results/true_vs_pred_Te_index.png")
    print("  results/parity_logne_mlp_cnn.png")
    print("  results/parity_Te_mlp_cnn.png")
    if args.use_ne:
        print("  results/true_vs_pred_ne_index.png")
    print("  results/mlp_cnn_true_vs_pred_test.npz")


if __name__ == "__main__":
    main()
