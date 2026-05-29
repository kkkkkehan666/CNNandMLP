from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_results_dir() -> Path:
    """
    This script can be placed either:
      1) in the project root next to results/
      2) inside the results/ directory itself
    """
    here = Path(__file__).resolve().parent

    if (here / "mlp_cnn_tl_n200_metrics.csv").exists():
        return here

    if (here / "results").exists():
        return here / "results"

    raise FileNotFoundError(
        "Could not find results directory. Put this plot.py either inside results/ "
        "or in the project root that contains results/."
    )


def save_or_show(fig_path: Path, show: bool) -> None:
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"Saved figure to: {fig_path}")
    if show:
        plt.show()
    plt.close()


def plot_loss_curves(results_dir: Path, show: bool) -> None:
    npz_path = results_dir / "mlp_cnn_tl_n200_metrics.npz"
    if not npz_path.exists():
        print(f"Skipping loss curves: cannot find {npz_path}")
        return

    data = np.load(npz_path, allow_pickle=True)

    mlp_train = data["mlp_train_loss"]
    mlp_val = data["mlp_val_loss"]
    cnn_train = data["cnn_train_loss"]
    cnn_val = data["cnn_val_loss"]

    epochs = np.arange(1, len(mlp_train) + 1)

    plt.figure(figsize=(11, 6))
    plt.plot(epochs, mlp_train, label="MLP train", linewidth=2)
    plt.plot(epochs, mlp_val, "--", label="MLP val", linewidth=2)
    plt.plot(epochs, cnn_train, label="CNN train", linewidth=2)
    plt.plot(epochs, cnn_val, "--", label="CNN val", linewidth=2)

    plt.xlabel("Epoch")
    plt.ylabel("MSE loss on scaled targets")
    plt.title("Fine-tuning loss curves at n = 200")
    plt.grid(True)
    plt.legend()
    save_or_show(results_dir / "plot_loss_curves_n200.png", show)


def plot_metric_bars(results_dir: Path, show: bool) -> None:
    csv_path = results_dir / "mlp_cnn_tl_n200_metrics.csv"
    if not csv_path.exists():
        print(f"Skipping metric plots: cannot find {csv_path}")
        return

    df = pd.read_csv(csv_path)
    df["model"] = df["model"].str.upper()

    # ---- MSE comparison ----
    x = np.arange(len(df["model"]))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, df["mse_log10ne"], width, label="MSE log10(ne)")
    plt.bar(x + width / 2, df["mse_Te"], width, label="MSE Te")
    plt.xticks(x, df["model"])
    plt.ylabel("MSE")
    plt.title("MLP vs CNN: MSE comparison at n = 200")
    plt.grid(True, axis="y")
    plt.legend()
    save_or_show(results_dir / "plot_mse_comparison_n200.png", show)

    # ---- MAE comparison ----
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, df["mae_log10ne"], width, label="MAE log10(ne)")
    plt.bar(x + width / 2, df["mae_Te"], width, label="MAE Te")
    plt.xticks(x, df["model"])
    plt.ylabel("MAE")
    plt.title("MLP vs CNN: MAE comparison at n = 200")
    plt.grid(True, axis="y")
    plt.legend()
    save_or_show(results_dir / "plot_mae_comparison_n200.png", show)

    # ---- Relative error comparison ----
    if {"mre_ne_percent", "mre_Te_percent"}.issubset(df.columns):
        plt.figure(figsize=(8, 5))
        plt.bar(x - width / 2, df["mre_ne_percent"], width, label="MRE ne (%)")
        plt.bar(x + width / 2, df["mre_Te_percent"], width, label="MRE Te (%)")
        plt.xticks(x, df["model"])
        plt.ylabel("Mean relative error (%)")
        plt.title("MLP vs CNN: Relative error comparison at n = 200")
        plt.grid(True, axis="y")
        plt.legend()
        save_or_show(results_dir / "plot_relative_error_comparison_n200.png", show)


def plot_print_summary(results_dir: Path) -> None:
    csv_path = results_dir / "mlp_cnn_tl_n200_metrics.csv"
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path)
    print("\nSummary metrics:")
    print(df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MLP vs CNN n=200 results.")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show figures interactively. By default, figures are only saved and closed.",
    )
    args = parser.parse_args()

    results_dir = find_results_dir()
    print(f"Using results directory: {results_dir}")

    plot_loss_curves(results_dir, show=args.show)
    plot_metric_bars(results_dir, show=args.show)
    plot_print_summary(results_dir)


if __name__ == "__main__":
    main()
