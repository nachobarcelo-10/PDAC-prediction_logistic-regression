"""Logistic regression models for pancreatic cancer (PDAC) prediction.

Workflow:
    1. Load the "Debernardi et al 2020" dataset (Kaggle).
    2. Keep a stratified 20% holdout split (never seen during training).
    3. Fit three independent logistic models on the 80% train split.
    4. Evaluate each model on the 20% holdout split.
    5. Save metrics and coefficients to CSV files.
    6. Generate plots (ROC, recall comparison, probability distributions).

Requirements:
    pip install pandas numpy matplotlib scikit-learn statsmodels

Usage:
    python logistic_pancreas_models.py

Outputs (resultados/ folder):
    resultados_resumen.csv      - metrics per model
    resultados_coeficientes.csv - coefficients, p-values, and odds ratios
    roc_curves.png
    recall_comparison.png
    prob_distributions.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = Path(
    r"C:\Users\nacho\.cache\kagglehub\datasets\johnjdavisiv"
    r"\urinary-biomarkers-for-pancreatic-cancer\versions\1"
    r"\Debernardi et al 2020 data.csv"
)

OUTPUT_DIR = Path(r"C:\Users\nacho\pancreas_analisis\resultados")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 20% holdout split (never used during training).
# Rationale: this doubles the holdout from 10%, keeps EPV >= 13
# across models, and follows a standard 80/20 ML split.
CONTROL_SIZE = 0.20
RANDOM_SEED = 42

MODELS: dict[str, list[str]] = {
    "Model 1 - Kaggle variables": [
        "age",
        "sex_male",
        "plasma_CA19_9",
        "creatinine",
        "LYVE1",
        "REG1B",
        "TFF1",
        "REG1A",
    ],
    "Model 2 - Selected variables": [
        "LYVE1",
        "REG1B",
        "age",
        "TFF1",
    ],
    "Model 3 - Model 2 + CA19-9": [
        "LYVE1",
        "REG1B",
        "age",
        "TFF1",
        "plasma_CA19_9",
    ],
}


# ---------------------------------------------------------------------------
# Data loading and preprocessing
# ---------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    """Load CSV data and build required derived variables."""
    df = pd.read_csv(path)
    df["target_pdac"] = (df["diagnosis"] == 3).astype(int)
    df["sex_male"] = df["sex"].map({"M": 1, "F": 0})
    return df


# ---------------------------------------------------------------------------
# Train/holdout split
# ---------------------------------------------------------------------------
def split_train_control(
    df: pd.DataFrame,
    features: list[str],
    test_size: float = CONTROL_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split non-NaN rows into train (80%) and holdout (20%).

    Uses stratification to preserve PDAC prevalence in both partitions.
    """
    cols = features + ["target_pdac"]
    sub = df[cols].dropna().copy()
    train, control = train_test_split(
        sub,
        test_size=test_size,
        random_state=RANDOM_SEED,
        stratify=sub["target_pdac"],
    )
    return train, control


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def fit_and_evaluate(
    train: pd.DataFrame,
    control: pd.DataFrame,
    model_name: str,
    features: list[str],
) -> tuple[dict, pd.DataFrame]:
    """Train logistic regression on `train` and evaluate on `control`."""
    X_train = sm.add_constant(train[features], has_constant="add")
    y_train = train["target_pdac"]

    X_ctrl = sm.add_constant(control[features], has_constant="add")
    y_ctrl = control["target_pdac"]

    fit = sm.Logit(y_train, X_train).fit(disp=False, maxiter=1000)

    y_prob = fit.predict(X_ctrl)
    y_pred = (y_prob >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_ctrl, y_prob)

    metrics: dict = {
        "model": model_name,
        "n_variables": len(features),
        "n_train": len(train),
        "n_control": len(control),
        "pdac_train": int(y_train.sum()),
        "pdac_control": int(y_ctrl.sum()),
        "epv": round(int(y_train.sum()) / len(features), 1),
        "accuracy": round(accuracy_score(y_ctrl, y_pred), 4),
        "precision": round(precision_score(y_ctrl, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_ctrl, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_ctrl, y_pred, zero_division=0), 4),
        "auc_roc": round(auc(fpr, tpr), 4),
        # Kept only for plotting; not persisted in CSV outputs.
        "fpr": fpr,
        "tpr": tpr,
        "y_prob": y_prob.values,
        "y_true": y_ctrl.values,
    }

    coef_df = pd.DataFrame(
        {
            "model": model_name,
            "variable": fit.params.index,
            "coef": fit.params.values,
            "p_value": fit.pvalues.values,
            "odds_ratio": np.exp(fit.params.values),
        }
    )
    return metrics, coef_df


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_roc(metrics_list: list[dict], out_file: Path) -> None:
    """Plot ROC curves for all models on the holdout split."""
    plt.figure(figsize=(8, 6))
    for m in metrics_list:
        plt.plot(
            m["fpr"],
            m["tpr"],
            linewidth=2,
            label=f'{m["model"]} (AUC={m["auc_roc"]:.3f})',
        )
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Azar")
    plt.xlabel("False Positive Rate (1 – Especificidad)")
    plt.ylabel("True Positive Rate (Recall / Sensibilidad)")
    plt.title("ROC curves - Holdout split (20%)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close()


def plot_recall_comparison(metrics_list: list[dict], out_file: Path) -> None:
    """Plot grouped bars for recall, precision, and F1 across models."""
    names = [m["model"].replace(" - ", "\n") for m in metrics_list]
    recalls = [m["recall"] for m in metrics_list]
    precisions = [m["precision"] for m in metrics_list]
    f1s = [m["f1"] for m in metrics_list]

    x = np.arange(len(names))
    ancho = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    bars_r = ax.bar(x - ancho, recalls, ancho, label="Recall", color="#e05c5c")
    bars_p = ax.bar(x, precisions, ancho, label="Precision", color="#5c8de0")
    bars_f = ax.bar(x + ancho, f1s, ancho, label="F1", color="#5cb85c")

    for bar in [*bars_r, *bars_p, *bars_f]:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{bar.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Metric value")
    ax.set_title("Recall, precision, and F1 comparison - Holdout split (20%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close()


def plot_prob_distributions(metrics_list: list[dict], out_file: Path) -> None:
    """Plot P(PDAC) distributions by true class for each model."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    for ax, m in zip(axes, metrics_list):
        pdac_mask = m["y_true"] == 1
        ax.hist(
            m["y_prob"][~pdac_mask],
            bins=20, alpha=0.6, label="No PDAC", color="#5c8de0", density=True,
        )
        ax.hist(
            m["y_prob"][pdac_mask],
            bins=20, alpha=0.6, label="PDAC", color="#e05c5c", density=True,
        )
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="Threshold 0.5")
        ax.set_title(m["model"].replace(" - ", "\n"), fontsize=8)
        ax.set_xlabel("P(PDAC)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Density")
    fig.suptitle(
        "Predicted probability distributions - Holdout split (20%)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    """Train all models and export metrics, coefficients, and plots."""
    df = load_data(DATA_PATH)

    metrics_list: list[dict] = []
    coef_frames: list[pd.DataFrame] = []

    for model_name, features in MODELS.items():
        train, control = split_train_control(df, features)
        metrics, coef_df = fit_and_evaluate(train, control, model_name, features)
        metrics_list.append(metrics)
        coef_frames.append(coef_df)

    plot_cols = ["fpr", "tpr", "y_prob", "y_true"]
    summary_df = pd.DataFrame(metrics_list).drop(columns=plot_cols)
    coefs_df = pd.concat(coef_frames, ignore_index=True)

    summary_df.to_csv(OUTPUT_DIR / "resultados_resumen.csv", index=False)
    coefs_df.to_csv(OUTPUT_DIR / "resultados_coeficientes.csv", index=False)

    plot_roc(metrics_list, OUTPUT_DIR / "roc_curves.png")
    plot_recall_comparison(metrics_list, OUTPUT_DIR / "recall_comparison.png")
    plot_prob_distributions(metrics_list, OUTPUT_DIR / "prob_distributions.png")

    print("\n=== RESULTS ON HOLDOUT SPLIT (20%) ===")
    cols_print = ["model", "n_train", "n_control", "recall", "precision", "f1", "auc_roc"]
    print(summary_df[cols_print].to_string(index=False))
    print(f"\nBest recall : {summary_df.sort_values('recall', ascending=False).iloc[0]['model']}")
    print(f"Best AUC-ROC: {summary_df.sort_values('auc_roc', ascending=False).iloc[0]['model']}")
    print(f"\nCSV files and plots saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
