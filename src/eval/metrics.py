import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

EUROSAT_CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


def load_results(path):
    if path.endswith(".csv"):
        return pd.read_csv(path)
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def summarize_runs(results, out_csv=None):
    """Aggregate per-seed runs into mean +/- std accuracy and macro-F1."""
    df = results if isinstance(results, pd.DataFrame) else pd.DataFrame(results)
    summary = (
        df.groupby(["exp", "data"], sort=False)
        .agg(
            test_acc_mean=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),
            f1_mean=("test_f1", "mean"),
            f1_std=("test_f1", "std"),
            trainable_pct=("trainable_pct", "first"),
            sec_mean=("sec", "mean"),
            n_seeds=("seed", "count"),
        )
        .round(3)
    )
    if out_csv:
        summary.to_csv(out_csv)
    return summary


def plot_data_efficiency(summary_df, out_path, exps=None):
    df = summary_df.reset_index()
    frac_order = ["1%", "10%", "100%"]
    x_pos = {f: i for i, f in enumerate(frac_order)}
    if exps is None:
        exps = df["exp"].unique()

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for exp in exps:
        sub = df[(df["exp"] == exp) & (df["data"].isin(frac_order))].copy()
        if sub.empty:
            continue
        sub["x"] = sub["data"].map(x_pos)
        sub = sub.sort_values("x")
        y = sub["test_acc_mean"].values
        yerr = sub["test_acc_std"].fillna(0.0).values
        ax.errorbar(sub["x"].values, y, yerr=yerr, marker="o", capsize=3, label=exp)

    ax.axhline(98.57, color="gray", linestyle="--", linewidth=1, label="Helber et al. R50 (98.57%)")
    ax.axhline(99.20, color="black", linestyle=":", linewidth=1, label="Neumann et al. (99.20%)")

    ax.set_xticks(range(len(frac_order)))
    ax.set_xticklabels(frac_order)
    ax.set_xlabel("Training Data Fraction")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("EuroSAT Transfer Learning Across Data Fractions")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names=None, title="Confusion Matrix", out_path=None):
    names = class_names or EUROSAT_CLASSES
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(len(names)):
        for j in range(len(names)):
            val = cm_norm[i, j]
            color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({val * 100:.0f}%)", ha="center", va="center", color=color, fontsize=7)

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return cm


def plot_misclassified(x_u8, y_true, y_pred, probs, class_names=None, out_path=None, n=12):
    names = class_names or EUROSAT_CLASSES
    imgs = np.array(x_u8)
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        print("No misclassified samples found.")
        return

    # Show the most confident mistakes first
    confs = probs[wrong, y_pred[wrong]]
    order = wrong[np.argsort(-confs)[:n]]

    cols = 4
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 2.9))
    axes = np.array(axes).flatten()

    for ax in axes:
        ax.axis("off")

    for ax, idx in zip(axes, order):
        img = imgs[idx]
        if img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        ax.imshow(img)
        conf = probs[idx, y_pred[idx]] * 100.0
        ax.set_title(f"T: {names[y_true[idx]]}\nP: {names[y_pred[idx]]} ({conf:.0f}%)", fontsize=8)

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.eval.metrics <eurosat_results.jsonl|csv> [out_dir]")
        sys.exit(1)

    in_path = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(in_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    df = load_results(in_path)
    summary = summarize_runs(df, out_csv=os.path.join(out_dir, "eurosat_summary.csv"))
    print(summary.to_string())
    plot_data_efficiency(summary, os.path.join(out_dir, "data_efficiency.png"))
    print("Saved summary and data_efficiency.png to", out_dir)
