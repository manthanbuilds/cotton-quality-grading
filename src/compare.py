"""Compare all models on the same held-out test set.   Run:  python -m src.compare"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, recall_score

from src import config
from src.metrics import grade_metrics


def main():
    config.ensure_dirs()
    y = np.load(config.PRED_DIR / "y_test.npy")
    probs = {}
    for key, name in config.MODEL_NAMES.items():
        path = config.PRED_DIR / f"{key}.npy"
        if path.exists():
            probs[name] = np.load(path)
        else:
            print(f"(skipping {name}: run its training script first)")

    rows = [{"Model": name, **grade_metrics(y, p)} for name, p in probs.items()]
    results = pd.DataFrame(rows).round(3)
    results.to_csv(config.REPORT_DIR / "results.csv", index=False)
    header = "| " + " | ".join(results.columns) + " |"
    sep = "|" + "|".join("---" for _ in results.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in results.to_numpy()]
    (config.REPORT_DIR / "results.md").write_text("\n".join([header, sep] + body) + "\n")
    print("\n" + results.to_string(index=False))

    recalls = {name: recall_score(y, p.argmax(1), average=None).round(3).tolist()
               for name, p in probs.items()}
    (config.REPORT_DIR / "per_grade_recall.json").write_text(json.dumps(recalls, indent=2))

    # Bar chart of the two headline metrics
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.38
    x = np.arange(len(results))
    ax.bar(x - width / 2, results["Macro-F1"], width, label="Macro-F1", color="#4C72B0")
    ax.bar(x + width / 2, results["QWK"], width, label="Quadratic weighted kappa",
           color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(": ", ":\n") for n in results["Model"]], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison on the held-out test set (SIMULATED data)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "06_model_comparison.png", dpi=150)
    plt.close(fig)

    # Confusion matrices
    fig, axes = plt.subplots(1, len(probs), figsize=(4.2 * len(probs), 4))
    for ax, (name, p) in zip(np.atleast_1d(axes), probs.items()):
        ConfusionMatrixDisplay.from_predictions(
            y, p.argmax(1), display_labels=config.GRADES, ax=ax, colorbar=False,
            cmap="Blues")
        ax.set_title(name.replace(": ", ":\n"), fontsize=9)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "07_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Learning curves of the neural models
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, label in [("image_cnn", "Image CNN"), ("fusion", "Fusion")]:
        path = config.REPORT_DIR / f"history_{key}.json"
        if path.exists():
            h = json.loads(path.read_text())
            axes[0].plot(h["val_loss"], label=f"{label} val")
            axes[0].plot(h["train_loss"], "--", label=f"{label} train")
            axes[1].plot(h["val_acc"], label=label)
    axes[0].set(title="Loss", xlabel="Epoch")
    axes[1].set(title="Validation accuracy", xlabel="Epoch")
    axes[0].legend(fontsize=8)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "08_learning_curves.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved results + figures to {config.REPORT_DIR}")


if __name__ == "__main__":
    main()
