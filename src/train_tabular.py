"""HVI-only models (scikit-learn).   Run:  python -m src.train_tabular"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.data import get_splits, load_samples


def main():
    config.ensure_dirs()
    df = load_samples()
    sp = get_splits(df)
    X = df[config.HVI_COLUMNS]
    y = df["y"].to_numpy()
    Xtr, ytr = X.iloc[sp["train"]], y[sp["train"]]
    Xva, yva = X.iloc[sp["val"]], y[sp["val"]]
    Xte, yte = X.iloc[sp["test"]], y[sp["test"]]
    np.save(config.PRED_DIR / "y_test.npy", yte)

    models = {
        "hvi_logreg": Pipeline([("scale", StandardScaler()),
                                ("clf", LogisticRegression(max_iter=3000))]),
        "hvi_gb": Pipeline([("clf", HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=3, max_iter=300, early_stopping=True,
            random_state=config.SEED))]),
    }
    val_acc = {}
    for key, model in models.items():
        model.fit(Xtr, ytr)
        val_acc[key] = float(accuracy_score(yva, model.predict(Xva)))
        np.save(config.PRED_DIR / f"{key}.npy", model.predict_proba(Xte))
        print(f"{config.MODEL_NAMES[key]:32s} val accuracy = {val_acc[key]:.3f}")

    # Which HVI measurements matter most for the grade?
    result = permutation_importance(models["hvi_gb"], Xte, yte, scoring="f1_macro",
                                    n_repeats=10, random_state=config.SEED)
    order = np.argsort(result.importances_mean)
    names = [config.HVI_LABELS[config.HVI_COLUMNS[i]] for i in order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(names, result.importances_mean[order], xerr=result.importances_std[order],
            color="#4C72B0")
    ax.set(xlabel="Drop in macro-F1 when feature is shuffled",
           title="Which HVI measurements drive the grade? (Gradient Boosting)")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "05_hvi_importance.png", dpi=150)
    plt.close(fig)

    importance = {config.HVI_COLUMNS[i]: round(float(result.importances_mean[i]), 4)
                  for i in order[::-1]}
    (config.REPORT_DIR / "tabular_results.json").write_text(
        json.dumps({"val_accuracy": val_acc, "permutation_importance": importance}, indent=2))
    print("Importance:", importance)


if __name__ == "__main__":
    main()
