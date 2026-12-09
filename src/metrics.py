"""Grading metrics. Grades are ORDINAL, so being off by one grade is less bad than by three."""
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


def grade_metrics(y_true, proba) -> dict:
    y_true = np.asarray(y_true)
    pred = np.asarray(proba).argmax(axis=1)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Macro-F1": f1_score(y_true, pred, average="macro"),
        "QWK": cohen_kappa_score(y_true, pred, weights="quadratic"),
        "Within-1-grade": float(np.mean(np.abs(y_true - pred) <= 1)),
        "MAE (grades)": float(np.mean(np.abs(y_true - pred))),
    }
