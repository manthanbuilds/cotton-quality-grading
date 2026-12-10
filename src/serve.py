"""Logic behind the Streamlit demo (HVI-based grading). No Streamlit or torch imports.

The demo model is rebuilt at start-up from the SAME simulated data, split and settings
as src/train_tabular.py, so it reproduces the 'HVI only: Gradient Boosting' result.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src import config
from src.data import get_splits
from src.metrics import grade_metrics
from src.simulate import assign_grades, simulate_hvi

# (min, max, step) for each input, matching the ranges used by the simulator
RANGES = {
    "micronaire": (2.8, 5.6, 0.05),
    "uhml_mm": (24.0, 34.0, 0.1),
    "strength_gtex": (20.0, 40.0, 0.5),
    "uniformity_pct": (76.0, 88.0, 0.1),
    "short_fiber_pct": (2.0, 18.0, 0.1),
    "rd_reflectance": (60.0, 85.0, 0.5),
    "plus_b_yellowness": (6.0, 16.0, 0.1),
    "trash_area_pct": (0.05, 3.0, 0.05),
}

PRESETS = {
    "Premium lot": {"micronaire": 4.1, "uhml_mm": 30.5, "strength_gtex": 33.0,
                    "uniformity_pct": 84.0, "short_fiber_pct": 6.0, "rd_reflectance": 79.0,
                    "plus_b_yellowness": 8.2, "trash_area_pct": 0.25},
    "Average lot": {"micronaire": 4.2, "uhml_mm": 28.5, "strength_gtex": 29.0,
                    "uniformity_pct": 82.0, "short_fiber_pct": 8.0, "rd_reflectance": 74.0,
                    "plus_b_yellowness": 9.5, "trash_area_pct": 0.45},
    "Poor lot (short, trashy)": {"micronaire": 5.2, "uhml_mm": 26.0, "strength_gtex": 25.0,
                                 "uniformity_pct": 79.5, "short_fiber_pct": 11.5,
                                 "rd_reflectance": 68.0, "plus_b_yellowness": 12.0,
                                 "trash_area_pct": 1.4},
}


def build_model(n: int = 3000):
    """Simulate HVI data, train gradient boosting on the train split.

    Returns (model, test_metrics). Takes a few seconds, so the app caches it.
    """
    rng = np.random.default_rng(config.SEED)
    df = simulate_hvi(n, rng)
    df["grade"] = assign_grades(df, rng)
    df["y"] = df["grade"].map({g: i for i, g in enumerate(config.GRADES)}).astype(int)
    sp = get_splits(df)
    X, y = df[config.HVI_COLUMNS], df["y"]
    model = Pipeline([("clf", HistGradientBoostingClassifier(
        learning_rate=0.05, max_depth=3, max_iter=300, early_stopping=True,
        random_state=config.SEED))])
    model.fit(X.iloc[sp["train"]], y.iloc[sp["train"]])
    metrics = grade_metrics(y.iloc[sp["test"]], model.predict_proba(X.iloc[sp["test"]]))
    return model, metrics


def predict_grade(model, values: dict) -> np.ndarray:
    """Probabilities for grades A..D (they sum to 1)."""
    row = pd.DataFrame([values])[config.HVI_COLUMNS]
    return model.predict_proba(row)[0]


def top_grade_chance(proba: np.ndarray) -> float:
    """Chance of landing in the top two grades (A or B)."""
    return float(proba[0] + proba[1])


def _clip(name: str, value: float) -> float:
    lo, hi, _ = RANGES[name]
    return float(min(max(value, lo), hi))


def what_if(model, values: dict) -> list:
    """Re-score the lot after one realistic improvement at a time.

    Sorted by the largest gain in the chance of grade A or B. These show what the model
    has learned from the (simulated) data, not guaranteed real-world effects.
    """
    base = top_grade_chance(predict_grade(model, values))
    candidates = [
        ("Reduce trash by 25%", "trash_area_pct", values["trash_area_pct"] * 0.75),
        ("Reduce trash by 50%", "trash_area_pct", values["trash_area_pct"] * 0.50),
        ("Brighter lint (+3 Rd)", "rd_reflectance", values["rd_reflectance"] + 3),
        ("Less yellow (-1.0 +b)", "plus_b_yellowness", values["plus_b_yellowness"] - 1.0),
    ]
    if values["micronaire"] < 3.7:
        candidates.append(("Micronaire to 3.9", "micronaire", 3.9))
    elif values["micronaire"] > 4.5:
        candidates.append(("Micronaire to 4.3", "micronaire", 4.3))

    results = []
    for label, field, new_value in candidates:
        changed = dict(values)
        changed[field] = _clip(field, new_value)
        if changed[field] == values[field]:
            continue  # already at the limit of its range
        score = top_grade_chance(predict_grade(model, changed))
        results.append({"change": label, "new_top_chance": score, "delta": score - base})
    return sorted(results, key=lambda r: -r["delta"])
