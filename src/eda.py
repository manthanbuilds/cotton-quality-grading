"""Exploratory data analysis: figures + summary.   Run:  python -m src.eda"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src import config
from src.data import load_images, load_samples

sns.set_theme(style="whitegrid", context="notebook")
GRADE_COLORS = ["#2E8B57", "#8FBC8F", "#E0A030", "#C0504D"]


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / name, dpi=150)
    plt.close(fig)


def plot_grade_distribution(df):
    counts = df["grade"].value_counts().reindex(config.GRADES)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=GRADE_COLORS,
                legend=False, ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v + len(df) * 0.01, f"{v} ({v / len(df):.0%})", ha="center")
    ax.set(title="Grade distribution (A = best)", ylabel="Samples", xlabel="Grade")
    ax.set_ylim(0, counts.max() * 1.15)
    _save(fig, "01_grade_distribution.png")


def plot_hvi_by_grade(df):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.ravel(), config.HVI_COLUMNS):
        sns.boxplot(data=df, x="grade", y=col, order=config.GRADES, hue="grade",
                    hue_order=config.GRADES, palette=GRADE_COLORS, legend=False,
                    fliersize=1.5, ax=ax)
        ax.set(title=config.HVI_LABELS[col], xlabel="Grade", ylabel="")
    _save(fig, "02_hvi_by_grade.png")


def plot_correlation(df):
    d = df[config.HVI_COLUMNS].copy()
    d["grade_score"] = (len(config.GRADES) - 1) - df["y"]  # higher = better grade
    corr = d.corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                annot_kws={"size": 8})
    ax.set_title("Correlation between HVI measurements and grade")
    _save(fig, "03_correlation_heatmap.png")


def plot_image_grid(df, per_grade=8):
    rng = np.random.default_rng(config.SEED)
    fig, axes = plt.subplots(len(config.GRADES), per_grade, figsize=(per_grade * 1.5, 6.4))
    for r, grade in enumerate(config.GRADES):
        sub = df[df["grade"] == grade]
        pick = sub.iloc[rng.choice(len(sub), per_grade, replace=False)]
        imgs = load_images(pick)
        for c in range(per_grade):
            axes[r, c].imshow(imgs[c])
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(f"Grade {grade}", rotation=0, labelpad=30, va="center")
    fig.suptitle("SIMULATED sample photos by grade (photos show colour and trash only)", y=0.995)
    _save(fig, "04_sample_images.png")


def main():
    config.ensure_dirs()
    df = load_samples()
    print(f"Loaded {len(df):,} samples")
    plot_grade_distribution(df)
    plot_hvi_by_grade(df)
    plot_correlation(df)
    plot_image_grid(df)
    summary = {
        "n_samples": int(len(df)),
        "grade_counts": df["grade"].value_counts().sort_index().to_dict(),
        "mean_hvi_by_grade": df.groupby("grade")[config.HVI_COLUMNS].mean().round(2).to_dict("index"),
    }
    (config.REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["grade_counts"]))
    print(f"EDA figures saved to {config.FIG_DIR}")


if __name__ == "__main__":
    main()
