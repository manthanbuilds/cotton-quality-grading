# AI Cotton Quality Grading: Photos + Fibre Measurements

[![tests](https://github.com/manthanbuilds/cotton-quality-grading/actions/workflows/tests.yml/badge.svg)](https://github.com/manthanbuilds/cotton-quality-grading/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A **multimodal deep learning** project that grades cotton samples (A = best, D = lowest) from two
sources of evidence, the way a human classer uses both eyes and instruments:

1. a **photo** of the sample (a CNN looks at colour and trash), and
2. **HVI fibre measurements**: micronaire, length, strength, uniformity, brightness (Rd),
   yellowness (+b) and trash area.

It compares HVI-only models, an image-only CNN, and a **fusion network** that combines both.

> ## Important: this repo uses simulated data
> Public datasets that pair a **photo + HVI values + grade for the same sample** are not freely
> available. So the project ships with a documented simulator (`src/simulate.py`) that creates
> such a dataset, and every number below comes from **simulated data**.
> **They show that the pipeline works, not how accurate it would be on real cotton.**
> The code reads a simple `samples.csv` + `images/` folder, so you can drop in real data
> (see [Use your own data](#use-your-own-data)) and re-run everything.

## Why this problem matters

Cotton price depends on grade, and grading is mostly manual or done on lab instruments, which is
slow, subjective and costly. Cheap AI grading from a phone photo plus a few measurements could
give farmers and small traders a faster, more consistent second opinion.

## Results (simulated data, 600 held-out test samples)

| Model | Accuracy | Macro-F1 | QWK | Within 1 grade | MAE (grades) |
|---|---|---|---|---|---|
| HVI only: Logistic Regression | 0.667 | 0.666 | 0.774 | 0.992 | 0.342 |
| HVI only: Gradient Boosting | 0.657 | 0.653 | 0.768 | 0.993 | 0.350 |
| Image only: CNN | 0.498 | 0.489 | 0.583 | 0.955 | 0.550 |
| **Fusion: CNN + HVI** | **0.700** | **0.700** | **0.797** | 0.993 | **0.307** |

Chance level (always guessing the most common grade) is 35% accuracy.
**QWK** (quadratic weighted kappa) is the right headline metric because grades are *ordered*:
predicting B for a true A is a smaller mistake than predicting D.

![Model comparison](reports/figures/06_model_comparison.png)

### What the experiment shows, and what it does not

- **Images alone are limited (about 50% accuracy).** A photo shows colour and trash, but not
  fibre length, strength or micronaire. That is also true of real photos.
- **HVI measurements carry most of the signal.** Permutation importance ranks fibre length
  (0.165) and strength (0.103) far above colour and trash (about 0.04 each).
- **Fusion scored highest**, but the gap over HVI-only logistic regression is 3.3 points of
  accuracy on 600 test samples (roughly one standard error of 1.9 points) from a single seed
  and split. Treat it as *suggestive, not proven*. Repeated runs or cross-validation would be
  needed to confirm it.
- **Much of this is true by construction**, because the simulator makes grades depend on HVI
  values and photos on colour and trash only. That is exactly why real data is the next step.

![Confusion matrices](reports/figures/07_confusion_matrices.png)

## Exploratory data analysis

![HVI by grade](reports/figures/02_hvi_by_grade.png)
![Sample photos](reports/figures/04_sample_images.png)

<details>
<summary>More figures</summary>

![Grade distribution](reports/figures/01_grade_distribution.png)
![Correlation](reports/figures/03_correlation_heatmap.png)
![HVI importance](reports/figures/05_hvi_importance.png)
![Learning curves](reports/figures/08_learning_curves.png)

</details>

## Method

1. **Data:** 3,000 samples, each with 8 HVI values, a 64x64 photo and an ordinal grade
   (A 15%, B 35%, C 35%, D 15%). One stratified 64/16/20 train/validation/test split shared by
   all models, with normalisation fitted on the training set only.
2. **HVI-only models:** Logistic Regression and Gradient Boosting (scikit-learn).
3. **Image CNN (PyTorch):** 4 conv blocks (Conv, BatchNorm, ReLU, MaxPool), global average
   pooling, dropout. Flip augmentation only, because **colour jitter would destroy the grade
   signal**.
4. **Fusion network:** the CNN embedding (64) is concatenated with an MLP embedding of the HVI
   values (32), then classified. Trained end to end.
5. **Training:** AdamW, learning-rate scheduling, early stopping on a validation split.
6. **Evaluation:** accuracy, macro-F1, quadratic weighted kappa, within-one-grade accuracy,
   MAE in grade steps, per-grade recall, confusion matrices.

## Run it

Requires Python 3.10+.

```bash
git clone https://github.com/manthanbuilds/cotton-quality-grading.git
cd cotton-quality-grading
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py                  # simulate data, EDA, train everything, compare
pytest                             # unit tests
```

Run from the project root. Individual steps: `python -m src.simulate`, `src.eda`,
`src.train_tabular`, `src.train_image`, `src.train_fusion`, `src.compare`.
On a laptop CPU the full run takes a few minutes.

## Use your own data

Create a folder, for example `data/real/`, containing:

```
data/real/
├── samples.csv
└── images/            # your photos (any size, they are resized to 64x64)
```

`samples.csv` needs these columns (one row per sample):

| column | meaning |
|---|---|
| `sample_id` | any unique id |
| `image_file` | path relative to the folder, e.g. `images/S001.jpg` |
| `grade` | one of `A`, `B`, `C`, `D` (edit `GRADES` in `src/config.py` for other systems) |
| `micronaire`, `uhml_mm`, `strength_gtex`, `uniformity_pct`, `short_fiber_pct`, `rd_reflectance`, `plus_b_yellowness`, `trash_area_pct` | HVI measurements |

Then run `COTTON_DATA_DIR=data/real python run_all.py`. Missing columns or unknown grades raise
a clear error. Real photos are usually larger and noisier, so increase `IMG_SIZE` in
`src/config.py` and consider transfer learning (see below).

## Project structure

```
cotton-quality-grading/
├── run_all.py            # full pipeline
├── src/
│   ├── config.py         # paths, grades, HVI columns
│   ├── simulate.py       # documented data simulator
│   ├── data.py           # loading, validation, splits
│   ├── metrics.py        # ordinal grading metrics
│   ├── eda.py            # figures + summary
│   ├── train_tabular.py  # HVI-only models + importance
│   ├── models.py         # ImageCNN and FusionNet
│   ├── trainer.py        # training loop (early stopping, augmentation)
│   ├── train_image.py    # image-only CNN
│   ├── train_fusion.py   # fusion network
│   ├── torch_prep.py     # tensors and normalisation
│   └── compare.py        # results table and plots
├── tests/                # pytest (data, metrics, model shapes)
└── reports/              # generated figures and result tables
```

## Limitations and next steps

- **Simulated data** is the main limitation. Next step: collect or obtain real paired data.
- Single seed and split; add repeated cross-validation and confidence intervals.
- Real photos need a stronger backbone: fine-tune a pretrained ResNet or EfficientNet.
- Add Grad-CAM to show which image regions drive a prediction.
- Ordinal-aware loss (for example CORAL) instead of plain cross-entropy.
- A Streamlit app: upload a photo, enter HVI values, get a grade with an explanation.

## Background

Image-based and machine-learning cotton grading is an active research area. One example is
*An image processing and machine learning solution to automate Egyptian cotton lint grading*
(Fisher et al., 2022), which motivated the idea of grading from photos.

## Tech stack

Python, PyTorch, scikit-learn, pandas, NumPy, Pillow, Matplotlib, Seaborn, pytest, GitHub Actions.
