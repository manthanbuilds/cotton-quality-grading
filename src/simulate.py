"""Simulate a paired cotton dataset: HVI measurements + a sample photo + a grade.

WHY SIMULATE: public datasets that pair a photo, HVI values and a grade for the same
sample are not freely available. This generator lets the whole pipeline run and be
tested end to end. Results on this data show that the PIPELINE works; they are NOT
real-world accuracy. To use real data, see "Use your own data" in the README.

Design (so the simulation is physically sensible, not random):
- HVI values are correlated through a hidden "lot quality" (long fibre tends to be strong).
- The grade comes from a weighted quality score of the HVI values (+ noise that mimics
  disagreement between human classers), cut into 4 ordinal grades A (best) to D.
- The photo only shows colour (brightness, yellowness) and trash specks.
  It cannot show fibre length, strength or micronaire. This is true of real photos too.

Run:  python -m src.simulate --n 3000
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src import config


def simulate_hvi(n: int, rng: np.random.Generator) -> pd.DataFrame:
    z = rng.normal(size=n)  # hidden lot quality
    micro = np.clip(rng.normal(4.2, 0.55, n), 2.8, 5.6)
    uhml = np.clip(28.5 + 1.2 * z + rng.normal(0, 1.0, n), 24, 34)
    strength = np.clip(29 + 2.0 * z + rng.normal(0, 2.0, n), 20, 40)
    unif = np.clip(82 + 1.0 * z + rng.normal(0, 1.2, n), 76, 88)
    short_fiber = np.clip(8 - 0.9 * z + rng.normal(0, 1.3, n), 2, 18)
    rd = np.clip(74 + 2.0 * z + rng.normal(0, 3.5, n), 60, 85)
    plus_b = np.clip(9.5 - 0.8 * z - 0.05 * (rd - 74) + rng.normal(0, 1.3, n), 6, 16)
    trash = np.clip(np.exp(rng.normal(np.log(0.45) - 0.15 * z, 0.55, n)), 0.05, 3.0)
    return pd.DataFrame({
        "micronaire": micro, "uhml_mm": uhml, "strength_gtex": strength,
        "uniformity_pct": unif, "short_fiber_pct": short_fiber,
        "rd_reflectance": rd, "plus_b_yellowness": plus_b, "trash_area_pct": trash,
    }).round(2)


def assign_grades(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    def zs(col):
        return (df[col] - df[col].mean()) / df[col].std()

    m = df["micronaire"].to_numpy()
    micro_penalty = np.maximum(np.maximum(3.5 - m, m - 4.9), 0.0)  # outside premium range
    score = (0.30 * zs("uhml_mm") + 0.25 * zs("strength_gtex") + 0.10 * zs("uniformity_pct")
             - 0.05 * zs("short_fiber_pct") + 0.15 * zs("rd_reflectance")
             - 0.10 * zs("plus_b_yellowness") - 0.15 * zs("trash_area_pct")
             - 1.5 * micro_penalty)
    score = score + rng.normal(0, 0.35, len(df))  # human classer disagreement
    pct_rank = pd.Series(score).rank(pct=True, ascending=False).to_numpy()  # small = best
    return np.select([pct_rank <= 0.15, pct_rank <= 0.50, pct_rank <= 0.85],
                     ["A", "B", "C"], default="D")


def render_image(rd: float, plus_b: float, trash: float, rng: np.random.Generator,
                 size: int = config.IMG_SIZE) -> Image.Image:
    """Draw a small top-down photo of a cotton sample from its colour and trash values."""
    brightness = 0.55 + 0.45 * (rd - 60) / 25
    yellow = (plus_b - 6) / 10
    base = (np.array([1.0, 0.97 - 0.06 * yellow, 0.94 - 0.40 * yellow])
            * brightness * rng.uniform(0.93, 1.07))  # random camera exposure

    low = rng.normal(0, 1, (size // 8, size // 8)).astype(np.float32)
    low = np.asarray(Image.fromarray(low).resize((size, size), Image.Resampling.BICUBIC))

    strands = Image.new("L", (size, size), 128)  # thin fibre strands
    draw = ImageDraw.Draw(strands)
    for _ in range(70):
        x, y = rng.uniform(0, size, 2)
        ang, length = rng.uniform(0, np.pi), rng.uniform(6, 20)
        draw.line([(x, y), (x + length * np.cos(ang), y + length * np.sin(ang))],
                  fill=int(rng.choice([100, 156])), width=1)
    strand_tex = (np.asarray(strands, dtype=np.float32) - 128) / 128 * 0.06

    arr = base[None, None, :] * (1 + 0.05 * low[..., None] + strand_tex[..., None])
    arr = arr + rng.normal(0, 0.015, (size, size, 3))
    img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))

    draw = ImageDraw.Draw(img)  # dark trash specks (leaf / bark bits)
    for _ in range(rng.poisson(trash * 14)):
        cx, cy = rng.uniform(0, size, 2)
        r = rng.uniform(0.8, 1.2 + 0.9 * trash)
        color = tuple(int(v) for v in rng.uniform([60, 40, 25], [110, 75, 50]))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    return img


def main(n: int = 3000, out_dir=None, seed: int = config.SEED) -> None:
    out_dir = config.DATA_DIR if out_dir is None else out_dir
    out_dir = type(config.DATA_DIR)(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    df = simulate_hvi(n, rng)
    df["grade"] = assign_grades(df, rng)
    df.insert(0, "sample_id", [f"S{i:05d}" for i in range(n)])
    df.insert(1, "image_file", [f"images/{sid}.png" for sid in df["sample_id"]])

    for row in df.itertuples():
        render_image(row.rd_reflectance, row.plus_b_yellowness, row.trash_area_pct,
                     rng).save(out_dir / row.image_file)
    df.to_csv(out_dir / "samples.csv", index=False)
    print(f"Simulated {n} samples -> {out_dir}")
    print(df["grade"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    main(args.n, args.out)
