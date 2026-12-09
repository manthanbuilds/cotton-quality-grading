"""Loading and splitting the dataset (works for simulated or real data).

Expected layout (see README, "Use your own data"):
    <data_dir>/samples.csv   columns: sample_id, image_file, grade, + the HVI columns
    <data_dir>/images/...    the photos referenced by image_file
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src import config


def load_samples(data_dir=None) -> pd.DataFrame:
    data_dir = Path(config.DATA_DIR if data_dir is None else data_dir)
    csv = data_dir / "samples.csv"
    if not csv.exists():
        raise FileNotFoundError(
            f"{csv} not found. Run `python -m src.simulate` for simulated data, "
            "or see 'Use your own data' in the README.")
    df = pd.read_csv(csv)
    needed = ["sample_id", "image_file", "grade"] + config.HVI_COLUMNS
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"samples.csv is missing columns: {missing}")
    unknown = set(df["grade"]) - set(config.GRADES)
    if unknown:
        raise ValueError(f"Unknown grades {sorted(unknown)}; expected {config.GRADES}")
    df = df.copy()
    df["y"] = df["grade"].map({g: i for i, g in enumerate(config.GRADES)}).astype(int)
    return df


def get_splits(df: pd.DataFrame) -> dict:
    """Stratified 64/16/20 train/validation/test split shared by every model."""
    idx = np.arange(len(df))
    trainval, test = train_test_split(
        idx, test_size=0.2, stratify=df["y"], random_state=config.SEED)
    train, val = train_test_split(
        trainval, test_size=0.2, stratify=df["y"].iloc[trainval], random_state=config.SEED)
    return {"train": train, "val": val, "test": test}


def load_images(df: pd.DataFrame, data_dir=None, size: int = config.IMG_SIZE) -> np.ndarray:
    """Load all photos as a uint8 array of shape (N, size, size, 3)."""
    data_dir = Path(config.DATA_DIR if data_dir is None else data_dir)
    out = np.empty((len(df), size, size, 3), dtype=np.uint8)
    for i, rel in enumerate(df["image_file"]):
        img = Image.open(data_dir / rel).convert("RGB")
        if img.size != (size, size):
            img = img.resize((size, size))
        out[i] = np.asarray(img)
    return out
