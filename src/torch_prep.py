"""Turn the dataset into normalised tensors for the PyTorch models."""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src import config
from src.data import get_splits, load_images, load_samples


def prepare(data_dir=None) -> dict:
    """Returns {'train'|'val'|'test': {'img', 'tab', 'y'}} with normalisation fitted on train."""
    df = load_samples(data_dir)
    sp = get_splits(df)
    imgs = load_images(df, data_dir).astype(np.float32) / 255.0  # N,H,W,3
    tab = df[config.HVI_COLUMNS].to_numpy(dtype=np.float32)
    y = df["y"].to_numpy()

    mean = imgs[sp["train"]].mean(axis=(0, 1, 2))
    std = imgs[sp["train"]].std(axis=(0, 1, 2)) + 1e-6
    scaler = StandardScaler().fit(tab[sp["train"]])

    out = {}
    for name, idx in sp.items():
        img_t = torch.from_numpy(((imgs[idx] - mean) / std).transpose(0, 3, 1, 2).copy())
        tab_t = torch.from_numpy(scaler.transform(tab[idx]).astype(np.float32))
        out[name] = {"img": img_t, "tab": tab_t, "y": torch.from_numpy(y[idx]).long()}
    return out
