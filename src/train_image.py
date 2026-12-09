"""Image-only CNN.   Run:  python -m src.train_image"""
import json
import os

import numpy as np
import torch

from src import config
from src.models import ImageCNN
from src.torch_prep import prepare
from src.trainer import fit, predict_proba, set_seed


def main():
    config.ensure_dirs()
    set_seed()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    d = prepare()
    model = ImageCNN(n_classes=len(config.GRADES))
    hist = fit(model, [d["train"]["img"]], d["train"]["y"],
               [d["val"]["img"]], d["val"]["y"])
    np.save(config.PRED_DIR / "image_cnn.npy", predict_proba(model, [d["test"]["img"]]))
    np.save(config.PRED_DIR / "y_test.npy", d["test"]["y"].numpy())
    torch.save(model.state_dict(), config.MODEL_DIR / "image_cnn.pt")
    (config.REPORT_DIR / "history_image_cnn.json").write_text(json.dumps(hist, indent=2))


if __name__ == "__main__":
    main()
