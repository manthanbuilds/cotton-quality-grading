"""Fusion network (image + HVI).   Run:  python -m src.train_fusion"""
import json
import os

import numpy as np
import torch

from src import config
from src.models import FusionNet
from src.torch_prep import prepare
from src.trainer import fit, predict_proba, set_seed


def main():
    config.ensure_dirs()
    set_seed()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    d = prepare()
    model = FusionNet(n_tab=len(config.HVI_COLUMNS), n_classes=len(config.GRADES))
    hist = fit(model, [d["train"]["img"], d["train"]["tab"]], d["train"]["y"],
               [d["val"]["img"], d["val"]["tab"]], d["val"]["y"])
    np.save(config.PRED_DIR / "fusion.npy",
            predict_proba(model, [d["test"]["img"], d["test"]["tab"]]))
    np.save(config.PRED_DIR / "y_test.npy", d["test"]["y"].numpy())
    torch.save(model.state_dict(), config.MODEL_DIR / "fusion.pt")
    (config.REPORT_DIR / "history_fusion.json").write_text(json.dumps(hist, indent=2))


if __name__ == "__main__":
    main()
