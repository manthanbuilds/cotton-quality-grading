"""Generic training loop shared by the image-only and fusion models."""
import copy
import random

import numpy as np
import torch
from torch import nn

from src import config


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def random_flip(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random horizontal/vertical flips. No colour jitter: colour carries the grade signal."""
    b = x.shape[0]
    h = torch.rand(b, generator=gen) < 0.5
    v = torch.rand(b, generator=gen) < 0.5
    x = x.clone()
    x[h] = x[h].flip(3)
    x[v] = x[v].flip(2)
    return x


@torch.no_grad()
def predict_proba(model, inputs, batch_size: int = 256) -> np.ndarray:
    model.eval()
    n = len(inputs[0])
    out = [torch.softmax(model(*[t[i:i + batch_size] for t in inputs]), dim=1)
           for i in range(0, n, batch_size)]
    return torch.cat(out).numpy()


@torch.no_grad()
def evaluate(model, inputs, y, criterion):
    model.eval()
    logits = torch.cat([model(*[t[i:i + 256] for t in inputs])
                        for i in range(0, len(y), 256)])
    return criterion(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def fit(model, train_in, y_train, val_in, y_val, *, epochs=40, lr=2e-3,
        weight_decay=1e-3, batch_size=64, patience=8, augment=True, seed=config.SEED):
    """Train with AdamW, LR scheduling and early stopping. Returns the training history."""
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    n = len(y_train)
    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total, count = 0.0, 0
        for i in range(0, n - batch_size + 1, batch_size):  # drop last (BatchNorm)
            idx = perm[i:i + batch_size]
            xs = [t[idx] for t in train_in]
            if augment:
                xs[0] = random_flip(xs[0], gen)
            loss = criterion(model(*xs), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            count += len(idx)
        val_loss, val_acc = evaluate(model, val_in, y_val, criterion)
        sched.step(val_loss)
        hist["train_loss"].append(total / count)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        if epoch % 5 == 0:
            print(f"epoch {epoch:3d} | train {total / count:.4f} | val {val_loss:.4f} "
                  f"| val acc {val_acc:.3f}")
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, best_epoch, wait = (
                val_loss, copy.deepcopy(model.state_dict()), epoch, 0)
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch})")
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = best_epoch
    return hist
