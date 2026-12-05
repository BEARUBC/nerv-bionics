"""Training / evaluation for EEGNet, following the paper's recipe:
Adam (lr 1e-3), cross-entropy, 500 epochs, keep weights with the lowest validation loss."""
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from models import EEGNet


@dataclass
class Config:
    epochs: int = 500
    batch_size: int = 32
    lr: float = 1e-3
    F1: int = 8
    D: int = 2
    F2: int = 16
    kernel_length: Optional[int] = None   # None -> fs // 2
    val_fraction: float = 0.2             # within-subject validation split
    val_mode: str = "random"              # "random" (stratified) or "block" (last trials)
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def standardize(X_train, *others):
    """Per-channel z-score using training statistics only."""
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-12
    return tuple((X - mean) / std for X in (X_train, *others))


def split_train_val(X, y, cfg):
    """Within-subject train/validation split of one training session."""
    if cfg.val_mode == "block":
        n_val = int(round(len(X) * cfg.val_fraction))
        return X[:-n_val], X[-n_val:], y[:-n_val], y[-n_val:]
    return train_test_split(X, y, test_size=cfg.val_fraction,
                            random_state=cfg.seed, stratify=y)


def _to_tensor(X):
    return torch.tensor(X[:, None], dtype=torch.float32)  # (trials, 1, channels, time)


@torch.no_grad()
def evaluate(model, X, y, device, batch_size=256):
    """Return (loss, accuracy) for tensors X (N,1,C,T) and y (N,)."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct = 0.0, 0
    for i in range(0, len(X), batch_size):
        xb = X[i:i + batch_size].to(device)
        yb = y[i:i + batch_size].to(device)
        out = model(xb)
        total_loss += criterion(out, yb).item()
        correct += (out.argmax(1) == yb).sum().item()
    return total_loss / len(X), correct / len(X)


def train_eegnet(X_tr, y_tr, X_val, y_val, fs, dropout, cfg, verbose=False):
    """Train on (X_tr, y_tr); restore the lowest-validation-loss weights. Returns (model, history)."""
    set_seed(cfg.seed)
    device = cfg.device

    Xt, yt = _to_tensor(X_tr), torch.tensor(y_tr, dtype=torch.long)
    Xv, yv = _to_tensor(X_val), torch.tensor(y_val, dtype=torch.long)

    # drop_last avoids a size-1 final batch (BatchNorm errors on it in train mode)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=cfg.batch_size, shuffle=True,
                        drop_last=len(Xt) > cfg.batch_size)

    model = EEGNet(n_channels=X_tr.shape[1], n_samples=X_tr.shape[2], n_classes=4, fs=fs,
                   F1=cfg.F1, D=cfg.D, F2=cfg.F2, dropout_rate=dropout,
                   kernel_length=cfg.kernel_length).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    best_val_loss, best_epoch, best_weights = float("inf"), 0, None
    history = {"val_loss": [], "val_acc": []}

    for epoch in range(cfg.epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

        val_loss, val_acc = evaluate(model, Xv, yv, device)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if verbose and (epoch + 1) % 50 == 0:
            print(f"    epoch {epoch + 1}: val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

    model.load_state_dict(best_weights)
    history.update(best_epoch=best_epoch, best_val_loss=best_val_loss)
    return model, history


def test_accuracy(model, X_test, y_test, device):
    _, acc = evaluate(model, _to_tensor(X_test), torch.tensor(y_test, dtype=torch.long), device)
    return acc
