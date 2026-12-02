# utils/core_train_multiclass.py
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

import pca_classifier
from classifier_26 import DATASETS
from pca import SEED, complete_feature_names, identify_columns


# -------------------------
# Config
# -------------------------
@dataclass
class TrainConfig:
    train_frac: float = 0.8
    val_frac: float = 0.1
    test_frac: float = 0.1
    epochs: int = 300
    lr: float = 5e-4
    lr_min: float = 1e-6
    batch_size: int = 1024
    seed: int = 42
    standardize: bool = True
    hidden_dim: int = 512
    num_layers: int = 4
    dropout_rate: float = 0.1
    flat: bool = False          # constant-width layers (no halving)
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    loss_type: str = "ce"       # "ce" | "focal" | "ce_ls"
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0
    model_type: str = "dnn"     # "dnn" | "resnet"
    optimizer_type: str = "adam"    # "adam" | "adamw"
    scheduler_type: str = "cosine"  # "cosine" | "onecycle"


# -------------------------
# Loss
# -------------------------
class FocalLoss(nn.Module):
    """Focal loss for multi-class classification.
    Down-weights easy (high-confidence) examples so the model focuses
    on hard examples near the decision boundary — the main source of impurity.
    """
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def build_criterion(cfg: Any, class_weights: Optional[torch.Tensor], device: str) -> nn.Module:
    w = class_weights.to(device) if class_weights is not None else None
    if cfg.loss_type == "focal":
        return FocalLoss(gamma=cfg.focal_gamma, weight=w)
    if cfg.loss_type == "ce_ls":
        # label smoothing — weight not supported together in PyTorch CE, apply weights separately
        return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing, weight=w)
    return nn.CrossEntropyLoss(weight=w)


# -------------------------
# Dataset
# -------------------------
class NpyDatasetMulticlass(Dataset):
    def __init__(self, X: np.ndarray, y_int: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y_int, dtype=torch.long)  # [N], 0..K-1

    def __len__(self):
        return int(self.X.shape[0])

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# -------------------------
# Splits / balancing
# -------------------------
def split_three_way_stratified(
    X: np.ndarray,
    y: np.ndarray,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
):
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0")

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_frac, random_state=seed, stratify=y
    )
    val_size = val_frac / (train_frac + val_frac)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_size, random_state=seed, stratify=y_tmp
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def equalize_classes(
    Xs: List[np.ndarray],
    seed: int,
) -> List[np.ndarray]:
    """
    Downsample each class array to the minimum class count.
    """
    rng = np.random.default_rng(seed)
    nmin = min(len(X) for X in Xs)
    out = []
    for X in Xs:
        if len(X) == nmin:
            out.append(X)
        else:
            idx = rng.choice(len(X), nmin, replace=False)
            out.append(X[idx])
    return out


def split_balanced_per_class_multiclass(
    Xs: List[np.ndarray],
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Xs: list of arrays, one per class, already equalized length.
    Returns balanced splits across classes.
    """
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0")

    rng = np.random.default_rng(seed)
    K = len(Xs)
    n = len(Xs[0])
    for k in range(K):
        if len(Xs[k]) != n:
            raise ValueError("All class arrays must have same length after equalization.")

    n_train = int(train_frac * n)
    n_val = int(val_frac * n)

    X_tr_list, y_tr_list = [], []
    X_va_list, y_va_list = [], []
    X_te_list, y_te_list = [], []

    for cls, Xc in enumerate(Xs):
        Xc2 = Xc.copy()
        rng.shuffle(Xc2)

        tr = Xc2[:n_train]
        va = Xc2[n_train:n_train + n_val]
        te = Xc2[n_train + n_val:]

        X_tr_list.append(tr)
        y_tr_list.append(np.full(len(tr), cls, dtype=np.int64))

        X_va_list.append(va)
        y_va_list.append(np.full(len(va), cls, dtype=np.int64))

        X_te_list.append(te)
        y_te_list.append(np.full(len(te), cls, dtype=np.int64))

    X_train = np.concatenate(X_tr_list, axis=0)
    y_train = np.concatenate(y_tr_list, axis=0)

    X_val = np.concatenate(X_va_list, axis=0)
    y_val = np.concatenate(y_va_list, axis=0)

    X_test = np.concatenate(X_te_list, axis=0)
    y_test = np.concatenate(y_te_list, axis=0)

    def shuffle_xy(X, y):
        idx = rng.permutation(len(X))
        return X[idx], y[idx]

    X_train, y_train = shuffle_xy(X_train, y_train)
    X_val, y_val = shuffle_xy(X_val, y_val)
    X_test, y_test = shuffle_xy(X_test, y_test)

    return X_train, y_train, X_val, y_val, X_test, y_test


def split_with_fixed_test_counts(
    Xs: List[np.ndarray],
    test_counts: List[int],
    val_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data with fixed test counts per class.
    Remaining data split into train/val based on val_frac.
    
    Args:
        Xs: List of feature arrays, one per class
        test_counts: List of exact test sample counts per class
        val_frac: Fraction of remaining data to use for validation
        seed: Random seed
        
    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test
    """
    rng = np.random.default_rng(seed)
    K = len(Xs)

    X_tr_list, y_tr_list = [], []
    X_va_list, y_va_list = [], []
    X_te_list, y_te_list = [], []

    for cls, (Xc, n_test) in enumerate(zip(Xs, test_counts)):
        n_total = len(Xc)
        if n_test > n_total:
            raise ValueError(
                f"Class {cls}: requested {n_test} test samples "
                f"but only {n_total} available"
            )

        # Shuffle
        idx = rng.permutation(n_total)
        Xc_shuffled = Xc[idx]

        # Reserve test
        X_test = Xc_shuffled[:n_test]
        X_remaining = Xc_shuffled[n_test:]

        # Split remaining into train/val
        n_remaining = len(X_remaining)
        n_val = int(val_frac * n_remaining)

        X_val = X_remaining[:n_val]
        X_train = X_remaining[n_val:]

        X_tr_list.append(X_train)
        y_tr_list.append(np.full(len(X_train), cls, dtype=np.int64))

        X_va_list.append(X_val)
        y_va_list.append(np.full(len(X_val), cls, dtype=np.int64))

        X_te_list.append(X_test)
        y_te_list.append(np.full(len(X_test), cls, dtype=np.int64))

    # Concatenate all classes
    X_train = np.concatenate(X_tr_list, axis=0)
    y_train = np.concatenate(y_tr_list, axis=0)
    X_val = np.concatenate(X_va_list, axis=0)
    y_val = np.concatenate(y_va_list, axis=0)
    X_test = np.concatenate(X_te_list, axis=0)
    y_test = np.concatenate(y_te_list, axis=0)

    # Shuffle each split
    def shuffle_xy(X, y):
        idx = rng.permutation(len(X))
        return X[idx], y[idx]

    X_train, y_train = shuffle_xy(X_train, y_train)
    X_val, y_val = shuffle_xy(X_val, y_val)
    X_test, y_test = shuffle_xy(X_test, y_test)

    return X_train, y_train, X_val, y_val, X_test, y_test


# -------------------------
# Model
# -------------------------
class ParticleClassifierMulticlass(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 512,
        num_layers: int = 4,
        dropout_rate: float = 0.1,
        flat: bool = False,   # True = constant width; False = halve each layer
    ):
        super().__init__()
        layers = []
        in_dim = input_dim
        h = hidden_dim

        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            in_dim = h
            if not flat:
                h = max(h // 2, 8)

        layers.append(nn.Linear(in_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)  # [B, K]


class ResidualBlock(nn.Module):
    """Two-layer residual block: Linear→BN→ReLU→Dropout→Linear→BN + skip → ReLU."""
    def __init__(self, dim: int, dropout_rate: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.block(x) + x)


class ParticleResNetMulticlass(nn.Module):
    """
    Residual DNN for tabular particle physics data.

    Architecture:
      Input → Linear(input_dim, hidden_dim) → BN → ReLU
            → [ResidualBlock(hidden_dim)] × num_blocks
            → Linear(hidden_dim, num_classes)

    Each residual block contains two linear layers with a skip connection,
    keeping the width constant throughout (flat by design).
    num_blocks=4 → 9 linear layers total; num_blocks=6 → 13 layers.
    """
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 512,
        num_blocks: int = 4,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout_rate) for _ in range(num_blocks)]
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.blocks(x)
        return self.classifier(x)


def build_model(cfg: "TrainConfig", input_dim: int, num_classes: int) -> nn.Module:
    if cfg.model_type == "resnet":
        return ParticleResNetMulticlass(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=cfg.hidden_dim,
            num_blocks=cfg.num_layers,   # num_layers = number of residual blocks
            dropout_rate=cfg.dropout_rate,
        )
    return ParticleClassifierMulticlass(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout_rate=cfg.dropout_rate,
        flat=cfg.flat,
    )


# -------------------------
# Utilities
# -------------------------
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npy(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 2:
        raise ValueError(f"{path} must be 2D (N, F). Got shape={arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    return arr.astype(np.float32)


def standardize_fit_transform(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray):
    mu = X_train.mean(axis=0, keepdims=True)
    sig = X_train.std(axis=0, keepdims=True)
    sig = np.where(sig == 0, 1.0, sig)
    X_train2 = (X_train - mu) / sig
    X_val2 = (X_val - mu) / sig
    X_test2 = (X_test - mu) / sig
    scaler = {"mean": mu.astype(np.float32), "std": sig.astype(np.float32)}
    return X_train2, X_val2, X_test2, scaler


def compute_class_weights(y_train: np.ndarray, num_classes: int) -> torch.Tensor:
    """
    Compute inverse frequency weights for balanced loss.
    
    Args:
        y_train: Training labels
        num_classes: Number of classes
        
    Returns:
        Tensor of class weights normalized to sum to num_classes
    """
    counts = np.bincount(y_train, minlength=num_classes)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    x = torch.tensor(X, dtype=torch.float32, device=device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    return probs.detach().cpu().numpy()


@torch.no_grad()
def predict_class(model: nn.Module, X: np.ndarray, device: str) -> np.ndarray:
    probs = predict_proba(model, X, device)
    return probs.argmax(axis=1).astype(np.int64)


@torch.no_grad()
def eval_multiclass(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    num_classes: int,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    model.eval()
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None
    )

    loss_sum = 0.0
    n = 0

    y_true_list = []
    y_pred_list = []

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)                 # [B,K]
        loss = criterion(logits, yb)       # scalar

        loss_sum += float(loss.item()) * xb.size(0)
        n += xb.size(0)

        pred = torch.argmax(logits, dim=1)
        y_true_list.append(yb.detach().cpu().numpy())
        y_pred_list.append(pred.detach().cpu().numpy())

    y_true = np.concatenate(y_true_list) if y_true_list else np.array([], dtype=np.int64)
    y_pred = np.concatenate(y_pred_list) if y_pred_list else np.array([], dtype=np.int64)

    acc = float((y_pred == y_true).mean()) if len(y_true) else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes))) if len(y_true) else np.zeros((num_classes, num_classes), dtype=int)

    return {
        "loss": loss_sum / max(n, 1),
        "acc": acc,
        "macro_f1": macro_f1,
        "confusion_matrix": cm.tolist(),
    }


# -------------------------
# Training
# -------------------------
def train_multiclass_task(
    Xs: List[np.ndarray],
    cfg: TrainConfig,
    out_dir: Path,
    run_name: str,
    class_names: Optional[List[str]] = None,
    use_class_weights: bool = False,
    feature_names: Optional[List[str]] = None,   # kept-feature names -> stored in the checkpoint
) -> Dict[str, object]:
    """
    Trains K-class classifier from per-class feature arrays Xs.
    Saves best checkpoint by val_loss with metrics JSON.

    use_class_weights: if True, use all events from every class and balance via
    inverse-frequency loss weights instead of downsampling to the minimum count.
    Val/test sets stay balanced (equal per class) so per-class efficiencies are
    directly readable and comparable across runs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    K = len(Xs)
    if class_names is None:
        class_names = [f"class_{i}" for i in range(K)]
    if len(class_names) != K:
        raise ValueError("class_names length must match number of classes in Xs")

    if use_class_weights:
        # Val/test are equalized so per-class metrics are readable.
        # Train keeps all remaining events; imbalance is handled by loss weights.
        min_n = min(len(X) for X in Xs)
        n_test_each = int(cfg.test_frac * min_n)
        n_val_each  = int(cfg.val_frac  * min_n)
        rng = np.random.default_rng(cfg.seed)
        X_tr_list, y_tr_list = [], []
        X_va_list, y_va_list = [], []
        X_te_list, y_te_list = [], []
        for cls, Xc in enumerate(Xs):
            Xc = Xc[rng.permutation(len(Xc))]
            X_te_list.append(Xc[:n_test_each])
            y_te_list.append(np.full(n_test_each, cls, dtype=np.int64))
            X_va_list.append(Xc[n_test_each:n_test_each + n_val_each])
            y_va_list.append(np.full(n_val_each, cls, dtype=np.int64))
            X_tr_list.append(Xc[n_test_each + n_val_each:])
            y_tr_list.append(np.full(len(Xc) - n_test_each - n_val_each, cls, dtype=np.int64))

        def _shuffle(X, y):
            i = rng.permutation(len(X))
            return X[i], y[i]

        X_train, y_train = _shuffle(np.concatenate(X_tr_list), np.concatenate(y_tr_list))
        X_val,   y_val   = _shuffle(np.concatenate(X_va_list), np.concatenate(y_va_list))
        X_test,  y_test  = _shuffle(np.concatenate(X_te_list), np.concatenate(y_te_list))
        n_each = f"variable (min={min_n}, max={max(len(X) for X in Xs)})"
    else:
        # equalize class counts
        Xs_eq = equalize_classes(Xs, seed=cfg.seed)
        n_each = len(Xs_eq[0])
        for i, Xc in enumerate(Xs_eq):
            if Xc.ndim != 2:
                raise ValueError(f"Class {i} array must be 2D (N,F). Got {Xc.shape}")

        # split balanced
        X_train, y_train, X_val, y_val, X_test, y_test = split_balanced_per_class_multiclass(
            Xs_eq, cfg.train_frac, cfg.val_frac, cfg.test_frac, cfg.seed
        )

    print(f"[INFO] classes={K}  each_class_n={n_each}")
    print(f"[INFO] splits: train={len(X_train)} val={len(X_val)} test={len(X_test)}")
    # quick sanity class fractions
    def frac_by_class(y):
        y = np.asarray(y).astype(int)
        out = {}
        for i, name in enumerate(class_names):
            out[name] = float((y == i).mean()) if len(y) else float("nan")
        return out
    print(f"[INFO] train frac by class: {frac_by_class(y_train)}")
    print(f"[INFO] val   frac by class: {frac_by_class(y_val)}")
    print(f"[INFO] test  frac by class: {frac_by_class(y_test)}")

    scaler = None
    if cfg.standardize:
        X_train, X_val, X_test, scaler = standardize_fit_transform(X_train, X_val, X_test)

    # loaders
    train_ds = NpyDatasetMulticlass(X_train, y_train)
    val_ds   = NpyDatasetMulticlass(X_val,   y_val)
    test_ds  = NpyDatasetMulticlass(X_test,  y_test)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,  num_workers=cfg.num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    # model
    input_dim = X_train.shape[1]
    model = build_model(cfg, input_dim, K).to(cfg.device)
    print(f"[INFO] model={cfg.model_type}  params={sum(p.numel() for p in model.parameters()):,}")

    if use_class_weights:
        cw = compute_class_weights(y_train, K)
        print(f"[INFO] class weights: {dict(zip(class_names, cw.tolist()))}")
    else:
        cw = None
    criterion = build_criterion(cfg, cw, cfg.device)
    print(f"[INFO] loss={cfg.loss_type}" + (f"  gamma={cfg.focal_gamma}" if cfg.loss_type == "focal" else "") +
          (f"  label_smoothing={cfg.label_smoothing}" if cfg.loss_type == "ce_ls" else ""))
    if cfg.optimizer_type == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)
    else:
        optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-4)

    steps_per_epoch = len(train_loader)
    if cfg.scheduler_type == "onecycle":
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg.lr,
            epochs=cfg.epochs, steps_per_epoch=steps_per_epoch,
            pct_start=0.1,          # 10% warmup
            div_factor=25,          # initial_lr = max_lr / 25
            final_div_factor=1e4,   # final_lr  = initial_lr / 1e4
        )
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=cfg.lr_min
        )

    print(f"[INFO] optimizer={cfg.optimizer_type}  scheduler={cfg.scheduler_type}")

    best_val   = float("inf")
    best_epoch = 0
    best_ckpt  = out_dir / f"{run_name}.best.pth"
    progress_file = out_dir / f"{run_name}.progress.json"
    history    = {"train": [], "val": []}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for xb, yb in train_loader:
            xb = xb.to(cfg.device)
            yb = yb.to(cfg.device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            if cfg.scheduler_type == "onecycle":
                scheduler.step()

            tr_loss_sum += float(loss.item()) * xb.size(0)
            tr_n += xb.size(0)

        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_metrics = eval_multiclass(model, val_loader, cfg.device, num_classes=K,
                                      class_weights=cw if use_class_weights else None)
        if cfg.scheduler_type != "onecycle":
            scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        history["train"].append({"epoch": epoch, "loss": tr_loss, "lr": current_lr})
        history["val"].append({"epoch": epoch, **{k: v for k, v in val_metrics.items() if k != "confusion_matrix"}})

        if val_metrics["loss"] < best_val:
            best_val   = float(val_metrics["loss"])
            best_epoch = epoch
            payload = {
                "state_dict": model.state_dict(),
                "input_dim": input_dim,
                "num_classes": K,
                "class_names": class_names,
                "feature_names": feature_names,  # features (in order) the model uses
                "cfg": asdict(cfg),
                "scaler": scaler,
                "best_val": best_val,
                "best_epoch": best_epoch,
                "val_metrics": val_metrics,
                "run_name": run_name,
                "model_type": cfg.model_type,
            }
            torch.save(payload, best_ckpt)

        if epoch % 10 == 0 or epoch == 1 or epoch == cfg.epochs:
            print(
                f"[{run_name}] epoch {epoch:03d}/{cfg.epochs} "
                f"train_loss={tr_loss:.6f}  val_loss={val_metrics['loss']:.6f} "
                f"val_acc={val_metrics['acc']:.3f} val_macroF1={val_metrics['macro_f1']:.3f} "
                f"lr={current_lr:.2e}  best_epoch={best_epoch}",
                flush=True,
            )
            progress_file.write_text(json.dumps({
                "epoch": epoch,
                "total_epochs": cfg.epochs,
                "train_loss": tr_loss,
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["acc"],
                "val_macro_f1": val_metrics["macro_f1"],
                "lr": current_lr,
                "best_val_loss": best_val,
                "best_epoch": best_epoch,
            }, indent=2))

    # load best and evaluate test
    best = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(best["state_dict"])
    model.to(cfg.device).eval()

    test_metrics = eval_multiclass(model, test_loader, cfg.device, num_classes=K)

    summary = {
        "run_name": run_name,
        "model_type": "dnn",
        "best_ckpt": str(best_ckpt),
        "best_val_loss": float(best["best_val"]),
        "best_epoch": best_epoch,
        "val_metrics_at_best": best["val_metrics"],
        "test_metrics": test_metrics,
        "cfg": best["cfg"],
        "class_names": best["class_names"],
        "n_train": int(len(train_ds)),
        "n_val": int(len(val_ds)),
        "n_test": int(len(test_ds)),
    }
    (out_dir / f"{run_name}.metrics.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"{run_name}.history.json").write_text(json.dumps(history, indent=2))

    return {
        "summary": summary,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "model": model,
        "class_names": class_names,
    }


def train_multiclass_weighted(
    Xs: List[np.ndarray],
    test_counts: List[int],
    cfg: TrainConfig,
    out_dir: Path,
    run_name: str,
    class_names: List[str],
) -> Dict[str, object]:
    """
    Train multiclass classifier with class weights and fixed test counts.
    
    Args:
        Xs: List of feature arrays, one per class
        test_counts: List of exact test sample counts per class
        cfg: Training configuration
        out_dir: Output directory for checkpoints
        run_name: Name for this run
        class_names: Names of classes
        
    Returns:
        Dictionary with summary, test data, model, etc.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    K = len(Xs)

    # Split with fixed test counts
    X_train, y_train, X_val, y_val, X_test, y_test = split_with_fixed_test_counts(
        Xs, test_counts, val_frac=cfg.val_frac, seed=cfg.seed
    )

    print(f"\n[INFO] Classes: {class_names}")
    print(f"[INFO] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Standardize
    scaler = None
    if cfg.standardize:
        X_train, X_val, X_test, scaler = standardize_fit_transform(X_train, X_val, X_test)

    # Compute class weights
    class_weights = compute_class_weights(y_train, K)
    print(f"\n[INFO] Class weights: {dict(zip(class_names, class_weights.tolist()))}")

    # Datasets and loaders
    train_ds = NpyDatasetMulticlass(X_train, y_train)
    val_ds = NpyDatasetMulticlass(X_val, y_val)
    test_ds = NpyDatasetMulticlass(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    # Model
    input_dim = X_train.shape[1]
    model = ParticleClassifierMulticlass(
        input_dim=input_dim,
        num_classes=K,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout_rate=cfg.dropout_rate,
        flat=cfg.flat,
    ).to(cfg.device)

    # Weighted loss
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(cfg.device))
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_ckpt = out_dir / f"{run_name}.best.pth"
    history = {"train": [], "val": []}

    print(f"\n[INFO] Training for {cfg.epochs} epochs...")
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for xb, yb in train_loader:
            xb = xb.to(cfg.device)
            yb = yb.to(cfg.device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            tr_loss_sum += float(loss.item()) * xb.size(0)
            tr_n += xb.size(0)

        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_metrics = eval_multiclass(model, val_loader, cfg.device, K)

        history["train"].append({"epoch": epoch, "loss": tr_loss})
        history["val"].append({"epoch": epoch, **{k: v for k, v in val_metrics.items() if k != "confusion_matrix"}})

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            payload = {
                "state_dict": model.state_dict(),
                "input_dim": input_dim,
                "num_classes": K,
                "class_names": class_names,
                "class_weights": class_weights.tolist(),
                "test_counts": test_counts,
                "cfg": asdict(cfg),
                "scaler": scaler,
                "best_val_loss": best_val_loss,
                "val_metrics": val_metrics,
                "run_name": run_name,
            }
            torch.save(payload, best_ckpt)

        if epoch % 10 == 0 or epoch == 1 or epoch == cfg.epochs:
            print(
                f"Epoch {epoch:03d}/{cfg.epochs} | "
                f"train_loss={tr_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"val_acc={val_metrics['acc']:.3f} | "
                f"val_f1={val_metrics['macro_f1']:.3f}"
            )

    # Load best and test
    best = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(best["state_dict"])
    model.to(cfg.device).eval()

    test_metrics = eval_multiclass(model, test_loader, cfg.device, K)

    summary = {
        "run_name": run_name,
        "best_ckpt": str(best_ckpt),
        "best_val_loss": float(best_val_loss),
        "class_names": class_names,
        "class_weights": class_weights.tolist(),
        "test_counts": test_counts,
        "val_metrics_at_best": best["val_metrics"],
        "test_metrics": test_metrics,
        "cfg": asdict(cfg),
        "n_train": int(len(train_ds)),
        "n_val": int(len(val_ds)),
        "n_test": int(len(test_ds)),
    }

    (out_dir / f"{run_name}.metrics.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"{run_name}.history.json").write_text(json.dumps(history, indent=2))

    return {
        "summary": summary,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "model": model,
        "class_names": class_names,
    }


# -------------------------
# Same data and PCs as pca_classifier, original model
# -------------------------
OUT_DIR = _ROOT / "figures" / "classifier_raw_mass_weighted"
TRAIN_DIR = OUT_DIR / "training"
INFERENCE_DIR = OUT_DIR / "inference"
RESULTS_DIR = OUT_DIR / "results"
MODEL_PATH = _ROOT / "best_core_train_raw_mass_weighted.pth"
RUN_NAME = "core_train_raw_mass_weighted"
INPUT_MODE = "raw_mass_windows"
# Names to train on, in this order. Delete entries to drop columns.
FEATURES = (
    "dimuon y",
    "dimuon eta",
    "dimuon E",
    "dimuon pz",
    "dimuon mass",
    "theta pos",
    "theta neg",
    "opening angle",
    "dpt",
    "dimuon mT",
    "muon E pos",
    "muon E neg",
    "x pos st1",
    "x neg st1",
    "px pos st1",
    "px neg st1",
    "dz vtx",
    "deltaR",
    "dimuon pt",
    "xF",
    "x1",
    "x2",
    "cos theta",
    "phi",
    "z pos vtx",
    "z neg vtx",
)


def load_shared_pcs() -> Dict[str, Any]:
    """26-feature files, same split as pca_classifier. All columns are kept.

    Training keeps every event. Class imbalance is handled by loss weights
    in train_original. Standardization still runs inside train_original.
    Mass-window one-hot columns are commented out below.
    """
    pc = pca_classifier
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    probe = [
        np.asarray(np.load(_ROOT / path, mmap_mode="r")[:20_000])
        for _, path in DATASETS
    ]
    feature_names = complete_feature_names(identify_columns(probe)[0])
    del probe
    raw = [np.load(_ROOT / path).astype(np.float32) for _, path in DATASETS]
    for (name, path), sample in zip(DATASETS, raw):
        print(f"{name:15s} {path.name:55s} {sample.shape}")
    missing = [name for name in FEATURES if name not in feature_names]
    if missing:
        raise RuntimeError(f"Unknown features {missing}. Known: {feature_names}")
    cols = [feature_names.index(name) for name in FEATURES]
    i_mass_full = feature_names.index("dimuon mass")
    print(f"Training features ({len(cols)}): {', '.join(FEATURES)}")

    y_all = np.concatenate(
        [np.full(len(block), i, dtype=np.int64) for i, block in enumerate(raw)]
    )
    x_all = np.vstack(raw).astype(np.float32)
    del raw
    mass_all = x_all[:, i_mass_full].copy()
    x_all = x_all[:, cols]
    i_mass = cols.index(i_mass_full) if i_mass_full in cols else -1
    print(f"Using every event (no equal-count downsampling): {np.bincount(y_all).tolist()}")

    x_trainval, x_test, y_trainval, y_test, mass_trainval, mass_test = train_test_split(
        x_all, y_all, mass_all, test_size=0.15, random_state=SEED, stratify=y_all
    )
    del x_all, y_all, mass_all
    x_train, x_val, y_train, y_val, mass_train, mass_val = train_test_split(
        x_trainval, y_trainval, mass_trainval, test_size=0.1765, random_state=SEED, stratify=y_trainval
    )
    del x_trainval, y_trainval, mass_trainval
    print(f"Train / val / test: {len(x_train):,} / {len(x_val):,} / {len(x_test):,}")
    for i, name in enumerate(pc.CLASS_NAMES):
        print(f"  train {name:15s} {(y_train == i).sum():,}")

    # Mass-window one-hot is off for now. Uncomment to append the five indicators.
    # x_train, input_names = pc.append_mass_windows(x_train, mass_train, feature_names)
    # x_val, _ = pc.append_mass_windows(x_val, mass_val, feature_names)
    # x_test, _ = pc.append_mass_windows(x_test, mass_test, feature_names)
    input_names = list(FEATURES)
    print(f"Input mode: {INPUT_MODE}  n_in={x_train.shape[1]}")
    n_per = int(np.bincount(y_train).min())
    print(f"Training set keeps all events ({len(y_train):,} total; min class {n_per:,})")

    return {
        "x_train": np.asarray(x_train, dtype=np.float32),
        "y_train": y_train,
        "x_val": np.asarray(x_val, dtype=np.float32),
        "y_val": y_val,
        "x_test": np.asarray(x_test, dtype=np.float32),
        "y_test": y_test,
        "mass_test": mass_test,
        "n_per": n_per,
        "center": None,
        "scale": None,
        "components": None,
        "explained": None,
        "feat_mu": None,
        "feat_sd": None,
        "feature_names": input_names,
        "i_mass": i_mass,
        "n_in": int(x_train.shape[1]),
        "input_mode": INPUT_MODE,
    }


@torch.no_grad()
def batched_proba(model: nn.Module, x: np.ndarray, device: str, batch_size: int) -> np.ndarray:
    """Class probabilities in batches. The model itself is unchanged."""
    model.eval()
    chunks = []
    for start in range(0, len(x), batch_size):
        xb = torch.tensor(x[start:start + batch_size], dtype=torch.float32, device=device)
        chunks.append(torch.softmax(model(xb), dim=1).detach().cpu().numpy())
    return np.vstack(chunks)


def train_original(splits: Dict[str, Any], cfg: Optional[TrainConfig] = None) -> Dict[str, Any]:
    """Train ParticleClassifierMulticlass on the shared raw+mass-window splits.

    Architecture, loss, optimizer, schedule, and standardize_fit_transform
    are the ones defined above. The checkpoint is the lowest validation loss.
    Train loss uses inverse-frequency class weights; val/test stay unweighted.
    """
    if cfg is None:
        cfg = TrainConfig()
    set_seed(cfg.seed)
    class_names = list(pca_classifier.CLASS_NAMES)
    x_train = splits["x_train"]
    y_train = splits["y_train"]
    x_val = splits["x_val"]
    y_val = splits["y_val"]
    x_test = splits["x_test"]
    y_test = splits["y_test"]
    k = len(class_names)

    scaler = None
    if cfg.standardize:
        x_train, x_val, x_test, scaler = standardize_fit_transform(x_train, x_val, x_test)

    train_loader = DataLoader(
        NpyDatasetMulticlass(x_train, y_train),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        NpyDatasetMulticlass(x_val, y_val),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    model = build_model(cfg, x_train.shape[1], k).to(cfg.device)
    print(f"[INFO] model={cfg.model_type}  params={sum(p.numel() for p in model.parameters()):,}")
    cw = compute_class_weights(y_train, k)
    print(f"[INFO] class weights: {dict(zip(class_names, [round(w, 4) for w in cw.tolist()]))}")
    criterion = build_criterion(cfg, cw, cfg.device)
    print(f"[INFO] loss={cfg.loss_type}  (inverse-frequency class weights)")
    if cfg.optimizer_type == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)
    else:
        optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr_min
    )
    print(f"[INFO] optimizer={cfg.optimizer_type}  scheduler={cfg.scheduler_type}")
    print(f"Validation metric: {len(y_val):,} events")

    best_val = float("inf")
    best_epoch = 0
    best_f1 = -1.0
    best_ckpt = RESULTS_DIR / f"{RUN_NAME}.best.pth"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_rows = []
    history_json: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for xb, yb in train_loader:
            xb = xb.to(cfg.device)
            yb = yb.to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * xb.size(0)
            tr_n += xb.size(0)
        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_metrics = eval_multiclass(model, val_loader, cfg.device, num_classes=k)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        history_rows.append(
            (tr_loss, val_metrics["loss"], val_metrics["acc"], val_metrics["macro_f1"], current_lr)
        )
        history_json["train"].append({"epoch": epoch, "loss": tr_loss, "lr": current_lr})
        history_json["val"].append(
            {"epoch": epoch, **{key: val for key, val in val_metrics.items() if key != "confusion_matrix"}}
        )
        print(
            f"  [seed {cfg.seed}] epoch {epoch:03d}/{cfg.epochs}  "
            f"train_loss={tr_loss:.4f}  val_loss={val_metrics['loss']:.4f}  "
            f"val_acc={val_metrics['acc']:.4f}  val_macroF1={val_metrics['macro_f1']:.4f}  "
            f"lr={current_lr:.2e}",
            flush=True,
        )
        if val_metrics["loss"] < best_val:
            best_val = float(val_metrics["loss"])
            best_epoch = epoch
            best_f1 = float(val_metrics["macro_f1"])
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "input_dim": x_train.shape[1],
                    "num_classes": k,
                    "class_names": class_names,
                    "feature_names": splits["feature_names"],
                    "cfg": asdict(cfg),
                    "scaler": scaler,
                    "best_val": best_val,
                    "best_epoch": best_epoch,
                    "val_metrics": val_metrics,
                    "run_name": RUN_NAME,
                    "model_type": cfg.model_type,
                    "class_weights": cw.detach().cpu(),
                    "input_mode": splits.get("input_mode", INPUT_MODE),
                },
                best_ckpt,
            )

    best = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(best["state_dict"])
    model.to(cfg.device).eval()
    (RESULTS_DIR / f"{RUN_NAME}.history.json").write_text(json.dumps(history_json))
    print(
        f"Restored epoch {best_epoch} "
        f"(val_loss={best_val:.4f}, val_macroF1={best_f1:.4f})"
    )
    return {
        "model": model,
        "cfg": cfg,
        "history": history_rows,
        "scaler": scaler,
        "x_test": x_test,
        "y_test": y_test,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "best_f1": best_f1,
        "best_ckpt": best_ckpt,
    }


def save_like_pca_classifier(splits: Dict[str, Any], trained: Dict[str, Any]) -> None:
    """Write the training, validation, and inference artifacts pca_classifier writes."""
    pc = pca_classifier
    cfg = trained["cfg"]
    model = trained["model"]
    y_test = trained["y_test"]
    pc.TRAIN_DIR = TRAIN_DIR
    pc.INFERENCE_DIR = INFERENCE_DIR
    pc.RESULTS_DIR = RESULTS_DIR
    saved_epochs = pc.NUM_EPOCHS
    pc.NUM_EPOCHS = cfg.epochs
    pc.save_training_curves(trained["history"])
    pc.NUM_EPOCHS = saved_epochs

    torch.save(
        {
            "model_state": model.state_dict(),
            "state_dict": model.state_dict(),
            "center": splits["center"],
            "scale": splits["scale"],
            "components": splits["components"],
            "explained": splits["explained"],
            "feat_mu": splits["feat_mu"],
            "feat_sd": splits["feat_sd"],
            "scaler": trained["scaler"],
            "feature_names": splits["feature_names"],
            "class_names": list(pc.CLASS_NAMES),
            "selected_pcs": [],
            "n_pcs": 0,
            "n_in": splits["n_in"],
            "input_mode": splits.get("input_mode", INPUT_MODE),
            "loss": cfg.loss_type,
            "model_type": cfg.model_type,
            "cfg": asdict(cfg),
            "i_mass": splits["i_mass"],
            "val_macro_f1": trained["best_f1"],
        },
        MODEL_PATH,
    )
    print(f"Saved model to {MODEL_PATH}")

    proba_test = batched_proba(model, trained["x_test"], cfg.device, cfg.batch_size)
    y_pred = proba_test.argmax(axis=1)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\nTest accuracy: {acc:.4f}")
    print(f"Test macro-F1: {macro_f1:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=pc.CLASS_NAMES, digits=4))
    try:
        auc = float(roc_auc_score(y_test, proba_test, multi_class="ovr", average="macro"))
        print(f"Macro OVR ROC-AUC: {auc:.4f}")
    except ValueError as exc:
        print(f"ROC-AUC unavailable: {exc}")
        auc = float("nan")

    pc.report_thresholds(y_test, proba_test)
    best_dy_t, dy_rows = pc.tune_dy_threshold(y_test, proba_test)
    pc.save_dy_threshold_curve(dy_rows)
    y_pred_tuned = pc.predict_with_dy_threshold(proba_test, best_dy_t)
    acc_tuned = accuracy_score(y_test, y_pred_tuned)
    macro_f1_tuned = f1_score(y_test, y_pred_tuned, average="macro")
    _, _, dy_f1_tuned, _ = precision_recall_fscore_support(
        y_test, y_pred_tuned, labels=list(range(pc.N_CLASSES)), zero_division=0
    )
    print(f"\nDY-tuned (t={best_dy_t:.2f}): acc={acc_tuned:.4f} macroF1={macro_f1_tuned:.4f}")
    print("\n" + classification_report(y_test, y_pred_tuned, target_names=pc.CLASS_NAMES, digits=4))

    mass_test = splits["mass_test"]
    base_eff = pc.dy_mass_efficiency(mass_test, y_test, y_pred)
    tuned_eff = pc.dy_mass_efficiency(mass_test, y_test, y_pred_tuned)
    print("\nDY recall by mass window (argmax -> tuned):")
    for (name, n, b), (_, _, t) in zip(base_eff, tuned_eff):
        print(f"  {name:16s} n={n:7,}  {b:.3f} -> {t:.3f}")
    pc.save_dy_mass_efficiency(base_eff, tuned_eff)

    pc.save_confusion(y_test, y_pred)
    pc.save_confusion(y_test, y_pred_tuned, suffix="dy_tuned")
    pc.save_metrics_bars(y_test, y_pred)
    pc.save_roc_pr(y_test, proba_test)
    pc.save_score_histograms(y_test, proba_test)
    pc.save_mass_spectra(mass_test, y_test, y_pred, proba_test)

    _, _, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(pc.N_CLASSES)), zero_division=0
    )
    summary = {
        "val_macro_f1": trained["best_f1"],
        "best_epoch": trained["best_epoch"],
        "best_val_loss": trained["best_val"],
        "test_accuracy": acc,
        "macro_f1": macro_f1,
        "macro_ovr_auc": auc,
        "per_class_f1": [float(v) for v in f1],
        "dy_f1_argmax": float(f1[pc.DY_INDEX]),
        "dy_f1_tuned": float(dy_f1_tuned[pc.DY_INDEX]),
        "dy_threshold": best_dy_t,
        "tuned_accuracy": acc_tuned,
        "tuned_macro_f1": macro_f1_tuned,
        "thresholds": list(pc.THRESHOLDS),
        "n_train": len(splits["y_train"]),
        "n_train_per_class": splits["n_per"],
        "n_val": len(splits["y_val"]),
        "n_test": len(y_test),
        "n_in": splits["n_in"],
        "input_mode": splits.get("input_mode", INPUT_MODE),
        "loss": cfg.loss_type,
        "model_type": cfg.model_type,
        "n_pcs": 0,
        "selected_pcs": [],
        "class_names": list(pc.CLASS_NAMES),
        "n_train_by_class": [int(n) for n in np.bincount(splits["y_train"], minlength=pc.N_CLASSES)],
        "feature_names": splits["feature_names"],
    }
    pc.save_summary_text(summary, RESULTS_DIR / "clf_summary.txt")
    np.save(RESULTS_DIR / "clf_summary.npy", summary, allow_pickle=True)
    (RESULTS_DIR / f"{RUN_NAME}.metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nBest validation macro-F1: {trained['best_f1']:.4f}")
    print(f"Wrote training figures to {TRAIN_DIR.resolve()}")
    print(f"Wrote inference figures to {INFERENCE_DIR.resolve()}")
    print(f"Wrote results to {RESULTS_DIR.resolve()}")
    pc.report_precision_vs_wp(y_test, proba_test)


def main():
    cfg = TrainConfig()
    print(f"Device: {cfg.device}")
    print(
        f"Input mode: {INPUT_MODE}   model: original ParticleClassifierMulticlass   "
        "loss: ce with class weights"
    )
    splits = load_shared_pcs()
    trained = train_original(splits, cfg)
    save_like_pca_classifier(splits, trained)


if __name__ == "__main__":
    main()
