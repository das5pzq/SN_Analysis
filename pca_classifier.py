"""Multiclass dimuon classifier on the top 7 principal components.

Uses the same four tuned samples as pca.py (no compact MC / comb-target):

  J/psi, Combinatorial, Drell-Yan, psi'

Strategies aimed at max validation accuracy given this data:
  - use the full equal-count draw (DY is the hard class; more data helps)
  - residual MLP + BatchNorm (capacity for overlapping kinematics)
  - focal loss (emphasize hard DY / J-psi / psi' confusions)
  - early stop on val_acc, not val_loss
  - AdamW + CosineAnnealingWarmRestarts
  - seed ensemble of MLPs
  - HistGradientBoosting on the same PCs, soft-fused with the MLP ensemble
"""

from __future__ import annotations

from pathlib import Path
import shutil

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from pca import COLORS, DATASETS, SEED, equal_draw, identify_columns

N_PCS = 7
MAX_PER_CLASS = None  # use full equal-count draw
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 200
PATIENCE = 25
T_0 = 10
T_MULT = 2
ETA_MIN = 1e-6
HIDDEN = 256
N_BLOCKS = 4
DROPOUT = 0.0
FOCAL_GAMMA = 2.0
LABEL_SMOOTHING = 0.05
N_ENSEMBLE = 3
MLP_BLEND = 0.55  # weight on MLP ensemble vs HGB in soft fusion
OUT_DIR = Path("figures")
MODEL_PATH = Path("best_pca7_multiclass.pth")

CLASS_NAMES = [name for name, _ in DATASETS]
N_CLASSES = len(CLASS_NAMES)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.bn1 = nn.BatchNorm1d(width)
        self.fc2 = nn.Linear(width, width)
        self.bn2 = nn.BatchNorm1d(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.bn1(self.fc1(x))))
        h = self.bn2(self.fc2(h))
        return F.gelu(x + self.drop(h))


class ResidualMLP(nn.Module):
    def __init__(
        self,
        n_in: int,
        n_classes: int,
        hidden: int = HIDDEN,
        n_blocks: int = N_BLOCKS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([ResidualBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h)


class FocalLoss(nn.Module):
    """Multiclass focal loss with optional label smoothing."""

    def __init__(self, gamma: float = FOCAL_GAMMA, label_smoothing: float = LABEL_SMOOTHING):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        n_classes = logits.shape[1]
        with torch.no_grad():
            true_dist = torch.zeros_like(logits)
            true_dist.fill_(self.label_smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.label_smoothing)
        pt = (probs * true_dist).sum(dim=1).clamp(min=1e-8)
        ce = -(true_dist * log_probs).sum(dim=1)
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def fit_pca(train_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    z = (train_x - center) / scale
    cov = (z.T @ z) / (z.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    components = eigenvectors[:, order].T
    explained = eigenvalues[order] / eigenvalues[order].sum()
    return center, scale, components, explained


def project(x: np.ndarray, center: np.ndarray, scale: np.ndarray, components: np.ndarray, n_pcs: int) -> np.ndarray:
    z = (x - center) / scale
    return (z @ components[:n_pcs].T).astype(np.float32)


def standardize_pcs(
    train: np.ndarray, *others: np.ndarray
) -> tuple[np.ndarray, ...]:
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    out = [(train - mu) / sd]
    for arr in others:
        out.append((arr - mu) / sd)
    out.append(mu)
    out.append(sd)
    return tuple(out)


def train_one_mlp(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    seed: int,
) -> tuple[list[tuple[float, float, float, float]], float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    criterion = FocalLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=T_0, T_mult=T_MULT, eta_min=ETA_MIN
    )
    history: list[tuple[float, float, float, float]] = []
    best_acc = -1.0
    best_state = None
    wait = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        n_train = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(xb)
            n_train += len(xb)
        train_loss /= max(n_train, 1)
        scheduler.step()
        lr = float(optimizer.param_groups[0]["lr"])

        model.eval()
        val_loss = 0.0
        correct = 0
        n_val = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * len(xb)
                correct += (logits.argmax(dim=1) == yb).sum().item()
                n_val += len(xb)
        val_loss /= max(n_val, 1)
        val_acc = correct / max(n_val, 1)
        history.append((train_loss, val_loss, val_acc, lr))
        print(
            f"  [seed {seed}] epoch {epoch:03d}/{NUM_EPOCHS}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_acc={val_acc:.4f}  lr={lr:.2e}"
        )

        if val_acc > best_acc + 1e-5:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  [seed {seed}] early stop at epoch {epoch} (best val_acc={best_acc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_acc


@torch.no_grad()
def predict_proba_models(models: list[nn.Module], x: np.ndarray, device: torch.device) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(torch.tensor(x, dtype=torch.float32)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    accum = None
    for model in models:
        model.eval()
        chunks = []
        for (xb,) in loader:
            logits = model(xb.to(device))
            chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
        proba = np.vstack(chunks)
        accum = proba if accum is None else accum + proba
    return accum / len(models)


def train_hgb(pc_train: np.ndarray, y_train: np.ndarray, pc_val: np.ndarray, y_val: np.ndarray):
    print("\nTraining HistGradientBoosting on PC1–PC7")
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_depth=8,
        max_iter=400,
        min_samples_leaf=40,
        l2_regularization=1e-3,
        early_stopping=True,
        validation_fraction=None,
        n_iter_no_change=30,
        random_state=SEED,
    )
    # Pass explicit val set via warm start loop for monitoring
    best_iter = None
    best_acc = -1.0
    # Fit with built-in early stopping on a held fraction drawn from train is fine,
    # but we already have a val set — use subsample of train for internal stop, score on val.
    clf.set_params(validation_fraction=0.1, early_stopping=True)
    clf.fit(pc_train, y_train)
    val_pred = clf.predict(pc_val)
    val_acc = accuracy_score(y_val, val_pred)
    print(f"  HGB val_acc={val_acc:.4f}  n_iter_={getattr(clf, 'n_iter_', '?')}")
    return clf, val_acc


def _restart_epochs(n_epochs: int) -> list[int]:
    restarts: list[int] = []
    cycle = T_0
    boundary = T_0
    while boundary < n_epochs:
        restarts.append(boundary)
        cycle *= T_MULT
        boundary += cycle
    return restarts


def save_training_curves(history: list[tuple[float, float, float, float]], tag: str = "") -> None:
    suffix = f"_{tag}" if tag else ""
    epochs = np.arange(1, len(history) + 1)
    train_loss = [h[0] for h in history]
    val_loss = [h[1] for h in history]
    val_acc = [h[2] for h in history]
    lrs = [h[3] for h in history]
    restarts = _restart_epochs(len(history))

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(epochs, train_loss, color="#4C78A8", label="Train loss")
    ax.plot(epochs, val_loss, color="#F58518", label="Val loss")
    for i, r in enumerate(restarts):
        ax.axvline(
            r, color="#888888", ls="--", lw=0.8, alpha=0.8,
            label="LR restart" if i == 0 else None,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Focal loss")
    ax.set_title("Train and validation loss (AdamW + cosine warm restarts)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"clf_loss{suffix}.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].plot(epochs, train_loss, color="#4C78A8", label="Train loss")
    axes[0].plot(epochs, val_loss, color="#F58518", label="Val loss")
    for r in restarts:
        axes[0].axvline(r, color="#888888", ls="--", lw=0.8, alpha=0.7)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Focal loss")
    axes[0].set_title("Loss")
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, val_acc, color="#54A24B")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation accuracy")
    axes[1].set_title("Validation accuracy (early-stop metric)")
    axes[1].set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"clf_training_curves{suffix}.png", dpi=150)
    plt.close(fig)

    # Canonical names for the primary (first) ensemble member
    if not tag or tag == "seed0":
        for src_name, dst_name in [
            (f"clf_loss{suffix}.png", "clf_loss.png"),
            (f"clf_training_curves{suffix}.png", "clf_training_curves.png"),
        ]:
            src = OUT_DIR / src_name
            dst = OUT_DIR / dst_name
            if src.exists() and src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)

    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(epochs, lrs, color="#B279A2")
    for r in restarts:
        ax.axvline(r, color="#888888", ls="--", lw=0.8, alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_title(f"CosineAnnealingWarmRestarts (T_0={T_0}, T_mult={T_MULT})")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"clf_learning_rate{suffix}.png", dpi=150)
    plt.close(fig)
    if not tag or tag == "seed0":
        src = OUT_DIR / f"clf_learning_rate{suffix}.png"
        dst = OUT_DIR / "clf_learning_rate.png"
        if src.exists() and src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "clf_confusion_matrix.png", dpi=150)
    plt.close(fig)

    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format=".2f")
    ax.set_title("Normalized confusion matrix (row = true class)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "clf_confusion_matrix_norm.png", dpi=150)
    plt.close(fig)


def save_metrics_bars(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(N_CLASSES), zero_division=0
    )
    x = np.arange(N_CLASSES)
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.bar(x - width, precision, width, label="Precision", color="#4C78A8")
    ax.bar(x, recall, width, label="Recall", color="#F58518")
    ax.bar(x + width, f1, width, label="F1", color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-class precision, recall, and F1 (test)")
    ax.legend(frameon=False)
    for i, n in enumerate(support):
        ax.text(i, 0.02, f"n={n:,}", ha="center", va="bottom", fontsize=8, color="#333333")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "clf_per_class_metrics.png", dpi=150)
    plt.close(fig)


def save_roc_pr(y_true: np.ndarray, proba: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for i, name in enumerate(CLASS_NAMES):
        y_bin = (y_true == i).astype(np.int32)
        fpr, tpr, _ = roc_curve(y_bin, proba[:, i])
        auc = roc_auc_score(y_bin, proba[:, i])
        axes[0].plot(fpr, tpr, color=COLORS[name], label=f"{name} (AUC={auc:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#888888", ls="--", lw=0.8)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("One-vs-rest ROC (test)")
    axes[0].legend(frameon=False, fontsize=8)

    for i, name in enumerate(CLASS_NAMES):
        y_bin = (y_true == i).astype(np.int32)
        precision, recall, _ = precision_recall_curve(y_bin, proba[:, i])
        axes[1].plot(recall, precision, color=COLORS[name], label=name)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("One-vs-rest precision–recall (test)")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "clf_roc_pr.png", dpi=150)
    plt.close(fig)


def save_score_histograms(y_true: np.ndarray, proba: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.5), sharex=True)
    bins = np.linspace(0, 1, 41)
    for i, (name, ax) in enumerate(zip(CLASS_NAMES, axes.ravel())):
        signal = proba[y_true == i, i]
        background = proba[y_true != i, i]
        ax.hist(background, bins=bins, density=True, histtype="stepfilled",
                alpha=0.35, color="#999999", label="Other classes")
        ax.hist(signal, bins=bins, density=True, histtype="step",
                linewidth=1.6, color=COLORS[name], label=f"True {name}")
        ax.set_title(f"P({name}) on test events")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "clf_score_histograms.png", dpi=150)
    plt.close(fig)


def save_mass_spectra(
    mass: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
) -> None:
    bins = np.linspace(1.4, 5.5, 80)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), sharex=True)
    for i, (name, ax) in enumerate(zip(CLASS_NAMES, axes.ravel())):
        true_mass = mass[y_true == i]
        pred_mass = mass[y_pred == i]
        ax.hist(true_mass, bins=bins, histtype="step", linewidth=1.6,
                color=COLORS[name], label=f"True {name}", density=True)
        ax.hist(pred_mass, bins=bins, histtype="stepfilled", alpha=0.35,
                color=COLORS[name], label=f"Predicted {name}", density=True)
        ax.set_title(name)
        ax.set_xlabel("Dimuon mass (GeV)")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Mass spectra: true class vs events predicted as that class", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "clf_mass_spectra_by_prediction.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for i, name in enumerate(CLASS_NAMES):
        axes[0].hist(mass[y_pred == i], bins=bins, histtype="step", linewidth=1.5,
                     color=COLORS[name], label=name, density=False)
    axes[0].set_xlabel("Dimuon mass (GeV)")
    axes[0].set_ylabel("Events / bin")
    axes[0].set_title("Test-set mass by predicted class")
    axes[0].legend(frameon=False, fontsize=8)

    for i, name in enumerate(CLASS_NAMES):
        axes[1].hist(mass, bins=bins, weights=proba[:, i], histtype="step",
                     linewidth=1.5, color=COLORS[name], label=name)
    axes[1].set_xlabel("Dimuon mass (GeV)")
    axes[1].set_ylabel("Weighted events / bin")
    axes[1].set_title("Mass spectra weighted by class probability")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "clf_mass_spectra_predicted.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), sharex=True)
    for i, (name, ax) in enumerate(zip(CLASS_NAMES, axes.ravel())):
        mask = y_pred == i
        for j, true_name in enumerate(CLASS_NAMES):
            sub = mass[mask & (y_true == j)]
            if len(sub) == 0:
                continue
            ax.hist(sub, bins=bins, histtype="step", linewidth=1.4,
                    color=COLORS[true_name], label=f"true {true_name}", density=False)
        ax.set_title(f"Predicted {name}")
        ax.set_xlabel("Dimuon mass (GeV)")
        ax.set_ylabel("Events / bin")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Mass composition inside each predicted class", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "clf_mass_composition.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    OUT_DIR.mkdir(exist_ok=True)

    raw = [np.load(path) for _, path in DATASETS]
    for (name, path), sample in zip(DATASETS, raw):
        print(f"{name:15s} {path.name:55s} {sample.shape}")

    feature_names, _ = identify_columns(raw)
    i_mass = feature_names.index("dimuon mass")
    print(f"Mass column index: {i_mass} ({feature_names[i_mass]})")

    drawn, n_per = equal_draw(raw, rng)
    if MAX_PER_CLASS is not None and n_per > MAX_PER_CLASS:
        drawn = [block[rng.choice(len(block), MAX_PER_CLASS, replace=False)] for block in drawn]
        n_per = MAX_PER_CLASS
    print(f"Using {n_per:,} events per class")

    x_all = np.vstack(drawn).astype(np.float64)
    y_all = np.concatenate([np.full(len(block), i, dtype=np.int64) for i, block in enumerate(drawn)])
    mass_all = x_all[:, i_mass].copy()

    x_trainval, x_test, y_trainval, y_test, mass_trainval, mass_test = train_test_split(
        x_all, y_all, mass_all, test_size=0.15, random_state=SEED, stratify=y_all
    )
    x_train, x_val, y_train, y_val, mass_train, mass_val = train_test_split(
        x_trainval, y_trainval, mass_trainval, test_size=0.1765, random_state=SEED, stratify=y_trainval
    )
    print(f"Train / val / test: {len(x_train):,} / {len(x_val):,} / {len(x_test):,}")

    center, scale, components, explained = fit_pca(x_train)
    cum = np.cumsum(explained)
    print(f"Top {N_PCS} PCs explain {100 * cum[N_PCS - 1]:.2f}% of train variance")
    for i in range(N_PCS):
        print(f"  PC{i + 1:02d}  {100 * explained[i]:6.2f}%   cum {100 * cum[i]:6.2f}%")

    pc_train_raw = project(x_train, center, scale, components, N_PCS)
    pc_val_raw = project(x_val, center, scale, components, N_PCS)
    pc_test_raw = project(x_test, center, scale, components, N_PCS)
    pc_train, pc_val, pc_test, pc_mu, pc_sd = standardize_pcs(pc_train_raw, pc_val_raw, pc_test_raw)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(pc_train), torch.tensor(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=device.type == "cuda",
        num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(pc_val), torch.tensor(y_val)),
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=device.type == "cuda",
        num_workers=0,
    )

    models: list[nn.Module] = []
    histories = []
    mlp_val_accs = []
    print(f"\nTraining {N_ENSEMBLE}-seed residual MLP ensemble on PC1–PC7")
    for k in range(N_ENSEMBLE):
        seed_k = SEED + 17 * k
        model = ResidualMLP(N_PCS, N_CLASSES).to(device)
        history, best_acc = train_one_mlp(model, train_loader, val_loader, device, seed_k)
        models.append(model)
        histories.append(history)
        mlp_val_accs.append(best_acc)
        save_training_curves(history, tag=f"seed{k}")
        print(f"  seed {seed_k}: best val_acc={best_acc:.4f}")

    mlp_proba_val = predict_proba_models(models, pc_val, device)
    mlp_val_ens = accuracy_score(y_val, mlp_proba_val.argmax(axis=1))
    print(f"MLP ensemble val_acc={mlp_val_ens:.4f}  (members: {[f'{a:.4f}' for a in mlp_val_accs]})")

    hgb, hgb_val = train_hgb(pc_train, y_train, pc_val, y_val)
    hgb_proba_val = hgb.predict_proba(pc_val)

    # Choose blend weight on validation
    best_blend = MLP_BLEND
    best_blend_acc = -1.0
    for w in np.linspace(0.0, 1.0, 21):
        fused = w * mlp_proba_val + (1.0 - w) * hgb_proba_val
        acc = accuracy_score(y_val, fused.argmax(axis=1))
        if acc > best_blend_acc:
            best_blend_acc = acc
            best_blend = float(w)
    print(f"Best MLP/HGB blend weight={best_blend:.2f}  val_acc={best_blend_acc:.4f}")

    candidates = {
        "mlp_ensemble": (mlp_val_ens, lambda p_m, p_h: p_m),
        "hgb": (hgb_val, lambda p_m, p_h: p_h),
        "fused": (best_blend_acc, lambda p_m, p_h: best_blend * p_m + (1.0 - best_blend) * p_h),
    }
    best_name = max(candidates, key=lambda k: candidates[k][0])
    best_val_acc, fuse_fn = candidates[best_name]
    print(f"Selected predictor: {best_name}  val_acc={best_val_acc:.4f}")

    torch.save(
        {
            "model_states": [m.state_dict() for m in models],
            "center": center,
            "scale": scale,
            "components": components[:N_PCS],
            "explained": explained[:N_PCS],
            "pc_mu": pc_mu,
            "pc_sd": pc_sd,
            "feature_names": feature_names,
            "class_names": CLASS_NAMES,
            "n_pcs": N_PCS,
            "i_mass": i_mass,
            "blend": best_blend,
            "selected": best_name,
            "mlp_val_accs": mlp_val_accs,
            "hgb_val_acc": hgb_val,
            "fused_val_acc": best_blend_acc,
        },
        MODEL_PATH,
    )
    joblib.dump(hgb, OUT_DIR / "clf_hgb.joblib")
    print(f"Saved model to {MODEL_PATH}")

    mlp_proba_test = predict_proba_models(models, pc_test, device)
    hgb_proba_test = hgb.predict_proba(pc_test)
    proba_test = fuse_fn(mlp_proba_test, hgb_proba_test)
    y_pred = proba_test.argmax(axis=1)

    # Also report each head on test
    for name, proba in [
        ("mlp_ensemble", mlp_proba_test),
        ("hgb", hgb_proba_test),
        ("fused", best_blend * mlp_proba_test + (1.0 - best_blend) * hgb_proba_test),
    ]:
        print(f"Test [{name:12s}] acc={accuracy_score(y_test, proba.argmax(1)):.4f}")

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\nSelected ({best_name}) test accuracy: {acc:.4f}")
    print(f"Selected ({best_name}) test macro-F1: {macro_f1:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

    try:
        auc = roc_auc_score(y_test, proba_test, multi_class="ovr", average="macro")
        print(f"Macro OVR ROC-AUC: {auc:.4f}")
    except ValueError as exc:
        print(f"ROC-AUC unavailable: {exc}")

    save_confusion(y_test, y_pred)
    save_metrics_bars(y_test, y_pred)
    save_roc_pr(y_test, proba_test)
    save_score_histograms(y_test, proba_test)
    save_mass_spectra(mass_test, y_test, y_pred, proba_test)

    summary = {
        "selected": best_name,
        "val_acc": float(best_val_acc),
        "test_accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "blend": best_blend,
        "mlp_val_accs": mlp_val_accs,
        "hgb_val_acc": float(hgb_val),
        "n_train": int(len(x_train)),
        "n_val": int(len(x_val)),
        "n_test": int(len(x_test)),
        "n_pcs": N_PCS,
        "explained_top7": explained[:N_PCS].tolist(),
        "class_names": CLASS_NAMES,
    }
    np.save(OUT_DIR / "clf_summary.npy", summary, allow_pickle=True)
    print(f"\nBest validation accuracy: {best_val_acc:.4f} ({best_name})")
    print(f"Wrote figures to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
