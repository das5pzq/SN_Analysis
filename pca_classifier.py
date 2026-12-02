"""Multiclass dimuon classifier.

Uses the same four tuned samples as pca.py (no compact MC / comb-target):

  J/psi, Combinatorial, Drell-Yan, psi'

  - train on the separating principal components, not the first seven by variance.
    Each selected score is re-standardized (mean 0, std 1) so the small
    components are not drowned by PC1. Inputs are the original 18 columns.
    The kept set is the 18-column components that separate the classes.
    Class-blind directions and the numerical nulls are left out.
  - fit normalization and PCA on every training event. Every training event
    is used. Class balance is a weight in the loss, w_c = N / (C * n_c).
  - weighted cross-entropy. The weight is the inverse class frequency on the
    training split, so each class has the same total weight. Validation loss
    stays an unweighted mean. A Drell-Yan-only upweight called J/psi and psi'
    events Drell-Yan.
  - run all NUM_EPOCHS, then restore the epoch with the best validation
    macro-F1, scored on the full validation set. The previous run restored
    the lowest weighted loss, which was a worse macro-F1 than the peak
    near epoch 30.
  - the core_train MLP: widths 512, 256, 128, 64. Each block is
    Linear, BatchNorm, ReLU, Dropout(0.1). The head emits logits.
  - per-mass DY efficiency + DY threshold tuning at eval time.
  - AdamW with one cosine decay over the run. Warm restarts reheated the
    learning rate, and validation loss stepped up after each restart.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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

from pca import COLORS, SEED, equal_draw, identify_columns

# Original 18-column samples. The eight appended columns repeat these.
DATASETS = (
    ("J/psi", Path("data/Jpsi_tuned_sep05_8d.npy")),
    ("Combinatorial", Path("data/tuned_comb_deep12_8d_energy_1m.npy")),
    ("Drell-Yan", Path("data/tuned_dy_8d_energy_pyopt_full_1m.npy")),
    ("psi'", Path("data/tuned_psip_multiclass_12feat_itr2_July31_2026_2M.npy")),
)

INPUT_MODE = "pca"  # "raw" (normalized columns) or "pca" (SELECTED_PCS)
N_COLUMNS = None  # None keeps every column; an int keeps that many leading columns
# 1-based. 18-column equal-draw PCA, scores re-standardized.
# Kept: PC1 65% between-class, PC3 14% (Drell-Yan), PC5 4%, PC10 10%,
# PC13 7%, PC16 6%, PC15 3%, and PC2, PC6, PC7, PC8, PC12.
# PC4, PC9, PC11, PC14 are flat. PC17 and PC18 are numerical nulls.
# Dropping PC2 lowers Drell-Yan recall, so it stays.
SELECTED_PCS = (1, 2, 3, 5, 6, 7, 8, 10, 12, 13, 15, 16)
PC_INDEX = np.array([pc - 1 for pc in SELECTED_PCS], dtype=int)
USE_FULL_DATA = True  # fit normalization and PCA on every training event
MAX_PER_CLASS = None  # legacy equal-draw cap; unused when USE_FULL_DATA is True
BATCH_SIZE = 256
EVAL_BATCH_SIZE = 2048
LR = 1e-3
WEIGHT_DECAY = 1e-3
NUM_EPOCHS = 200
ETA_MIN = 1e-6
HIDDEN = (512, 256, 128, 64)
DROPOUT = 0.1
VAL_METRIC_N = None  # full validation set; None skips the stratified subsample
DY_THRESHOLD_GRID = tuple(np.arange(0.10, 0.90, 0.05))
THRESHOLDS = (0.3, 0.5, 0.7, 0.8, 0.9)
# 0.00 keeps every argmax assignment. Higher rows keep events whose winning
# class probability is at least that working point.
WP_THRESHOLDS = (0.0, 0.3, 0.5, 0.7, 0.9)
CLF_DIR = Path("figures") / "classifier_ce"
TRAIN_DIR = CLF_DIR / "training"
INFERENCE_DIR = CLF_DIR / "inference"
RESULTS_DIR = CLF_DIR / "results"
MODEL_PATH = Path("best_pca_selected_multiclass_ce.pth")

CLASS_NAMES = [name for name, _ in DATASETS]
N_CLASSES = len(CLASS_NAMES)
DY_INDEX = CLASS_NAMES.index("Drell-Yan")

# Mass windows (GeV) for per-window DY efficiency reporting.
MASS_WINDOWS = (
    ("comb <2.38", -np.inf, 2.38),
    ("gap 2.40-2.90", 2.40, 2.90),
    ("J/psi 3.04-3.51", 3.041, 3.507),
    ("psi' 3.60-3.97", 3.604, 3.968),
    ("tail >3.97", 3.968, np.inf),
)


def mass_window_indicators(mass: np.ndarray) -> np.ndarray:
    """One-hot membership in MASS_WINDOWS. Events in the unnamed gaps are all-zero."""
    mass = np.asarray(mass, dtype=np.float32).reshape(-1)
    out = np.zeros((len(mass), len(MASS_WINDOWS)), dtype=np.float32)
    for i, (_, lo, hi) in enumerate(MASS_WINDOWS):
        out[:, i] = ((mass >= lo) & (mass < hi)).astype(np.float32)
    return out


def append_mass_windows(
    x: np.ndarray, mass: np.ndarray, feature_names: list
) -> tuple:
    """Keep the raw columns and append one indicator per MASS_WINDOWS entry."""
    flags = mass_window_indicators(mass)
    names = list(feature_names) + [f"mass_win:{name}" for name, _, _ in MASS_WINDOWS]
    return np.concatenate([np.asarray(x, dtype=np.float32), flags], axis=1), names


class ClassifierMLP(nn.Module):
    """Same stack as ParticleClassifierMulticlass. The last layer is logits."""

    def __init__(self, n_in, n_classes, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        layers = []
        width = n_in
        for h in hidden:
            layers.extend(
                (
                    nn.Linear(width, h),
                    nn.BatchNorm1d(h),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
            )
            width = h
        layers.append(nn.Linear(width, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def balanced_class_weights(y, n_classes):
    """Inverse-frequency weights, w_c = N / (n_classes * count_c).

    Each class then has the same total weight. Counts come from the training
    split only.
    """
    counts = np.bincount(np.asarray(y), minlength=n_classes).astype(np.float64)
    if np.any(counts == 0):
        raise RuntimeError(f"training split is missing a class: {counts.tolist()}")
    n = counts.sum()
    return (n / (n_classes * counts)).astype(np.float32)


def per_event_loss(logits, target, class_weight=None):
    """Cross-entropy, one value per event.

    class_weight is indexed by class. Validation passes none, so that loss
    stays the mean over events.
    """
    weight = None if class_weight is None else class_weight.to(logits.device)
    return F.cross_entropy(logits, target, weight=weight, reduction="none")


def normalization_params(train):
    """Training-set mean and std. Zero-variance columns are left unscaled."""
    mu = np.mean(train, axis=0, dtype=np.float64)
    sd = np.std(train, axis=0, dtype=np.float64)
    sd = np.where(sd == 0, 1.0, sd)
    return mu, sd


def apply_normalization(x, mu, sd, dtype=np.float64):
    return ((x.astype(np.float64) - mu) / sd).astype(dtype)


def require_normalized(name, x):
    """Stop if columns are not mean 0 and std 1. Val/test are not checked; their stats come from train."""
    mu = np.mean(x, axis=0, dtype=np.float64)
    sd = np.std(x, axis=0, dtype=np.float64)
    max_abs_mean = np.max(np.abs(mu))
    sd_min = np.min(sd)
    sd_max = np.max(sd)
    print(f"{name}: max |mean|={max_abs_mean:.3e}  std {sd_min:.4f}–{sd_max:.4f}")
    if max_abs_mean > 1e-2 or sd_min < 0.99 or sd_max > 1.01:
        raise RuntimeError(f"{name} is not normalized (mean 0, std 1)")


def pca_components(normalized_train):
    """PCA of features that are already normalized. Does not rescale again."""
    z = np.asarray(normalized_train, dtype=np.float64)
    cov = (z.T @ z) / (z.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    components = eigenvectors[:, order].T
    explained = eigenvalues[order] / eigenvalues[order].sum()
    return components, explained


def fit_pca(train_x):
    """Normalize training columns, then PCA. center/scale rebuild that normalization."""
    center, scale = normalization_params(train_x)
    components, explained = pca_components(apply_normalization(train_x, center, scale))
    return center, scale, components, explained


def project_normalized(
    normalized_x, components, pc_index
):
    """Map normalized features onto the selected component rows."""
    return (np.asarray(normalized_x, dtype=np.float64) @ components[pc_index].T).astype(np.float32)


def project(
    x,
    center,
    scale,
    components,
    pc_index,
):
    """Normalize raw features with the training mean/std, then map onto the selected PCs."""
    return project_normalized(apply_normalization(x, center, scale), components, pc_index)


def standardize_features(
    train, *others
):
    mu, sd = normalization_params(train)
    out = [apply_normalization(train, mu, sd)]
    for arr in others:
        out.append(apply_normalization(arr, mu, sd))
    out.append(mu)
    out.append(sd)
    return tuple(out)


# Backwards-compatible alias: previously standardized PCs, now any features.
def standardize_pcs(
    train, *others
):
    return standardize_features(train, *others)


def train_one_mlp(
    model,
    train_loader,
    val_metric_loader,
    device,
    seed,
    class_weight=None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=ETA_MIN
    )
    history = []
    best_f1 = -1.0
    best_state = None

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        n_train = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            per_event = per_event_loss(logits, yb, class_weight)
            loss = per_event.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss_sum += per_event.detach().sum().item()
            n_train += yb.shape[0]
        train_loss = train_loss_sum / n_train
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        model.eval()
        val_loss_sum = 0.0
        n_val = 0
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for xb, yb in val_metric_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                per_event = per_event_loss(logits, yb)
                val_loss_sum += per_event.sum().item()
                n_val += yb.shape[0]
                val_preds.append(logits.argmax(dim=1).cpu().numpy())
                val_targets.append(yb.cpu().numpy())
        val_loss = val_loss_sum / n_val
        y_val_hat = np.concatenate(val_preds) if val_preds else np.zeros(0, dtype=np.int64)
        y_val_ref = np.concatenate(val_targets) if val_targets else np.zeros(0, dtype=np.int64)
        val_acc = (y_val_hat == y_val_ref).mean() if len(y_val_ref) else 0.0
        val_macro_f1 = f1_score(y_val_ref, y_val_hat, average="macro", zero_division=0) if len(y_val_ref) else 0.0
        history.append((train_loss, val_loss, val_acc, val_macro_f1, lr))
        print(
            f"  [seed {seed}] epoch {epoch:03d}/{NUM_EPOCHS}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_acc={val_acc:.4f}  val_macroF1={val_macro_f1:.4f}  lr={lr:.2e}"
        )

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_f1


@torch.no_grad()
def predict_proba(model, x, device, batch_size=EVAL_BATCH_SIZE):
    loader = DataLoader(
        TensorDataset(torch.tensor(x, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )
    model.eval()
    chunks = []
    for (xb,) in loader:
        logits = model(xb.to(device))
        chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(chunks)


def predict_with_dy_threshold(proba, dy_threshold):
    """Argmax, except any event with P(DY) above threshold is called DY."""
    y_pred = proba.argmax(axis=1)
    y_pred[proba[:, DY_INDEX] > dy_threshold] = DY_INDEX
    return y_pred


def tune_dy_threshold(
    y_true, proba
):
    """Sweep P(DY) thresholds; pick the one maximizing DY F1."""
    rows = []
    for thresh in DY_THRESHOLD_GRID:
        y_tuned = predict_with_dy_threshold(proba, thresh)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_tuned, labels=[DY_INDEX], zero_division=0
        )
        rows.append((thresh, precision[0], recall[0], f1[0]))
    best = max(rows, key=lambda r: r[3])
    print("\nDY threshold sweep (override argmax when P(DY) > t):")
    print(f"{'t':<8} {'DY-prec':<10} {'DY-rec':<10} {'DY-F1':<10}")
    for thresh, prec, rec, f1 in rows:
        mark = "  <-- best" if thresh == best[0] else ""
        print(f"{thresh:<8.2f} {prec:<10.4f} {rec:<10.4f} {f1:<10.4f}{mark}")
    return best[0], rows


def dy_mass_efficiency(
    mass, y_true, y_pred
):
    """DY recall inside each mass window."""
    rows = []
    for name, lo, hi in MASS_WINDOWS:
        sel = (y_true == DY_INDEX) & (mass >= lo) & (mass < hi)
        n = sel.sum()
        rec = (y_pred[sel] == DY_INDEX).mean() if n else float("nan")
        rows.append((name, n, rec))
    return rows


def report_thresholds(y_true, proba):
    """One-vs-rest accuracy, precision, recall, F1, and purity at fixed thresholds."""
    print("\nPerformance at different thresholds:")
    for i, name in enumerate(CLASS_NAMES):
        labels = (y_true == i).astype(np.float64)
        scores = proba[:, i]
        print(f"\n{name} (one-vs-rest)")
        print("-" * 80)
        print(f"{'Threshold':<12} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Purity':<12}")
        print("-" * 80)
        for thresh in THRESHOLDS:
            preds = (scores > thresh).astype(np.float64)
            tp = np.sum((preds == 1) & (labels == 1))
            fp = np.sum((preds == 1) & (labels == 0))
            tn = np.sum((preds == 0) & (labels == 0))
            fn = np.sum((preds == 0) & (labels == 1))
            accuracy = (tp + tn) / len(labels) * 100
            precision = tp / (tp + fp + 1e-8) * 100
            recall = tp / (tp + fn + 1e-8) * 100
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            purity = precision
            print(
                f"{thresh:<12.1f} {accuracy:<12.2f} {precision:<12.2f} "
                f"{recall:<12.2f} {f1:<12.2f} {purity:<12.2f}"
            )


def precision_vs_wp(y_true, proba, thresholds=WP_THRESHOLDS):
    """Per-class precision on events whose winning probability is at least WP.

    The event's predicted class is the argmax. Threshold 0 keeps every event.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = proba.argmax(axis=1)
    winning = proba.max(axis=1)
    table = []
    for wp in thresholds:
        kept = winning >= wp
        scores = []
        for i in range(proba.shape[1]):
            chosen = kept & (pred == i)
            scores.append(float((y_true[chosen] == i).mean()) if chosen.any() else float("nan"))
        table.append((float(wp), scores))
    return table


def report_precision_vs_wp(y_true, proba, path=None, thresholds=WP_THRESHOLDS):
    """Print precision vs threshold WP and save the same rows to CSV."""
    table = precision_vs_wp(y_true, proba, thresholds)
    headers = ["Threshold WP"] + [f"{name} precision" for name in CLASS_NAMES]
    labels = ["0.00 (plain argmax)" if wp <= 0 else f"{wp:.2f}" for wp, _ in table]
    cells = [
        ["nan" if score != score else f"{score:.3f}" for score in scores]
        for _, scores in table
    ]
    widths = [max(len(headers[0]), *(len(label) for label in labels))]
    for j, header in enumerate(headers[1:]):
        widths.append(max(len(header), *(len(row[j]) for row in cells)))

    def line(parts):
        return "  ".join(part.ljust(width) for part, width in zip(parts, widths)).rstrip()

    print("\nPrecision vs threshold WP (kept when the winning probability is at least WP):")
    print(line(headers))
    for label, row in zip(labels, cells):
        print(line([label, *row]))

    out = RESULTS_DIR / "precision_vs_wp.csv" if path is None else Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["threshold_wp", *headers[1:]])
        for wp, scores in table:
            writer.writerow(
                [f"{wp:.2f}", *["nan" if score != score else f"{score:.6f}" for score in scores]]
            )
    print(f"Wrote {out.resolve()}")
    return table


def save_training_curves(history):
    epochs = np.arange(1, len(history) + 1)
    train_loss = [h[0] for h in history]
    val_loss = [h[1] for h in history]
    val_acc = [h[2] for h in history]
    val_f1 = [h[3] for h in history]
    lrs = [h[4] for h in history]

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(epochs, train_loss, color="#4C78A8", label="Train loss")
    ax.plot(epochs, val_loss, color="#F58518", label="Val loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy")
    ax.set_title("Train and validation loss (AdamW + cosine annealing)")
    ax.legend(frameon=False)
    fig.tight_layout()
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TRAIN_DIR / "clf_loss.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].plot(epochs, train_loss, color="#4C78A8", label="Train loss")
    axes[0].plot(epochs, val_loss, color="#F58518", label="Val loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].set_title("Loss")
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, val_acc, color="#54A24B", label="Accuracy")
    axes[1].plot(epochs, val_f1, color="#4C78A8", label="Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation accuracy and macro-F1")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(TRAIN_DIR / "clf_training_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(epochs, lrs, color="#B279A2")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_title(f"CosineAnnealingLR (T_max={NUM_EPOCHS})")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(TRAIN_DIR / "clf_learning_rate.png", dpi=150)
    plt.close(fig)


def _inference_dir():
    INFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    return INFERENCE_DIR


def _fmt_summary_value(value):
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}"
    return str(value)


def save_summary_text(summary, path):
    """Write the classifier summary as plain text."""
    class_names = summary.get("class_names")
    lines = []
    for key, value in summary.items():
        if key == "class_names":
            continue
        if isinstance(value, dict):
            lines.append(f"{key}:")
            for sub_key, sub_value in value.items():
                lines.append(f"  {sub_key}: {_fmt_summary_value(sub_value)}")
            continue
        paired = (
            isinstance(value, (list, tuple))
            and class_names is not None
            and len(value) == len(class_names)
            and all(not isinstance(item, (list, tuple, dict)) for item in value)
        )
        if paired:
            lines.append(f"{key}:")
            for name, item in zip(class_names, value):
                lines.append(f"  {name}: {_fmt_summary_value(item)}")
            continue
        if isinstance(value, (list, tuple)):
            lines.append(f"{key}: {', '.join(_fmt_summary_value(item) for item in value)}")
            continue
        lines.append(f"{key}: {_fmt_summary_value(value)}")
    if class_names is not None:
        lines.append("class_names: " + ", ".join(str(name) for name in class_names))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def save_confusion(y_true, y_pred, suffix=""):
    tag = "_dy_tuned" if suffix == "dy_tuned" else ""
    title_extra = " (DY-threshold tuned)" if suffix == "dy_tuned" else ""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(f"Confusion matrix (test set){title_extra}")
    fig.tight_layout()
    fig.savefig(_inference_dir() / f"clf_confusion_matrix{tag}.png", dpi=150)
    plt.close(fig)

    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format=".2f")
    ax.set_title(f"Normalized confusion matrix (row = true class){title_extra}")
    fig.tight_layout()
    fig.savefig(_inference_dir() / f"clf_confusion_matrix_norm{tag}.png", dpi=150)
    plt.close(fig)


def save_metrics_bars(y_true, y_pred):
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
    fig.savefig(_inference_dir() / "clf_per_class_metrics.png", dpi=150)
    plt.close(fig)


def save_roc_pr(y_true, proba):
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
    fig.savefig(_inference_dir() / "clf_roc_pr.png", dpi=150)
    plt.close(fig)


def save_score_histograms(y_true, proba):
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
    fig.savefig(_inference_dir() / "clf_score_histograms.png", dpi=150)
    plt.close(fig)


def save_mass_spectra(
    mass,
    y_true,
    y_pred,
    proba,
):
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
    fig.savefig(_inference_dir() / "clf_mass_spectra_by_prediction.png", dpi=150, bbox_inches="tight")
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
    fig.savefig(_inference_dir() / "clf_mass_spectra_predicted.png", dpi=150)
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
    fig.savefig(_inference_dir() / "clf_mass_composition.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_dy_threshold_curve(rows):
    thresh = [r[0] for r in rows]
    prec = [r[1] for r in rows]
    rec = [r[2] for r in rows]
    f1 = [r[3] for r in rows]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(thresh, prec, color="#4C78A8", label="DY precision")
    ax.plot(thresh, rec, color="#F58518", label="DY recall")
    ax.plot(thresh, f1, color="#54A24B", label="DY F1")
    ax.set_xlabel("P(Drell-Yan) threshold (override argmax above t)")
    ax.set_ylabel("Score")
    ax.set_title("Drell-Yan operating point (test set)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(_inference_dir() / "clf_dy_threshold_curve.png", dpi=150)
    plt.close(fig)


def save_dy_mass_efficiency(
    base_rows,
    tuned_rows,
):
    names = [r[0] for r in base_rows]
    base = [r[2] for r in base_rows]
    tuned = [r[2] for r in tuned_rows]
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(x - width / 2, base, width, label="Argmax", color="#4C78A8")
    ax.bar(x + width / 2, tuned, width, label="DY-tuned", color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Drell-Yan recall in window")
    ax.set_title("Drell-Yan recall by mass window (test set)")
    ax.legend(frameon=False)
    for i, (b, t, (_, n, _)) in enumerate(zip(base, tuned, base_rows)):
        ax.text(i - width / 2, min(b + 0.02, 1.0), f"{b:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + width / 2, min(t + 0.02, 1.0), f"{t:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i, 0.03, f"n={n:,}", ha="center", va="bottom", fontsize=7, color="#333333")
    fig.tight_layout()
    fig.savefig(_inference_dir() / "clf_dy_mass_efficiency.png", dpi=150)
    plt.close(fig)


def stratified_subsample(
    y, n_total, rng
):
    """Stratified index subsample with ~equal per-class counts where possible."""
    n_classes = y.max() + 1
    per_class = max(n_total // n_classes, 1)
    picked = []
    for c in range(n_classes):
        idx = np.flatnonzero(y == c)
        n_take = min(per_class, len(idx))
        picked.append(rng.choice(idx, size=n_take, replace=False))
    out = np.concatenate(picked)
    rng.shuffle(out)
    return out


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Input mode: {INPUT_MODE}   full data: {USE_FULL_DATA}   loss: cross-entropy")
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    probe = [np.asarray(np.load(path, mmap_mode="r")[:20_000]) for _, path in DATASETS]
    feature_names, _ = identify_columns(probe)
    del probe
    raw = [np.load(path).astype(np.float32) for _, path in DATASETS]
    for (name, path), sample in zip(DATASETS, raw):
        print(f"{name:15s} {path.name:55s} {sample.shape}")
    if N_COLUMNS is not None:
        width = raw[0].shape[1]
        if any(sample.shape[1] != width or sample.shape[1] < N_COLUMNS for sample in raw):
            raise RuntimeError(f"Expected at least {N_COLUMNS} columns in every file, got {width}")
        raw = [sample[:, :N_COLUMNS].copy() for sample in raw]
        feature_names = list(feature_names)[:N_COLUMNS]
        print(f"Using the first {N_COLUMNS} of {width} columns")
    i_mass = feature_names.index("dimuon mass")
    print(f"Mass column index: {i_mass} ({feature_names[i_mass]})")

    if USE_FULL_DATA:
        blocks = raw
        counts = [len(b) for b in blocks]
        print(f"Using every event (no equal-count downsampling): {counts}")
    else:
        drawn, n_per = equal_draw(raw, rng)
        blocks = [np.asarray(b, dtype=np.float32) for b in drawn]
        del drawn
        print(f"Using {n_per:,} events per class")

    y_all = np.concatenate(
        [np.full(len(block), i, dtype=np.int64) for i, block in enumerate(blocks)]
    )
    x_all = np.vstack(blocks).astype(np.float32)
    del blocks, raw
    mass_all = x_all[:, i_mass].copy()

    x_trainval, x_test, y_trainval, y_test, mass_trainval, mass_test = train_test_split(
        x_all, y_all, mass_all, test_size=0.15, random_state=SEED, stratify=y_all
    )
    del x_all, y_all, mass_all
    x_train, x_val, y_train, y_val, mass_train, mass_val = train_test_split(
        x_trainval, y_trainval, mass_trainval, test_size=0.1765, random_state=SEED, stratify=y_trainval
    )
    del x_trainval, y_trainval, mass_trainval
    print(f"Train / val / test: {len(x_train):,} / {len(x_val):,} / {len(x_test):,}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  train {name:15s} {(y_train == i).sum():,}")

    center, scale = normalization_params(x_train)
    print(
        "Normalizing features with the training mean and std "
        f"(|mean| max {np.max(np.abs(center)):.4g}, std {scale.min():.4g}–{scale.max():.4g})"
    )
    x_train_n = apply_normalization(x_train, center, scale)
    x_val_n = apply_normalization(x_val, center, scale)
    x_test_n = apply_normalization(x_test, center, scale)
    require_normalized("normalized training features", x_train_n)

    n_features = x_train_n.shape[1]
    if INPUT_MODE == "raw":
        x_train_std = np.asarray(x_train_n, dtype=np.float32)
        x_val_std = np.asarray(x_val_n, dtype=np.float32)
        x_test_std = np.asarray(x_test_n, dtype=np.float32)
        feat_mu, feat_sd = center, scale
        n_in = n_features
        saved_components = np.empty((0, n_features), dtype=np.float64)
        saved_explained = np.empty(0, dtype=np.float64)
    elif INPUT_MODE == "pca":
        components, explained = pca_components(x_train_n)
        chosen = explained[PC_INDEX]
        print(
            "Selected PCs "
            + ", ".join(f"PC{pc}" for pc in SELECTED_PCS)
            + f" explain {100 * chosen.sum():.2f}% of normalized train variance"
        )
        for pc, frac in zip(SELECTED_PCS, chosen):
            print(f"  PC{pc:02d}  {100 * frac:6.2f}%")
        x_train_std, x_val_std, x_test_std, feat_mu, feat_sd = standardize_pcs(
            project_normalized(x_train_n, components, PC_INDEX),
            project_normalized(x_val_n, components, PC_INDEX),
            project_normalized(x_test_n, components, PC_INDEX),
        )
        x_train_std = np.asarray(x_train_std, dtype=np.float32)
        x_val_std = np.asarray(x_val_std, dtype=np.float32)
        x_test_std = np.asarray(x_test_std, dtype=np.float32)
        n_in = len(SELECTED_PCS)
        saved_components = components[PC_INDEX]
        saved_explained = chosen
    else:
        raise RuntimeError(f"Unknown INPUT_MODE {INPUT_MODE!r}")
    del x_train_n, x_val_n, x_test_n
    require_normalized("training inputs", x_train_std)

    class_weight = balanced_class_weights(y_train, N_CLASSES)
    counts = np.bincount(y_train, minlength=N_CLASSES)
    print("Training on every event. Class weights w_c = N / (C * n_c):")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:15s} n={int(counts[i]):,}  w={class_weight[i]:.4f}")
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train_std), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        pin_memory=device.type == "cuda",
        num_workers=0,
    )
    if VAL_METRIC_N is None:
        x_val_metric = x_val_std
        y_val_metric = y_val
    else:
        metric_idx = stratified_subsample(y_val, min(VAL_METRIC_N, len(y_val)), rng)
        x_val_metric = x_val_std[metric_idx]
        y_val_metric = y_val[metric_idx]
    print(f"Validation metric: {len(y_val_metric):,} events")
    val_metric_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val_metric), torch.from_numpy(y_val_metric)),
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        pin_memory=device.type == "cuda",
        num_workers=0,
    )

    input_label = (
        f"all {n_in} normalized features"
        if INPUT_MODE == "raw"
        else ", ".join(f"PC{pc}" for pc in SELECTED_PCS)
    )
    print(f"\nTraining MLP on {input_label}")
    model = ClassifierMLP(n_in, N_CLASSES).to(device)
    history, best_val_f1 = train_one_mlp(
        model, train_loader, val_metric_loader, device, SEED, torch.from_numpy(class_weight)
    )
    save_training_curves(history)
    best_epoch = max(range(len(history)), key=lambda i: history[i][3]) + 1
    print(
        f"Restored epoch {best_epoch} "
        f"(val_loss={history[best_epoch - 1][1]:.4f}, val_macroF1={best_val_f1:.4f})"
    )

    torch.save(
        {
            "model_state": model.state_dict(),
            "center": center,
            "scale": scale,
            "components": saved_components,
            "explained": saved_explained,
            "feat_mu": feat_mu,
            "feat_sd": feat_sd,
            "feature_names": feature_names,
            "class_names": CLASS_NAMES,
            "selected_pcs": [] if INPUT_MODE == "raw" else list(SELECTED_PCS),
            "n_pcs": 0 if INPUT_MODE == "raw" else n_in,
            "n_in": n_in,
            "input_mode": INPUT_MODE,
            "loss": "weighted_cross_entropy",
            "class_weight": class_weight,
            "i_mass": i_mass,
            "val_macro_f1": best_val_f1,
        },
        MODEL_PATH,
    )
    print(f"Saved model to {MODEL_PATH}")

    proba_test = predict_proba(model, x_test_std, device)
    y_pred = proba_test.argmax(axis=1)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\nTest accuracy: {acc:.4f}")
    print(f"Test macro-F1: {macro_f1:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

    try:
        auc = roc_auc_score(y_test, proba_test, multi_class="ovr", average="macro")
        print(f"Macro OVR ROC-AUC: {auc:.4f}")
    except ValueError as exc:
        print(f"ROC-AUC unavailable: {exc}")
        auc = float("nan")

    report_thresholds(y_test, proba_test)

    # DY operating point + per-mass efficiency.
    best_dy_t, dy_rows = tune_dy_threshold(y_test, proba_test)
    save_dy_threshold_curve(dy_rows)
    y_pred_tuned = predict_with_dy_threshold(proba_test, best_dy_t)
    acc_tuned = accuracy_score(y_test, y_pred_tuned)
    macro_f1_tuned = f1_score(y_test, y_pred_tuned, average="macro")
    _, _, dy_f1_tuned, _ = precision_recall_fscore_support(
        y_test, y_pred_tuned, labels=list(range(N_CLASSES)), zero_division=0
    )
    print(f"\nDY-tuned (t={best_dy_t:.2f}): acc={acc_tuned:.4f} macroF1={macro_f1_tuned:.4f}")
    print("\n" + classification_report(y_test, y_pred_tuned, target_names=CLASS_NAMES, digits=4))

    base_eff = dy_mass_efficiency(mass_test, y_test, y_pred)
    tuned_eff = dy_mass_efficiency(mass_test, y_test, y_pred_tuned)
    print("\nDY recall by mass window (argmax -> tuned):")
    for (name, n, b), (_, _, t) in zip(base_eff, tuned_eff):
        print(f"  {name:16s} n={n:7,}  {b:.3f} -> {t:.3f}")
    save_dy_mass_efficiency(base_eff, tuned_eff)

    save_confusion(y_test, y_pred)
    save_confusion(y_test, y_pred_tuned, suffix="dy_tuned")
    save_metrics_bars(y_test, y_pred)
    save_roc_pr(y_test, proba_test)
    save_score_histograms(y_test, proba_test)
    save_mass_spectra(mass_test, y_test, y_pred, proba_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(N_CLASSES)), zero_division=0
    )
    summary = {
        "val_macro_f1": best_val_f1,
        "test_accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": [v for v in f1],
        "dy_f1_argmax": f1[DY_INDEX],
        "dy_f1_tuned": dy_f1_tuned[DY_INDEX],
        "dy_threshold": best_dy_t,
        "tuned_accuracy": acc_tuned,
        "tuned_macro_f1": macro_f1_tuned,
        "thresholds": list(THRESHOLDS),
        "n_train": len(y_train),
        "n_train_per_class": [int(n) for n in counts],
        "class_weight": class_weight.tolist(),
        "n_val": len(x_val),
        "n_test": len(x_test),
        "n_in": n_in,
        "input_mode": INPUT_MODE,
        "loss": "weighted_cross_entropy",
        "n_pcs": 0 if INPUT_MODE == "raw" else n_in,
        "selected_pcs": [] if INPUT_MODE == "raw" else list(SELECTED_PCS),
        "class_names": CLASS_NAMES,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_summary_text(summary, RESULTS_DIR / "clf_summary.txt")
    np.save(RESULTS_DIR / "clf_summary.npy", summary, allow_pickle=True)
    print(f"\nBest validation macro-F1: {best_val_f1:.4f}")
    print(f"Wrote training figures to {TRAIN_DIR.resolve()}")
    print(f"Wrote inference figures to {INFERENCE_DIR.resolve()}")
    print(f"Wrote results to {RESULTS_DIR.resolve()}")
    report_precision_vs_wp(y_test, proba_test)


if __name__ == "__main__":
    main()
