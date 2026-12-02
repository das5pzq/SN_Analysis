"""Regularization must limit memorization without cutting the run short."""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import pca_classifier


def _separable_split():
    rng = np.random.default_rng(0)
    xs = []
    ys = []
    for c in range(pca_classifier.N_CLASSES):
        center = np.zeros(12, dtype=np.float32)
        center[c] = 6.0
        xs.append(center + rng.normal(0, 0.3, size=(64, 12)).astype(np.float32))
        ys.append(np.full(64, c, dtype=np.int64))
    x_train = np.concatenate(xs)
    y_train = np.concatenate(ys)
    y_val = (y_train + 1) % pca_classifier.N_CLASSES
    return x_train, y_train, x_train.copy(), y_val


def _loader(x, y, shuffle):
    return DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=32,
        shuffle=shuffle,
    )


def test_class_weights_follow_inverse_frequency():
    """w_c = N / (C * n_c), applied only when a weight vector is passed."""
    y = np.array([0, 0, 0, 0, 1, 1, 2, 3])
    weights = pca_classifier.balanced_class_weights(y, pca_classifier.N_CLASSES)
    counts = np.bincount(y, minlength=pca_classifier.N_CLASSES)
    expected = len(y) / (pca_classifier.N_CLASSES * counts)
    assert np.allclose(weights, expected)
    logits = torch.tensor(
        [
            [4.0, 0.0, 0.1, 0.0],
            [0.2, 0.2, 0.2, 3.0],
            [0.0, 0.0, 5.0, 0.0],
        ]
    )
    target = torch.tensor([0, 3, 2])
    unweighted = pca_classifier.per_event_loss(logits, target)
    expected_unweighted = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    assert torch.allclose(unweighted, expected_unweighted)
    weight = torch.tensor(weights)
    weighted = pca_classifier.per_event_loss(logits, target, weight)
    assert torch.allclose(weighted, unweighted * weight[target])


def test_default_mlp_is_a_plain_classifier():
    model = pca_classifier.ClassifierMLP(12, pca_classifier.N_CLASSES)
    allowed = (torch.nn.Linear, torch.nn.BatchNorm1d, torch.nn.ReLU, torch.nn.Dropout)
    assert all(isinstance(module, allowed) for module in model.net)
    hidden_blocks = list(model.net)[:-1]
    block = (torch.nn.Linear, torch.nn.BatchNorm1d, torch.nn.ReLU, torch.nn.Dropout)
    for start in range(0, len(hidden_blocks), 4):
        assert tuple(type(module) for module in hidden_blocks[start:start + 4]) == block
    linears = [module for module in model.net if isinstance(module, torch.nn.Linear)]
    assert [module.out_features for module in linears[:-1]] == list(pca_classifier.HIDDEN)
    assert linears[-1].out_features == pca_classifier.N_CLASSES
    drops = [module for module in model.net if isinstance(module, torch.nn.Dropout)]
    assert len(drops) == len(pca_classifier.HIDDEN)
    assert all(module.p == pca_classifier.DROPOUT for module in drops)


def test_learning_rate_decays_across_the_full_run():
    """A restart schedule puts the learning rate back near its maximum after T_0 epochs."""
    saved = (pca_classifier.NUM_EPOCHS, pca_classifier.LR)
    pca_classifier.NUM_EPOCHS = 12
    pca_classifier.LR = 1e-2
    try:
        x_train, y_train, x_val, y_val = _separable_split()
        model = pca_classifier.ClassifierMLP(x_train.shape[1], pca_classifier.N_CLASSES)
        history, _ = pca_classifier.train_one_mlp(
            model,
            _loader(x_train, y_train, shuffle=True),
            _loader(x_val, y_val, shuffle=False),
            torch.device("cpu"),
            seed=0,
        )
        lrs = [row[4] for row in history]
        assert len(history) == pca_classifier.NUM_EPOCHS
        assert lrs[-1] < lrs[0]
        assert lrs[9] < pca_classifier.LR * 0.5
    finally:
        pca_classifier.NUM_EPOCHS, pca_classifier.LR = saved


def test_mass_window_indicators_mark_named_windows():
    mass = np.array([2.0, 2.6, 3.2, 3.8, 5.0, 2.39], dtype=np.float32)
    flags = pca_classifier.mass_window_indicators(mass)
    assert flags.shape == (6, len(pca_classifier.MASS_WINDOWS))
    assert flags.dtype == np.float32
    assert np.allclose(flags[:5].sum(axis=1), 1.0)
    assert flags[5].sum() == 0.0
    names = [name for name, _, _ in pca_classifier.MASS_WINDOWS]
    assert names[flags[0].argmax()] == "comb <2.38"
    assert names[flags[2].argmax()] == "J/psi 3.04-3.51"
    assert names[flags[3].argmax()] == "psi' 3.60-3.97"


def test_precision_vs_wp_keeps_events_above_winning_probability(tmp_path):
    """WP = 0 is plain argmax. A higher WP drops low-confidence predictions."""
    y = np.array([0, 0, 1, 1])
    proba = np.array(
        [
            [0.90, 0.10, 0.00, 0.00],
            [0.60, 0.40, 0.00, 0.00],
            [0.80, 0.15, 0.05, 0.00],
            [0.05, 0.85, 0.05, 0.05],
        ]
    )
    table = pca_classifier.precision_vs_wp(y, proba, (0.0, 0.7))
    by_wp = dict(table)
    assert np.allclose(by_wp[0.0][0], 2.0 / 3.0)
    assert by_wp[0.0][1] == 1.0
    assert np.isnan(by_wp[0.0][2])
    assert np.allclose(by_wp[0.7][0], 0.5)
    assert by_wp[0.7][1] == 1.0

    out = tmp_path / "precision_vs_wp.csv"
    saved = (pca_classifier.RESULTS_DIR, pca_classifier.CLASS_NAMES)
    pca_classifier.RESULTS_DIR = tmp_path
    pca_classifier.CLASS_NAMES = ["J/psi", "psi'", "Drell-Yan", "Combinatorial"]
    try:
        pca_classifier.report_precision_vs_wp(y, proba, out, (0.0, 0.7))
    finally:
        pca_classifier.RESULTS_DIR, pca_classifier.CLASS_NAMES = saved
    lines = out.read_text().splitlines()
    assert lines[0] == "threshold_wp,J/psi precision,psi' precision,Drell-Yan precision,Combinatorial precision"
    assert lines[1].startswith("0.00,0.666667,1.000000,nan,nan")
    assert lines[2].startswith("0.70,0.500000,1.000000,nan,nan")


def test_append_mass_windows_keeps_raw_columns():
    x = np.arange(12, dtype=np.float32).reshape(2, 6)
    mass = np.array([3.2, 5.0], dtype=np.float32)
    out, names = pca_classifier.append_mass_windows(x, mass, ["a", "b", "c", "d", "e", "f"])
    assert out.shape == (2, 6 + len(pca_classifier.MASS_WINDOWS))
    assert np.allclose(out[:, :6], x)
    assert names[:6] == ["a", "b", "c", "d", "e", "f"]
    assert names[6].startswith("mass_win:")
