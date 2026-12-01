"""Multiclass MLP on all 26 raw features.

Same training setup as pca_classifier.py. Each column is normalized with the
training-set mean and standard deviation. No PCA.

Outputs go to figures/classifier_26/ and models/classifier_26.pth.
"""

from pathlib import Path

import numpy as np

import pca_classifier as clf

DATASETS = (
    ("J/psi", Path("data/Jpsi_tuned_sep05_8d_26feat.npy")),
    ("Combinatorial", Path("data/tuned_comb_deep12_8d_energy_1m_26feat.npy")),
    ("Drell-Yan", Path("data/tuned_dy_8d_energy_pyopt_full_1m_26feat.npy")),
    ("psi'", Path("data/tuned_psip_multiclass_12feat_itr2_clip05_26feat.npy")),
)
N_FEATURES = 26


def configure():
    clf.DATASETS = DATASETS
    clf.INPUT_MODE = "raw"
    clf.CLASS_NAMES = [name for name, _ in DATASETS]
    clf.N_CLASSES = len(clf.CLASS_NAMES)
    clf.DY_INDEX = clf.CLASS_NAMES.index("Drell-Yan")
    clf.CLF_DIR = Path("figures") / "classifier_26"
    clf.TRAIN_DIR = clf.CLF_DIR / "training"
    clf.INFERENCE_DIR = clf.CLF_DIR / "inference"
    clf.RESULTS_DIR = clf.CLF_DIR / "results"
    clf.MODEL_PATH = Path("models") / "classifier_26.pth"


def main():
    configure()
    for _, path in DATASETS:
        n_col = np.load(path, mmap_mode="r").shape[1]
        if n_col != N_FEATURES:
            raise RuntimeError(f"{path} has {n_col} columns, expected {N_FEATURES}")
    clf.main()


if __name__ == "__main__":
    main()
