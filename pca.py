"""PCA and feature-relationship analysis of the four tuned dimuon samples.

Uses only these arrays (compact MC and comb-target files are excluded):

  data/Jpsi_tuned_sep05_8d_26feat.npy
  data/tuned_comb_deep12_8d_energy_1m_26feat.npy
  data/tuned_dy_8d_energy_pyopt_full_1m_26feat.npy
  data/tuned_psip_multiclass_12feat_itr2_clip05_26feat.npy

Each row is one dimuon and each file has 26 columns. Columns that satisfy an
exact kinematic identity are named from that identity. The rest use the
canonical column order.

Classes are given equal weight: each sample is drawn down to the smallest
file. Every PCA runs on columns normalized to mean 0 and standard deviation 1.
The pooled analysis uses the pooled draw. Each class is also decomposed on its
own events, normalized with that class's mean and standard deviation, so the
loadings show which components and features carry the variance inside the class.

Running this module writes diagnostics under ``figures/pca/diagnostics/``,
2D/3D galleries under ``figures/pca/projections/``, and tables under
``figures/pca/results/``.
"""

import csv
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import stats

# DATASETS = (
#     ("J/psi", Path("data/Jpsi_tuned_sep05_8d.npy")),
#     ("Combinatorial", Path("data/tuned_comb_deep12_8d_energy_1m.npy")),
#     ("Drell-Yan", Path("data/tuned_dy_8d_energy_pyopt_full_1m.npy")),
#     ("psi'", Path("data/tuned_psip_multiclass_12feat_itr2_July31_2026_2M.npy")),
# )


DATASETS = (
    ("J/psi", Path("data/Jpsi_tuned_sep05_8d_26feat.npy")),
    ("Combinatorial", Path("data/tuned_comb_deep12_8d_energy_1m_26feat.npy")),
    ("Drell-Yan", Path("data/tuned_dy_8d_energy_pyopt_full_1m_26feat.npy")),
    ("psi'", Path("data/tuned_psip_multiclass_12feat_itr2_clip05_26feat.npy")),
)


SEED = 42
PLOT_PER_CLASS = 8_000
HIST_SUBSAMPLE = 12_000
PCA_DIR = Path("figures") / "pca"
OUT_DIR = PCA_DIR / "diagnostics"
PCA_ROOT = PCA_DIR / "projections"
PCA_2D_PAIRS = PCA_ROOT / "2d" / "pairs"
PCA_2D_MOSAICS = PCA_ROOT / "2d" / "mosaics"
PCA_2D_BIPLOTS = PCA_ROOT / "2d" / "biplots"
PCA_3D_TRIPLETS = PCA_ROOT / "3d" / "triplets"
PCA_3D_MOSAICS = PCA_ROOT / "3d" / "mosaics"
STATS_DIR = PCA_DIR / "results"
MAX_PC_INDIVIDUAL = 10  # save pairwise 2D projections for PC1..PC10
MAX_PC_3D = 8  # save 3D triplets for PC1..PC8 (56 combinations)
COLORS = {
    "J/psi": "#0072B2",
    "Combinatorial": "#E69F00",
    "Drell-Yan": "#009E73",
    "psi'": "#CC79A7",
}
# 1-based components passed to pca_classifier.py.
CLASSIFIER_PCS = (1, 3, 5, 6, 9, 10, 12, 14, 15)

# Column order of the tuned 26-feature arrays. identify_columns overwrites a
# name when that column matches a kinematic identity on every sample.
# Columns 0–17 follow the dimuon-tagger extractor; 18–25 are the added columns
# (pT is exact; z vertices differ by dz vtx).
CANONICAL_FEATURE_NAMES = (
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


def ensure_pca_projection_dirs():
    for path in (
        PCA_2D_PAIRS,
        PCA_2D_MOSAICS,
        PCA_2D_BIPLOTS,
        PCA_3D_TRIPLETS,
        PCA_3D_MOSAICS,
    ):
        path.mkdir(parents=True, exist_ok=True)


def apply_plot_style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#333333",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def median_rel(pred, true):
    scale = np.maximum(np.abs(true), 1e-12)
    return np.median(np.abs(pred - true) / scale)


def identify_columns(samples):
    """Name columns that match a kinematic identity on every sample."""
    names = [f"col {i}" for i in range(samples[0].shape[1])]
    notes = []
    probe = samples[0]
    n = min(80_000, len(probe))
    x = probe[np.random.default_rng(SEED).choice(len(probe), n, replace=False)]
    n_col = x.shape[1]

    sum_hits = []
    for i in range(n_col):
        for j in range(i + 1, n_col):
            total = x[:, i] + x[:, j]
            for k in range(n_col):
                if k in (i, j):
                    continue
                if median_rel(total, x[:, k]) < 1e-8:
                    sum_hits.append((i, j, k))
    # Vertex z also sums exactly (z pos = dz + z neg). Dimuon energy is the
    # sum whose three columns are positive.
    energy_hits = [
        hit for hit in sum_hits
        if min(x[:, hit[0]].min(), x[:, hit[1]].min(), x[:, hit[2]].min()) > 0
    ]
    if len(energy_hits) != 1:
        raise RuntimeError(f"Expected one positive sum identity, found {energy_hits} among {sum_hits}")
    i_a, i_b, i_e = energy_hits[0]
    for sample in samples:
        err = np.max(np.abs(sample[:, i_a] + sample[:, i_b] - sample[:, i_e]))
        if err > 1e-8:
            raise RuntimeError(f"Energy sum failed, max abs error {err}")
    names[i_e] = "dimuon E"
    names[i_a] = "muon E a"
    names[i_b] = "muon E b"
    notes.append(
        f"col {i_a} + col {i_b} = col {i_e} on every event (dimuon energy)."
    )

    y_hits = []
    for i_e_try in range(n_col):
        for i_pz in range(n_col):
            if i_e_try == i_pz:
                continue
            energy = x[:, i_e_try]
            pz = x[:, i_pz]
            ok = ((energy - pz) > 1e-6) & ((energy + pz) > 1e-6)
            if ok.mean() < 0.99:
                continue
            rapidity = 0.5 * np.log((energy[ok] + pz[ok]) / (energy[ok] - pz[ok]))
            for i_y in range(n_col):
                if i_y in (i_e_try, i_pz):
                    continue
                if median_rel(rapidity, x[ok, i_y]) < 1e-8:
                    y_hits.append((i_y, i_e_try, i_pz))
    y_hits = [hit for hit in y_hits if hit[1] == i_e]
    if len(y_hits) != 1:
        raise RuntimeError(f"Expected one rapidity identity, found {y_hits}")
    i_y, _, i_pz = y_hits[0]
    names[i_y] = "dimuon y"
    names[i_pz] = "dimuon pz"
    notes.append(
        f"col {i_y} = artanh(pz/E) from col {i_e} and col {i_pz}."
    )

    mT = np.sqrt(np.clip(x[:, i_e] ** 2 - x[:, i_pz] ** 2, 0, None))
    i_mt = None
    for i in range(n_col):
        if median_rel(mT, x[:, i]) < 1e-8:
            i_mt = i
            break
    if i_mt is None:
        raise RuntimeError("Transverse mass column not found")
    names[i_mt] = "dimuon mT"
    notes.append(f"col {i_mt} = sqrt(E^2 - pz^2).")

    i_mass = None
    i_eta = None
    for i_m in range(n_col):
        if i_m in (i_e, i_pz, i_mt, i_y):
            continue
        pt2 = mT**2 - x[:, i_m] ** 2
        if np.mean(pt2 > 1e-8) < 0.99:
            continue
        pt = np.sqrt(np.clip(pt2, 0, None))
        eta = np.arcsinh(x[:, i_pz] / np.maximum(pt, 1e-12))
        for i_eta_try in range(n_col):
            if i_eta_try in (i_m, i_e, i_pz, i_mt):
                continue
            if median_rel(eta, x[:, i_eta_try]) < 1e-8:
                i_mass = i_m
                i_eta = i_eta_try
                break
        if i_mass is not None:
            break
    if i_mass is None:
        raise RuntimeError("Mass / eta pair not found")
    names[i_mass] = "dimuon mass"
    names[i_eta] = "dimuon eta"
    notes.append(
        f"col {i_mass} is mass and col {i_eta} is eta: "
        "eta = arcsinh(pz / sqrt(mT^2 - mass^2))."
    )
    return names, notes


def complete_feature_names(names):
    """Fill any remaining ``col N`` slots with canonical physics/detector labels."""
    out = list(names)
    n = len(out)
    if n != len(CANONICAL_FEATURE_NAMES):
        raise RuntimeError(
            f"Expected {len(CANONICAL_FEATURE_NAMES)} features, got {n}"
        )
    alias = {"muon E a": "muon E pos", "muon E b": "muon E neg"}
    for i, name in enumerate(out):
        if name == f"col {i}":
            out[i] = CANONICAL_FEATURE_NAMES[i]
        elif name in alias:
            out[i] = alias[name]
    return out


def build_pc_labels(
    components,
    explained,
    between_frac,
    feature_names,
    constraint_align=None,
    loading_threshold=0.20,
    max_drivers=4,
):
    """Return long, axis, and compact tick labels for every principal component."""
    long_labels = []
    axis_labels = []
    tick_labels = []
    n_pc = len(explained)
    for i in range(n_pc):
        loading = components[i]
        top = np.argsort(np.abs(loading))[::-1]
        drivers = [
            feature_names[j]
            for j in top
            if abs(loading[j]) >= loading_threshold
        ][:max_drivers]
        suffix = ""
        if constraint_align is not None:
            if constraint_align[i] > 0.9:
                suffix = " · exact null (E = Epos + Eneg)"
            elif explained[i] < 1e-4 and constraint_align[i] > 0.5:
                suffix = " · near-null (E ≈ pz collinearity)"
        driver_txt = ", ".join(drivers) if drivers else "mixed small loadings"
        long = (
            f"PC{i + 1:02d}: {100 * explained[i]:.2f}% variance, "
            f"{100 * between_frac[i]:.0f}% between-class — {driver_txt}{suffix}"
        )
        long_labels.append(long)
        axis_labels.append(
            f"PC{i + 1:02d} ({100 * explained[i]:.1f}% var, "
            f"{100 * between_frac[i]:.0f}% btwn)"
        )
        tick_labels.append(f"PC{i + 1:02d}\n{100 * explained[i]:.1f}%")
    return long_labels, axis_labels, tick_labels


def equal_draw(samples, rng):
    n = min(len(sample) for sample in samples)
    drawn = []
    for sample in samples:
        idx = rng.choice(len(sample), size=n, replace=False)
        drawn.append(sample[idx])
    return drawn, n


def class_mean_var(blocks):
    means = np.stack([block.mean(axis=0) for block in blocks])
    variances = np.stack([block.var(axis=0) for block in blocks])
    return means, variances


def normalization_params(x):
    """Column mean and std. A zero-variance column is left unscaled."""
    mu = np.mean(x, axis=0, dtype=np.float64)
    sd = np.std(x, axis=0, dtype=np.float64)
    sd = np.where(sd == 0, 1.0, sd)
    return mu, sd


def apply_normalization(x, mu, sd):
    return (np.asarray(x, dtype=np.float64) - mu) / sd


def require_normalized(name, x):
    """Stop if columns are not mean 0 and std 1. PCA is only valid after this."""
    mu = np.mean(x, axis=0, dtype=np.float64)
    sd = np.std(x, axis=0, dtype=np.float64)
    max_abs_mean = np.max(np.abs(mu))
    sd_min = np.min(sd)
    sd_max = np.max(sd)
    print(f"{name}: max |mean|={max_abs_mean:.3e}  std {sd_min:.4f}–{sd_max:.4f}")
    if max_abs_mean > 1e-2 or sd_min < 0.99 or sd_max > 1.01:
        raise RuntimeError(f"{name} is not normalized (mean 0, std 1)")


def fit_pca(normalized, name):
    """Eigen-decomposition of a matrix that is already normalized. Does not rescale."""
    z = np.asarray(normalized, dtype=np.float64)
    require_normalized(name, z)
    cov = (z.T @ z) / (z.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0.0, None)
    components = eigenvectors[:, order].T
    explained = eigenvalues / eigenvalues.sum()
    return components, explained, eigenvalues


def orient_components(components):
    """Flip each component so its largest loading is positive."""
    out = np.array(components, dtype=np.float64, copy=True)
    for i in range(len(out)):
        j = np.argmax(np.abs(out[i]))
        if out[i, j] < 0:
            out[i] *= -1.0
    return out


def pc_driver_line(
    components,
    explained,
    feature_names,
    index,
    cumulative=None,
):
    loading = components[index]
    top = np.argsort(np.abs(loading))[::-1]
    parts = []
    for j in top:
        weight = abs(loading[j])
        if weight < 0.20:
            break
        share = 100.0 * explained[index] * weight**2
        parts.append(f"{feature_names[j]} ({loading[j]:+.2f}, {share:.1f}% var)")
        if len(parts) == 4:
            break
    driver = ", ".join(parts) if parts else "mixed small loadings"
    head = f"PC{index + 1:02d}: {100 * explained[index]:6.2f}%"
    if cumulative is not None:
        head += f"  cumulative {100 * cumulative[index]:6.2f}%"
    return f"{head} — {driver}"


def class_pca(block, name):
    """Normalize one class on its own events, then PCA."""
    mu, sd = normalization_params(block)
    components, explained, _ = fit_pca(apply_normalization(block, mu, sd), f"{name} before PCA")
    components = orient_components(components)
    cumulative = np.cumsum(explained)
    k90 = np.searchsorted(cumulative, 0.90) + 1
    k95 = np.searchsorted(cumulative, 0.95) + 1
    return components, explained, cumulative, k90, k95


def fit_pooled_pca(normalized_blocks):
    z = np.vstack([np.asarray(block, dtype=np.float64) for block in normalized_blocks])
    components, explained, eigenvalues = fit_pca(z, "pooled features before PCA")
    return components, explained, eigenvalues, z


def feature_between_class_fraction(drawn):
    """Fraction of each feature's variance that sits between class means."""
    pooled = np.vstack(drawn)
    grand = pooled.mean(axis=0)
    class_means = np.stack([block.mean(axis=0) for block in drawn])
    between = ((class_means - grand) ** 2).mean(axis=0)
    total = pooled.var(axis=0)
    return between / np.maximum(total, 1e-30)


def compute_feature_statistics(
    drawn, labels, feature_names
):
    rows = []
    for name, block in zip(labels, drawn):
        for j, feat in enumerate(feature_names):
            col = block[:, j]
            rows.append(
                {
                    "class": name,
                    "feature": feat,
                    "count": len(col),
                    "mean": np.mean(col),
                    "std": np.std(col),
                    "min": np.min(col),
                    "max": np.max(col),
                    "median": np.median(col),
                    "q25": np.percentile(col, 25),
                    "q75": np.percentile(col, 75),
                    "iqr": np.percentile(col, 75) - np.percentile(col, 25),
                    "skewness": stats.skew(col),
                    "kurtosis": stats.kurtosis(col),
                }
            )
    return rows


def top_correlations(corr, feature_names, n=15):
    pairs = []
    n_feat = len(feature_names)
    for i in range(n_feat):
        for j in range(i + 1, n_feat):
            pairs.append((feature_names[i], feature_names[j], corr[i, j]))
    pairs.sort(key=lambda t: abs(t[2]), reverse=True)
    return pairs[:n]


def main():
    apply_plot_style()
    rng = np.random.default_rng(SEED)
    labels = [name for name, _ in DATASETS]
    raw = [np.load(path) for _, path in DATASETS]
    for (name, path), sample in zip(DATASETS, raw):
        print(f"{name:15s} {path.name:55s} {sample.shape}")

    feature_names, notes = identify_columns(raw)
    feature_names = complete_feature_names(feature_names)
    print("\nColumn identities")
    for note in notes:
        print(f"  {note}")
    print("Features:", ", ".join(feature_names))

    drawn, n_per = equal_draw(raw, rng)
    center, scale = normalization_params(np.vstack(drawn))
    standardized = [apply_normalization(block, center, scale) for block in drawn]
    components, explained, eigenvalues, z_pooled = fit_pooled_pca(standardized)
    cumulative = np.cumsum(explained)
    scores = [block @ components.T for block in standardized]
    score_means, score_vars = class_mean_var(scores)
    between = score_means.var(axis=0)
    total = np.stack(scores).reshape(-1, scores[0].shape[1]).var(axis=0)
    between_frac = between / np.maximum(total, 1e-30)
    feat_between_frac = feature_between_class_fraction(drawn)

    raw_means = np.stack([block.mean(axis=0) for block in drawn])
    raw_stds = np.stack([block.std(axis=0) for block in drawn])
    corr_std = np.corrcoef(z_pooled, rowvar=False)

    i_e = feature_names.index("dimuon E")
    i_a = feature_names.index("muon E pos")
    i_b = feature_names.index("muon E neg")
    constraint = np.zeros(len(feature_names))
    constraint[i_e] = 1.0
    constraint[i_a] = -1.0
    constraint[i_b] = -1.0
    constraint /= np.linalg.norm(constraint)
    constraint_align = np.abs(components @ constraint)
    pc_long, pc_axis, pc_ticks = build_pc_labels(
        components, explained, between_frac, feature_names, constraint_align
    )

    print(f"\nEqual draw: {n_per:,} events per sample ({len(labels)} samples)")
    print("\nPrincipal component labels")
    for line in pc_long:
        print(f"  {line}")
    print("\nVariance explained")
    for i, (frac, cum) in enumerate(zip(explained, cumulative)):
        mark = ""
        if constraint_align[i] > 0.9:
            mark = "  (exact null: dimuon E = muon E a + muon E b)"
        elif frac < 1e-6:
            mark = "  (near-null: dimuon E and pz are almost collinear)"
        print(f"  PC{i + 1:02d}  {100 * frac:6.2f}%   cumulative {100 * cum:6.2f}%{mark}")

    n90 = np.searchsorted(cumulative, 0.90) + 1
    n95 = np.searchsorted(cumulative, 0.95) + 1
    n99 = np.searchsorted(cumulative, 0.99) + 1
    print(f"\nComponents to reach 90% / 95% / 99%: {n90} / {n95} / {n99}")

    print("\nLargest |loadings| on the leading components")
    for i in range(n95):
        loading = components[i]
        top = np.argsort(np.abs(loading))[::-1][:5]
        parts = [
            f"{feature_names[j]} {loading[j]:+.2f}" for j in top if abs(loading[j]) >= 0.2
        ]
        sep = 100 * between_frac[i]
        print(f"  PC{i + 1} ({100 * explained[i]:.1f}% var, {sep:.0f}% of it between samples): {', '.join(parts)}")

    print("\nFeatures ranked by between-class variance fraction")
    rank = np.argsort(feat_between_frac)[::-1]
    for j in rank[:10]:
        print(f"  {feature_names[j]:20s}  {100 * feat_between_frac[j]:5.1f}%")

    print("\nStrongest feature correlations (pooled, standardized)")
    for a, b, r in top_correlations(corr_std, feature_names, n=12):
        print(f"  {a:20s}  {b:20s}  r = {r:+.3f}")

    print("\nSample means on the first six components (standardized units)")
    header = "  " + " ".join(f"{'PC' + str(i):>8s}" for i in range(1, 7))
    print(header)
    for name, mu in zip(labels, score_means):
        cells = " ".join(f"{value:8.2f}" for value in mu[:6])
        print(f"  {name:15s} {cells}")

    print("\nWithin-class PCA (each class normalized to mean 0, std 1 on its own events)")
    print("Components are fit separately, so PC1 of one class is not PC1 of another.")
    within_components = {}
    within_explained = {}
    within_cum = {}
    within_k90 = {}
    within_k95 = {}
    for name, block in zip(labels, drawn):
        components_c, explained_c, cumulative_c, k90_c, k95_c = class_pca(block, name)
        within_components[name] = components_c
        within_explained[name] = explained_c
        within_cum[name] = cumulative_c
        within_k90[name] = k90_c
        within_k95[name] = k95_c
        print(
            f"  {name:15s}  PC1 {100 * explained_c[0]:5.1f}%  "
            f"90% in {k90_c:2d}  95% in {k95_c:2d}"
        )
        for i in range(k95_c):
            print(f"    {pc_driver_line(components_c, explained_c, feature_names, i)}")

    stat_rows = compute_feature_statistics(drawn, labels, feature_names)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_pca_projection_dirs()

    save_scree(explained, cumulative, n95, pc_ticks, pc_axis)
    save_eigenvalues(eigenvalues)
    save_loadings(components, feature_names, n95, pc_ticks, pc_axis)
    save_loadings_full(components, feature_names, explained, between_frac, pc_long)
    save_means(score_means, labels, pc_ticks)
    save_pc_selection(score_means, np.sqrt(score_vars), labels, CLASSIFIER_PCS)
    save_feature_means(class_mean_var(standardized)[0], labels, feature_names)
    save_pc_grid(scores, labels, pc_axis)
    save_pc_projections_extended(scores, labels, pc_axis, between_frac)
    save_pc_projections_3d(scores, labels, pc_axis, between_frac)
    save_biplot(scores, labels, components, feature_names, 1, 2, pc_axis)
    save_biplot(scores, labels, components, feature_names, 1, 3, pc_axis)
    save_biplot(scores, labels, components, feature_names, 2, 3, pc_axis)
    save_pc_component_catalog(pc_long)
    save_correlation_heatmap(corr_std, feature_names)
    save_correlation_by_class(standardized, labels, feature_names)
    save_between_fraction(between_frac, explained, feat_between_frac, feature_names, pc_ticks)
    save_feature_overview(drawn, labels, feature_names)
    save_pc_distributions(scores, labels)
    save_within_class_scree(within_cum, labels)
    save_within_class_loadings(
        within_components, within_explained, within_k95, labels, feature_names
    )
    save_within_class_features(
        within_components, within_explained, labels, feature_names
    )
    write_within_class_report(
        within_components,
        within_explained,
        within_cum,
        within_k90,
        within_k95,
        labels,
        feature_names,
        n_per,
    )
    save_feature_separation_heatmap(raw_means, feature_names, labels)
    write_statistics_csv(stat_rows, corr_std, feature_names)
    write_pca_report(
        notes=notes,
        feature_names=feature_names,
        n_per=n_per,
        explained=explained,
        cumulative=cumulative,
        n90=n90,
        n95=n95,
        n99=n99,
        between_frac=between_frac,
        feat_between_frac=feat_between_frac,
        components=components,
        corr_std=corr_std,
        labels=labels,
        score_means=score_means,
        pc_long=pc_long,
    )

    summary = {
        "n_per_class": n_per,
        "feature_names": feature_names,
        "notes": notes,
        "explained": explained.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "cumulative": cumulative.tolist(),
        "components": components.tolist(),
        "between_frac": between_frac.tolist(),
        "feature_between_frac": feat_between_frac.tolist(),
        "correlation": corr_std.tolist(),
        "score_means": {name: mu.tolist() for name, mu in zip(labels, score_means)},
        "score_stds": {
            name: np.sqrt(var).tolist() for name, var in zip(labels, score_vars)
        },
        "raw_means": {name: mu.tolist() for name, mu in zip(labels, raw_means)},
        "raw_stds": {name: sd.tolist() for name, sd in zip(labels, raw_stds)},
        "center": center.tolist(),
        "scale": scale.tolist(),
        "n90": n90,
        "n95": n95,
        "n99": n99,
        "within_cum": {name: cum.tolist() for name, cum in within_cum.items()},
        "within_explained": {name: frac.tolist() for name, frac in within_explained.items()},
        "within_components": {
            name: comp.tolist() for name, comp in within_components.items()
        },
        "within_k90": within_k90,
        "within_k95": within_k95,
        "pc_labels": pc_long,
        "pc_axis_labels": pc_axis,
    }
    np.save(STATS_DIR / "pca_summary.npy", summary, allow_pickle=True)
    n_2d = len(list(PCA_2D_PAIRS.glob("*.png")))
    n_3d = len(list(PCA_3D_TRIPLETS.glob("*.png")))
    print(f"\nWrote figures to {OUT_DIR.resolve()}")
    print(f"Wrote 2D projections to {PCA_ROOT / '2d'} ({n_2d} pair plots, mosaics, biplots)")
    print(f"Wrote 3D projections to {PCA_ROOT / '3d'} ({n_3d} triplet plots)")
    print(f"Wrote statistics to {STATS_DIR.resolve()}")


def save_eigenvalues(eigenvalues):
    """Bar chart of the covariance eigenvalues, numbered by component."""
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(12.0, 5.6))
    xs = np.arange(1, len(eigenvalues) + 1)
    ax.bar(xs, eigenvalues, color="#4C78A8", alpha=0.85, edgecolor="white", lw=0.6)
    ax.plot(xs, eigenvalues, color="#F58518", marker="o", ms=4, lw=1.2)
    ax.set_xlabel("Component number")
    ax.set_ylabel("Eigenvalue")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"PC{i:02d}" for i in xs], fontsize=8)
    ax.set_title("Eigenvalues of the standardized covariance")
    ymax = eigenvalues.max() if len(eigenvalues) else 1.0
    ax.set_ylim(0, ymax * 1.28)
    for i, value in enumerate(eigenvalues):
        label = f"{value:.2f}" if value >= 0.1 else f"{value:.1e}"
        ax.text(
            i + 1,
            value + 0.02 * ymax,
            label,
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90,
        )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_eigenvalues.png", dpi=160)
    plt.close(fig)


def save_scree(explained, cumulative, n_mark, pc_ticks, pc_axis):
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    xs = np.arange(1, len(explained) + 1)
    ax.bar(xs, 100 * explained, color="#4C78A8", alpha=0.85, edgecolor="white", lw=0.6)
    ax.plot(xs, 100 * cumulative, color="#F58518", marker="o", ms=5, lw=2, label="Cumulative")
    ax.axhline(90, color="#555555", lw=0.8, ls="--", alpha=0.7)
    ax.axhline(95, color="#555555", lw=0.8, ls=":", alpha=0.7)
    ax.axvline(n_mark, color="#54A24B", lw=1.0, ls="--", label=f"95% variance ({pc_axis[n_mark - 1]})")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_xticks(xs)
    ax.set_xticklabels(pc_ticks, fontsize=7)
    ax.set_ylim(0, 105)
    ax.set_title("Pooled PCA scree plot (equal counts per class)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_scree.png", dpi=160)
    plt.close(fig)


def save_loadings(components, feature_names, n_keep, pc_ticks, pc_axis):
    loading = components[:n_keep]
    fig_w = 1.6 + 0.85 * n_keep
    fig_h = 0.42 * len(feature_names) + 2.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(loading.T, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
    ax.set_xticks(np.arange(n_keep))
    ax.set_xticklabels(pc_ticks[:n_keep], fontsize=7)
    ax.set_yticks(np.arange(len(feature_names)))
    ax.set_yticklabels(feature_names)
    ax.set_title(f"Feature loadings (PC01–PC{n_keep:02d})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Loading")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_loadings.png", dpi=160)
    plt.close(fig)


def save_loadings_full(components, feature_names, explained, between_frac, pc_long):
    n_pc = len(explained)
    fig, ax = plt.subplots(figsize=(max(14.0, 0.48 * n_pc + 4.0), max(7.4, 0.28 * len(feature_names) + 2.5)))
    im = ax.imshow(components.T, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
    ax.set_xticks(np.arange(n_pc))
    xlabels = [f"PC{i:02d}\n{100 * explained[i - 1]:.1f}%\n{100 * between_frac[i - 1]:.0f}% btwn" for i in range(1, n_pc + 1)]
    ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_yticks(np.arange(len(feature_names)))
    ax.set_yticklabels(feature_names)
    ax.set_title(f"All {n_pc} principal components (variance % and between-class % per PC)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Loading")
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_loadings_all.png", dpi=160)
    plt.close(fig)

    catalog_path = STATS_DIR / "pca_component_labels.txt"
    catalog_path.write_text("\n".join(pc_long) + "\n", encoding="utf-8")


def _plot_pc_pair_on_ax(
    ax,
    scores,
    labels,
    axis_a,
    axis_b,
    rng,
    *,
    point_size=4,
    alpha=0.16,
):
    for name, score in zip(labels, scores):
        take = rng.choice(len(score), size=min(PLOT_PER_CLASS, len(score)), replace=False)
        ax.scatter(
            score[take, axis_a - 1],
            score[take, axis_b - 1],
            s=point_size,
            alpha=alpha,
            linewidths=0,
            c=COLORS[name],
            rasterized=True,
        )
    ax.set_title(f"PC{axis_a:02d} vs PC{axis_b:02d}", fontsize=9)
    ax.grid(True, alpha=0.2, lw=0.5)


def save_scatter(
    scores,
    labels,
    axis_a,
    axis_b,
    pc_axis,
    out_dir=None,
):
    out_dir = PCA_2D_PAIRS if out_dir is None else out_dir
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    rng = np.random.default_rng(SEED + axis_a * 10 + axis_b)
    for name, score in zip(labels, scores):
        take = rng.choice(len(score), size=min(PLOT_PER_CLASS, len(score)), replace=False)
        ax.scatter(
            score[take, axis_a - 1],
            score[take, axis_b - 1],
            s=5,
            alpha=0.18,
            linewidths=0,
            c=COLORS[name],
            label=name,
            rasterized=True,
        )
    ax.set_xlabel(pc_axis[axis_a - 1])
    ax.set_ylabel(pc_axis[axis_b - 1])
    ax.set_title(f"{pc_axis[axis_a - 1]} vs {pc_axis[axis_b - 1]}")
    ax.legend(frameon=False, markerscale=3, loc="best")
    ax.grid(True, alpha=0.25, lw=0.6)
    fig.tight_layout()
    fig.savefig(out_dir / f"pca_pc{axis_a:02d}_pc{axis_b:02d}.png", dpi=160)
    plt.close(fig)


def _plot_pc_triplet_on_ax(
    ax,
    scores,
    labels,
    axis_a,
    axis_b,
    axis_c,
    rng,
):
    for name, score in zip(labels, scores):
        take = rng.choice(len(score), size=min(PLOT_PER_CLASS, len(score)), replace=False)
        ax.scatter(
            score[take, axis_a - 1],
            score[take, axis_b - 1],
            score[take, axis_c - 1],
            s=3,
            alpha=0.14,
            c=COLORS[name],
            linewidths=0,
            depthshade=True,
        )
    ax.set_title(f"PC{axis_a:02d} · PC{axis_b:02d} · PC{axis_c:02d}", fontsize=9)
    ax.view_init(elev=22, azim=-58)


def save_scatter_3d(
    scores,
    labels,
    axis_a,
    axis_b,
    axis_c,
    pc_axis,
    out_dir=None,
):
    out_dir = PCA_3D_TRIPLETS if out_dir is None else out_dir
    fig = plt.figure(figsize=(8.6, 7.2))
    ax = fig.add_subplot(111, projection="3d")
    rng = np.random.default_rng(SEED + axis_a * 100 + axis_b * 10 + axis_c)
    for name, score in zip(labels, scores):
        take = rng.choice(len(score), size=min(PLOT_PER_CLASS, len(score)), replace=False)
        ax.scatter(
            score[take, axis_a - 1],
            score[take, axis_b - 1],
            score[take, axis_c - 1],
            s=4,
            alpha=0.16,
            c=COLORS[name],
            label=name,
            depthshade=True,
        )
    ax.set_xlabel(pc_axis[axis_a - 1], fontsize=8, labelpad=8)
    ax.set_ylabel(pc_axis[axis_b - 1], fontsize=8, labelpad=8)
    ax.set_zlabel(pc_axis[axis_c - 1], fontsize=8, labelpad=8)
    ax.set_title(
        f"3D projection: PC{axis_a:02d} · PC{axis_b:02d} · PC{axis_c:02d}",
        fontsize=11,
        fontweight="semibold",
    )
    ax.view_init(elev=24, azim=-56)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(
        out_dir / f"pca_pc{axis_a:02d}_pc{axis_b:02d}_pc{axis_c:02d}.png",
        dpi=160,
    )
    plt.close(fig)


def save_pc_pairs_mosaic(
    scores,
    labels,
    pc_axis,
    pairs,
    out_name,
    suptitle,
    ncols,
    seed_offset=0,
    out_dir=None,
):
    if not pairs:
        return
    n = len(pairs)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    rng = np.random.default_rng(SEED + seed_offset)
    for ax, (a, b) in zip(axes_flat, pairs):
        _plot_pc_pair_on_ax(ax, scores, labels, a, b, rng)
        ax.set_xlabel(pc_axis[a - 1], fontsize=6)
        ax.set_ylabel(pc_axis[b - 1], fontsize=6)
    for ax in axes_flat[n:]:
        ax.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS[n], markersize=6, label=n)
        for n in labels
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(suptitle, y=1.04, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    target = PCA_2D_MOSAICS if out_dir is None else out_dir
    fig.savefig(target / out_name, dpi=160)
    plt.close(fig)


def save_pc_triplets_mosaic(
    scores,
    labels,
    pc_axis,
    triplets,
    out_name,
    suptitle,
    ncols,
    seed_offset=0,
):
    if not triplets:
        return
    n = len(triplets)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(4.2 * ncols, 3.8 * nrows))
    rng = np.random.default_rng(SEED + seed_offset)
    for idx, (a, b, c) in enumerate(triplets):
        ax = fig.add_subplot(nrows, ncols, idx + 1, projection="3d")
        _plot_pc_triplet_on_ax(ax, scores, labels, a, b, c, rng)
        ax.set_xlabel(f"PC{a:02d}", fontsize=7, labelpad=4)
        ax.set_ylabel(f"PC{b:02d}", fontsize=7, labelpad=4)
        ax.set_zlabel(f"PC{c:02d}", fontsize=7, labelpad=4)
        ax.tick_params(labelsize=6)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS[n], markersize=6, label=n)
        for n in labels
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(suptitle, y=1.02, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(PCA_3D_MOSAICS / out_name, dpi=160)
    plt.close(fig)


def save_pc_projections_extended(
    scores,
    labels,
    pc_axis,
    between_frac,
):
    save_pc_pairs_mosaic(
        scores,
        labels,
        pc_axis,
        [(1, j) for j in range(2, 11)],
        "pca_pc1_vs_pc02_pc10.png",
        "PC1 vs PC2–PC10",
        ncols=3,
        seed_offset=101,
    )
    n_pc = len(pc_axis)
    save_pc_pairs_mosaic(
        scores,
        labels,
        pc_axis,
        [(1, j) for j in range(11, n_pc + 1)],
        f"pca_pc1_vs_pc11_pc{n_pc:02d}.png",
        f"PC1 vs PC11–PC{n_pc:02d} (tail / constraint directions)",
        ncols=4,
        seed_offset=102,
    )
    pairs_6 = [(i, j) for i in range(1, 7) for j in range(i + 1, 7)]
    save_pc_pairs_mosaic(
        scores,
        labels,
        pc_axis,
        pairs_6,
        "pca_pc01_pc06_all_pairs.png",
        "All pairwise projections among PC1–PC6",
        ncols=5,
        seed_offset=103,
    )
    pairs_7_12 = [(i, j) for i in range(7, 13) for j in range(i + 1, 13)]
    save_pc_pairs_mosaic(
        scores,
        labels,
        pc_axis,
        pairs_7_12,
        "pca_pc07_pc12_all_pairs.png",
        "All pairwise projections among PC7–PC12",
        ncols=5,
        seed_offset=104,
    )
    if n_pc >= 18:
        pairs_13_18 = [(i, j) for i in range(13, 19) for j in range(i + 1, 19)]
        save_pc_pairs_mosaic(
            scores,
            labels,
            pc_axis,
            pairs_13_18,
            "pca_pc13_pc18_all_pairs.png",
            "All pairwise projections among PC13–PC18",
            ncols=5,
            seed_offset=105,
        )
    if n_pc > 18:
        pairs_tail = [(i, j) for i in range(19, n_pc + 1) for j in range(i + 1, n_pc + 1)]
        save_pc_pairs_mosaic(
            scores,
            labels,
            pc_axis,
            pairs_tail,
            f"pca_pc19_pc{n_pc:02d}_all_pairs.png",
            f"All pairwise projections among PC19–PC{n_pc:02d}",
            ncols=7,
            seed_offset=109,
        )

    top_pcs = (np.argsort(between_frac)[::-1][:6] + 1).tolist()
    pairs_disc = [(top_pcs[i], top_pcs[j]) for i in range(len(top_pcs)) for j in range(i + 1, len(top_pcs))]
    save_pc_pairs_mosaic(
        scores,
        labels,
        pc_axis,
        pairs_disc,
        "pca_discriminative_pc_pairs.png",
        "Pairwise projections among the six most class-separating PCs",
        ncols=4,
        seed_offset=106,
    )

    cross_pairs = [(1, pc) for pc in top_pcs if pc != 1]
    save_pc_pairs_mosaic(
        scores,
        labels,
        pc_axis,
        cross_pairs,
        "pca_pc1_vs_discriminative_pcs.png",
        "PC1 vs the six most class-separating PCs",
        ncols=3,
        seed_offset=107,
    )

    pairs_10 = [
        (i, j) for i in range(1, MAX_PC_INDIVIDUAL + 1) for j in range(i + 1, MAX_PC_INDIVIDUAL + 1)
    ]
    save_pc_pairs_mosaic(
        scores,
        labels,
        pc_axis,
        pairs_10,
        "pca_pc01_pc10_upper_triangle.png",
        "All pairwise projections among PC1–PC10 (45 panels)",
        ncols=9,
        seed_offset=108,
    )

    for axis_a, axis_b in pairs_10:
        save_scatter(scores, labels, axis_a, axis_b, pc_axis, out_dir=PCA_2D_PAIRS)


def save_pc_projections_3d(
    scores,
    labels,
    pc_axis,
    between_frac,
):
    triplets_leading = list(combinations(range(1, 5), 3))
    save_pc_triplets_mosaic(
        scores,
        labels,
        pc_axis,
        triplets_leading,
        "pca_pc01_pc04_all_triplets.png",
        "3D projections among PC1–PC4 (all four triplets)",
        ncols=2,
        seed_offset=201,
    )

    triplets_6 = list(combinations(range(1, 7), 3))
    save_pc_triplets_mosaic(
        scores,
        labels,
        pc_axis,
        triplets_6,
        "pca_pc01_pc06_all_triplets.png",
        "3D projections among PC1–PC6 (20 triplets)",
        ncols=5,
        seed_offset=202,
    )

    top_pcs = (np.argsort(between_frac)[::-1][:4] + 1).tolist()
    top_triplets = list(combinations(top_pcs, 3))
    save_pc_triplets_mosaic(
        scores,
        labels,
        pc_axis,
        top_triplets,
        "pca_discriminative_triplets.png",
        "3D projections among the four most class-separating PCs",
        ncols=2,
        seed_offset=203,
    )

    for axis_a, axis_b, axis_c in combinations(range(1, MAX_PC_3D + 1), 3):
        save_scatter_3d(scores, labels, axis_a, axis_b, axis_c, pc_axis, out_dir=PCA_3D_TRIPLETS)


def save_pc_grid(scores, labels, pc_axis):
    pairs = [(1, 2), (1, 3), (2, 3), (1, 4), (2, 4), (3, 4)]
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 9.2))
    rng = np.random.default_rng(SEED + 99)
    for ax, (a, b) in zip(axes.ravel(), pairs):
        _plot_pc_pair_on_ax(ax, scores, labels, a, b, rng)
        ax.set_xlabel(pc_axis[a - 1], fontsize=7)
        ax.set_ylabel(pc_axis[b - 1], fontsize=7)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS[n], markersize=7, label=n)
        for n in labels
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Leading principal-component projections", y=1.04, fontsize=13, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(PCA_2D_MOSAICS / "pca_pc_grid.png", dpi=160)
    plt.close(fig)


def save_means(score_means, labels, pc_ticks):
    n_show = len(pc_ticks)
    fig, ax = plt.subplots(figsize=(14.0, 5.0))
    xs = np.arange(1, n_show + 1)
    for name, mu in zip(labels, score_means):
        ax.plot(xs, mu[:n_show], marker="o", ms=4, lw=2, color=COLORS[name], label=name)
    ax.axhline(0, color="#333333", lw=0.6, alpha=0.6)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Class mean score")
    ax.set_xticks(xs)
    ax.set_xticklabels(pc_ticks, fontsize=6)
    ax.set_title("Class centroids on all principal components")
    ax.legend(frameon=False, ncol=2)
    ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_class_means.png", dpi=160)
    plt.close(fig)


def save_feature_means(feature_means, labels, feature_names):
    """Same centroid lines as ``save_means``, on the standardized input features."""
    fig, ax = plt.subplots(figsize=(14.0, 5.4))
    xs = np.arange(len(feature_names))
    for name, mu in zip(labels, feature_means):
        ax.plot(xs, mu, marker="o", ms=4, lw=2, color=COLORS[name], label=name)
    ax.axhline(0, color="#333333", lw=0.6, alpha=0.6)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Class mean (standardized)")
    ax.set_xticks(xs)
    ax.set_xticklabels(feature_names, rotation=55, ha="right", fontsize=8)
    ax.set_title("Class centroids on the original features")
    ax.legend(frameon=False, ncol=2)
    ax.grid(True, alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_class_means.png", dpi=160)
    plt.close(fig)


def save_biplot(scores, labels, components, feature_names, axis_a, axis_b, pc_axis):
    fig, ax = plt.subplots(figsize=(8.4, 6.8))
    rng = np.random.default_rng(SEED + 501)
    for name, score in zip(labels, scores):
        take = rng.choice(len(score), size=min(4_000, len(score)), replace=False)
        ax.scatter(
            score[take, axis_a - 1],
            score[take, axis_b - 1],
            s=6,
            alpha=0.12,
            c=COLORS[name],
            linewidths=0,
            rasterized=True,
        )
    load_a = components[axis_a - 1]
    load_b = components[axis_b - 1]
    scale = 3.2
    for j, name in enumerate(feature_names):
        ax.arrow(
            0,
            0,
            load_a[j] * scale,
            load_b[j] * scale,
            head_width=0.08,
            head_length=0.06,
            fc="#333333",
            ec="#333333",
            alpha=0.75,
            length_includes_head=True,
        )
        ax.text(
            load_a[j] * scale * 1.08,
            load_b[j] * scale * 1.08,
            name,
            fontsize=7,
            ha="center",
            va="center",
            color="#222222",
        )
    ax.axhline(0, color="#888888", lw=0.5)
    ax.axvline(0, color="#888888", lw=0.5)
    ax.set_xlabel(pc_axis[axis_a - 1])
    ax.set_ylabel(pc_axis[axis_b - 1])
    ax.set_title(f"Biplot: {pc_axis[axis_a - 1]} vs {pc_axis[axis_b - 1]}")
    fig.tight_layout()
    fig.savefig(PCA_2D_BIPLOTS / f"pca_biplot_pc{axis_a:02d}_pc{axis_b:02d}.png", dpi=160)
    plt.close(fig)


def save_correlation_heatmap(corr, feature_names):
    n = len(feature_names)
    fig, ax = plt.subplots(figsize=(max(10.5, 0.42 * n + 2.0), max(9.0, 0.38 * n + 2.0)))
    cmap = colormaps["RdBu_r"].copy()
    cmap.set_bad("#F0F0F0")
    masked = np.ma.array(corr, mask=False)
    im = ax.imshow(masked, cmap=cmap, vmin=-1, vmax=1, aspect="equal")
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(feature_names, rotation=55, ha="right", fontsize=8)
    ax.set_yticklabels(feature_names, fontsize=8)
    ax.set_title("Pooled Pearson correlation (standardized features, equal class counts)")
    for i in range(n):
        for j in range(n):
            if i >= j:
                continue
            val = corr[i, j]
            if abs(val) < 0.45:
                continue
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if abs(val) > 0.65 else "#222222",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Pearson r")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_correlation_heatmap.png", dpi=160)
    plt.close(fig)


def save_correlation_by_class(
    standardized, labels, feature_names
):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 12.0))
    cmap = colormaps["RdBu_r"]
    vmax = 1.0
    for ax, name, block in zip(axes.ravel(), labels, standardized):
        corr = np.corrcoef(block, rowvar=False)
        im = ax.imshow(corr, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="equal")
        ax.set_title(name, fontsize=11, color=COLORS[name], fontweight="semibold")
        ax.set_xticks(np.arange(len(feature_names)))
        ax.set_yticks(np.arange(len(feature_names)))
        short = [f.replace("dimuon ", "d.").replace("muon ", "μ ") for f in feature_names]
        ax.set_xticklabels(short, rotation=65, ha="right", fontsize=6)
        ax.set_yticklabels(short, fontsize=6)
    fig.subplots_adjust(right=0.88, top=0.92, hspace=0.35, wspace=0.25)
    cax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cax, label="Pearson r")
    fig.suptitle("Within-class feature correlation (standardized)", y=0.98, fontsize=13, fontweight="semibold")
    fig.savefig(OUT_DIR / "pca_correlation_by_class.png", dpi=160)
    plt.close(fig)


def _class_pair_separation(means, stds, labels):
    """Distance between class means, in units of sqrt(sd_a^2 + sd_b^2)."""
    dy = labels.index("Drell-Yan")
    rest = [i for i in range(len(labels)) if i != dy]
    pairs = [(dy, j) for j in rest]
    pairs += [(a, b) for n, a in enumerate(rest) for b in rest[n + 1 :]]
    short = {"Combinatorial": "Comb", "Drell-Yan": "DY"}
    pair_names = [
        f"{short.get(labels[a], labels[a])}–{short.get(labels[b], labels[b])}"
        for a, b in pairs
    ]
    dist = np.empty((len(pairs), means.shape[1]))
    for p, (a, b) in enumerate(pairs):
        denom = np.sqrt(stds[a] ** 2 + stds[b] ** 2)
        denom = np.where(denom < 1e-12, np.inf, denom)
        dist[p] = np.abs(means[a] - means[b]) / denom
    return pair_names, dist


def save_pc_selection(score_means, score_stds, labels, selected):
    """Show which components separate Drell-Yan and which separate the other classes."""
    means = np.asarray(score_means, dtype=np.float64)
    stds = np.asarray(score_stds, dtype=np.float64)
    labels = list(labels)
    selected = set(selected)
    pair_names, dist = _class_pair_separation(means, stds, labels)
    n_pairs, n_pc = dist.shape
    dy_rows = sum(1 for name in pair_names if name.startswith("DY"))
    dy_sep = dist[:dy_rows].max(axis=0)
    other_sep = dist[dy_rows:].max(axis=0)
    xs = np.arange(n_pc)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(15.6, 8.4),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0]},
    )
    im = axes[0].imshow(dist, cmap="YlOrRd", vmin=0, vmax=1.2, aspect="auto")
    axes[0].set_yticks(np.arange(n_pairs))
    axes[0].set_yticklabels(pair_names)
    axes[0].set_title(
        "Class separation on each principal component",
        fontsize=12,
        fontweight="semibold",
    )
    for pc in selected:
        axes[0].add_patch(
            Rectangle((pc - 1.5, -0.5), 1, n_pairs, fill=False, ec="#222222", lw=1.3)
        )
    for row in range(n_pairs):
        for col in range(n_pc):
            val = dist[row, col]
            if (col + 1) not in selected and val < 1.0:
                continue
            axes[0].text(
                col,
                row,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if val >= 0.75 else "#222222",
            )
    fig.colorbar(
        im,
        ax=axes[0],
        fraction=0.02,
        pad=0.01,
        label="Mean separation / sqrt(sd² + sd²)",
    )

    width = 0.38
    cap = 1.25
    edge = ["#222222" if (i + 1) in selected else "white" for i in xs]
    axes[1].bar(
        xs - width / 2,
        np.minimum(dy_sep, cap),
        width,
        color="#009E73",
        edgecolor=edge,
        linewidth=1.1,
        label="Strongest Drell-Yan separation",
    )
    axes[1].bar(
        xs + width / 2,
        np.minimum(other_sep, cap),
        width,
        color="#0072B2",
        edgecolor=edge,
        linewidth=1.1,
        label="Strongest pair among the other three classes",
    )
    for i, val in enumerate(other_sep):
        if val > cap:
            axes[1].text(i + width / 2, cap + 0.03, f"{val:.1f}", ha="center", va="bottom", fontsize=7)
    for i, val in enumerate(dy_sep):
        if val > cap:
            axes[1].text(i - width / 2, cap + 0.03, f"{val:.1f}", ha="center", va="bottom", fontsize=7)
    axes[1].set_ylabel("Separation")
    axes[1].set_xlabel("Principal component (outlined = classifier input)")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([f"PC{i + 1:02d}" for i in xs], fontsize=8)
    for tick, pc in zip(axes[1].get_xticklabels(), range(1, n_pc + 1)):
        if pc in selected:
            tick.set_fontweight("bold")
    axes[1].legend(frameon=False, ncol=2, loc="upper right")
    axes[1].set_ylim(0, 1.45)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_pc_selection_separation.png", dpi=160)
    plt.close(fig)

    pooled = np.sqrt(np.mean(stds**2, axis=0) + np.var(means, axis=0))
    pooled = np.where(pooled < 1e-12, np.inf, pooled)
    z_means = means / pooled
    panels = (
        (tuple(sorted(selected)), "Components passed to the classifier"),
        ((2, 4, 7), "Left out: large variance, classes overlap"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(12.4, 7.6), sharey=True)
    kept_cols = [pc - 1 for pc in sorted(selected)]
    ymax = float(np.max(np.abs(z_means[:, kept_cols]))) * 1.25
    for ax, (pcs, title) in zip(axes, panels):
        cols = [pc - 1 for pc in pcs]
        xpos = np.arange(len(pcs))
        width = 0.18
        for i, name in enumerate(labels):
            offset = (i - (len(labels) - 1) / 2) * width
            ax.bar(
                xpos + offset,
                z_means[i, cols],
                width,
                label=name,
                color=COLORS[name],
                edgecolor="white",
                linewidth=0.4,
            )
        ax.axhline(0, color="#888888", lw=0.6)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"PC{pc:02d}" for pc in pcs])
        ax.set_ylabel("Class mean (pooled std)")
        ax.set_title(title, fontsize=12, fontweight="semibold")
        ax.set_ylim(-ymax, ymax)
    axes[0].legend(frameon=False, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_pc_selection_means.png", dpi=160)
    plt.close(fig)


def save_between_fraction(
    between_frac,
    explained,
    feat_between_frac,
    feature_names,
    pc_ticks,
):
    fig, axes = plt.subplots(1, 2, figsize=(14.0, max(5.4, 0.28 * len(feature_names) + 1.6)))
    xs = np.arange(1, len(between_frac) + 1)
    axes[0].bar(xs, 100 * between_frac, color="#54A24B", alpha=0.85, edgecolor="white")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Between-class fraction of PC variance (%)")
    axes[0].set_title("Class separation along each PC")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(pc_ticks, fontsize=6)
    axes[0].set_ylim(0, min(105, 100 * between_frac.max() + 12))
    for i, frac in enumerate(between_frac):
        pct = 100 * frac
        label = f"{pct:.0f}%" if pct >= 10 else f"{pct:.1f}%"
        axes[0].text(i + 1, pct + 1.2, label, ha="center", va="bottom", fontsize=7)

    order = np.argsort(feat_between_frac)[::-1]
    names_ord = [feature_names[i] for i in order]
    vals = 100 * feat_between_frac[order]
    ypos = np.arange(len(names_ord))
    axes[1].barh(ypos, vals, color="#4C78A8", alpha=0.88, edgecolor="white")
    axes[1].set_yticks(ypos)
    axes[1].set_yticklabels(names_ord, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Between-class variance fraction (%)")
    axes[1].set_title("Raw-feature class separation")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_between_class_fraction.png", dpi=160)
    plt.close(fig)


def save_pc_component_catalog(pc_long):
    n = len(pc_long)
    fig, ax = plt.subplots(figsize=(12.0, 0.36 * n + 1.2))
    ax.axis("off")
    y = 0.98
    step = 0.92 / max(n, 1)
    ax.text(0.0, y, f"Principal component reference (all {n})", fontsize=14, fontweight="semibold", va="top")
    y -= step
    for line in pc_long:
        ax.text(0.02, y, line, fontsize=8.5, va="top", family="monospace")
        y -= step
    fig.savefig(OUT_DIR / "pca_component_labels.png", dpi=160)
    plt.close(fig)


def save_pc_distributions(scores, labels):
    """Overlaid class densities, one panel per principal component."""
    n_pc = scores[0].shape[1]
    n_cols = 3
    n_rows = int(np.ceil(n_pc / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14.5, 3.2 * n_rows))
    rng = np.random.default_rng(SEED + 778)
    axes_flat = axes.ravel()
    for j in range(n_pc):
        ax = axes_flat[j]
        for name, block in zip(labels, scores):
            col = block[:, j]
            take = rng.choice(len(col), size=min(HIST_SUBSAMPLE, len(col)), replace=False)
            ax.hist(
                col[take],
                bins=45,
                density=True,
                histtype="step",
                lw=1.4,
                alpha=0.9,
                color=COLORS[name],
                label=name if j == 0 else None,
            )
        ax.set_title(f"PC{j + 1}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.2, lw=0.5)
    for ax in axes_flat[n_pc:]:
        ax.axis("off")
    handles = [Line2D([0], [0], color=COLORS[n], lw=2, label=n) for n in labels]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(
        "Principal-component distributions by class (equal draw)",
        y=1.02,
        fontsize=13,
        fontweight="semibold",
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_pc_distributions.png", dpi=160)
    plt.close(fig)


def save_feature_overview(drawn, labels, feature_names):
    n_feat = len(feature_names)
    n_cols = 3
    n_rows = int(np.ceil(n_feat / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14.5, 3.2 * n_rows))
    rng = np.random.default_rng(SEED + 777)
    axes_flat = axes.ravel() if n_feat > 1 else [axes]
    for j, feat in enumerate(feature_names):
        ax = axes_flat[j]
        for name, block in zip(labels, drawn):
            col = block[:, j]
            take = rng.choice(len(col), size=min(HIST_SUBSAMPLE, len(col)), replace=False)
            sample = col[take]
            ax.hist(
                sample,
                bins=45,
                density=True,
                histtype="step",
                lw=1.4,
                alpha=0.9,
                color=COLORS[name],
                label=name if j == 0 else None,
            )
        ax.set_title(feat, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.2, lw=0.5)
    for ax in axes_flat[n_feat:]:
        ax.axis("off")
    handles = [
        Line2D([0], [0], color=COLORS[n], lw=2, label=n) for n in labels
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Feature distributions by class (equal draw)", y=1.02, fontsize=13, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_feature_distributions.png", dpi=160)
    plt.close(fig)


def save_within_class_scree(within_cum, labels):
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    xs = np.arange(1, len(next(iter(within_cum.values()))) + 1)
    for name in labels:
        ax.plot(xs, 100 * within_cum[name], lw=2, marker="o", ms=3, color=COLORS[name], label=name)
    ax.axhline(90, color="#555555", ls="--", lw=0.8, alpha=0.7)
    ax.axhline(95, color="#555555", ls=":", lw=0.8, alpha=0.7)
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative variance explained (%)")
    ax.set_title("Within-class PCA (each class normalized separately)")
    ax.set_xticks(xs)
    ax.set_ylim(0, 101)
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_within_class_scree.png", dpi=160)
    plt.close(fig)


def save_within_class_loadings(
    within_components,
    within_explained,
    within_k95,
    labels,
    feature_names,
):
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.0))
    image = None
    for ax, name in zip(axes.ravel(), labels):
        k = within_k95[name]
        loading = within_components[name][:k]
        image = ax.imshow(loading.T, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
        ax.set_yticks(np.arange(len(feature_names)))
        ax.set_yticklabels(feature_names, fontsize=7)
        ax.set_xticks(np.arange(k))
        ax.set_xticklabels(
            [f"PC{i + 1}\n{100 * within_explained[name][i]:.1f}%" for i in range(k)],
            fontsize=6,
        )
        ax.set_title(
            f"{name}: loadings through 95% ({k} PCs)",
            color=COLORS[name],
            fontsize=11,
        )
    fig.subplots_adjust(right=0.90, top=0.90, hspace=0.38, wspace=0.45)
    cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    fig.colorbar(image, cax=cax, label="Loading")
    fig.suptitle(
        "Within-class PCA loadings (each class normalized on its own events)",
        fontsize=13,
        fontweight="semibold",
    )
    fig.savefig(OUT_DIR / "pca_within_class_loadings.png", dpi=160)
    plt.close(fig)


def save_within_class_features(
    within_components,
    within_explained,
    labels,
    feature_names,
):
    """Stacked variance share on components that each explain at least 5%."""
    cmap = colormaps["tab10"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    for ax, name in zip(axes.ravel(), labels):
        explained = within_explained[name]
        k = max(np.sum(explained >= 0.05), 1)
        share = explained[:k, None] * within_components[name][:k] ** 2
        order = np.argsort(share.sum(axis=0))
        y = np.arange(len(order))
        left = np.zeros(len(order))
        for i in range(k):
            width = 100.0 * share[i, order]
            ax.barh(
                y,
                width,
                left=left,
                color=cmap(i),
                label=f"PC{i + 1} ({100 * explained[i]:.0f}%)",
            )
            left += width
        ax.set_yticks(y)
        ax.set_yticklabels([feature_names[j] for j in order], fontsize=7)
        ax.set_xlabel("% of class variance")
        ax.set_title(name, color=COLORS[name], fontsize=11)
        ax.legend(fontsize=6, frameon=False, loc="lower right")
        ax.grid(True, axis="x", alpha=0.25)
    fig.suptitle(
        "Features on within-class components that explain at least 5%",
        fontsize=13,
        fontweight="semibold",
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_within_class_features.png", dpi=160)
    plt.close(fig)


def write_within_class_report(
    within_components,
    within_explained,
    within_cum,
    within_k90,
    within_k95,
    labels,
    feature_names,
    n_per,
):
    lines = [
        "Within-class PCA",
        "=" * 72,
        "Each class is normalized on its own events (mean 0, std 1) before PCA.",
        "Components are fit separately, so PC1 of one class is not PC1 of another.",
        "A feature's variance share on a component is that component's variance times the squared loading.",
        f"Equal draw: {n_per:,} events per class",
        "",
    ]
    for name in labels:
        components = within_components[name]
        explained = within_explained[name]
        cumulative = within_cum[name]
        lines.append(name)
        lines.append("-" * len(name))
        lines.append(
            f"  Components for 90% / 95%: {within_k90[name]} / {within_k95[name]}"
        )
        for i in range(len(explained)):
            lines.append(
                "  " + pc_driver_line(components, explained, feature_names, i, cumulative)
            )
        lines.append("")
    path = STATS_DIR / "pca_within_class_report.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_feature_separation_heatmap(
    raw_means, feature_names, labels
):
    """Heatmap of class mean feature values (z-scored per feature across classes)."""
    z = (raw_means - raw_means.mean(axis=0)) / np.maximum(raw_means.std(axis=0), 1e-12)
    fig, ax = plt.subplots(figsize=(max(10.0, 0.42 * len(feature_names) + 2.0), 3.8))
    im = ax.imshow(z, cmap="RdBu_r", aspect="auto", vmin=-2.5, vmax=2.5)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xticks(np.arange(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=55, ha="right", fontsize=8)
    ax.set_title("Class mean features (z-score across classes)")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z[i, j]:+.1f}", ha="center", va="center", fontsize=6, color="#222222")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="z-score")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_class_feature_means.png", dpi=160)
    plt.close(fig)


def write_statistics_csv(
    stat_rows,
    corr,
    feature_names,
):
    path = STATS_DIR / "pca_feature_statistics.csv"
    fieldnames = list(stat_rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(stat_rows)

    corr_path = STATS_DIR / "pca_correlation_matrix.csv"
    with corr_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["feature"] + feature_names)
        for name, row in zip(feature_names, corr):
            writer.writerow([name] + [f"{v:.6f}" for v in row])


def write_pca_report(
    notes,
    feature_names,
    n_per,
    explained,
    cumulative,
    n90,
    n95,
    n99,
    between_frac,
    feat_between_frac,
    components,
    corr_std,
    labels,
    score_means,
    pc_long,
):
    path = STATS_DIR / "pca_analysis_report.txt"
    lines = []
    lines.append("PCA and feature-relationship analysis report")
    lines.append("=" * 72)
    lines.append(f"Equal draw: {n_per:,} events per class ({', '.join(labels)})")
    lines.append(
        "Pooled PCA uses columns normalized to mean 0 and std 1 on this equal draw."
    )
    lines.append("")
    lines.append("Column identities")
    for note in notes:
        lines.append(f"  - {note}")
    lines.append("")
    lines.append(f"Principal component labels (all {len(pc_long)})")
    for line in pc_long:
        lines.append(f"  {line}")
    lines.append("")
    lines.append("Variance explained")
    for i, (frac, cum) in enumerate(zip(explained, cumulative)):
        lines.append(
            f"  PC{i + 1:02d}: {100 * frac:6.2f}%  cumulative {100 * cum:6.2f}%  "
            f"between-class {100 * between_frac[i]:5.1f}%"
        )
    lines.append(f"  Components for 90% / 95% / 99%: {n90} / {n95} / {n99}")
    lines.append("")
    lines.append("Top features by between-class variance fraction")
    for j in np.argsort(feat_between_frac)[::-1]:
        lines.append(f"  {feature_names[j]:22s} {100 * feat_between_frac[j]:6.2f}%")
    lines.append("")
    lines.append("Strongest absolute correlations (pooled)")
    for a, b, r in top_correlations(corr_std, feature_names, n=20):
        lines.append(f"  {a:22s}  {b:22s}  r = {r:+.4f}")
    lines.append("")
    n_pc = len(explained)
    lines.append(f"Class centroids (all {n_pc} PCs)")
    header = "  " + " ".join(f"{'PC' + str(i):>8s}" for i in range(1, n_pc + 1))
    lines.append(header)
    for name, mu in zip(labels, score_means):
        cells = " ".join(f"{value:8.3f}" for value in mu[:n_pc])
        lines.append(f"  {name:15s} {cells}")
    lines.append("")
    lines.append("Loadings (|loading| >= 0.25 on every PC)")
    for i in range(n_pc):
        loading = components[i]
        top = np.argsort(np.abs(loading))[::-1]
        parts = [
            f"{feature_names[j]} ({loading[j]:+.3f})"
            for j in top
            if abs(loading[j]) >= 0.25
        ]
        lines.append(f"  {pc_long[i]}")
        if parts:
            lines.append("      " + ", ".join(parts[:8]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
