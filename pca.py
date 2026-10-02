"""PCA of the four tuned dimuon samples.

Uses only these arrays (compact MC and comb-target files are excluded):

  data/Jpsi_tuned_sep05_8d.npy
  data/tuned_comb_deep12_8d_energy_1m.npy
  data/tuned_dy_8d_energy_pyopt_full_1m.npy
  data/tuned_psip_multiclass_12feat_itr2_July31_2026_2M.npy

Each row is one dimuon and each file has 18 columns. Columns that satisfy an
exact kinematic identity are named from that identity. The rest keep their
column index.

Classes are given equal weight: each sample is drawn down to the smallest
file. Features are standardized on the pooled draw, then PCA is the
eigen-decomposition of that covariance.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATASETS = (
    ("J/psi", Path("data/Jpsi_tuned_sep05_8d.npy")),
    ("Combinatorial", Path("data/tuned_comb_deep12_8d_energy_1m.npy")),
    ("Drell-Yan", Path("data/tuned_dy_8d_energy_pyopt_full_1m.npy")),
    ("psi'", Path("data/tuned_psip_multiclass_12feat_itr2_July31_2026_2M.npy")),
)

SEED = 42
PLOT_PER_CLASS = 8_000
OUT_DIR = Path("figures")
COLORS = {
    "J/psi": "#0072B2",
    "Combinatorial": "#E69F00",
    "Drell-Yan": "#009E73",
    "psi'": "#CC79A7",
}


def median_rel(pred, true):
    scale = np.maximum(np.abs(true), 1e-12)
    return float(np.median(np.abs(pred - true) / scale))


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
    if len(sum_hits) != 1:
        raise RuntimeError(f"Expected one exact sum identity, found {sum_hits}")
    i_a, i_b, i_e = sum_hits[0]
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


def main():
    rng = np.random.default_rng(SEED)
    labels = [name for name, _ in DATASETS]
    raw = [np.load(path) for _, path in DATASETS]
    for (name, path), sample in zip(DATASETS, raw):
        if sample.ndim != 2 or sample.shape[1] != 18:
            raise RuntimeError(f"{path} has shape {sample.shape}, expected (*, 18)")
        if not np.isfinite(sample).all():
            raise RuntimeError(f"{path} contains non-finite values")
        print(f"{name:15s} {path.name:55s} {sample.shape}")

    feature_names, notes = identify_columns(raw)
    print("\nColumn identities")
    for note in notes:
        print(f"  {note}")
    print("Features:", ", ".join(feature_names))

    drawn, n_per = equal_draw(raw, rng)
    pooled = np.vstack(drawn)
    center = pooled.mean(axis=0)
    scale = pooled.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    standardized = [(block - center) / scale for block in drawn]
    z = np.vstack(standardized)

    cov = (z.T @ z) / (z.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    components = eigenvectors[:, order].T  # rows are PCs
    explained = eigenvalues / eigenvalues.sum()
    cumulative = np.cumsum(explained)

    scores = [block @ components.T for block in standardized]
    score_means, score_vars = class_mean_var(scores)
    # Fraction of each PC's variance that sits between class means.
    between = score_means.var(axis=0)
    total = np.stack(scores).reshape(-1, scores[0].shape[1]).var(axis=0)
    between_frac = between / np.maximum(total, 1e-30)

    raw_means = np.stack([block.mean(axis=0) for block in drawn])
    raw_stds = np.stack([block.std(axis=0) for block in drawn])

    i_e = feature_names.index("dimuon E")
    i_a = feature_names.index("muon E a")
    i_b = feature_names.index("muon E b")
    constraint = np.zeros(len(feature_names))
    constraint[i_e] = 1.0
    constraint[i_a] = -1.0
    constraint[i_b] = -1.0
    constraint /= np.linalg.norm(constraint)
    constraint_align = np.abs(components @ constraint)

    print(f"\nEqual draw: {n_per:,} events per sample ({len(labels)} samples)")
    print("\nVariance explained")
    for i, (frac, cum) in enumerate(zip(explained, cumulative)):
        mark = ""
        if constraint_align[i] > 0.9:
            mark = "  (exact null: dimuon E = muon E a + muon E b)"
        elif frac < 1e-6:
            mark = "  (near-null: dimuon E and pz are almost collinear)"
        print(f"  PC{i + 1:02d}  {100 * frac:6.2f}%   cumulative {100 * cum:6.2f}%{mark}")

    n90 = int(np.searchsorted(cumulative, 0.90) + 1)
    n95 = int(np.searchsorted(cumulative, 0.95) + 1)
    n99 = int(np.searchsorted(cumulative, 0.99) + 1)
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

    print("\nSample means on the first six components (standardized units)")
    header = "  " + " ".join(f"{'PC' + str(i):>8s}" for i in range(1, 7))
    print(header)
    for name, mu in zip(labels, score_means):
        cells = " ".join(f"{value:8.2f}" for value in mu[:6])
        print(f"  {name:15s} {cells}")

    # Within-sample PCA, each sample standardized on its own draw.
    print("\nWithin-sample cumulative variance (own standardization)")
    within_cum = {}
    for name, block in zip(labels, standardized):
        # Re-standardize inside the class so this is the class's own shape.
        local = block - block.mean(axis=0)
        local_scale = local.std(axis=0)
        local_scale = np.where(local_scale == 0, 1.0, local_scale)
        local = local / local_scale
        local_cov = (local.T @ local) / (len(local) - 1)
        local_ev = np.sort(np.linalg.eigvalsh(local_cov))[::-1]
        local_frac = local_ev / local_ev.sum()
        local_cum = np.cumsum(local_frac)
        within_cum[name] = local_cum
        k90 = int(np.searchsorted(local_cum, 0.90) + 1)
        k95 = int(np.searchsorted(local_cum, 0.95) + 1)
        print(
            f"  {name:15s}  PC1 {100 * local_frac[0]:5.1f}%  "
            f"90% in {k90:2d}  95% in {k95:2d}"
        )

    OUT_DIR.mkdir(exist_ok=True)
    save_scree(explained, cumulative, n95)
    save_loadings(components, feature_names, n95)
    save_scatter(scores, labels, 1, 2)
    save_scatter(scores, labels, 1, 3)
    save_means(score_means, labels)

    summary = {
        "n_per_class": int(n_per),
        "feature_names": feature_names,
        "notes": notes,
        "explained": explained.tolist(),
        "cumulative": cumulative.tolist(),
        "components": components.tolist(),
        "between_frac": between_frac.tolist(),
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
    }
    np.save(OUT_DIR / "pca_summary.npy", summary, allow_pickle=True)
    print(f"\nWrote figures to {OUT_DIR.resolve()}")


def save_scree(explained, cumulative, n_mark):
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    xs = np.arange(1, len(explained) + 1)
    ax.bar(xs, 100 * explained, color="#4C78A8", label="Fraction of variance")
    ax.plot(xs, 100 * cumulative, color="#F58518", marker="o", ms=4, label="Cumulative")
    ax.axhline(90, color="#333333", lw=0.6, ls="--")
    ax.axhline(95, color="#333333", lw=0.6, ls=":")
    ax.axvline(n_mark, color="#54A24B", lw=0.8, ls="--")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_xticks(xs)
    ax.set_ylim(0, 105)
    ax.set_title("Pooled PCA of J/ψ, combinatorial, Drell–Yan, and ψ′")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_scree.png", dpi=150)
    plt.close(fig)


def save_loadings(components, feature_names, n_keep):
    loading = components[:n_keep]
    fig_w = 1.3 + 0.72 * n_keep
    fig_h = 0.42 * len(feature_names) + 1.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(loading.T, cmap="coolwarm", vmin=-0.7, vmax=0.7, aspect="auto")
    ax.set_xticks(np.arange(n_keep))
    ax.set_xticklabels([f"PC{i}" for i in range(1, n_keep + 1)])
    ax.set_yticks(np.arange(len(feature_names)))
    ax.set_yticklabels(feature_names)
    ax.set_title("Loadings on standardized features")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04, label="Loading")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_loadings.png", dpi=150)
    plt.close(fig)


def save_scatter(scores, labels, axis_a, axis_b):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    rng = np.random.default_rng(SEED + axis_a * 10 + axis_b)
    for name, score in zip(labels, scores):
        take = rng.choice(len(score), size=PLOT_PER_CLASS, replace=False)
        ax.scatter(
            score[take, axis_a - 1],
            score[take, axis_b - 1],
            s=4,
            alpha=0.15,
            linewidths=0,
            c=COLORS[name],
            label=name,
            rasterized=True,
        )
    ax.set_xlabel(f"PC{axis_a} (standardized units)")
    ax.set_ylabel(f"PC{axis_b} (standardized units)")
    ax.set_title(f"PC{axis_a} vs PC{axis_b}, equal counts per sample")
    ax.legend(frameon=False, markerscale=3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"pca_pc{axis_a}_pc{axis_b}.png", dpi=150)
    plt.close(fig)


def save_means(score_means, labels):
    n_show = 6
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = np.arange(1, n_show + 1)
    for name, mu in zip(labels, score_means):
        ax.plot(xs, mu[:n_show], marker="o", color=COLORS[name], label=name)
    ax.axhline(0, color="#333333", lw=0.6)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Sample mean (standardized units)")
    ax.set_xticks(xs)
    ax.set_title("Where each sample sits on the leading components")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_class_means.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
