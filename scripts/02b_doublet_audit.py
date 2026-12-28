"""Run Scrublet on raw counts, store scores in adata.obs (no cells dropped), and plot."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scanpy.io import read_h5ad
from scipy import sparse

RANDOM_SEED = 42
FIGURE_DPI = 200
# 10x Chromium guideline: ~0.8% multiplet rate per 1,000 recovered cells (~2.2% at 2,700 cells).
EXPECTED_DOUBLET_RATE = 0.022
MANUAL_SCORE_THRESHOLD = 0.25

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_SCRUBLET_DIR = PROJECT_ROOT / "results" / "scrublet_plots"
RAW_H5AD_PATH = DATA_DIR / "pbmc3k_raw.h5ad"
QC_H5AD_PATH = DATA_DIR / "pbmc3k_qc.h5ad"
NORM_H5AD_PATH = DATA_DIR / "pbmc3k_norm_hvg.h5ad"
AUDIT_PLOT_PATH = RESULTS_SCRUBLET_DIR / "doublet_audit.png"
HIST_PLOT_PATH = RESULTS_SCRUBLET_DIR / "doublet_histogram.png"

LINEAGE_MARKERS: Dict[str, List[str]] = {
    "T_cell": ["CD3D", "CD3E", "IL7R"],
    "Mono_Mac": ["CD14", "LYZ", "FCGR3A", "FCGR1A"],
    "B_cell": ["MS4A1", "CD79A"],
    "Plasma": ["MZB1", "IGHG1", "SDC1", "XBP1"],
    "NK": ["NKG7", "GNLY"],
    "Platelet": ["PPBP", "PF4"],
    "DC": ["FCER1A", "CST3"],
}


def compute_sha256(file_path: Path) -> str:
    """Return SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_hashes(paths: Tuple[Path, ...]) -> Dict[Path, str]:
    """Record SHA-256 checksums for read-only input files."""
    hashes: Dict[Path, str] = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")
        hashes[path] = compute_sha256(path)
        print(f"[INFO] Read-only input: {path.name} | SHA-256: {hashes[path]}")
    return hashes


def verify_hashes(expected: Dict[Path, str]) -> None:
    """Assert every read-only input file kept its exact SHA-256 digest."""
    for path, digest in expected.items():
        if compute_sha256(path) != digest:
            raise RuntimeError(f"Read-only input file mutated: {path}")
    print("[INFO] Verified read-only input files unchanged (SHA-256 match).")


def matrix_fingerprint(mat: sparse.spmatrix) -> Tuple[Tuple[int, int], int, float, float]:
    """Return lightweight (shape, nnz, sum, max) signature for sparse equality checks."""
    csr = mat.tocsr()
    return (csr.shape, int(csr.nnz), float(csr.data.sum()), float(csr.data.max()))


def run_scrublet_on_counts(counts_matrix: sparse.spmatrix, obs_names: pd.Index,
                           var_names: pd.Index, label: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """Run Scrublet on a disposable raw-count AnnData copy (never touches .X)."""
    work = ad.AnnData(
        X=counts_matrix.tocsr().astype(np.float32, copy=True),
        obs=pd.DataFrame(index=obs_names.copy()),
        var=pd.DataFrame(index=var_names.copy()),
    )
    sc.pp.filter_genes(work, min_cells=3)
    print(f"\n[INFO] Running Scrublet ({label}): {work.n_obs:,} cells x {work.n_vars:,} genes "
          f"(rate={EXPECTED_DOUBLET_RATE:.3f}, threshold={MANUAL_SCORE_THRESHOLD:.2f})")
    sc.pp.scrublet(
        work,
        expected_doublet_rate=EXPECTED_DOUBLET_RATE,
        threshold=MANUAL_SCORE_THRESHOLD,
        rng=RANDOM_SEED,
        verbose=False,
    )
    scores_sim = np.asarray(work.uns["scrublet"]["doublet_scores_sim"], dtype=float)
    out = work.obs[["doublet_score", "predicted_doublet"]].copy()
    out["doublet_score"] = out["doublet_score"].astype(np.float64)
    out["predicted_doublet"] = out["predicted_doublet"].astype(bool)

    if not np.isfinite(out["doublet_score"].to_numpy()).all():
        raise ValueError(f"Non-finite doublet_score detected in {label}.")

    q_cutoff = float(np.quantile(out["doublet_score"], 1.0 - EXPECTED_DOUBLET_RATE))
    print(f"  doublet_score: min={out['doublet_score'].min():.4f} | "
          f"median={out['doublet_score'].median():.4f} | "
          f"p95={out['doublet_score'].quantile(0.95):.4f} | "
          f"max={out['doublet_score'].max():.4f}")
    print(f"  predicted_doublet (threshold={MANUAL_SCORE_THRESHOLD:.2f}): "
          f"{int(out['predicted_doublet'].sum()):,} / {len(out):,} "
          f"({100.0 * out['predicted_doublet'].mean():.2f}%)")
    print(f"  Top {100.0 * EXPECTED_DOUBLET_RATE:.1f}% score cutoff (empirical): {q_cutoff:.4f}")
    return out, scores_sim


def save_qc_histogram(scores_obs: np.ndarray, scores_sim: np.ndarray, output_path: Path) -> None:
    """Save 2-panel histogram (linear + log-y) of stored QC doublet scores vs. simulated."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    n_flagged = int((scores_obs >= MANUAL_SCORE_THRESHOLD).sum())

    for ax, ylog, subtitle in ((axes[0], False, "Linear Density"), (axes[1], True, "Log-Scaled Counts (Tail View)")):
        if ylog:
            ax.hist(scores_sim, bins=40, alpha=0.55, color="#f58518", label=f"Simulated (n={len(scores_sim):,})")
            ax.hist(scores_obs, bins=40, alpha=0.70, color="#4c78a8", label=f"Observed QC (n={len(scores_obs):,})")
            ax.set_yscale("log")
            ax.set_ylabel("Cells (log scale)")
        else:
            ax.hist(scores_sim, bins=40, density=True, alpha=0.55, color="#f58518",
                    label=f"Simulated (n={len(scores_sim):,})")
            ax.hist(scores_obs, bins=40, density=True, alpha=0.70, color="#4c78a8",
                    label=f"Observed QC (n={len(scores_obs):,})")
            ax.set_ylabel("Density")
        ax.axvline(MANUAL_SCORE_THRESHOLD, color="#d62728", linestyle="--", linewidth=1.4,
                   label=f"Threshold={MANUAL_SCORE_THRESHOLD:.2f} (n={n_flagged})")
        ax.set(title=subtitle, xlabel="Scrublet doublet_score")
        ax.legend(fontsize=8)

    fig.suptitle(f"PBMC 3k Stored Scrublet Scores (n={len(scores_obs):,} QC Cells, None Dropped)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved doublet histogram: {output_path}")


def save_audit_plot(obs_df: pd.DataFrame, scores_sim: np.ndarray,
                    removed_idx: pd.Index, output_path: Path) -> None:
    """Save 2-panel raw audit plot highlighting the 5 Step 1 dropped cells."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    obs_scores = obs_df["doublet_score"].to_numpy()
    axes[0].hist(scores_sim, bins=50, density=True, alpha=0.55, color="#f58518",
                 label=f"Simulated doublets (n={len(scores_sim):,})")
    axes[0].hist(obs_scores, bins=50, density=True, alpha=0.65, color="#4c78a8",
                 label=f"Observed cells (n={len(obs_scores):,})")
    axes[0].axvline(MANUAL_SCORE_THRESHOLD, color="#d62728", linestyle="--", linewidth=1.4,
                    label=f"Threshold = {MANUAL_SCORE_THRESHOLD:.2f}")
    for i, bc in enumerate(removed_idx):
        axes[0].axvline(float(obs_df.loc[bc, "doublet_score"]), color="#2ca02c", linestyle=":",
                        linewidth=1.3, label="5 cells >2,500 genes" if i == 0 else None)
    axes[0].set(title="Scrublet Score Distribution (Raw 2,700 Cells)",
                xlabel="Scrublet Doublet Score", ylabel="Density")
    axes[0].legend(fontsize=8)

    pts = axes[1].scatter(obs_df["total_counts"], obs_df["n_genes_by_counts"],
                          c=obs_df["doublet_score"], cmap="viridis", s=14, alpha=0.75, vmin=0.0, vmax=0.45)
    plt.colorbar(pts, ax=axes[1], label="Scrublet Doublet Score")
    rem = obs_df.loc[removed_idx]
    axes[1].scatter(rem["total_counts"], rem["n_genes_by_counts"], facecolors="none",
                    edgecolors="#d62728", linewidths=1.8, s=90, label="5 cells removed (>2,500 genes)")
    axes[1].axhline(2500, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[1].set(title="Total UMIs vs. Detected Genes (Colored by Scrublet Score)",
                xlabel="Total UMI Counts", ylabel="Detected Genes")
    axes[1].legend(loc="lower right", fontsize=8, frameon=True)

    fig.suptitle("PBMC 3k Read-Only Doublet Audit (Raw 2,700 Cells)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved raw doublet audit plot: {output_path}")


def main() -> None:
    RESULTS_SCRUBLET_DIR.mkdir(parents=True, exist_ok=True)
    ro_hashes = snapshot_hashes((RAW_H5AD_PATH, QC_H5AD_PATH))

    # 1. Load normalized working object and fingerprint .X and layers['counts'].
    adata = read_h5ad(NORM_H5AD_PATH)
    shape_before = adata.shape
    x_fp_before = matrix_fingerprint(adata.X)
    counts_fp_before = matrix_fingerprint(adata.layers["counts"])
    hvgs_before = int(adata.var["highly_variable"].sum())

    # 2. Run Scrublet on raw layers['counts'] (disposable copy) and store only obs columns.
    qc_scores, qc_sim = run_scrublet_on_counts(
        adata.layers["counts"], adata.obs_names, adata.var_names, "adata.layers['counts'] (2,638 cells)"
    )
    adata.obs["doublet_score"] = qc_scores.loc[adata.obs_names, "doublet_score"].to_numpy()
    adata.obs["predicted_doublet"] = qc_scores.loc[adata.obs_names, "predicted_doublet"].to_numpy()
    adata.uns["scrublet_summary"] = {
        "source_matrix": "adata.layers['counts']",
        "expected_doublet_rate": EXPECTED_DOUBLET_RATE,
        "threshold": MANUAL_SCORE_THRESHOLD,
        "n_predicted_doublets": int(adata.obs["predicted_doublet"].sum()),
        "cells_removed": 0,
        "random_seed": RANDOM_SEED,
    }

    # Verify nothing else inside adata changed before writing.
    if adata.shape != shape_before:
        raise RuntimeError(f"Shape changed unexpectedly: {shape_before} -> {adata.shape}")
    if matrix_fingerprint(adata.X) != x_fp_before:
        raise RuntimeError("adata.X was mutated unexpectedly!")
    if matrix_fingerprint(adata.layers["counts"]) != counts_fp_before:
        raise RuntimeError("adata.layers['counts'] was mutated unexpectedly!")

    adata.write_h5ad(NORM_H5AD_PATH, compression="gzip")
    reloaded = read_h5ad(NORM_H5AD_PATH)
    assert reloaded.shape == shape_before
    assert matrix_fingerprint(reloaded.X) == x_fp_before
    assert matrix_fingerprint(reloaded.layers["counts"]) == counts_fp_before
    assert int(reloaded.var["highly_variable"].sum()) == hvgs_before
    assert {"doublet_score", "predicted_doublet"}.issubset(reloaded.obs.columns)
    assert np.isfinite(reloaded.obs["doublet_score"].to_numpy()).all()
    print(f"\n[INFO] Updated & reloaded {NORM_H5AD_PATH} "
          f"({NORM_H5AD_PATH.stat().st_size / (1024**2):.2f} MB, shape={reloaded.shape}, "
          f"0 cells removed)")
    print(f"[INFO] Verified .X unchanged: {x_fp_before}")
    print(f"[INFO] Verified layers['counts'] unchanged: {counts_fp_before}")
    print(f"[INFO] Verified obs['doublet_score'] dtype={reloaded.obs['doublet_score'].dtype}, "
          f"obs['predicted_doublet'] dtype={reloaded.obs['predicted_doublet'].dtype} "
          f"(True={int(reloaded.obs['predicted_doublet'].sum())}, "
          f"False={int((~reloaded.obs['predicted_doublet']).sum())})")

    # 3. Also refresh raw 2,700-cell audit plot (strictly read-only on raw).
    adata_raw = read_h5ad(RAW_H5AD_PATH)
    sc.pp.calculate_qc_metrics(adata_raw, percent_top=None, log1p=False, out=False)
    raw_scores, raw_sim = run_scrublet_on_counts(
        adata_raw.X, adata_raw.obs_names, adata_raw.var_names, "raw pbmc3k_raw.h5ad (2,700 cells)"
    )
    obs_raw = adata_raw.obs[["total_counts", "n_genes_by_counts"]].join(raw_scores)
    removed_idx = obs_raw.index[obs_raw["n_genes_by_counts"] > 2500]

    save_qc_histogram(reloaded.obs["doublet_score"].to_numpy(), qc_sim, HIST_PLOT_PATH)
    save_audit_plot(obs_raw, raw_sim, removed_idx, AUDIT_PLOT_PATH)
    verify_hashes(ro_hashes)
    print("\n[DONE] Stored Scrublet obs columns (no cells dropped) and generated histograms.")


if __name__ == "__main__":
    main()
