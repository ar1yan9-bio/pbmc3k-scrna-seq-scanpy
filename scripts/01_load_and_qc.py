"""Step 1: Load, inspect, and QC the 10x PBMC 3k dataset."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, Optional, Tuple

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
from scanpy.io import read_h5ad
from scipy import sparse

RANDOM_SEED = 42
FIGURE_DPI = 200
QUANTILES = [0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.98, 0.99, 1.0]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"
RAW_H5AD_PATH = DATA_DIR / "pbmc3k_raw.h5ad"
QC_H5AD_PATH = DATA_DIR / "pbmc3k_qc.h5ad"


def configure_paths_and_scanpy(results_dir: Path) -> None:
    """Set Scanpy folders inside data/ and results/ and fix RNG seed."""
    for folder in (DATA_DIR, CACHE_DIR, results_dir):
        folder.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_SEED)
    sc.settings.datasetdir = DATA_DIR
    sc.settings.cachedir = CACHE_DIR
    sc.settings.figdir = results_dir
    sc.settings.verbosity = 1
    sc.set_figure_params(dpi=FIGURE_DPI, facecolor="white", frameon=True)


def compute_sha256(file_path: Path) -> str:
    """Return SHA-256 digest of a file using chunked reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_pbmc3k() -> Tuple[ad.AnnData, str]:
    """Load untouched 10x PBMC 3k into memory and record its SHA-256 hash."""
    print(f"[INFO] Loading 10x PBMC 3k -> {RAW_H5AD_PATH}")
    adata = sc.datasets.pbmc3k()
    if not RAW_H5AD_PATH.exists():
        raise FileNotFoundError(f"Expected raw dataset at {RAW_H5AD_PATH}.")
    raw_sha256 = compute_sha256(RAW_H5AD_PATH)
    size_mb = RAW_H5AD_PATH.stat().st_size / (1024**2)
    print(f"[INFO] Raw file: {size_mb:.2f} MB | SHA-256: {raw_sha256}")
    return adata, raw_sha256


def verify_matrix_integrity(adata: ad.AnnData, label: str) -> None:
    """Check sparsity, RAM footprint, uniqueness, integer counts, and NaN/Inf."""
    print(f"\n=== Matrix Integrity Check ({label}) ===")
    n_obs, n_vars = adata.shape
    is_sparse = sparse.issparse(adata.X)
    if is_sparse and not isinstance(adata.X, sparse.csr_matrix):
        adata.X = adata.X.tocsr()
        print("[INFO] Converted sparse matrix to CSR format.")

    total = n_obs * n_vars
    nnz = int(adata.X.nnz) if sparse.issparse(adata.X) else int(np.count_nonzero(adata.X))
    sparsity_pct = 100.0 * (1.0 - nnz / total) if total > 0 else 0.0
    if sparse.issparse(adata.X):
        ram_mb = (adata.X.data.nbytes + adata.X.indices.nbytes + adata.X.indptr.nbytes) / (1024**2)
    else:
        ram_mb = np.asarray(adata.X).nbytes / (1024**2)

    values = adata.X.data if sparse.issparse(adata.X) else np.ravel(adata.X)
    n_nan, n_inf, n_neg = int(np.isnan(values).sum()), int(np.isinf(values).sum()), int((values < 0).sum())
    print(f"Shape: {n_obs:,} cells x {n_vars:,} genes | {type(adata.X).__name__} ({adata.X.dtype})")
    print(f"Non-zeros: {nnz:,} / {total:,} (sparsity: {sparsity_pct:.2f}%) | .X RAM: {ram_mb:.2f} MB")
    print(f"NaN: {n_nan} | Inf: {n_inf} | Negative: {n_neg}")
    if n_nan or n_inf or n_neg:
        raise ValueError(f"Invalid values in {label}: NaN={n_nan}, Inf={n_inf}, neg={n_neg}")

    is_int = bool(np.allclose(values, np.round(values)))
    print(f"Range: [{values.min():.2f}, {values.max():.2f}] | integer_like_counts={is_int}")
    obs_ok, var_ok = bool(adata.obs_names.is_unique), bool(adata.var_names.is_unique)
    print(f"Unique obs_names: {obs_ok} | Unique var_names: {var_ok}")
    if not (obs_ok and var_ok):
        raise ValueError("Duplicate barcodes or gene symbols detected.")


def annotate_gene_groups(adata: ad.AnnData) -> None:
    """Flag mitochondrial, ribosomal, and canonical hemoglobin genes."""
    names = adata.var_names.astype(str)
    adata.var["mt"] = np.asarray(names.str.startswith("MT-"), dtype=bool)
    adata.var["ribo"] = np.asarray(names.str.startswith(("RPS", "RPL")), dtype=bool)
    # Canonical human hemoglobin subunits (excludes HBEGF, HBS1L, HBCBP, HBP*).
    hb_pattern = r"^HB(?:A\d*|B|D|E1|G\d*|M|Q1|Z)$"
    adata.var["hb"] = np.asarray(names.str.contains(hb_pattern, regex=True), dtype=bool)

    print("\n=== Flagged Gene Groups ===")
    print(f"MT-: {int(adata.var['mt'].sum())} -> {list(adata.var_names[adata.var['mt']])}")
    ribo = adata.var_names[adata.var["ribo"]]
    print(f"RPS/RPL: {len(ribo)} (first 10: {list(ribo[:10])})")
    print(f"HB subunits: {int(adata.var['hb'].sum())} -> {list(adata.var_names[adata.var['hb']])}")


def compute_qc_metrics(adata: ad.AnnData) -> None:
    """Compute per-cell/per-gene QC metrics and assert all values are finite."""
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], percent_top=None, log1p=True, out=False)
    for col in ("n_genes_by_counts", "total_counts", "pct_counts_mt", "pct_counts_ribo", "pct_counts_hb"):
        if not np.isfinite(adata.obs[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite values in adata.obs['{col}'].")
    for col in ("n_cells_by_counts", "total_counts", "mean_counts", "pct_dropout_by_counts"):
        if not np.isfinite(adata.var[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite values in adata.var['{col}'].")
    print("[INFO] Calculated QC metrics; all obs/var QC columns are finite.")


def print_qc_summary(adata: ad.AnnData, label: str) -> None:
    """Print quantile tables for cell-level and gene-level QC metrics."""
    obs_cols = ["total_counts", "n_genes_by_counts", "pct_counts_mt", "pct_counts_ribo", "pct_counts_hb"]
    var_cols = ["n_cells_by_counts", "total_counts", "pct_dropout_by_counts"]
    labels = [f"p{int(q * 100)}" for q in QUANTILES]

    print(f"\n=== Cell-Level QC Summary ({label}) ===")
    obs_q = adata.obs[obs_cols].quantile(QUANTILES).T
    obs_q.columns = labels
    print(obs_q.round(3).to_string())

    print(f"\n=== Gene-Level QC Summary ({label}) ===")
    var_q = adata.var[var_cols].quantile(QUANTILES).T
    var_q.columns = labels
    print(var_q.round(3).to_string())
    print(f"\nGenes expressed in 0 cells: {int((adata.var['n_cells_by_counts'] == 0).sum()):,} / {adata.n_vars:,}")


def preview_filter_impact(
    adata: ad.AnnData,
    min_genes: int,
    max_genes: int,
    max_pct_mt: float,
    min_cells: int,
    max_counts: Optional[int],
    max_pct_hb: Optional[float],
) -> None:
    """Preview dry-run cell and gene retention without modifying adata."""
    print("\n=== Dry-Run Threshold Preview (NO data removed) ===")
    checks = [
        (f"min_genes >= {min_genes}", adata.obs["n_genes_by_counts"] >= min_genes),
        (f"max_genes <= {max_genes}", adata.obs["n_genes_by_counts"] <= max_genes),
        (f"max_pct_mt < {max_pct_mt}%", adata.obs["pct_counts_mt"] < max_pct_mt),
    ]
    if max_counts is not None:
        checks.append((f"max_counts <= {max_counts}", adata.obs["total_counts"] <= max_counts))
    if max_pct_hb is not None:
        checks.append((f"max_pct_hb < {max_pct_hb}%", adata.obs["pct_counts_hb"] < max_pct_hb))

    combined = np.ones(adata.n_obs, dtype=bool)
    for name, series in checks:
        mask = np.asarray(series, dtype=bool)
        print(f"Cells failing {name}: {(~mask).sum():,}")
        combined &= mask

    kept_cells = int(combined.sum())
    print(f"Combined cells: {kept_cells:,} / {adata.n_obs:,} ({100.0 * kept_cells / adata.n_obs:.2f}% kept)")
    kept_genes = int((np.asarray((adata.X[combined, :] > 0).sum(axis=0)).ravel() >= min_cells).sum())
    print(
        f"Combined genes (min_cells >= {min_cells} after cell filter): "
        f"{kept_genes:,} / {adata.n_vars:,} ({100.0 * kept_genes / adata.n_vars:.2f}% kept)"
    )


def save_violin_grid(
    adata: ad.AnnData,
    output_path: Path,
    title: str,
    threshold_lines: Optional[Dict[str, list[Tuple[float, str]]]] = None,
) -> None:
    """Save a 5-panel QC violin figure with optional reference lines."""
    metrics = [
        ("n_genes_by_counts", "Detected Genes / Cell"),
        ("total_counts", "Total UMI Counts / Cell"),
        ("pct_counts_mt", "Mitochondrial % (MT-)"),
        ("pct_counts_ribo", "Ribosomal % (RPS/RPL)"),
        ("pct_counts_hb", "Hemoglobin % (HB)"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4.6))
    for ax, (col, label) in zip(axes, metrics):
        sc.pl.violin(adata, keys=col, jitter=0.35, size=1.2, show=False, ax=ax)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set(xlabel="", ylabel="")
        for val, note in (threshold_lines or {}).get(col, []):
            ax.axhline(val, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.9)
            ax.text(0.98, val, f" {note}", color="#d62728", fontsize=8, ha="right", va="bottom",
                    transform=ax.get_yaxis_transform())

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved violin plot: {output_path}")


def save_prefilter_plots(adata: ad.AnnData, min_genes: int, max_genes: int, max_pct_mt: float, results_dir: Path) -> None:
    """Save pre-filter violin, scatter, and highest-expressed-genes figures."""
    save_violin_grid(
        adata,
        results_dir / "qc_violin_prefilter.png",
        f"PBMC 3k Pre-Filter QC Distributions (n={adata.n_obs:,} cells)",
        threshold_lines={
            "n_genes_by_counts": [(min_genes, f"min={min_genes}"), (max_genes, f"max={max_genes}")],
            "pct_counts_mt": [(max_pct_mt, f"max={max_pct_mt}%")],
        },
    )

    scatter_path = results_dir / "qc_scatter_prefilter.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    sc.pl.scatter(adata, x="total_counts", y="n_genes_by_counts", color="pct_counts_mt",
                  color_map="viridis", size=18, show=False, ax=axes[0],
                  title="Total UMI Counts vs. Detected Genes (colored by MT%)")
    axes[0].axhline(min_genes, color="#d62728", linestyle="--", linewidth=1.1, label=f"min_genes={min_genes}")
    axes[0].axhline(max_genes, color="#ff7f0e", linestyle="--", linewidth=1.1, label=f"max_genes={max_genes}")
    axes[0].legend(loc="lower right", fontsize=8, frameon=True)

    sc.pl.scatter(adata, x="total_counts", y="pct_counts_mt", size=18, show=False, ax=axes[1],
                  title="Total UMI Counts vs. Mitochondrial %")
    axes[1].axhline(max_pct_mt, color="#d62728", linestyle="--", linewidth=1.1, label=f"max_pct_mt={max_pct_mt}%")
    axes[1].legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle(f"PBMC 3k Pre-Filter QC Relationships (n={adata.n_obs:,} cells)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(scatter_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved scatter plot: {scatter_path}")

    highest_path = results_dir / "qc_highest_expr_genes.png"
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sc.pl.highest_expr_genes(adata, n_top=20, show=False, ax=ax)
    ax.set_title("PBMC 3k Top 20 Highest-Expressed Genes (Pre-Filter)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(highest_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved highest-expressed-genes plot: {highest_path}")


def _log_step(name: str, before: int, after: int, unit: str) -> None:
    pct = 100.0 * after / before if before > 0 else 0.0
    print(f"  - {name}: {before:,} -> {after:,} {unit} (removed {before - after:,}, kept {pct:.2f}%)")


def apply_qc_filters(
    adata: ad.AnnData,
    min_genes: int,
    max_genes: int,
    max_pct_mt: float,
    min_cells: int,
    max_counts: Optional[int],
    max_pct_hb: Optional[float],
) -> Tuple[ad.AnnData, Dict[str, object]]:
    """Apply approved cell and gene filters on a copy and return summary stats."""
    adata_qc = adata.copy()
    init_cells, init_genes = adata_qc.shape

    print("\n=== Applying Approved QC Filters ===")
    steps = [
        (f"min_genes >= {min_genes}", "n_genes_by_counts", lambda s, v=min_genes: s >= v),
        (f"max_genes <= {max_genes}", "n_genes_by_counts", lambda s, v=max_genes: s <= v),
        (f"pct_counts_mt < {max_pct_mt}%", "pct_counts_mt", lambda s, v=max_pct_mt: s < v),
    ]
    if max_counts is not None:
        steps.append((f"max_counts <= {max_counts}", "total_counts", lambda s, v=max_counts: s <= v))
    if max_pct_hb is not None:
        steps.append((f"pct_counts_hb < {max_pct_hb}%", "pct_counts_hb", lambda s, v=max_pct_hb: s < v))

    for label, col, predicate in steps:
        before = adata_qc.n_obs
        adata_qc = adata_qc[np.asarray(predicate(adata_qc.obs[col]), dtype=bool), :].copy()
        _log_step(label, before, adata_qc.n_obs, "cells")

    before_genes = adata_qc.n_vars
    sc.pp.filter_genes(adata_qc, min_cells=min_cells)
    _log_step(f"min_cells >= {min_cells}", before_genes, adata_qc.n_vars, "genes")

    compute_qc_metrics(adata_qc)
    final_cells, final_genes = adata_qc.shape
    summary: Dict[str, object] = {
        "thresholds": {
            "min_genes": min_genes, "max_genes": max_genes, "max_pct_mt": max_pct_mt,
            "min_cells": min_cells, "max_counts": max_counts, "max_pct_hb": max_pct_hb,
        },
        "cells_before": init_cells, "cells_after": final_cells, "cells_removed": init_cells - final_cells,
        "genes_before": init_genes, "genes_after": final_genes, "genes_removed": init_genes - final_genes,
    }
    print(f"\n[SUMMARY] Cells: {init_cells:,} -> {final_cells:,} "
          f"(removed {init_cells - final_cells:,}, kept {100.0 * final_cells / init_cells:.2f}%)")
    print(f"[SUMMARY] Genes: {init_genes:,} -> {final_genes:,} "
          f"(removed {init_genes - final_genes:,}, kept {100.0 * final_genes / init_genes:.2f}%)")
    return adata_qc, summary


def verify_raw_unchanged(expected_sha256: str) -> None:
    """Assert raw h5ad checksum matches the pre-run fingerprint."""
    if compute_sha256(RAW_H5AD_PATH) != expected_sha256:
        raise RuntimeError(f"Raw file checksum changed: {RAW_H5AD_PATH}")
    print(f"[INFO] Verified raw file unchanged: {RAW_H5AD_PATH}")


def save_and_verify_qc_object(adata_qc: ad.AnnData) -> None:
    """Save filtered AnnData and verify it reloads with identical shape."""
    adata_qc.write_h5ad(QC_H5AD_PATH, compression="gzip")
    reloaded = read_h5ad(QC_H5AD_PATH)
    if reloaded.shape != adata_qc.shape:
        raise ValueError(f"Reloaded shape mismatch: {adata_qc.shape} vs {reloaded.shape}")
    size_mb = QC_H5AD_PATH.stat().st_size / (1024**2)
    print(f"[INFO] Saved and verified {QC_H5AD_PATH} ({size_mb:.2f} MB, shape={reloaded.shape})")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for inspect vs. filter modes."""
    parser = argparse.ArgumentParser(description="Load and QC the 10x PBMC 3k dataset.")
    parser.add_argument("--mode", choices=["inspect", "filter"], default="inspect")
    parser.add_argument("--min-genes", type=int, default=200)
    parser.add_argument("--max-genes", type=int, default=2500)
    parser.add_argument("--max-pct-mt", type=float, default=5.0)
    parser.add_argument("--min-cells", type=int, default=3)
    parser.add_argument("--max-counts", type=int, default=None)
    parser.add_argument("--max-pct-hb", type=float, default=None)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.resolve()
    configure_paths_and_scanpy(results_dir)
    adata, raw_sha256 = load_raw_pbmc3k()
    verify_matrix_integrity(adata, "raw")
    annotate_gene_groups(adata)
    compute_qc_metrics(adata)
    print_qc_summary(adata, "pre-filter")

    if args.mode == "inspect":
        preview_filter_impact(adata, args.min_genes, args.max_genes, args.max_pct_mt,
                              args.min_cells, args.max_counts, args.max_pct_hb)
        save_prefilter_plots(adata, args.min_genes, args.max_genes, args.max_pct_mt, results_dir)
        verify_raw_unchanged(raw_sha256)
        print("\n[DONE] Inspect mode complete.")
        return

    adata_qc, summary = apply_qc_filters(adata, args.min_genes, args.max_genes, args.max_pct_mt,
                                         args.min_cells, args.max_counts, args.max_pct_hb)
    adata_qc.uns["qc_summary"] = summary
    adata_qc.uns["raw_sha256"] = raw_sha256
    verify_matrix_integrity(adata_qc, "post-filter")
    print_qc_summary(adata_qc, "post-filter")
    save_and_verify_qc_object(adata_qc)
    save_violin_grid(adata_qc, results_dir / "qc_violin_postfilter.png",
                     f"PBMC 3k Post-Filter QC Distributions (n={adata_qc.n_obs:,} cells)")
    verify_raw_unchanged(raw_sha256)
    print("\n[DONE] Filter mode complete.")


if __name__ == "__main__":
    main()
