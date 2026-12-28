"""Step 1: Download, inspect, and quality-control the 10x PBMC 3k dataset.

Two-phase workflow to prevent silent or unapproved data filtering:
  1. inspect (default): Downloads 10x Genomics 3k PBMCs into ``data/``,
     verifies matrix integrity, flags MT/ribosomal/hemoglobin genes, computes
     QC metrics, prints summary quantiles and dry-run filter counts, and saves
     pre-filter diagnostic plots to ``results/``. Does NOT filter or overwrite
     any dataset file.
  2. filter: Reloads untouched ``data/pbmc3k_raw.h5ad``, applies explicitly
     approved QC thresholds, reports exact cell/gene counts before and after
     every step, verifies post-filter integrity and raw file immutability,
     saves ``data/pbmc3k_qc.h5ad``, and writes a post-filter violin plot.

Example usage:
    micromamba run -n scrna python scripts/01_load_and_qc.py --mode inspect
    micromamba run -n scrna python scripts/01_load_and_qc.py --mode filter \\
        --min-genes 200 --max-genes 2500 --max-pct-mt 5.0 --min-cells 3
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, Optional, Tuple

import anndata as ad
import matplotlib

matplotlib.use("Agg")  # Headless backend for WSL2 / terminal execution
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
from scipy import sparse

RANDOM_SEED = 42
FIGURE_DPI = 200
QUANTILES = [0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.98, 0.99, 1.0]

DEFAULT_MIN_GENES = 200
DEFAULT_MAX_GENES = 2500
DEFAULT_MAX_PCT_MT = 5.0
DEFAULT_MIN_CELLS = 3

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"
RAW_H5AD_PATH = DATA_DIR / "pbmc3k_raw.h5ad"
QC_H5AD_PATH = DATA_DIR / "pbmc3k_qc.h5ad"


def configure_paths_and_scanpy() -> None:
    """Pin Scanpy directories inside ``data/`` and ``results/`` and seed RNG."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    np.random.seed(RANDOM_SEED)
    sc.settings.datasetdir = DATA_DIR
    sc.settings.cachedir = CACHE_DIR
    sc.settings.figdir = RESULTS_DIR
    sc.settings.verbosity = 1
    sc.set_figure_params(dpi=FIGURE_DPI, facecolor="white", frameon=True)


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file without loading it all into RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def estimate_matrix_ram_mb(matrix: object) -> float:
    """Estimate in-memory footprint (MB) of a sparse or dense matrix."""
    if sparse.issparse(matrix):
        nbytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    else:
        nbytes = np.asarray(matrix).nbytes
    return nbytes / (1024**2)


def load_raw_pbmc3k() -> Tuple[ad.AnnData, str]:
    """Download/load untouched 10x PBMC 3k dataset and return ``(adata, sha256)``."""
    print(f"[INFO] Loading 10x PBMC 3k via scanpy.datasets.pbmc3k() -> {RAW_H5AD_PATH}")
    adata = sc.datasets.pbmc3k()

    if not RAW_H5AD_PATH.exists():
        raise FileNotFoundError(
            f"Expected raw dataset at {RAW_H5AD_PATH}, but it was not found."
        )

    raw_sha256 = compute_sha256(RAW_H5AD_PATH)
    size_mb = RAW_H5AD_PATH.stat().st_size / (1024**2)
    print(f"[INFO] Raw file size: {size_mb:.2f} MB")
    print(f"[INFO] Raw file SHA-256: {raw_sha256}")
    return adata, raw_sha256


def verify_matrix_integrity(adata: ad.AnnData, label: str) -> None:
    """Validate sparsity, shape, uniqueness, integer counts, and finite values."""
    print(f"\n=== Matrix Integrity Check ({label}) ===")
    n_obs, n_vars = adata.shape
    print(f"Shape: {n_obs:,} cells x {n_vars:,} genes")

    is_sparse = sparse.issparse(adata.X)
    print(f"Matrix type: {type(adata.X).__name__} (sparse={is_sparse}, dtype={adata.X.dtype})")
    if is_sparse and not isinstance(adata.X, sparse.csr_matrix):
        adata.X = adata.X.tocsr()
        print("[INFO] Converted sparse matrix to CSR format for CPU efficiency.")

    total_entries = n_obs * n_vars
    nnz = int(adata.X.nnz) if sparse.issparse(adata.X) else int(np.count_nonzero(adata.X))
    sparsity_pct = 100.0 * (1.0 - nnz / total_entries) if total_entries > 0 else 0.0
    ram_mb = estimate_matrix_ram_mb(adata.X)
    print(f"Non-zero entries: {nnz:,} / {total_entries:,} (sparsity: {sparsity_pct:.2f}%)")
    print(f"Estimated .X RAM footprint: {ram_mb:.2f} MB")

    values = adata.X.data if sparse.issparse(adata.X) else np.ravel(adata.X)
    n_nan = int(np.isnan(values).sum())
    n_inf = int(np.isinf(values).sum())
    n_neg = int((values < 0).sum())
    print(f"NaN count: {n_nan} | Inf count: {n_inf} | Negative count: {n_neg}")
    if n_nan > 0 or n_inf > 0 or n_neg > 0:
        raise ValueError(
            f"Invalid values detected in {label}: NaN={n_nan}, Inf={n_inf}, neg={n_neg}"
        )

    is_integer_like = bool(np.allclose(values, np.round(values)))
    print(
        f"Values min={values.min():.2f}, max={values.max():.2f}, "
        f"integer_like_counts={is_integer_like}"
    )

    obs_unique = bool(adata.obs_names.is_unique)
    var_unique = bool(adata.var_names.is_unique)
    print(f"Unique obs_names (barcodes): {obs_unique} | Unique var_names (genes): {var_unique}")
    if not var_unique:
        raise ValueError("Duplicate gene names found in var_names; inspect before proceeding.")
    if not obs_unique:
        raise ValueError("Duplicate cell barcodes found in obs_names; inspect before proceeding.")


def annotate_gene_groups(adata: ad.AnnData) -> Dict[str, int]:
    """Flag mitochondrial, ribosomal, and hemoglobin genes on ``adata.var``."""
    var_names = adata.var_names.astype(str)
    adata.var["mt"] = np.asarray(var_names.str.startswith("MT-"), dtype=bool)
    adata.var["ribo"] = np.asarray(var_names.str.startswith(("RPS", "RPL")), dtype=bool)
    # Match canonical human hemoglobin subunits (excludes HBEGF, HBS1L, HBCBP, HBP*).
    hb_pattern = r"^HB(?:A\d*|B|D|E1|G\d*|M|Q1|Z)$"
    adata.var["hb"] = np.asarray(var_names.str.contains(hb_pattern, regex=True), dtype=bool)

    counts = {
        "mt": int(adata.var["mt"].sum()),
        "ribo": int(adata.var["ribo"].sum()),
        "hb": int(adata.var["hb"].sum()),
    }
    print("\n=== Flagged Gene Groups ===")
    print(f"Mitochondrial (MT-): {counts['mt']} genes -> {list(adata.var_names[adata.var['mt']])}")
    ribo_preview = list(adata.var_names[adata.var["ribo"]][:10])
    print(f"Ribosomal (RPS/RPL): {counts['ribo']} genes (first 10: {ribo_preview})")
    print(f"Hemoglobin (canonical subunits): {counts['hb']} genes -> {list(adata.var_names[adata.var['hb']])}")
    return counts


def compute_qc_metrics(adata: ad.AnnData) -> None:
    """Compute per-cell and per-gene QC metrics and verify no NaN/Inf values."""
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt", "ribo", "hb"],
        percent_top=None,
        log1p=True,
        out=False,
    )

    obs_cols = [
        "n_genes_by_counts",
        "total_counts",
        "pct_counts_mt",
        "pct_counts_ribo",
        "pct_counts_hb",
    ]
    var_cols = ["n_cells_by_counts", "total_counts", "mean_counts", "pct_dropout_by_counts"]

    for col in obs_cols:
        arr = adata.obs[col].to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in adata.obs['{col}'].")
    for col in var_cols:
        arr = adata.var[col].to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in adata.var['{col}'].")
    print("[INFO] Calculated QC metrics; verified all obs/var QC columns are finite.")


def print_qc_summary(adata: ad.AnnData, label: str) -> None:
    """Print quantile summary tables for cell-level and gene-level QC metrics."""
    print(f"\n=== Cell-Level QC Summary ({label}) ===")
    obs_cols = [
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "pct_counts_ribo",
        "pct_counts_hb",
    ]
    obs_summary = adata.obs[obs_cols].quantile(QUANTILES).T
    obs_summary.columns = [f"p{int(q * 100)}" for q in QUANTILES]
    print(obs_summary.round(3).to_string())

    print(f"\n=== Gene-Level QC Summary ({label}) ===")
    var_cols = ["n_cells_by_counts", "total_counts", "pct_dropout_by_counts"]
    var_summary = adata.var[var_cols].quantile(QUANTILES).T
    var_summary.columns = [f"p{int(q * 100)}" for q in QUANTILES]
    print(var_summary.round(3).to_string())

    zero_cell_genes = int((adata.var["n_cells_by_counts"] == 0).sum())
    print(f"\nGenes expressed in 0 cells: {zero_cell_genes:,} / {adata.n_vars:,}")


def preview_filter_impact(
    adata: ad.AnnData,
    min_genes: int,
    max_genes: int,
    max_pct_mt: float,
    min_cells: int,
    max_counts: Optional[int],
    max_pct_hb: Optional[float],
) -> None:
    """Print a dry-run preview of how many cells and genes thresholds would drop."""
    print("\n=== Dry-Run Threshold Preview (NO data removed in inspect mode) ===")
    n_obs = adata.n_obs
    n_vars = adata.n_vars

    mask_min_genes = adata.obs["n_genes_by_counts"] >= min_genes
    mask_max_genes = adata.obs["n_genes_by_counts"] <= max_genes
    mask_mt = adata.obs["pct_counts_mt"] < max_pct_mt

    combined = mask_min_genes & mask_max_genes & mask_mt
    print(f"Cells failing min_genes (>= {min_genes}): {(~mask_min_genes).sum():,}")
    print(f"Cells failing max_genes (<= {max_genes}): {(~mask_max_genes).sum():,}")
    print(f"Cells failing max_pct_mt (< {max_pct_mt}%): {(~mask_mt).sum():,}")

    if max_counts is not None:
        mask_counts = adata.obs["total_counts"] <= max_counts
        combined &= mask_counts
        print(f"Cells failing max_counts (<= {max_counts}): {(~mask_counts).sum():,}")
    if max_pct_hb is not None:
        mask_hb = adata.obs["pct_counts_hb"] < max_pct_hb
        combined &= mask_hb
        print(f"Cells failing max_pct_hb (< {max_pct_hb}%): {(~mask_hb).sum():,}")

    kept_cells = int(combined.sum())
    print(
        f"Combined cell retention: {kept_cells:,} / {n_obs:,} "
        f"({100.0 * kept_cells / n_obs:.2f}% kept, {n_obs - kept_cells:,} removed)"
    )

    # Preview gene retention using only surviving cells (matches filter mode order).
    cell_subset = adata.X[combined.to_numpy(dtype=bool), :]
    genes_per_cell_nonzero = np.asarray((cell_subset > 0).sum(axis=0)).ravel()
    kept_genes = int((genes_per_cell_nonzero >= min_cells).sum())
    print(
        f"Combined gene retention (min_cells >= {min_cells} after cell filter): "
        f"{kept_genes:,} / {n_vars:,} "
        f"({100.0 * kept_genes / n_vars:.2f}% kept, {n_vars - kept_genes:,} removed)"
    )


def save_violin_grid(
    adata: ad.AnnData,
    output_path: Path,
    title: str,
    threshold_lines: Optional[Dict[str, list[Tuple[float, str]]]] = None,
) -> None:
    """Save a 5-panel QC violin figure with optional horizontal reference lines."""
    metrics = [
        ("n_genes_by_counts", "Detected Genes / Cell"),
        ("total_counts", "Total UMI Counts / Cell"),
        ("pct_counts_mt", "Mitochondrial % (MT-)"),
        ("pct_counts_ribo", "Ribosomal % (RPS/RPL)"),
        ("pct_counts_hb", "Hemoglobin % (HB)"),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4.6))
    for ax, (col, label) in zip(axes, metrics):
        sc.pl.violin(
            adata,
            keys=col,
            jitter=0.35,
            size=1.2,
            show=False,
            ax=ax,
        )
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_ylabel("")
        ax.set_xlabel("")
        if threshold_lines and col in threshold_lines:
            for val, note in threshold_lines[col]:
                ax.axhline(val, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.9)
                ax.text(
                    0.98,
                    val,
                    f" {note}",
                    color="#d62728",
                    fontsize=8,
                    ha="right",
                    va="bottom",
                    transform=ax.get_yaxis_transform(),
                )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved violin plot: {output_path}")


def save_prefilter_plots(
    adata: ad.AnnData,
    min_genes: int,
    max_genes: int,
    max_pct_mt: float,
) -> None:
    """Save pre-filter violin, scatter, and highest-expressed-genes plots."""
    violin_path = RESULTS_DIR / "qc_violin_prefilter.png"
    save_violin_grid(
        adata=adata,
        output_path=violin_path,
        title=f"PBMC 3k Pre-Filter QC Distributions (n={adata.n_obs:,} cells)",
        threshold_lines={
            "n_genes_by_counts": [
                (min_genes, f"min={min_genes}"),
                (max_genes, f"max={max_genes}"),
            ],
            "pct_counts_mt": [(max_pct_mt, f"max={max_pct_mt}%")],
        },
    )

    scatter_path = RESULTS_DIR / "qc_scatter_prefilter.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    sc.pl.scatter(
        adata,
        x="total_counts",
        y="n_genes_by_counts",
        color="pct_counts_mt",
        color_map="viridis",
        size=18,
        show=False,
        ax=axes[0],
        title="Total UMI Counts vs. Detected Genes (colored by MT%)",
    )
    axes[0].axhline(min_genes, color="#d62728", linestyle="--", linewidth=1.1, label=f"min_genes={min_genes}")
    axes[0].axhline(max_genes, color="#ff7f0e", linestyle="--", linewidth=1.1, label=f"max_genes={max_genes}")
    axes[0].legend(loc="lower right", fontsize=8, frameon=True)

    sc.pl.scatter(
        adata,
        x="total_counts",
        y="pct_counts_mt",
        size=18,
        show=False,
        ax=axes[1],
        title="Total UMI Counts vs. Mitochondrial %",
    )
    axes[1].axhline(max_pct_mt, color="#d62728", linestyle="--", linewidth=1.1, label=f"max_pct_mt={max_pct_mt}%")
    axes[1].legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle(
        f"PBMC 3k Pre-Filter QC Relationships (n={adata.n_obs:,} cells)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(scatter_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved scatter plot: {scatter_path}")

    highest_path = RESULTS_DIR / "qc_highest_expr_genes.png"
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sc.pl.highest_expr_genes(adata, n_top=20, show=False, ax=ax)
    ax.set_title("PBMC 3k Top 20 Highest-Expressed Genes (Pre-Filter)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(highest_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved highest-expressed-genes plot: {highest_path}")


def _report_step(name: str, before: int, after: int, unit: str) -> None:
    """Log exact count changes for a single filtering step."""
    removed = before - after
    pct_kept = 100.0 * after / before if before > 0 else 0.0
    print(f"  - {name}: {before:,} -> {after:,} {unit} (removed {removed:,}, kept {pct_kept:.2f}%)")


def apply_qc_filters(
    adata: ad.AnnData,
    min_genes: int,
    max_genes: int,
    max_pct_mt: float,
    min_cells: int,
    max_counts: Optional[int],
    max_pct_hb: Optional[float],
) -> Tuple[ad.AnnData, Dict[str, object]]:
    """Apply approved cell and gene filters on a copy and return audited counts."""
    adata_qc = adata.copy()
    initial_cells, initial_genes = adata_qc.shape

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
        mask = np.asarray(predicate(adata_qc.obs[col]), dtype=bool)
        adata_qc = adata_qc[mask, :].copy()
        _report_step(label, before, adata_qc.n_obs, "cells")

    before_genes = adata_qc.n_vars
    sc.pp.filter_genes(adata_qc, min_cells=min_cells)
    _report_step(f"min_cells >= {min_cells}", before_genes, adata_qc.n_vars, "genes")

    # Recompute QC metrics on the clean object so stored obs/var metrics match filtered counts.
    compute_qc_metrics(adata_qc)

    final_cells, final_genes = adata_qc.shape
    summary: Dict[str, object] = {
        "thresholds": {
            "min_genes": min_genes,
            "max_genes": max_genes,
            "max_pct_mt": max_pct_mt,
            "min_cells": min_cells,
            "max_counts": max_counts,
            "max_pct_hb": max_pct_hb,
        },
        "cells_before": initial_cells,
        "cells_after": final_cells,
        "cells_removed": initial_cells - final_cells,
        "genes_before": initial_genes,
        "genes_after": final_genes,
        "genes_removed": initial_genes - final_genes,
    }
    print(
        f"\n[SUMMARY] Cells: {initial_cells:,} -> {final_cells:,} "
        f"(removed {initial_cells - final_cells:,}, kept {100.0 * final_cells / initial_cells:.2f}%)"
    )
    print(
        f"[SUMMARY] Genes: {initial_genes:,} -> {final_genes:,} "
        f"(removed {initial_genes - final_genes:,}, kept {100.0 * final_genes / initial_genes:.2f}%)"
    )
    return adata_qc, summary


def verify_raw_unchanged(expected_sha256: str) -> None:
    """Confirm the raw h5ad file on disk was not modified during execution."""
    current_sha256 = compute_sha256(RAW_H5AD_PATH)
    if current_sha256 != expected_sha256:
        raise RuntimeError(
            f"Raw file checksum changed! expected={expected_sha256}, current={current_sha256}"
        )
    print(f"[INFO] Verified raw file unchanged (SHA-256 matches): {RAW_H5AD_PATH}")


def save_and_verify_qc_object(adata_qc: ad.AnnData) -> None:
    """Write ``data/pbmc3k_qc.h5ad`` and verify it reloads with matching shape."""
    adata_qc.write_h5ad(QC_H5AD_PATH, compression="gzip")
    size_mb = QC_H5AD_PATH.stat().st_size / (1024**2)
    reloaded = sc.read_h5ad(QC_H5AD_PATH)
    if reloaded.shape != adata_qc.shape:
        raise ValueError(
            f"Reloaded shape mismatch: saved={adata_qc.shape}, reloaded={reloaded.shape}"
        )
    print(f"[INFO] Saved and verified {QC_H5AD_PATH} ({size_mb:.2f} MB, shape={reloaded.shape})")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for inspect vs. approved filter modes."""
    parser = argparse.ArgumentParser(
        description="Load 10x PBMC 3k, run QC diagnostics, and apply approved filters."
    )
    parser.add_argument(
        "--mode",
        choices=["inspect", "filter"],
        default="inspect",
        help="inspect: download, compute metrics, plot, and preview. filter: apply approved thresholds.",
    )
    parser.add_argument("--min-genes", type=int, default=DEFAULT_MIN_GENES)
    parser.add_argument("--max-genes", type=int, default=DEFAULT_MAX_GENES)
    parser.add_argument("--max-pct-mt", type=float, default=DEFAULT_MAX_PCT_MT)
    parser.add_argument("--min-cells", type=int, default=DEFAULT_MIN_CELLS)
    parser.add_argument("--max-counts", type=int, default=None)
    parser.add_argument("--max-pct-hb", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    """Run Step 1 PBMC 3k loading, QC inspection, or gated QC filtering."""
    args = parse_args()
    configure_paths_and_scanpy()

    adata, raw_sha256 = load_raw_pbmc3k()
    verify_matrix_integrity(adata, label="raw")
    annotate_gene_groups(adata)
    compute_qc_metrics(adata)
    print_qc_summary(adata, label="pre-filter")

    if args.mode == "inspect":
        preview_filter_impact(
            adata=adata,
            min_genes=args.min_genes,
            max_genes=args.max_genes,
            max_pct_mt=args.max_pct_mt,
            min_cells=args.min_cells,
            max_counts=args.max_counts,
            max_pct_hb=args.max_pct_hb,
        )
        save_prefilter_plots(
            adata=adata,
            min_genes=args.min_genes,
            max_genes=args.max_genes,
            max_pct_mt=args.max_pct_mt,
        )
        verify_raw_unchanged(raw_sha256)
        print("\n[DONE] Inspect mode complete. Review results/ plots and approve thresholds before filtering.")
        return

    adata_qc, qc_summary = apply_qc_filters(
        adata=adata,
        min_genes=args.min_genes,
        max_genes=args.max_genes,
        max_pct_mt=args.max_pct_mt,
        min_cells=args.min_cells,
        max_counts=args.max_counts,
        max_pct_hb=args.max_pct_hb,
    )
    adata_qc.uns["qc_summary"] = qc_summary
    adata_qc.uns["raw_sha256"] = raw_sha256
    verify_matrix_integrity(adata_qc, label="post-filter")
    print_qc_summary(adata_qc, label="post-filter")
    save_and_verify_qc_object(adata_qc)
    save_violin_grid(
        adata=adata_qc,
        output_path=RESULTS_DIR / "qc_violin_postfilter.png",
        title=f"PBMC 3k Post-Filter QC Distributions (n={adata_qc.n_obs:,} cells)",
    )
    verify_raw_unchanged(raw_sha256)
    print("\n[DONE] Filter mode complete.")


if __name__ == "__main__":
    main()
