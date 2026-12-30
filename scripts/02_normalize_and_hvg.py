"""Step 2: Normalize, log1p-transform, and flag HVGs on QC'd PBMC 3k data."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Tuple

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
TARGET_SUM = 1e4
N_TOP_GENES = 2000

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_STEP2_DIR = PROJECT_ROOT / "results" / "hvg_and_normalization_plots"
RAW_H5AD_PATH = DATA_DIR / "pbmc3k_raw.h5ad"
QC_H5AD_PATH = DATA_DIR / "pbmc3k_qc.h5ad"
OUT_H5AD_PATH = DATA_DIR / "pbmc3k_norm_hvg.h5ad"
NORM_PLOT_PATH = RESULTS_STEP2_DIR / "norm_before_after.png"
HVG_PLOT_PATH = RESULTS_STEP2_DIR / "hvg_dispersion.png"


def compute_sha256(file_path: Path) -> str:
    """Return SHA-256 hex digest of a file using chunked reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_input_hashes(paths: Tuple[Path, ...]) -> Dict[Path, str]:
    """Record SHA-256 checksums for read-only input files."""
    hashes: Dict[Path, str] = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Required input file missing: {path}")
        hashes[path] = compute_sha256(path)
        size_mb = path.stat().st_size / (1024**2)
        print(f"[INFO] Read-only input: {path.name} ({size_mb:.2f} MB) | SHA-256: {hashes[path]}")
    return hashes


def verify_inputs_unchanged(expected: Dict[Path, str]) -> None:
    """Assert every read-only input file retains its original SHA-256 hash."""
    for path, digest in expected.items():
        if compute_sha256(path) != digest:
            raise RuntimeError(f"Read-only input file changed: {path}")
    print("[INFO] Verified read-only inputs unchanged (SHA-256 match).")


def matrix_ram_mb(mat: object) -> float:
    """Return memory footprint of a sparse or dense matrix in MiB."""
    if sparse.issparse(mat):
        return (mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes) / (1024**2)
    return np.asarray(mat).nbytes / (1024**2)


def inspect_matrix(mat: object, label: str, expect_int: bool = False) -> None:
    """Audit matrix format, sparsity, RAM, NaN/Inf/negative counts, and range."""
    if not sparse.issparse(mat):
        raise TypeError(f"Expected sparse matrix for {label}, got {type(mat).__name__}.")
    if not isinstance(mat, sparse.csr_matrix):
        raise TypeError(f"Expected CSR sparse matrix for {label}, got {type(mat).__name__}.")

    n_obs, n_vars = mat.shape
    total = n_obs * n_vars
    nnz = int(mat.nnz)
    sparsity_pct = 100.0 * (1.0 - nnz / total) if total > 0 else 0.0
    ram_mb = matrix_ram_mb(mat)
    values = mat.data

    n_nan = int(np.isnan(values).sum())
    n_inf = int(np.isinf(values).sum())
    n_neg = int((values < 0).sum())
    is_int = bool(np.allclose(values, np.round(values)))

    print(f"\n=== Matrix Audit: {label} ===")
    print(f"Shape: {n_obs:,} cells x {n_vars:,} genes | {type(mat).__name__} ({mat.dtype})")
    print(f"Non-zeros: {nnz:,} / {total:,} (sparsity: {sparsity_pct:.2f}%) | RAM: {ram_mb:.2f} MB")
    print(f"NaN: {n_nan} | Inf: {n_inf} | Negative: {n_neg}")
    print(f"Value range (all / nonzero min): [0.00, {values.max():.4f}] / [{values.min():.4f}, {values.max():.4f}]")
    print(f"Integer-like counts: {is_int}")

    if n_nan or n_inf or n_neg:
        raise ValueError(f"Invalid values in {label}: NaN={n_nan}, Inf={n_inf}, neg={n_neg}")
    if expect_int and not is_int:
        raise ValueError(f"Expected raw integer-like counts in {label}, found non-integer values.")


def summarize_totals(totals: np.ndarray, label: str) -> None:
    """Print min, median, and max total counts per cell."""
    print(f"  {label:<24} min={totals.min():>10.2f} | median={np.median(totals):>10.2f} | max={totals.max():>10.2f}")


def normalize_and_log_transform(
    adata: ad.AnnData,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Archive raw counts in layers['counts'], normalize to 1e4, and log1p-transform."""
    # Ensure CSR float32 before copying to keep both .X and layers['counts'] sparse.
    adata.X = adata.X.tocsr().astype(np.float32, copy=False)
    est_mb = matrix_ram_mb(adata.X) * 2.0
    print(f"\n[INFO] Estimated RAM for sparse .X + layers['counts']: ~{est_mb:.2f} MB (CPU-friendly).")

    adata.layers["counts"] = adata.X.copy()
    raw_totals = np.asarray(adata.X.sum(axis=1)).ravel()

    sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
    norm_totals = np.asarray(adata.X.sum(axis=1)).ravel()
    norm_nonzero = adata.X.data.copy()
    norm_min_all = 0.0 if adata.X.nnz < adata.n_obs * adata.n_vars else float(norm_nonzero.min())

    sc.pp.log1p(adata)
    adata.X = adata.X.tocsr().astype(np.float32, copy=False)
    log_nonzero = adata.X.data
    log_min_all = 0.0 if adata.X.nnz < adata.n_obs * adata.n_vars else float(log_nonzero.min())

    print("\n=== Total Counts per Cell (Before vs. After normalize_total) ===")
    summarize_totals(raw_totals, "Before (raw):")
    summarize_totals(norm_totals, f"After (target={int(TARGET_SUM):,}):")

    print("\n=== Expression Value Range (Before vs. After log1p) ===")
    print(f"  Before log1p (all / nz):  [{norm_min_all:.4f}, {norm_nonzero.max():.4f}] / [{norm_nonzero.min():.4f}, {norm_nonzero.max():.4f}]")
    print(f"  After  log1p (all / nz):  [{log_min_all:.4f}, {log_nonzero.max():.4f}] / [{log_nonzero.min():.4f}, {log_nonzero.max():.4f}]")

    return raw_totals, norm_totals, norm_nonzero, log_nonzero


def flag_hvgs(adata: ad.AnnData) -> None:
    """Flag top HVGs using Seurat mean-dispersion binning without subsetting genes."""
    n_vars_before = adata.n_vars
    sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=N_TOP_GENES, subset=False)
    if adata.n_vars != n_vars_before:
        raise RuntimeError(f"Gene count changed unexpectedly: {n_vars_before} -> {adata.n_vars}")

    n_hvgs = int(adata.var["highly_variable"].sum())
    print(f"\n=== Highly Variable Genes (flavor='seurat', n_top_genes={N_TOP_GENES}, subset=False) ===")
    print(f"Total genes retained: {adata.n_vars:,} | HVGs flagged: {n_hvgs:,}")

    hvg_df = adata.var.loc[adata.var["highly_variable"], ["means", "dispersions", "dispersions_norm"]]
    top10 = hvg_df.sort_values("dispersions_norm", ascending=False).head(10)
    print("\nTop 10 HVGs by normalized dispersion:")
    print(top10.round(4).to_string())


def save_norm_plot(
    raw_totals: np.ndarray,
    norm_totals: np.ndarray,
    norm_nonzero: np.ndarray,
    log_nonzero: np.ndarray,
    output_path: Path,
) -> None:
    """Save 2x2 diagnostic plot comparing before vs. after normalize_total and log1p."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))

    axes[0, 0].hist(raw_totals, bins=50, color="#4c78a8", edgecolor="white", linewidth=0.4)
    axes[0, 0].axvline(np.median(raw_totals), color="#d62728", linestyle="--", linewidth=1.2,
                       label=f"median={np.median(raw_totals):,.0f}")
    axes[0, 0].set(title="Total Counts / Cell (Before normalize_total)", xlabel="Total UMIs", ylabel="Cells")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].hist(norm_totals, bins=50, range=(TARGET_SUM - 10, TARGET_SUM + 10),
                    color="#54a24b", edgecolor="white", linewidth=0.4)
    axes[0, 1].axvline(TARGET_SUM, color="#d62728", linestyle="--", linewidth=1.2,
                       label=f"target={int(TARGET_SUM):,}")
    axes[0, 1].set(title="Total Counts / Cell (After normalize_total)", xlabel="Normalized Total", ylabel="Cells")
    axes[0, 1].set_xlim(TARGET_SUM - 10, TARGET_SUM + 10)
    axes[0, 1].set_xticks([TARGET_SUM - 10, TARGET_SUM - 5, TARGET_SUM, TARGET_SUM + 5, TARGET_SUM + 10])
    axes[0, 1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    axes[0, 1].legend(fontsize=8)

    # Clip upper 0.5% only for visual readability; raw values remain unchanged.
    p995 = float(np.percentile(norm_nonzero, 99.5))
    axes[1, 0].hist(norm_nonzero[norm_nonzero <= p995], bins=60, color="#f58518", edgecolor="white", linewidth=0.4)
    axes[1, 0].set(title="Non-Zero Expression (Before log1p, <= p99.5)",
                   xlabel="Library-Size Normalized Counts", ylabel="Non-Zero Entries")
    axes[1, 0].set_yscale("log")

    axes[1, 1].hist(log_nonzero, bins=60, color="#b279a2", edgecolor="white", linewidth=0.4)
    axes[1, 1].set(title="Non-Zero Expression (After log1p)",
                   xlabel="log1p(Normalized Counts)", ylabel="Non-Zero Entries")
    axes[1, 1].set_yscale("log")

    fig.suptitle("PBMC 3k Normalization & log1p Transformation Diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[INFO] Saved normalization plot: {output_path}")


def save_hvg_plot(adata: ad.AnnData, output_path: Path) -> None:
    """Save Scanpy's HVG dispersion vs. mean expression diagnostic plot."""
    sc.pl.highly_variable_genes(adata, show=False)
    fig = plt.gcf()
    fig.set_size_inches(11.5, 4.8)
    fig.suptitle(
        f"PBMC 3k Highly Variable Genes (Seurat, n={int(adata.var['highly_variable'].sum()):,} / {adata.n_vars:,})",
        fontsize=12, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved HVG dispersion plot: {output_path}")


def save_and_verify(adata: ad.AnnData, output_path: Path) -> None:
    """Write normalized AnnData to disk and verify it reloads cleanly."""
    adata.write_h5ad(output_path, compression="gzip")
    reloaded = read_h5ad(output_path)
    if reloaded.shape != adata.shape:
        raise ValueError(f"Shape mismatch after reload: {adata.shape} vs {reloaded.shape}")
    if "counts" not in reloaded.layers:
        raise KeyError("Missing layers['counts'] after reload.")
    if "highly_variable" not in reloaded.var:
        raise KeyError("Missing var['highly_variable'] after reload.")
    if int(reloaded.var["highly_variable"].sum()) != int(adata.var["highly_variable"].sum()):
        raise ValueError("HVG flag count mismatch after reload.")
    size_mb = output_path.stat().st_size / (1024**2)
    print(f"\n[INFO] Saved and reloaded {output_path} ({size_mb:.2f} MB, shape={reloaded.shape})")


def main() -> None:
    np.random.seed(RANDOM_SEED)
    RESULTS_STEP2_DIR.mkdir(parents=True, exist_ok=True)
    sc.settings.verbosity = 1
    sc.set_figure_params(dpi=FIGURE_DPI, facecolor="white", frameon=True)

    input_hashes = snapshot_input_hashes((RAW_H5AD_PATH, QC_H5AD_PATH))
    adata = read_h5ad(QC_H5AD_PATH)
    inspect_matrix(adata.X, "Input .X (pbmc3k_qc.h5ad)", expect_int=True)

    raw_totals, norm_totals, norm_nonzero, log_nonzero = normalize_and_log_transform(adata)
    flag_hvgs(adata)

    inspect_matrix(adata.X, "Output .X (normalized + log1p)", expect_int=False)
    inspect_matrix(adata.layers["counts"], "Output layers['counts'] (raw filtered)", expect_int=True)

    adata.uns["norm_hvg_summary"] = {
        "target_sum": TARGET_SUM,
        "log_base": "natural (log1p)",
        "hvg_flavor": "seurat",
        "n_top_genes": N_TOP_GENES,
        "n_hvgs_flagged": int(adata.var["highly_variable"].sum()),
        "input_qc_sha256": input_hashes[QC_H5AD_PATH],
        "input_raw_sha256": input_hashes[RAW_H5AD_PATH],
    }

    save_norm_plot(raw_totals, norm_totals, norm_nonzero, log_nonzero, NORM_PLOT_PATH)
    save_hvg_plot(adata, HVG_PLOT_PATH)
    save_and_verify(adata, OUT_H5AD_PATH)
    verify_inputs_unchanged(input_hashes)
    print("\n[DONE] Step 2 normalization and HVG selection complete.")


if __name__ == "__main__":
    main()
