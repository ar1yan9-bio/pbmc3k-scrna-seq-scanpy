"""Step 3: Scale HVGs on a copy, run PCA, Leiden clustering, and UMAP on PBMC 3k."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scanpy.io import read_h5ad
from scipy import sparse

SEED, DPI = 42, 200
N_PCS, N_PCS_USE, N_NEIGHBORS, LEIDEN_RES = 50, 40, 10, 0.5
ROOT = Path(__file__).resolve().parent.parent
DATA, OUT_DIR = ROOT / "data", ROOT / "results" / "clustering_and_umap_plots"
RAW_P, QC_P = DATA / "pbmc3k_raw.h5ad", DATA / "pbmc3k_qc.h5ad"
IN_P, OUT_P = DATA / "pbmc3k_norm_hvg.h5ad", DATA / "pbmc3k_clustered.h5ad"


def sha256(path: Path) -> str:
    """Return SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fp(mat: sparse.spmatrix) -> Tuple[Tuple[int, int], int, float, float]:
    """Return (shape, nnz, sum, max) fingerprint for a sparse matrix."""
    c = mat.tocsr()
    return (c.shape, int(c.nnz), float(c.data.sum()), float(c.data.max()))


def assert_inputs(adata: sc.AnnData) -> Tuple[Tuple, Tuple]:
    """Verify required columns, sparsity, and zero NaN/Inf before processing."""
    req_obs = {"doublet_score", "predicted_doublet", "n_genes_by_counts", "total_counts", "pct_counts_mt"}
    assert req_obs.issubset(adata.obs.columns) and "highly_variable" in adata.var.columns
    assert "counts" in adata.layers and sparse.issparse(adata.X) and sparse.issparse(adata.layers["counts"])
    assert np.isfinite(adata.X.data).all() and np.isfinite(adata.layers["counts"].data).all()
    assert np.isfinite(adata.obs["doublet_score"].to_numpy()).all()
    print(f"[INFO] Input: {adata.n_obs:,} cells x {adata.n_vars:,} genes | HVGs: {int(adata.var['highly_variable'].sum()):,}")
    return fp(adata.X), fp(adata.layers["counts"])


def run_pca_neighbors_umap(adata: sc.AnnData) -> None:
    """Scale HVGs on a disposable copy, then compute PCA, graph, Leiden, and UMAP."""
    work = adata[:, adata.var["highly_variable"]].copy()  # Keep adata.X sparse across all genes.
    est_mb = work.n_obs * work.n_vars * 4 / (1024**2)
    print(f"[INFO] Scaling {work.n_obs:,} x {work.n_vars:,} HVG copy (~{est_mb:.1f} MB dense float32)")
    sc.pp.scale(work, max_value=10)
    sc.tl.pca(work, n_comps=N_PCS, svd_solver="arpack", rng=SEED)
    adata.obsm["X_pca"], adata.uns["pca"] = work.obsm["X_pca"].copy(), dict(work.uns["pca"])
    del work
    sc.pp.neighbors(adata, n_neighbors=N_NEIGHBORS, n_pcs=N_PCS_USE, use_rep="X_pca", rng=SEED)
    sc.tl.leiden(adata, resolution=LEIDEN_RES, flavor="igraph", n_iterations=2, directed=False, rng=SEED)
    sc.tl.umap(adata, rng=SEED)


def cluster_audit(adata: sc.AnnData) -> pd.DataFrame:
    """Build per-cluster counts, doublet burden, and median QC summary table."""
    df = adata.obs[["leiden", "doublet_score", "predicted_doublet",
                    "n_genes_by_counts", "total_counts", "pct_counts_mt"]].copy()
    df["borderline"] = df["doublet_score"] >= 0.20
    tbl = df.groupby("leiden", observed=True).agg(
        cells=("doublet_score", "size"),
        pred_doublets=("predicted_doublet", "sum"),
        borderline_ge_0_20=("borderline", "sum"),
        median_doublet_score=("doublet_score", "median"),
        median_n_genes=("n_genes_by_counts", "median"),
        median_total_counts=("total_counts", "median"),
        median_pct_mt=("pct_counts_mt", "median"),
    )
    tbl.insert(1, "pct_cells", (100.0 * tbl["cells"] / adata.n_obs).round(2))
    tbl["pred_doublets"] = tbl["pred_doublets"].astype(int)
    tbl["borderline_ge_0_20"] = tbl["borderline_ge_0_20"].astype(int)
    return tbl.rename(columns={"borderline_ge_0_20": "borderline_ge_0.20"})


def save_plots(adata: sc.AnnData) -> None:
    """Save PCA elbow plot and UMAP cluster/doublet/QC diagnostic figures."""
    var = np.asarray(adata.uns["pca"]["variance_ratio"], dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(range(1, len(var) + 1), var, "o-", color="#4c78a8", markersize=4, linewidth=1.2)
    ax.axvline(N_PCS_USE, color="#d62728", linestyle="--", linewidth=1.3, label=f"n_pcs={N_PCS_USE}")
    ax.set(yscale="log", xlabel="Principal Component", ylabel="Variance Ratio (log scale)",
           title=f"PBMC 3k PCA Elbow ({N_PCS} PCs, var explained by PC1-{N_PCS_USE}: {100*var[:N_PCS_USE].sum():.1f}%)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_elbow.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.6))  # 2x2 cluster + doublet + gene panel.
    sc.pl.umap(adata, color="leiden", legend_loc="on data", legend_fontoutline=2,
               size=16, show=False, ax=axes[0, 0], title="Leiden Clusters (res=0.5)")
    sc.pl.umap(adata, color="doublet_score", cmap="magma", sort_order=True,
               size=16, show=False, ax=axes[0, 1], title="Scrublet doublet_score")
    xy = adata.obsm["X_umap"]
    is_dbl = adata.obs["predicted_doublet"].to_numpy(dtype=bool)
    axes[1, 0].scatter(xy[~is_dbl, 0], xy[~is_dbl, 1], c="#d3d3d3", s=10, alpha=0.6,
                       linewidths=0, label=f"False (n={int((~is_dbl).sum()):,})", zorder=1)
    axes[1, 0].scatter(xy[is_dbl, 0], xy[is_dbl, 1], c="#e41a1c", s=48, edgecolors="black",
                       linewidths=0.6, label=f"True >=0.25 (n={int(is_dbl.sum())})", zorder=5)
    axes[1, 0].set(title="predicted_doublet (True drawn on top)", xlabel="UMAP1", ylabel="UMAP2", xticks=[], yticks=[])
    axes[1, 0].legend(loc="best", fontsize=8, frameon=True)
    sc.pl.umap(adata, color="n_genes_by_counts", cmap="viridis", sort_order=True,
               size=16, show=False, ax=axes[1, 1], title="Detected Genes / Cell")
    fig.suptitle(f"PBMC 3k UMAP: Clusters & Doublet Overlay (n={adata.n_obs:,} cells)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "umap_clusters_doublets.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))  # 1x2 technical QC overlay.
    sc.pl.umap(adata, color="total_counts", cmap="viridis", sort_order=True,
               size=16, show=False, ax=axes[0], title="Total UMI Counts / Cell")
    sc.pl.umap(adata, color="pct_counts_mt", cmap="inferno", sort_order=True,
               size=16, show=False, ax=axes[1], title="Mitochondrial % (MT-)")
    fig.suptitle(f"PBMC 3k UMAP: QC Metric Overlays (n={adata.n_obs:,} cells)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "umap_qc_overlay.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved 3 plots to {OUT_DIR}")


def main() -> None:
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc.settings.verbosity = 1
    sc.set_figure_params(dpi=DPI, facecolor="white", frameon=True)

    hashes: Dict[Path, str] = {p: sha256(p) for p in (RAW_P, QC_P, IN_P)}  # Snapshot read-only inputs.
    adata = read_h5ad(IN_P)
    n_before, (x_fp0, c_fp0) = adata.n_obs, assert_inputs(adata)
    run_pca_neighbors_umap(adata)

    assert adata.n_obs == n_before and fp(adata.X) == x_fp0 and fp(adata.layers["counts"]) == c_fp0
    assert np.isfinite(adata.obsm["X_pca"]).all() and np.isfinite(adata.obsm["X_umap"]).all()
    print(f"[INFO] Verified .X ({type(adata.X).__name__}, {adata.X.dtype}) & layers['counts'] untouched; 0 cells dropped.")
    print(f"[INFO] X_pca={adata.obsm['X_pca'].shape} (0 NaN/Inf) | X_umap={adata.obsm['X_umap'].shape} (0 NaN/Inf)")

    tbl = cluster_audit(adata)
    print(f"\n=== Leiden Cluster Audit (res={LEIDEN_RES}, n_clusters={len(tbl)}) ===")
    print(tbl.round(4).to_string())

    save_plots(adata)
    adata.write_h5ad(OUT_P, compression="gzip")  # Save and verify reload.
    rel = read_h5ad(OUT_P)
    assert rel.shape == adata.shape and fp(rel.X) == x_fp0 and fp(rel.layers["counts"]) == c_fp0
    print(f"\n[INFO] Saved & reloaded {OUT_P} ({OUT_P.stat().st_size / (1024**2):.2f} MB, shape={rel.shape})")

    for p, digest in hashes.items():
        assert sha256(p) == digest, f"Read-only input mutated: {p}"
        print(f"[INFO] SHA-256 unchanged: {p.name} ({digest})")
    print("[DONE] Step 3 clustering and UMAP complete.")


if __name__ == "__main__":
    main()
