"""Reusable, dataset-agnostic CPU-friendly scRNA-seq processing pipeline."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scanpy.io import read_10x_h5, read_10x_mtx, read_h5ad
from scipy import sparse

logger = logging.getLogger(__name__)
FIGURE_DPI = 200
SPECIES_MARKERS = {
    "human": {"mt": "MT-", "ribo": ("RPS", "RPL"), "hb_re": r"^HB(?:A\d*|B|D|E1|G\d*|M|Q1|Z)$",
              "platelet": "PPBP", "myeloid": ["LYZ", "FTL", "FTH1", "CD14"]},
    "mouse": {"mt": "mt-", "ribo": ("Rps", "Rpl"), "hb_re": r"^Hb(?:a|b|d|e|g|m|q|z)(?:-|\d|$)",
              "hb_exclude": {"Hbegf", "Hbs1l", "Hbcbp"},
              "platelet": "Ppbp", "myeloid": ["Lyz2", "Lyz1", "Ftl1", "Fth1", "Cd14", "Lyz", "Ftl"]},
}


@dataclass
class PipelineConfig:
    """Configurable thresholds and parameters for the scRNA-seq pipeline."""

    species: str = "human"
    min_genes: int = 200
    max_genes: int = 2500
    max_pct_mt: float = 5.0
    min_cells: int = 3
    target_sum: float = 1e4
    n_top_genes: int = 2000
    run_scrublet: bool = True
    expected_doublet_rate: float = 0.022
    doublet_threshold: float = 0.25
    drop_doublets: bool = False
    flag_platelet_myeloid_agg: bool = True
    platelet_min_log1p: float = 2.0
    myeloid_min_log1p: float = 2.0
    myeloid_min_genes_hit: int = 2
    agg_min_n_genes: int = 600
    drop_aggregates: bool = False
    n_pcs: int = 40
    n_neighbors: int = 10
    resolution: float = 0.8
    random_state: int = 42


def load_dataset(input_path: Optional[str | Path] = None, demo: Optional[str] = None) -> ad.AnnData:
    """Load an AnnData count matrix from .h5ad, 10x MTX dir, 10x .h5, or demo name."""
    if bool(input_path) == bool(demo):
        raise ValueError("Provide exactly one of input_path or demo.")
    if demo is not None:
        if demo != "pbmc3k":
            raise ValueError(f"Unsupported demo dataset: {demo!r}. Supported: 'pbmc3k'.")
        adata = sc.datasets.pbmc3k()
    else:
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"Input path not found: {path}")
        if path.is_dir():
            adata = read_10x_mtx(path, var_names="gene_symbols", make_unique=True)
        elif path.suffix.lower() == ".h5ad":
            adata = read_h5ad(path)
        elif path.suffix.lower() == ".h5":
            adata = read_10x_h5(path)
        else:
            raise ValueError(f"Unsupported input format: {path}")
    adata.var_names_make_unique()
    return adata


def _validate_counts(adata: ad.AnnData) -> bool:
    """Ensure CSR float32 non-negative finite .X; warn if values are not integer-like."""
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float32) if not sparse.issparse(adata.X) else adata.X.tocsr().astype(np.float32, copy=False)
    vals = adata.X.data
    if vals.size == 0:
        raise ValueError("Input matrix contains zero expressed counts.")
    if np.isnan(vals).any() or np.isinf(vals).any() or (vals < 0).any():
        raise ValueError("Input matrix contains NaN, Inf, or negative values.")
    is_int = bool(np.allclose(vals, np.round(vals)))
    if not is_int:
        logger.warning("Input values do not look integer-like; expected raw UMI counts.")
    return is_int


def _annotate_and_filter_qc(adata: ad.AnnData, cfg: PipelineConfig) -> Tuple[ad.AnnData, Dict[str, Any]]:
    """Flag species-aware MT/ribo/HB genes and apply cell filters before gene filtering."""
    sp = cfg.species.lower()
    if sp not in SPECIES_MARKERS:
        raise ValueError(f"Unsupported species: {cfg.species!r}. Choose 'human' or 'mouse'.")
    spec, names = SPECIES_MARKERS[sp], adata.var_names.astype(str)
    adata.var["mt"] = np.asarray(names.str.startswith(spec["mt"]), dtype=bool)
    adata.var["ribo"] = np.asarray(names.str.startswith(spec["ribo"]), dtype=bool)
    hb = np.asarray(names.str.contains(spec["hb_re"], regex=True), dtype=bool)
    if "hb_exclude" in spec:
        hb &= ~np.asarray(names.isin(spec["hb_exclude"]), dtype=bool)
    adata.var["hb"] = hb

    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], percent_top=None, log1p=True, out=False)
    cells_before, genes_before = adata.n_obs, adata.n_vars
    cell_mask = ((adata.obs["n_genes_by_counts"] >= cfg.min_genes)
                 & (adata.obs["n_genes_by_counts"] <= cfg.max_genes)
                 & (adata.obs["pct_counts_mt"] < cfg.max_pct_mt))
    adata = adata[np.asarray(cell_mask, dtype=bool), :].copy()
    sc.pp.filter_genes(adata, min_cells=cfg.min_cells)
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], percent_top=None, log1p=True, out=False)
    logger.info("QC filter: cells %d -> %d | genes %d -> %d", cells_before, adata.n_obs, genes_before, adata.n_vars)
    if adata.n_obs < 10 or adata.n_vars < 10:
        raise ValueError(f"Too few cells/genes left after QC: {adata.shape}")
    return adata, {"cells_before": cells_before, "cells_after": adata.n_obs, "genes_before": genes_before, "genes_after": adata.n_vars}


def _flag_doublets(adata: ad.AnnData, cfg: PipelineConfig) -> Tuple[ad.AnnData, Dict[str, Any]]:
    """Run optional Scrublet on a disposable copy of raw layers['counts']."""
    info: Dict[str, Any] = {"ran": False, "n_flagged": 0, "n_dropped": 0}
    adata.obs["doublet_score"] = np.nan
    adata.obs["predicted_doublet"] = False
    if not cfg.run_scrublet:
        info["status"] = "skipped_disabled"
        return adata, info
    try:
        work = ad.AnnData(X=adata.layers["counts"].tocsr().astype(np.float32, copy=True),
                          obs=pd.DataFrame(index=adata.obs_names.copy()), var=pd.DataFrame(index=adata.var_names.copy()))
        sc.pp.scrublet(work, expected_doublet_rate=cfg.expected_doublet_rate,
                       threshold=cfg.doublet_threshold, rng=cfg.random_state, verbose=False)
        adata.obs["doublet_score"] = work.obs["doublet_score"].astype(np.float64).to_numpy()
        adata.obs["predicted_doublet"] = work.obs["predicted_doublet"].astype(bool).to_numpy()
        info.update({"ran": True, "status": "completed", "n_flagged": int(adata.obs["predicted_doublet"].sum())})
        if cfg.drop_doublets and info["n_flagged"] > 0:
            adata = adata[~adata.obs["predicted_doublet"].to_numpy(bool), :].copy()
            info["n_dropped"] = info["n_flagged"]
    except Exception as exc:
        logger.warning("Scrublet skipped due to dataset constraint: %s", exc)
        info["status"] = f"skipped_error: {exc}"
    return adata, info


def _flag_platelet_myeloid_agg(adata: ad.AnnData, cfg: PipelineConfig) -> Tuple[ad.AnnData, Dict[str, Any]]:
    """Flag potential platelet-myeloid aggregates using species-aware marker rules."""
    spec, var_set = SPECIES_MARKERS[cfg.species.lower()], set(adata.var_names)
    plt_gene, mye_genes = spec["platelet"], [g for g in spec["myeloid"] if g in var_set]
    adata.obs["suspect_platelet_myeloid_agg"] = False
    if not cfg.flag_platelet_myeloid_agg:
        meta = {"status": "skipped_disabled", "n_flagged": 0, "n_dropped": 0}
        adata.uns["platelet_agg_check"] = meta
        return adata, meta
    if plt_gene not in var_set or len(mye_genes) < cfg.myeloid_min_genes_hit:
        meta = {"status": "skipped_missing_markers", "platelet_gene": plt_gene,
                "myeloid_genes_present": mye_genes, "n_flagged": 0, "n_dropped": 0}
        adata.uns["platelet_agg_check"] = meta
        logger.info("Platelet-myeloid check skipped: missing markers (found myeloid=%s).", mye_genes)
        return adata, meta
    plt_vals = np.asarray(adata[:, plt_gene].X.toarray()).ravel()
    mye_hits = (adata[:, mye_genes].X.toarray() >= cfg.myeloid_min_log1p).sum(axis=1)
    flagged = ((plt_vals >= cfg.platelet_min_log1p) & (mye_hits >= cfg.myeloid_min_genes_hit)
               & (adata.obs["n_genes_by_counts"].to_numpy() >= cfg.agg_min_n_genes))
    adata.obs["suspect_platelet_myeloid_agg"] = np.asarray(flagged, dtype=bool)
    n_flagged, n_dropped = int(flagged.sum()), 0
    if cfg.drop_aggregates and n_flagged > 0:
        adata = adata[~flagged, :].copy()
        n_dropped = n_flagged
    meta = {"status": "completed", "platelet_gene": plt_gene, "myeloid_genes_present": mye_genes,
            "n_flagged": n_flagged, "n_dropped": n_dropped}
    adata.uns["platelet_agg_check"] = meta
    return adata, meta


def _save_outputs(adata: ad.AnnData, out_dir: Path) -> List[str]:
    """Save diagnostic PNGs, marker/cluster CSVs, and processed.h5ad to output_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    qc_png, hvg_png, umap_png = out_dir / "qc_summary.png", out_dir / "hvg_dispersion.png", out_dir / "umap_clusters_doublets.png"
    metrics = ["n_genes_by_counts", "total_counts", "pct_counts_mt", "pct_counts_ribo", "pct_counts_hb"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(17, 4.2))
    for ax, col in zip(axes, metrics):
        sc.pl.violin(adata, keys=col, jitter=0.3, size=1.1, show=False, ax=ax)
        ax.set(title=col, xlabel="", ylabel="")
    fig.suptitle(f"Post-QC Distributions (n={adata.n_obs:,} cells)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(qc_png, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)

    sc.pl.highly_variable_genes(adata, show=False)
    hvg_fig = plt.gcf()
    hvg_fig.set_size_inches(11.0, 4.6)
    hvg_fig.tight_layout()
    hvg_fig.savefig(hvg_png, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(hvg_fig)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.2))
    sc.pl.umap(adata, color="leiden", legend_loc="on data", legend_fontoutline=2, size=16, show=False, ax=axes[0, 0])
    sc.pl.umap(adata, color="doublet_score", cmap="magma", sort_order=True, size=16, show=False, ax=axes[0, 1])
    xy = adata.obsm["X_umap"]
    for ax, col, color, title in ((axes[1, 0], "predicted_doublet", "#e41a1c", "predicted_doublet"),
                                  (axes[1, 1], "suspect_platelet_myeloid_agg", "#ff7f00", "suspect_platelet_myeloid_agg")):
        mask = adata.obs[col].to_numpy(dtype=bool)
        ax.scatter(xy[~mask, 0], xy[~mask, 1], c="#d3d3d3", s=10, alpha=0.6, linewidths=0, zorder=1)
        ax.scatter(xy[mask, 0], xy[mask, 1], c=color, s=48, edgecolors="black", linewidths=0.5,
                   label=f"True (n={int(mask.sum())})", zorder=5)
        ax.set(title=title, xlabel="UMAP1", ylabel="UMAP2", xticks=[], yticks=[])
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(f"UMAP Clusters & Artifact Flags (n={adata.n_obs:,} cells)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(umap_png, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)

    rows = [sc.get.rank_genes_groups_df(adata, group=cl, key="rank_genes_groups").head(15).assign(cluster=cl)
            for cl in adata.obs["leiden"].cat.categories]
    markers_csv, cluster_csv, h5ad_out = out_dir / "top_markers_per_cluster.csv", out_dir / "cluster_summary.csv", out_dir / "processed.h5ad"
    pd.concat(rows, ignore_index=True).to_csv(markers_csv, index=False)
    summary_df = adata.obs.groupby("leiden", observed=True).agg(
        n_cells=("leiden", "size"), pred_doublets=("predicted_doublet", "sum"),
        suspect_agg=("suspect_platelet_myeloid_agg", "sum"), median_n_genes=("n_genes_by_counts", "median"),
        median_total_counts=("total_counts", "median"), median_pct_mt=("pct_counts_mt", "median"),
    ).reset_index()
    summary_df.insert(2, "pct_cells", (100.0 * summary_df["n_cells"] / adata.n_obs).round(2))
    summary_df.to_csv(cluster_csv, index=False)
    adata.write_h5ad(h5ad_out, compression="gzip")
    return [str(p) for p in (qc_png, hvg_png, umap_png, markers_csv, cluster_csv, h5ad_out)]


def run_pipeline(
    adata: ad.AnnData, config: PipelineConfig, output_dir: Optional[str | Path] = None
) -> Tuple[ad.AnnData, Dict[str, Any]]:
    """Run QC, normalization, HVG selection, doublet/aggregate flagging, PCA, clustering, and DE."""
    np.random.seed(config.random_state)
    sc.set_figure_params(dpi=FIGURE_DPI, facecolor="white", frameon=True)
    data = adata.copy()
    integer_like = _validate_counts(data)
    data, qc_info = _annotate_and_filter_qc(data, config)

    # Preserve raw filtered counts before log-normalization.
    data.layers["counts"] = data.X.copy()
    sc.pp.normalize_total(data, target_sum=config.target_sum)
    sc.pp.log1p(data)
    data.X = data.X.tocsr().astype(np.float32, copy=False)
    n_hvg_req = min(config.n_top_genes, data.n_vars)
    sc.pp.highly_variable_genes(data, flavor="seurat", n_top_genes=n_hvg_req, subset=False)

    data, dbl_info = _flag_doublets(data, config)
    data, agg_info = _flag_platelet_myeloid_agg(data, config)

    # Scale HVGs on a disposable copy so .X stays sparse log-normalized float32.
    work = data[:, data.var["highly_variable"]].copy()
    n_comps = min(50, work.n_obs - 1, work.n_vars - 1)
    sc.pp.scale(work, max_value=10)
    sc.tl.pca(work, n_comps=n_comps, svd_solver="arpack", rng=config.random_state)
    data.obsm["X_pca"], data.uns["pca"] = work.obsm["X_pca"].copy(), dict(work.uns["pca"])
    del work

    n_pcs_used = min(config.n_pcs, n_comps)
    n_nbrs = min(config.n_neighbors, max(2, data.n_obs - 1))
    sc.pp.neighbors(data, n_neighbors=n_nbrs, n_pcs=n_pcs_used, use="obsm.X_pca", rng=config.random_state)
    sc.tl.leiden(data, resolution=config.resolution, flavor="igraph", n_iterations=2, directed=False, rng=config.random_state)
    sc.tl.umap(data, rng=config.random_state)
    sc.tl.rank_genes_groups(data, groupby="leiden", method="wilcoxon", use_raw=False, pts=True)

    summary: Dict[str, Any] = {
        "config": asdict(config), "integer_like_input": integer_like, "qc": qc_info,
        "n_cells_final": int(data.n_obs), "n_genes_final": int(data.n_vars),
        "n_hvgs": int(data.var["highly_variable"].sum()), "n_pcs_used": int(n_pcs_used),
        "n_clusters": int(data.obs["leiden"].nunique()), "scrublet": dbl_info, "platelet_agg": agg_info,
    }
    data.uns["pipeline_summary"] = summary
    if output_dir is not None:
        summary["saved_files"] = _save_outputs(data, Path(output_dir))
    return data, summary
