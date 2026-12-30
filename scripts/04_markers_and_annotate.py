"""Step 4c: Re-cluster at Leiden res=0.8, discover markers, verify & annotate PBMC 3k."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scanpy.io import read_h5ad
from scipy import sparse

SEED, DPI, LEIDEN_RES, TOP_N_CSV = 42, 200, 0.8, 15
ROOT = Path(__file__).resolve().parent.parent
DATA, OUT_DIR = ROOT / "data", ROOT / "results" / "markers_and_annotation_plots"
IN_PATHS = [DATA / f"pbmc3k_{s}.h5ad" for s in ("raw", "qc", "norm_hvg", "clustered")]
IN_P, OUT_P = DATA / "pbmc3k_clustered.h5ad", DATA / "pbmc3k_annotated.h5ad"
CANONICAL_GROUPS: Dict[str, List[str]] = {
    "T cells": ["CD3D", "IL7R", "CCR7", "CD8A"], "NK": ["NKG7", "GNLY"], "B cells": ["MS4A1", "CD79A"],
    "Monocytes": ["CD14", "LYZ", "S100A8", "FCGR3A", "MS4A7"], "DC": ["FCER1A", "CST3"], "Platelets": ["PPBP"],
}
CHECK_GENES = ["CD3D", "IL7R", "CD8A", "NKG7", "GNLY", "MS4A1", "CD79A", "CD14", "LYZ", "FCGR3A", "MS4A7", "FCER1A", "CST3", "PPBP"]
CELL_TYPE_ORDER = ["CD4+ T cells", "CD8+ T cells", "NK cells", "B cells", "CD14+ Monocytes", "FCGR3A+ Monocytes", "Dendritic cells", "Platelets"]


def sha256(path: Path) -> str:
    """Return SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def fp(mat: sparse.spmatrix) -> Tuple[Tuple[int, int], int, float, float]:
    """Return (shape, nnz, sum, max) fingerprint for a sparse matrix."""
    c = mat.tocsr()
    return (c.shape, int(c.nnz), float(c.data.sum()), float(c.data.max()))


def map_and_verify_cell_types(adata: sc.AnnData) -> Dict[str, str]:
    """Assign 8 canonical labels dynamically from marker means and assert purity."""
    m = pd.DataFrame(adata[:, CHECK_GENES].X.toarray(), index=adata.obs_names, columns=CHECK_GENES)
    means = m.groupby(adata.obs["leiden"], observed=True).mean()
    mapping: Dict[str, str] = {}
    rules = [
        ("Platelets", lambda r: r.PPBP > 3.0), ("Dendritic cells", lambda r: r.FCER1A > 1.0 and r.CST3 > 1.0),
        ("B cells", lambda r: r.MS4A1 > 1.0 and r.CD79A > 1.0),
        ("FCGR3A+ Monocytes", lambda r: r.FCGR3A > 1.5 and r.MS4A7 > 0.5 and r.CD14 < 0.6 and r.CD3D < 0.5),
        ("CD14+ Monocytes", lambda r: r.CD14 > 0.8 and r.LYZ > 2.0 and r.FCGR3A < 0.8),
        ("NK cells", lambda r: r.GNLY > 2.5 and r.NKG7 > 3.0 and r.CD3D < 0.5),
        ("CD8+ T cells", lambda r: r.CD3D > 1.5 and r.CD8A > 0.7 and r.NKG7 > 1.5),
        ("CD4+ T cells", lambda r: r.CD3D > 1.5 and r.IL7R > 1.0 and r.CD8A < 0.5),
    ]
    for cl, r in means.iterrows():
        label = next((name for name, fn in rules if fn(r)), None)
        if label is None:
            raise ValueError(f"Cluster {cl} failed marker checks: {r.round(2).to_dict()}")
        mapping[str(cl)] = label
    assert len(mapping) == 8 and set(mapping.values()) == set(CELL_TYPE_ORDER), f"Bad mapping: {mapping}"
    print("[INFO] Verified 1-to-1 marker mapping:", mapping)
    return mapping


def audit_extra_platelets(adata: sc.AnnData) -> None:
    """Inspect the extra cells that joined Platelets at res=0.8 vs. res=0.5."""
    extra = adata.obs_names[(adata.obs["cell_type"] == "Platelets") & (adata.obs["leiden_r05"] != "5")]
    ppbp = np.asarray(adata[extra, "PPBP"].X.toarray()).ravel()
    print(f"\n=== Extra Cells Joining Platelets at res=0.8 (n={len(extra)} vs. res=0.5 core) ===")
    for i, bc in enumerate(extra):
        row = adata.obs.loc[bc]
        vec = adata[bc, :].X.toarray().ravel()
        top_idx = np.argsort(vec)[-3:][::-1]
        top_genes = ", ".join(f"{adata.var_names[j]}({vec[j]:.2f})" for j in top_idx)
        print(f"  {bc} | r05=C{row['leiden_r05']} | PPBP={ppbp[i]:.2f} | genes={int(row['n_genes_by_counts'])} "
              f"| UMIs={int(row['total_counts'])} | dbl={row['doublet_score']:.3f} | top3: {top_genes}")


def export_tables(adata: sc.AnnData, mapping: Dict[str, str]) -> pd.DataFrame:
    """Write top-15 Wilcoxon marker CSV and cell-type composition CSV."""
    rows = []
    for cl in adata.obs["leiden"].cat.categories:
        df = sc.get.rank_genes_groups_df(adata, group=cl, key="rank_genes_groups").head(TOP_N_CSV).copy()
        df.insert(0, "cell_type", mapping[str(cl)])
        df.insert(0, "cluster", cl)
        rows.append(df)
    markers = pd.concat(rows, ignore_index=True).rename(columns={
        "names": "gene", "scores": "score", "logfoldchanges": "logfoldchange", "pvals_adj": "pval_adj",
        "pct_nz_group": "pct_in_cluster", "pct_nz_reference": "pct_outside",
    })[["cluster", "cell_type", "gene", "score", "logfoldchange", "pval_adj", "pct_in_cluster", "pct_outside"]]
    assert np.isfinite(markers[["score", "logfoldchange", "pval_adj"]].to_numpy(float)).all()
    markers.to_csv(OUT_DIR / "top_markers_per_cluster.csv", index=False)

    comp = adata.obs.groupby("leiden", observed=True).agg(
        cell_type=("cell_type", "first"), n_cells=("cell_type", "size"), pred_doublets=("predicted_doublet", "sum"),
        median_n_genes=("n_genes_by_counts", "median"), median_pct_mt=("pct_counts_mt", "median"),
    ).reset_index().rename(columns={"leiden": "leiden_id"})
    comp.insert(3, "pct_cells", (100.0 * comp["n_cells"] / adata.n_obs).round(2))
    comp["pred_doublets"] = comp["pred_doublets"].astype(int)
    comp = comp.sort_values("cell_type", key=lambda s: s.map({k: i for i, k in enumerate(CELL_TYPE_ORDER)}))
    comp.to_csv(OUT_DIR / "cell_type_composition.csv", index=False)
    print(f"\n=== Cell Type Composition (res={LEIDEN_RES}, n={adata.n_obs:,}) ===\n{comp.round(3).to_string(index=False)}")
    return markers


def save_plots(adata: sc.AnnData) -> None:
    """Save refreshed rank_genes_top10, canonical dotplot, and annotated UMAP."""
    sc.pl.rank_genes_groups(adata, n_genes=10, sharey=False, show=False)  # 8-panel Wilcoxon plot.
    fig = plt.gcf()
    fig.set_size_inches(17.0, 8.2)
    fig.subplots_adjust(wspace=0.45, hspace=0.35)
    fig.savefig(OUT_DIR / "rank_genes_top10.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    present = {k: [g for g in v if g in set(adata.var_names)] for k, v in CANONICAL_GROUPS.items()}
    dp = sc.pl.dotplot(adata, present, groupby="cell_type", categories_order=CELL_TYPE_ORDER, use_raw=False,
                       standard_scale=None, figsize=(12.2, 5.0), show=False, return_fig=True)
    dp.make_figure()
    dp.fig.suptitle("PBMC 3k Canonical Markers by Annotated Cell Type (Unscaled log1p Mean)", fontsize=11.5, fontweight="bold", y=1.22)
    dp.fig.savefig(OUT_DIR / "canonical_markers_dotplot.png", dpi=DPI, bbox_inches="tight")
    plt.close(dp.fig)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8))  # Annotated UMAP + doublet overlay.
    sc.pl.umap(adata, color="cell_type", legend_loc="right margin", size=18, show=False, ax=axes[0], title="PBMC 3k Annotated Cell Types (res=0.8)")
    handles, labels = axes[0].get_legend_handles_labels()
    counts = adata.obs["cell_type"].value_counts()
    axes[0].legend(handles, [f"{l} (n={int(counts[l]):,})" for l in labels], loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8.5)
    xy, is_dbl = adata.obsm["X_umap"], adata.obs["predicted_doublet"].to_numpy(bool)
    axes[1].scatter(xy[~is_dbl, 0], xy[~is_dbl, 1], c="#d3d3d3", s=10, alpha=0.6, linewidths=0,
                    label=f"False (n={int((~is_dbl).sum()):,})", zorder=1)
    axes[1].scatter(xy[is_dbl, 0], xy[is_dbl, 1], c="#e41a1c", s=52, edgecolors="black", linewidths=0.6,
                    label=f"True >=0.25 (n={int(is_dbl.sum())})", zorder=5)
    axes[1].set(title="predicted_doublet (True drawn on top)", xlabel="UMAP1", ylabel="UMAP2", xticks=[], yticks=[])
    axes[1].legend(loc="best", fontsize=8.5, frameon=True)
    fig.suptitle(f"PBMC 3k Final Annotation & Doublet Check (n={adata.n_obs:,} cells)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "annotated_umap.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved 3 updated plots to {OUT_DIR}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc.settings.verbosity = 1
    sc.set_figure_params(dpi=DPI, facecolor="white", frameon=True)

    hashes = {p: sha256(p) for p in IN_PATHS}
    adata = read_h5ad(IN_P)
    n_before, (x_fp0, c_fp0) = adata.n_obs, (fp(adata.X), fp(adata.layers["counts"]))
    assert sparse.issparse(adata.X) and adata.X.dtype == np.float32 and np.isfinite(adata.X.data).all()

    adata.obs["leiden_r05"] = adata.obs["leiden"].astype(str).astype("category")  # Audit trail.
    sc.tl.leiden(adata, resolution=LEIDEN_RES, flavor="igraph", n_iterations=2, directed=False, rng=SEED, key_added="leiden")
    sc.tl.rank_genes_groups(adata, groupby="leiden", method="wilcoxon", use_raw=False, pts=True, key_added="rank_genes_groups")
    mapping = map_and_verify_cell_types(adata)
    adata.obs["cell_type"] = pd.Categorical(adata.obs["leiden"].astype(str).map(mapping), categories=CELL_TYPE_ORDER)
    adata.uns["annotation_meta"] = {"leiden_resolution": LEIDEN_RES, "flavor": "igraph", "n_iterations": 2, "random_state": SEED, "cluster_to_cell_type": mapping}

    audit_extra_platelets(adata)
    markers = export_tables(adata, mapping)
    print("\n=== Top 5 Wilcoxon Markers per Annotated Cell Type ===")
    for ct, grp in markers.groupby("cell_type", sort=False, observed=True):
        print(f"  {ct}: " + " | ".join(f"{r.gene} (lfc={r.logfoldchange:.2f}, padj={r.pval_adj:.1e})" for r in grp.head(5).itertuples()))
    save_plots(adata)

    assert adata.n_obs == n_before and fp(adata.X) == x_fp0 and fp(adata.layers["counts"]) == c_fp0
    adata.write_h5ad(OUT_P, compression="gzip")
    rel = read_h5ad(OUT_P)
    assert rel.shape == adata.shape and fp(rel.X) == x_fp0 and fp(rel.layers["counts"]) == c_fp0
    print(f"\n[INFO] Verified .X & layers['counts'] untouched; 0 cells dropped | {OUT_P.name} ({OUT_P.stat().st_size / (1024**2):.2f} MB)")
    for p, d in hashes.items():
        assert sha256(p) == d, f"Read-only input mutated: {p}"
        print(f"[INFO] SHA-256 unchanged: {p.name} ({d})")
    print("[DONE] Phase 4c annotation complete.")


if __name__ == "__main__":
    main()
