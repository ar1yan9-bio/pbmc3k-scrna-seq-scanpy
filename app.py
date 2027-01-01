"""Interactive Streamlit dashboard for the scRNA-seq analysis pipeline."""

from __future__ import annotations

import io
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import streamlit as st

from src.scrna_pipeline import PipelineConfig, load_dataset, run_pipeline

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
WARN_CELL_COUNT = 20_000
DEMO_LOCAL_PATH = Path(__file__).resolve().parent / "data" / "pbmc3k_raw.h5ad"
DEFAULT_MARKERS = ["CD3D", "MS4A1", "CD14", "FCGR3A", "NKG7", "PPBP"]
ARTIFACT_NAMES = ("qc_summary.png", "hvg_dispersion.png", "umap_clusters_doublets.png",
                  "cluster_summary.csv", "top_markers_per_cluster.csv", "processed.h5ad")


def _find_mtx_dir(extract_root: Path) -> Path:
    """Locate a directory containing 10x MTX matrix, barcodes, and features/genes files."""
    for matrix_file in extract_root.rglob("matrix.mtx*"):
        parent = matrix_file.parent
        has_barcodes = any(parent.glob("barcodes.tsv*"))
        has_genes = any(parent.glob("features.tsv*")) or any(parent.glob("genes.tsv*"))
        if has_barcodes and has_genes:
            return parent
    raise ValueError("ZIP archive must contain matrix.mtx(.gz), barcodes.tsv(.gz), and features/genes.tsv(.gz).")


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a ZIP archive while blocking path-traversal entries."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe path in ZIP archive: {member.filename}")
        zf.extractall(dest_dir)


def _load_selected_dataset(source: str, uploaded: Any) -> Any:
    """Load either the PBMC 3k demo or a validated uploaded file."""
    if source == "Built-in PBMC 3k demo":
        if DEMO_LOCAL_PATH.exists():
            return load_dataset(input_path=DEMO_LOCAL_PATH)
        return load_dataset(demo="pbmc3k")

    if uploaded is None:
        raise ValueError("Upload a .h5ad, 10x .h5, or 10x MTX .zip file before running.")
    raw_bytes = uploaded.getvalue()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        mb = len(raw_bytes) / (1024**2)
        raise ValueError(f"Upload is {mb:.1f} MB, which exceeds the 200 MB limit.")

    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in {".h5ad", ".h5", ".zip"}:
        raise ValueError(f"Unsupported file type {suffix!r}. Use .h5ad, .h5, or .zip.")

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        file_path = tmp_dir / Path(uploaded.name).name
        file_path.write_bytes(raw_bytes)
        if suffix == ".zip":
            extract_dir = tmp_dir / "extracted"
            extract_dir.mkdir()
            _safe_extract_zip(file_path, extract_dir)
            mtx_dir = _find_mtx_dir(extract_dir)
            return load_dataset(input_path=mtx_dir)
        return load_dataset(input_path=file_path)


def _render_sidebar() -> Tuple[str, Any, PipelineConfig, bool]:
    """Render sidebar data-source selector and PipelineConfig parameter form."""
    st.sidebar.header("Data Source")
    source = st.sidebar.radio("Choose input", ("Built-in PBMC 3k demo", "Upload dataset"))
    uploaded = None
    if source == "Upload dataset":
        uploaded = st.sidebar.file_uploader("Upload .h5ad, 10x .h5, or MTX .zip (max 200 MB)", type=["h5ad", "h5", "zip"])

    st.sidebar.header("Pipeline Parameters")
    with st.sidebar.form("pipeline_config_form"):
        species = st.selectbox("Species", ("human", "mouse"), index=0)
        st.subheader("Quality Control")
        min_genes = int(st.number_input("min_genes", min_value=1, max_value=10_000, value=200, step=50))
        max_genes = int(st.number_input("max_genes", min_value=50, max_value=50_000, value=2500, step=100))
        max_pct_mt = float(st.number_input("max_pct_mt (%)", min_value=0.1, max_value=100.0, value=5.0, step=0.5))
        min_cells = int(st.number_input("min_cells", min_value=1, max_value=1_000, value=3, step=1))

        st.subheader("Embedding & Clustering")
        n_top_genes = int(st.number_input("n_top_genes", min_value=100, max_value=20_000, value=2000, step=100))
        n_pcs = int(st.number_input("n_pcs", min_value=2, max_value=50, value=40, step=2))
        n_neighbors = int(st.number_input("n_neighbors", min_value=2, max_value=100, value=10, step=1))
        resolution = float(st.number_input("resolution", min_value=0.1, max_value=3.0, value=0.8, step=0.1))

        st.subheader("Doublets (Scrublet)")
        run_scrublet = st.checkbox("run_scrublet", value=True)
        expected_doublet_rate = float(st.number_input("expected_doublet_rate", 0.001, 0.5, 0.022, 0.005, format="%.3f"))
        doublet_threshold = float(st.number_input("doublet_threshold", 0.05, 0.95, 0.25, 0.05, format="%.2f"))
        drop_doublets = st.checkbox("drop_doublets", value=False)
        st.subheader("Platelet-Myeloid Aggregate Flag")
        flag_agg = st.checkbox("flag_platelet_myeloid_agg", value=True)
        platelet_min_log1p = float(st.slider("platelet_min_log1p", 0.5, 5.0, 2.0, 0.25))
        drop_aggregates = st.checkbox("drop_aggregates", value=False)
        submitted = st.form_submit_button("Run Pipeline", type="primary")
    cfg = PipelineConfig(
        species=species, min_genes=min_genes, max_genes=max_genes, max_pct_mt=max_pct_mt,
        min_cells=min_cells, n_top_genes=n_top_genes, n_pcs=n_pcs, n_neighbors=n_neighbors,
        resolution=resolution, run_scrublet=run_scrublet, expected_doublet_rate=expected_doublet_rate,
        doublet_threshold=doublet_threshold, drop_doublets=drop_doublets,
        flag_platelet_myeloid_agg=flag_agg, platelet_min_log1p=platelet_min_log1p, drop_aggregates=drop_aggregates,
    )
    return source, uploaded, cfg, submitted


def _execute_and_store(source: str, uploaded: Any, cfg: PipelineConfig) -> None:
    """Load dataset, run pipeline in a temp directory, and cache outputs in session_state."""
    if cfg.min_genes >= cfg.max_genes:
        raise ValueError("min_genes must be strictly less than max_genes.")
    with st.spinner("Loading dataset..."):
        raw_adata = _load_selected_dataset(source, uploaded)
    if raw_adata.n_obs > WARN_CELL_COUNT:
        st.warning(f"Loaded {raw_adata.n_obs:,} cells (> {WARN_CELL_COUNT:,}). CPU runtime and RAM usage may be high.")
    with st.spinner("Running scRNA-seq pipeline..."):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            adata_out, summary = run_pipeline(raw_adata, cfg, output_dir=tmp_dir)
            files = {name: (tmp_dir / name).read_bytes() for name in ARTIFACT_NAMES}
        runtime_s = time.perf_counter() - t0
    st.session_state["pipeline_result"] = {"adata": adata_out, "summary": summary, "runtime_s": runtime_s, "files": files}


def _plot_gene_umap(adata: Any, genes: List[str]) -> None:
    """Render up to 4 selected gene expression UMAP panels and close the figure."""
    ncols = min(2, len(genes))
    nrows = (len(genes) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.8 * nrows), squeeze=False)
    flat_axes = axes.ravel()
    try:
        for ax, gene in zip(flat_axes, genes):
            sc.pl.umap(adata, color=gene, use_raw=False, cmap="viridis", sort_order=True, size=14, show=False, ax=ax, title=gene)
        for ax in flat_axes[len(genes):]:
            ax.axis("off")
        fig.tight_layout()
        st.pyplot(fig)
    finally:
        plt.close(fig)


def _render_results(result: Dict[str, Any]) -> None:
    """Display KPI metrics, warnings, and the 4 analysis tabs."""
    adata, summary, files = result["adata"], result["summary"], result["files"]
    qc, dbl, agg = summary["qc"], summary["scrublet"], summary["platelet_agg"]

    cols = st.columns(6)
    cols[0].metric("Cells kept", f"{qc['cells_before']:,} → {summary['n_cells_final']:,}")
    cols[1].metric("Genes kept", f"{summary['n_genes_final']:,}")
    cols[2].metric("Clusters", f"{summary['n_clusters']}")
    cols[3].metric("Scrublet flagged", f"{dbl['n_flagged']}")
    cols[4].metric("Platelet-myeloid agg", f"{agg['n_flagged']}")
    cols[5].metric("Runtime", f"{result['runtime_s']:.1f} s")

    if not summary["integer_like_input"]:
        st.warning("Uploaded values did not look integer-like. Raw UMI counts are recommended for QC, normalization, and Scrublet.")

    tab_umap, tab_qc, tab_markers, tab_dl = st.tabs(
        ["UMAP & Gene Explorer", "QC & HVGs", "Markers & Clusters", "Downloads"]
    )
    with tab_umap:
        st.image(files["umap_clusters_doublets.png"], caption="Leiden clusters, Scrublet scores, and artifact overlays", width="stretch")
        st.subheader("Live Gene Expression Explorer")
        var_set = set(adata.var_names)
        defaults = [g for g in DEFAULT_MARKERS if g in var_set][:4]
        selected = st.multiselect("Select up to 4 genes", options=sorted(adata.var_names), default=defaults, max_selections=4)
        if selected:
            _plot_gene_umap(adata, selected)
        else:
            st.info("Choose at least one gene above to display UMAP expression.")

    with tab_qc:
        st.image(files["qc_summary.png"], caption="Post-QC metric distributions", width="stretch")
        st.image(files["hvg_dispersion.png"], caption="Highly variable gene dispersion vs. mean", width="stretch")
        st.markdown("**Run Details**")
        st.write({
            "QC filter": f"cells {qc['cells_before']:,} → {qc['cells_after']:,} | genes {qc['genes_before']:,} → {qc['genes_after']:,}",
            "HVGs / PCs used": f"{summary['n_hvgs']:,} HVGs | {summary['n_pcs_used']} PCs",
            "Scrublet": f"status={dbl['status']} | flagged={dbl['n_flagged']} | dropped={dbl['n_dropped']}",
            "Platelet-myeloid check": f"status={agg['status']} | flagged={agg['n_flagged']} | dropped={agg['n_dropped']}",
        })

    with tab_markers:
        cluster_df = pd.read_csv(io.BytesIO(files["cluster_summary.csv"]))
        markers_df = pd.read_csv(io.BytesIO(files["top_markers_per_cluster.csv"]))
        st.subheader("Cluster Summary")
        st.dataframe(cluster_df, width="stretch", hide_index=True)
        st.subheader("Top Marker Genes (Wilcoxon)")
        cluster_opts = ["All"] + [str(c) for c in cluster_df["leiden"].tolist()]
        chosen = st.selectbox("Filter by Leiden cluster", cluster_opts, index=0)
        view_df = markers_df if chosen == "All" else markers_df[markers_df["cluster"].astype(str) == chosen]
        st.dataframe(view_df, width="stretch", hide_index=True)

    with tab_dl:
        st.subheader("Export Pipeline Outputs")
        st.download_button("Download cluster_summary.csv", files["cluster_summary.csv"], "cluster_summary.csv", "text/csv")
        st.download_button("Download top_markers_per_cluster.csv", files["top_markers_per_cluster.csv"], "top_markers_per_cluster.csv", "text/csv")
        st.download_button("Download processed.h5ad", files["processed.h5ad"], "processed.h5ad", "application/octet-stream")


def main() -> None:
    """Configure the Streamlit page and coordinate sidebar execution and display."""
    st.set_page_config(page_title="scRNA-seq Analysis Dashboard", layout="wide")
    st.title("scRNA-seq Analysis Dashboard")
    st.markdown(
        "End-to-end single-cell RNA-seq workflow: species-aware QC, log-normalization, HVG selection, "
        "optional Scrublet doublet detection, platelet-myeloid aggregate flagging, PCA, Leiden clustering, "
        "UMAP visualization, and Wilcoxon marker discovery."
    )
    source, uploaded, cfg, submitted = _render_sidebar()
    if submitted:
        try:
            _execute_and_store(source, uploaded, cfg)
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")

    result: Optional[Dict[str, Any]] = st.session_state.get("pipeline_result")
    if result is not None:
        _render_results(result)
    else:
        st.info("Configure parameters in the sidebar and click **Run Pipeline** to start.")


if __name__ == "__main__":
    main()
