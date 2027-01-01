# PBMC 3k Single-Cell RNA-seq Analysis Pipeline (Scanpy)

An end-to-end, reproducible single-cell RNA-sequencing (scRNA-seq) workflow for human peripheral blood mononuclear cells (10x Genomics `pbmc3k`, **2,700 cells × 32,738 genes**). The repository pairs transparent step-by-step exploratory scripts (`scripts/01`–`04`) with a modular, reusable Python engine (`src/scrna_pipeline.py`) and command-line runner (`scripts/run_pipeline.py`) that supports `.h5ad`, 10x `.h5`, and 10x MTX inputs.

![Annotated UMAP of PBMC 3k at Leiden resolution 0.8](results/markers_and_annotation_plots/annotated_umap.png)

## Why This Pipeline Is Structured This Way

- **Raw count preservation:** Filtered raw UMI counts remain untouched in `adata.layers["counts"]` while `.X` stores CP10k + `log1p`-normalized values, keeping normalization, Scrublet doublet simulation, and differential expression statistically consistent.
- **Flag-first artifact handling:** Rather than silently deleting borderline cells, Scrublet doublet scores and platelet–myeloid aggregate flags are recorded in `adata.obs`. On larger clinical cohorts, co-occurring platelet and monocyte transcripts can represent genuine biology rather than purely technical artifacts.
- **Memory-conscious sparse workflow:** Scaling and PCA operate on a disposable copy of the 2,000 highly variable genes (HVGs) so the full sparse expression matrix (`13,656` genes) is never densified in RAM.
- **Reproducible engineering:** Fixed random seed (`42`), CPU-friendly sparse matrices (`csr_matrix`, `float32`), SHA-256 input verification across step scripts, pinned Conda/pip environments, and nested `.h5ad` exclusion via `.gitignore`.

## Pipeline Overview

| Stage | Script | Key Operation | Output Summary |
| :--- | :--- | :--- | :--- |
| **1. Load & QC** | `scripts/01_load_and_qc.py` | Mitochondrial (`MT-`), ribosomal (`RPS`/`RPL`), and refined hemoglobin (`hb` excluding `HBEGF`, `HBS1L`, `HBCBP`) flags; filter cells before genes | `2,700 × 32,738` → **`2,638 × 13,656`** (`97.70%` cells kept) |
| **2. Norm & HVGs** | `scripts/02_normalize_and_hvg.py` | Save raw counts in `layers["counts"]`; CP10k (`target_sum=1e4`) + `log1p` in `.X`; flag `2,000` Seurat-flavor HVGs (`subset=False`) | Sparsity preserved (`2,238,625` non-zeros); all `13,656` genes kept |
| **2b. Doublet Audit** | `scripts/02b_doublet_audit.py` | Run Scrublet on disposable `layers["counts"]` copy (`expected_doublet_rate=0.022`, `threshold=0.25`) | **`5 / 2,638`** (`0.19%`) flagged; `0` dropped |
| **3. Cluster & UMAP** | `scripts/03_cluster_and_umap.py` | Scale (`max_value=10`) + PCA (`n_comps=50`, `arpack`) on HVG copy; kNN (`n_neighbors=10`, `n_pcs=40`); Leiden (`res=0.5`); UMAP | `6` coarse clusters; predicted doublets scatter inside existing islands |
| **4. Markers & Annot.** | `scripts/04_markers_and_annotate.py` | Wilcoxon rank-sum (`use_raw=False`, `pts=True`) across all `13,656` `.X` genes; sweep `res=[0.6, 0.8, 1.0, 1.2]`; lock **`res=0.8`** | **`8` annotated cell types** + 3-cell platelet–monocyte bridge audit |
| **5. Reusable Engine & CLI** | `src/scrna_pipeline.py`, `scripts/run_pipeline.py` | Species-aware (`human`/`mouse`) `PipelineConfig` runner with safe small-dataset caps and gene-based `suspect_platelet_myeloid_agg` flag | Smoke test reproduces `2,638 × 13,656`, `8` clusters, `5` Scrublet flags, `10` aggregate flags in `15s` |

## Key Biological Findings & Parameter Rationale

### 1. Quality Control & Normalization
- `min_genes=200` removed `0` cells, `max_genes=2500` removed `5` high-complexity cells, and `max_pct_mt=5.0` removed `57` likely damaged cells leaking cytoplasmic mRNA while retaining mitochondrial transcripts.
- `min_cells=3` ran **after** cell filtering so genes unique to discarded barcodes were excluded (`13,656 / 32,738` kept); `max_counts` and `max_pct_hb` stayed unfiltered to preserve active myeloid cells.
- `flavor="seurat"` uses Scanpy's Python expression-binned dispersion formula to pick `2,000` HVGs (no R/Seurat required).

![Pre-filter QC violins](results/qc_plots/qc_violin_prefilter.png)
![Post-filter QC violins](results/qc_plots/qc_violin_postfilter.png)
![HVG dispersion plot](results/hvg_and_normalization_plots/hvg_dispersion.png)

*More QC/norm plots: [`results/qc_plots/`](results/qc_plots/) and [`results/hvg_and_normalization_plots/`](results/hvg_and_normalization_plots/).*

### 2. Scrublet Doublet Verification
Running Scrublet on a raw-count copy (`adata.layers["counts"]`) avoided feeding log-normalized `.X` into its count-based simulator. Scores ranged `0.0028–0.3049` (median `0.0205`, p95 `0.0548`; singlet bulk `0.00–0.08`, valley `0.08–0.10`). At `threshold=0.25`, `5` cells (`0.19%`) were flagged and scattered inside existing islands, so all `2,638` cells were kept.

![Scrublet doublet audit](results/scrublet_plots/doublet_audit.png)

*Histogram: [`results/scrublet_plots/doublet_histogram.png`](results/scrublet_plots/doublet_histogram.png). PCA/QC overlays: [`results/clustering_and_umap_plots/`](results/clustering_and_umap_plots/).*

### 3. Resolution Sweep: Why Leiden `res=0.8`
At `res=0.5`/`0.6`, monocytes (`CD14`/`FCGR3A`) and `CD8+` T/NK stayed merged. Sweeping `[0.6, 0.8, 1.0, 1.2]` showed **`res=0.8`** gave the cleanest lineage boundaries:
- **`res=0.6`:** Under-split (6 clusters; monocytes and CD8+ T/NK merged).
- **`res=0.8` (chosen):** Sharpest monocytes (`C2` `CD14=1.46`, `FCGR3A=0.32` vs. `C5` `CD14=0.23`, `FCGR3A=2.94`) and CD8+ T (`C4`: `CD3D=2.29`, `CD8A=1.02`, `GNLY=0.92`) vs. NK (`C3`: `CD3D=0.24`, `CD8A=0.15`, `GNLY=4.31`), keeping `CD4+` T intact.
- **`res=1.0`:** Weak gradient split inside `CD4+` T (`CCR7`/`IL7R`).
- **`res=1.2`:** Blurrier monocyte boundary (`C3`: `CD14=0.46`, `FCGR3A=2.32`).

![Leiden resolution sweep](results/markers_and_annotation_plots/leiden_resolution_sweep.png)

### 4. Final Cell-Type Composition (`res=0.8`)

| Leiden ID | Cell Type | Cells | % Total | Doublets (>=0.25) | Med. Genes | Med. MT % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | CD4+ T cells | 1,141 | 43.25% | 1 | 813.0 | 1.744% |
| 4 | CD8+ T cells | 318 | 12.05% | 1 | 808.5 | 2.370% |
| 3 | NK cells | 150 | 5.69% | 0 | 890.0 | 1.946% |
| 1 | B cells | 341 | 12.93% | 2 | 674.0 | 2.068% |
| 2 | CD14+ Monocytes | 495 | 18.76% | 0 | 859.0 | 2.221% |
| 5 | FCGR3A+ Monocytes | 142 | 5.38% | 0 | 1,276.0 | 2.424% |
| 6 | Dendritic cells | 36 | 1.36% | 1 | 1,565.0 | 1.957% |
| 7 | Platelets | 15 | 0.57% | 0 | 359.0 | 2.531% |

![Canonical marker dot plot](results/markers_and_annotation_plots/canonical_markers_dotplot.png)

*Marker biology:* `FCGR3A` (CD16) on NK cells reflects normal cytotoxic NK biology, not contamination. DCs share MHC-II (`HLA-DRA`, `CD74`) with B cells; `FCER1A`/`CST3`/`LYZ` vs. `MS4A1`/`CD79A` separate them. More plots/CSVs: [`results/markers_and_annotation_plots/`](results/markers_and_annotation_plots/).

### 5. Platelet–Monocyte Aggregate Audit & Gene-Based Flagging
Moving from `res=0.5` (`12` platelets, median MT `1.42%`) to `res=0.8` (`15` platelets, median MT `2.531%`) pulled 3 cells from the coarse monocyte cluster (`ACCTGAGATATCGG-1`, `CTTGATTGATCTTC-1`, `GCGCATCTGGTTAC-1`) into Platelets. Each co-expressed high `PPBP` (`3.39–4.93`) with myeloid/housekeeping transcripts (such as `FTL`, `FTH1`, and `TMSB4X`) across `703–979` genes, yet Scrublet scored them low (`0.011–0.066`), likely because platelets are `<1%` of cells (rare-pair blind spot).

Instead of hard-coding barcodes or deleting cells, `src/scrna_pipeline.py` adds a reusable gene-based flag (`suspect_platelet_myeloid_agg`, skipped cleanly on non-blood tissues missing markers):
- Defaults: `platelet_min_log1p=2.0`, `myeloid_min_log1p=2.0`, `myeloid_min_genes_hit=2`, `agg_min_n_genes=600`.
- Smoke test: flagged **`10` cells** (`0` dropped), catching all 3 bridge cells plus `ACGAACTGGCTATG-1` (`PPBP=3.727`, `LYZ=2.507`, `n_genes=2,413`, Scrublet `0.040`) and `GAGTTGTGGTAGCT-1` (`PPBP=5.418`, `n_genes=849`).
- Precision note: 2 borderline T-cell hits triggered when ubiquitous ferritin (`FTL`/`FTH1`) crossed `2.0` alongside modest `PPBP` (`~2.0–2.3`). Raising `platelet_min_log1p` toward `3.0` generally suppresses those hits while retaining `GCGCATCTGGTTAC-1` (low `LYZ`/`CD14`).

![Smoke test UMAP output](results/pipeline_smoke_test/umap_clusters_doublets.png)

## Repository Structure

~~~text
pbmc3k-scrna-seq-scanpy/
├── README.md
├── app.py                           # Interactive Streamlit dashboard
├── Dockerfile                       # Reproducible container (Streamlit + CLI)
├── environment.yml                  # Pinned conda-forge environment
├── requirements.txt                 # Pinned core pip dependencies
├── .dockerignore                    # Excludes data, results, caches & markdown
├── .gitignore                       # Excludes data/*, *.h5ad, caches
├── src/
│   ├── __init__.py
│   └── scrna_pipeline.py            # Reusable engine & PipelineConfig
├── scripts/
│   ├── 01_load_and_qc.py            # Step 1: load, inspect & QC filter
│   ├── 02_normalize_and_hvg.py      # Step 2: raw counts layer, CP10k+log1p, HVGs
│   ├── 02b_doublet_audit.py         # Step 2b: Scrublet doublet audit
│   ├── 03_cluster_and_umap.py       # Step 3: PCA, kNN, Leiden res=0.5, UMAP
│   ├── 04_markers_and_annotate.py   # Step 4: markers, sweep, res=0.8 labels
│   └── run_pipeline.py              # CLI runner for src/scrna_pipeline.py
├── data/                            # Local-only .h5ad files (gitignored)
└── results/
    ├── qc_plots/
    ├── hvg_and_normalization_plots/
    ├── scrublet_plots/
    ├── clustering_and_umap_plots/
    ├── markers_and_annotation_plots/
    └── pipeline_smoke_test/
~~~

## Installation & Quickstart

### 1. Clone the repository
~~~bash
git clone https://github.com/ar1yan9-bio/pbmc3k-scrna-seq-scanpy.git
cd pbmc3k-scrna-seq-scanpy
~~~

### 2. Recreate the environment (recommended: conda-forge)
Using `environment.yml` installs precompiled binaries (`igraph=1.0.1`, `python-igraph=1.0.0`, `leidenalg=0.12.0`, `h5py=3.16.0`, `numba=0.68.1`) on **Python `3.14.11`** with **Scanpy `1.13.1`** and **AnnData `0.14.0`**.

~~~bash
micromamba env create -f environment.yml
micromamba activate scrna
~~~

*(Alternatively, `conda env create -f environment.yml` works the same way. `requirements.txt` is also included for pip-based setups.)*

### 3. Run the CLI pipeline

**Built-in demo (`pbmc3k` downloaded automatically by Scanpy):**
~~~bash
micromamba run -n scrna python scripts/run_pipeline.py \
  --demo pbmc3k \
  --output-dir results/demo_run
~~~

**Your own dataset (`.h5ad`, 10x `.h5`, or 10x MTX directory):**
~~~bash
micromamba run -n scrna python scripts/run_pipeline.py \
  --input path/to/your_data.h5ad \
  --species human \
  --resolution 0.8 \
  --output-dir results/custom_run
~~~

Run `python scripts/run_pipeline.py --help` for all flags (`--min-genes`, `--max-genes`, `--max-pct-mt`, `--min-cells`, `--n-top-genes`, `--n-pcs`, `--n-neighbors`, `--resolution`, `--doublet-rate`, `--doublet-threshold`, `--drop-doublets`, `--drop-aggregates`, `--skip-scrublet`).

### 4. Launch the Interactive Dashboard
~~~bash
micromamba run -n scrna streamlit run app.py
~~~

The Streamlit dashboard supports the built-in `pbmc3k` demo, `.h5ad` / 10x `.h5` / 10x MTX `.zip` uploads (200 MB cap), live QC / resolution / Scrublet / `platelet_min_log1p` controls, live gene UMAP exploration, and CSV / `.h5ad` downloads.

### 5. Run with Docker

**Build the image:**
~~~bash
docker build -t pbmc3k-scrna:latest .
~~~

**Launch the interactive dashboard** (then open `http://localhost:8501`):
~~~bash
docker run --rm -p 8501:8501 pbmc3k-scrna:latest
~~~

**Run the CLI pipeline with mounted host directories:**
Pass `--user "$(id -u):$(id -g)" -e HOME=/tmp -e NUMBA_CACHE_DIR=/tmp/numba` so the container reads host files cleanly and outputs remain owned by the host user.
~~~bash
mkdir -p results/docker_run
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e NUMBA_CACHE_DIR=/tmp/numba \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/results/docker_run:/out" \
  pbmc3k-scrna:latest \
  python scripts/run_pipeline.py --input /app/data/pbmc3k_raw.h5ad --output-dir /out
~~~

### Scanpy 1.13.1 / AnnData 0.14.0 Compatibility
`src/scrna_pipeline.py` uses `sc.pp.neighbors(..., use="obsm.X_pca")` for Scanpy `1.13.1` / AnnData `0.14.0` and passes `use_raw=False` to `sc.tl.rank_genes_groups` so marker testing reads `.X` even if an uploaded `.h5ad` has `.raw`.

## Limitations & Roadmap

- **Ambient RNA decontamination:** Public `pbmc3k` is a clean baseline dataset; larger clinical or solid-tissue cohorts generally benefit from background RNA correction (e.g., SoupX or CellBender) before normalization and clustering.
- **Rare-population doublet sensitivity:** Because Scrublet generates synthetic pairs proportionally to cell-type abundance, rare heterotypic aggregates (such as platelet–monocyte complexes) can be missed and should be audited alongside marker-based flags.
- **Future directions:**
  - Multi-sample batch integration (e.g., Harmony or scVI) alongside ambient RNA decontamination for multi-donor cohorts.

## References

- **Dataset:** 10x Genomics. *3k PBMCs from a Healthy Donor* (Cell Ranger 1.1.0, CC BY 4.0, published May 26, 2016). [10x Genomics](https://www.10xgenomics.com/datasets/3-k-pbm-cs-from-a-healthy-donor-1-standard-1-1-0) · [Scanpy docs](https://scanpy.scverse.org/en/latest/api/generated/scanpy.datasets.pbmc3k.html)
- **Chromium platform:** Zheng, G. X. Y., Terry, J. M., Belgrader, P., et al. (2017). Massively parallel digital transcriptional profiling of single cells. *Nature Communications*, 8(1), 14049. https://doi.org/10.1038/ncomms14049
- **Scanpy:** Wolf, F. A., Angerer, P., & Theis, F. J. (2018). SCANPY: large-scale single-cell gene expression data analysis. *Genome Biology*, 19(1), 15. https://doi.org/10.1186/s13059-017-1382-0
- **AnnData:** Virshup, I., Rybakov, S., Theis, F. J., Angerer, P., & Wolf, F. A. (2024). anndata: Access and store annotated data matrices. *Journal of Open Source Software*, 9(101), 4371. https://doi.org/10.21105/joss.04371
- **Seurat HVG (`flavor="seurat"`):** Satija, R., Farrell, J. A., Gennert, D., Schier, A. F., & Regev, A. (2015). Spatial reconstruction of single-cell gene expression data. *Nature Biotechnology*, 33(5), 495–502. https://doi.org/10.1038/nbt.3192
- **Scrublet:** Wolock, S. L., Lopez, R., & Klein, A. M. (2019). Scrublet: Computational Identification of Cell Doublets in Single-Cell Transcriptomic Data. *Cell Systems*, 8(4), 281–291.e9. https://doi.org/10.1016/j.cels.2018.11.005
- **Leiden:** Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports*, 9(1), 5233. https://doi.org/10.1038/s41598-019-41695-z
- **UMAP:** McInnes, L., Healy, J., Saul, N., & Großberger, L. (2018). UMAP: Uniform Manifold Approximation and Projection. *Journal of Open Source Software*, 3(29), 861. https://doi.org/10.21105/joss.00861 *(Companion preprint: McInnes, Healy, & Melville, [arXiv:1802.03426](https://arxiv.org/abs/1802.03426))*
- **SoupX:** Young, M. D., & Behjati, S. (2020). SoupX removes ambient RNA contamination from droplet-based single-cell RNA sequencing data. *GigaScience*, 9(12), giaa151. https://doi.org/10.1093/gigascience/giaa151
- **CellBender:** Fleming, S. J., Chaffin, M. D., Arduini, A., et al. (2023). Unsupervised removal of systematic background noise from droplet-based single-cell experiments using CellBender. *Nature Methods*, 20(9), 1323–1335. https://doi.org/10.1038/s41592-023-01943-7
