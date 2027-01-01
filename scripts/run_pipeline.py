"""Command-line runner for the reusable scRNA-seq pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.scrna_pipeline import PipelineConfig, load_dataset, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Define CLI arguments for dataset loading and pipeline thresholds."""
    p = argparse.ArgumentParser(description="Run the reusable scRNA-seq analysis pipeline.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Path to .h5ad, 10x .h5, or 10x MTX directory.")
    src.add_argument("--demo", choices=["pbmc3k"], help="Built-in demo dataset.")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory for plots, CSVs, and processed.h5ad.")
    p.add_argument("--species", choices=["human", "mouse"], default="human")
    p.add_argument("--min-genes", type=int, default=200)
    p.add_argument("--max-genes", type=int, default=2500)
    p.add_argument("--max-pct-mt", type=float, default=5.0)
    p.add_argument("--min-cells", type=int, default=3)
    p.add_argument("--n-top-genes", type=int, default=2000)
    p.add_argument("--n-pcs", type=int, default=40)
    p.add_argument("--n-neighbors", type=int, default=10)
    p.add_argument("--resolution", type=float, default=0.8)
    p.add_argument("--doublet-rate", type=float, default=0.022)
    p.add_argument("--doublet-threshold", type=float, default=0.25)
    p.add_argument("--drop-doublets", action="store_true")
    p.add_argument("--drop-aggregates", action="store_true")
    p.add_argument("--skip-scrublet", action="store_true")
    return p


def main() -> None:
    """Parse flags, run the pipeline, and print a compact summary report."""
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = build_parser().parse_args()
    cfg = PipelineConfig(
        species=args.species,
        min_genes=args.min_genes,
        max_genes=args.max_genes,
        max_pct_mt=args.max_pct_mt,
        min_cells=args.min_cells,
        n_top_genes=args.n_top_genes,
        n_pcs=args.n_pcs,
        n_neighbors=args.n_neighbors,
        resolution=args.resolution,
        run_scrublet=not args.skip_scrublet,
        expected_doublet_rate=args.doublet_rate,
        doublet_threshold=args.doublet_threshold,
        drop_doublets=args.drop_doublets,
        drop_aggregates=args.drop_aggregates,
    )
    adata = load_dataset(input_path=args.input, demo=args.demo)
    adata, summary = run_pipeline(adata, cfg, output_dir=args.output_dir)

    qc, dbl, agg = summary["qc"], summary["scrublet"], summary["platelet_agg"]
    print("\n=== Pipeline Summary ===")
    print(f"Cells: {qc['cells_before']:,} -> {summary['n_cells_final']:,} | "
          f"Genes: {qc['genes_before']:,} -> {summary['n_genes_final']:,}")
    print(f"HVGs: {summary['n_hvgs']:,} | PCs used: {summary['n_pcs_used']} | Clusters: {summary['n_clusters']}")
    print(f"Scrublet: status={dbl['status']} | flagged={dbl['n_flagged']} | dropped={dbl['n_dropped']}")
    print(f"Platelet-myeloid agg: status={agg['status']} | flagged={agg['n_flagged']} | dropped={agg['n_dropped']}")
    print(f"Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
