from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import run_pilot


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DM evidence outlier pilot: encoder + Mahalanobis ranking",
    )
    p.add_argument(
        "--model",
        default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        help="HF encoder name (PubMedBERT/BiomedBERT or ClinicalBERT)",
    )
    p.add_argument(
        "--clinicalbert",
        action="store_true",
        help="Shortcut for emilyalsentzer/Bio_ClinicalBERT",
    )
    p.add_argument("--pca-dim", type=int, default=8)
    p.add_argument("--reference-size", type=int, default=30)
    p.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    p.add_argument(
        "--hash-embeddings",
        action="store_true",
        help="Force deterministic hash embeddings (offline/CI)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/pilot"),
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    model = "emilyalsentzer/Bio_ClinicalBERT" if args.clinicalbert else args.model
    result = run_pilot(
        model_name=model,
        n_components=args.pca_dim,
        prefer_transformer=not args.hash_embeddings,
        output_dir=args.output_dir,
        reference_size=args.reference_size,
        pooling=args.pooling,
    )
    print(f"Encoder backend: {result.encoder_backend}")
    print(f"Model: {result.model_name}")
    print(result.metrics_table.to_string(index=False))
    print(f"\nWrote artifacts to {args.output_dir}")
    print(json.dumps({k: v for k, v in result.retrieval_summary.items() if k != "top_encoder_retrieval"}, indent=2))


if __name__ == "__main__":
    main()
