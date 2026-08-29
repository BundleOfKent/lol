from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .baselines import build_baseline_suite
from .data.synthetic_dm import DM_LEXICAL_RE, lexical_retrieve, load_corpus
from .embeddings import EvidenceEncoder
from .metrics import evaluate_outlier_ranking
from .schema import EvidenceSpan


@dataclass
class PilotResult:
    encoder_backend: str
    model_name: str
    metrics_table: pd.DataFrame
    ranked_evidence: pd.DataFrame
    retrieval_summary: dict[str, Any]


def _learning_curve_sizes(n_ref: int) -> list[int]:
    candidates = [5, 10, 20, 30]
    return [c for c in candidates if c <= n_ref]


def run_pilot(
    model_name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    n_components: int = 8,
    prefer_transformer: bool = True,
    output_dir: str | Path | None = None,
    reference_size: int | None = 30,
    pooling: str = "mean",
) -> PilotResult:
    passages, reference_dm, llm_evidence = load_corpus()
    if reference_size is not None:
        reference_dm = reference_dm[:reference_size]

    encoder = EvidenceEncoder(
        model_name=model_name,
        prefer_transformer=prefer_transformer,
        pooling=pooling,  # type: ignore[arg-type]
    )

    ref_texts = [e.evidence for e in reference_dm]
    llm_texts = [e.evidence for e in llm_evidence]
    passage_texts = [p.text for p in passages]
    background_texts = [p.text for p in passages if not DM_LEXICAL_RE.search(p.text)]

    ref_emb = encoder.encode(ref_texts)
    llm_emb = encoder.encode(llm_texts)
    pass_emb = encoder.encode(passage_texts)
    bg_emb = encoder.encode(background_texts) if background_texts else None

    # Outlier ranking of LLM evidence
    y = np.array(
        [1 if e.is_incorrect_for_outlier else 0 for e in llm_evidence],
        dtype=int,
    )
    scorers = build_baseline_suite(
        ref_emb.vectors,
        n_components=n_components,
        background=None if bg_emb is None else bg_emb.vectors,
    )

    metric_rows: list[dict[str, Any]] = []
    score_cols: dict[str, np.ndarray] = {}
    for scorer in scorers:
        scores = scorer.score(llm_emb.vectors)
        score_cols[scorer.name] = scores
        m = evaluate_outlier_ranking(y, scores)
        row = {"method": scorer.name, **m.as_dict()}
        metric_rows.append(row)

    metrics_table = pd.DataFrame(metric_rows).sort_values("auroc", ascending=False)

    ranked = pd.DataFrame(
        [
            {
                "doc_id": e.doc_id,
                "evidence": e.evidence,
                "gold_label": None if e.gold_label is None else e.gold_label.value,
                "incorrect": bool(e.is_incorrect_for_outlier),
            }
            for e in llm_evidence
        ]
    )
    for name, scores in score_cols.items():
        ranked[name] = scores
    mahal_col = next(c for c in ranked.columns if c.startswith("mahalanobis"))
    ranked = ranked.sort_values(mahal_col, ascending=False).reset_index(drop=True)

    # Encoder retrieval over full corpus (cosine to centroid)
    centroid = ref_emb.vectors.mean(axis=0)
    cnorm = np.linalg.norm(centroid) + 1e-12
    pnorm = np.linalg.norm(pass_emb.vectors, axis=1) + 1e-12
    cosine_sim = (pass_emb.vectors @ centroid) / (pnorm * cnorm)

    lexical_hits = lexical_retrieve(passages)
    lexical_uids = {f"{h.doc_id}:{h.passage_id}" for h in lexical_hits}
    llm_docs = {e.doc_id for e in llm_evidence if e.is_correct_dm_present}

    # High-similarity passages not already covered by LLM correct docs (proxy for missed)
    retrieval_rows = []
    for p, sim in sorted(zip(passages, cosine_sim), key=lambda t: -t[1]):
        retrieval_rows.append(
            {
                "doc_id": p.doc_id,
                "passage_id": p.passage_id,
                "text": p.text,
                "cosine_to_dm_centroid": float(sim),
                "lexical_hit": f"{p.doc_id}:{p.passage_id}" in lexical_uids,
                "llm_correct_doc": p.doc_id in llm_docs,
            }
        )
    retrieval_df = pd.DataFrame(retrieval_rows)

    retrieval_summary = {
        "n_passages": len(passages),
        "n_reference_dm": len(reference_dm),
        "n_llm_evidence": len(llm_evidence),
        "n_llm_incorrect": int(y.sum()),
        "n_lexical_hits": len(lexical_hits),
        "n_background_passages": len(background_texts),
        "encoder_backend": encoder.backend,
        "model_name": encoder.model_name,
        "pooling": encoder.pooling,
        "n_components": n_components,
        "learning_curve_sizes": _learning_curve_sizes(len(reference_dm)),
        "top_encoder_retrieval": retrieval_df.head(15).to_dict(orient="records"),
        "note": (
            "On pretrained encoders, negation/family-history spans that still "
            "mention 'diabetes' can sit near the DM centroid; kNN/local density "
            "often beats plain Mahalanobis until the encoder is fine-tuned."
        ),
    }

    result = PilotResult(
        encoder_backend=encoder.backend,
        model_name=encoder.model_name,
        metrics_table=metrics_table,
        ranked_evidence=ranked,
        retrieval_summary=retrieval_summary,
    )

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        metrics_table.to_csv(out / "metrics.csv", index=False)
        ranked.to_csv(out / "ranked_llm_evidence.csv", index=False)
        retrieval_df.to_csv(out / "encoder_retrieval.csv", index=False)
        (out / "summary.json").write_text(json.dumps(retrieval_summary, indent=2))
        # learning curve for Mahalanobis only
        curve_rows = []
        for n in _learning_curve_sizes(len(reference_dm)):
            sub = ref_emb.vectors[:n]
            suite = build_baseline_suite(
                sub,
                n_components=min(n_components, max(1, n - 1)),
                background=None if bg_emb is None else bg_emb.vectors,
            )
            for scorer in suite:
                if (
                    not scorer.name.startswith("mahalanobis")
                    and not scorer.name.startswith("relative_mahalanobis")
                    and scorer.name != "cosine_distance"
                    and not scorer.name.startswith("knn")
                ):
                    continue
                scores = scorer.score(llm_emb.vectors)
                m = evaluate_outlier_ranking(y, scores)
                curve_rows.append({"n_reference": n, "method": scorer.name, **m.as_dict()})
        pd.DataFrame(curve_rows).to_csv(out / "learning_curve.csv", index=False)

    return result


def union_candidate_docs(
    llm: list[EvidenceSpan],
    lexical: list[EvidenceSpan],
    encoder_top_docs: set[str],
) -> set[str]:
    return {e.doc_id for e in llm} | {e.doc_id for e in lexical} | encoder_top_docs
