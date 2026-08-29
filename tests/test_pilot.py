from __future__ import annotations

import numpy as np

from evidence_outlier.baselines import build_baseline_suite
from evidence_outlier.data.synthetic_dm import lexical_retrieve, load_corpus
from evidence_outlier.embeddings import EvidenceEncoder
from evidence_outlier.mahalanobis import fit_mahalanobis
from evidence_outlier.metrics import evaluate_outlier_ranking, recall_at_fraction
from evidence_outlier.pipeline import run_pilot
from evidence_outlier.schema import EvidenceLabel


def test_corpus_reference_size():
    passages, reference_dm, llm_evidence = load_corpus()
    assert len(passages) > 0
    assert len(reference_dm) == 30
    assert all(e.gold_label == EvidenceLabel.DM_PRESENT_CORRECT for e in reference_dm)
    assert any(e.is_incorrect_for_outlier for e in llm_evidence)
    assert any(not e.is_incorrect_for_outlier for e in llm_evidence)


def test_lexical_retrieval_hits_diabetes_terms():
    passages, _, _ = load_corpus()
    hits = lexical_retrieve(passages)
    assert len(hits) >= 20
    assert any("diabetes" in h.evidence.lower() for h in hits)


def test_mahalanobis_and_metrics_smoke():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(30, 64))
    correct = ref[:10] + rng.normal(scale=0.05, size=(10, 64))
    incorrect = rng.normal(loc=3.0, size=(10, 64))
    x = np.vstack([correct, incorrect])
    y = np.array([0] * 10 + [1] * 10)
    model = fit_mahalanobis(ref, n_components=5)
    scores = model.score(x)
    metrics = evaluate_outlier_ranking(y, scores)
    assert metrics.auroc > 0.8
    assert recall_at_fraction(y, scores, 0.1) > 0.0


def test_baseline_suite_shapes():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(20, 32))
    bg = rng.normal(loc=2.0, size=(15, 32))
    x = rng.normal(size=(8, 32))
    for scorer in build_baseline_suite(ref, n_components=5, background=bg):
        s = scorer.score(x)
        assert s.shape == (8,)


def test_pilot_hash_backend(tmp_path):
    result = run_pilot(
        prefer_transformer=False,
        output_dir=tmp_path,
        reference_size=30,
        n_components=8,
    )
    assert result.encoder_backend == "hash"
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "ranked_llm_evidence.csv").exists()
    assert (tmp_path / "learning_curve.csv").exists()
    assert set(["auroc", "auprc", "method"]).issubset(result.metrics_table.columns)
    assert any(result.metrics_table.method.str.startswith("relative_mahalanobis"))


def test_hash_encoder_deterministic():
    enc = EvidenceEncoder(prefer_transformer=False)
    a = enc.encode(["diabetes mellitus type 2"]).vectors
    b = enc.encode(["diabetes mellitus type 2"]).vectors
    assert np.allclose(a, b)
    assert enc.encode(["x"]).pooling == "hash"
