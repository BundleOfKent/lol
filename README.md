# Encoder-based Evidence Outlier Detection (DM pilot)

Proof-of-concept for ranking clinical LLM **evidence spans** from typical → suspicious using encoder embeddings + **Mahalanobis distance**, following Podolskiy et al. (AAAI 2021; [arXiv:2101.03777](https://arxiv.org/abs/2101.03777)).

**Pilot entity:** Diabetes mellitus (DM).

## Research questions

1. Can encoder-geometry outlier scores separate incorrect LLM evidence from validated DM-positive evidence using only a small reference set (~30 spans)?
2. Can the same reference cluster retrieve DM evidence the LLM missed when applied to the full corpus?

**Key principle:** the LLM proposes evidence; it must not define the complete universe of evidence. Combine LLM extraction, lexical retrieval, encoder retrieval, and human adjudication.

## Pipeline

```text
Clinical documents (synthetic pilot corpus)
      ↓
LLM entity + VERBATIM evidence  ∪  lexical  ∪  encoder retrieval
      ↓
human adjudication (pre-labeled in synthetic data)
      ↓
PubMedBERT / ClinicalBERT (or offline hash embeddings)
      ↓
PCA (≈5–10D) + Ledoit–Wolf covariance
      ↓
Mahalanobis score vs validated DM-positive cluster
      ↓
rank evidence: typical → suspicious
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Offline smoke run (deterministic hash embeddings; no HF download)
evidence-outlier-pilot --hash-embeddings --output-dir artifacts/pilot

# Real encoders (downloads weights)
evidence-outlier-pilot --output-dir artifacts/pilot_pubmedbert
evidence-outlier-pilot --clinicalbert --output-dir artifacts/pilot_clinicalbert

pytest -q
```

## What is implemented

| Component | Location |
| --- | --- |
| Evidence / passage schema | `src/evidence_outlier/schema.py` |
| Synthetic DM corpus + lexical patterns | `src/evidence_outlier/data/synthetic_dm.py` |
| PubMedBERT / ClinicalBERT + hash fallback | `src/evidence_outlier/embeddings.py` |
| PCA + shrinkage Mahalanobis | `src/evidence_outlier/mahalanobis.py` |
| Cosine / kNN / LOF / Isolation Forest | `src/evidence_outlier/baselines.py` |
| AUROC, AUPRC, Recall@1/5/10% | `src/evidence_outlier/metrics.py` |
| End-to-end pilot + learning curve | `src/evidence_outlier/pipeline.py` |

### Synthetic adjudication strata

Correct DM-present evidence vs incorrect strata: negation/absence, family history, rule-out/uncertain, historical-only, medication-only, lab-only, related-not-DM, unrelated.

Evidence is **verbatim** substrings of the source note (offsets verified).

### Outputs (`artifacts/…`)

- `metrics.csv` — method comparison
- `ranked_llm_evidence.csv` — LLM evidence sorted by Mahalanobis (suspicious first)
- `encoder_retrieval.csv` — all passages ranked by cosine to DM centroid
- `learning_curve.csv` — n ∈ {5,10,20,30} reference sizes
- `summary.json` — run metadata

## Design notes (from the plan)

- Do **not** estimate a full 768-D covariance from 30 examples; use **PCA + Ledoit–Wolf**.
- Also report **relative Mahalanobis** (class MD − background MD) using non-DM passages as background.
- First pilot focuses on **DM-positive outlier ranking**, not a hard threshold.
- Fine-tuning and exhaustive gold-recall on a document subset are **later** experiments; pretrained (or hash) encoder is the first condition.
- Hash embeddings exist only so CI/offline runs exercise the pipeline; scientific claims require PubMedBERT/ClinicalBERT.

## Synthetic pilot observation (BiomedBERT)

On the bundled synthetic set, **kNN distance** strongly ranks incorrect evidence (AUROC ≈ 0.95), while **plain Mahalanobis** can invert because negation/family-history spans still contain “diabetes …” and sit near the DM centroid, whereas correct evidence is lexically more diverse. This matches the plan’s warning that pretrained encoders may not separate assertion/negation — and is exactly why the pretrained vs fine-tuned comparison matters.

## Next steps

1. Swap synthetic notes for de-identified clinical text + real LLM extractions.
2. Human-validate ~30 DM-positive spans; rebuild the reference cluster.
3. Compare pretrained vs fine-tuned encoders.
4. Run gold-standard recall on a random document subset: `Recall(LLM ∪ lexical ∪ encoder)`.
5. Iterate bootstrapping: review top encoder hits → add new patterns → refit.
