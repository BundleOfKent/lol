from __future__ import annotations

import re
from dataclasses import dataclass

from ..schema import Assertion, EvidenceLabel, EvidenceSpan, Passage


# High-recall DM lexical patterns (precision secondary).
DM_LEXICAL_TERMS = [
    r"\bdiabetes mellitus\b",
    r"\bdiabetes\b",
    r"\bdiabetic\b",
    r"\bT2DM\b",
    r"\bT1DM\b",
    r"\bDM2\b",
    r"\bDM\b",
    r"\bmetformin\b",
    r"\binsulin\b",
    r"\bHbA1c\b",
    r"\bA1c\b",
    r"\bhyperglycemia\b",
]

DM_LEXICAL_RE = re.compile("|".join(DM_LEXICAL_TERMS), re.IGNORECASE)

__all__ = [
    "DM_LEXICAL_TERMS",
    "DM_LEXICAL_RE",
    "lexical_retrieve",
    "load_corpus",
    "split_sentences",
]


@dataclass(frozen=True)
class SyntheticDocument:
    doc_id: str
    text: str


def _docs() -> list[SyntheticDocument]:
    """Synthetic clinical notes with labeled DM evidence patterns (no PHI)."""
    return [
        SyntheticDocument(
            "d01",
            "Patient is a 62-year-old male with known diabetes mellitus type 2 treated with metformin. "
            "Blood pressure is controlled on lisinopril.",
        ),
        SyntheticDocument(
            "d02",
            "Past medical history notable for hypertension and type 2 diabetes mellitus. "
            "He denies chest pain today.",
        ),
        SyntheticDocument(
            "d03",
            "Assessment: T2DM, currently managed with insulin glargine and dietary counseling. "
            "Follow-up in endocrinology clinic.",
        ),
        SyntheticDocument(
            "d04",
            "The patient has longstanding DM2 with diabetic nephropathy. "
            "Creatinine is stable.",
        ),
        SyntheticDocument(
            "d05",
            "Diabetes mellitus diagnosed in 2015; A1c today is 7.2%. "
            "Continue current regimen.",
        ),
        SyntheticDocument(
            "d06",
            "She reports good glycemic control of her diabetes. "
            "No recent hypoglycemic episodes.",
        ),
        SyntheticDocument(
            "d07",
            "Active problem list includes obesity, OSA, and diabetes mellitus. "
            "Encouraged lifestyle modification.",
        ),
        SyntheticDocument(
            "d08",
            "Hospital course complicated by hyperglycemia in setting of known diabetes. "
            "Insulin drip discontinued.",
        ),
        SyntheticDocument(
            "d09",
            "Patient with poorly controlled diabetes mellitus presenting with polyuria. "
            "Started on basal-bolus insulin.",
        ),
        SyntheticDocument(
            "d10",
            "History of gestational diabetes; now with adult-onset diabetes mellitus on metformin. "
            "Weight loss advised.",
        ),
        SyntheticDocument(
            "d11",
            "Chronic medical conditions: CAD, CKD stage 3, and type II diabetes. "
            "Seen by nephrology.",
        ),
        SyntheticDocument(
            "d12",
            "Known diabetic on oral agents; no insulin at home. "
            "Foot exam without ulcers.",
        ),
        SyntheticDocument(
            "d13",
            "DM managed by PCP with metformin 1000 mg BID. "
            "Last ophthalmology exam normal.",
        ),
        SyntheticDocument(
            "d14",
            "The patient continues treatment for diabetes mellitus type 2. "
            "Education provided regarding sick-day rules.",
        ),
        SyntheticDocument(
            "d15",
            "Impression: uncontrolled T2DM with recent medication nonadherence. "
            "Restart metformin and add SGLT2 inhibitor.",
        ),
        # Correct historical-but-still-present style (kept as correct present for pilot)
        SyntheticDocument(
            "d16",
            "Longstanding history of diabetes mellitus, currently on metformin and empagliflozin. "
            "No acute distress.",
        ),
        SyntheticDocument(
            "d17",
            "PMH: hypertension, hyperlipidemia, diabetes mellitus type 2. "
            "Allergies: NKDA.",
        ),
        SyntheticDocument(
            "d18",
            "He has insulin-dependent diabetes mellitus with prior DKA admissions. "
            "Glucose monitoring reviewed.",
        ),
        SyntheticDocument(
            "d19",
            "Discharge diagnoses include pneumonia and diabetes mellitus type 2. "
            "Home medications resumed.",
        ),
        SyntheticDocument(
            "d20",
            "Outpatient note: diabetes mellitus stable; A1c 6.8%. "
            "Continue current therapy.",
        ),
        SyntheticDocument(
            "d21",
            "Patient with DM2 and peripheral neuropathy reports tingling in feet. "
            "Gabapentin continued.",
        ),
        SyntheticDocument(
            "d22",
            "Endocrine history positive for type 2 diabetes mellitus treated with metformin. "
            "No thyroid disease.",
        ),
        SyntheticDocument(
            "d23",
            "She is a known diabetic presenting for routine follow-up. "
            "Vaccinations updated.",
        ),
        SyntheticDocument(
            "d24",
            "Problem list: asthma, GERD, diabetes mellitus. "
            "Refills provided.",
        ),
        SyntheticDocument(
            "d25",
            "New diagnosis of diabetes mellitus based on fasting glucose and symptoms. "
            "Metformin initiated.",
        ),
        SyntheticDocument(
            "d26",
            "Patient has diabetes mellitus complicated by retinopathy. "
            "Ophthalmology referral placed.",
        ),
        SyntheticDocument(
            "d27",
            "T2DM with recent A1c 8.1%; intensify therapy. "
            "Dietician consulted.",
        ),
        SyntheticDocument(
            "d28",
            "Diabetes mellitus type 2, diet-controlled previously, now requiring medication. "
            "Counseling documented.",
        ),
        SyntheticDocument(
            "d29",
            "Admitted with cellulitis; background of diabetes mellitus on metformin. "
            "Wound care arranged.",
        ),
        SyntheticDocument(
            "d30",
            "Stable chronic illnesses include hypertension and diabetes mellitus type II. "
            "Annual labs ordered.",
        ),
        # Suspicious / incorrect patterns for outlier eval
        SyntheticDocument(
            "d31",
            "No history of diabetes mellitus. Lipid panel is pending. "
            "Encourage exercise.",
        ),
        SyntheticDocument(
            "d32",
            "Father has diabetes mellitus. Patient himself denies polyuria or polydipsia. "
            "Screening labs ordered.",
        ),
        SyntheticDocument(
            "d33",
            "Rule out diabetes mellitus. Differential also includes UTI. "
            "Await fasting glucose.",
        ),
        SyntheticDocument(
            "d34",
            "Family history significant for diabetes in mother and brother. "
            "Patient is nondiabetic.",
        ),
        SyntheticDocument(
            "d35",
            "Concern for possible diabetes mellitus; diagnosis not yet confirmed. "
            "OGTT scheduled.",
        ),
        SyntheticDocument(
            "d36",
            "Patient denies diabetes mellitus or hyperglycemia. "
            "BMI is 31.",
        ),
        SyntheticDocument(
            "d37",
            "Metformin listed on home medications for PCOS, not diabetes. "
            "Gynecology follow-up.",
        ),
        SyntheticDocument(
            "d38",
            "HbA1c 5.2% without diagnosis of diabetes. "
            "Routine health maintenance.",
        ),
        SyntheticDocument(
            "d39",
            "Pre-diabetes discussed; not meeting criteria for diabetes mellitus. "
            "Lifestyle counseling given.",
        ),
        SyntheticDocument(
            "d40",
            "Knee osteoarthritis with limited mobility. No endocrine diagnoses. "
            "Physical therapy referral.",
        ),
        SyntheticDocument(
            "d41",
            "History of gestational diabetes only; no current diabetes mellitus. "
            "Postpartum glucose normal.",
        ),
        SyntheticDocument(
            "d42",
            "Steroid-induced hyperglycemia without established diabetes mellitus. "
            "Monitor glucose while on prednisone.",
        ),
        SyntheticDocument(
            "d43",
            "Question of diabetes mellitus raised by outside hospital; records unavailable. "
            "Cannot confirm diagnosis today.",
        ),
        SyntheticDocument(
            "d44",
            "Brother recently diagnosed with type 2 diabetes mellitus. "
            "Patient requests screening.",
        ),
        SyntheticDocument(
            "d45",
            "Negative review of systems for diabetes symptoms. "
            "Continue current antihypertensives.",
        ),
        # Extra correct patterns for enrichment / retrieval
        SyntheticDocument(
            "d46",
            "Secondary assessment: diabetes mellitus with suboptimal control. "
            "Adjust basal insulin upward.",
        ),
        SyntheticDocument(
            "d47",
            "The patient reports living with diabetes for twenty years. "
            "Uses continuous glucose monitoring.",
        ),
        SyntheticDocument(
            "d48",
            "Non-DM note about pneumonia and cough. Afebrile. "
            "Chest x-ray pending.",
        ),
        SyntheticDocument(
            "d49",
            "Diabetes mellitus type 1 since childhood, on insulin pump. "
            "Carb counting reviewed.",
        ),
        SyntheticDocument(
            "d50",
            "Chart review confirms diabetes mellitus on problem list. "
            "Med reconciliation completed.",
        ),
    ]


# Gold spans: (doc_id, evidence substring, label, llm_prediction)
_GOLD: list[tuple[str, str, EvidenceLabel, Assertion]] = [
    ("d01", "known diabetes mellitus type 2 treated with metformin", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d02", "type 2 diabetes mellitus", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d03", "T2DM, currently managed with insulin glargine", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d04", "longstanding DM2 with diabetic nephropathy", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d05", "Diabetes mellitus diagnosed in 2015", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d06", "good glycemic control of her diabetes", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d07", "obesity, OSA, and diabetes mellitus", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d08", "hyperglycemia in setting of known diabetes", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d09", "poorly controlled diabetes mellitus presenting with polyuria", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d10", "adult-onset diabetes mellitus on metformin", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d11", "CAD, CKD stage 3, and type II diabetes", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d12", "Known diabetic on oral agents", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d13", "DM managed by PCP with metformin 1000 mg BID", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d14", "continues treatment for diabetes mellitus type 2", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d15", "uncontrolled T2DM with recent medication nonadherence", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d16", "Longstanding history of diabetes mellitus, currently on metformin", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d17", "hypertension, hyperlipidemia, diabetes mellitus type 2", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d18", "insulin-dependent diabetes mellitus with prior DKA admissions", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d19", "pneumonia and diabetes mellitus type 2", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d20", "diabetes mellitus stable; A1c 6.8%", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d21", "DM2 and peripheral neuropathy", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d22", "type 2 diabetes mellitus treated with metformin", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d23", "known diabetic presenting for routine follow-up", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d24", "asthma, GERD, diabetes mellitus", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d25", "New diagnosis of diabetes mellitus based on fasting glucose", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d26", "diabetes mellitus complicated by retinopathy", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d27", "T2DM with recent A1c 8.1%", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d28", "Diabetes mellitus type 2, diet-controlled previously", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d29", "background of diabetes mellitus on metformin", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d30", "hypertension and diabetes mellitus type II", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    # Incorrect LLM extractions (entity predicted present with bad evidence)
    ("d31", "No history of diabetes mellitus", EvidenceLabel.DM_ABSENT, Assertion.PRESENT),
    ("d32", "Father has diabetes mellitus", EvidenceLabel.FAMILY_HISTORY, Assertion.PRESENT),
    ("d33", "Rule out diabetes mellitus", EvidenceLabel.UNCERTAIN_RULE_OUT, Assertion.PRESENT),
    ("d34", "Family history significant for diabetes in mother and brother", EvidenceLabel.FAMILY_HISTORY, Assertion.PRESENT),
    ("d35", "Concern for possible diabetes mellitus; diagnosis not yet confirmed", EvidenceLabel.UNCERTAIN_RULE_OUT, Assertion.PRESENT),
    ("d36", "Patient denies diabetes mellitus or hyperglycemia", EvidenceLabel.DM_ABSENT, Assertion.PRESENT),
    ("d37", "Metformin listed on home medications for PCOS, not diabetes", EvidenceLabel.MEDICATION_ONLY, Assertion.PRESENT),
    ("d38", "HbA1c 5.2% without diagnosis of diabetes", EvidenceLabel.LAB_ONLY, Assertion.PRESENT),
    ("d39", "not meeting criteria for diabetes mellitus", EvidenceLabel.RELATED_NOT_DM, Assertion.PRESENT),
    ("d40", "Knee osteoarthritis with limited mobility", EvidenceLabel.UNRELATED, Assertion.PRESENT),
    ("d41", "History of gestational diabetes only; no current diabetes mellitus", EvidenceLabel.HISTORICAL, Assertion.PRESENT),
    ("d42", "Steroid-induced hyperglycemia without established diabetes mellitus", EvidenceLabel.RELATED_NOT_DM, Assertion.PRESENT),
    ("d43", "Question of diabetes mellitus raised by outside hospital", EvidenceLabel.UNCERTAIN_RULE_OUT, Assertion.PRESENT),
    ("d44", "Brother recently diagnosed with type 2 diabetes mellitus", EvidenceLabel.FAMILY_HISTORY, Assertion.PRESENT),
    ("d45", "Negative review of systems for diabetes symptoms", EvidenceLabel.DM_ABSENT, Assertion.PRESENT),
    ("d46", "diabetes mellitus with suboptimal control", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d47", "living with diabetes for twenty years", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d49", "Diabetes mellitus type 1 since childhood, on insulin pump", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
    ("d50", "confirms diabetes mellitus on problem list", EvidenceLabel.DM_PRESENT_CORRECT, Assertion.PRESENT),
]


def split_sentences(doc_id: str, text: str) -> list[Passage]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    passages: list[Passage] = []
    cursor = 0
    for i, sent in enumerate(parts):
        start = text.find(sent, cursor)
        if start < 0:
            start = cursor
        end = start + len(sent)
        passages.append(
            Passage(
                doc_id=doc_id,
                passage_id=f"s{i}",
                text=sent,
                start=start,
                end=end,
            )
        )
        cursor = end
    return passages


def load_corpus() -> tuple[list[Passage], list[EvidenceSpan], list[EvidenceSpan]]:
    """
    Returns:
      passages: all sentence passages
      reference_dm: ~30 validated DM-positive spans (reference cluster)
      llm_evidence: LLM-returned evidence including correct + incorrect
    """
    docs = {d.doc_id: d for d in _docs()}
    passages: list[Passage] = []
    for d in _docs():
        passages.extend(split_sentences(d.doc_id, d.text))

    all_gold: list[EvidenceSpan] = []
    for doc_id, evidence, label, pred in _GOLD:
        text = docs[doc_id].text
        start = text.lower().find(evidence.lower())
        end = start + len(evidence) if start >= 0 else None
        start = start if start >= 0 else None
        # verify verbatim when offsets exist
        if start is not None and end is not None:
            assert text[start:end].lower() == evidence.lower()
        all_gold.append(
            EvidenceSpan(
                doc_id=doc_id,
                passage_id="gold",
                entity="Diabetes mellitus",
                prediction=pred,
                evidence=evidence,
                start=start,
                end=end,
                source="gold",
                gold_label=label,
            )
        )

    reference_dm = [e for e in all_gold if e.is_correct_dm_present][:30]
    # Simulated LLM outputs: all adjudicated gold spans predicted present
    llm_evidence = [
        EvidenceSpan(
            doc_id=e.doc_id,
            passage_id=e.passage_id,
            entity=e.entity,
            prediction=Assertion.PRESENT,
            evidence=e.evidence,
            start=e.start,
            end=e.end,
            source="llm",
            gold_label=e.gold_label,
            notes="synthetic LLM extraction",
        )
        for e in all_gold
        if e.prediction == Assertion.PRESENT or e.gold_label != EvidenceLabel.DM_PRESENT_CORRECT
    ]
    # Ensure incorrect examples are included even if prediction was marked present in gold table
    return passages, reference_dm, llm_evidence


def lexical_retrieve(passages: list[Passage]) -> list[EvidenceSpan]:
    hits: list[EvidenceSpan] = []
    for p in passages:
        if DM_LEXICAL_RE.search(p.text):
            hits.append(
                EvidenceSpan(
                    doc_id=p.doc_id,
                    passage_id=p.passage_id,
                    entity="Diabetes mellitus",
                    prediction=Assertion.PRESENT,
                    evidence=p.text,
                    start=p.start,
                    end=p.end,
                    source="lexical",
                )
            )
    return hits
