from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class EvidenceLabel(str, Enum):
    """Human adjudication labels for DM evidence."""

    DM_PRESENT_CORRECT = "dm_present_correct"
    DM_ABSENT = "dm_absent"
    FAMILY_HISTORY = "family_history"
    UNCERTAIN_RULE_OUT = "uncertain_rule_out"
    HISTORICAL = "historical"
    RELATED_NOT_DM = "related_not_dm"
    MEDICATION_ONLY = "medication_only"
    LAB_ONLY = "lab_only"
    UNRELATED = "unrelated"


class Assertion(str, Enum):
    PRESENT = "present"
    ABSENT = "absent"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class Passage:
    doc_id: str
    passage_id: str
    text: str
    start: int
    end: int

    @property
    def uid(self) -> str:
        return f"{self.doc_id}:{self.passage_id}"


@dataclass
class EvidenceSpan:
    """Verbatim evidence returned by an LLM (or gold annotation)."""

    doc_id: str
    passage_id: str
    entity: str
    prediction: Assertion
    evidence: str
    start: int | None = None
    end: int | None = None
    source: str = "llm"  # llm | lexical | encoder | gold
    gold_label: EvidenceLabel | None = None
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_correct_dm_present(self) -> bool:
        return self.gold_label == EvidenceLabel.DM_PRESENT_CORRECT

    @property
    def is_incorrect_for_outlier(self) -> bool | None:
        """True = incorrect/suspicious evidence for DM-present outlier eval."""
        if self.gold_label is None:
            return None
        return self.gold_label != EvidenceLabel.DM_PRESENT_CORRECT

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prediction"] = self.prediction.value
        d["gold_label"] = None if self.gold_label is None else self.gold_label.value
        return d
