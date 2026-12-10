"""
Decision-and-reliability layer (Section 2, 3.7, Figure 2 of the report).

Nested gating:
    c = max_k P_k(ensemble)
    if c < OOD_THRESHOLD (0.50):          -> "Unknown waste"
    elif c < CONFIDENCE_THRESHOLD (0.60): -> "Uncertain"
    else: emit final label + reliability grade (High / Medium / Low)
        computed from Agreement (Eq. 11), Ambiguity Gap (Eq. 12),
        and Reliability Score R (Eq. 13).
"""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

import config


@dataclass
class FusionResult:
    status: str                      # "unknown" | "uncertain" | "classified"
    label: str = None
    confidence: float = 0.0
    agreement: float = None
    ambiguity_gap: float = None
    reliability_score: float = None
    reliability_grade: str = None    # "High" | "Medium" | "Low"
    per_backbone_labels: Dict[str, str] = field(default_factory=dict)
    ensemble_probs: List[float] = field(default_factory=list)


def ensemble_probabilities(per_backbone_probs: Dict[str, np.ndarray],
                            weights: Dict[str, float]) -> np.ndarray:
    """Weighted sum of per-backbone softmax vectors (Eq. 2), weights on simplex (Eq. 3)."""
    total = sum(weights.values())
    normalized = {k: v / total for k, v in weights.items()}
    ensemble = np.zeros_like(next(iter(per_backbone_probs.values())), dtype=float)
    for name, probs in per_backbone_probs.items():
        ensemble += normalized[name] * probs
    return ensemble


def agreement_score(per_backbone_probs: Dict[str, np.ndarray], ensemble_top1: int) -> float:
    """Eq. 11: fraction of backbones whose own top-1 matches the ensemble's top-1."""
    matches = sum(1 for probs in per_backbone_probs.values()
                  if int(np.argmax(probs)) == ensemble_top1)
    return matches / len(per_backbone_probs)


def ambiguity_gap(ensemble_probs: np.ndarray) -> float:
    """Eq. 12: margin between top-1 and top-2 ensembled probabilities."""
    sorted_probs = np.sort(ensemble_probs)[::-1]
    return float(sorted_probs[0] - sorted_probs[1])


def reliability_score(agreement: float, gap: float, confidence: float,
                       weights: dict = None) -> float:
    """Eq. 13: R = alpha*A + beta*Gap + gamma*c"""
    w = weights or config.RELIABILITY_WEIGHTS
    return w["alpha"] * agreement + w["beta"] * gap + w["gamma"] * confidence


def reliability_grade(score: float) -> str:
    bands = config.RELIABILITY_BANDS
    if score >= bands["high"]:
        return "High"
    if score >= bands["medium"]:
        return "Medium"
    return "Low"


def decision_fusion(per_backbone_probs: Dict[str, np.ndarray],
                     weights: Dict[str, float],
                     class_names: List[str] = None) -> FusionResult:
    """
    Full pipeline steps 6-10 of Section 4: gates -> decision fusion -> final output.
    per_backbone_probs: {"mobilenetv3": np.array([...6 probs...]), ...}
    """
    class_names = class_names or config.CLASS_NAMES
    ensemble_probs = ensemble_probabilities(per_backbone_probs, weights)
    c = float(np.max(ensemble_probs))
    top1_idx = int(np.argmax(ensemble_probs))

    per_backbone_labels = {
        name: class_names[int(np.argmax(probs))]
        for name, probs in per_backbone_probs.items()
    }

    # Gate 1: OOD (Eq. 10)
    if c < config.OOD_THRESHOLD:
        return FusionResult(status="unknown", confidence=c,
                             per_backbone_labels=per_backbone_labels,
                             ensemble_probs=ensemble_probs.tolist())

    # Gate 2: Confidence (Eq. 9)
    if c < config.CONFIDENCE_THRESHOLD:
        return FusionResult(status="uncertain", confidence=c,
                             per_backbone_labels=per_backbone_labels,
                             ensemble_probs=ensemble_probs.tolist())

    # Decision fusion (Eq. 11-13)
    A = agreement_score(per_backbone_probs, top1_idx)
    gap = ambiguity_gap(ensemble_probs)
    R = reliability_score(A, gap, c)
    grade = reliability_grade(R)

    return FusionResult(
        status="classified",
        label=class_names[top1_idx],
        confidence=c,
        agreement=A,
        ambiguity_gap=gap,
        reliability_score=R,
        reliability_grade=grade,
        per_backbone_labels=per_backbone_labels,
        ensemble_probs=ensemble_probs.tolist(),
    )
