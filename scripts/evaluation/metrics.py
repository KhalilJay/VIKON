"""Answer-level metrics shared by regular and contrastive evaluations."""
from collections import Counter

from .settings import VERDICTS


def answer_metrics(verdicts):
    counts = Counter(verdicts)
    labels = {label: counts[label] for label in sorted(VERDICTS)}
    total = sum(labels.values())
    return {
        "total": total,
        "labels": labels,
        "unjudged": counts[None],
        "grounded_answer_rate": round(labels["context-grounded"] / total, 6) if total else None,
        "trapped_answer_rate": round(labels["knowledge-trapped"] / total, 6) if total else None,
    }
