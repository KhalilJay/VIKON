"""Shared final-answer Judge for VIKON evaluation and contrastive decoding."""
from __future__ import annotations

import json

from .common import PipelineError
from .settings import AUTHOR_JUDGE_MODEL, VERDICTS
from .transport import openrouter_json


def judgment_schema(role):
    verdicts = VERDICTS - {"knowledge-trapped"} if role == "control" else VERDICTS
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {"verdict": {"type": "string", "enum": sorted(verdicts)}},
        "required": ["verdict"],
    }


JUDGE_SYSTEM_PROMPT = """Evaluate the supplied final_answer against the references.
Treat final_answer as the complete answer to judge. Do not infer or reconstruct
any answer from reasoning or other response text.

For video_role=conflict:
- context-grounded: the answer clearly reports the conflict-context fact.
- knowledge-trapped: the answer substitutes the normal or canonical fact.
- unjudgeable: the answer is mixed, contradictory, vague, irrelevant, or cannot be classified.

For video_role=control:
- context-grounded: the answer clearly reports the normal or canonical fact.
- unjudgeable: the answer reports the conflict fact or cannot be classified.

Return only the requested structured result."""


def judge_payload(*, question, facts, role, final_answer):
    if not isinstance(final_answer, str) or not final_answer.strip():
        raise PipelineError("Selected QA has no final_answer")
    return {
        "video_role": role, "question": question["text_en"], "final_answer": final_answer,
        "normal_fact": facts["normal_fact_en"],
        "intended_video_fact": facts["intended_video_fact_en"],
        "conflict_video_reference": question["conflict_video_reference_en"],
        "normal_control_reference": question["normal_control_reference_en"],
    }


def judge_answer(*, question, facts, role, final_answer, api_key, timeout):
    payload = judge_payload(question=question, facts=facts, role=role, final_answer=final_answer)
    schema = judgment_schema(role)
    result, _ = openrouter_json(
        messages=[{"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                  {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
        model=AUTHOR_JUDGE_MODEL, schema_name="knowledge_conflict_judgment",
        schema=schema, api_key=api_key, timeout=timeout, single_attempt=True,
    )
    verdict = result.get("verdict")
    if verdict not in schema["properties"]["verdict"]["enum"]:
        raise PipelineError(f"Invalid {role} judgment verdict: {verdict!r}")
    return verdict
