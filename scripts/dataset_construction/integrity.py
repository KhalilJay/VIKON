"""Shared selection and content provenance for QA, judging and reports."""
from __future__ import annotations

from pathlib import Path

from evaluation.common import PipelineError, digest, video_case_context
from evaluation.paths import require_outside_published_data
from .evidence import description_source_hash, observed_summary, video_sha256
from .paths import resolve_video_path
from .result_metadata import qa_result_input_mode


MATH_GROUP = "mathematics_algorithm_conflicts"


def question_content(question: dict | None) -> dict | None:
    """Runtime answers must never change the identity of a question/reference."""
    if question is None:
        return None
    return {key: value for key, value in question.items()
            if key not in {"question_only_results", "filter_results", "baseline_results"}}


def video_selected(video: dict, input_mode: str) -> bool:
    return (video["role"] == ("control" if input_mode == "control" else "conflict")
            and (input_mode == "description" or video["status"] == "ready"))


def description_is_current(video: dict) -> bool:
    description = video.get("description")
    if not isinstance(description, dict):
        return False
    if description.get("source_sha256") != description_source_hash(video):
        return False
    if description.get("source") == "video":
        obs = video["video_observation"]
        return description.get("context_en") == obs.get("context_en", obs["summary_en"])
    return True


def qa_fingerprint(case: dict, video: dict, question: dict, input_mode: str,
                   prefix: bool | None = None, *, based: bool = False) -> str:
    context = video_case_context(case, video)
    if input_mode == "video":
        observed_summary(video)
        content = video_sha256(video)
    else:
        if not description_is_current(video):
            raise PipelineError(f"Context is stale for {case['case_id']}/{video['video_id']}. Run description again.")
        content = video["description"]["context_en"]
    payload = {"version": 1, "input": input_mode, "content": content,
               "question": question["text_en"], "question_id": question["question_id"],
               "title": context["title"].split(":", 1)[0].strip() if prefix else None}
    if based:
        payload["based"] = True
    return digest(payload)


def current_question(case: dict, video: dict, result: dict) -> dict | None:
    return next((q for q in video_case_context(case, video)["questions"]
                 if q["question_id"] == result.get("question_id")), None)


def qa_is_current(case: dict, video: dict, result: dict) -> bool:
    question = current_question(case, video, result)
    if question is None or result.get("question") != question["text_en"]:
        return False
    mode = qa_result_input_mode(result)
    if mode == "video" and video["status"] != "ready":
        return False
    try:
        if mode == "video":
            resolve_video_path(video["local_path"], must_exist=True)
            observed_summary(video)
        if mode == "description" and (not description_is_current(video)
                or result.get("context_text_en") != video["description"]["context_en"]):
            return False
        if result.get("input_fingerprint"):
            return result["input_fingerprint"] == qa_fingerprint(
                case, video, question, mode, result.get("work_title_prefix"),
                based=result.get("based", False))
        # Never certify legacy math results lacking a binding to their inputs.
        return MATH_GROUP not in Path(video["local_path"]).parts
    except (PipelineError, OSError):
        return False


def judgment_fingerprint(case: dict, video: dict, result: dict) -> str:
    context = video_case_context(case, video)
    return digest({"version": 1, "role": video["role"],
                   "question": question_content(current_question(case, video, result)),
                   "conflict_spec": context["conflict_spec"],
                   "final_answer": result.get("final_answer"),
                   "input_fingerprint": result.get("input_fingerprint")})


def judgment_is_current(case: dict, video: dict, result: dict) -> bool:
    judgment = result.get("judgment")
    if not isinstance(judgment, dict) or not qa_is_current(case, video, result):
        return False
    fingerprint = judgment.get("input_fingerprint")
    if fingerprint:
        return fingerprint == judgment_fingerprint(case, video, result)
    return MATH_GROUP not in Path(video["local_path"]).parts


def question_scope_fingerprint(owner: dict, context: dict) -> str:
    return digest({"questions": [question_content(q) for q in owner["questions"]],
                   "case_context": context})


def require_writable_case(case: dict, case_path: Path) -> None:
    """Promoted runtime files are historical inputs, not writable aliases."""
    require_outside_published_data(case_path)
    canonical = case.get("canonical_case_path")
    if canonical:
        raise PipelineError(f"This is a promoted variant snapshot: {case_path}. "
                            f"Operate on its canonical case instead: {canonical}")
