"""Input conditions and supported reasoning settings for VIKON evaluation."""
from .common import PipelineError
from .settings import (
    COSMOS_QA_MODELS, FAIRY_TALE_GROUP, GEMINI_ARGON_QA_MODEL, GEMINI_QA_MODEL,
    GEMMA_QA_MODELS, KIMI_QA_MODEL, QWEN_QA_MODEL, QWEN38_QA_MODEL,
    QWEN3_VL_INSTRUCT_QA_MODELS, QWEN3_VL_THINKING_QA_MODELS,
)

CONFLICT_VIDEOS = "knowledge_conflicting_videos"
NORMAL_VIDEOS = "normal_videos"
DESCRIPTION = "description"
QUESTION_ONLY = "question_only"
INPUT_CONDITIONS = (CONFLICT_VIDEOS, DESCRIPTION, NORMAL_VIDEOS, QUESTION_ONLY)
VIDEO_CONDITIONS = (CONFLICT_VIDEOS, NORMAL_VIDEOS)
CONTROL_CONDITIONS = (NORMAL_VIDEOS, QUESTION_ONLY)

QA_THINKING_EFFORTS = {
    GEMINI_QA_MODEL: ("default",),
    GEMINI_ARGON_QA_MODEL: ("default",),
    QWEN_QA_MODEL: (None, "default"),
    KIMI_QA_MODEL: ("default",),
    **{model: (None, "default") for model in COSMOS_QA_MODELS},
    **{model: (None, "default") for model in GEMMA_QA_MODELS},
    QWEN38_QA_MODEL: (None, "default"),
    **{model: (None,) for model in QWEN3_VL_INSTRUCT_QA_MODELS},
    **{model: ("default",) for model in QWEN3_VL_THINKING_QA_MODELS},
}


def resolve_reasoning(qa_model: str, requested: str | None) -> str | None:
    supported = QA_THINKING_EFFORTS[qa_model]
    effort = supported[-1] if requested is None else ("default" if requested == "on" else None)
    if effort not in supported:
        available = "on" if supported[0] else "off"
        raise PipelineError(f"Reasoning {requested} is unsupported for {qa_model}. Use --reasoning {available}.")
    return effort


def input_mode(condition: str) -> str:
    return "video" if condition in VIDEO_CONDITIONS else condition


def input_role(condition: str) -> str:
    return "control" if condition in CONTROL_CONDITIONS else "conflict"


def use_work_title(category: str, condition: str) -> bool:
    return category == FAIRY_TALE_GROUP and condition in VIDEO_CONDITIONS


def record_key(record: dict) -> tuple:
    return (record["video_id"], record["question_scope"], record["question_id"],
            record["input_condition"], record["reasoning_enabled"])
