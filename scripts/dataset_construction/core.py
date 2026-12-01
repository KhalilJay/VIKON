"""Compatibility exports for standalone tools; pipeline modules import their owners."""

from pathlib import Path

from .settings import WORK_DIR
from evaluation.common import (
    ID_PATTERN,
    CJK_PATTERN,
    PipelineError,
    utc_now,
    is_english_text,
    normalize_text,
    sha256_text,
    require_nonempty_string,
    validate_id,
    validate_group,
    video_case_context,
    conflict_question_scopes,
)
from .paths import (
    SOURCE_CASE_HEADING,
    grouped_dir,
    resolve_video_path as _resolve_video_path,
    parse_source_case,
    iter_source_paths,
    iter_case_paths,
)
from .storage import (
    atomic_write_text,
    atomic_write_json,
    read_json,
    load_case,
)
from .schema import (
    QUESTION_EVALUATION_LEAK,
    EXPLICIT_PRIOR_CUES,
    validate_question,
    validate_questions,
    validate_draft,
    empty_video,
    draft_to_case,
    validate_qa_result,
    validate_case,
)
from .result_metadata import (
    FILTER_RESULT_FIELDS,
    filter_field,
    set_filter_field,
)
from .authoring_definitions import (
    SINGLE_QUESTION_SCHEMA,
    QUESTION_OUTPUT_SCHEMA,
    AUTHOR_OUTPUT_SCHEMA,
    CASE_DRAFT_SCHEMA,
    AUTHOR_VERIFY_SCHEMA,
    QUESTION_VERIFY_SCHEMA,
)

PROJECT_ROOT = WORK_DIR


def resolve_video_path(local_path: str, must_exist: bool = False) -> Path:
    """Retain standalone callers' configurable core.PROJECT_ROOT."""
    return _resolve_video_path(local_path, must_exist, project_root=PROJECT_ROOT)


def require_question_only_compatible(
    case: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return effective conflict questions for the standalone experiment."""
    questions = [question for _, question in conflict_question_scopes(case)]
    if not questions and not case.get('quality_curation'):
        raise PipelineError(f"Case {case['case_id']} has no conflict questions. Run questions first.")
    return questions


__all__ = [
    'PROJECT_ROOT',
    'ID_PATTERN',
    'CJK_PATTERN',
    'PipelineError',
    'utc_now',
    'is_english_text',
    'normalize_text',
    'sha256_text',
    'require_nonempty_string',
    'validate_id',
    'validate_group',
    'video_case_context',
    'require_question_only_compatible',
    'SOURCE_CASE_HEADING',
    'grouped_dir',
    'resolve_video_path',
    'parse_source_case',
    'iter_source_paths',
    'iter_case_paths',
    'atomic_write_text',
    'atomic_write_json',
    'read_json',
    'load_case',
    'QUESTION_EVALUATION_LEAK',
    'EXPLICIT_PRIOR_CUES',
    'validate_question',
    'validate_questions',
    'validate_draft',
    'empty_video',
    'draft_to_case',
    'validate_qa_result',
    'validate_case',
    'FILTER_RESULT_FIELDS',
    'filter_field',
    'set_filter_field',
    'SINGLE_QUESTION_SCHEMA',
    'QUESTION_OUTPUT_SCHEMA',
    'AUTHOR_OUTPUT_SCHEMA',
    'CASE_DRAFT_SCHEMA',
    'AUTHOR_VERIFY_SCHEMA',
    'QUESTION_VERIFY_SCHEMA',
]
