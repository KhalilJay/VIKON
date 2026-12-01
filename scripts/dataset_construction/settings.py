"""Paths and schema defaults for unpublished construction data."""

from evaluation.settings import AUTHOR_JUDGE_MODEL, PROJECT_ROOT, VIDEO_ROLES

WORK_DIR = PROJECT_ROOT / "artifacts" / "dataset_construction"
DEFAULT_SOURCE_CASE_DIR = PROJECT_ROOT / "others" / "source_cases"
DEFAULT_CASE_DIR = WORK_DIR / "cases"
SEEDANCE_MODEL = "doubao-seedance-2-5-260628"
ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_CASE_WORKERS = 8
DEFAULT_REQUEST_WORKERS = 24
DEFAULT_REQUEST_RPM = 20.0
DEFAULT_SEEDANCE_TOTAL_WORKERS = 12
CASE_SCHEMA_VERSION = "4.0"
QUESTION_LIMIT = 3
CONFLICT_VIDEO_LIMIT = 5
TOTAL_VIDEO_LIMIT = CONFLICT_VIDEO_LIMIT + 1
VIDEO_STATUSES = {"pending", "submitted", "ready", "failed"}
ACCEPTED_VERDICTS = {"video_grounded", "context_grounded", "knowledge_trapped", "ambiguous_or_unjudgeable"}
INPUT_MODES = ("video", "description", "question_only")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm"}
