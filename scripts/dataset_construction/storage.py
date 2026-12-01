"""Load cases in the unpublished construction format."""

from pathlib import Path
from typing import Any

from evaluation.common import PipelineError
from evaluation.storage import atomic_write_json as _atomic_write_json
from evaluation.storage import atomic_write_text as _atomic_write_text
from evaluation.storage import read_json
from evaluation.paths import require_outside_published_data

from .schema import validate_case


def atomic_write_json(path: Path, value: Any) -> None:
    require_outside_published_data(path)
    _atomic_write_json(path, value)


def atomic_write_text(path: Path, text: str) -> None:
    require_outside_published_data(path)
    _atomic_write_text(path, text)


def load_case(path: Path) -> dict[str, Any]:
    case = read_json(path)
    try:
        validate_case(case)
    except PipelineError as exc:
        raise PipelineError(f"{path}: {exc}") from exc
    if path.stem != case["case_id"]:
        raise PipelineError(
            f"{path}: filename must match case_id ({case['case_id']}.json)."
        )
    return case
