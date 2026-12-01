"""Project path validation and source/case discovery."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .common import PipelineError, validate_group, validate_id
from .settings import DEFAULT_CASE_DIR


def require_outside_published_data(path: Path, dataset_dir: Path = DEFAULT_CASE_DIR) -> None:
    protected = (DEFAULT_CASE_DIR.parent.resolve(), dataset_dir.expanduser().resolve().parent)
    if any(path.expanduser().resolve().is_relative_to(root) for root in protected):
        raise PipelineError(f"Write path must be outside the published dataset: {path}")

def grouped_dir(root: Path, group: str | None) -> Path:
    return root if group is None else root / validate_group(group)


def iter_case_paths(
    dataset_dir: Path,
    case_ids: Iterable[str] | None = None,
) -> list[Path]:
    selected = set(case_ids or [])
    if not dataset_dir.exists():
        raise PipelineError(f"Dataset directory was not found: {dataset_dir}")
    paths = sorted(dataset_dir.glob("*.json"))
    if selected:
        paths = [path for path in paths if path.stem in selected]
        missing = selected - {path.stem for path in paths}
        if missing:
            raise PipelineError(f"Case files were not found: {', '.join(sorted(missing))}")
    if not paths:
        raise PipelineError(f"No case JSON files were found in {dataset_dir}.")
    return paths
