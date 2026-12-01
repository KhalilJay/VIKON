"""Load published VIKON cases and resolve their read-only media."""
from __future__ import annotations

from pathlib import Path

from .common import PipelineError, require_nonempty_string, validate_id
from .paths import iter_case_paths
from .settings import GROUPS, VIDEO_ROLES
from .storage import read_json


QUESTION_FIELDS = ("question_id", "text_en", "conflict_video_reference_en",
                   "normal_control_reference_en")
FACT_FIELDS = ("normal_fact_en", "intended_video_fact_en")


def evaluation_case_paths(dataset_dir: Path, group: str | None, case_ids=None) -> list[Path]:
    root = dataset_dir.expanduser().resolve()
    if group is not None:
        return iter_case_paths(root / group, case_ids)
    selected = set(case_ids or [])
    paths = [path for name in GROUPS for path in iter_case_paths(root / name)
             if not selected or path.stem in selected]
    missing = selected - {path.stem for path in paths}
    if missing:
        raise PipelineError(f"Case files were not found: {', '.join(sorted(missing))}")
    return paths


def resolve_video_path(case: dict, video: dict, *, must_exist: bool = False) -> Path:
    local_path = require_nonempty_string(video.get("local_path"), "video.local_path")
    supplied = Path(local_path)
    root = case["_dataset_root"]
    candidate = (root / supplied).resolve()
    if (supplied.anchor or supplied.suffix.lower() != ".mp4"
            or not candidate.is_relative_to((root / "videos").resolve())):
        raise PipelineError(f"Video local_path must refer to an MP4 under videos/: {local_path}")
    if must_exist and (not candidate.is_file() or not candidate.stat().st_size):
        raise PipelineError(f"MP4 file was not found or is empty: {candidate}")
    return candidate


def _object(value, field: str) -> dict:
    if not isinstance(value, dict):
        raise PipelineError(f"{field} must be an object")
    return value


def _list(value, field: str) -> list:
    if not isinstance(value, list):
        raise PipelineError(f"{field} must be a list")
    return value


def _validate_context(context: dict, field: str) -> set[str]:
    facts = _object(context.get("conflict_spec"), f"{field}.conflict_spec")
    for name in FACT_FIELDS:
        require_nonempty_string(facts.get(name), f"{field}.conflict_spec.{name}")
    ids = set()
    for index, value in enumerate(_list(context.get("questions"), f"{field}.questions")):
        label = f"{field}.questions[{index}]"
        question = _object(value, label)
        question_id = validate_id(question.get("question_id"), f"{label}.question_id")
        if question_id in ids:
            raise PipelineError(f"Duplicate question ID in {field}: {question_id}")
        ids.add(question_id)
        for name in QUESTION_FIELDS[1:]:
            require_nonempty_string(question.get(name), f"{label}.{name}")
    return ids


def _validate_case(case: dict, path: Path) -> None:
    case_id = validate_id(case.get("case_id"), "case_id")
    if path.stem != case_id:
        raise PipelineError(f"Filename must match case_id ({case_id}.json)")
    require_nonempty_string(case.get("title"), "title")
    shared_ids = _validate_context(case, "case")
    video_ids, video_paths = set(), set()
    controls = []
    for index, value in enumerate(_list(case.get("videos"), "videos")):
        label = f"videos[{index}]"
        video = _object(value, label)
        video_id = validate_id(video.get("video_id"), f"{label}.video_id")
        if video_id in video_ids or video_id == "case":
            raise PipelineError(f"Duplicate or reserved video ID: {video_id}")
        video_ids.add(video_id)
        role = require_nonempty_string(video.get("role"), f"{label}.role")
        if role not in VIDEO_ROLES:
            raise PipelineError(f"Unknown role for {video_id}: {role}")
        media_path = resolve_video_path(case, video)
        if media_path in video_paths:
            raise PipelineError(f"Duplicate video path: {video['local_path']}")
        video_paths.add(media_path)
        if role == "control":
            controls.append(video)
        effective_ids = shared_ids
        if "variant_context" in video:
            context = _object(video["variant_context"], f"{label}.variant_context")
            if "title" in context:
                require_nonempty_string(context["title"], f"{label}.variant_context.title")
            effective_ids = _validate_context(context, f"{label}.variant_context")
        if "question_ids" in video:
            associations = _list(video["question_ids"], f"{label}.question_ids")
            ids = {validate_id(value, f"{label}.question_ids") for value in associations}
            if len(ids) != len(associations) or ids - effective_ids:
                raise PipelineError(f"Duplicate or unknown question IDs for {video_id}")
        if "description" in video:
            description = _object(video["description"], f"{label}.description")
            require_nonempty_string(description.get("context_en"), f"{label}.description.context_en")
    if case["_group"] == "algorithms" and (
        len(controls) != 1 or Path(controls[0]["local_path"]).name != "normal.mp4"
    ):
        raise PipelineError("An algorithms case must have one control named normal.mp4")


def load_published_case(path: Path, dataset_dir: Path) -> dict:
    case = read_json(path)
    case["_group"] = path.parent.name
    case["_dataset_root"] = dataset_dir.expanduser().resolve().parent
    try:
        _validate_case(case, path)
    except PipelineError as exc:
        raise PipelineError(f"{path}: {exc}") from exc
    return case



def question_content(question: dict) -> dict:
    return {field: question[field] for field in QUESTION_FIELDS}


def case_facts(context: dict) -> dict:
    return {field: context["conflict_spec"][field] for field in FACT_FIELDS}


def work_title(context: dict) -> str:
    return context["title"].split(":", 1)[0].strip()
