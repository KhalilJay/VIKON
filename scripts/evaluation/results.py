"""Read and atomically write compact per-model case results."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .common import PipelineError, validate_id
from .dataset import evaluation_case_paths, load_published_case
from .paths import require_outside_published_data
from .result_rules import CONTROL_CONDITIONS, INPUT_CONDITIONS, QUESTION_ONLY, record_key
from .settings import AUTHOR_JUDGE_MODEL, VERDICTS
from .storage import atomic_write_json, read_json

RECORD_FIELDS = {
    "video_id", "question_scope", "question_id", "input_condition", "reasoning_enabled",
    "question", "raw_answer", "final_answer", "verdict",
}


def validate_record(record: dict) -> None:
    if not isinstance(record, dict) or not RECORD_FIELDS <= record.keys() <= RECORD_FIELDS | {"reasoning"}:
        raise PipelineError("Unexpected answer fields")
    condition, verdict = record["input_condition"], record["verdict"]
    if (condition not in INPUT_CONDITIONS or type(record["reasoning_enabled"]) is not bool
            or (verdict is not None and verdict not in VERDICTS)
            or (condition in CONTROL_CONDITIONS and verdict == "knowledge-trapped")):
        raise PipelineError("Invalid input condition, reasoning setting or verdict")
    for field in ("question_scope", "question_id"):
        validate_id(record[field], field)
    scope, video = record["question_scope"], record["video_id"]
    if condition == QUESTION_ONLY and scope == "case":
        if video is not None:
            raise PipelineError("A shared question-only record must have a null video_id")
    else:
        validate_id(video, "video_id")
        if scope not in ("case", video):
            raise PipelineError("The private question scope must match its video_id")
    for field in ("question", "raw_answer", "final_answer", "reasoning"):
        if field in record and (not isinstance(record[field], str) or not record[field].strip()):
            raise PipelineError(f"Invalid {field}")


def read_case_results(path: Path, model: str) -> dict:
    data = read_json(path)
    try:
        if (not {"case_id", "model", "results"} <= data.keys() <= {"case_id", "model", "results", "judge_model"}
                or data["case_id"] != path.stem or data["model"] != model
                or not isinstance(data["results"], list)):
            raise PipelineError("Unexpected case result format or identity")
        seen = set()
        for record in data["results"]:
            validate_record(record)
            key = record_key(record)
            if key in seen:
                raise PipelineError(f"Duplicate answer for {key}")
            seen.add(key)
        judged = any(record["verdict"] is not None for record in data["results"])
        if ("judge_model" in data or judged) and (
            not isinstance(data.get("judge_model"), str) or not data["judge_model"].strip()
        ):
            raise PipelineError("Missing or invalid judge_model")
    except (PipelineError, TypeError) as exc:
        raise PipelineError(f"{path}: {exc}") from exc
    return data


@dataclass
class CaseState:
    case: dict
    results: dict[tuple, dict]
    judge_model: str | None = None


class ResultStore:
    def __init__(self, args):
        self.dataset_dir = args.dataset_dir
        self.model = args.model
        self.sources = {}
        for source in evaluation_case_paths(self.dataset_dir, args.category, args.case_id):
            path = args.results_dir / "evaluation" / args.category / self.model / "cases" / source.name
            require_outside_published_data(path, self.dataset_dir)
            self.sources[path] = source

    def load(self, path: Path) -> CaseState:
        case = load_published_case(self.sources[path], self.dataset_dir)
        if not path.exists():
            return CaseState(case, {})
        data = read_case_results(path, self.model)
        return CaseState(case, {record_key(record): record for record in data["results"]},
                         data.get("judge_model"))

    def save(self, path: Path, state: CaseState) -> None:
        require_outside_published_data(path, self.dataset_dir)
        data = {"case_id": path.stem, "model": self.model, "results": list(state.results.values())}
        if any(record["verdict"] is not None for record in state.results.values()):
            data["judge_model"] = state.judge_model or AUTHOR_JUDGE_MODEL
        atomic_write_json(path, data)
