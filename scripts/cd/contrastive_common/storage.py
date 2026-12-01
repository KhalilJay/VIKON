"""Store generation settings and the per-question material needed for offline judging."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from evaluation.common import PipelineError, digest, question_scope, utc_now, video_case_context
from evaluation.dataset import case_facts, load_published_case, question_content, resolve_video_path, work_title
from evaluation.judging import JUDGE_SYSTEM_PROMPT, judge_payload, judgment_schema
from evaluation.paths import require_outside_published_data
from evaluation.qa import MissingFinalAnswerError, extract_final_answer
from evaluation.runtime import FileLock
from evaluation.selection import eligible_videos, video_questions
from evaluation.settings import AUTHOR_JUDGE_MODEL, FAIRY_TALE_GROUP, VERDICTS
from evaluation.storage import atomic_write_json as atomic_json, read_json

from . import SCHEMA_VERSION
from .config import configuration_id
from .video import build_messages


@contextmanager
def output_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    lock = FileLock(output / ".run.lock")
    try:
        if not lock.acquire(False):
            raise PipelineError(f"Another contrastive decoding run is using {output}")
        yield
    finally:
        lock.close()


def result_path(output, group, case_id):
    return output / "cases" / group / f"{case_id}.json"


def select_sources(args):
    """Plan QA from annotations. Media is opened only for answers that need generation."""
    root = args.dataset_dir
    targets, found = [], set()
    for group in args.category:
        directory = root / group
        if not directory.is_dir():
            raise PipelineError(f"Dataset category does not exist: {directory}")
        for path in sorted(directory.glob("*.json")):
            if args.case_id and path.stem not in args.case_id:
                continue
            case = load_published_case(path, root)
            found.add(case["case_id"])
            videos = eligible_videos(case, role="conflict", selected_video_ids=set())
            for video, question in video_questions(case, videos, set()):
                context = video_case_context(case, video)
                prefix = work_title(context) if group == FAIRY_TALE_GROUP else None
                scope = question_scope(video)
                target = {
                    "group": group, "case_id": case["case_id"], "video_id": video["video_id"],
                    "question_scope": scope, "question": question_content(question),
                    "context": {"conflict_spec": case_facts(context)}, "work_title": prefix,
                    "local_path": video["local_path"],
                    "label": f"{group}/{case['case_id']}/{video['video_id']}/{question['question_id']}",
                }
                identity = [target["video_id"], scope, question["question_id"]]
                target["target_id"] = digest(identity)
                target["qa_key"] = digest([identity, question["text_en"], prefix, target["local_path"]])
                target["video_path"] = str(resolve_video_path(case, video))
                targets.append(target)
    missing = set(args.case_id) - found
    if missing:
        raise PipelineError(f"Case IDs not found in selected categories: {', '.join(sorted(missing))}")
    return targets


def prepare_target(target, args):
    """Build the same branch messages for generation and format recovery."""
    question = target["question"]["text_en"]
    title = target["work_title"]
    result = {**target, "messages": build_messages(
        question, family=args.model, video=target["video_path"], based=True, work_title=title)}
    if args.method == "VKCD" and args.alpha:
        result["question_messages"] = build_messages(question, family=args.model, work_title=title)
    return result


def read_configuration(directory):
    path = directory / "config.json"
    saved = read_json(path)
    config = saved.get("configuration")
    if (saved.get("schema_version") != SCHEMA_VERSION or not isinstance(config, dict)
            or directory.name != configuration_id(config)):
        raise PipelineError(f"Incompatible contrastive decoding configuration: {path}")
    return config


def read_case(path, config_id):
    case = read_json(path)
    if (case.get("schema_version") != SCHEMA_VERSION or case.get("configuration_id") != config_id
            or case.get("group") != path.parent.name or case.get("case_id") != path.stem
            or not isinstance(case.get("targets"), dict)):
        raise PipelineError(f"Incompatible contrastive decoding case: {path}")
    return case


def mutate_case(path, callback):
    with FileLock(path.parent / ".locks" / (path.name + ".lock")):
        case = read_case(path, path.parents[2].name)
        callback(case)
        case["updated_at"] = utc_now()
        atomic_json(path, case)
        return case


def prepare_output(output, config, targets, dataset_dir):
    """Record the selected targets before inference so a later Judge can count missing QA."""
    manifest = output / "config.json"
    require_outside_published_data(manifest, dataset_dir)
    if manifest.exists():
        if read_configuration(output) != config:
            raise PipelineError(f"Configuration does not match the existing output: {output}")
    else:
        atomic_json(manifest, {"schema_version": SCHEMA_VERSION, "configuration": config})
    cases = defaultdict(list)
    for target in targets:
        cases[result_path(output, target["group"], target["case_id"])].append(target)
    for path, case_targets in cases.items():
        require_outside_published_data(path, dataset_dir)
        require_outside_published_data(path.parent / ".locks" / (path.name + ".lock"), dataset_dir)

        def merge(case):
            for target in case_targets:
                record = case["targets"].setdefault(target["target_id"], {})
                record.update({key: value for key, value in target.items() if key != "video_path"})

        if path.exists():
            mutate_case(path, merge)
        else:
            case = {"schema_version": SCHEMA_VERSION, "configuration_id": output.name,
                    "group": path.parent.name, "case_id": path.stem, "targets": {}}
            merge(case)
            atomic_json(path, case)


def stored_cases(output, categories, case_ids=()):
    for group in categories:
        for path in sorted((output / "cases" / group).glob("*.json")):
            if not case_ids or path.stem in case_ids:
                yield path, read_case(path, output.name)


def bind_target(target, config):
    return {
        "qa_key": target["qa_key"], "model": config["model"], "method": config["method"],
        "group": target["group"], "case_id": target["case_id"], "video_id": target["video_id"],
        "question_id": target["question"]["question_id"], "question_scope": target["question_scope"],
    }


def judge_key(target, result):
    payload = judge_payload(question=target["question"], facts=target["context"]["conflict_spec"],
                            role="conflict", final_answer=result["final_answer"])
    return digest({"payload": payload, "model": AUTHOR_JUDGE_MODEL,
                   "prompt": JUDGE_SYSTEM_PROMPT, "schema": judgment_schema("conflict")})


def current_judgment(target, result):
    judgment = result.get("judgment")
    return (isinstance(judgment, dict) and judgment.get("verdict") in VERDICTS
            and judgment.get("judge_key") == judge_key(target, result))


def records_for(case, target, field="qa_results"):
    return case["targets"][target["target_id"]].setdefault(field, [])


def current_qa(case, target):
    for record in reversed(records_for(case, target)):
        if record.get("qa_key") != target["qa_key"] or record.get("status") != "ok":
            continue
        if record.get("finish_reason") != "stop" or not isinstance(record.get("raw_answer"), str):
            continue
        try:
            if extract_final_answer(record["raw_answer"]) == record.get("final_answer"):
                return record
        except MissingFinalAnswerError:
            continue
    return None
