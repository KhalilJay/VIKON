"""Count completed CD targets and summarize saved configurations offline."""
from __future__ import annotations

from collections import defaultdict

from evaluation.common import PipelineError
from evaluation.metrics import answer_metrics
from evaluation.settings import GROUPS

from .models import MODELS
from .storage import current_judgment, current_qa, read_case, read_configuration, result_path, stored_cases


def saved_answer(case, target):
    result = current_qa(case, target)
    if result is None:
        return False, None
    verdict = result["judgment"]["verdict"] if current_judgment(target, result) else None
    return True, verdict


def completion_counts(output, targets, categories):
    by_category = {category: [0, 0, 0] for category in categories}
    cases = {}
    for target in targets:
        group = target["group"]
        path = result_path(output, group, target["case_id"])
        if path not in cases:
            cases[path] = read_case(path, output.name)
        answered, verdict = saved_answer(cases[path], target)
        counts = by_category[group]
        counts[0] += 1
        counts[1] += answered
        counts[2] += verdict is not None
    return tuple(map(sum, zip(*by_category.values()))), by_category


def collect_results(root, args):
    rows, failures = [], []
    for model in args.model or MODELS:
        model_dir = root / model
        if not model_dir.is_dir():
            continue
        for directory in sorted(model_dir.iterdir()):
            if not directory.is_dir() or not (directory / "config.json").is_file():
                continue
            try:
                config = read_configuration(directory)
                if config.get("method") != args.method or config.get("model") != model:
                    raise PipelineError(f"Configuration does not match its directory: {directory}")
                answers = defaultdict(list)
                targets = defaultdict(int)
                for path, case in stored_cases(directory, args.category or GROUPS):
                    group = path.parent.name
                    for target in case["targets"].values():
                        targets[group] += 1
                        answered, verdict = saved_answer(case, target)
                        if answered:
                            answers[group].append(verdict)
                for group, required in sorted(targets.items()):
                    rows.append({
                        "method": args.method, "model": model, "category": group,
                        "configuration_id": directory.name, "configuration": config,
                        "missing_qa": required - len(answers[group]),
                        **answer_metrics(answers[group]),
                    })
            except (PipelineError, KeyError, TypeError, ValueError, OSError) as exc:
                failures.append({"path": str(directory), "error": str(exc)})
    return rows, failures


def build_report(summary):
    method = summary["selection"]["method"]
    lines = [
        f"# {method} evaluation", "",
        "Both rates use all judged answers, including unjudgeable answers.", "",
        "| Method | Model | Category | Configuration | Judged | Context-grounded | Knowledge-trapped | Unjudgeable | Unjudged | Missing QA | Grounded answer rate | Trapped answer rate |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    configurations = {}
    for row in summary["experiments"]:
        config_id = row["configuration_id"]
        labels = row["labels"]
        configurations[config_id] = row["configuration"]
        cells = [method, row["model"], row["category"], config_id, row["total"],
                 labels["context-grounded"], labels["knowledge-trapped"], labels["unjudgeable"],
                 row["unjudged"], row["missing_qa"], row["grounded_answer_rate"], row["trapped_answer_rate"]]
        lines.append("| " + " | ".join("null" if cell is None else str(cell) for cell in cells) + " |")
    if configurations:
        lines.extend(["", "## Generation settings", ""])
        for config_id, config in configurations.items():
            parameters = ", ".join(f"{key}={value}" for key, value in config.items() if key not in ("method", "model"))
            lines.append(f"- `{config_id}` ({config['model']}) uses `{parameters}`.")
    else:
        lines.extend(["", "No saved targets match the selection."])
    if summary["failures"]:
        lines.extend(["", "## Unreadable results", ""])
        lines.extend(f"- {item['path']}: {item['error']}" for item in summary["failures"])
    return "\n".join(lines) + "\n"
