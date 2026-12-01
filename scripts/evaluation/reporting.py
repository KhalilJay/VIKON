"""Discover and summarize compact VIKON results without model services."""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from cd.contrastive_common import METHODS

from .common import PipelineError, digest, utc_now
from .metrics import answer_metrics
from .paths import require_outside_published_data
from .result_rules import INPUT_CONDITIONS, QUESTION_ONLY
from .results import read_case_results
from .settings import CLI_QA_MODEL_IDS, DEFAULT_CASE_DIR, GROUPS, RESULTS_DIR
from .storage import atomic_write_json, atomic_write_text


def collect_results(root, args):
    experiments = defaultdict(list)
    gates = defaultdict(Counter)
    failures = []
    models = args.model or CLI_QA_MODEL_IDS
    categories = args.category or GROUPS
    conditions = args.input_condition or INPUT_CONDITIONS
    for category in categories:
        for model in models:
            for path in sorted((root / category / model / "cases").glob("*.json")):
                try:
                    records = read_case_results(path, model)["results"]
                except (OSError, PipelineError) as exc:
                    failures.append({"path": str(path), "error": str(exc)})
                    continue
                gate_statuses = {}
                if args.filter == "passed":
                    for record in records:
                        if record["input_condition"] != QUESTION_ONLY:
                            continue
                        scope = (record["question_scope"], record["question_id"], record["reasoning_enabled"])
                        verdict = record["verdict"]
                        gate_statuses[scope] = (
                            "unjudged" if verdict is None else "passed" if verdict == "context-grounded" else "failed"
                        )
                for record in records:
                    condition, enabled = record["input_condition"], record["reasoning_enabled"]
                    if condition not in conditions or (args.reasoning and enabled != (args.reasoning == "on")):
                        continue
                    if args.filter == "passed" and condition == QUESTION_ONLY:
                        continue
                    key = (model, category, condition, enabled)
                    verdicts = experiments[key]
                    if args.filter == "passed":
                        gate_key = (record["question_scope"], record["question_id"], enabled)
                        reason = gate_statuses.get(gate_key, "missing")
                        gates[key][reason] += 1
                        if reason != "passed":
                            continue
                    verdicts.append(record["verdict"])
    rows = []
    for key, verdicts in sorted(experiments.items()):
        model, category, condition, enabled = key
        row = {"model": model, "category": category, "input_condition": condition,
               "reasoning_enabled": enabled, **answer_metrics(verdicts)}
        if args.filter == "passed":
            row["question_only"] = dict(gates[key])
        rows.append(row)
    return rows, failures


def build_report(summary):
    lines = [
        "# VIKON evaluation", "",
        "Both rates use all judged answers, including unjudgeable answers.", "",
        "| Model | Category | Input condition | Reasoning | Judged | Context-grounded | Knowledge-trapped | Unjudgeable | Unjudged | Grounded answer rate | Trapped answer rate |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["experiments"]:
        labels = row["labels"]
        cells = [row["model"], row["category"], row["input_condition"],
                 "on" if row["reasoning_enabled"] else "off", row["total"],
                 labels["context-grounded"], labels["knowledge-trapped"], labels["unjudgeable"],
                 row["unjudged"], row["grounded_answer_rate"], row["trapped_answer_rate"]]
        lines.append("| " + " | ".join("null" if cell is None else str(cell) for cell in cells) + " |")
    if not summary["experiments"]:
        lines.extend(["", "No saved answers match the selection."])
    if summary["selection"]["filter"] == "passed":
        lines.extend(["", "## Question-only filter", "",
                      "| Model | Category | Input condition | Reasoning | Passed | Failed | Unjudged | Missing |",
                      "|---|---|---|---|---:|---:|---:|---:|"])
        for row in summary["experiments"]:
            gate = row["question_only"]
            lines.append(f"| {row['model']} | {row['category']} | {row['input_condition']} | "
                         f"{'on' if row['reasoning_enabled'] else 'off'} | {gate.get('passed', 0)} | "
                         f"{gate.get('failed', 0)} | {gate.get('unjudged', 0)} | {gate.get('missing', 0)} |")
    if summary["failures"]:
        lines.extend(["", "## Unreadable results", ""])
        lines.extend(f"- {item['error']}" for item in summary["failures"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarize saved VIKON answers.")
    parser.add_argument("--method", type=str.upper, choices=METHODS,
                        help="Summarize VKCD, TCD or SEASON. Omit for regular evaluation results.")
    parser.add_argument("--model", nargs="+", choices=CLI_QA_MODEL_IDS)
    parser.add_argument("--category", nargs="+", choices=GROUPS)
    parser.add_argument("--input-condition", nargs="+", choices=INPUT_CONDITIONS)
    parser.add_argument("--reasoning", choices=("on", "off"))
    parser.add_argument("--filter", choices=("all", "passed"), default="all")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    if args.method:
        from cd.contrastive_common import reporting as cd
        from cd.contrastive_common.models import MODELS

        if args.reasoning is not None:
            parser.error("Contrastive decoding always enables reasoning. Omit --reasoning.")
        if args.input_condition is not None or args.filter != "all":
            parser.error("Contrastive decoding uses conflict videos. Omit --input-condition and --filter.")
        unsupported = set(args.model or ()) - MODELS.keys()
        if unsupported:
            parser.error(f"Unsupported CD models: {', '.join(sorted(unsupported))}. Choose from {', '.join(MODELS)}.")
    elif args.filter == "passed" and QUESTION_ONLY in (args.input_condition or ()):
        parser.error("--filter passed applies to video and description conditions")
    for field in ("model", "category", "input_condition"):
        values = getattr(args, field)
        if values:
            setattr(args, field, tuple(sorted(set(values))))
    results_dir = args.results_dir.expanduser().resolve()
    data_root = results_dir / "evaluation"
    summary_root = results_dir / "summaries" / "evaluation"
    collector, render = collect_results, build_report
    if args.method:
        data_root = results_dir / "cd" / args.method.lower()
        summary_root = results_dir / "summaries" / "cd" / args.method.lower()
        selection = {"method": args.method, "model": args.model, "category": args.category}
        filtered = args.model is not None or args.category is not None
        collector, render = cd.collect_results, cd.build_report
    else:
        selection = {key: getattr(args, key) for key in ("model", "category", "input_condition", "reasoning", "filter")}
        filtered = any(value is not None for key, value in selection.items() if key != "filter") or args.filter != "all"
    name = "selection-" + digest(selection)[:16] if filtered else "all"
    output = summary_root / name
    try:
        for filename in ("summary.json", "report.md"):
            require_outside_published_data(output / filename, DEFAULT_CASE_DIR)
        rows, failures = collector(data_root, args)
        summary = {"generated_at": utc_now(), "selection": selection, "experiments": rows, "failures": failures}
        atomic_write_json(output / "summary.json", summary)
        atomic_write_text(output / "report.md", render(summary))
    except (PipelineError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(f"Summarized {len(rows)} experiment configurations into {output}")
    for item in failures:
        print(item["error"], file=sys.stderr)
    return int(bool(failures))
