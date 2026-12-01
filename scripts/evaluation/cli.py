"""Command-line settings and batch progress for VIKON evaluation."""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from uuid import uuid4

from .common import PipelineError
from .paths import require_outside_published_data
from .qa import LOCAL_QA_CONFIGS, REQUEST_TIMEOUT_SECONDS, local_qa_max_tokens, validate_thinking_token_budget
from .qa_truncation import MaxTokenLog
from .result_rules import CONFLICT_VIDEOS, INPUT_CONDITIONS, QUESTION_ONLY, resolve_reasoning
from .scheduler import run_experiment
from .settings import (
    CLI_QA_MODEL_IDS, COSMOS_SUPER_QA_MODEL, DEFAULT_CASE_DIR, DEFAULT_COSMOS_MAX_TOKENS,
    DEFAULT_GEMMA_MAX_TOKENS, DEFAULT_QWEN38_MAX_TOKENS, DEFAULT_QWEN3_VL_MAX_TOKENS,
    DEFAULT_THINKING_TOKEN_BUDGET, GROUPS, RESULTS_DIR,
)
from .storage import atomic_write_text


def build_parser():
    parser = argparse.ArgumentParser(description="Run QA and Judge experiments on VIKON.")
    parser.add_argument("--model", choices=CLI_QA_MODEL_IDS, required=True)
    parser.add_argument("--input-condition", choices=INPUT_CONDITIONS, nargs="+",
                        default=[CONFLICT_VIDEOS])
    parser.add_argument("--category", choices=GROUPS, nargs="+", default=list(GROUPS))
    parser.add_argument("--stage", choices=("both", "qa", "judge"), default="both")
    parser.add_argument("--reasoning", choices=("on", "off"))
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--video-id", action="append")
    parser.add_argument("--question-id", action="append")
    parser.add_argument("--force-qa", action="store_true")
    parser.add_argument("--force-judge", action="store_true")
    parser.add_argument("--qa-concurrency", type=int)
    parser.add_argument("--qa-service-concurrency", type=int, default=32)
    parser.add_argument("--qa-rpm", type=float)
    parser.add_argument("--judge-concurrency", type=int, default=32)
    parser.add_argument("--judge-rpm", type=float, default=60)
    parser.add_argument("--openrouter-concurrency", type=int, default=32)
    parser.add_argument("--openrouter-rpm", type=float, default=60)
    parser.add_argument("--timeout", type=int, default=REQUEST_TIMEOUT_SECONDS)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--cosmos-max-tokens", type=int, default=DEFAULT_COSMOS_MAX_TOKENS)
    parser.add_argument("--gemma-max-tokens", type=int, default=DEFAULT_GEMMA_MAX_TOKENS)
    parser.add_argument("--qwen38-max-tokens", type=int, default=DEFAULT_QWEN38_MAX_TOKENS)
    parser.add_argument("--qwen3-vl-max-tokens", type=int, default=DEFAULT_QWEN3_VL_MAX_TOKENS)
    parser.add_argument("--thinking-token-budget", type=int, default=DEFAULT_THINKING_TOKEN_BUDGET)
    return parser


def parse_args(argv):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.force_qa and args.stage == "judge":
        parser.error("--force-qa requires --stage qa or both")
    if args.force_judge and args.stage == "qa":
        parser.error("--force-judge requires --stage judge or both")
    if args.video_id and QUESTION_ONLY in args.input_condition:
        parser.error("--video-id cannot be combined with question_only")
    args.qa_model = CLI_QA_MODEL_IDS[args.model]
    try:
        args.effort = resolve_reasoning(args.qa_model, args.reasoning)
        max_tokens = local_qa_max_tokens(args)
        if args.stage != "judge" and max_tokens is not None and args.effort is not None:
            validate_thinking_token_budget(args.thinking_token_budget, max_tokens)
    except PipelineError as exc:
        parser.error(str(exc))
    if args.qa_concurrency is None:
        args.qa_concurrency = 4 if args.qa_model == COSMOS_SUPER_QA_MODEL else 32
    if args.qa_rpm is None:
        args.qa_rpm = 0 if args.qa_model in LOCAL_QA_CONFIGS else 60
    for field, value in vars(args).items():
        option = "--" + field.replace("_", "-")
        if field.endswith("_rpm") and (not math.isfinite(value) or value < 0):
            parser.error(f"{option} must be finite and nonnegative")
        if (field.endswith(("_concurrency", "_max_tokens"))
                or field in ("timeout", "thinking_token_budget")) and value <= 0:
            parser.error(f"{option} must be greater than zero")
    if args.max_retries < 0:
        parser.error("--max-retries must be nonnegative")
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
    run_dir = args.results_dir / "runs" / run_id
    summary_path = run_dir / "summary.txt"
    log_path = run_dir / "max_tokens.jsonl"
    try:
        require_outside_published_data(summary_path, args.dataset_dir)
        require_outside_published_data(log_path, args.dataset_dir)
    except PipelineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    max_token_log = (MaxTokenLog(log_path)
                     if args.stage != "judge" and args.qa_model in LOCAL_QA_CONFIGS else None)
    jobs = list(product(dict.fromkeys(args.category), dict.fromkeys(args.input_condition)))
    outcomes = Counter()
    summary = []

    def emit(line):
        summary.append(line)
        print(line, flush=True)

    def save_summary():
        atomic_write_text(summary_path, "\n".join(summary) + "\n")

    active = False
    interrupted = False
    try:
        emit(f"Experiments: {len(jobs)}")
        save_summary()
        for index, (category, condition) in enumerate(jobs, 1):
            active = True
            job = argparse.Namespace(**vars(args))
            job.category, job.input_condition = category, condition
            reasoning = "on" if job.effort is not None else "off"
            emit(f"[{index}/{len(jobs)}] model={args.model}  category={category}  input={condition}"
                 f"  reasoning={reasoning}  stage={args.stage}")
            try:
                outcome = run_experiment(job, emit, max_token_log)
            except (PipelineError, OSError) as exc:
                emit(f"Error: {exc}")
                outcome = "failed"
            outcomes[outcome] += 1
            active = False
            emit(f"Status: {outcome}")
            save_summary()
            if outcome == "interrupted":
                break
    except KeyboardInterrupt:
        interrupted = True
        if active:
            outcomes["interrupted"] += 1
            emit("Status: interrupted")
        else:
            emit("Batch interrupted between experiments.")
    except (PipelineError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    not_started = len(jobs) - sum(outcomes.values())
    emit(f"Batch: successful={outcomes['successful']}, failed={outcomes['failed']}, "
         f"interrupted={outcomes['interrupted']}, not started={not_started}")
    try:
        save_summary()
    except (PipelineError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Summary: {summary_path}", flush=True)
    if interrupted or outcomes["interrupted"]:
        return 130
    return int(bool(outcomes["failed"]))
