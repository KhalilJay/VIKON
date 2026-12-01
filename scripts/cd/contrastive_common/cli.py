"""Run a single configuration of VKCD, TCD, or SEASON."""
from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from evaluation.common import PipelineError
from evaluation.paths import require_outside_published_data
from evaluation.qa import validate_thinking_token_budget
from evaluation.runtime import RUNTIME_DIR
from evaluation.settings import DEFAULT_CASE_DIR, GROUPS, RESULTS_DIR
from evaluation.storage import atomic_write_text

from . import METHODS
from .config import configuration_id, generation_config
from .models import MODELS
from .reporting import completion_counts
from .storage import output_lock, prepare_output, read_configuration, select_sources, stored_cases


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--method", required=True, type=str.upper, choices=METHODS)
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Contrast weight (default: 1.0). Use 0 for the original video branch only.")
    parser.add_argument("--beta", type=float, help="VKCD/TCD candidate threshold in (0, 1] (default: 0.1).")
    parser.add_argument("--season-beta", type=float,
                        help="SEASON temporal mixing in [0, 1] (default: 0.33).")
    parser.add_argument("--category", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--case-id", nargs="+", action="extend", default=[])
    parser.add_argument("--stage", choices=("both", "qa", "judge"), default="both")
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU for QA (default: 0).")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    advanced = parser.add_argument_group("advanced options")
    advanced.add_argument("--max-new-tokens", type=int, default=8192, help="Total output budget (default: 8192).")
    advanced.add_argument("--thinking-token-budget", type=int, default=6144, help="Reasoning budget (default: 6144).")
    advanced.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    advanced.add_argument("--batch-size", help="TCD/SEASON samples per batch or auto (default: auto).")
    advanced.add_argument("--max-batch-size", type=int, help="TCD/SEASON auto batch ceiling (default: 32).")
    advanced.add_argument("--autotune-batch", action="store_true", help="Tune the TCD/SEASON batch size online.")
    advanced.add_argument("--noise-step", type=int, help="SEASON spatial noise step (default: 10).")
    advanced.add_argument("--noise-seed", type=int, help="SEASON spatial noise seed (default: 42).")
    advanced.add_argument("--judge-concurrency", type=int, default=32)
    advanced.add_argument("--judge-rpm", type=float, default=60)
    advanced.add_argument("--openrouter-concurrency", type=int, default=32)
    advanced.add_argument("--openrouter-rpm", type=float, default=60)
    advanced.add_argument("--timeout", type=int, default=600)
    advanced.add_argument("--max-retries", type=int, default=4)
    return parser


def parse_args(argv):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.alpha) or args.alpha < 0:
        parser.error("--alpha must be finite and nonnegative")
    if args.method == "SEASON":
        if args.beta is not None:
            parser.error("--beta is only available for VKCD and TCD. Use --season-beta for SEASON.")
        args.season_beta = .33 if args.season_beta is None else args.season_beta
        if not 0 <= args.season_beta <= 1:
            parser.error("--season-beta must be in [0, 1]")
        args.noise_step = 10 if args.noise_step is None else args.noise_step
        args.noise_seed = 42 if args.noise_seed is None else args.noise_seed
        if not 0 <= args.noise_step <= 1000 or args.noise_seed < 0:
            parser.error("--noise-step must be in [0, 1000] and --noise-seed must be nonnegative")
        # The alpha=0 fallback uses the existing raw-logits helper.
        args.beta = .1
    else:
        if any(value is not None for value in (args.season_beta, args.noise_step, args.noise_seed)):
            parser.error("--season-beta, --noise-step and --noise-seed are only available for SEASON")
        args.beta = .1 if args.beta is None else args.beta
        if not 0 < args.beta <= 1:
            parser.error("--beta must be in (0, 1]")
    if args.method == "VKCD" and (args.batch_size is not None or args.max_batch_size is not None or args.autotune_batch):
        parser.error("Batch options are only available for TCD and SEASON")
    args.batch_size = "auto" if args.batch_size is None else args.batch_size
    args.max_batch_size = 32 if args.max_batch_size is None else args.max_batch_size
    if args.batch_size != "auto":
        try:
            args.batch_size = int(args.batch_size)
        except ValueError:
            parser.error("--batch-size must be auto or a positive integer")
        if args.batch_size <= 0:
            parser.error("--batch-size must be auto or a positive integer")
        if args.autotune_batch:
            parser.error("--autotune-batch requires --batch-size auto")
    for field in ("max_new_tokens", "max_batch_size", "judge_concurrency", "openrouter_concurrency", "timeout"):
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    for field in ("judge_rpm", "openrouter_rpm"):
        value = getattr(args, field)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{field.replace('_', '-')} must be finite and nonnegative")
    if args.gpu < 0 or args.max_retries < 0:
        parser.error("--gpu and --max-retries must be nonnegative")
    try:
        validate_thinking_token_budget(args.thinking_token_budget, args.max_new_tokens)
    except PipelineError as exc:
        parser.error(str(exc))
    # Normalize the spelling of zero before hashing the effective settings.
    args.alpha = args.alpha or 0.0
    if args.method == "SEASON":
        args.season_beta = args.season_beta or 0.0
    args.category = tuple(dict.fromkeys(args.category))
    args.case_id = tuple(dict.fromkeys(args.case_id))
    args.results_dir = args.results_dir.expanduser().resolve()
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.device = "cuda:0"
    return args


def run_experiment(args, config, emit):
    if args.stage == "judge" and not (args.output / "config.json").exists():
        emit("No saved targets for this configuration.")
        emit("QA available: 0/0")
        emit("Judge: 0/0")
        emit("Missing QA: 0")
        return 0
    require_outside_published_data(args.output / ".run.lock", args.dataset_dir)
    for group in args.category:
        require_outside_published_data(args.output / "cases" / group, args.dataset_dir)
    with output_lock(args.output):
        if args.stage == "judge":
            if read_configuration(args.output) != config:
                raise PipelineError(f"Configuration does not match the existing output: {args.output}")
            targets = []
            for path, case in stored_cases(args.output, args.category, args.case_id):
                require_outside_published_data(path, args.dataset_dir)
                require_outside_published_data(path.parent / ".locks" / (path.name + ".lock"), args.dataset_dir)
                targets.extend(case["targets"].values())
        else:
            targets = select_sources(args)
            prepare_output(args.output, config, targets, args.dataset_dir)

        if args.stage == "judge" or args.method == "VKCD":
            from cd.vkcd.execution import execute
        else:
            from .batch_execution import execute
        counts, error, interrupted = execute(args, args.output, targets, config, args.run_id)
        overall, categories = completion_counts(args.output, targets, args.category)
        for category, (required, answered, judged) in [*categories.items(), ("all", overall)]:
            if category == "all" and len(categories) == 1:
                continue
            emit(f"Category: {category}")
            qa_label = "QA available" if args.stage == "judge" else "QA"
            emit(f"{qa_label}: {answered}/{required}")
            emit("Judge: skipped" if args.stage == "qa" else f"Judge: {judged}/{answered}")
            if args.stage == "judge":
                emit(f"Missing QA: {required - answered}")
        emit(f"This run: {counts}")
        if error:
            emit(f"Run error: {error['message']}")
        if interrupted:
            return 130
        required, answered, judged = overall
        incomplete = ((args.stage != "judge" and required != answered)
                      or (args.stage != "qa" and answered != judged))
        return int(bool(error) or incomplete)


def main(argv=None):
    args = parse_args(argv)
    config = generation_config(args)
    config_id = configuration_id(config)
    args.output = args.results_dir / "cd" / args.method.lower() / args.model / config_id
    args.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
    run_dir = args.results_dir / "runs" / args.run_id
    summary = run_dir / "summary.txt"
    args.max_token_log = run_dir / "max_tokens.jsonl"
    lines = []

    def emit(line):
        lines.append(line)
        print(line, flush=True)

    try:
        for path in (args.output, summary, args.max_token_log, RUNTIME_DIR):
            require_outside_published_data(path, args.dataset_dir)
        emit(f"Method: {args.method}  Model: {args.model}  Category: {', '.join(args.category)}  Stage: {args.stage}")
        emit(f"Configuration {config_id}: {config}")
        if args.stage != "judge":
            emit(f"QA GPU: {args.gpu}")
            if args.method != "VKCD":
                emit(f"Batch size: {args.batch_size} (auto ceiling: {args.max_batch_size}, "
                     f"autotune: {args.autotune_batch})")
        atomic_write_text(summary, "\n".join(lines) + "\n")
    except (OSError, PipelineError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    try:
        status = run_experiment(args, config, emit)
    except KeyboardInterrupt:
        status = 130
    except (KeyError, TypeError, ValueError, OSError, PipelineError) as exc:
        emit(f"Error: {exc}")
        status = 1
    outcome = {0: "successful", 1: "failed", 130: "interrupted"}[status]
    emit(f"Status: {outcome}")
    try:
        atomic_write_text(summary, "\n".join(lines) + "\n")
    except (OSError, PipelineError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 130 if status == 130 else 1
    print(f"Summary: {summary}", flush=True)
    return status
