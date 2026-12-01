#!/usr/bin/env python3
"""Create and maintain unpublished case drafts and generated media."""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_construction.audit import command_audit
from dataset_construction.authoring import command_author, command_questions
from dataset_construction.deletion import command_delete
from dataset_construction.descriptions import command_description
from dataset_construction.generation import command_generate
from dataset_construction.settings import (
    ARK_BASE_URL, DEFAULT_CASE_DIR, DEFAULT_CASE_WORKERS, DEFAULT_REQUEST_RPM,
    DEFAULT_REQUEST_WORKERS, DEFAULT_SEEDANCE_TOTAL_WORKERS, DEFAULT_SOURCE_CASE_DIR,
    SEEDANCE_MODEL,
)
from evaluation.common import PipelineError, validate_group, validate_id
from evaluation.paths import require_outside_published_data


def _stage(subparsers: Any, name: str) -> argparse.ArgumentParser:
    return subparsers.add_parser(name)


def _group_name(value: str) -> str:
    try:
        return validate_group(value)
    except PipelineError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _entity_id(value: str) -> str:
    try:
        return validate_id(value, "ID")
    except PipelineError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _add_group(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--group", type=_group_name)


def _add_case_selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--case-id", action="append")
    _add_group(parser)


def _add_case_workers(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--case-workers", type=int, default=DEFAULT_CASE_WORKERS)


def _add_request_limits(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--openrouter-workers", type=int, default=DEFAULT_REQUEST_WORKERS
    )
    parser.add_argument("--openrouter-rpm", type=float, default=DEFAULT_REQUEST_RPM)


def _add_retries(parser: argparse.ArgumentParser, *, timeout: int = 900) -> None:
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=timeout)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    author = _stage(subparsers, "author")
    author.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_CASE_DIR)
    author.add_argument("--output-dir", type=Path, default=DEFAULT_CASE_DIR)
    author.add_argument("--case-id", action="append")
    _add_group(author)
    _add_case_workers(author)
    _add_request_limits(author)
    author.add_argument("--max-repairs", type=int, default=2)
    _add_retries(author)
    author.add_argument("--force", action="store_true")
    author.set_defaults(func=command_author)

    questions = _stage(subparsers, "questions")
    _add_case_selection(questions)
    _add_case_workers(questions)
    _add_request_limits(questions)
    questions.add_argument("--max-repairs", type=int, default=2)
    _add_retries(questions)
    questions.add_argument("--force", action="store_true")
    questions.add_argument("--video-id", action="append",
                           help="Select the shared or variant question scopes used by these videos.")
    questions.add_argument(
        "--repair-variant-context", action="store_true",
        help="Repair math variant questions in place, retaining IDs and shared questions.",
    )
    questions.add_argument("--audit-only", action="store_true",
                           help="Audit existing questions without changing them; persist actual model checks.")
    questions.set_defaults(func=command_questions)

    description = _stage(subparsers, "description")
    _add_case_selection(description)
    _add_case_workers(description)
    _add_request_limits(description)
    description.add_argument("--video-id", action="append")
    _add_retries(description)
    description.add_argument("--force", action="store_true")
    description.set_defaults(func=command_description)

    generate = _stage(subparsers, "generate")
    _add_case_selection(generate)
    _add_case_workers(generate)
    generate.add_argument("--video-id", action="append")
    generate.add_argument("--retry-failed", action="store_true")
    generate.add_argument("--regenerate", action="store_true")
    generate.add_argument("--seedance-workers", type=int, default=3)
    generate.add_argument(
        "--seedance-total-workers", type=int, default=DEFAULT_SEEDANCE_TOTAL_WORKERS
    )
    generate.add_argument(
        "--model", default=os.environ.get("SEEDANCE_MODEL", SEEDANCE_MODEL)
    )
    generate.add_argument(
        "--base-url", default=os.environ.get("ARK_BASE_URL", ARK_BASE_URL)
    )
    generate.add_argument("--ratio", default="adaptive")
    generate.add_argument("--resolution", default="720p")
    generate.add_argument("--duration", type=int, default=5)
    generate.add_argument("--poll-interval", type=int, default=30)
    generate.add_argument("--max-polls", type=int, default=120)
    generate.set_defaults(func=command_generate)

    delete = _stage(subparsers, "delete")
    delete.add_argument("--dataset-dir", type=Path, default=DEFAULT_CASE_DIR)
    delete.add_argument("--case-id", action="append", type=_entity_id, required=True)
    delete.add_argument("--video-id", action="append", type=_entity_id)
    delete.add_argument("--question-id", action="append", type=_entity_id)
    delete.add_argument("--all", action="store_true", dest="delete_all")
    _add_group(delete)
    delete.set_defaults(func=command_delete)

    audit = _stage(subparsers, "audit")
    _add_case_selection(audit)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--strict", action="store_true",
                       help="Return nonzero for audit warnings as well as structural errors.")
    audit.set_defaults(func=command_audit)
    return parser


def _validate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if getattr(args, "audit_only", False) and (args.force or args.repair_variant_context):
        parser.error("--audit-only cannot be combined with --force or --repair-variant-context")
    if getattr(args, "repair_variant_context", False):
        if args.group != "mathematics_algorithm_conflicts":
            parser.error("--repair-variant-context requires --group mathematics_algorithm_conflicts")
        if args.force:
            parser.error("--repair-variant-context cannot be combined with --force")
    if args.command == "delete":
        has_selected_items = bool(args.video_id or args.question_id)
        if args.delete_all and has_selected_items:
            parser.error(
                "delete --all cannot be combined with --video-id or --question-id"
            )
        if not args.delete_all:
            if len(args.case_id) != 1:
                parser.error(
                    "deleting videos or questions requires --case-id exactly once"
                )
            if not has_selected_items:
                parser.error("delete requires --video-id, --question-id, or --all")
    for field in ("case_workers", "openrouter_workers", "seedance_workers",
                  "seedance_total_workers", "timeout", "max_polls"):
        if hasattr(args, field) and getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be greater than zero")
    for field in ("max_repairs", "max_retries", "poll_interval"):
        if hasattr(args, field) and getattr(args, field) < 0:
            parser.error(f"--{field.replace('_', '-')} must not be negative")
    if hasattr(args, "openrouter_rpm") and (
        not math.isfinite(args.openrouter_rpm) or args.openrouter_rpm < 0
    ):
        parser.error("--openrouter-rpm must be finite and nonnegative")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate(args, parser)
    try:
        for field in ("dataset_dir", "output_dir", "output"):
            value = getattr(args, field, None)
            if value is not None:
                require_outside_published_data(value)
        return int(args.func(args))
    except PipelineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
