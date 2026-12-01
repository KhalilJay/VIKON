"""Seedance generation and persistence."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import ProxyHandler, build_opener

from evaluation.common import PipelineError
from .integrity import require_writable_case
from .paths import grouped_dir, iter_case_paths, resolve_video_path
from .result_metadata import qa_result_input_mode
from .settings import PROJECT_ROOT, VIDEO_EXTENSIONS
from .storage import atomic_write_json, load_case


def generation_error_detail(exc: Exception) -> str:
    """Keep transport causes visible without exposing keys or proxy credentials."""
    parts = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    detail = " -> ".join(parts)
    for name, value in os.environ.items():
        if value and (name.endswith("API_KEY") or name.endswith("TOKEN")):
            detail = detail.replace(value, "[REDACTED]")
    return re.sub(r"(https?://)[^/\s@]+@", r"\1[REDACTED]@", detail)

def to_plain_data(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return to_plain_data(value.model_dump())
    if hasattr(value, "dict"):
        return to_plain_data(value.dict())
    if isinstance(value, dict):
        return {str(key): to_plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_data(item) for item in value]
    if hasattr(value, "__dict__"):
        return {
            key: to_plain_data(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return value


def extract_video_urls(value: Any) -> list[str]:
    data = to_plain_data(value)
    candidates: list[tuple[int, str]] = []

    def walk(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            for key, item in obj.items():
                walk(item, f"{path}.{key}" if path else str(key))
        elif isinstance(obj, list):
            for index, item in enumerate(obj):
                walk(item, f"{path}[{index}]")
        elif isinstance(obj, str) and obj.startswith(("http://", "https://")):
            parsed = urlparse(obj)
            if not parsed.path.lower().endswith(tuple(VIDEO_EXTENSIONS)):
                return
            score = 10 if any(
                token in path.lower()
                for token in ("output", "result", "generated", "video")
            ) else 0
            if any(
                token in path.lower()
                for token in ("input", "reference", "request")
            ):
                score -= 20
            candidates.append((score, obj))

    walk(data)
    result: list[str] = []
    seen: set[str] = set()
    for _, url in sorted(candidates, key=lambda item: item[0], reverse=True):
        if url not in seen:
            seen.add(url)
            result.append(url)
    return result


def object_value(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, dict) else getattr(
        value, name, default
    )


def task_failure_detail(result: Any) -> str:
    fields = ("error", "error_code", "error_message", "message", "detail", "failure_reason")
    detail = {
        name: object_value(result, name)
        for name in fields
        if object_value(result, name) not in (None, "", {}, [])
    }
    if not detail:
        return ""
    rendered = json.dumps(detail, ensure_ascii=False, default=str)
    return ": " + rendered[:2000]


def create_ark_client(api_key: str, base_url: str) -> Any:
    try:
        from volcenginesdkarkruntime import Ark
    except ImportError as exc:
        raise PipelineError(
            'Install the Ark SDK first: pip install -U "volcengine-python-sdk[ark]"'
        ) from exc
    return Ark(api_key=api_key, base_url=base_url)


def seedance_content(video: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    """Send an optional project-local image as the exact first frame."""
    content: list[dict[str, Any]] = [{"type": "text", "text": video["seedance_prompt_en"]}]
    relative = video.get("first_frame_path")
    if relative is None:
        if video.get('qualified_reference'):
            raise PipelineError('A qualified-reference variant needs an adapted, inspected first_frame_path; text-only generation is disabled for this variant.')
        return content, None
    if not isinstance(relative, str) or not relative.strip():
        raise PipelineError("first_frame_path must be a nonempty project-relative path.")
    path = (PROJECT_ROOT / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(PROJECT_ROOT.resolve()):
        raise PipelineError("first_frame_path must stay inside the project.")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise PipelineError(f"Cannot read first frame: {relative}") from exc
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise PipelineError("First frame must be a PNG, JPEG, or WebP image.")
    content.append({"type": "image_url", "role": "first_frame", "image_url": {
        "url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    }})
    return content, hashlib.sha256(data).hexdigest()


def persist_video_state(
    *,
    case: dict[str, Any],
    case_path: Path,
    video: dict[str, Any],
    lock: threading.Lock,
    **changes: Any,
) -> None:
    with lock:
        video.update(changes)
        atomic_write_json(case_path, case)


def generate_one_video(
    *,
    client: Any,
    case: dict[str, Any],
    case_path: Path,
    video: dict[str, Any],
    args: argparse.Namespace,
    lock: threading.Lock,
) -> str:
    output_path = resolve_video_path(video["local_path"])
    status = video["status"]

    if status == "ready" and getattr(args, "regenerate", False):
        # Validate inputs before changing an existing video's state.
        seedance_content(video)
        persist_video_state(case=case, case_path=case_path, video=video, lock=lock,
                            task_id=None, status="pending", qa_results=[],
                            description=None, video_observation=None)
        status = "pending"

    if status == "ready":
        if output_path.exists() and output_path.is_file():
            return "skipped"
        replacement_status = "submitted" if video.get("task_id") else "failed"
        persist_video_state(
            case=case,
            case_path=case_path,
            video=video,
            lock=lock,
            status=replacement_status,
        )
        status = replacement_status

    if status == "failed":
        if not args.retry_failed:
            return "skipped"
        persist_video_state(
            case=case,
            case_path=case_path,
            video=video,
            lock=lock,
            task_id=None,
            status="pending",
        )
        status = "pending"

    if status == "pending":
        try:
            content, first_frame_hash = seedance_content(video)
            created = client.content_generation.tasks.create(
                model=args.model,
                content=content,
                generate_audio=False,
                resolution=args.resolution,
                duration=args.duration,
                watermark=False,
                # First-frame tasks inherit aspect ratio from the image.
                **({"ratio": args.ratio} if first_frame_hash is None else {}),
            )
        except Exception as exc:
            persist_video_state(
                case=case,
                case_path=case_path,
                video=video,
                lock=lock,
                status="failed",
            )
            raise PipelineError(
                f"Seedance create request failed: {generation_error_detail(exc)}"
            ) from exc
        task_id = object_value(created, "id")
        if not isinstance(task_id, str) or not task_id:
            persist_video_state(
                case=case,
                case_path=case_path,
                video=video,
                lock=lock,
                status="failed",
            )
            raise PipelineError("Seedance create response did not contain a task id.")
        persist_video_state(
            case=case,
            case_path=case_path,
            video=video,
            lock=lock,
            task_id=task_id,
            status="submitted",
            submitted_prompt_en=video["seedance_prompt_en"],
            submitted_first_frame_sha256=first_frame_hash,
            description=None,
            video_observation=None,
        )

    task_id = video.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise PipelineError("Submitted video has no task_id.")
    final_result: Any = None
    for poll_index in range(1, args.max_polls + 1):
        try:
            final_result = client.content_generation.tasks.get(task_id=task_id)
        except Exception as exc:
            raise PipelineError(
                f"Seedance polling failed; task remains submitted: {task_id}: "
                f"{generation_error_detail(exc)}"
            ) from exc
        task_status = str(object_value(final_result, "status", "unknown")).lower()
        print(
            f"{case['case_id']}/{video['video_id']} "
            f"[{poll_index}/{args.max_polls}] {task_status}"
        )
        if task_status == "succeeded":
            break
        if task_status == "failed":
            persist_video_state(
                case=case,
                case_path=case_path,
                video=video,
                lock=lock,
                status="failed",
            )
            raise PipelineError(f"Seedance task failed: {task_id}{task_failure_detail(final_result)}")
        if poll_index == args.max_polls:
            raise PipelineError(
                f"Seedance polling timed out; task remains submitted: {task_id}"
            )
        time.sleep(args.poll_interval)

    urls = extract_video_urls(final_result)
    if not urls:
        persist_video_state(
            case=case,
            case_path=case_path,
            video=video,
            lock=lock,
            status="failed",
        )
        raise PipelineError(f"Seedance task returned no video URL: {task_id}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    download_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".part", delete=False) as tmp:
            download_path = Path(tmp.name)
        # Signed generation-result URLs can use a different host from Ark.
        # Bypass environment proxies here as well: a dead localhost proxy must
        # not prevent downloading an already completed task.
        direct_opener = build_opener(ProxyHandler({}))
        with direct_opener.open(urls[0], timeout=120) as response:
            with download_path.open("wb") as target:
                shutil.copyfileobj(response, target)
        if download_path.stat().st_size == 0:
            raise OSError("Downloaded video file is empty.")
        download_path.replace(output_path)
    except OSError as exc:
        persist_video_state(
            case=case,
            case_path=case_path,
            video=video,
            lock=lock,
            status="submitted",
        )
        raise PipelineError(
            f"Could not download generated video; task remains submitted: {exc}"
        ) from exc
    finally:
        if download_path is not None and download_path.exists():
            download_path.unlink()
    persist_video_state(
        case=case,
        case_path=case_path,
        video=video,
        lock=lock,
        status="ready",
        require_video_observation=(video.get("require_video_observation", False)
            or (video["role"] == "conflict"
                and "mathematics_algorithm_conflicts" in Path(video["local_path"]).parts)),
        qa_results=[
            result
            for result in video["qa_results"]
            if qa_result_input_mode(result) == "description"
        ],
    )
    return "generated"


def command_generate(args: argparse.Namespace) -> int:
    api_key = os.environ.get("ARK_API_KEY", "").strip()
    if not api_key:
        raise PipelineError("Set the ARK_API_KEY environment variable.")
    selected_videos = set(args.video_id or [])
    dataset_dir = grouped_dir(args.dataset_dir, args.group)
    case_paths = iter_case_paths(dataset_dir, args.case_id)
    seedance_slots = threading.BoundedSemaphore(args.seedance_total_workers)
    failures = 0

    def run_case(case_path: Path) -> int:
        case = load_case(case_path)
        require_writable_case(case, case_path)
        videos = [
            video
            for video in case["videos"]
            if not selected_videos or video["video_id"] in selected_videos
        ]
        if selected_videos:
            missing = selected_videos - {video["video_id"] for video in videos}
            if missing:
                raise PipelineError(
                    f"Video IDs not found in {case['case_id']}: "
                    f"{', '.join(sorted(missing))}"
                )
        eligible_videos = []
        for video in videos:
            parts = Path(video["local_path"]).parts
            if len(parts) == 6 and parts[3] == "unqualified":
                print(f"Skipping unqualified video: {case['case_id']}/{video['video_id']}")
            else:
                eligible_videos.append(video)
        videos = eligible_videos
        if not videos:
            return 0
        lock = threading.Lock()

        def run(video: dict[str, Any]) -> str:
            with seedance_slots:
                client = create_ark_client(api_key, args.base_url)
                return generate_one_video(
                    client=client,
                    case=case,
                    case_path=case_path,
                    video=video,
                    args=args,
                    lock=lock,
                )

        case_failures = 0
        workers = min(args.seedance_workers, len(videos))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run, video): video for video in videos}
            for future in as_completed(futures):
                video = futures[future]
                try:
                    result = future.result()
                    print(f"{case['case_id']}/{video['video_id']}: {result}")
                except PipelineError as exc:
                    case_failures += 1
                    print(
                        f"Error generating {case['case_id']}/{video['video_id']}: {exc}",
                        file=sys.stderr,
                    )
        return case_failures

    workers = min(args.case_workers, len(case_paths))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_case, path): path for path in case_paths}
        for future in as_completed(futures):
            case_path = futures[future]
            try:
                failures += future.result()
            except PipelineError as exc:
                failures += 1
                print(f"Error generating case {case_path.stem}: {exc}", file=sys.stderr)
    return 1 if failures else 0
