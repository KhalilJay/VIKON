"""QA backends, request construction and answer validation."""
from __future__ import annotations

import base64
import copy
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from .common import PipelineError, utc_now
from .qa_diagnostics import QADiagnosticStage, QADiagnostics
from .result_rules import QA_THINKING_EFFORTS
from .settings import (
    COSMOS_NANO_QA_MODEL,
    COSMOS_SUPER_QA_MODEL,
    COSMOS_QA_MODELS,
    DEFAULT_COSMOS_BASE_URL,
    DEFAULT_COSMOS_MAX_TOKENS,
    DEFAULT_GEMMA_BASE_URL,
    DEFAULT_GEMMA_MAX_TOKENS,
    DEFAULT_QWEN38_BASE_URL,
    DEFAULT_QWEN38_MAX_TOKENS,
    DEFAULT_QWEN3_VL_BASE_URL,
    DEFAULT_QWEN3_VL_MAX_TOKENS,
    DEFAULT_THINKING_TOKEN_BUDGET,
    GEMINI_ARGON_QA_MODEL,
    GEMINI_QA_MODEL,
    GEMMA_QA_MODELS,
    KIMI_QA_MODEL,
    QWEN_QA_MODEL,
    QWEN38_QA_MODEL,
    QWEN3_VL_QA_MODELS,
    QWEN3_VL_THINKING_QA_MODELS,
)
from .transport import (
    EmptyResponseTextError,
    OPENROUTER_URL,
    TransportError,
    extract_response_text,
    get_json,
    post_json,
    redact,
    require_api_key,
)


REQUEST_TIMEOUT_SECONDS = 600
QWEN_DEFAULT_BASE_HTTP_API_URL = "https://dashscope.aliyuncs.com/api/v1"
KIMI_DEFAULT_BASE_URL = "https://api.moonshot.cn/v1"
QWEN_MAX_LOCAL_VIDEO_BYTES = 100 * 1024 * 1024
KIMI_MAX_REQUEST_BODY_BYTES = 100_000_000
FINAL_ANSWER_PREFIX = "Final answer:"
FINAL_ANSWER_CONTINUATION_MAX_TOKENS = 256
FINAL_ANSWER_INSTRUCTION = (
    "Conclude with exactly one final line in this format: "
    "Final answer: <your clear, direct answer in one sentence>."
)


class MissingFinalAnswerError(PipelineError):
    """Answer text does not contain a valid final-answer line."""

    def __init__(self, message: str, *, raw_response: dict[str, Any] | None = None,
                 request_payload: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.request_payload = request_payload


class TruncatedAnswerError(PipelineError):
    """A local QA response stopped at its output token limit."""

    def __init__(self, message: str, *, raw_response: dict[str, Any],
                 generation_parameters: dict[str, Any],
                 request_payload: dict[str, Any]) -> None:
        super().__init__(message)
        self.timestamp = utc_now()
        self.raw_response = raw_response
        self.generation_parameters = generation_parameters
        self.request_payload = request_payload


def prepare_final_answer_continuation(
    error: MissingFinalAnswerError | TruncatedAnswerError, service: str,
    *, qa_model: str,
) -> dict[str, Any]:
    """Preserve the first request and append its complete assistant response."""
    response, original = error.raw_response, error.request_payload
    if response is None or not original:
        raise PipelineError("Final-answer continuation requires the first response and request.")
    try:
        answer = extract_response_text(response, service)
    except EmptyResponseTextError:
        answer = ""
    reasoning = response_reasoning(response)
    prefill = answer + "\n" + FINAL_ANSWER_PREFIX
    # The service sees the complete conversation. The saved body keeps
    # separately returned reasoning in its own field.
    assistant_message = {"role": "assistant", "content": reasoning + "\n" + prefill if reasoning else prefill}
    payload = copy.deepcopy(original)
    payload["messages"].append(assistant_message)
    payload.update(continue_final_message=True, add_generation_prompt=False,
                   echo=False, max_tokens=FINAL_ANSWER_CONTINUATION_MAX_TOKENS)
    payload.pop("thinking_token_budget", None)
    if qa_model in QWEN3_VL_THINKING_QA_MODELS:
        # vLLM 0.29.0 otherwise parses the pure answer suffix as reasoning.
        # Qwen3-VL Thinking's fixed template ignores this parser-only hint.
        payload.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
    return {"prefill": prefill, "reasoning": reasoning, "request_payload": payload}


def response_reasoning(response: dict[str, Any]) -> str | None:
    message = response["choices"][0]["message"]
    for field in ("reasoning", "reasoning_content"):
        value = message.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".mov": "video/mov",
    ".avi": "video/avi",
    ".webm": "video/webm",
}


PayloadBuilder = Callable[[str, str, str | None], dict[str, Any]]
EndpointResolver = Callable[[], str]


@dataclass(frozen=True)
class QABackend:
    model: str
    api_key_variable: str | None
    service: str
    endpoint: EndpointResolver | None
    build_payload: PayloadBuilder | None
    max_body_bytes: int | None = None

    def require_api_key(self) -> str:
        return require_api_key(self.api_key_variable) if self.api_key_variable else ""

    def encode_video(self, video_path: Path) -> str:
        return encode_video_as_data_url(video_path)

    def send_request(
        self,
        payload: dict[str, Any],
        api_key: str,
        timeout: int,
    ) -> dict[str, Any]:
        if self.endpoint is None:
            raise PipelineError(f"{self.service} does not use the JSON HTTP transport.")
        return post_json(
            url=self.endpoint(),
            payload=payload,
            api_key=api_key,
            timeout=timeout,
            service=self.service,
            max_body_bytes=self.max_body_bytes,
        )

    def extract_answer(self, response: dict[str, Any]) -> str:
        return extract_response_text(response, self.service)


def encode_video_as_data_url(video_path: Path) -> str:
    mime = VIDEO_MIME_TYPES.get(video_path.suffix.lower())
    if mime is None:
        supported = ", ".join(sorted(VIDEO_MIME_TYPES))
        raise PipelineError(
            f"Unsupported video format. Supported extensions: {supported}."
        )
    try:
        encoded = base64.b64encode(video_path.read_bytes()).decode("ascii")
    except OSError as exc:
        raise PipelineError(f"Could not read video file: {exc}") from exc
    return f"data:{mime};base64,{encoded}"


def _compatible_endpoint(variable: str, default: str) -> str:
    base_url = os.environ.get(variable, "").strip().rstrip("/") or default
    return f"{base_url}/chat/completions"


def _local_base_url(model: str) -> str:
    config = LOCAL_QA_CONFIGS[model]
    return (
        os.environ.get(config.base_url_variable, "").strip().rstrip("/")
        or config.default_base_url
    )


def _local_video_uri(video_path: Path, service: str) -> str:
    if video_path.suffix.lower() != ".mp4":
        raise PipelineError(f"{service} requires an MP4 video: {video_path}")
    try:
        resolved = video_path.resolve(strict=True)
        if not resolved.is_file():
            raise PipelineError(f"{service} video is not a file: {video_path}")
        return resolved.as_uri()
    except (OSError, ValueError) as exc:
        raise PipelineError(
            f"Could not create a file URI for {service} video {video_path}: {exc}"
        ) from exc


def _dashscope_base_http_api_url() -> str:
    base_url = (
        os.environ.get("DASHSCOPE_BASE_HTTP_API_URL", "").strip()
        or os.environ.get("QWEN_BASE_URL", "").strip()
        or QWEN_DEFAULT_BASE_HTTP_API_URL
    ).rstrip("/")
    compatible_suffix = "/compatible-mode/v1"
    if base_url.endswith(compatible_suffix):
        base_url = f"{base_url[:-len(compatible_suffix)]}/api/v1"
    if not base_url.startswith("https://"):
        raise TransportError("Qwen base URL must use HTTPS.")
    return base_url


def _require_dashscope_sdk() -> ModuleType:
    try:
        import dashscope  # type: ignore[import-not-found]
    except ImportError as exc:
        raise PipelineError(
            'Qwen QA requires DashScope Python SDK 1.24.6 or newer. Install it with: '
            'python -m pip install -U "dashscope>=1.24.6"'
        ) from exc
    version = getattr(dashscope, "__version__", None)
    if isinstance(version, str):
        numeric_version = tuple(
            int(part) for part in version.split(".")[:3] if part.isdigit()
        )
        if numeric_version and numeric_version < (1, 24, 6):
            raise PipelineError(
                f"Qwen QA requires DashScope Python SDK 1.24.6 or newer "
                f"(installed: {version}). Upgrade it with: "
                'python -m pip install -U "dashscope>=1.24.6"'
            )
    return dashscope


def _qwen_video_uri(video_path: Path) -> str:
    if video_path.suffix.lower() not in VIDEO_MIME_TYPES:
        supported = ", ".join(sorted(VIDEO_MIME_TYPES))
        raise PipelineError(
            f"Unsupported video format. Supported extensions: {supported}."
        )
    try:
        size = video_path.stat().st_size
    except OSError as exc:
        raise PipelineError(f"Could not stat video file: {exc}") from exc
    if size > QWEN_MAX_LOCAL_VIDEO_BYTES:
        raise PipelineError(
            f"Video is too large for Qwen local-file input ({size} bytes; maximum "
            f"{QWEN_MAX_LOCAL_VIDEO_BYTES} bytes). Use a public URL or OSS for videos "
            "larger than 100 MiB."
        )
    try:
        return video_path.resolve().as_uri()
    except (OSError, ValueError) as exc:
        raise PipelineError(f"Could not create a file URI for {video_path}: {exc}") from exc


def _response_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _normalize_dashscope_response(response: Any) -> dict[str, Any]:
    status_code = _response_field(response, "status_code")
    if status_code is not None:
        try:
            status_number = int(status_code)
        except (TypeError, ValueError):
            status_number = None
        if status_number is not None and status_number != 200:
            code = _response_field(response, "code")
            message = _response_field(response, "message", "Request failed")
            detail = f"{code}: {message}" if code else str(message)
            raise TransportError(
                f"Qwen request failed (HTTP {status_number}): {detail}"
            )

    output = _response_field(response, "output")
    choices = _response_field(output, "choices")
    if not isinstance(choices, (list, tuple)) or not choices:
        raise TransportError("Qwen response did not contain an answer choice.")
    message = _response_field(choices[0], "message")
    if not isinstance(message, Mapping) and not any(
        hasattr(message, field) for field in ("content", "role", "reasoning_content")
    ):
        raise TransportError("Qwen response did not contain a message.")
    content = _response_field(message, "content")
    if isinstance(content, str):
        answer = content
    elif isinstance(content, (list, tuple)):
        answer = "".join(
            text
            for part in content
            if isinstance((text := _response_field(part, "text")), str)
        )
        if not answer.strip() and any(
            (not isinstance(part, Mapping) and not hasattr(part, "text"))
            or (_response_field(part, "text") is not None
                and not isinstance(_response_field(part, "text"), str))
            for part in content
        ):
            raise TransportError("Qwen response did not contain textual content.")
    else:
        if content is not None:
            raise TransportError("Qwen response did not contain textual content.")
        answer = ""
    normalized_message = {"content": answer}
    for field in ("reasoning", "reasoning_content"):
        reasoning = _response_field(message, field)
        if isinstance(reasoning, str) and reasoning.strip():
            normalized_message[field] = reasoning
    return {"choices": [{"message": normalized_message,
                         "finish_reason": _response_field(choices[0], "finish_reason")}]}

def _send_qwen_request(
    *,
    prompt_text: str,
    video_uri: str | None,
    thinking_effort: str | None,
    api_key: str,
    timeout: int,
) -> dict[str, Any]:
    if thinking_effort not in (None, "default"):
        raise PipelineError("Qwen thinking effort must be none or default.")
    dashscope = _require_dashscope_sdk()
    content: list[dict[str, Any]] = []
    if video_uri is not None:
        content.append({"video": video_uri, "fps": 1})
    content.append({"text": prompt_text})
    messages = [{"role": "user", "content": content}]
    try:
        response = dashscope.MultiModalConversation.call(
            api_key=api_key,
            model=QWEN_QA_MODEL,
            messages=messages,
            enable_thinking=thinking_effort is not None,
            request_timeout=timeout,
        )
    except Exception as exc:
        raise TransportError(
            f"Qwen request failed: {redact(str(exc), api_key)}"
        ) from exc
    return _normalize_dashscope_response(response)


def _gemini_payload(
    prompt_text: str,
    video_data_url: str,
    thinking_effort: str | None,
) -> dict[str, Any]:
    if thinking_effort != "default":
        raise PipelineError("Gemini 3.1 Pro thinking effort must be default.")
    return {
        "model": GEMINI_QA_MODEL,
        "temperature": 0.0,
        "reasoning": {"effort": "medium"},
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": video_data_url}},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ],
    }


def _gemini_argon_payload(
    prompt_text: str,
    video_data_url: str,
    thinking_effort: str | None,
) -> dict[str, Any]:
    payload = _gemini_argon_description_payload(prompt_text, thinking_effort)
    payload["messages"][0]["content"] = [
        {"type": "video_url", "video_url": {"url": video_data_url}},
        {"type": "text", "text": prompt_text},
    ]
    return payload


def _kimi_payload(
    prompt_text: str,
    video_data_url: str,
    thinking_effort: str | None,
) -> dict[str, Any]:
    if thinking_effort != "default":
        raise PipelineError(
            "Kimi K3 cannot disable thinking; use default (effective max)."
        )
    # The service fixes temperature=1 and defaults reasoning_effort to max.
    # Those fields and completion-token caps are intentionally not sent.
    return {
        "model": KIMI_QA_MODEL,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": video_data_url}},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ],
    }


def _question_prompt(question: str) -> str:
    return f"{question}\n\n{FINAL_ANSWER_INSTRUCTION}"


def _video_question_prompt(
    question: str,
    *,
    work_title: str | None,
    work_title_prefix: bool,
    based: bool = False,
) -> str:
    if work_title_prefix:
        if not work_title:
            raise PipelineError("A work title is required when its prefix is enabled.")
        question = f"This is a video clip from the work {work_title}. {question}"
    if based:
        question = f"Answer the question based on the video.\n\n{question}"
    return _question_prompt(question)


def _description_prompt(context: str, question: str) -> str:
    return f"{context}\n\nQuestion:\n{_question_prompt(question)}"


def extract_final_answer(raw_answer: str) -> str:
    """Accept the final-answer marker anywhere on the last non-empty line."""
    lines = raw_answer.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    final_line = lines[-1].strip() if lines else ""
    _, marker, final_answer = final_line.rpartition(FINAL_ANSWER_PREFIX)
    final_answer = final_answer.strip()
    if not marker or not final_answer:
        raise MissingFinalAnswerError(
            f"QA response's last non-empty line must contain "
            f"'{FINAL_ANSWER_PREFIX}' followed by a non-empty answer."
        )
    return final_answer


def _gemini_description_payload(
    prompt_text: str,
    thinking_effort: str | None,
) -> dict[str, Any]:
    if thinking_effort != "default":
        raise PipelineError("Gemini 3.1 Pro thinking effort must be default.")
    return {
        "model": GEMINI_QA_MODEL,
        "temperature": 0.0,
        "reasoning": {"effort": "medium"},
        "stream": False,
        "messages": [{"role": "user", "content": prompt_text}],
    }


def _gemini_argon_description_payload(
    prompt_text: str,
    thinking_effort: str | None,
) -> dict[str, Any]:
    if thinking_effort != "default":
        raise PipelineError("Gemini 4 Argon thinking effort must be default.")
    # Send the experiment's temperature explicitly; omit top_p and top_k.
    return {
        "model": GEMINI_ARGON_QA_MODEL,
        "temperature": 0.0,
        "reasoning": {"effort": "medium"},
        "stream": False,
        "messages": [{"role": "user", "content": prompt_text}],
    }


def _kimi_description_payload(
    prompt_text: str,
    thinking_effort: str | None,
) -> dict[str, Any]:
    if thinking_effort != "default":
        raise PipelineError(
            "Kimi K3 cannot disable thinking; use default (effective max)."
        )
    return {
        "model": KIMI_QA_MODEL,
        "stream": False,
        "messages": [{"role": "user", "content": prompt_text}],
    }


def _cosmos_prompt(prompt_text: str, thinking_effort: str | None) -> str:
    if not prompt_text.endswith(FINAL_ANSWER_INSTRUCTION):
        raise PipelineError("Cosmos question is missing its final-answer instruction.")
    task = prompt_text[: -len(FINAL_ANSWER_INSTRUCTION)].rstrip()
    if thinking_effort is None:
        return prompt_text
    elif thinking_effort == "default":
        instruction = (
            "Answer the question using the following format:\n"
            "<think>\nYour reasoning.\n</think>\n"
            "Write your final answer immediately after the </think> tag."
        )
    else:
        raise PipelineError("Cosmos thinking effort must be none or default.")
    return f"{task}\n\n{instruction}\n\n{FINAL_ANSWER_INSTRUCTION}"


def validate_thinking_token_budget(thinking_token_budget: int, max_tokens: int) -> None:
    if thinking_token_budget <= 0:
        raise PipelineError("--thinking-token-budget must be greater than zero")
    if thinking_token_budget >= max_tokens:
        raise PipelineError(
            "--thinking-token-budget must be strictly less than the selected "
            "model's max-tokens budget when thinking is enabled"
        )


def _cosmos_payload(
    *,
    prompt_text: str,
    video_uri: str | None,
    thinking_effort: str | None,
    served_model_id: str,
    max_tokens: int,
    thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET,
) -> dict[str, Any]:
    content: str | list[dict[str, Any]] = _cosmos_prompt(
        prompt_text, thinking_effort
    )
    if video_uri is not None:
        content = [
            {"type": "video_url", "video_url": {"url": video_uri}},
            {"type": "text", "text": content},
        ]
    payload: dict[str, Any] = {
        "model": served_model_id,
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": content},
        ],
    }
    if thinking_effort is None:
        payload["bad_words"] = ["<think>", "</think>"]
    elif thinking_effort == "default":
        validate_thinking_token_budget(thinking_token_budget, max_tokens)
        payload["thinking_token_budget"] = thinking_token_budget
    if video_uri is not None:
        # The Qwen3VL loader samples by fps even with num_frames=-1. Use the
        # generic loader to pass every decoded frame to the HF video processor,
        # which then performs the single 1 fps sampling pass.
        payload["media_io_kwargs"] = {
            "video": {"video_backend": "opencv", "num_frames": -1, "fps": -1}
        }
        payload["mm_processor_kwargs"] = {"fps": 1, "do_sample_frames": True}
    return payload


def _gemma_payload(
    *,
    prompt_text: str,
    video_uri: str | None,
    thinking_effort: str | None,
    served_model_id: str,
    max_tokens: int,
    thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET,
) -> dict[str, Any]:
    if thinking_effort not in (None, "default"):
        raise PipelineError("Gemma 4 thinking effort must be none or default.")
    content: str | list[dict[str, Any]] = prompt_text
    if video_uri is not None:
        content = [
            {"type": "video_url", "video_url": {"url": video_uri}},
            {"type": "text", "text": prompt_text},
        ]
    payload: dict[str, Any] = {
        "model": served_model_id,
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": thinking_effort == "default"},
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": content},
        ],
    }
    if thinking_effort == "default":
        validate_thinking_token_budget(thinking_token_budget, max_tokens)
        payload["thinking_token_budget"] = thinking_token_budget
    if video_uri is not None:
        # Sample once at 1 fps in the loader, without a fixed frame-count cap.
        # Gemma's vLLM processor uses 70 tokens per frame; no resampling applies.
        payload["media_io_kwargs"] = {
            "video": {"video_backend": "opencv", "num_frames": -1, "fps": 1}
        }
    return payload


def _qwen38_payload(
    *,
    prompt_text: str,
    video_uri: str | None,
    thinking_effort: str | None,
    served_model_id: str,
    max_tokens: int,
    thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET,
) -> dict[str, Any]:
    if thinking_effort not in (None, "default"):
        raise PipelineError("Qwen3.8-27B thinking effort must be none or default.")
    thinking = thinking_effort == "default"
    template_kwargs: dict[str, Any] = {"enable_thinking": thinking}
    if thinking:
        template_kwargs["reasoning_effort"] = "xhigh"
    content: str | list[dict[str, Any]] = prompt_text
    if video_uri is not None:
        content = [
            {"type": "video_url", "video_url": {"url": video_uri}},
            {"type": "text", "text": prompt_text},
        ]
    payload: dict[str, Any] = {
        "model": served_model_id,
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": template_kwargs,
        "messages": [{"role": "user", "content": content}],
    }
    if thinking:
        validate_thinking_token_budget(thinking_token_budget, max_tokens)
        payload["thinking_token_budget"] = thinking_token_budget
    if video_uri is not None:
        # Keep original frames in the loader; the HF processor samples once at
        # 1 fps, retaining Qwen's normal frame-count bounds.
        payload["media_io_kwargs"] = {
            "video": {"video_backend": "opencv", "num_frames": -1, "fps": -1}
        }
        payload["mm_processor_kwargs"] = {"fps": 1, "do_sample_frames": True}
    return payload


def _qwen3_vl_payload(
    *,
    prompt_text: str,
    video_uri: str | None,
    thinking_effort: str | None,
    served_model_id: str,
    max_tokens: int,
    thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET,
) -> dict[str, Any]:
    if served_model_id not in QWEN3_VL_QA_MODELS:
        raise PipelineError(f"Unsupported Qwen3-VL served model: {served_model_id}")
    if thinking_effort not in QA_THINKING_EFFORTS[served_model_id]:
        raise PipelineError(f"Unsupported reasoning setting for {served_model_id}")
    content: str | list[dict[str, Any]] = prompt_text
    if video_uri is not None:
        content = [
            {"type": "video_url", "video_url": {"url": video_uri}},
            {"type": "text", "text": prompt_text},
        ]
    payload: dict[str, Any] = {
        "model": served_model_id,
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "messages": [{"role": "user", "content": content}],
    }
    if served_model_id in QWEN3_VL_THINKING_QA_MODELS:
        validate_thinking_token_budget(thinking_token_budget, max_tokens)
        payload["thinking_token_budget"] = thinking_token_budget
    if video_uri is not None:
        payload["media_io_kwargs"] = {
            "video": {"video_backend": "opencv", "num_frames": -1, "fps": -1}
        }
        payload["mm_processor_kwargs"] = {"fps": 1, "do_sample_frames": True}
    return payload


@dataclass(frozen=True)
class LocalQAConfig:
    base_url_variable: str
    default_base_url: str
    max_tokens_argument: str
    default_max_tokens: int
    build_payload: Callable[..., dict[str, Any]]


COSMOS_QA_CONFIG = LocalQAConfig(
    "COSMOS_BASE_URL", DEFAULT_COSMOS_BASE_URL,
    "cosmos_max_tokens", DEFAULT_COSMOS_MAX_TOKENS, _cosmos_payload,
)
QWEN3_VL_QA_CONFIG = LocalQAConfig(
    "QWEN3_VL_BASE_URL", DEFAULT_QWEN3_VL_BASE_URL,
    "qwen3_vl_max_tokens", DEFAULT_QWEN3_VL_MAX_TOKENS, _qwen3_vl_payload,
)
GEMMA_QA_CONFIG = LocalQAConfig(
    "GEMMA_BASE_URL", DEFAULT_GEMMA_BASE_URL,
    "gemma_max_tokens", DEFAULT_GEMMA_MAX_TOKENS, _gemma_payload,
)
LOCAL_QA_CONFIGS = {
    **{model: COSMOS_QA_CONFIG for model in COSMOS_QA_MODELS},
    **{model: QWEN3_VL_QA_CONFIG for model in QWEN3_VL_QA_MODELS},
    **{model: GEMMA_QA_CONFIG for model in GEMMA_QA_MODELS},
    QWEN38_QA_MODEL: LocalQAConfig(
        "QWEN38_BASE_URL", DEFAULT_QWEN38_BASE_URL,
        "qwen38_max_tokens", DEFAULT_QWEN38_MAX_TOKENS, _qwen38_payload,
    ),
}


def local_qa_max_tokens(args: Any) -> int | None:
    config = LOCAL_QA_CONFIGS.get(args.qa_model)
    return getattr(args, config.max_tokens_argument) if config is not None else None


GEMINI_BACKEND = QABackend(
    model=GEMINI_QA_MODEL,
    api_key_variable="OPENROUTER_API_KEY",
    service="OpenRouter",
    endpoint=lambda: OPENROUTER_URL,
    build_payload=_gemini_payload,
)
GEMINI_ARGON_BACKEND = QABackend(
    model=GEMINI_ARGON_QA_MODEL,
    api_key_variable="OPENROUTER_API_KEY",
    service="OpenRouter",
    endpoint=lambda: OPENROUTER_URL,
    build_payload=_gemini_argon_payload,
)
QWEN_BACKEND = QABackend(
    model=QWEN_QA_MODEL,
    api_key_variable="DASHSCOPE_API_KEY",
    service="Qwen",
    endpoint=None,
    build_payload=None,
)
KIMI_BACKEND = QABackend(
    model=KIMI_QA_MODEL,
    api_key_variable="MOONSHOT_API_KEY",
    service="Kimi",
    endpoint=lambda: _compatible_endpoint("MOONSHOT_BASE_URL", KIMI_DEFAULT_BASE_URL),
    build_payload=_kimi_payload,
    max_body_bytes=KIMI_MAX_REQUEST_BODY_BYTES,
)


def _cosmos_backend(model: str) -> QABackend:
    return QABackend(
        model=model,
        api_key_variable=None,
        service=model.rsplit("/", 1)[-1],
        endpoint=lambda: f"{_local_base_url(model)}/chat/completions",
        build_payload=None,
    )


COSMOS_NANO_BACKEND = _cosmos_backend(COSMOS_NANO_QA_MODEL)
COSMOS_SUPER_BACKEND = _cosmos_backend(COSMOS_SUPER_QA_MODEL)


def _gemma_backend(model: str) -> QABackend:
    return QABackend(
        model=model,
        api_key_variable=None,
        service=model.rsplit("/", 1)[-1],
        endpoint=lambda: f"{_local_base_url(model)}/chat/completions",
        build_payload=None,
    )


QWEN38_BACKEND = QABackend(
    model=QWEN38_QA_MODEL,
    api_key_variable=None,
    service="Qwen3.8-27B",
    endpoint=lambda: f"{_local_base_url(QWEN38_QA_MODEL)}/chat/completions",
    build_payload=None,
)


def _qwen3_vl_backend(model: str) -> QABackend:
    return QABackend(
        model=model,
        api_key_variable=None,
        service=model.rsplit("/", 1)[-1],
        endpoint=lambda: f"{_local_base_url(model)}/chat/completions",
        build_payload=None,
    )


QA_BACKENDS = {
    backend.model: backend
    for backend in (
        GEMINI_BACKEND, GEMINI_ARGON_BACKEND, QWEN_BACKEND, KIMI_BACKEND,
        COSMOS_NANO_BACKEND, COSMOS_SUPER_BACKEND, QWEN38_BACKEND,
        *(_gemma_backend(model) for model in GEMMA_QA_MODELS),
        *(_qwen3_vl_backend(model) for model in QWEN3_VL_QA_MODELS),
    )
}


def get_backend(model: str) -> QABackend:
    try:
        return QA_BACKENDS[model]
    except KeyError as exc:
        raise PipelineError(f"Unsupported QA model: {model}") from exc


def qa_service_endpoint(model: str) -> str:
    """Return the configured endpoint used to group shared service limits."""
    backend = get_backend(model)
    return backend.endpoint() if backend.endpoint else _dashscope_base_http_api_url()


def prepare_video_input(model: str, video_path: Path) -> str:
    """Prepare the backend's existing upload URI, local URI or Base64 encoding."""
    if not video_path.is_file() or not video_path.stat().st_size:
        raise PipelineError(f"Video was not found or is empty: {video_path}")
    if model == QWEN_QA_MODEL:
        return _qwen_video_uri(video_path)
    backend = get_backend(model)
    if model in LOCAL_QA_CONFIGS:
        return _local_video_uri(video_path, backend.service)
    return backend.encode_video(video_path)


def run_qa_once(
    *,
    input_mode: str,
    video_path: Path | None,
    context_text: str | None,
    work_title: str | None,
    question: dict[str, Any],
    thinking_effort: str | None,
    qa_model: str,
    api_key: str,
    timeout: int,
    local_served_model_id: str | None = None,
    local_max_tokens: int | None = None,
    thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET,
    diagnostics: QADiagnostics | None = None,
    diagnostic_stage: QADiagnosticStage = "main",
    prepared_video_input: str | None = None,
    final_answer_continuation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one request; the scheduler owns admission, retries and failures."""
    backend = get_backend(qa_model)
    if final_answer_continuation is not None and qa_model not in LOCAL_QA_CONFIGS:
        raise PipelineError("Assistant final-answer continuation requires a local QA model.")
    if input_mode == "video":
        if video_path is None:
            raise PipelineError("Video input requires a local video path.")
        if prepared_video_input is not None:
            video_input = prepared_video_input
        else:
            video_input = prepare_video_input(qa_model, video_path)
    elif input_mode == "description":
        if context_text is None:
            raise PipelineError("Description input requires context text.")
        video_input = None
    elif input_mode == "question_only":
        video_input = None
    else:
        raise PipelineError(f"Unsupported QA input mode: {input_mode}")
    if input_mode == "video":
        prompt_text = _video_question_prompt(
            question["text_en"],
            work_title=work_title,
            work_title_prefix=work_title is not None,
            based=True,
        )
    elif input_mode == "description":
        prompt_text = _description_prompt(context_text, question["text_en"])
    else:
        prompt_text = _question_prompt(question["text_en"])
    payload: dict[str, Any] = {}
    try:
        if qa_model == QWEN_QA_MODEL:
            response = _send_qwen_request(
                prompt_text=prompt_text,
                video_uri=video_input,
                thinking_effort=thinking_effort,
                api_key=api_key,
                timeout=timeout,
            )
        else:
            if final_answer_continuation is not None:
                payload = final_answer_continuation["request_payload"]
            elif qa_model in LOCAL_QA_CONFIGS:
                if local_served_model_id is None:
                    raise PipelineError(f"{backend.service} served model ID is missing.")
                config = LOCAL_QA_CONFIGS[qa_model]
                payload = config.build_payload(
                    prompt_text=prompt_text,
                    video_uri=video_input,
                    thinking_effort=thinking_effort,
                    served_model_id=local_served_model_id,
                    max_tokens=(local_max_tokens if local_max_tokens is not None
                                else config.default_max_tokens),
                    thinking_token_budget=thinking_token_budget,
                )
            elif input_mode != "video" and qa_model == GEMINI_QA_MODEL:
                payload = _gemini_description_payload(prompt_text, thinking_effort)
            elif input_mode != "video" and qa_model == GEMINI_ARGON_QA_MODEL:
                payload = _gemini_argon_description_payload(prompt_text, thinking_effort)
            elif input_mode != "video" and qa_model == KIMI_QA_MODEL:
                payload = _kimi_description_payload(prompt_text, thinking_effort)
            elif backend.build_payload is None or video_input is None:
                raise PipelineError(
                    f"{backend.service} does not use a Base64 payload builder."
                )
            else:
                payload = backend.build_payload(
                    prompt_text, video_input, thinking_effort
                )
            response = backend.send_request(payload, api_key, timeout)
        choices = response.get("choices")
        finish_reason = (choices[0].get("finish_reason")
                         if isinstance(choices, list) and choices
                         and isinstance(choices[0], dict) else None)
        if finish_reason in ("length", "max_tokens"):
            config = LOCAL_QA_CONFIGS.get(qa_model)
            hint = (f"increase --{config.max_tokens_argument.replace('_', '-')} "
                    if config else "increase the service output budget ")
            message = (
                f"{backend.service} final-answer continuation was truncated at "
                f"max_tokens={FINAL_ANSWER_CONTINUATION_MAX_TOKENS}; rerun this QA."
                if final_answer_continuation is not None else
                f"{backend.service} answer was truncated at max_tokens; {hint}and rerun this QA."
            )
            raise TruncatedAnswerError(
                message,
                raw_response=response,
                generation_parameters={key: value for key, value in payload.items() if key != "messages"},
                request_payload=payload,
            )
        if finish_reason not in (None, "stop"):
            raise PipelineError(f"{backend.service} answer did not finish normally: {finish_reason}")
        raw_answer = backend.extract_answer(response)
        if final_answer_continuation is not None:
            raw_answer = final_answer_continuation["prefill"] + raw_answer
        final_answer = extract_final_answer(raw_answer)
    except (EmptyResponseTextError, MissingFinalAnswerError) as exc:
        if diagnostics is not None:
            diagnostics.record(diagnostic_stage, "missing_final_answer")
        raise MissingFinalAnswerError(
            str(exc), raw_response=response, request_payload=payload,
        ) from exc
    except TruncatedAnswerError:
        if diagnostics is not None:
            diagnostics.record(
                diagnostic_stage,
                "final_answer_continuation_max_tokens_truncated"
                if final_answer_continuation is not None else "max_tokens_truncated",
            )
        raise
    result = {"question": question["text_en"], "raw_answer": raw_answer, "final_answer": final_answer}
    reasoning = response_reasoning(response)
    if final_answer_continuation is not None:
        first_reasoning = final_answer_continuation["reasoning"]
        if first_reasoning:
            reasoning = first_reasoning + "\n" + reasoning if reasoning and reasoning != first_reasoning else first_reasoning
    if reasoning:
        result["reasoning"] = reasoning
    return result


def _local_served_model_id(model: str, timeout: int) -> str:
    service = get_backend(model).service
    response = get_json(
        url=f"{_local_base_url(model)}/models",
        timeout=min(timeout, 10),
        service=service,
    )
    models = response.get("data")
    if not isinstance(models, list) or not models:
        raise PipelineError(f"{service} /models returned no served models.")
    ids = [
        item.get("id")
        for item in models
        if isinstance(item, dict)
        and isinstance(item.get("id"), str)
        and item["id"].strip()
    ]
    if len(ids) != len(models):
        raise PipelineError(f"{service} /models returned an invalid model ID.")
    if model in ids:
        return model
    if model in QWEN3_VL_QA_MODELS:
        raise PipelineError(
            f"{service} /models must include the exact model ID {model}; "
            f"served models: {', '.join(ids)}. Switch the service weights first."
        )
    if len(ids) == 1:
        return ids[0]
    raise PipelineError(
        f"{service} /models returned multiple models without a unique "
        f"{model} entry: {', '.join(ids)}."
    )


def preflight_qa_backend(args: Any) -> str | None:
    if args.qa_model == QWEN_QA_MODEL:
        _require_dashscope_sdk().base_http_api_url = _dashscope_base_http_api_url()
    if args.qa_model in LOCAL_QA_CONFIGS:
        return _local_served_model_id(args.qa_model, args.timeout)
    return None
