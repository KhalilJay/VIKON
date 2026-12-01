"""Resolve local model directories from the offline cache."""
from __future__ import annotations

import os
from pathlib import Path

from evaluation.settings import CLI_QA_MODEL_IDS

REVISIONS = {
    "cosmos3-nano": "main",
    "cosmos3-super": "main",
    "qwen3.8-27b": "main",
    "gemma4-31b": "842da3794eaa0b77d5f08bae87a17459d91ff475",
}
MODELS = {name: CLI_QA_MODEL_IDS[name] for name in REVISIONS}
PROCESSING_FAMILIES = {
    "cosmos3-nano": "cosmos",
    "cosmos3-super": "cosmos",
    "qwen3.8-27b": "qwen",
    "gemma4-31b": "gemma",
}


def processing_family(model):
    return PROCESSING_FAMILIES.get(model, model)


def resolve_model(model):
    cache = (Path(os.environ["HF_HUB_CACHE"]) if os.environ.get("HF_HUB_CACHE") else
             Path(os.environ["HF_HOME"]) / "hub" if os.environ.get("HF_HOME") else
             Path("/cache/huggingface/hub")).expanduser().resolve()
    model_id, revision = MODELS[model], REVISIONS[model]
    detail = (f"Cannot resolve cached model {model_id} at revision {revision} in {cache}. "
              "Set HF_HUB_CACHE or HF_HOME to the offline cache.")
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError as exc:
        raise ValueError(detail + " Offline resolution requires huggingface_hub.") from exc
    cached = try_to_load_from_cache(model_id, "config.json", revision=revision, cache_dir=cache)
    if not isinstance(cached, str):
        raise ValueError(detail)
    return Path(cached).parent.resolve(strict=True)
