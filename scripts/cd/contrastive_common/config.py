"""Effective generation configuration shared by running and reporting."""
from evaluation.common import digest
from evaluation.qa import FINAL_ANSWER_CONTINUATION_MAX_TOKENS

from . import GENERATION_PROTOCOLS
from .models import MODELS, REVISIONS
from .sampling import sampling_config


def generation_config(args):
    config = {
        "method": args.method,
        "model": args.model,
        "model_id": MODELS[args.model],
        "revision": REVISIONS[args.model],
        "protocol": GENERATION_PROTOCOLS[args.method],
        "sampling": sampling_config(args.model, args.method),
        "reasoning_enabled": True,
        "dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
        "thinking_token_budget": args.thinking_token_budget,
        "continuation_max_tokens": FINAL_ANSWER_CONTINUATION_MAX_TOKENS,
        "alpha": args.alpha,
    }
    if args.method == "SEASON":
        config.update(season_beta=args.season_beta, noise_step=args.noise_step, noise_seed=args.noise_seed)
    else:
        config["beta"] = args.beta
    return config


def configuration_id(config):
    return digest(config)[:16]
