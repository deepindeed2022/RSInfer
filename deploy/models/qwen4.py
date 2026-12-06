"""Single-device eager text reference for Qwen4-35B-A3B."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from deploy.models.hf import text_config

NAME = "qwen4"
SERVED_NAME = "Qwen4-35B-A3B"
PAGE_SIZE = 16
WORKER_ONLY = frozenset({"models.qwen4", "state.qwen4_reference"})


def matches(cfg: dict[str, Any]) -> bool:
    return cfg.get("model_type") == "qwen4_moe" or (
        "Qwen4MoeForConditionalGeneration" in (cfg.get("architectures") or [])
    )


def add_arguments(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--qwen4-python", type=Path,
        help="Python in a separate environment with PyTorch, Transformers >= 5.26 and Accelerate",
    )


def prepare(args: argparse.Namespace, model: Path) -> None:
    if args.ranks != 1 or (args.gpus and len(args.gpus.split(",")) != 1):
        raise SystemExit("the Qwen4 reference recipe requires one worker")
    if args.layers or args.dummy or args.weights:
        raise SystemExit("the Qwen4 reference recipe requires the complete checkpoint")
    if not any(model.glob("*.safetensors")):
        raise SystemExit(f"no Qwen4 checkpoint weights in {model}")
    if args.cuda_graph != "off" or args.speculative_algorithm or args.overlap:
        raise SystemExit("the Qwen4 reference recipe requires eager non-speculative serving")
    if args.hicache_size or args.hicache_storage_backend:
        raise SystemExit("the Qwen4 reference recipe does not support prefix cache tiers")
    if args.kv_dtype != "auto":
        raise SystemExit("the Qwen4 reference recipe uses the model dtype for KV state")
    if args.qwen4_python is None or not os.access(args.qwen4_python, os.X_OK) or not args.qwen4_python.is_file():
        raise SystemExit("Qwen4 requires --qwen4-python pointing to the reference environment's Python")
    if args.tokenizer is None:
        fast = model / "tokenizer-compat"
        args.tokenizer = fast if (fast / "tokenizer.json").is_file() else model
    if not (args.tokenizer / "tokenizer.json").is_file():
        raise SystemExit("Qwen4 needs --tokenizer pointing to its fast tokenizer bundle")
    args.disable_radix_cache = True


def config(args: argparse.Namespace, cfg: dict[str, Any], model: Path) -> dict[str, Any]:
    text = text_config(cfg)
    if not 0 < args.max_context <= int(text["max_position_embeddings"]):
        raise SystemExit("--max-context must be within the Qwen4 checkpoint context window")
    return {
        "qwen4.reference_python": str(args.qwen4_python.absolute()),
        "qwen4.reference_dtype": args.dtype,
        "alloc.states": [{
            "kind": "qwen4.reference", "layer": 0, "tensors": {}, "lifetime": "slot",
        }],
    }


def checkpoint(args: argparse.Namespace) -> int:
    raise SystemExit("the Qwen4 reference recipe requires an existing checkpoint")
