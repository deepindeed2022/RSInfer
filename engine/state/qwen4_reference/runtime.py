"""Transformers reference process for a single Qwen4 worker."""

from __future__ import annotations

import ctypes
import importlib
import json
import signal
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import torch


class RequestCaches:
    def __init__(self, model: Any, cache_type: Any, device: str) -> None:
        self.model, self.cache_type, self.device = model, cache_type, device
        self.entries: dict[int, tuple[Any, int]] = {}

    def step(self, slot: int, position: int, input_ids: list[int]) -> bytes:
        entry = self.entries.get(slot)
        if entry is None:
            if position != 0:
                raise RuntimeError("Qwen4 cache slot has no prefix at the requested position")
            entry = self.cache_type(config=self.model.config.get_text_config()), 0
        cache, expected = entry
        if expected != position:
            raise RuntimeError(f"Qwen4 cache position {expected} differs from plan position {position}")
        try:
            with torch.inference_mode():
                result = self.model(
                    input_ids=torch.tensor([input_ids], device=self.device), cache=cache,
                    use_cache=True, logits_to_keep=1,
                )
                logits = result.logits[0, -1].float().cpu().contiguous().numpy().tobytes()
        except BaseException:
            self.entries.pop(slot, None)
            raise
        self.entries[slot] = (result.past_key_values, position + len(input_ids))
        return logits

    def clear(self, items: list[int]) -> None:
        for slot in items:
            self.entries.pop(slot, None)


def slot_bytes(cfg: Any, max_context: int, width: int) -> int:
    """Budget for dynamic concatenation of QSA state and fixed GDN and PLE state."""
    attn = cfg.layer_types.count("indexed_attention")
    gdn = cfg.layer_types.count("linear_attention")
    per_token = 2 * cfg.num_key_value_heads * cfg.head_dim + 2 * cfg.indexer_head_dim
    recurrent = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim
    conv = (2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim) * cfg.linear_conv_kernel_dim
    ple = len(cfg.ple_layer_ids) * cfg.hidden_size * cfg.ple_conv_kernel_size
    return 2 * attn * per_token * max_context * width + gdn * (4 * recurrent + conv * width) + ple * width


def load_model(path: Path, device: str, dtype_name: str) -> tuple[RequestCaches, int, int]:
    tf = importlib.import_module("transformers")
    cls = getattr(tf, "Qwen4MoeForConditionalGeneration", None)
    if cls is None:
        raise RuntimeError("Qwen4 needs Transformers >= 5.26 and accelerate")
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[dtype_name]
    raw = json.loads((path / "config.json").read_text())
    kwargs: dict[str, Any] = {}
    if quant := raw.get("quantization_config"):
        if quant.get("quant_method") != "fp8":
            raise ValueError("the Qwen4 reference accepts BF16 or block FP8 weights")
        kwargs["quantization_config"] = tf.FineGrainedFP8Config(**{**quant, "dequantize": True})
    model, loading = cls.from_pretrained(
        path, local_files_only=True, device_map={"": device}, dtype=dtype,
        attn_implementation="eager", output_loading_info=True, **kwargs,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise RuntimeError(f"Qwen4 checkpoint weights did not match: {loading}")
    model.eval()
    return (RequestCaches(model, tf.DynamicCache, device),
            sum(p.numel() * p.element_size() for p in model.parameters()), dtype.itemsize)


def serve(conn: Connection, path: Path, device: str, dtype: str, context: int) -> None:
    try:
        caches, weights, width = load_model(path, device, dtype)
        slot = slot_bytes(caches.model.config.get_text_config(), context, width)
    except Exception as e:
        traceback.print_exc()
        conn.send((False, str(e)))
        return
    conn.send((True, (weights, slot)))
    while True:
        try:
            op, *args = conn.recv()
        except EOFError:
            return
        try:
            result = None
            match op:
                case "step":
                    result = caches.step(*args)
                case "clear":
                    caches.clear(*args)
                case "invalidate":
                    caches.entries.clear()
                case _:
                    raise ValueError(f"unknown Qwen4 reference operation {op!r}")
        except Exception as e:
            traceback.print_exc()
            conn.send((False, str(e)))
        else:
            conn.send((True, result))


if __name__ == "__main__":
    fd, directory, device, dtype, context = sys.argv[1:]
    if sys.platform == "linux":
        # PR_SET_PDEATHSIG stops an in-flight GPU step when its worker exits.
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)
    with Connection(int(fd)) as connection:
        # The parent waits for the ready reply. Readability here means its socket closed.
        if not connection.poll(0):
            serve(connection, Path(directory), device, dtype, int(context))
