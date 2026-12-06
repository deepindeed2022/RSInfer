"""Process-isolated Transformers state for the eager Qwen4 reference."""

from __future__ import annotations

import os
import socket
import subprocess
from collections.abc import Mapping, Sequence
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import torch

from core.contracts.state import StateDecl


class ReferenceState:
    """Owns the process that keeps the model weights and the live request caches."""

    generation = 0

    def __init__(self, slots: int, timeout: float) -> None:
        self.slots = slots
        self.timeout = timeout
        self.proc: subprocess.Popen[bytes] | None = None
        self.connection: Connection | None = None

    def start(self, python: str, path: str, device: str,
              dtype: str, max_context: int) -> tuple[int, int]:
        parent, child = socket.socketpair()
        try:
            # Isolated mode keeps Transformers' hub kernels separate from RSInfer's kernels units.
            command = [python, "-I", str(Path(__file__).with_name("runtime.py")),
                       str(child.fileno()), str(os.getpid()), path, device, dtype, str(max_context)]
            self.proc = subprocess.Popen(command, pass_fds=(child.fileno(),))
            self.connection = Connection(parent.detach())
        finally:
            parent.close()
            child.close()
        try:
            weights, cache_bytes = self.receive()
            return int(weights), int(cache_bytes)
        except BaseException:
            self.close()
            raise

    def receive(self) -> Any:
        conn = self.connection
        if conn is None:
            raise RuntimeError("the Qwen4 reference is asleep")
        if not conn.poll(self.timeout):
            raise TimeoutError("the Qwen4 reference process did not respond")
        try:
            ok, result = conn.recv()
        except EOFError as e:
            raise ConnectionError("the Qwen4 reference process exited") from e
        if not ok:
            raise RuntimeError(str(result))
        return result

    def call(self, *args: Any) -> Any:
        conn = self.connection
        if conn is None:
            raise RuntimeError("the Qwen4 reference is asleep")
        try:
            conn.send(args)
            return self.receive()
        except OSError:
            # The next reply could belong to the failed request.
            self.close()
            raise

    def step(self, slot: int, position: int, ids: torch.Tensor) -> torch.Tensor:
        data = self.call("step", slot, position, ids.tolist())
        return torch.frombuffer(bytearray(data), dtype=torch.float32).to(ids.device)

    def capacity(self) -> int:
        return self.slots

    def bind(self, layer: int) -> ReferenceState:
        return self

    def buffers(self) -> Mapping[str, torch.Tensor]:
        return {}

    def declare(self, decls: Sequence[StateDecl]) -> None:
        if any(d.kind != "qwen4.reference" or d.lifetime != "slot" for d in decls):
            raise ValueError("Qwen4 reference stores request slots")

    def scratch(self) -> Sequence[int]:
        return ()

    def copy(self, src: Sequence[int], dst: Sequence[int]) -> None:
        if src or dst:
            raise ValueError("the Qwen4 reference does not snapshot caches")

    def clear(self, items: Sequence[int]) -> None:
        if items:
            self.call("clear", list(items))

    def invalidate(self) -> None:
        if self.connection is not None:
            self.call("invalidate")

    def close(self) -> None:
        conn, self.connection = self.connection, None
        if conn is not None:
            conn.close()
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        asleep = config["holder.sleep"]
        self.store = ReferenceState(
            1 if asleep else config["batch.max_rows"], config["frontend.response_timeout_s"],
        )
        ctx.effect(lambda: self.store.close, label="Qwen4 reference cache and weights")
        if not asleep:
            device = "cuda:0" if "cuda" in ctx.platform.devices()[0].capabilities else "cpu"
            try:
                weights, cache_bytes = self.store.start(
                    config["qwen4.reference_python"], config["weights.path"], device,
                    config["qwen4.reference_dtype"],
                    config["batch.max_context_len"],
                )
                declaration = StateDecl("qwen4.reference", 0, {"cache": ((cache_bytes,), "u8")}, "slot")
                capacity = ctx.use("state.holder@1").size([declaration], weights)
                self.store.slots = min(self.store.slots, capacity["qwen4.reference"])
            except BaseException:
                self.store.close()
                raise
        ctx.provide("state.qwen4.reference@1", self.store)
