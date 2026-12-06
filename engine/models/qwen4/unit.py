"""The eager Qwen4 model unit runs the scheduler's flattened batch by cache slot."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from core.contracts.model import Assembly
from core.contracts.plan import GRAPH, PersistentBatch, PlanKey
from core.contracts.records import BatchPlan
from core.contracts.state import StateDecl


STATE = "qwen4.reference"


class Qwen4Reference:
    def __init__(self, store: Any) -> None:
        self.store = store
        self.assembly = Assembly([STATE], [StateDecl(STATE, 0, {}, "slot")], [])
        self.backends = {STATE: self}
        self.stores = {STATE: store}
        self.rows: list[tuple[int, int, int]] = []

    @property
    def binding(self) -> Any:
        return self.store

    def resolve(self, states: Sequence[StateDecl]) -> Mapping[str, Mapping[str, str]]:
        return {"prefill": {"backend": "transformers"}, "decode": {"backend": "transformers"},
                GRAPH: {"qwen4.reference": ""}}

    def release_graphs(self) -> None:
        """The reference has no graph buffers."""

    def prepare(self, batch: PersistentBatch, plan: BatchPlan, key: PlanKey) -> None:
        if key.bucket or plan.draft_tokens:
            raise ValueError("Qwen4 reference steps must be eager and non-speculative")
        slots = batch.ids(STATE)
        self.rows = [(slots[int(row)][0], int(position), int(size))
                     for row, position, size in zip(plan.rows.values(), plan.positions.values(),
                                                    plan.num_tokens.values(), strict=True)]

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor,
                last_index: torch.Tensor) -> torch.Tensor:
        logits: list[torch.Tensor] = []
        ends: list[int] = []
        start = 0
        for slot, position, size in self.rows:
            end = start + size
            logits.append(self.store.step(slot, position, input_ids[start:end]))
            ends.append(end - 1)
            start = end
        last = torch.tensor(ends, device=last_index.device)
        return torch.stack(logits)[torch.searchsorted(last, last_index)]


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        if config["alloc.radix_cache"] or config["plan.cuda_graph"] != "off":
            raise ValueError("Qwen4 reference requires eager serving without the radix cache")
        if config["sched.overlap"] or config["spec.algorithm"]:
            raise ValueError("Qwen4 reference does not support overlap or speculation")
        ctx.provide("model@1", Qwen4Reference(ctx.use("state.qwen4.reference@1")))
