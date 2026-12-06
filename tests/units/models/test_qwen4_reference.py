"""The Qwen4 reference's eager plan and cache slot contract."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from core.contracts.columns import Column
from core.contracts.plan import PlanKey
from core.contracts.records import BatchPlan
from deploy.rsinfer import REPO, recipe_for, worker_units
from models.qwen4.unit import STATE, Qwen4Reference
from state.qwen4_reference.runtime import RequestCaches


def test_qwen4_recipe_owns_its_model_and_state_units() -> None:
    qwen4 = recipe_for({"architectures": ["Qwen4MoeForConditionalGeneration"]})
    qwen38 = recipe_for({"model_type": "qwen3_5"})
    selected = set(worker_units(Path(REPO), qwen4))
    others = set(worker_units(Path(REPO), qwen38))
    assert {"models.qwen4", "state.qwen4_reference"} <= selected - others
    assert {"models.qwen38", "models.ds1017"}.isdisjoint(selected)


class StubModel:
    config = SimpleNamespace(get_text_config=lambda: None)

    def __call__(self, *, input_ids: torch.Tensor, cache: Any, use_cache: bool,
                 logits_to_keep: int) -> SimpleNamespace:
        cache.extend(input_ids[0].tolist())
        return SimpleNamespace(logits=torch.tensor([[[sum(cache), len(cache)]]]),
                               past_key_values=cache)


def test_mixed_rows_keep_slots_and_sample_only_the_requested_last_tokens() -> None:
    caches = RequestCaches(StubModel(), lambda config: [], "cpu")

    def step(slot: int, position: int, ids: torch.Tensor) -> torch.Tensor:
        data = caches.step(slot, position, ids.tolist())
        return torch.frombuffer(bytearray(data), dtype=torch.float32)

    store = SimpleNamespace(step=step)
    model = Qwen4Reference(store)
    caches.step(3, 0, [11])
    batch: Any = SimpleNamespace(ids=lambda kind: {2: [3], 0: [1]})
    assert model.stores[STATE] is store
    plan = BatchPlan(
        Column.of("i32", [2, 0]), Column.of("i32", [1, 2]), Column.of("i32", [1, 0]),
        Column.of("i64", [2, 7, 4]), Column.of("u8", [0, 0]), "mixed", 0,
    )
    model.prepare(batch, plan, PlanKey("prefill", 0))
    logits = model.forward(torch.tensor([2, 7, 4]), torch.tensor([1, 0, 1]), torch.tensor([2]))
    assert logits.tolist() == [[11, 2]]
    assert caches.entries == {3: ([11, 2], 2), 1: ([7, 4], 2)}


def test_reused_slot_requires_a_fresh_prefix() -> None:
    caches = RequestCaches(StubModel(), lambda config: [], "cpu")
    caches.step(0, 0, [11, 2])
    with pytest.raises(RuntimeError, match="differs from plan position"):
        caches.step(0, 1, [3])
    caches.clear([0])
    with pytest.raises(RuntimeError, match="has no prefix"):
        caches.step(0, 2, [3])
    caches.step(0, 0, [3])
    assert caches.entries == {0: ([3], 1)}
