"""Defaults of the memory-summary models and the new navigator surface (``include_entities``,
``memory_fingerprint``)."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from scinr.newton import navigation  # noqa: E402
from scinr.newton.navigation import GraphNavigator, MemoryFingerprint  # noqa: E402
from scinr.newton.navigation.models import ModelClassSummary, ModelLinkSummary  # noqa: E402


def test_model_class_summary_new_fields_default_to_the_old_behaviour() -> None:
    s = ModelClassSummary(model_class="Drug", records=1, empty=0, placeholders=0)
    assert (s.extracted, s.kind) == (0, "model")


def test_model_link_summary_new_fields_default_to_the_old_behaviour() -> None:
    s = ModelLinkSummary(from_class="A", rel_type="R", to_class="B", links=1, to_empty=0, from_to_empty=0)
    assert (s.to_kind, s.field_name, s.shared) == ("model", None, None)


def test_kind_only_accepts_model_or_entity() -> None:
    with pytest.raises(ValueError):
        ModelClassSummary(model_class="X", records=0, empty=0, placeholders=0, kind="other")
    assert ModelClassSummary(model_class="X", records=0, empty=0, placeholders=0, kind="entity").kind == "entity"


def test_memory_fingerprint_is_exported_and_frozen() -> None:
    assert "MemoryFingerprint" in navigation.__all__
    fp = MemoryFingerprint(documents=1, versions=2, frozen=0, records=3)
    assert (fp.last_load_date, fp.last_frozen_at) == (None, None)
    with pytest.raises(ValueError):
        fp.documents = 5  # type: ignore[misc]


@pytest.mark.parametrize("name", ["summarize_model_classes", "summarize_model_instance_links"])
def test_summaries_take_include_entities_keyword_only_default_false(name: str) -> None:
    p = inspect.signature(getattr(GraphNavigator, name)).parameters["include_entities"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is False


def test_memory_fingerprint_is_abstract_and_has_the_scope_arguments() -> None:
    params = inspect.signature(GraphNavigator.memory_fingerprint).parameters
    assert [n for n in params if n != "self"] == [
        "tenant_id",
        "include_public",
        "created_by_user_id",
        "job_id",
    ]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for n, p in params.items() if n != "self")
    assert "memory_fingerprint" in GraphNavigator.__abstractmethods__
