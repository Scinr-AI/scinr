"""Alternative themes in the tabular graph (plan 04): validation, retry loop, traceability."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from scinr.newton.annotation.models import AnnotationDecision, ThemeClassification
from scinr.newton.tabular import graph as graph_module
from scinr.newton.tabular import nodes
from scinr.newton.tabular.prompts import ALTERNATIVE_THEMES_INSTRUCTION, build_tabular_theme_prompt

THEMES = ["default", "plant", "plant/equipment", "environment"]


class _Registry:
    def get_all_theme_paths(self):
        return sorted(THEMES)

    def find_best_theme(self, path):
        parts = (path or "").split("/")
        for end in range(len(parts), 0, -1):
            candidate = "/".join(parts[:end])
            if candidate in THEMES:
                return SimpleNamespace(path=candidate)
        return SimpleNamespace(path="default")

    def get_theme_list_for_prompt(self):
        return "- default\n- plant\n- environment"


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    monkeypatch.setattr("scinr.newton.utils.theme_registry.get_theme_registry", lambda: _Registry())


def _classification(theme, alternatives):
    return ThemeClassification(justification="j", theme=theme, alternative_themes=alternatives)


def test_alternatives_are_validated_against_the_registry():
    unknown = nodes._theme_update(_classification("environment", ["nowhere", "plant"]))
    repeated = nodes._theme_update(_classification("environment", ["environment", "plant"]))
    duplicate = nodes._theme_update(_classification("environment", ["plant", "plant"]))

    assert unknown["candidate_themes"] == ["plant"]
    assert repeated["candidate_themes"] == ["plant"]
    assert duplicate["candidate_themes"] == ["plant"]
    update = unknown
    assert update["current_theme"] == "environment"
    assert update["tried_themes"] == ["environment"]


def test_an_alternative_resolving_to_the_main_theme_is_dropped():
    # "plant/unknown" resolves to the registered "plant", which is an alternative too.
    update = nodes._theme_update(_classification("plant/unknown", ["plant", "environment"]))

    assert update["candidate_themes"] == ["environment"]


def test_alternative_themes_allows_at_most_two():
    with pytest.raises(ValueError):
        _classification("plant", ["a", "b", "c"])


def test_the_theme_prompt_asks_for_alternatives(monkeypatch):
    monkeypatch.setattr(
        "scinr.newton.tabular.prompts._m",
        lambda: SimpleNamespace(build_tabular_theme_prompt=lambda *a: "BASE PROMPT\n"),
    )

    prompt = build_tabular_theme_prompt("f.csv", "s", ["a"], "| a |")

    assert prompt.startswith("BASE PROMPT")
    assert prompt.endswith(ALTERNATIVE_THEMES_INSTRUCTION)


class _FakeLLM:
    def __init__(self, answer):
        self.answer = answer

    def with_structured_output(self, schema, include_raw=True):
        async def ainvoke(_messages):
            return {"parsed": self.answer, "raw": None}

        return SimpleNamespace(ainvoke=ainvoke)


async def test_classify_theme_keeps_the_valid_alternatives(monkeypatch):
    monkeypatch.setattr(
        nodes, "get_llm", lambda **kw: _FakeLLM(_classification("environment", ["bogus", "plant"]))
    )
    monkeypatch.setattr(nodes, "make_system_message", lambda text, stage: text)
    monkeypatch.setattr(
        "scinr.newton.tabular.prompts._m",
        lambda: SimpleNamespace(build_tabular_theme_prompt=lambda *a: "prompt"),
    )
    state = {
        "document_name": "calibrations.csv",
        "current_sheet": {
            "sheet_name": "data",
            "headers": ["a"],
            "preview_markdown": "| a |",
        },
    }

    update = await nodes.classify_theme(state)

    assert update == {
        "current_theme": "environment",
        "candidate_themes": ["plant"],
        "tried_themes": ["environment"],
    }


def _decision(model):
    return AnnotationDecision(matched_model_class=model, rationale="r")


def _router_state(model, candidates):
    return {"current_decision": _decision(model), "candidate_themes": candidates}


def test_router_retries_only_without_a_model_and_with_candidates():
    assert nodes.after_decide_model(_router_state(None, ["plant"])) == "next_theme"
    assert nodes.after_decide_model(_router_state(None, [])) == "map_columns"
    assert nodes.after_decide_model(_router_state("Work", ["plant"])) == "map_columns"
    assert nodes.after_decide_model({"current_decision": None, "candidate_themes": ["a"]}) == (
        "map_columns"
    )


async def test_next_theme_moves_to_the_next_candidate():
    state = {
        "current_sheet": {"sheet_name": "data"},
        "current_theme": "environment",
        "candidate_themes": ["plant", "default"],
        "tried_themes": ["environment"],
        "current_decision": _decision(None),
    }

    update = await nodes.next_theme(state)

    assert update == {
        "current_theme": "plant",
        "candidate_themes": ["default"],
        "tried_themes": ["environment", "plant"],
        "current_decision": None,
    }


async def _run_graph(monkeypatch, classification, models_by_theme):
    """Run the real graph wiring with fake nodes; returns (state, themes decide_model saw)."""
    seen: list[str] = []
    sheet = {"sheet_name": "data", "headers": ["a"], "total_rows": 1}

    async def load_sheets(state):
        return {"sheets": [sheet], "current_sheet_index": 0}

    async def classify_theme(state):
        return nodes._theme_update(classification)

    async def decide_model(state):
        seen.append(state["current_theme"])
        return {"current_decision": _decision(models_by_theme.get(state["current_theme"]))}

    async def map_columns(state):
        return {"current_mapping": "mapping"}

    async def write_tabular(state):
        return {"current_sheet_index": state["current_sheet_index"] + 1}

    for name, fn in (
        ("load_sheets", load_sheets),
        ("classify_theme", classify_theme),
        ("decide_model", decide_model),
        ("map_columns", map_columns),
        ("write_tabular", write_tabular),
    ):
        monkeypatch.setattr(graph_module, name, fn)
    state = await graph_module.build_tabular_graph().ainvoke({"current_sheet_index": 0})
    return state, seen


async def test_a_table_without_model_ends_with_the_model_of_the_alternative_theme(monkeypatch):
    state, seen = await _run_graph(
        monkeypatch,
        _classification("environment", ["plant"]),
        {"plant": "MaintenanceWorkOrder"},
    )

    assert seen == ["environment", "plant"]  # two decide_model calls
    assert state["current_decision"].matched_model_class == "MaintenanceWorkOrder"
    assert state["current_theme"] == "plant"
    assert state["tried_themes"] == ["environment", "plant"]


async def test_without_alternatives_decide_model_runs_once(monkeypatch):
    state, seen = await _run_graph(monkeypatch, _classification("environment", []), {})

    assert seen == ["environment"]
    assert state["current_decision"].matched_model_class is None
    assert state["tried_themes"] == ["environment"]


async def test_a_model_at_the_first_theme_does_not_try_the_alternatives(monkeypatch):
    _, seen = await _run_graph(
        monkeypatch, _classification("environment", ["plant"]), {"environment": "Reading"}
    )

    assert seen == ["environment"]


async def test_all_alternatives_without_model_ends_without_model(monkeypatch):
    state, seen = await _run_graph(
        monkeypatch, _classification("environment", ["plant", "default"]), {}
    )

    assert seen == ["environment", "plant", "default"]
    assert state["current_decision"].matched_model_class is None
    assert state["tried_themes"] == ["environment", "plant", "default"]
