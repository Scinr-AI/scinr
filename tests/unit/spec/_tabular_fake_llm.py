"""
A fake chat model for the tabular dry run tests (no real LLM).

``FakeTabularLlm`` is a real ``BaseChatModel``: ``configure(llm=...)`` accepts it and
``get_llm(stage="tabular")`` returns it, so the real ``decide_model`` / ``map_columns`` /
normalization engine run against it. ``with_structured_output(schema)`` answers from a
:class:`Script` by schema; every answer first goes through the model's own ``ainvoke`` so
LangChain's usage callbacks see 10 input and 3 output tokens per call.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

from scinr.newton.annotation.models import AnnotationDecision, ThemeClassification
from scinr.newton.tabular.models import ColumnMapping

INPUT_TOKENS_PER_CALL = 10
OUTPUT_TOKENS_PER_CALL = 3

_ENTRY = re.compile(r"--- Entry (?P<key>\S+) ---\nSource data:\n(?P<body>(?:  .*\n)*)")


class Script:
    """What the fake answers, per schema; records every call (schema name, sheet)."""

    def __init__(
        self,
        *,
        decision: AnnotationDecision
        | Callable[[str], AnnotationDecision | Exception | None]
        | None,
        mapping: ColumnMapping | Callable[[str], ColumnMapping] | None = None,
        normalize: Callable[[type, dict[str, str]], dict | None] | None = None,
    ) -> None:
        self.decision = decision
        self.mapping = mapping
        self.normalize = normalize
        self.calls: list[tuple[str, str | None]] = []
        self.normalized_keys: list[list[str]] = []

    @staticmethod
    def _sheet(messages: list) -> str | None:
        text = str(messages[-1].content)  # the human message names the sheet
        found = re.search(r"Sheet: (.+)", text) or re.search(r"columns of sheet '([^']+)'", text)
        return found.group(1).strip() if found else None

    def answer(self, schema: type, messages: list) -> Any:
        sheet = self._sheet(messages)
        self.calls.append((schema.__name__, sheet))
        if schema is ThemeClassification:
            raise AssertionError("classify_theme must not be called by the dry run")
        if schema is AnnotationDecision:
            answer = self.decision(sheet) if callable(self.decision) else self.decision
            if isinstance(answer, Exception):
                raise answer
            return answer
        if schema is ColumnMapping:
            answer = self.mapping(sheet) if callable(self.mapping) else self.mapping
            if isinstance(answer, Exception):
                raise answer
            return answer
        if schema.__name__.startswith("BatchResponse_"):
            return self._normalize(schema, messages)
        raise AssertionError(f"unexpected structured output {schema.__name__}")

    def _normalize(self, schema: type, messages: list) -> Any:
        target = (
            schema.model_fields["results"].annotation.__args__[0].model_fields["result"].annotation
        )
        text = str(messages[-1].content) + "\n"
        results = []
        keys = []
        for match in _ENTRY.finditer(text):
            source = dict(
                line.strip().split(": ", 1) for line in match["body"].splitlines() if ": " in line
            )
            keys.append(repr(sorted(source.items())))  # the entry number is not unique across batches
            value = self.normalize(target, source) if self.normalize else None
            if value is not None:
                results.append({"key": match["key"], "result": value})
        self.normalized_keys.append(keys)
        return schema.model_validate({"results": results})


class _Structured:
    def __init__(self, llm: FakeTabularLlm, schema: type, include_raw: bool) -> None:
        self.llm, self.schema, self.include_raw = llm, schema, include_raw

    async def ainvoke(self, messages, *args, **kwargs):
        await self.llm.ainvoke(messages)  # real chat-model call: usage callbacks fire
        parsed = self.llm.script.answer(self.schema, messages)
        if not self.include_raw:
            return parsed
        return {
            "parsed": parsed,
            "raw": AIMessage(content="not json"),
            "parsing_error": None if parsed is not None else "could not parse",
        }


class FakeTabularLlm(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    script: Any = None

    @property
    def _llm_type(self) -> str:
        return "fake-tabular"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        message = AIMessage(
            content="{}",
            usage_metadata={
                "input_tokens": INPUT_TOKENS_PER_CALL,
                "output_tokens": OUTPUT_TOKENS_PER_CALL,
                "total_tokens": INPUT_TOKENS_PER_CALL + OUTPUT_TOKENS_PER_CALL,
            },
            response_metadata={"model_name": "fake-tabular"},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(self, schema, *, include_raw: bool = False, **kwargs):  # type: ignore[override]
        return _Structured(self, schema, include_raw)
