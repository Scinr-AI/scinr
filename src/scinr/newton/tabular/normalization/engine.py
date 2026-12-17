"""
Motor de normalización post-extracción.

Agrupa instancias por tipo de normalización, batchea llamadas al LLM
con un solo ainvoke() por batch, y aplica los resultados estructurados
a los modelos Pydantic mediante mapeo explícito por clave única.

Un único núcleo (:meth:`NormalizationEngine.process_key_batch`) sirve a la ruta
en streaming del pipeline tabular y a :meth:`NormalizationEngine.normalize_instances`
(``run_normalization_hook``):

* Cada entrada del lote se presenta al LLM con un número (``Entry 1`` ...) y el LLM
  responde con ese número, no con la clave larga. La respuesta se empareja de forma
  tolerante: número, clave completa o hash de la clave.
* Las entradas sin respuesta se reenvían una a una, una sola vez; las que siguen sin
  respuesta se cuentan en ``losses`` (``normalization_unanswered``).
* Un campo ``list[X]`` pide ``list[X]`` al LLM; la clave única lleva ``[]`` para no
  compartir caché con un campo ``X`` simple.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from typing import Any

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from scinr.newton.losses import (
    NORMALIZATION_REJECTED,
    NORMALIZATION_UNANSWERED,
    LossCounter,
)
from scinr.newton.tabular.normalization.detector import (
    extract_source_values,
    get_normalization_specs,
)
from scinr.newton.tabular.normalization.models import NormalizationEntry
from scinr.newton.utils.llm_retry import with_llm_retry

logger = logging.getLogger(__name__)

_NORMALIZATION_SYSTEM_PROMPT = (
    "You are a data normalization assistant. You receive raw extracted data "
    "and must normalize it into a structured format. Fill in all fields you can "
    "confidently identify from the source data. Leave uncertain fields as null."
)

_DEFAULT_CONCURRENCY = 5

# The LLM may answer "3", "Entry 3", "entry #3", "3." ...
_ENTRY_NUMBER_RE = re.compile(r"^\s*(?:entry\s*)?#?\s*(\d+)\s*[.:)]?\s*$", re.IGNORECASE)

# A normalization result: one model, or a list of models for ``list[X]`` fields.
NormalizedResult = BaseModel | list[BaseModel]


class NormalizationEngine:
    """
    Motor de normalización post-extracción.

    Agrupa instancias por tipo de modelo normalizado, batchea llamadas
    al LLM con structured output (una llamada por batch), y aplica los
    resultados mediante mapeo explícito por clave única.

    ``losses`` acumula lo que no se pudo normalizar (``normalization_unanswered``,
    ``normalization_rejected``); si no se pasa, el motor lleva el suyo propio.
    """

    def __init__(
        self,
        llm: BaseLanguageModel,
        batch_size: int = 5,
        concurrency: int = _DEFAULT_CONCURRENCY,
        losses: LossCounter | None = None,
    ) -> None:
        """
        Args:
            llm: Modelo de LangChain para las llamadas de normalización.
            batch_size: Número máximo de entradas por batch LLM.
            concurrency: Máximo de llamadas LLM en paralelo.
            losses: Acumulador de pérdidas del fichero que se está procesando.
        """
        self.llm = llm
        self.batch_size = batch_size
        # NOTE: kept for API compatibility, but no longer used to create a
        # local semaphore in normalize_instances(). Real LLM concurrency is
        # now governed globally by config.get_llm_semaphore(), shared across
        # all pipeline stages (extraction, entity_extraction, annotation,
        # normalization) to avoid exceeding the Bedrock botocore connection
        # pool.
        self.concurrency = concurrency
        self.losses = losses if losses is not None else LossCounter()
        self.result_cache: dict[str, NormalizedResult] = {}
        self._schemas: dict[tuple[type[BaseModel], bool], type[BaseModel]] = {}

    @staticmethod
    def make_unique_key(
        target_type: type[BaseModel],
        is_list: bool,
        source_values: dict[str, Any],
    ) -> str:
        """Unique key of a normalization: ``X:<md5>``, or ``X[]:<md5>`` for a ``list[X]`` field.

        Single source of the key format (the pre-scan, the write pass and
        ``normalize_instances`` all use it). The ``[]`` keeps a list field from
        sharing a cached result with a simple field of the same type and values.
        """
        suffix = "[]" if is_list else ""
        return (
            f"{target_type.__name__}{suffix}:"
            f"{NormalizationEngine._hash_source_values(source_values)}"
        )

    async def normalize_instances(
        self,
        instances: list[tuple[type[BaseModel], BaseModel]],
    ) -> list[tuple[type[BaseModel], BaseModel]]:
        """
        Normaliza los campos marcados en una lista de instancias.

        Construye las mismas entradas que la ruta en streaming y delega en
        :meth:`process_key_batch`; después aplica los resultados de la caché.

        Args:
            instances: Lista de (model_class, instance).

        Returns:
            Lista de instancias con campos normalizados rellenados.
        """
        if not instances:
            return instances

        # Phase 1: Collect entries with unique keys
        entries: list[NormalizationEntry] = []
        by_id: dict[int, BaseModel] = {}
        for model_cls, instance in instances:
            by_id[id(instance)] = instance
            for spec in get_normalization_specs(model_cls):
                source_values = extract_source_values(spec, instance)
                if not source_values:
                    continue
                entries.append(
                    NormalizationEntry(
                        instance_id=id(instance),
                        model_class_name=model_cls.__name__,
                        field_name=spec.field_name,
                        target_type=spec.target_type,
                        source_values=source_values,
                        unique_key=self.make_unique_key(
                            spec.target_type, spec.is_list, source_values
                        ),
                        is_list=spec.is_list,
                    )
                )

        if not entries:
            return instances

        # Phase 2: unique entries, grouped by (target_type, is_list)
        groups: dict[tuple[type[BaseModel], bool], list[NormalizationEntry]] = {}
        seen_keys: set[str] = set()
        for entry in entries:
            if entry.unique_key in seen_keys:
                continue
            seen_keys.add(entry.unique_key)
            groups.setdefault((entry.target_type, entry.is_list), []).append(entry)

        # Phase 3: process each group in batches.
        # NOTE: concurrency towards the LLM is governed globally by
        # get_llm_semaphore() (config.py), not by self.concurrency, so that
        # all Bedrock calls across the whole pipeline share one bounded pool.
        # Lazy import to avoid a circular import with config.py.
        from scinr.newton.config import get_llm_semaphore

        async def _process_type_batch(batch_entries: list[NormalizationEntry]) -> None:
            async with get_llm_semaphore():
                await self.process_key_batch(batch_entries)

        tasks: list[asyncio.Task[None]] = []
        for group in groups.values():
            for i in range(0, len(group), self.batch_size):
                chunk = group[i : i + self.batch_size]
                tasks.append(asyncio.create_task(_process_type_batch(chunk)))

        await asyncio.gather(*tasks)

        # Phase 4: apply the cached results to every instance that asked for them
        for entry in entries:
            instance = by_id.get(entry.instance_id)
            if instance is not None:
                self.apply_cached_to_instance(instance, entry.field_name, entry.unique_key)
        return instances

    async def process_key_batch(
        self,
        entries: list[NormalizationEntry],
    ) -> dict[str, NormalizedResult]:
        """Process a batch of unique normalization keys via LLM.

        Returns {unique_key: normalized_result} for the keys that got an answer.
        Results are cached in self.result_cache for reuse across batches.

        The entries are split by ``(target_type, is_list)`` (one LLM call each: the
        output schema depends on both). Entries without an answer are re-sent one
        by one, once; those that still have none are counted in
        ``self.losses[normalization_unanswered]``. The caller is expected to hold
        the global LLM semaphore: the one-by-one calls run inside that same slot,
        one after another.
        """
        if not entries:
            return {}

        groups: dict[tuple[type[BaseModel], bool], list[NormalizationEntry]] = {}
        for entry in entries:
            groups.setdefault((entry.target_type, entry.is_list), []).append(entry)

        batch_results: dict[str, NormalizedResult] = {}
        for group in groups.values():
            batch_results.update(await self._process_group(group))
        return batch_results

    async def _process_group(self, group: list[NormalizationEntry]) -> dict[str, NormalizedResult]:
        """One homogeneous batch: the batch call, then the one-by-one retry of the unanswered."""
        answered = await self._request(group)
        if answered is None:
            # The call itself failed (with_llm_retry already exhausted its attempts).
            self.losses.add(NORMALIZATION_UNANSWERED, len(group))
            return {}

        results = dict(answered)
        missing = [e for e in group if e.unique_key not in answered]
        if missing:
            logger.warning(
                "Normalization: %d/%d results missing, retrying one by one: %s",
                len(missing),
                len(group),
                [e.unique_key for e in missing],
            )
        for entry in missing:
            single = await self._request([entry])
            if single and entry.unique_key in single:
                results[entry.unique_key] = single[entry.unique_key]
            else:
                logger.warning("Normalization: no result for key %s after retry", entry.unique_key)
                self.losses.add(NORMALIZATION_UNANSWERED)
        return results

    async def _request(
        self, entries: list[NormalizationEntry]
    ) -> dict[str, NormalizedResult] | None:
        """One LLM call for a homogeneous list of entries.

        Returns the results matched to their entries (stored in ``result_cache``), or
        ``None`` when the call failed. A response that cannot be coerced counts as an
        empty answer, so the caller retries its entries one by one.
        """
        target_type = entries[0].target_type
        is_list = entries[0].is_list
        BatchResponse = self._response_schema(target_type, is_list)

        structured_llm = self.llm.with_structured_output(BatchResponse)
        messages = self._build_batch_messages(entries)

        try:
            result = await with_llm_retry(lambda: structured_llm.ainvoke(messages))

            if not isinstance(result, BatchResponse):
                try:
                    result = TypeAdapter(BatchResponse).validate_python(result)
                except Exception:
                    logger.warning(
                        "Normalization result coercion failed for %s: expected %s, got %s",
                        target_type.__name__,
                        BatchResponse.__name__,
                        type(result).__name__,
                    )
                    return {}
        except Exception as e:
            logger.warning(
                "Normalization batch failed for %s (%d entries): %s",
                target_type.__name__,
                len(entries),
                e,
            )
            return None

        matched = self._match_results(entries, [(item.key, item.result) for item in result.results])
        self.result_cache.update(matched)
        return matched

    def _response_schema(self, target_type: type[BaseModel], is_list: bool) -> type[BaseModel]:
        """Dynamic output schema of a batch: ``results: [{key, result: X | list[X]}]`` (cached)."""
        cache_key = (target_type, is_list)
        cached = self._schemas.get(cache_key)
        if cached is not None:
            return cached

        name = f"{target_type.__name__}List" if is_list else target_type.__name__
        result_annotation: Any = list[target_type] if is_list else target_type  # type: ignore[valid-type]
        result_description = (
            f"The normalized {target_type.__name__} items: one item per element present in the "
            f"source data; an empty list when there is none."
            if is_list
            else f"The normalized {target_type.__name__}."
        )
        BatchOutput = type(
            f"BatchOutput_{name}",
            (BaseModel,),
            {
                "__annotations__": {"key": str, "result": result_annotation},
                "key": Field(description="The entry number, exactly as shown (e.g. '1')."),
                "result": Field(description=result_description),
                "model_config": ConfigDict(extra="forbid"),
            },
        )
        BatchOutput.__doc__ = (
            f"Normalization result. 'key' is the entry number. "
            f"'result' is the normalized {target_type.__name__}"
            f"{' list' if is_list else ''}."
        )
        BatchResponse = type(
            f"BatchResponse_{name}",
            (BaseModel,),
            {
                "__annotations__": {"results": list[BatchOutput]},  # type: ignore[valid-type]
                "model_config": ConfigDict(extra="forbid"),
            },
        )
        BatchResponse.__doc__ = (
            "Container for normalization batch results. "
            "'results' has one item per entry, in any order."
        )
        self._schemas[cache_key] = BatchResponse
        return BatchResponse

    @staticmethod
    def _match_results(
        entries: list[NormalizationEntry],
        items: list[tuple[str, NormalizedResult]],
    ) -> dict[str, NormalizedResult]:
        """Pair each LLM answer with its entry: number, then full key, then hash of the key.

        The hash only counts when it identifies a single entry of the batch. An answer
        that matches no entry, or an entry already answered, is dropped with a warning.
        """
        by_number = {str(n): e for n, e in enumerate(entries, start=1)}
        by_key = {e.unique_key: e for e in entries}
        by_hash: dict[str, list[NormalizationEntry]] = {}
        for e in entries:
            by_hash.setdefault(e.unique_key.rsplit(":", 1)[-1], []).append(e)

        matched: dict[str, NormalizedResult] = {}
        for raw_key, value in items:
            text = str(raw_key).strip()
            number = _ENTRY_NUMBER_RE.match(text)
            entry = by_number.get(number.group(1)) if number else None
            if entry is None:
                entry = by_key.get(text)
            if entry is None:
                candidates = by_hash.get(text.rsplit(":", 1)[-1], [])
                entry = candidates[0] if len(candidates) == 1 else None
            if entry is None:
                logger.warning("Normalization: dropping a result with unknown key %r", raw_key)
                continue
            if entry.unique_key in matched:
                logger.warning(
                    "Normalization: dropping a duplicate result for key %s", entry.unique_key
                )
                continue
            matched[entry.unique_key] = value
        return matched

    def apply_cached_to_instance(
        self,
        instance: BaseModel,
        field_name: str,
        unique_key: str,
    ) -> bool:
        """Apply cached normalization result to a specific instance field.

        Returns True if the key was in the cache and the value was assigned. A cached
        value the field does not accept is NOT assigned (no unvalidated object is left
        in its place): it is counted in ``losses[normalization_rejected]`` and logged.
        """
        if unique_key not in self.result_cache:
            return False

        normalized = self.result_cache[unique_key]
        try:
            setattr(instance, field_name, normalized)
        except Exception as exc:
            self.losses.add(NORMALIZATION_REJECTED)
            logger.warning(
                "Normalization: result for key %s rejected by %s.%s: %s",
                unique_key,
                type(instance).__name__,
                field_name,
                exc,
            )
            return False
        return True

    def _build_batch_messages(
        self,
        entries: list[NormalizationEntry],
    ) -> list[SystemMessage | HumanMessage]:
        """Construye el prompt para un batch de entradas, numeradas desde 1."""
        entries_text = ""
        for number, entry in enumerate(entries, start=1):
            source_text = "\n".join(
                f"  {key}: {value}" for key, value in entry.source_values.items()
            )
            entries_text += f"--- Entry {number} ---\nSource data:\n{source_text}\n\n"

        list_note = ""
        if entries and entries[0].is_list:
            list_note = (
                "- result: a list with one normalized item per element present in the "
                "source data (an empty list when there is none)\n"
            )
        return [
            SystemMessage(content=_NORMALIZATION_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "Normalize the following extracted data entries into "
                    "structured format.\n\n"
                    "For each entry, return a result with:\n"
                    '- key: the entry number (for example "1")\n'
                    + (list_note or "- result: the normalized structured output\n")
                    + f"\nEntries:\n{entries_text}\n"
                    "Return a list of results, one per entry."
                )
            ),
        ]

    @staticmethod
    def _hash_source_values(source_values: dict[str, Any]) -> str:
        """Genera hash determinista de los valores fuente."""
        normalized = str(sorted(source_values.items())).lower()
        return hashlib.md5(normalized.encode()).hexdigest()
