"""Agents."""

from typing import Any

from pydantic import ConfigDict, Field, field_validator

from ...base import CORE_NS, ExtractionModel


def _mc(name: str) -> Any:
    return ConfigDict(json_schema_extra={"iri": CORE_NS + name})


def mention_like(description: str, sources: list[str]) -> Any:
    return Field(default=None, description=description) if sources else None


class Organization(ExtractionModel):
    """An organization."""

    model_config = _mc("Organization")

    name: str | None = Field(
        default=None,
        description="Name.",
        json_schema_extra={"entity_label": "Organization", "mention_mode": "free_text"},
    )

    @field_validator("name", mode="before")
    @classmethod
    def _clean(cls, value: Any) -> Any:
        return value


class Person(ExtractionModel):
    """A person."""

    employer: Organization | None = Field(default=None, description="Employer.")
    aliases: list[str] | None = mention_like("Aliases.", ["employer"])
