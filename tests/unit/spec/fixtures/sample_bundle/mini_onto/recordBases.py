"""Shared record bases."""

from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from .base import ExtractionModel

_SOURCE_FIELDS = ["source_name"]


def norm_field(description: str, sources: list[str]) -> Any:
    """A normalised field."""
    return Field(
        default=None,
        description=description,
        json_schema_extra={
            "normalization_model": True,
            "normalization_source_fields": sources,
        },
    )


class RecordBase(ExtractionModel):
    """A record."""

    source_name: str | None = Field(default=None, description="Source name.")

    @model_validator(mode="before")
    @classmethod
    def _derive(cls, data: Any) -> Any:
        return data


class PopulationCriteria(ExtractionModel):
    """Criteria of a population."""

    text: str | None = Field(default=None, description="Text.")


class Sex(StrEnum):
    """Sex."""

    FEMALE = "female"
    MALE = "male"
