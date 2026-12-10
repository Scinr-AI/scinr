"""Health bases."""

from typing import Any

from pydantic import Field, model_validator

from ...recordBases import RecordBase


class HealthRecordBase(RecordBase):
    """A health record."""

    facility: str | None = Field(default=None, description="Facility.")

    @model_validator(mode="before")
    @classmethod
    def _health(cls, data: Any) -> Any:
        return data
