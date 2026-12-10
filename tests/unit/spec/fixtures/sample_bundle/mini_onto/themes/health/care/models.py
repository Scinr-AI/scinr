"""Care models."""

import re
from typing import Any

from pydantic import Field, model_validator

from ....concepts.core import Organization
from ....recordBases import _SOURCE_FIELDS, PopulationCriteria, norm_field
from ..baseModels import HealthRecordBase

_RX = re.compile("x")


class Encounter(HealthRecordBase):
    """An encounter."""

    source_name: str | None = Field(default=None, description="Source.")
    site: Organization | None = Field(default=None, description="Site.")
    population: PopulationCriteria | None = norm_field("Population.", _SOURCE_FIELDS)
    extra: dict[str, str] | None = None

    @model_validator(mode="before")
    @classmethod
    def _derive_keys(cls, data: Any) -> Any:
        return data
