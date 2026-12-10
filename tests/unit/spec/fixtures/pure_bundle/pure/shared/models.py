from enum import StrEnum

from pydantic import BaseModel, Field


class Kind(StrEnum):
    ONE = "one"
    TWO = "two"


class Code(BaseModel):
    """A code."""

    value: str | None = Field(default=None, description="Value.")
    kind: Kind | None = Field(default=None, description="Kind.")
