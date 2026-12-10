"""Base of every model."""

from typing import Any

from pydantic import BaseModel, ConfigDict

CORE_NS = "https://x/"


class ExtractionModel(BaseModel):
    """Base with code."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    def model_post_init(self, context: Any, /) -> None:
        return None

    @classmethod
    def model_construct(cls, *args: Any, **kwargs: Any) -> "ExtractionModel":
        return super().model_construct(*args, **kwargs)
