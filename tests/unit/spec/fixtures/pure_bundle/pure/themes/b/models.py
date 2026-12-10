from pydantic import BaseModel, Field

from ..a.models import Alpha


class Beta(BaseModel):
    """Beta."""

    alpha: Alpha | None = Field(default=None, description="Alpha.")
