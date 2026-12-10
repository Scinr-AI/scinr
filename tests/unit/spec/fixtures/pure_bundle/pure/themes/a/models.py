from pydantic import BaseModel, Field

from ...shared.models import Code


class Alpha(BaseModel):
    """Alpha."""

    code: Code | None = Field(default=None, description="Code.")
