from pydantic import BaseModel, Field

from ..common import Site


class Child(BaseModel):
    """A child."""

    site: Site | None = Field(default=None, description="Site.")
