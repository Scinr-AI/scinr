from pydantic import BaseModel, Field


class Site(BaseModel):
    """A site."""

    name: str | None = Field(default=None, description="Name.")
