"""Shared pharma models."""

from pydantic import Field

from ...base import ExtractionModel


class Product(ExtractionModel):
    """A product."""

    name: str | None = Field(default=None, description="Name.")
