from pydantic import Field

from ...base import ExtractionModel
from ..models import Product


class Authorisation(ExtractionModel):
    """An authorisation."""

    product: Product | None = Field(default=None, description="Product.")
