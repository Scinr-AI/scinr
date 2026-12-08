"""Profile class of the translator fixtures: a registered base outside the sample themes."""

from pydantic import BaseModel, ConfigDict


class SampleProfile(BaseModel):
    """Forbids extra keys."""

    model_config = ConfigDict(extra="forbid")
