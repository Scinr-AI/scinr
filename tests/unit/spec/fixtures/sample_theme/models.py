"""Models of the sample theme: an enum, inheritance, a discriminated union, metadata and post steps."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, ClassVar, Literal

from pydantic import Field
from sample_profiles import SampleProfile

from scinr.newton.spec import post_model_validator, post_validator


class StudyType(StrEnum):
    """Kind of stability study."""

    LONG_TERM = "long_term"
    ACCELERATED = "accelerated"


class PlantSite(SampleProfile):
    """A manufacturing plant."""

    kind: Literal["plant"] = Field(default="plant", description="Discriminator.")
    plant_name: str | None = Field(default=None, description="Plant name.")


class LabSite(SampleProfile):
    """A control laboratory."""

    kind: Literal["lab"] = Field(default="lab", description="Discriminator.")
    lab_name: str | None = Field(default=None, description="Laboratory name.")


class Supplier(SampleProfile):
    """A supplier, target of instance relationships."""

    supplier_name: str | None = Field(
        default=None,
        description="Supplier name.",
        json_schema_extra={"entity_label": "SupplierName", "instance_key": True},
    )


class BatchNorm(SampleProfile):
    """Normalized view of a batch."""

    batch_text: str | None = Field(default=None, description="Batch as text.")


class Batch(SampleProfile):
    """A manufactured batch."""

    SECTIONS: ClassVar[list[str]] = ["3.2.P.8.3"]

    batch_number: str | None = Field(
        default=None,
        description="Batch number.",
        json_schema_extra={
            "entity_label": "BatchNumber",
            "instance_key": True,
            "field_relationships": [{"to_field": "manufacturer", "rel_type": "MADE_BY"}],
        },
    )
    manufacturer: str | None = Field(
        default=None,
        description="Manufacturer.",
        json_schema_extra={
            "entity_label": "Manufacturer",
            "instance_relationships": [
                {
                    "target_model": "Supplier",
                    "join_via": {"manufacturer": "supplier_name"},
                    "rel_type": "SUPPLIED_BY",
                }
            ],
        },
    )
    net_content: Annotated[
        float | None,
        post_validator(
            [{"fn": "trim"}, {"fn": "number", "args": {"decimal": ","}}], "float | None"
        ),
    ] = Field(default=None, description="Net content.")
    expiry_date: Annotated[
        str | None,
        post_validator(
            [{"fn": "date"}, {"fn": "clear_if_empty", "args": {"fields": ["batch_number"]}}],
            "str | None",
        ),
    ] = Field(default=None, description="Expiry date.")
    normalized: BatchNorm | None = Field(
        default=None,
        description="Normalized batch.",
        json_schema_extra={
            "normalization_model": True,
            "normalization_source_fields": ["batch_number", "manufacturer"],
        },
    )
    scinr_post_after = post_model_validator()


class Study(Batch):
    """One study of a batch."""

    study_type: StudyType | None = Field(default=None, description="Type of study.")
    sites: list[PlantSite] = Field(default_factory=list, description="Plants.")
    primary_lab: LabSite = Field(default_factory=LabSite, description="Main laboratory.")
    site: Annotated[PlantSite | LabSite, Field(discriminator="kind")] = Field(
        description="Where it was done."
    )
