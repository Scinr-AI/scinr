"""
Models of the declarative theme specification (``ThemeSpec``).

A specification describes one theme: its enums, its extraction models and which
models the annotator can choose. Every model forbids unknown keys, so a typo in
a document is an error instead of being ignored.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator
from pydantic.json_schema import JsonSchemaValue

SUPPORTED_SPEC_VERSIONS = (1,)


class _SpecBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FieldRelationshipSpec(_SpecBase):
    """A relationship from the entity to the value of one of its fields."""

    to_field: str
    rel_type: str


class InstanceRelationshipSpec(_SpecBase):
    """A relationship between instances of two models, joined by field values."""

    target_model: str
    join_via: dict[str, str]  # source field -> target field
    rel_type: str


class GraphSpec(_SpecBase):
    """The ``json_schema_extra`` keys that Newton interprets."""

    entity_label: str | None = None
    instance_key: bool | None = None
    field_relationships: list[FieldRelationshipSpec] | None = None
    instance_relationships: list[InstanceRelationshipSpec] | None = None
    normalization_model: bool | None = None
    normalization_source_fields: list[str] | None = None


class PostStep(_SpecBase):
    """One normalization step of a field: a function of the fixed catalog and its arguments."""

    fn: str
    args: dict[str, Any] = Field(default_factory=dict)


class OneOfSpec(_SpecBase):
    """A union of models told apart by a discriminator field."""

    one_of: list[str]
    discriminator: str


class FieldSpec(_SpecBase):
    """One field of a model."""

    type: str | OneOfSpec
    default: Any = None
    description: str | None = None
    graph: GraphSpec | None = None
    post: list[PostStep] | None = None

    def has_default(self) -> bool:
        """True when the document declares ``default`` (even ``null``): the field is optional."""
        return "default" in self.model_fields_set


class ModelSpec(_SpecBase):
    """
    One extraction model.

    ``base`` names a profile; ``extends`` names a model of the theme or of a dependency, or a
    list of them (several parents). A list of parents may be given together with ``base``: the
    class then has the parents first and the profile last.
    """

    base: str | None = None
    extends: str | list[str] | None = None
    doc: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    fields: dict[str, FieldSpec] = Field(default_factory=dict)
    post: list[PostStep] | None = None  # record steps: run before the fields are validated

    def parents(self) -> list[str]:
        """The models this one extends, in the order the document gives them."""
        if self.extends is None:
            return []
        return [self.extends] if isinstance(self.extends, str) else list(self.extends)


class EnumSpec(_SpecBase):
    """
    One enum: its values and, optionally, its description (the docstring of the Python class).

    A document writes it as a plain list of values or, to keep a description, as
    ``{doc, values}``. Both forms load into this model; an enum without description is written
    back as a list, so the hash of a specification does not depend on the form it was read in.
    """

    doc: str | None = None
    values: list[str]

    @model_validator(mode="before")
    @classmethod
    def _from_list(cls, data: Any) -> Any:
        return {"values": data} if isinstance(data, list) else data

    @model_serializer(mode="wrap")
    def _as_list_without_doc(self, handler: Any) -> Any:
        data = handler(self)
        return data["values"] if data.get("doc") is None else data

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: Any, handler: Any) -> JsonSchemaValue:
        object_form = handler(core_schema)
        return {"anyOf": [{"type": "array", "items": {"type": "string"}}, object_form]}


ThemeRole = Literal["selectable", "support"]


class ThemeInfo(_SpecBase):
    """
    Identity of the theme.

    ``role`` says how the theme is used. ``selectable`` (the default) is a theme the annotator
    can choose: it lists the models to offer in ``selectable``. ``support`` is a theme of shared
    models and enums with no selectable models: it is loaded only when another theme depends on
    it, and it is not offered. The role is written to the document only when it is ``support``.
    """

    path: str
    description: str
    depends_on: list[str] = Field(default_factory=list)
    role: ThemeRole = "selectable"


class ThemeSpec(_SpecBase):
    """A whole theme specification document."""

    spec_version: int
    theme: ThemeInfo
    enums: dict[str, EnumSpec] = Field(default_factory=dict)
    models: dict[str, ModelSpec] = Field(default_factory=dict)
    selectable: list[str] = Field(default_factory=list)


SUPPORTED_BUNDLE_VERSIONS = (1,)


class ThemeBundle(_SpecBase):
    """Several theme specifications created together; each item is a whole ``ThemeSpec``."""

    bundle_version: int
    description: str | None = None
    themes: list[ThemeSpec] = Field(min_length=1)
