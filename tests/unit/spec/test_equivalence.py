"""compare_model_classes: what makes two model classes equivalent."""

from typing import ClassVar

import pytest
from pydantic import BaseModel, Field, field_validator

from scinr.newton.spec import compare_model_classes
from scinr.newton.spec.bases import _reset_model_bases_for_tests, register_model_base
from scinr.newton.spec.post import post_validator


@pytest.fixture(autouse=True)
def _bases():
    _reset_model_bases_for_tests()
    yield
    _reset_model_bases_for_tests()


def test_identical_classes_are_equivalent():
    class A(BaseModel):
        """Doc."""

        x: str | None = Field(
            default=None, description="x", json_schema_extra={"entity_label": "X"}
        )

    class B(BaseModel):
        """Doc."""

        x: str | None = Field(
            default=None, description="x", json_schema_extra={"entity_label": "X"}
        )

    B.__name__ = A.__name__ = "Same"
    assert compare_model_classes(A, B) == []


def test_default_factory_and_literal_empty_default_are_equal():
    class A(BaseModel):
        items: list[str] = Field(default_factory=list)

    class B(BaseModel):
        items: list[str] = Field(default=[])

    B.__name__ = A.__name__ = "Same"
    assert compare_model_classes(A, B) == []


def test_schema_difference_is_reported():
    class A(BaseModel):
        x: str | None = None

    class B(BaseModel):
        x: int | None = None

    B.__name__ = A.__name__ = "Same"
    assert any("JSON schema" in d for d in compare_model_classes(A, B))


def test_json_schema_extra_difference_is_reported():
    class A(BaseModel):
        x: str | None = Field(default=None, json_schema_extra={"entity_label": "A"})

    class B(BaseModel):
        x: str | None = Field(default=None, json_schema_extra={"entity_label": "B"})

    B.__name__ = A.__name__ = "Same"
    assert any("json_schema_extra" in d for d in compare_model_classes(A, B))


def test_class_vars_and_doc_are_compared():
    class A(BaseModel):
        """One."""

        SECTIONS: ClassVar[list[str]] = ["a"]

    class B(BaseModel):
        """Two."""

        SECTIONS: ClassVar[list[str]] = ["b"]

    B.__name__ = A.__name__ = "Same"
    found = compare_model_classes(A, B)
    assert any("ClassVar" in d for d in found)
    assert any("docstring" in d for d in found)


def test_base_profile_is_compared():
    class Profile(BaseModel):
        pass

    register_model_base("prof", Profile)

    class A(Profile):
        x: str | None = None

    class B(BaseModel):
        x: str | None = None

    B.__name__ = A.__name__ = "Same"
    assert any("base profile" in d for d in compare_model_classes(A, B))


def test_declared_validators_are_compared():
    class A(BaseModel):
        x: str | None = None

        @field_validator("x")
        @classmethod
        def _check(cls, value):
            return value

    class B(BaseModel):
        x: str | None = None

    B.__name__ = A.__name__ = "Same"
    assert any("validators" in d for d in compare_model_classes(A, B))


def test_post_steps_are_compared_and_none_equals_empty():
    from typing import Annotated

    class A(BaseModel):
        x: Annotated[str | None, post_validator([{"fn": "trim"}], "str | None")] = None

    class B(BaseModel):
        x: str | None = None

    class C(BaseModel):
        x: Annotated[str | None, post_validator([{"fn": "trim"}], "str | None")] = None

    A.__name__ = B.__name__ = C.__name__ = "Same"
    assert any("post steps" in d for d in compare_model_classes(A, B))
    assert compare_model_classes(A, C) == []
