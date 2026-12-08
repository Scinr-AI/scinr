"""Base profile registry."""

import importlib.metadata

import pytest
from pydantic import BaseModel

from scinr.newton.exceptions import ConfigurationError
from scinr.newton.spec import bases
from scinr.newton.spec.bases import (
    StrictBase,
    _reset_model_bases_for_tests,
    find_model_base_by_class,
    get_model_base,
    list_model_bases,
    register_model_base,
)


@pytest.fixture(autouse=True)
def _clean():
    _reset_model_bases_for_tests()
    yield
    _reset_model_bases_for_tests()


def test_builtins():
    infos = list_model_bases()
    assert [i.name for i in infos] == ["plain", "strict"]
    assert get_model_base("plain") is BaseModel
    assert get_model_base("strict") is StrictBase
    assert infos[0].description == "No extra behaviour."
    cfg = StrictBase.model_config
    assert cfg["extra"] == "forbid"
    assert cfg["validate_assignment"] is True
    assert cfg["str_strip_whitespace"] is True
    assert cfg["use_enum_values"] is True


def test_register_new_with_metadata():
    class Mine(BaseModel):
        pass

    register_model_base("mine", Mine, description="d", required_metadata={"SECTIONS": "list[str]"})
    info = next(i for i in list_model_bases() if i.name == "mine")
    assert info.required_metadata == {"SECTIONS": "list[str]"}
    assert info.qualname == f"{Mine.__module__}:{Mine.__qualname__}"
    assert get_model_base("mine") is Mine
    assert [i.name for i in list_model_bases()] == sorted(i.name for i in list_model_bases())


def test_same_class_twice_is_noop_other_class_fails():
    class A(BaseModel):
        pass

    class B(BaseModel):
        pass

    register_model_base("x", A)
    register_model_base("x", A)
    with pytest.raises(ConfigurationError):
        register_model_base("x", B)


def test_invalid_metadata_type_fails():
    class A(BaseModel):
        pass

    with pytest.raises(ConfigurationError):
        register_model_base("bad", A, required_metadata={"K": "list["})


def test_unknown_base_fails():
    with pytest.raises(ConfigurationError):
        get_model_base("nope")


def test_find_by_class():
    assert find_model_base_by_class(StrictBase).name == "strict"
    assert find_model_base_by_class(BaseModel).name == "plain"

    class Other(BaseModel):
        pass

    assert find_model_base_by_class(Other) is None


class EpBase(BaseModel):
    """First line is the description.

    More text.
    """

    __scinr_required_metadata__ = {"CODES": "list[str]"}


def test_entry_point_is_listed(monkeypatch):
    class _EP:
        name = "from_ep"
        value = f"{EpBase.__module__}:EpBase"

        def load(self):
            return EpBase

    class _Broken:
        name = "broken"
        value = "no.such:Thing"

        def load(self):
            raise ImportError("boom")

    def _entry_points(**kwargs):
        if kwargs.get("group") == "scinr.newton.model_bases":
            return [_EP(), _Broken()]
        return []

    monkeypatch.setattr(importlib.metadata, "entry_points", _entry_points)
    _reset_model_bases_for_tests()
    names = [i.name for i in list_model_bases()]
    assert names == ["from_ep", "plain", "strict"]
    info = next(i for i in list_model_bases() if i.name == "from_ep")
    assert info.description == "First line is the description."
    assert info.required_metadata == {"CODES": "list[str]"}
    assert bases.get_model_base("from_ep") is EpBase
