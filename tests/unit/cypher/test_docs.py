"""
tests/unit/cypher/test_docs.py -- the user guide ``docs/user-guides/cypher-sql.md`` follows
``inventory.py`` and ``functions.py`` (WP15).

The tables between the ``GENERATED`` markers of the guide are produced by
``scripts/cypher_inventory.py``; this test runs the same check as ``--docs-check``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from scinr.newton.cypher.inventory import CLASSIFICATION, WRITE_CLASSES, Kind

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "cypher_inventory.py"


@pytest.fixture(scope="module")
def inventory_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("cypher_inventory_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_guide_matches_inventory_and_functions(inventory_script: ModuleType) -> None:
    assert inventory_script.docs_problems() == []


def test_every_rejected_rule_is_described(inventory_script: ModuleType) -> None:
    rejected = {
        name
        for name, kind in CLASSIFICATION.items()
        if kind in (Kind.PHASE_B, Kind.UNSUPPORTED) and name not in WRITE_CLASSES
    }
    assert rejected == set(inventory_script.RULE_NOTES)
