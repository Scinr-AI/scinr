"""tests/unit/cypher/test_inventory.py — classification of the grammar rules (WP3)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from scinr.newton.cypher.inventory import (
    CLASSIFICATION,
    WRITE_CLASSES,
    Kind,
    parser_context_names,
)

REPO = Path(__file__).resolve().parents[3]


def test_every_parser_class_is_classified() -> None:
    missing = parser_context_names() - set(CLASSIFICATION)
    assert not missing, f"classes of the parser missing from CLASSIFICATION: {sorted(missing)}"


def test_classification_has_no_unknown_names() -> None:
    extra = set(CLASSIFICATION) - parser_context_names()
    assert not extra, f"names in CLASSIFICATION that the parser does not have: {sorted(extra)}"


def test_classification_covers_480_classes() -> None:
    assert len(CLASSIFICATION) == len(parser_context_names()) == 480


def test_values_are_kinds() -> None:
    assert all(isinstance(kind, Kind) for kind in CLASSIFICATION.values())


def test_write_classes_are_unsupported() -> None:
    assert WRITE_CLASSES <= set(CLASSIFICATION)
    assert all(CLASSIFICATION[name] is Kind.UNSUPPORTED for name in WRITE_CLASSES)


def test_plan_examples() -> None:
    """Spot checks of the groups of 4.8 of the master plan."""
    expected = {
        "Command": Kind.UNSUPPORTED,
        "CreateClause": Kind.UNSUPPORTED,
        "ShortestPathPattern": Kind.UNSUPPORTED,
        "ShortestGroup": Kind.UNSUPPORTED,
        "VectorFunction": Kind.UNSUPPORTED,
        "MatchClause": Kind.SUPPORTED,
        "NodePattern": Kind.SUPPORTED,
        "FunctionInvocation": Kind.SUPPORTED,
        "PathLength": Kind.SUPPORTED,
        "DynamicLabel": Kind.PHASE_B,
        "MatchMode": Kind.PHASE_B,
        "When": Kind.PHASE_B,
        "ForListClause": Kind.PHASE_B,
        "NormalizeFunction": Kind.PHASE_B,
        "ProcedureName": Kind.UNSUPPORTED,
        "YieldClause": Kind.UNSUPPORTED,
        "SymbolicNameString": Kind.LEXICAL,
        "PropertyKeyName": Kind.LEXICAL,
    }
    assert {name: CLASSIFICATION[name] for name in expected} == expected


def test_check_script_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "cypher_inventory.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
