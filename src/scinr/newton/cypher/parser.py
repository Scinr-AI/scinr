"""Cypher 25 parser: query text to ANTLR parse tree.

The ANTLR runtime and the generated lexer/parser are imported on the first call to
:func:`parse` (the import costs ~300 ms), so importing this module is cheap.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from ..exceptions import CypherSyntaxError

if TYPE_CHECKING:
    from ._generated.Cypher25Parser import Cypher25Parser

    StatementsContext = Cypher25Parser.StatementsContext

#: Prefix the guard of graphApi puts in front of the rewritten query. The ``statements``
#: rule of the grammar does not accept it, so it is removed before parsing (D9).
CYPHER_25_PREFIX = "CYPHER 25 "

#: Any other leading keyword that selects a version or an execution mode is rejected.
_REJECTED_PREFIX_RE = re.compile(r"\s*(CYPHER|EXPLAIN|PROFILE)\b", re.IGNORECASE)


def _make_error_listener() -> Any:
    """Build the ANTLR error listener (needs the runtime, hence not at module level)."""
    from antlr4.error.ErrorListener import ErrorListener

    class _RaiseOnError(ErrorListener):
        """Turn any lexer or parser error into :class:`CypherSyntaxError` (no recovery)."""

        def syntaxError(  # noqa: N802 - ANTLR callback name
            self, recognizer, offendingSymbol, line, column, msg, e
        ):
            raise CypherSyntaxError(f"Cypher syntax error at {line}:{column}: {msg}")

    return _RaiseOnError()


class _Bail(Exception):
    """Stage one of :func:`_parse_sll` gave up: parse again with full LL."""


def _make_bail_listener() -> Any:
    from antlr4.error.ErrorListener import ErrorListener

    class _BailOnError(ErrorListener):
        def syntaxError(  # noqa: N802 - ANTLR callback name
            self, recognizer, offendingSymbol, line, column, msg, e
        ):
            raise _Bail

    return _BailOnError()


def _parse_sll(text: str) -> StatementsContext | None:
    """Stage one of the two-stage parse ANTLR recommends: SLL prediction, no error recovery.

    SLL prediction is several times faster than full LL (WP14: p50 7.2 -> 1.7 ms, p95 51 ->
    7.3 ms over the corpus). When it succeeds, the tree is the one LL would build: ANTLR
    documents that SLL either returns the LL parse tree or reports an error, for grammars
    without semantic predicates (this one has none). On any lexer or parser error it returns
    ``None`` and :func:`parse` parses again with LL and the usual error listener, so every
    syntax error is reported exactly as before. Checked on every query of the corpora
    (identical trees, ``tests/unit/cypher/test_parser.py``).
    """
    from antlr4 import CommonTokenStream, InputStream
    from antlr4.atn.PredictionMode import PredictionMode
    from antlr4.error.Errors import ParseCancellationException
    from antlr4.error.ErrorStrategy import BailErrorStrategy

    from ._generated.Cypher25Lexer import Cypher25Lexer
    from ._generated.Cypher25Parser import Cypher25Parser

    listener = _make_bail_listener()
    lexer = Cypher25Lexer(InputStream(text))
    lexer.removeErrorListeners()
    lexer.addErrorListener(listener)
    parser = Cypher25Parser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(listener)
    parser._interp.predictionMode = PredictionMode.SLL
    parser._errHandler = BailErrorStrategy()
    try:
        return parser.statements()
    except (_Bail, ParseCancellationException):
        return None


def parse(text: str) -> StatementsContext:
    """
    Parse a Cypher 25 query.

    Removes the exact prefix ``"CYPHER 25 "`` if present. Any other ``CYPHER``,
    ``EXPLAIN`` or ``PROFILE`` prefix is rejected.

    Args:
        text: The query text.

    Returns:
        The ``StatementsContext`` at the root of the parse tree.

    Raises:
        CypherSyntaxError: On a lexical or syntax error, or a rejected prefix.
    """
    if text.startswith(CYPHER_25_PREFIX):
        text = text[len(CYPHER_25_PREFIX) :]
    if _REJECTED_PREFIX_RE.match(text):
        raise CypherSyntaxError(
            "CYPHER, EXPLAIN and PROFILE prefixes are not supported; "
            "send the bare query (an optional 'CYPHER 25 ' prefix is accepted)"
        )

    tree = _parse_sll(text)
    if tree is not None:
        return tree
    return _parse_ll(text)


def _parse_ll(text: str) -> StatementsContext:
    """Full LL prediction; any lexer or parser error raises :class:`CypherSyntaxError`."""
    from antlr4 import CommonTokenStream, InputStream

    from ._generated.Cypher25Lexer import Cypher25Lexer
    from ._generated.Cypher25Parser import Cypher25Parser

    listener = _make_error_listener()
    lexer = Cypher25Lexer(InputStream(text))
    lexer.removeErrorListeners()
    lexer.addErrorListener(listener)
    parser = Cypher25Parser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(listener)
    return parser.statements()
