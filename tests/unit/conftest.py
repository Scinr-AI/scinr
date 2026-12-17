"""tests/unit/conftest.py -- Make the SQL fixtures of ``tests/sql`` available to the unit tests."""

import pytest

from tests.sql.conftest import pg_schema, pg_url, sql_backend, sqlite_url  # noqa: F401


@pytest.fixture
def legacy_converters(monkeypatch):
    """Re-register the converters disabled in 0.8.0 (text, HTML, PPTX) for one test.

    The built-in registry blocks ``.txt``, ``.md``, ``.html``, ``.htm`` and ``.pptx``.
    Tests of code that is format-agnostic, or of the converter classes through the
    registry, opt in with this fixture; the registry is restored afterwards.
    """
    from scinr.newton.converters import registry
    from scinr.newton.converters.html import HtmlConverter
    from scinr.newton.converters.pptx import PptxConverter
    from scinr.newton.converters.text import TextConverter

    built = registry._get_registry()
    for cls in (TextConverter, HtmlConverter, PptxConverter):
        for ext in cls.supported_extensions:
            monkeypatch.setitem(built, ext, cls)
