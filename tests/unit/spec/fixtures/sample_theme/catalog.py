"""Catalog of the sample theme used by the translator tests."""

from __future__ import annotations

from .models import Study, Supplier

THEME_DESCRIPTION: str = "Sample theme with one of every construct the translators handle."

SELECTABLE_MODELS: list[type] = [Study, Supplier]
