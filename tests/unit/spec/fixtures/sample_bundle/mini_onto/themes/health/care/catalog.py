"""Clinical care."""

from ....concepts.core import Organization
from .models import Encounter

THEME_DESCRIPTION = "Clinical care."
SELECTABLE_MODELS: list[type] = [Encounter, Organization]
