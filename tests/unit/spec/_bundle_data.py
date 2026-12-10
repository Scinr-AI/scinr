"""Shared theme documents for the bundle tests."""

CORE = {
    "spec_version": 1,
    "theme": {"path": "onto/core", "description": "Shared concepts.", "role": "support"},
    "models": {
        "Organization": {
            "base": "plain",
            "doc": "An organization.",
            "fields": {
                "name": {
                    "type": "str | None",
                    "default": None,
                    "description": "Name.",
                    "graph": {"entity_label": "Organization"},
                }
            },
        }
    },
}
CARE = {
    "spec_version": 1,
    "theme": {"path": "onto/care", "description": "Clinical care.", "depends_on": ["onto/core"]},
    "models": {
        "Visit": {
            "base": "plain",
            "doc": "A visit.",
            "fields": {
                "site": {"type": "Organization | None", "default": None, "description": "Where."}
            },
        }
    },
    "selectable": ["Visit", "Organization"],
}
