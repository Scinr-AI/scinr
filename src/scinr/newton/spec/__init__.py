"""Declarative theme specifications: format, loading, validation, base profiles and normalization functions."""

from scinr.newton.spec.bases import (
    ModelBaseInfo,
    get_model_base,
    list_model_bases,
    register_model_base,
)
from scinr.newton.spec.build import build_theme_from_spec
from scinr.newton.spec.dry_run import (
    DryRunPageResult,
    DryRunResult,
    PostChange,
    convert_file_to_pages,
    dry_run_extraction,
)
from scinr.newton.spec.equivalence import compare_model_classes
from scinr.newton.spec.export import export_theme_spec
from scinr.newton.spec.io import (
    dump_theme_spec,
    load_theme_spec,
    spec_hash,
    theme_spec_json_schema,
)
from scinr.newton.spec.models import (
    SUPPORTED_SPEC_VERSIONS,
    EnumSpec,
    FieldSpec,
    GraphSpec,
    ModelSpec,
    OneOfSpec,
    PostStep,
    ThemeInfo,
    ThemeSpec,
)
from scinr.newton.spec.post import (
    PostFunctionInfo,
    list_post_functions,
    post_model_validator,
    post_steps_of,
    post_validator,
    trace_post_changes,
)
from scinr.newton.spec.render import render_theme_python
from scinr.newton.spec.translate import (
    TranslationResult,
    translate_python_theme,
    translate_python_zip,
)
from scinr.newton.spec.validation import (
    AvailableTheme,
    SpecIssue,
    SpecLimits,
    available_themes_from_classes,
    has_errors,
    validate_theme_spec,
)

__all__ = [
    "DryRunPageResult",
    "DryRunResult",
    "PostChange",
    "convert_file_to_pages",
    "dry_run_extraction",
    "AvailableTheme",
    "SUPPORTED_SPEC_VERSIONS",
    "EnumSpec",
    "FieldSpec",
    "GraphSpec",
    "ModelBaseInfo",
    "ModelSpec",
    "OneOfSpec",
    "PostFunctionInfo",
    "PostStep",
    "SpecIssue",
    "SpecLimits",
    "ThemeInfo",
    "ThemeSpec",
    "TranslationResult",
    "available_themes_from_classes",
    "build_theme_from_spec",
    "compare_model_classes",
    "dump_theme_spec",
    "export_theme_spec",
    "get_model_base",
    "has_errors",
    "list_model_bases",
    "list_post_functions",
    "load_theme_spec",
    "post_model_validator",
    "post_steps_of",
    "post_validator",
    "register_model_base",
    "render_theme_python",
    "spec_hash",
    "theme_spec_json_schema",
    "trace_post_changes",
    "translate_python_theme",
    "translate_python_zip",
    "validate_theme_spec",
]
