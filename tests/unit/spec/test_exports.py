"""Public exports of the spec package."""

import scinr.newton as newton
from scinr.newton import spec

NAMES = [
    "ThemeSpec", "ModelSpec", "FieldSpec", "GraphSpec", "OneOfSpec", "ThemeInfo", "ThemeRole", "PostStep",
    "load_theme_spec", "dump_theme_spec", "spec_hash", "theme_spec_json_schema",
    "SUPPORTED_SPEC_VERSIONS", "ModelBaseInfo", "register_model_base", "get_model_base",
    "list_model_bases", "PostFunctionInfo", "list_post_functions", "post_validator",
    "post_model_validator", "post_steps_of", "trace_post_changes",
    "validate_theme_spec", "SpecIssue", "SpecLimits", "AvailableTheme", "has_errors",
    "available_themes_from_classes", "build_theme_from_spec",
    "export_theme_spec", "translate_python_theme", "translate_python_zip", "TranslationResult",
    "render_theme_python", "compare_model_classes",
    "dry_run_extraction", "convert_file_to_pages", "DryRunResult", "DryRunPageResult", "PostChange",
    "ThemeBundle", "SUPPORTED_BUNDLE_VERSIONS", "load_theme_bundle", "dump_theme_bundle",
    "theme_bundle_json_schema", "ArchiveLimits", "BundleThemeTranslation", "BundleTranslationResult", "translate_python_bundle", "translate_python_bundle_zip", "available_theme_from_spec", "BundleLimits", "BundleValidation",
    "bundle_order", "validate_theme_bundle",
    "dry_run_tabular", "DryRunTabularResult", "DryRunSheetResult", "DryRunRowResult", "DryRunColumn",
    "DryRunColumnTarget", "DryRunFieldWithoutColumn", "DryRunRowNormalization",
]  # fmt: skip


def test_spec_package_exports():
    for name in NAMES:
        assert name in spec.__all__
        assert hasattr(spec, name)


def test_newton_exports_without_duplicates():
    for name in [*NAMES, "SpecError", "SpecFormatError", "SpecValidationError", "TabularFileError"]:
        assert getattr(newton, name) is not None
        assert newton.__all__.count(name) == 1
