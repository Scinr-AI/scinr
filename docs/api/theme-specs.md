# Theme Specs API

Declarative theme specifications. See the [Theme Specs guide](../user-guides/theme-specs.md).

## Format and loading

::: scinr.newton.spec.models.ThemeSpec

::: scinr.newton.spec.models.EnumSpec

::: scinr.newton.spec.io.load_theme_spec

::: scinr.newton.spec.io.dump_theme_spec

::: scinr.newton.spec.io.spec_hash

::: scinr.newton.spec.io.theme_spec_json_schema

::: scinr.newton.spec.models.ThemeBundle

::: scinr.newton.spec.io.load_theme_bundle

::: scinr.newton.spec.io.dump_theme_bundle

::: scinr.newton.spec.io.theme_bundle_json_schema

## Validation

::: scinr.newton.spec.validation.validate_theme_spec

::: scinr.newton.spec.validation.has_errors

::: scinr.newton.spec.validation.available_themes_from_classes

::: scinr.newton.spec.validation.SpecIssue

::: scinr.newton.spec.validation.AvailableTheme

::: scinr.newton.spec.validation.SpecLimits

::: scinr.newton.spec.validation.available_theme_from_spec

::: scinr.newton.spec.bundle.validate_theme_bundle

::: scinr.newton.spec.bundle.bundle_order

::: scinr.newton.spec.bundle.BundleValidation

::: scinr.newton.spec.bundle.BundleLimits

## Building

::: scinr.newton.spec.build.build_theme_from_spec

## Base profiles

::: scinr.newton.spec.bases.register_model_base

::: scinr.newton.spec.bases.get_model_base

::: scinr.newton.spec.bases.list_model_bases

::: scinr.newton.spec.bases.ModelBaseInfo

## Normalization functions

::: scinr.newton.spec.post.list_post_functions

::: scinr.newton.spec.post.post_validator

::: scinr.newton.spec.post.post_model_validator

::: scinr.newton.spec.post.post_record_validator

::: scinr.newton.spec.post.record_steps_of

::: scinr.newton.spec.post.PostFunctionInfo

## Translators

::: scinr.newton.spec.export.export_theme_spec

::: scinr.newton.spec.translate.translate_python_theme

::: scinr.newton.spec.translate.translate_python_zip

::: scinr.newton.spec.translate.TranslationResult

::: scinr.newton.spec.translate_bundle.translate_python_bundle_zip

::: scinr.newton.spec.translate_bundle.translate_python_bundle

::: scinr.newton.spec.translate_bundle.BundleTranslationResult

::: scinr.newton.spec.translate_bundle.BundleThemeTranslation

::: scinr.newton.spec._archive.ArchiveLimits

::: scinr.newton.spec.render.render_theme_python

::: scinr.newton.spec.equivalence.compare_model_classes

::: scinr.newton.spec.equivalence.compare_model_behaviour

## Dry run

::: scinr.newton.spec.dry_run.dry_run_extraction

::: scinr.newton.spec.dry_run.convert_file_to_pages

::: scinr.newton.spec.dry_run.DryRunResult

::: scinr.newton.spec.dry_run.DryRunPageResult

::: scinr.newton.spec.dry_run.PostChange

::: scinr.newton.spec.tabular_dry_run.dry_run_tabular

::: scinr.newton.spec.tabular_dry_run.DryRunTabularResult

::: scinr.newton.spec.tabular_dry_run.DryRunSheetResult

::: scinr.newton.spec.tabular_dry_run.DryRunRowResult

::: scinr.newton.spec.tabular_dry_run.DryRunRowNormalization

::: scinr.newton.spec.tabular_dry_run.DryRunColumn

::: scinr.newton.spec.tabular_dry_run.DryRunColumnTarget

::: scinr.newton.spec.tabular_dry_run.DryRunFieldWithoutColumn

::: scinr.newton.spec.tabular_dry_run.analyze_mapping
