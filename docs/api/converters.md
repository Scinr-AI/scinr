# Converters API

Document format converters used in Stage 0 (Preprocess).

## Converter Registry

::: scinr.newton.converters.registry

## Base Classes

::: scinr.newton.converters.base

## Format Converters

The PPTX, HTML, TXT/MD and API JSON/XML converters are not registered since 0.8.0 (they lose information silently), so they are not documented here; `convert_api()` always raises.

::: scinr.newton.converters.pdf

::: scinr.newton.converters.docx

::: scinr.newton.converters.docx_numbering

::: scinr.newton.converters.xlsx

::: scinr.newton.converters.csv

## Image, Audio and Video Converters

Always registered; a missing requirement (`vision_llm`, `transcriber`,
`ffmpeg`) fails that document at conversion with a message that says how to
configure it. See the [Multimodal Ingestion guide](../user-guides/multimodal-ingestion.md).

::: scinr.newton.converters.image

::: scinr.newton.converters.audio

::: scinr.newton.converters.video

::: scinr.newton.converters.media_common

## Vision and Embedded-Image Enrichment

Descriptions of embedded images (PDF, DOCX, PPTX), standalone images and video
frames with the configured `vision_llm`.

::: scinr.newton.converters.vision

::: scinr.newton.converters.vision_prompts

::: scinr.newton.converters.enrichment
