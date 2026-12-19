"""
navigation/models.py — Engine-neutral return types for the navigation API.

Every navigator method returns one of these light Pydantic models (or a list of
them). They carry **no** engine-specific types. Each model exposes an opaque
``raw`` dict holding the backend-native record it was built from — useful for
debugging, **not** something to depend on across engines.

All models are frozen: navigation is read-only and its results are snapshots.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from scinr.newton.models.transcript import TranscriptCue
from scinr.newton.storage.models import PageImageRecord, RawFileRecord
from scinr.newton.utils.tenancy import GLOBAL_CATALOG_TENANT


class _Base(BaseModel):
    """Common config for all navigation result models."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    raw: dict[str, Any] = Field(
        default_factory=dict,
        repr=False,
        description="Opaque engine-native record. Do not depend on its shape across engines.",
    )


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


class DocumentRef(_Base):
    """A ``:Document`` node — a leaf document or a folder-parent."""

    path: str
    name: str
    version: int
    latest: bool
    is_folder: bool
    raw_file_id: str | None = None
    load_date: str | None = None
    tenant_id: str | None = None
    created_by_user_id: str | None = None
    job_id: str | None = None
    context_instructions: str | None = None
    #: True for a frozen stub (see ``freeze_document()``).
    frozen: bool = False
    #: ISO timestamp of the freeze, None when not frozen.
    frozen_at: str | None = None
    #: True while a freeze is unfinished: part of the subtree is still in the graph.
    frozen_cleanup_pending: bool = False


class DocumentTree(DocumentRef):
    """A ``DocumentRef`` plus nested ``IS_COMPOSED_OF`` children.

    Also used as a single-spine *lineage* (root → … → target) by
    ``get_document_ancestors``: there every node has exactly zero or one child.
    """

    depth: int = 0
    children: list[DocumentTree] = Field(default_factory=list)


class DocumentStats(_Base):
    """Aggregate counts for one document version."""

    path: str
    version: int
    structure_nodes: int = 0
    structure_nodes_by_role: dict[str, int] = Field(default_factory=dict)
    info_units: int = 0
    model_decisions: int = 0
    model_decisions_matched: int = 0
    model_decisions_proposed: int = 0
    extraction_results: int = 0
    model_instances: int = 0
    model_instances_by_class: dict[str, int] = Field(default_factory=dict)
    labeled_entities: int = 0
    labeled_entities_by_label: dict[str, int] = Field(default_factory=dict)
    triples: int = 0


# ---------------------------------------------------------------------------
# Structure nodes
# ---------------------------------------------------------------------------


class StructureNodeRef(_Base):
    """A ``:StructureNode`` (section, subsection, table, row, …).

    ``document_path`` / ``document_version`` are populated only when the query
    that produced this ref already carried the owning ``:Document`` — they are
    never derived by parsing the composite ``id`` (which is not safely
    parseable).
    """

    id: str
    node_id: str
    title: str | None = None
    role: str
    types: list[str] = Field(default_factory=list)
    appearance_order: int = 0
    theme: str | None = None
    source_page_ids: list[str] = Field(default_factory=list)
    row_index: int | None = None
    document_path: str | None = None
    document_version: int | None = None


class StructureTree(StructureNodeRef):
    """A ``StructureNodeRef`` plus its nested ``HAS_CHILD`` children."""

    depth: int = 0
    info_units: list[InfoUnitRef] | None = None
    children: list[StructureTree] = Field(default_factory=list)


class NodePath(_Base):
    """The chain of structure nodes from a document root down to one node."""

    document: DocumentRef | None = None
    nodes: list[StructureNodeRef] = Field(default_factory=list)


class NodeDescription(_Base):
    """An aggregate, human-oriented view of one structure node."""

    node: StructureNodeRef
    ancestors: list[StructureNodeRef] = Field(default_factory=list)
    info_units: list[InfoUnitRef] = Field(default_factory=list)
    model_decision: ModelDecisionRef | None = None
    extraction: ExtractionResultRef | None = None
    model_instance_count: int = 0
    child_count: int = 0
    source_page_ids: list[str] = Field(default_factory=list)
    source_text: list[PageText] | None = None


# ---------------------------------------------------------------------------
# InfoUnits
# ---------------------------------------------------------------------------


class InfoUnitRef(_Base):
    """A ``:InfoUnit`` — the smallest citable summary unit."""

    uid: str
    info_unit_id: str | None = None
    title: str
    description: str
    order: int = 0


class InfoUnitWithNode(InfoUnitRef):
    """An ``InfoUnitRef`` annotated with its owning structure node."""

    node_id: str
    node_title: str | None = None


class ScoredInfoUnit(InfoUnitWithNode):
    """An ``InfoUnitWithNode`` plus a relevance ``score`` (search results)."""

    score: float = 1.0


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------


class ModelDecisionRef(_Base):
    """A ``:ModelDecision`` — Stage 3 annotation outcome for a node.

    ``confidence`` is a free word the annotation LLM emits (``"high"`` /
    ``"medium"`` / ``"low"`` in practice), **not** a number. ``coverage_gaps``
    is a list of strings (often empty).
    """

    uid: str
    matched_model_class: str | None = None
    confidence: str | None = None
    rationale: str | None = None
    coverage_gaps: list[str] = Field(default_factory=list)
    propose_new_model: bool | None = None
    proposed_model_description: str | None = None
    document_name: str | None = None
    timestamp: str | None = None
    source: str | None = None
    matched_model: str | None = None
    complementary_models: list[str] = Field(default_factory=list)
    supplementary_fields: list[str] = Field(default_factory=list)


class ModelDecisionWithNode(ModelDecisionRef):
    """A ``ModelDecisionRef`` annotated with its owning structure node."""

    node_id: str
    node_title: str | None = None


class DocumentModelProfile(_Base):
    """How a whole document was semantically catalogued by annotation.

    A compact roll-up of the ``matched`` and ``complementary`` model classes
    across every ``:ModelDecision`` of the document, with per-class node counts —
    without listing the individual decisions.
    """

    path: str
    version: int
    matched: list[ModelClassStat] = Field(default_factory=list)
    complementary: list[ModelClassStat] = Field(default_factory=list)
    proposed: list[str] = Field(default_factory=list)
    unannotated_nodes: int = 0


class ProposedFieldRef(_Base):
    """A single field of a ``:ProposedModel`` (or a ``:SupplementaryField``)."""

    field_name: str
    field_type: str | None = None
    description: str | None = None
    required: bool | None = None


class ProposedModelRef(_Base):
    """A ``:ProposedModel`` suggested during annotation when nothing matched."""

    uid: str
    schema_name: str | None = None
    description: str | None = None
    fields: list[ProposedFieldRef] = Field(default_factory=list)
    node_id: str | None = None

    @property
    def name(self) -> str | None:
        """Alias for :attr:`schema_name`."""
        return self.schema_name


class AnnotationCoverage(_Base):
    """How much of a document was annotated."""

    path: str
    version: int
    total_nodes: int = 0
    annotated: int = 0
    unannotated: int = 0
    matched: int = 0
    proposed: int = 0
    ratio: float = 0.0


# ---------------------------------------------------------------------------
# Extraction & model instances
# ---------------------------------------------------------------------------


class ExtractionResultRef(_Base):
    """A ``:ExtractionResult`` — Stage 4 output for a node.

    ``is_triple`` is derived (``model_class == "Triple"``), not a stored prop.
    """

    uid: str
    node_full_id: str | None = None
    model_class: str
    document_name: str | None = None
    timestamp: str | None = None
    is_triple: bool = False
    primary_model: str | None = None
    complementary_models: list[str] = Field(default_factory=list)


class ExtractionResultWithNode(ExtractionResultRef):
    """An ``ExtractionResultRef`` annotated with its owning structure node."""

    node_id: str
    node_title: str | None = None


class ModelInstanceRef(_Base):
    """A ``:ModelInstance`` — one extracted record; field values in ``properties``."""

    uid: str
    model_class: str
    properties: dict[str, Any] = Field(default_factory=dict)
    is_shell: bool | None = None
    via_rel: str | None = None
    direction: Literal["out", "in"] | None = None
    index: int | None = None


class ModelInstanceTree(ModelInstanceRef):
    """A ``ModelInstanceRef`` plus its nested outgoing-edge children."""

    depth: int = 0
    children: list[ModelInstanceTree] = Field(default_factory=list)


class ModelInstanceRelation(_Base):
    """A relationship between two ``:ModelInstance`` nodes, with direction."""

    rel_type: str
    direction: Literal["out", "in"]
    other: ModelInstanceRef


# ---------------------------------------------------------------------------
# Entities & triples
# ---------------------------------------------------------------------------


class LabeledEntityRef(_Base):
    """A ``:LabeledEntity`` — a deduplicated, labelled entity value."""

    uid: str
    label: str
    value: str
    normalized_value: str
    field_name: str | None = None
    list_index: int | None = None


class EntityRelation(_Base):
    """A Level-2 ``field_relationships`` edge between labeled entities."""

    rel_type: str
    direction: Literal["out", "in"]
    other: LabeledEntityRef


class Triple(_Base):
    """A subject–predicate–object statement (``Triple`` fallback extraction).

    ``predicate`` / ``predicate_raw`` / ``object`` are ``None`` when the subject
    entity has no predicate edge to an object entity of the same extraction
    result (a partial / dangling statement).
    """

    subject: str
    predicate: str | None = None
    object: str | None = None
    predicate_raw: str | None = None
    node_id: str | None = None


# ---------------------------------------------------------------------------
# Catalogue / schema introspection
# ---------------------------------------------------------------------------


class CatalogFieldRef(_Base):
    """One ``:ModelField`` of a ``:CatalogModel``."""

    name: str
    type: str | None = None
    entity_label: str | None = None
    is_instance_key: bool | None = None
    required: bool | None = None
    description: str | None = None
    #: Tenant of the catalog (``"__global__"`` for the shared one).
    tenant_id: str = GLOBAL_CATALOG_TENANT
    #: ``False`` once a newer version of its theme no longer declares it.
    active: bool = True


class CatalogModelRef(_Base):
    """A registered ``:CatalogModel``, optionally with its fields.

    ``tenant_id`` and ``active`` tell apart the models of two tenants that share a name, and the
    ones a newer theme version dropped (hidden unless ``include_inactive=True``).
    """

    name: str
    tenant_id: str = GLOBAL_CATALOG_TENANT
    active: bool = True
    description: str | None = None
    selectable: bool | None = None
    fields: list[CatalogFieldRef] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)


class CatalogRelation(_Base):
    """A declared relationship between two catalog entries.

    Covers ``AGGREGATES`` (model → model containment) and the domain
    relationship declarations between ``:CatalogModel`` / ``:EntityLabel`` nodes
    (``SPECIFIED_IN``, ``REQUIREMENT_APPLIES_TO``, …) carrying ``join_via`` /
    ``via_field`` / ``from_field`` / ``to_field`` metadata.
    """

    source: str
    target: str
    rel_type: str
    source_kind: Literal["CatalogModel", "EntityLabel"] = "CatalogModel"
    target_kind: Literal["CatalogModel", "EntityLabel"] = "CatalogModel"
    properties: dict[str, Any] = Field(default_factory=dict)


class CatalogGraph(_Base):
    """The whole model catalogue: nodes plus the relationships between them."""

    models: list[CatalogModelRef] = Field(default_factory=list)
    entity_labels: list[str] = Field(default_factory=list)
    relationships: list[CatalogRelation] = Field(default_factory=list)


#: Which evidence makes a catalogue model "present" in a scope.
CatalogPresence = Literal["model_instances", "annotated", "both"]


class ThemeRef(_Base):
    """A ``:Theme`` node, or a distinct ``theme`` value in use."""

    name: str
    path: str | None = None
    tenant_id: str = GLOBAL_CATALOG_TENANT
    active: bool = True


class ModelClassStat(_Base):
    """Count of the nodes / decisions of one ``model_class``.

    For :meth:`~GraphNavigator.list_model_classes_in_use` (``kind="in_use"``),
    ``count`` is ``model_instances + extraction_results``; the decision lists
    (``matched`` / ``complementary``) leave both breakdown fields ``None``.
    """

    model_class: str
    count: int
    model_instances: int | None = None
    extraction_results: int | None = None
    kind: Literal["in_use", "matched", "complementary"] | None = None


class RoleStat(_Base):
    """Count of ``:StructureNode`` nodes for one role."""

    role: str
    count: int


class EntityLabelStat(_Base):
    """Count of ``:LabeledEntity`` nodes for one label."""

    label: str
    count: int


class RelTypeStat(_Base):
    """Count of a distinct ``(source model, rel_type, target model)`` triple."""

    source_model: str | None = None
    rel_type: str
    target_model: str | None = None
    count: int


class GraphSummary(_Base):
    """Whole-graph counts by node type and (structural) relationship type."""

    node_counts: dict[str, int] = Field(default_factory=dict)
    relationship_counts: dict[str, int] = Field(default_factory=dict)
    total_nodes: int = 0
    total_relationships: int = 0
    total_relationship_types: int = 0
    documents: int = 0
    latest_documents: int = 0


# ---------------------------------------------------------------------------
# Memory summaries & explore
# ---------------------------------------------------------------------------


class ModelClassSummary(_Base):
    """Records of one ``model_class`` split into real, empty and placeholder records.

    A record is *empty* when it has no fields and a *placeholder* when it has exactly one
    field and no ``ExtractionResult`` points at it (see
    :meth:`~GraphNavigator.summarize_model_classes`).
    """

    model_class: str
    records: int  # total - empty - placeholders
    empty: int
    placeholders: int
    selectable: bool | None = None  # ``CatalogModel.selectable`` of the class, if any
    extracted: int = 0  # records an ``ExtractionResult`` of any kind points at
    #: ``"entity"`` for a ``:LabeledEntity`` label (only with ``include_entities=True``).
    kind: Literal["model", "entity"] = "model"


class ModelLinkSummary(_Base):
    """Relationships between two ``model_class`` es through one relationship type."""

    from_class: str
    rel_type: str
    to_class: str
    links: int  # relationships (a)-[r]->(b) between ModelInstance nodes
    to_empty: int  # of them, those that end at an empty record or a placeholder
    from_to_empty: int  # distinct ``a`` records that have any of those
    #: ``"entity"`` when the link ends at a ``:LabeledEntity`` (``include_entities=True``).
    to_kind: Literal["model", "entity"] = "model"
    field_name: str | None = None  # field of ``from_class`` that holds the entity (entity links)
    #: Entities of this row referenced by two or more ``model_class`` es (entity links only).
    shared: int | None = None


class MemoryFingerprint(_Base):
    """A cheap summary of the state of the memory, to tell whether it changed.

    See :meth:`~GraphNavigator.memory_fingerprint`.
    """

    documents: int  # ``latest`` documents in the scope
    versions: int  # documents of every version
    last_load_date: str | None = None  # greatest ``load_date``, ISO text
    frozen: int  # frozen documents
    last_frozen_at: str | None = None  # greatest ``frozen_at``, ISO text
    records: int  # ``:ModelInstance`` nodes with a ``model_class``


class SourceContribution(_Base):
    """Real records of one ``model_class`` carried by exactly this list of job ids."""

    job_ids: list[str]
    model_class: str
    records: int  # real records (not empty, not placeholders); may be 0


class SourceSummary(_Base):
    """The latest version of a source document and what it contributed."""

    path: str
    name: str
    job_id: str | None = None
    job_ids: list[str] = Field(default_factory=list)  # latest's job id, then every version's
    added_at: str | None = None  # ``load_date`` of the latest version, ISO text
    added_by_id: str | None = None
    contributions: list[SourceContribution] = Field(default_factory=list)


class ModelInstanceLink(_Base):
    """A direct relationship between two ``:ModelInstance`` nodes."""

    source: ModelInstanceRef
    rel_type: str
    target: ModelInstanceRef


class ExtractionLink(_Base):
    """A relationship from an ``:ExtractionResult`` to a ``:ModelInstance``."""

    source: GraphNode  # types=["ExtractionResult"], every property but ``embedding``
    rel_type: str
    target: ModelInstanceRef


class ModelInstanceMatch(_Base):
    """A record found by :meth:`~GraphNavigator.search_model_instances`."""

    instance: ModelInstanceRef
    field: str  # "uid" or the first field (alphabetical) that holds the text


# ---------------------------------------------------------------------------
# Generic / power tools
# ---------------------------------------------------------------------------


class NodeSelector(BaseModel):
    """Identifies a node by ``type`` + a unique ``key``/``value`` pair.

    Example: ``NodeSelector(type="ModelInstance", key="uid", value="abc123")``.
    """

    model_config = ConfigDict(frozen=True)

    type: str
    key: str
    value: Any


class GraphNode(_Base):
    """A type-tagged node returned by the generic power tools.

    ``label`` / ``key`` are the portable identity of the node (the same on Neo4j and SQL):
    the primary label and the business key encoded as text (``graph.identity``). They are
    ``None`` for a node whose labels or key properties are unknown.
    """

    types: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)
    label: str | None = None
    key: str | None = None


class PathResult(_Base):
    """A path between two nodes (``shortest_path``)."""

    length: int
    nodes: list[GraphNode] = Field(default_factory=list)
    relationships: list[dict[str, Any]] = Field(default_factory=list)


class Subgraph(_Base):
    """A bounded neighbourhood of nodes and edges (``subgraph``)."""

    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)


class GraphEdge(_Base):
    """A relationship with both ends named by their portable identity (``expand_node``)."""

    type: str
    source_label: str
    source_key: str
    target_label: str
    target_key: str
    properties: dict[str, Any] = Field(default_factory=dict)


class RelationshipCount(_Base):
    """Relationships of one node of one type and direction towards one neighbour label."""

    type: str
    direction: Literal["out", "in"]
    neighbor_label: str
    count: int


class NodeExpansion(_Base):
    """One page of the direct neighbours of a node and the relationships with them."""

    nodes: list[GraphNode] = Field(default_factory=list)  # neighbours of this page
    edges: list[GraphEdge] = Field(default_factory=list)  # node <-> the neighbours of this page
    total: int = 0  # distinct neighbours that meet the filters (every page)


class NodeMatch(_Base):
    """A node found by :meth:`~GraphNavigator.search_nodes`."""

    node: GraphNode
    field: str  # field where the text was found ("key": exact key; "text": info unit full text)


# ---------------------------------------------------------------------------
# Source-text bridge
# ---------------------------------------------------------------------------


class PageImageRef(_Base):
    """A stored image of a page: a described embedded image (DOCX, PPTX,
    PDF) or a described video frame.

    Identified by ``(raw_file_id, page_index, image_index)``: ``image_index``
    is the ``index`` of the ``<image index="N">`` block of that page's
    markdown. Open its bytes with ``navigation.pages.get_page_image`` (or
    ``nav.get_page_image(ref.image_id)``).

    - ``kind="embedded"``: the original bytes as they came in the document
      (the package blob for DOCX / PPTX; the crop Mistral OCR returned for
      PDF).
    - ``kind="frame"``: the JPEG that was described, already scaled to
      ``image_max_side_px``; ``time_ms`` is its instant in the video.
    """

    image_id: str
    raw_file_id: str
    page_index: int
    image_index: int
    kind: Literal["embedded", "frame"]
    content_type: str
    size_bytes: int
    width: int | None = None
    height: int | None = None
    time_ms: int | None = None
    description: str


class PageText(_Base):
    """One converted source page, verbatim markdown.

    ``start_ms`` / ``end_ms`` are the time range ``[start_ms, end_ms)`` of the
    page in the source medium for audio and video (one page per segment), so
    a caller can play that segment from ``get_document_original``. ``None``
    for documents without a time axis (PDF, DOCX, …) and for pages stored
    before 0.5.0.

    ``transcript`` holds the transcribed sentences of the page with their
    absolute times (audio / video; decision D7). Use
    :meth:`find_in_transcript` to go from a source-text quote to its exact
    second.
    """

    page_id: str
    index: int | None = None
    markdown: str
    raw_file_id: str | None = None
    filename: str | None = None
    folder_path: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    # Transcribed sentences of the page with their absolute times (audio /
    # video). ``None`` for documents without a time axis and for pages stored
    # before this change.
    transcript: list[TranscriptCue] | None = None
    # Stored images of the page, ordered by ``image_index``. ``None`` = not
    # requested (``include_images=False``); ``[]`` = requested, none stored.
    images: list[PageImageRef] | None = None

    def find_in_transcript(self, text: str) -> list[TranscriptCue]:
        """The cues whose text contains *text*, compared without case or
        repeated whitespace. Used to go from a source-text quote to its exact
        second. Returns an empty list when the page has no transcript.
        """
        if self.transcript is None or not text:
            return []
        needle = " ".join(text.split()).lower()
        return [cue for cue in self.transcript if needle in " ".join(cue.text.split()).lower()]


class StructureNodeSourcePages(_Base):
    """The source pages of one structure node inside a
    :class:`StructureNodesSourcePages` (ids only; the pages themselves are in
    the envelope's ``pages``)."""

    structure_node_id: str
    # Found pages, ordered by page index.
    page_ids: list[str] = Field(default_factory=list)
    # ``source_page_ids`` missing from storage or outside the node's tenant.
    not_found_page_ids: list[str] = Field(default_factory=list)


class StructureNodesSourcePages(_Base):
    """Source pages of several structure nodes (see
    ``navigation.pages.get_structure_nodes_source_pages``).

    A page shared by several nodes appears once in ``pages``.
    """

    # In request order; only the nodes that have ``source_page_ids``.
    nodes: list[StructureNodeSourcePages] = Field(default_factory=list)
    # page_id -> page, each page once.
    pages: dict[str, PageText] = Field(default_factory=dict)
    # Ids that do not exist or are outside the scope (not told apart).
    not_found_structure_nodes: list[str] = Field(default_factory=list)
    # In scope, but with empty ``source_page_ids``.
    structure_nodes_without_pages: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class OriginalFile:
    """The original uploaded file behind a document (see
    ``navigation.pages.get_document_original``).

    Not a Pydantic snapshot like the other models: it holds an open,
    single-use stream of the binary. Consume it with ``async for chunk in
    original.stream`` (constant memory) or :meth:`read` (whole file).
    """

    record: RawFileRecord
    stream: AsyncIterator[bytes]

    @property
    def filename(self) -> str:
        return self.record.filename

    @property
    def content_type(self) -> str:
        return self.record.content_type

    async def read(self) -> bytes:
        """Read the whole (remaining) stream into memory."""
        return b"".join([chunk async for chunk in self.stream])


@dataclass(frozen=True)
class PageImageFile:
    """A stored page image with its bytes (see
    ``navigation.pages.get_page_image``).

    Like :class:`OriginalFile`, it holds an open, single-use stream: consume
    it with ``async for chunk in image.stream`` (constant memory) or
    :meth:`read` (whole image).
    """

    record: PageImageRecord
    stream: AsyncIterator[bytes]

    @property
    def image_id(self) -> str:
        return self.record.id

    @property
    def content_type(self) -> str:
        return self.record.content_type

    async def read(self) -> bytes:
        """Read the whole (remaining) stream into memory."""
        return b"".join([chunk async for chunk in self.stream])


# Resolve forward references for the self/cross-referential trees.
DocumentTree.model_rebuild()
StructureTree.model_rebuild()
ModelInstanceTree.model_rebuild()
NodeDescription.model_rebuild()
DocumentModelProfile.model_rebuild()


__all__ = [
    "DocumentRef",
    "DocumentTree",
    "DocumentStats",
    "StructureNodeRef",
    "StructureTree",
    "NodePath",
    "NodeDescription",
    "InfoUnitRef",
    "InfoUnitWithNode",
    "ScoredInfoUnit",
    "ModelDecisionRef",
    "ModelDecisionWithNode",
    "DocumentModelProfile",
    "ProposedFieldRef",
    "ProposedModelRef",
    "AnnotationCoverage",
    "ExtractionResultRef",
    "ExtractionResultWithNode",
    "ModelInstanceRef",
    "ModelInstanceTree",
    "ModelInstanceRelation",
    "LabeledEntityRef",
    "EntityRelation",
    "Triple",
    "CatalogFieldRef",
    "CatalogModelRef",
    "CatalogRelation",
    "CatalogGraph",
    "CatalogPresence",
    "ThemeRef",
    "ModelClassStat",
    "RoleStat",
    "EntityLabelStat",
    "RelTypeStat",
    "GraphSummary",
    "ModelClassSummary",
    "ModelLinkSummary",
    "SourceContribution",
    "SourceSummary",
    "ModelInstanceLink",
    "ExtractionLink",
    "ModelInstanceMatch",
    "NodeSelector",
    "GraphNode",
    "PathResult",
    "Subgraph",
    "PageText",
    "StructureNodeSourcePages",
    "StructureNodesSourcePages",
    "OriginalFile",
    "PageImageRef",
    "PageImageFile",
]
