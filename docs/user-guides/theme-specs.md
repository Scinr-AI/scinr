# Theme Specs

A **theme spec** describes an extraction theme as data (YAML or JSON) instead of Python code. This guide covers the format, the validation rules, the normalization functions a field can apply, and how to use, translate and try a spec.

---

## What a theme spec is

A [custom theme](custom-themes.md) is a Python package: a `catalog.py` plus the Pydantic classes of its `models.py`. A theme spec says the same thing in one document. scinr reads the document, checks it and builds the classes itself with `build_theme_from_spec()`; nothing you write is ever executed.

| Use a theme spec when | Use a Python theme when |
| :--- | :--- |
| The theme comes from a user or a tool that cannot ship code (an editor, an upload, a database row). | You need validators, methods or a `model_config` of your own. |
| You want to validate, diff, version and store the theme as a document. | The theme is code you review and import like any other module. |
| The cleaning rules fit the [normalization functions](#normalization-functions) scinr provides. | You need cleaning rules the functions cannot express. |

Both kinds of theme work side by side. A spec becomes a *user theme* of the theme registry, so `enabled_user_themes` filters it like any other, and the pipeline treats its models exactly like the models of a Python theme. The [translators](#translators) turn a Python theme into a spec and back when its code fits what a spec can say.

---

## Format

A spec has five top-level keys. Every object accepts only the keys listed here; an unknown key is an error.

| Key | Required | Meaning |
| :--- | :--- | :--- |
| `spec_version` | yes | Version of the format. The only supported version is `1`. |
| `theme` | yes | `path` (lowercase letters, digits and `_`; sub-themes use `parent/child`), `description` (what the LLM reads to pick the theme, the `THEME_DESCRIPTION` of a Python theme) and `depends_on` (the paths of the themes whose models this one uses). |
| `enums` | no | Enum name to the list of its values, or to `{doc, values}` to keep the description of the enum (see below). |
| `models` | no | Model name to its definition (see below). |
| `selectable` | no | The models the annotator may choose (the `SELECTABLE_MODELS` of a Python theme). At least one is required. |

An enum is written as a list of values. To give it a description (the docstring of the Python class, which reaches the LLM as the `description` of the enum in the JSON Schema), write `{doc, values}` instead; both forms are accepted when reading. A specification always writes an enum without `doc` as a list, so its `spec_hash` is the same whichever form it was read in:

```yaml
enums:
  SampleKind: [raw_material, intermediate, finished_product]   # no description
  RiskTier:
    doc: |
      Risk of the product: high needs a prior authorization.
    values: [low, medium, high]
```

`enums.<Name>.values.<index>` is the path of a repeated value in the object form (`enums.<Name>.<index>` in the list form). The translators keep the description: `export_theme_spec` and `translate_python_theme` read the docstring of the enum, and `render_theme_python` writes it.

A model has `base` (a [base profile](#base-profiles)) **or** `extends` (another model, of this theme or of a dependency), never both and never neither, except that `extends` may be a list of models (`extends: [A, B]`) and then `base` may accompany it (the profile goes last in the class). It may also have `doc` (the docstring, which the LLM reads to choose the model), `metadata` (values that become `ClassVar`s) and `fields`.

A field has `type`, `default`, `description` (the text the LLM reads to fill the field), `graph` (see [Graph options](#graph-options)) and `post` (see [Normalization functions](#normalization-functions)).

```yaml
spec_version: 1
theme:
  path: lab_reports
  description: "Laboratory reports: samples, the tests run on them and their results"
enums:
  SampleKind: [raw_material, intermediate, finished_product]
models:
  Method:
    base: strict
    doc: "The analytical method used for a test."
    fields:
      name: { type: "str | None", default: null, description: "Name of the method." }
      version: { type: "str | None", default: null, description: "Version of the method." }
  Measurement:
    base: strict
    doc: "A numeric test result with its unit."
    fields:
      kind: { type: 'Literal["numeric"]', default: "numeric", description: "Always numeric." }
      value: { type: float, description: "The measured value." }
      unit: { type: "str | None", default: null, description: "Unit of the value." }
  TextResult:
    base: strict
    doc: "A test result given as a sentence, such as 'complies'."
    fields:
      kind: { type: 'Literal["text"]', default: "text", description: "Always text." }
      text: { type: str, description: "The result as written in the report." }
  Sample:
    base: strict
    doc: |
      One sample received by the laboratory, with the result of its test.
    metadata:
      REPORT_KIND: "laboratory"
    fields:
      code: { type: str, description: "Sample code printed on the report." }
      kind: { type: "SampleKind | None", default: null, description: "Kind of material sampled." }
      tags: { type: "list[str]", default: [], description: "Free labels written next to the sample." }
      method: { type: Method, default: {}, description: "How the sample was tested." }
      result:
        type: { one_of: [Measurement, TextResult], discriminator: kind }
        description: "The outcome of the test."
  AuditedSample:
    extends: Sample
    doc: "A sample whose report names the auditor."
    fields:
      auditor: { type: "str | None", default: null, description: "Person who signed the audit." }
selectable: [Sample, AuditedSample]
```

### Types

The `type` of a field is a short text that scinr parses (it is never evaluated):

| Type | Meaning |
| :--- | :--- |
| `str`, `int`, `float`, `bool` | Plain values. |
| `date`, `datetime` | ISO dates (`2024-05-31`) and timestamps. |
| `Literal["a", "b"]` | One of the listed values: text in single or double quotes, integers, `True` or `False`. |
| `SampleKind` | The name of an enum or of a model of this theme or of a theme in `depends_on`. |
| `list[T]` | A list of `T`, nested as deep as needed (`list[list[int]]`). |
| `T \| None` (or `None \| T`) | `T` or nothing. |
| `{ one_of: [A, B], discriminator: kind }` | A union of models told apart by the `Literal` field `kind`, which every option must have. This is the only way to write a union of models. |

Any other union (`str | int`) is an error. Names follow Python identifier rules: they cannot be keywords, start with `_` or `model_`, or start with `scinr_` (reserved) in a field.

### Defaults

| `default` | Meaning |
| :--- | :--- |
| No `default` key | The field is **required**. |
| `default: null` | The field is optional and starts as `None` (its type must accept `None`). |
| `default: "x"`, `0`, `true` | A literal value. |
| `default: []` | An empty list, copied for every instance. A non-empty list is copied too. |
| `default: {}` on a model type | A new, empty instance of that model (the Python `default_factory=Model`). The model needs no required field. |

---

## Graph options

`graph` is the `json_schema_extra` that scinr interprets when it writes a field to the graph. It accepts six keys and nothing else. The [Graph Relationships](graph-relationships.md) guide explains what each one produces in the graph.

`entity_label` turns the value of the field into a shared `:LabeledEntity` node with that label:

```yaml
carrier:
  type: "str | None"
  default: null
  description: "Name of the carrier."
  graph: { entity_label: Carrier }
```

`instance_key` marks the field whose value identifies the record, so records of different pages meet in one node:

```yaml
order_number:
  type: str
  description: "Purchase order number."
  graph: { entity_label: OrderNumber, instance_key: true }
```

`field_relationships` links the entity of this field to the entity of another field **of the same model** (`to_field` must be a field of the model):

```yaml
origin:
  type: "str | None"
  default: null
  description: "Place of departure."
  graph:
    entity_label: Place
    field_relationships:
      - { to_field: destination, rel_type: SHIPS_TO }
```

`instance_relationships` links the record to a record of another model. `join_via` maps a field of this model to a field of `target_model`:

```yaml
order_number:
  type: str
  description: "Purchase order the shipment fulfils."
  graph:
    entity_label: OrderNumber
    instance_relationships:
      - target_model: PurchaseOrder
        join_via: { order_number: order_number }
        rel_type: FULFILS
```

`target_model` is usually a model of this theme or of a theme in `depends_on`. It may also name a model of another
visible theme that is not in `depends_on`: the relationship is then resolved **by name** when documents are ingested
(warning `graph_reference_by_name`). Use it when the dependency would close a cycle (the other theme already depends on
this one). The target theme is not loaded for that reason: if a job does not select it, the related nodes stay as
empty nodes with only the `join_via` keys. A `join_via` field missing in such a target is only a warning, because the
other theme can change on its own.

`rel_type` must already be in the form scinr uses for relationship types (capital letters and underscores); a value that scinr would rewrite is an error.

`normalization_model` and `normalization_source_fields` ask scinr to fill a structured model from other fields of the record with the LLM. The type of the field must be a model (`Model`, `Model | None` or `list[Model]`):

```yaml
address:
  type: "AddressDetail | None"
  default: null
  description: "Structured address derived from raw_address."
  graph:
    normalization_model: true
    normalization_source_fields: [raw_address]
```

Without `normalization_source_fields` scinr sends every simple field of the model to the LLM. That is valid, but validation warns with `normalization_without_sources`: each distinct record costs its own LLM call and the grouping is worse. List the source fields to avoid both. A name that is not a field of the model is an error.

All six keys together:

```yaml
spec_version: 1
theme:
  path: shipments
  description: "Shipping documents: purchase orders and the shipments that fulfil them"
models:
  PurchaseOrder:
    base: plain
    doc: "A purchase order placed with a supplier."
    fields:
      order_number:
        type: str
        description: "Purchase order number."
        graph: { entity_label: OrderNumber, instance_key: true }
  AddressDetail:
    base: plain
    doc: "An address split into its parts."
    fields:
      street: { type: "str | None", default: null, description: "Street and number." }
      city: { type: "str | None", default: null, description: "City." }
      country: { type: "str | None", default: null, description: "Country." }
  Shipment:
    base: plain
    doc: "One shipment of goods from a place to another."
    fields:
      order_number:
        type: str
        description: "Purchase order the shipment fulfils."
        graph:
          entity_label: OrderNumber
          instance_relationships:
            - target_model: PurchaseOrder
              join_via: { order_number: order_number }
              rel_type: FULFILS
      carrier:
        type: "str | None"
        default: null
        description: "Name of the carrier."
        graph: { entity_label: Carrier }
      origin:
        type: "str | None"
        default: null
        description: "Place of departure."
        graph:
          entity_label: Place
          field_relationships:
            - { to_field: destination, rel_type: SHIPS_TO }
      destination:
        type: "str | None"
        default: null
        description: "Place of arrival."
        graph: { entity_label: Place }
      raw_address:
        type: "str | None"
        default: null
        description: "Delivery address as written."
      address:
        type: "AddressDetail | None"
        default: null
        description: "Structured address derived from raw_address."
        graph:
          normalization_model: true
          normalization_source_fields: [raw_address]
selectable: [Shipment]
```

---

## Normalization functions

A field can clean the value the LLM extracted by naming functions in `post`. The functions come from a fixed catalog inside scinr: a spec chooses them and gives their arguments, and never supplies code. They are deterministic, do no I/O and never call an LLM.

`post` is not the same as `graph.normalization_model`. A normalization model asks the LLM to build a structured record from other fields (more calls, more cost, an interpretation). A `post` chain applies exact rules to one value, at no cost and with the same result every time. Use `post` for formats (codes, dates, numbers, case); use a normalization model when the content must be understood.

The functions run when the model is validated, before Pydantic checks the type (a `BeforeValidator`). They apply to documents and to the [dry run](#dry-run) of documents, and the LLM never sees them: the schema it receives does not change. They do **not** run on the rows of the tabular ingestion: rows are built without validation (`model_construct`), so neither `post` nor the type conversion is applied to them (the [tabular dry run](#dry-run-of-a-tabular-file) shows it with `post_steps_skipped`).

### The catalog

Each function only acts on values of its input kind (`text` is a string, `number` an `int` or `float`); any other value, and `None`, passes through unchanged. Regular expressions use the syntax of Python (the `regex` package).

| Function | Arguments | Receives and returns | Applies to | Example |
| :--- | :--- | :--- | :--- | :--- |
| `trim` | `collapse` (default `true`): also join runs of spaces and line breaks | text to text | any | `{ fn: trim }`: `"  A   B\n"` becomes `"A B"` |
| `case` | `to`: `upper`, `lower` or `title` | text to text | any | `{ fn: case, args: { to: upper } }`: `"abc"` becomes `"ABC"` |
| `replace` | `pattern` (1 to 500 characters), `replacement` (default empty), `regex` (default `true`), `ignore_case` (default `false`) | text to text | any | `pattern: '^([A-Za-z])\.[1l]\.'`, `replacement: '\1.I.'`: `"B.1.a.1"` becomes `"B.I.a.1"` |
| `extract` | `pattern` (1 to 500 characters), `group` (number or name, default `0`), `ignore_case`, `if_no_match`: `keep` (default) or `null` | text to text | any | `pattern: '\d{4}-\d{2}-\d{2}'`: `"Issued 2023-04-15 by QA"` becomes `"2023-04-15"` |
| `map` | `values` (1 to 1000 pairs), `case_sensitive` (default `false`), `default`: `keep` (default) or `null` | text to text | any | `values: { IA: IAIN, IN: IAIN }`: `"ia"` becomes `"IAIN"` |
| `null_if` | `values` (1 to 100 texts), `case_sensitive` (default `false`) | text to text | any | `values: ["N/A", "-"]`: `"n/a"` becomes `None` |
| `number` | `decimal`: `"."` (default) or `","`; `min`, `max`: a number outside the range becomes `None` | text to number | any | `decimal: ","`: `"1.234,5 mg"` becomes `1234.5`; `max: 100`: `"500"` becomes `None` |
| `round` | `digits` (0 to 10, default `0`) | number to number | any | `digits: 1`: `12.34` becomes `12.3` |
| `date` | `formats`: up to 20 `strptime` formats (default: `%Y-%m-%d`, `%d/%m/%Y`, `%d-%m-%Y`, `%d.%m.%Y` and two with a time) | text to date | any | `{ fn: date }`: `"15/04/2023"` becomes `"2023-04-15"` |
| `boolean` | `true_values` and `false_values` (defaults: `true yes y si sí 1` and `false no n 0`) | text to boolean | any | `{ fn: boolean }`: `"Sí"` becomes `true` |
| `split` | `separators` (1 to 10, default `[",", ";"]`), `trim` (default `true`) | text to text | list fields | `{ fn: split }`: `"A; B, C"` becomes `["A", "B", "C"]` |
| `join` | `separator` (default `", "`) | list to text | non-list fields | `separator: "; "`: `["A", "B"]` becomes `"A; B"` |
| `pad` | `length` (1 to 100), `char` (default `"0"`), `side`: `left` (default) or `right` | text to text | any | `length: 5`: `"42"` becomes `"00042"` |
| `clear_if_empty` | `fields` (1 to 10 fields of the same model), `when`: `any` (default) or `all` | the whole record | any | see [Conditional clearing](#conditional-clearing) |
| `enum` | `other_fallback` (default `false`): an unknown text becomes `other` if the enum has it; `unknown_to_none` (default `false`) | text to text | enum fields | `"WITHDRAWN "` becomes `"withdrawn"`; an unknown text such as `"gone"` is left as it is (the type rejects it) |
| `key` | `case`: `lower` (default), `upper` or `keep`; `accents`: `strip` (default) or `keep`; `punctuation`: `space` (default), `remove` or `keep`; `spaces`: `collapse` (default), `underscore` or `remove`; `drop_placeholders` (default `true`) | text to text | any | `"  Café  Bayer-AG "` becomes `"cafe bayer ag"`; `spaces: underscore`: `"cafe_bayer_ag"`; `"N/A"` becomes `None` |
| `slug` | `separator` (default `"-"`) | text to text | any | `"Bayer AG (DE)"` becomes `"bayer-ag-de"` |
| `unique` | none | list to list | list fields | `["a", "b", "a"]` becomes `["a", "b"]` (empty items are dropped too) |
| `first` | none | list to one value | fields that are not lists | `[null, "", "x"]` becomes `"x"` |
| `label_key` | `language_field`: a field of the record that holds the language (only inside `derive`) | text to text | any | `"Asma"` with language `es` becomes `"LBL:es:asma"` (`und` without language) |
| `derive` | `target`, `from` (1 or more fields), `join`, `steps`, `prefix`, `when`: `empty` (default) or `always`, `default` | the record (**model `post`**) | n/a | see [Record steps](#record-steps) |
| `clear_values` | `fields` (a list or `"*"`), `values` (1 or more texts), `ignore_case` (default `true`) | the record (**model `post`**) | n/a | `values: ["N/A", "-"]`: `"n/a"` becomes `None`; in a list, the item is dropped |
| `split_fields` | `fields`, `separators` (default `";|\n"`, one character each) | the record (**model `post`**) | n/a | `"a; b"` becomes `["a", "b"]`; placeholders and empty pieces are dropped |
| `slug_fields` | `fields`, `separator` (default `"-"`) | the record (**model `post`**) | n/a | `"Asthma Care 2024"` becomes `"asthma-care-2024"` |

`number` takes the first number in the text, drops the thousands separators and reads `decimal` as the decimal mark. In an `int` field it returns an `int`, and a value with decimals is a failure. `date` writes ISO text (`YYYY-MM-DD`, or the full timestamp in a `datetime` field).

`derive`, `clear_values`, `split_fields` and `slug_fields` work on the whole record: they are written in the `post` of a **model**, never of a field (and the other functions never in a model: that is the error `post_wrong_level`). `unique` and `first` work on a whole list, so on a list field `unique` closes the group of item functions before it and runs on the list built so far.

### Chains and types

`post` is an ordered list; each step receives the output of the previous one. Validation checks that:

- each step accepts what the previous one returns (`number` expects text, so `round` cannot come before it, and `number` cannot follow `date`);
- the last step returns what the field holds (`number` into a `float`, `date` into a `date` or `str`, and so on);
- `split` is used only on list fields and `join` only on fields that are not lists;
- a field whose type is a model, a union or a list of lists admits no value function at all.

On a list field the chain runs on every element, and a step that returns a list (`split`) is flattened into the list. A single string in a list field is treated as a list of one.

### When a function fails

If any step raises (a text that is not a number, a date that matches no format, a regular expression that takes longer than one second), the **whole chain of that field is discarded** and the value stays as the LLM extracted it. The pipeline never fails because of `post`: it logs a warning that names the model and the field, never the value. Patterns are limited to 500 characters and each call to a regular expression to one second, because a spec is written by a user and runs on every document.

The [dry run](#dry-run) lists what each chain changed or failed on in `post_changes`.

### Idempotence

scinr may validate the same value more than once, so applying a chain twice must give the result of applying it once. Functions without user arguments (`trim`, `case`, `number`, `round`, `date`, `boolean`, `pad`...) are idempotent. `map`, `replace` and `extract` depend on how you configure them: a `map` that sends `a` to `b` and `b` to `c` is **not** idempotent (the second pass turns `b` into `c`), and neither is a `replace` whose result matches its own pattern. Write rules whose output no longer matches their input.

### A complete example

```yaml
spec_version: 1
theme:
  path: batches
  description: "Batch records of a manufacturing site"
models:
  BatchRecord:
    base: plain
    doc: "One batch of a medicinal product with its variation code."
    fields:
      variation_code:
        type: str
        description: "Variation code as written in the document."
        post:
          - fn: replace                  # OCR: B.1.a.1 becomes B.I.a.1
            args: { pattern: '^([A-Za-z])\.[1l]\.', replacement: '\1.I.' }
          - fn: replace                  # B.I.a.1.a becomes B.I.a.1(a)
            args: { pattern: '(\d)\.([a-zA-Z])$', replacement: '\1(\2)' }
      variation_type:
        type: "str | None"
        default: null
        description: "Type of variation."
        post:
          - fn: map
            args: { values: { IA: IAIN, IN: IAIN } }
      batch_size:
        type: "float | None"
        default: null
        description: "Number of units in the batch."
        post:
          - fn: null_if
            args: { values: ["N/A", "-"] }
          - fn: number
            args: { decimal: "," }       # "500.000 comp." becomes 500000
      countries:
        type: "list[str]"
        default: []
        description: "Countries the batch is released in."
        post:
          - fn: split                    # "Spain; France, Italy" becomes three items
      manufactured_on:
        type: "date | None"
        default: null
        description: "Date of manufacture."
        post:
          - fn: date                     # "15/04/2023" becomes 2023-04-15
selectable: [BatchRecord]
```

The two `replace` steps are idempotent: the first no longer matches `B.I.a.1`, the second no longer matches `B.I.a.1(a)`.

In a Python theme, the same rules are written with `post_validator`:

```python
from typing import Annotated

from pydantic import BaseModel, Field

from scinr.newton.spec import post_validator


class BatchRecord(BaseModel):
    """One batch of a medicinal product with its variation code."""

    batch_size: Annotated[
        float | None,
        post_validator(
            [{"fn": "null_if", "args": {"values": ["N/A", "-"]}}, {"fn": "number", "args": {"decimal": ","}}],
            "float | None",
        ),
    ] = Field(default=None, description="Number of units in the batch.")
```

The second argument is the type of the field as it would appear in a spec; scinr uses it to check the chain when the class is defined.

### Record steps

The `post` of a **model** is a list of steps that look at the whole record. They run in order, **before** the fields are validated and before the `post` of any field, so a step sees the input as the LLM or the table gave it (use `trim` or `key` in `steps` when you need it clean). Like the field chains, they are deterministic and run on documents and their dry run, but not on the rows of the tabular ingestion (see above).

```yaml
spec_version: 1
theme:
  path: products
  description: "Products with a key derived from their name"
models:
  Product:
    base: plain
    doc: "A product as printed on a leaflet."
    post:
      - fn: clear_values               # "N/A" and "-" become empty in every field
        args: { fields: "*", values: ["N/A", "-"] }
      - fn: split_fields               # "a; b" becomes ["a", "b"]
        args: { fields: [aliases] }
      - fn: derive                     # the key comes from the name when it is missing
        args: { target: product_key, from: [name], steps: [{ fn: key }] }
      - fn: derive                     # ...and from the first alias when there is no name
        args: { target: product_key, from: [aliases], steps: [{ fn: key }] }
    fields:
      name: { type: "str | None", default: null, description: "Name of the product." }
      product_key: { type: "str | None", default: null, description: "Key of the product." }
      aliases: { type: "list[str]", default: [], description: "Other names." }
selectable: [Product]
```

How `derive` works:

- It takes the first value of `from` that is not empty or a placeholder (`"N/A"`, `"no data"`, `"null"`...). With `join` it needs **all** the sources and joins them (`join: "|"` gives `subject|predicate|object`). Each value goes through `steps` first, so `steps` apply to every source before the join; `label_key` reads the language from `language_field`. `prefix` is added in front of the result.
- With `when: empty` (the default) it writes `target` only when the field is empty, so a key that is already there is never replaced and applying the step twice gives the same result. `when: always` overwrites and is **not** idempotent: use it only on purpose.
- If the result is empty it writes `default` (nothing when `default` is not given).
- Two `derive` for the same target are a fallback chain (the second only runs when the first left the field empty). If either one is `always` it is an error, because one would overwrite the other.

A record step that fails is skipped: the record goes on as it was and the next step runs. It is logged and listed in `post_changes` of the dry run (`fn` names the step), never with the value.

A model that extends another runs the steps of the parent first and then its own. In Python, the same steps are written with `post_record_validator` in a class attribute named `scinr_post_before` (the name is reserved, like `scinr_post_after`):

```python
from pydantic import BaseModel, Field

from scinr.newton.spec import post_record_validator


class Product(BaseModel):
    name: str | None = Field(default=None, description="Name of the product.")
    product_key: str | None = Field(default=None, description="Key of the product.")

    scinr_post_before = post_record_validator(
        [{"fn": "derive", "args": {"target": "product_key", "from": ["name"], "steps": [{"fn": "key"}]}}]
    )
```

`compare_model_behaviour(a, b, samples)` validates the same inputs with two classes (for example a hand-written one and the one built from a spec) and lists every field that comes out different, so you can check that a spec reproduces the validators of a Python class.

### Conditional clearing

`clear_if_empty` is the one function that looks at other fields: the field is left empty when one (`when: any`, the default) or all (`when: all`) of the listed fields of the same record are empty. "Empty" means `null`, a string that is blank, or an empty list or map.

```yaml
spec_version: 1
theme:
  path: expiry
  description: "Lots of product with the data that only makes sense together"
models:
  Lot:
    base: plain
    doc: "One lot of a product."
    fields:
      label:
        type: "str | None"
        default: null
        description: "Text printed on the label."
        post:
          - fn: clear_if_empty
            args: { fields: [expiry_date] }
      batch_number: { type: "str | None", default: null, description: "Batch number." }
      serial_number: { type: "str | None", default: null, description: "Serial number." }
      expiry_date:
        type: "date | None"
        default: null
        description: "Expiry date."
        post:
          - fn: date
          - fn: clear_if_empty
            args: { fields: [batch_number] }
      units:
        type: "list[str]"
        default: []
        description: "Identifiers of the units in the lot."
        post:
          - fn: clear_if_empty
            args: { fields: [batch_number, serial_number], when: all }
selectable: [Lot]
```

Without a batch number, `expiry_date` is cleared even if the LLM filled it. Rules to know:

- It runs **last**, after every field has been validated and its other functions applied, so a `"N/A"` that `null_if` turned into `None` counts as empty. It must be the last step of the field, and a field has at most one.
- Clearing leaves `null`, or `[]` in a list field, so the field must accept `null` or be a list. It can also be used on a field whose type is a model (`Model | None`).
- Rules that depend on each other run in dependency order, whatever the order of the fields in the document: when `batch_number` is empty, `expiry_date` is cleared first and then `label`, which depends on it. A cycle between rules is the error `post_dependency_cycle`.
- In a Python theme, a class that has a field with `clear_if_empty` needs `scinr_post_after = post_model_validator()` in its body (`from scinr.newton.spec import post_model_validator`); a spec adds it for you. Field names that start with `scinr_` are reserved for this.

---

## Base profiles

A **base profile** is a Python base class registered under a name. Models of a spec inherit from it with `base: <name>`; the behaviour that cannot be written as data (a validator that fills a field from `ClassVar` metadata, a `model_config`) stays in the class.

| Profile | Class | What it adds |
| :--- | :--- | :--- |
| `plain` | `pydantic.BaseModel` | Nothing. |
| `strict` | a `BaseModel` with `extra="forbid"`, `validate_assignment=True`, `str_strip_whitespace=True`, `use_enum_values=True` | Rejects unknown keys, trims text and checks assignments. |

Register your own with `register_model_base()`, or let your package declare it as an entry point of the `scinr.newton.model_bases` group so it is found without any call:

```python
from pydantic import BaseModel, ConfigDict

from scinr.newton.spec import list_model_bases, register_model_base


class CtdExtraction(BaseModel):
    """Fills `nta_section` from the NTA_SECTIONS metadata of the model."""

    model_config = ConfigDict(extra="forbid")


register_model_base(
    "ctd_extraction",
    CtdExtraction,
    description="Models of a CTD section.",
    required_metadata={"NTA_SECTIONS": "list[str]"},
)

print([profile.name for profile in list_model_bases()])  # ['ctd_extraction', 'plain', 'strict']
```

```toml
# pyproject.toml of your package
[project.entry-points."scinr.newton.model_bases"]
ctd_extraction = "my_package.base:CtdExtraction"
```

Registering the same name with the same class twice does nothing; with another class it raises `ConfigurationError`. Entry points are loaded the first time profiles are listed or looked up, and one that fails to import is logged and skipped.

`required_metadata` maps a metadata name to a type in the grammar above. A model that uses the profile (or extends a model that does) must give each of them, with a value that fits. A class can also declare it as `__scinr_required_metadata__ = {"NTA_SECTIONS": "list[str]"}`, and the first line of its docstring is the description of the profile.

```yaml
spec_version: 1
theme:
  path: stability
  description: "Stability studies of drug substances and products"
enums:
  StudyType: [long_term, accelerated, intermediate, stress]
models:
  StabilityStudy:
    base: ctd_extraction
    doc: "One stability study conducted for a drug substance or product."
    metadata:
      NTA_SECTIONS: ["3.2.S.7.3", "3.2.P.8.3"]
    fields:
      study_type:
        type: "StudyType | None"
        default: null
        description: "Type of stability study."
selectable: [StabilityStudy]
```

The example above needs the `ctd_extraction` profile to be registered; without it validation reports `unknown_base`. The profile code only runs where it is registered. A service that only validates specs (an editor, say) needs the profile's *name and required metadata*, not its class: pass them to `validate_theme_spec` as `available_bases`.

---

## Dependencies between themes

A theme can use the models and enums of other themes as the type of a field, in `extends`, in `one_of` or as `target_model`. It must list those themes in `theme.depends_on`:

```yaml
spec_version: 1
theme:
  path: parties
  description: "Companies and people that appear in other themes"
models:
  Party:
    base: plain
    doc: "A company or a person."
    fields:
      name: { type: str, description: "Legal name." }
      country: { type: "str | None", default: null, description: "Country of registration." }
selectable: [Party]
```

```yaml
spec_version: 1
theme:
  path: contracts
  description: "Supply contracts and the parties that sign them"
  depends_on: [parties]
models:
  Supplier:
    extends: Party
    doc: "A party that supplies goods."
    fields:
      vat_number: { type: "str | None", default: null, description: "VAT number." }
  Contract:
    base: plain
    doc: "A supply contract."
    fields:
      supplier: { type: "Supplier | None", default: null, description: "The supplier." }
      buyer: { type: "Party | None", default: null, description: "The buyer." }
selectable: [Contract]
```

- Dependency paths are unique and the dependencies cannot form a cycle (a theme cannot depend on itself).
- A dependency must exist and must not be archived. Using a model of a theme that is not in `depends_on` is the error `reference_not_in_depends_on`, except as the `target_model` of a graph relationship (resolved by name, warning `graph_reference_by_name`).
- Model and enum names are unique across **all** the themes available to the user, because scinr resolves models by class name. A model that has the name of another theme's model is the error `model_name_conflict`.
- `configure()` builds the dependencies before the themes that use them (see [Using specs in the pipeline](#using-specs-in-the-pipeline)); give it the spec of every dependency in `user_theme_specs`.

---

## Support themes

Models that several themes share (an `Organization`, a `Place`, a base record) do not belong to any theme the user can pick. Put them in a **support theme**: a spec with `theme.role: support`.

```yaml
spec_version: 1
theme:
  path: onto/core
  description: "Concepts shared by the clinical themes."
  role: support
models:
  Organization:
    base: plain
    doc: "An organization."
    fields:
      name:
        type: "str | None"
        default: null
        description: "Name."
        graph: { entity_label: Organization }
```

- A support theme has **no** `selectable` list (listing models is the error `support_has_selectable`). It does not get `selectable_empty`, `unreachable_model` or `no_entity_label`, because its models are used by the themes that depend on it.
- It is built and kept **for resolution only**: its classes are found by name (`get_resolution_classes`, `theme_for_class`), but it is not in `get_theme_list_for_prompt` or `get_all_theme_paths`, and it cannot be enabled. If it appears in `enabled_user_themes` it is ignored with a warning in the log.
- A theme loads it with `depends_on`, like any other dependency. Pass its spec to `configure(user_theme_specs=...)` together with the themes that use it.
- `dry_run_extraction` rejects a support theme: test a theme that uses it.
- The role is written to the document only when it is `support`, so the `spec_hash` of a spec without it does not change.

## Selecting models of a dependency

`selectable` can list models defined in a theme of `depends_on` (a *re-exported* model). The built theme offers the very same class as the dependency, not a copy.

```yaml
spec_version: 1
theme:
  path: onto/care
  description: "Clinical care."
  depends_on: [onto/core]
models:
  Visit:
    base: plain
    doc: "A visit."
    fields:
      site:
        type: "Organization | None"
        default: null
        description: "Where."
selectable: [Visit, Organization]
```

A name that belongs to a theme that is not in `depends_on` is the error `reference_not_in_depends_on`; a name that exists nowhere is `unknown_selectable`.

## Theme bundles

A **bundle** holds several theme specs in one document so they are validated and created together. Each item of `themes` is a whole `ThemeSpec`, identical to the same theme in its own file (so it has the same `spec_hash`). The order of the list does not matter: themes are validated dependencies first, so they can see each other.

```yaml
bundle_version: 1
description: "Clinical care and its shared concepts"
themes:
  - spec_version: 1
    theme:
      path: onto/core
      description: "Concepts shared by the clinical themes."
      role: support
    models:
      Organization:
        base: plain
        doc: "An organization."
        fields:
          name:
            type: "str | None"
            default: null
            description: "Name."
            graph: { entity_label: Organization }
  - spec_version: 1
    theme:
      path: onto/care
      description: "Clinical care."
      depends_on: [onto/core]
    models:
      Visit:
        base: plain
        doc: "A visit."
        fields:
          site:
            type: "Organization | None"
            default: null
            description: "Where."
    selectable: [Visit, Organization]
```

```python
from scinr.newton.spec import load_theme_bundle, validate_theme_bundle

bundle = load_theme_bundle(open("bundle.yaml").read())
result = validate_theme_bundle(bundle)
print(result.order)           # theme paths, dependencies first
print(result.has_errors())    # True if the bundle or any theme has an error
print(result.issues)          # {theme path: [SpecIssue, ...]}
```

`validate_theme_bundle` adds the bundle codes `unknown_bundle_version`, `bundle_duplicate_path`, `bundle_path_taken` and `bundle_dependency_cycle` (a cycle of `depends_on`, written as `a -> b -> a`). A theme that depends on a theme that failed is not validated on its own. `dump_theme_bundle` and `theme_bundle_json_schema` write a bundle and its JSON Schema; `BundleLimits` bounds the number of themes.

---

## Validation

`validate_theme_spec()` checks a spec without running anything and returns a list of `SpecIssue` objects. Each one has a stable `code`, a `severity` (`"error"` or `"warning"`), a `message` and the `path` inside the document of what it points to (`models.Shipment.fields.carrier.type`), so an editor can mark the spot. Errors stop a spec from being built; warnings do not.

```python
from scinr.newton.spec import has_errors, validate_theme_spec

issues = validate_theme_spec(open("shipments.yaml").read())
for issue in issues:
    print(issue.severity, issue.code, issue.path, issue.message)
if has_errors(issues):
    raise SystemExit(1)
```

The first argument is a `ThemeSpec`, a mapping or YAML or JSON text. A document that does not even fit the format gives `structure` errors and nothing else. Three keyword arguments describe the world outside the spec:

- `available_themes`: the other themes the user can see, as `AvailableTheme(path, models, enums, depends_on, archived)`. `available_themes_from_classes(path, classes)` builds one from loaded classes. Leave it out and there are none.
- `available_bases`: the base profiles, as `ModelBaseInfo`. Leave it out to use the ones registered in this process.
- `limits`: a `SpecLimits`. The defaults are `max_bytes=1_000_000`, `max_models=500`, `max_fields_per_model=200` and `max_depth=10` (levels of nested model types from each selectable model).

### Errors

| Code | When |
| :--- | :--- |
| `structure` | The document does not fit the format (missing key, wrong type, unknown key). |
| `unknown_spec_version` | `spec_version` is not supported. |
| `invalid_theme_path` | `theme.path` is not lowercase letters, digits and `_`, with `/` between sub-theme levels. |
| `invalid_identifier` | A name of an enum, model, field or metadata that is not an identifier, is a Python keyword or a type of the grammar, or a field name that starts with `_`, `model_` or `scinr_`. |
| `duplicate_name` | An enum and a model with the same name, a repeated enum value, or a metadata name equal to a field. |
| `model_name_conflict` | A model or enum named like one of another available theme. |
| `invalid_type` | A `type` that does not follow the grammar (the message gives the position). |
| `unknown_type_reference` | A type names something that is not an enum or model of this theme or its dependencies. |
| `reference_not_in_depends_on` | A type, `extends`, `one_of` or `selectable` uses a model of a theme that is not in `depends_on`. |
| `invalid_discriminator` | In a `one_of`: an option that does not exist, a discriminator that is not a field of every option, or one that is not a `Literal`. |
| `base_and_extends` | A model with both `base` and `extends` (unless `extends` is a list), with neither, or with an empty list. |
| `invalid_mro` | The parents in `extends` cannot be put in a consistent order (as Python's C3 rule). |
| `unknown_base` | `base` is not a registered profile. |
| `missing_metadata` | The profile requires metadata (also through `extends`) that the model does not give. |
| `invalid_metadata` | A required metadata whose value does not fit its type. |
| `unknown_extends` / `extends_cycle` | `extends` names a model that does not exist / the inheritance is circular. |
| `graph_unknown_field` | `to_field` is not a field of the model, or `join_via` names a field that does not exist in the source or the target model. In a relationship resolved by name, a missing target field is a warning. |
| `invalid_rel_type` | A `rel_type` that scinr would change when normalizing it. It is a **warning** (the message gives the value Newton will write, e.g. `Q&A_X` becomes `Q_A_X`); it is an error only when the value has no letters or digits. |
| `normalization_target_not_model` | `normalization_model` on a field whose type is not a model. |
| `unknown_normalization_source` | A `normalization_source_fields` name that is not a field of the model, or is the field itself. |
| `unknown_dependency` / `archived_dependency` | A theme in `depends_on` that does not exist / is archived. |
| `dependency_cycle` | The theme depends on itself, directly or not. |
| `post_wrong_level` | A function in the wrong `post`: a record function (`derive`, `clear_values`, `split_fields`, `slug_fields`) on a field, or a field function in the `post` of a model. |
| `post_unsupported_field` | A value function on a field whose type does not admit it (a model, a union, `list[list[...]]`, a mixed `Literal`). |
| `unknown_post_function` | A `fn` that is not in the catalog. |
| `invalid_post_args` | Arguments that do not fit the function (an extra key, a wrong type or range, a regular expression that does not compile), more than 10 steps, a misplaced `clear_if_empty`, `enum` on a field that is not an enum, or a record step that names a field the model does not have or derives the same field twice with `when: always`. |
| `post_type_mismatch` | A step that does not follow the previous one, a result that does not fit the field, `split` outside a list or `join` in one, or `clear_if_empty` on a field that takes neither `null` nor a list. |
| `post_dependency_cycle` | The `clear_if_empty` rules of a model depend on each other in a circle. |
| `selectable_empty` / `unknown_selectable` | `selectable` is empty / names a model that does not exist. |
| `limits_exceeded` | The document is larger than `max_bytes`, has more than `max_models` models, a model has more than `max_fields_per_model` fields, or the nesting is deeper than `max_depth`. |

### Warnings

| Code | When |
| :--- | :--- |
| `unknown_target_model` | `target_model` is not a model of any available theme. scinr creates an empty node as a forward reference; it fills in if that model is ever extracted. |
| `graph_reference_by_name` | `target_model` is a model of a visible theme that is not in `depends_on`: the relationship is resolved by name at ingestion. |
| `missing_description` | A model without `doc` or a field without `description`: the LLM has less to go on. |
| `unreachable_model` | A model that no selectable model reaches through its types, `one_of` or `extends`. |
| `no_entity_label` | No field of the theme has `entity_label`: it will create no entities in the graph. |
| `normalization_without_sources` | `normalization_model` without `normalization_source_fields`. |

---

## Using specs in the pipeline

Give the specs to `configure()`; scinr builds their classes, registers them as user themes and from then on everything works as with Python themes:

```python
from scinr.newton import configure, load_theme_spec

stability = load_theme_spec(open("stability.yaml").read())

configure(
    # ...your usual settings (llm, graph, storage)...
    user_theme_specs=[stability],
    spec_namespace="org_acme",
    spec_tenant_id="acme",
    user_theme_versions={"stability": 3},
    enabled_user_themes=["stability"],
)
```

| Parameter | Meaning |
| :--- | :--- |
| `user_theme_specs` | `ThemeSpec` objects or dicts. They are validated and built when the theme registry is first used (the first pipeline, annotation or `dry_run_extraction` call after `configure()`); a spec with errors raises `SpecValidationError` there (its `issues` list the problems). |
| `spec_namespace` | Keeps the classes of one tenant apart from another's in the same process (letters, digits, `_` and `.`; for example `org_<id>`). Required with `user_theme_specs`. Identical specs built again under the same namespace come from a cache. |
| `spec_tenant_id` | The tenant that owns the catalog of these themes in the graph (see [Catalog per tenant](#catalog-per-tenant)). Required with `user_theme_specs`; `__global__` and `__public__` are reserved. |
| `user_theme_versions` | The version of each spec theme (path to an integer, 1 or more). Recorded in the catalog and in every extraction result; a theme is never overwritten by a lower version. Only for paths of `user_theme_specs`. |
| `enabled_user_themes` | Which user themes are offered to the annotator: a list of full theme paths, `None` for all of them, or `[]` for none. |

A spec theme that is in `user_theme_specs` but not in `enabled_user_themes` is still loaded when another enabled theme depends on it: its models exist so the dependent theme can resolve them, but it is not offered to the annotator. A spec whose path equals the path of a built-in theme or of a Python user theme is a configuration error. `configure()` resets the theme registry on each call, but not the cache of built classes.

`build_theme_from_spec(spec, namespace=..., dependencies=...)` builds a theme on its own and returns the `ThemeNode`; `configure()` does it for you, dependencies first.

---

## Translators

`export_theme_spec(node)` turns a Python theme that is already loaded into a `ThemeSpec`. It imports the code, so use it only on code you trust, for example to migrate your own themes or to copy a built-in theme as a starting point:

```python
from scinr.newton.spec import dump_theme_spec, export_theme_spec
from scinr.newton.utils.theme_registry import get_theme_registry

node = get_theme_registry().find_best_theme("my_theme")
print(dump_theme_spec(export_theme_spec(node)))
```

It raises `SpecError` when the theme uses something a spec cannot say (a method, a validator, an unregistered base class, `Any`). Classes of other themes are referenced by name and those themes are added to `depends_on`. A theme that groups sub-themes (its selectable models are defined in the packages of its sub-themes, like `eu_module1`) is exported as one specification that declares all those classes itself, without `depends_on` on its sub-themes; the sub-theme `a/b` may reuse the names of `a` (a name used by a sibling theme is still a `model_name_conflict`). The classes defined in the same files as the theme models are exported too, even if no selectable model reaches them (they only get the `unreachable_model` warning).

`translate_python_theme(files)` and `translate_python_zip(data)` read the **source** of a Python theme, **without running it** (they only parse the syntax tree), so they are safe on uploads. The result is a `TranslationResult` with a draft `spec` and the `issues` found; a model or field with problems is left out and the rest is translated. Run `validate_theme_spec` on the draft afterwards.

```python
from scinr.newton.spec import translate_python_theme

result = translate_python_theme(
    {"catalog.py": open("catalog.py").read(), "models.py": open("models.py").read()}
)
for issue in result.issues:
    print(issue.code, issue.path, issue.message)   # the path is "file:line"
```

What is accepted: a `catalog.py` at the root with `THEME_DESCRIPTION` and `SELECTABLE_MODELS`; enums; classes whose base is `BaseModel`, a registered base profile, another class of the theme or a model of another theme; annotations with `Literal`, `X | None`, `list[...]`, `Annotated[..., Field(discriminator=...)]`; `Field(...)` with literal `description`, `default` (a JSON value or a member of an enum of the theme; `...` means required), `default_factory` (`list`, `dict` or a model), and `json_schema_extra`; `ClassVar` with literal values; `Annotated[T, post_validator([...], "T")]`; and imports between the theme's own files. A registered base profile that is defined in the theme files (for example a base class with validators) is not translated: models extend it as a base profile, and the imports only it needs are not checked. Anything else is reported:

| Code | Meaning |
| :--- | :--- |
| `missing_catalog` | The theme has no `catalog.py` at its root. |
| `nested_theme_not_supported` | A `catalog.py` in a subfolder; upload each sub-theme on its own. |
| `syntax_error` | The file is not valid Python. |
| `unsupported_statement` | A statement that is not an import, class, docstring or `catalog.py` assignment (or, in a class, not a field, `ClassVar` or docstring). |
| `forbidden_import` | An import that is not on the allowed list (`pydantic`, `typing`, `enum`, `datetime`, `scinr.newton.spec`, files of the theme, registered profiles). |
| `unknown_base_class` | A base class that is not `BaseModel`, a registered profile or a class of the theme. |
| `unsupported_model_config` | `model_config`; use a base profile instead. |
| `methods_not_supported` | A method, a validator or a class decorator. |
| `unsupported_default_factory` | A `default_factory` other than `list`, `dict` or a model class. |
| `unsupported_field_argument` | A `Field` argument a spec cannot express. |
| `unsupported_annotation` | A type a spec cannot express (`Any`, `dict`, a union without `None`). |
| `non_literal_value` | A value that is not a literal (a call, a name, an expression). |
| `invalid_post` / `invalid_graph` | A `post_validator` or `json_schema_extra` that is not in the form a spec accepts. |
| `duplicate_class` | The same class defined twice. |
| `unknown_name` | `SELECTABLE_MODELS` lists a name that is not a class of the theme. |
| `invalid_specification` | The translated draft does not fit the spec format. |
| `unsafe_path` / `invalid_zip` / `invalid_encoding` / `limits_exceeded` | Zip problems: a path outside the theme, a file that is not a zip, a file that is not UTF-8, or too large once unpacked. |
| `ignored_file` (warning) | A file that is not `.py`. |
| `missing_theme_description` / `missing_selectable_models` (warnings) | `catalog.py` lacks one of them. |

`render_theme_python(spec)` goes the other way: it returns `catalog.py` and `models.py` as text, for editing a spec in an IDE. With several dependencies, pass `dependencies={theme_path: {names}}` so it knows which theme each name comes from. Comments and formatting do not survive a round trip; docstrings and descriptions do.

`compare_model_classes(a, b)` returns a list of differences between two classes (JSON Schema, the `json_schema_extra` of each field, `ClassVar`s, docstring, base profile and validators); an empty list means they are equivalent. Use it to prove that a spec built from a Python theme behaves like the original:

```python
from scinr.newton.spec import build_theme_from_spec, compare_model_classes, export_theme_spec

built = build_theme_from_spec(export_theme_spec(node), namespace="check")
by_name = {cls.__name__: cls for cls in built.all_models}
for original in node.all_models:
    assert compare_model_classes(original, by_name[original.__name__]) == []
```

---

## Translating a package of themes

`translate_python_bundle_zip(data, profiles=...)` (and `translate_python_bundle(files, ...)` for files in memory) reads a whole Python package that contains many themes and returns a `BundleTranslationResult`: a `ThemeBundle` plus the issues of each theme. Like the single-theme translators it only parses the syntax tree: **nothing is imported or run**.

```python
from scinr.newton.spec import dump_theme_bundle, translate_python_bundle_zip, validate_theme_bundle

PROFILES = {"ontology.base:ExtractionModel": "ontology_extraction"}   # "<module>:<Class>" -> profile name
result = translate_python_bundle_zip(open("ontology.zip", "rb").read(), profiles=PROFILES)
print(result.has_errors(), [(t.path, t.role) for t in result.themes])
validation = validate_theme_bundle(result.bundle)
print(dump_theme_bundle(result.bundle))
```

- **Units.** Every folder with a `catalog.py` is a *theme* (the deepest catalog owns each file). The files that no catalog owns are *shared modules*: each folder of them becomes a **support theme**.
- **Paths.** A theme path is `"<prefix>/<folder relative to the package root>"`. The prefix is the root folder of the zip, or the `path_prefix` argument (without a root folder and without `path_prefix`, `bundle_prefix_required`). A shared folder that is the parent of a theme, or the root, gets the path `"<folder>/shared"`. `package` is the dotted name of the root, used to match `profiles`.
- **Names are global.** Imports between units are resolved by class name, so a class name defined twice in the package is the error `duplicate_class`. Each import of a class of another unit becomes an entry in `depends_on`, and a model of another unit listed in `SELECTABLE_MODELS` becomes a re-exported selectable.
- **Profiles.** Base classes with code (validators, `model_post_init`) cannot be translated. Register them as base profiles in the service and pass `profiles` (qualified name to profile name) so models can extend them with `base:`. A base with code that is not a registered profile gives the warning `base_class_with_code`.
- **Cycles.** A shared module that only re-exports its sub-themes is dropped (`aggregator_module_dropped`); the selectables a parent lists from its own sub-theme are dropped too (`descendant_selectable_dropped`), also when its `SELECTABLE_MODELS` joins the lists imported from the catalogs of its sub-themes (`_A + _B`, `[*_A]`). A parent left with no selectable model for that reason becomes a support theme with its own models (`theme_demoted_to_support`). A cycle made only of shared modules is merged into one support theme. Any other cycle is `bundle_dependency_cycle`.
- **Archive limits.** `ArchiveLimits` is applied **before** any content is read: unpacked size (25 MB), number of files (2000), compression ratio per file (100), path length (255) and number of themes (200). Absolute paths, `..`, backslashes, symbolic links, encrypted files and nested zips are refused or ignored.

## Lenient translation

`translate_python_theme`, `translate_python_zip` and the bundle translators accept `mode="lenient"` (the default of the bundle translators; the single-theme functions keep `mode="strict"`). Lenient mode keeps a model that has code and reports what it could not express as a **warning**; a model that cannot be translated at all is still an error.

| Code | What is lost |
| :--- | :--- |
| `code_dropped` | Methods, validators, class decorators and other statements of a class: the model keeps the fields only. |
| `model_config_dropped` | `model_config` (including its `json_schema_extra`, such as ontology IRIs): the model keeps the configuration of its base profile. |
| `module_code_dropped` | Functions, statements and imports of a module that only that code used. |
| `field_template_approximated` | A field helper with statements besides its assignments and its `return Field(...)`: they are ignored when it is expanded. |
| `field_value_approximated` | A call that is not a `Field` and is not a helper that returns one: only the type and the description are kept. |
| `graph_key_dropped` | `json_schema_extra` keys the format has no place for. |
| `metadata_dropped` | A `ClassVar` whose value is not a literal. |
| `base_class_with_code` | A base class with code that is not a registered profile. |

A helper such as `def _text(description, extra=None): return Field(default=None, description=description, json_schema_extra=extra)` is expanded where it is called, so `_text("...")` and `_text("...", {...})` give a normal field.

---

## Dry run

`dry_run_extraction()` tries a theme on a few pages **without writing anything**: no graph, no storage. It picks a model for each page (or uses the one you force) and extracts with the configured LLM, as the pipeline would. It works on the theme registry that `configure()` built, so configure the spec (and its dependencies) first.

```python
import asyncio
from pathlib import Path

from scinr.newton import configure, convert_file_to_pages, dry_run_extraction, load_theme_spec

stability = load_theme_spec(open("stability.yaml").read())


async def main() -> None:
    configure(
        # ...your usual settings (llm, graph)...
        user_theme_specs=[stability],
        spec_namespace="org_acme",
        spec_tenant_id="acme",
    )
    pages = await convert_file_to_pages(Path("study.pdf"), max_pages=3)
    result = await dry_run_extraction("stability", pages=pages)
    print(result.input_tokens, result.output_tokens, result.duration_ms)
    for page in result.pages:
        print(page.page_index, page.chosen_model, page.error)
        print(page.extraction)
        for change in page.post_changes:
            print(change.field, change.before, "->", change.after, change.error)


asyncio.run(main())
```

- `pages` are 1 to 10 page texts (`max_pages` changes the limit) or converted pages. `model` forces a model of the theme and skips the annotation; `user_context` adds free text for the annotator.
- Each `DryRunPageResult` has the model chosen (with `confidence`, `rationale` and `complementary_models` when it was annotated), the `extraction` as JSON, and an `error` when that page failed; a page that fails does not stop the others.
- `post_changes` lists every value a [normalization function](#normalization-functions) changed (`model`, `field`, `before`, `after`) and the chains that failed (`error`), so you can check that your rules do what you expect.
- `input_tokens` and `output_tokens` add up the LLM usage of the run, or are `None` when none was recorded.
- `convert_file_to_pages(path)` converts a file with the pipeline's converters and returns its first pages, without storing the file or the pages. It raises `ConversionError` when the converter fails and `UnsupportedFormatError` for an unknown extension.
- An unknown theme, a page count out of range or a `model` outside the theme raise `ConfigurationError`.

### Dry run of a tabular file

`dry_run_tabular()` does the same for a CSV or XLSX file: it runs the [tabular pipeline](tabular-pipeline.md) on the first rows of some sheets, with the theme fixed, and writes nothing.

```python
from scinr.newton import dry_run_tabular

result = await dry_run_tabular("sales", Path("ventas.xlsx"), sheet_from=1, sheet_to=3, rows_per_sheet=20)
for sheet in result.sheets:
    print(sheet.sheet_index + 1, sheet.sheet_name, sheet.total_rows, sheet.chosen_model, sheet.error)
    for column in sheet.columns:
        print(column.column, [(t.field, t.status) for t in column.targets])
    for row in sheet.rows:
        print(row.row_index, row.extraction, [n.result for n in row.normalizations])
```

- Sheets are numbered from 1 in file order **among the non-empty sheets** (a sheet with only a header counts), the numbering of the pipeline's `table_<n>`. `sheet_to=None` takes the remaining sheets; `sheet_count` is the number of non-empty sheets. A CSV is one sheet. A range past the last sheet gives `sheets == []`.
- Per sheet, as the pipeline does: the headers, `total_rows` and the 5 preview rows the LLM sees (`preview_row_indices`, spread over the whole sheet, which is therefore read entirely); the model decision (`chosen_model`, `confidence`, `rationale`, `complementary_models`, `supplementary_fields`) with `decide_model`, or the forced `model` (no decision); the column `mapping` of `map_columns`, as the LLM returned it. `classify_theme` is not called.
- `columns` says what the rows really take from the mapping: each entry is `used`, `low_confidence` (the pipeline ignores `confidence == "low"`), `extra` (`__extra__`), `unknown_field` or `unknown_model`. `fields_without_column` lists the fields no used entry fills (normalization fields left out).
- `rows` are the first `rows_per_sheet` data rows: the cells (`values`, cut to 500 characters), the instance the pipeline would write (`extraction`) and, for `normalization_model` fields, the `normalizations` (source values and the LLM's result, `null` when it returned none), over those rows only. In memory, `row.instance` is the composite itself (left out of `model_dump()`).
- Like the pipeline, rows are built with `model_construct`: no `post` functions and no type conversion (an `int` field keeps the text). `post_steps_skipped` is `True` when the sheet's models declare `post`, so you know they are not applied. `warnings` may hold `replacement_characters` (a cell already contains the `U+FFFD` replacement character: the file was damaged before it got here; the reader itself never substitutes bytes: a CSV that is not valid in its encoding is an error) and `duplicate_headers` (renamed `name_2`, ...).
- A sheet with a header and no data rows gets `error == "no_data_rows"` without calling the LLM; a sheet whose decision or mapping fails keeps its `error` and the others go on. A sheet without a matching model keeps `chosen_model: None` and its rows' `values`, with `extraction: None` (the pipeline writes them raw).
- `delimiter`, `header_row` and `header_rows` (the `tabular_delimiter`, `tabular_header_row` and `tabular_header_rows` of the ingest) are accepted by `dry_run_tabular()` and read the file the same way; without them the delimiter and the header are detected ([Tabular pipeline §5](tabular-pipeline.md#5-file-reading-and-header-normalization)).
- Limits: at most 10 sheets, 1 to 50 rows per sheet (20 by default) and 200 rows in total, counting 10 sheets when `sheet_to` is `None` (`max_sheets`, `max_rows_per_sheet` and `max_total_rows` change them). A limit not met, an unknown theme or a `model` outside the theme raise `ConfigurationError` before the file is read.
- A file that cannot be read (binary content in a `.csv`, a broken `.xlsx`, an Excel 97-2003 `.xls`, which the pipeline does not read either) raises `TabularFileError`; its message names the file, never its content.

---

## Catalog per tenant

scinr writes the catalog of the models (`:CatalogModel`, `:ModelField`, `:EntityLabel` and `:Theme` nodes) to the graph. Specs bring tenants and versions into it:

- Every catalog node carries a `tenant_id`. Built-in and Python themes are global and use the sentinel `"__global__"`; the nodes of spec themes carry the `spec_tenant_id` given to `configure()`. A tenant may have a model with the name of a global one, and in a read scoped to that tenant its model hides the global one.
- The nodes of a spec theme also record `theme_path`, `theme_version` (from `user_theme_versions`), `spec_hash` (the hash of the document) and `active`.
- What disappears in a new version is not deleted, because results refer to it: the node is marked `active = false`. The catalog reads (`list_catalog_models`, `get_catalog_graph`, `list_themes`) hide inactive nodes unless you pass `include_inactive=True`.
- Every `ExtractionResult` of a spec model keeps the `theme_path`, `theme_version` and `spec_hash` it was produced with. Models of built-in and Python themes carry no trace.
- On PostgreSQL the catalog tables have row-level security, so a tenant sees the global catalog and its own and no one else's. The SQL migrations that add this (`0003` for PostgreSQL, `0002` for SQLite) must be applied before running this version; see [SQL Graph Backends](sql-graph.md).

Data written before this version has no `tenant_id` and is read as global.
