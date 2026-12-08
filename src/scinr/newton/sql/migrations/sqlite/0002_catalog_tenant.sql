-- Catalog with tenant (SQLite): every existing row is global; keys are [tenant_id, ...key fields].
-- Tables are rebuilt because the primary key changes.
-- statement
DROP VIEW all_edges
-- statement
CREATE TABLE catalog_models_new (
    _key TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    props TEXT NOT NULL DEFAULT '{}',
    UNIQUE (tenant_id, name)
)
-- statement
INSERT INTO catalog_models_new (_key, tenant_id, name, props)
    SELECT '["__global__",' || json_quote(name) || ']', '__global__', name, props FROM catalog_models
-- statement
DROP TABLE catalog_models
-- statement
ALTER TABLE catalog_models_new RENAME TO catalog_models
-- statement
CREATE TABLE entity_labels_new (
    _key TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    label TEXT NOT NULL,
    props TEXT NOT NULL DEFAULT '{}',
    UNIQUE (tenant_id, label)
)
-- statement
INSERT INTO entity_labels_new (_key, tenant_id, label, props)
    SELECT '["__global__",' || json_quote(label) || ']', '__global__', label, props FROM entity_labels
-- statement
DROP TABLE entity_labels
-- statement
ALTER TABLE entity_labels_new RENAME TO entity_labels
-- statement
CREATE TABLE themes_new (
    _key TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    path TEXT NOT NULL,
    props TEXT NOT NULL DEFAULT '{}',
    UNIQUE (tenant_id, path)
)
-- statement
INSERT INTO themes_new (_key, tenant_id, path, props)
    SELECT '["__global__",' || json_quote(path) || ']', '__global__', path, props FROM themes
-- statement
DROP TABLE themes
-- statement
ALTER TABLE themes_new RENAME TO themes
-- statement
CREATE TABLE model_fields_new (
    _key TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    model TEXT NOT NULL,
    props TEXT NOT NULL DEFAULT '{}',
    UNIQUE (tenant_id, model, name)
)
-- statement
INSERT INTO model_fields_new (_key, tenant_id, name, model, props)
    SELECT '["__global__",' || json_quote(name) || ',' || json_quote(model) || ']', '__global__', name, model, props FROM model_fields
-- statement
DROP TABLE model_fields
-- statement
ALTER TABLE model_fields_new RENAME TO model_fields
-- statement
CREATE TABLE catalog_edges_new (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    type TEXT NOT NULL,
    src_label TEXT NOT NULL,
    src_key TEXT NOT NULL,
    dst_label TEXT NOT NULL,
    dst_key TEXT NOT NULL,
    _ident TEXT NOT NULL DEFAULT '',
    props TEXT NOT NULL DEFAULT '{}',
    UNIQUE (src_label, src_key, type, dst_label, dst_key, _ident)
)
-- statement
INSERT INTO catalog_edges_new (id, tenant_id, type, src_label, src_key, dst_label, dst_key, _ident, props)
    SELECT id, '__global__', type, src_label,
           CASE WHEN src_label = 'ModelField' THEN '["__global__",' || substr(src_key, 2) ELSE '["__global__",' || json_quote(src_key) || ']' END,
           dst_label,
           CASE WHEN dst_label = 'ModelField' THEN '["__global__",' || substr(dst_key, 2) ELSE '["__global__",' || json_quote(dst_key) || ']' END,
           _ident, props FROM catalog_edges
-- statement
DROP TABLE catalog_edges
-- statement
ALTER TABLE catalog_edges_new RENAME TO catalog_edges
-- statement
CREATE INDEX catalog_edges_dst ON catalog_edges (dst_label, dst_key, type)
-- statement
UPDATE edges SET dst_key = CASE WHEN dst_label = 'ModelField' THEN '["__global__",' || substr(dst_key, 2) ELSE '["__global__",' || json_quote(dst_key) || ']' END
 WHERE dst_label IN ('CatalogModel','ModelField','EntityLabel','Theme')
-- statement
CREATE TRIGGER catalog_models_tenant_immutable BEFORE UPDATE OF tenant_id ON catalog_models
FOR EACH ROW WHEN NEW.tenant_id IS NOT OLD.tenant_id
BEGIN
    SELECT RAISE(ABORT, 'the tenant_id of a catalog row cannot change');
END
-- statement
CREATE TRIGGER model_fields_tenant_immutable BEFORE UPDATE OF tenant_id ON model_fields
FOR EACH ROW WHEN NEW.tenant_id IS NOT OLD.tenant_id
BEGIN
    SELECT RAISE(ABORT, 'the tenant_id of a catalog row cannot change');
END
-- statement
CREATE TRIGGER entity_labels_tenant_immutable BEFORE UPDATE OF tenant_id ON entity_labels
FOR EACH ROW WHEN NEW.tenant_id IS NOT OLD.tenant_id
BEGIN
    SELECT RAISE(ABORT, 'the tenant_id of a catalog row cannot change');
END
-- statement
CREATE TRIGGER themes_tenant_immutable BEFORE UPDATE OF tenant_id ON themes
FOR EACH ROW WHEN NEW.tenant_id IS NOT OLD.tenant_id
BEGIN
    SELECT RAISE(ABORT, 'the tenant_id of a catalog row cannot change');
END
-- statement
CREATE TRIGGER catalog_edges_tenant_immutable BEFORE UPDATE OF tenant_id ON catalog_edges
FOR EACH ROW WHEN NEW.tenant_id IS NOT OLD.tenant_id
BEGIN
    SELECT RAISE(ABORT, 'the tenant_id of a catalog row cannot change');
END
-- statement
CREATE VIEW all_edges AS
    SELECT tenant_id, type, src_label, src_key, dst_label, dst_key, props FROM edges
    UNION ALL
    SELECT tenant_id, type, src_label, src_key, dst_label, dst_key, props FROM catalog_edges
