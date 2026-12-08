-- Catalog with tenant: every existing row is global; the keys are (tenant_id, ...) (see the design note of phase 6).
-- The key of a catalog node is the JSON array [tenant_id, ...key fields] (graph/identity.py encode_key).
-- statement
ALTER TABLE {schema}.catalog_models ADD COLUMN tenant_id TEXT NOT NULL DEFAULT '__global__'
-- statement
ALTER TABLE {schema}.catalog_models ADD COLUMN _key TEXT
-- statement
UPDATE {schema}.catalog_models SET _key = '["__global__",' || to_json(name)::text || ']'
-- statement
ALTER TABLE {schema}.catalog_models ALTER COLUMN _key SET NOT NULL
-- statement
ALTER TABLE {schema}.catalog_models DROP CONSTRAINT catalog_models_pkey
-- statement
ALTER TABLE {schema}.catalog_models ADD PRIMARY KEY (_key)
-- statement
ALTER TABLE {schema}.catalog_models ADD CONSTRAINT catalog_models_tenant_name UNIQUE (tenant_id, name)
-- statement
ALTER TABLE {schema}.entity_labels ADD COLUMN tenant_id TEXT NOT NULL DEFAULT '__global__'
-- statement
ALTER TABLE {schema}.entity_labels ADD COLUMN _key TEXT
-- statement
UPDATE {schema}.entity_labels SET _key = '["__global__",' || to_json(label)::text || ']'
-- statement
ALTER TABLE {schema}.entity_labels ALTER COLUMN _key SET NOT NULL
-- statement
ALTER TABLE {schema}.entity_labels DROP CONSTRAINT entity_labels_pkey
-- statement
ALTER TABLE {schema}.entity_labels ADD PRIMARY KEY (_key)
-- statement
ALTER TABLE {schema}.entity_labels ADD CONSTRAINT entity_labels_tenant_label UNIQUE (tenant_id, label)
-- statement
ALTER TABLE {schema}.themes ADD COLUMN tenant_id TEXT NOT NULL DEFAULT '__global__'
-- statement
ALTER TABLE {schema}.themes ADD COLUMN _key TEXT
-- statement
UPDATE {schema}.themes SET _key = '["__global__",' || to_json(path)::text || ']'
-- statement
ALTER TABLE {schema}.themes ALTER COLUMN _key SET NOT NULL
-- statement
ALTER TABLE {schema}.themes DROP CONSTRAINT themes_pkey
-- statement
ALTER TABLE {schema}.themes ADD PRIMARY KEY (_key)
-- statement
ALTER TABLE {schema}.themes ADD CONSTRAINT themes_tenant_path UNIQUE (tenant_id, path)
-- statement
ALTER TABLE {schema}.model_fields ADD COLUMN tenant_id TEXT NOT NULL DEFAULT '__global__'
-- statement
UPDATE {schema}.model_fields SET _key = '["__global__",' || to_json(name)::text || ',' || to_json(model)::text || ']'
-- statement
ALTER TABLE {schema}.model_fields DROP CONSTRAINT model_fields_model_name_key
-- statement
ALTER TABLE {schema}.model_fields ADD CONSTRAINT model_fields_tenant_model_name UNIQUE (tenant_id, model, name)
-- statement
ALTER TABLE {schema}.catalog_edges ADD COLUMN tenant_id TEXT NOT NULL DEFAULT '__global__'
-- statement
UPDATE {schema}.catalog_edges SET src_key = CASE WHEN src_label = 'ModelField' THEN '["__global__",' || substr(src_key, 2) ELSE '["__global__",' || to_json(src_key)::text || ']' END,
    dst_key = CASE WHEN dst_label = 'ModelField' THEN '["__global__",' || substr(dst_key, 2) ELSE '["__global__",' || to_json(dst_key)::text || ']' END
 WHERE src_label IN ('CatalogModel','ModelField','EntityLabel','Theme')
   AND dst_label IN ('CatalogModel','ModelField','EntityLabel','Theme')
-- statement
-- edges has FORCE ROW LEVEL SECURITY in RLS mode: the owner (the administrator that runs this) would see no row
-- and the UPDATE would change nothing, silently. Without FORCE the owner is not subject to its policies; it is
-- put back below (only if the table has row-level security on).
ALTER TABLE {schema}.edges NO FORCE ROW LEVEL SECURITY
-- statement
UPDATE {schema}.edges SET dst_key = CASE WHEN dst_label = 'ModelField' THEN '["__global__",' || substr(dst_key, 2) ELSE '["__global__",' || to_json(dst_key)::text || ']' END
 WHERE dst_label IN ('CatalogModel','ModelField','EntityLabel','Theme')
-- statement
DO $$
BEGIN
    -- A role subject to the policies would have seen no edge above and rewritten nothing, with no error.
    IF row_security_active('{schema}.edges'::regclass) THEN
        RAISE EXCEPTION 'catalog key rewrite incomplete: rows were hidden (row-level security applies to the role that runs this migration)';
    END IF;
    IF EXISTS (SELECT 1 FROM {schema}.edges
               WHERE dst_label IN ('CatalogModel','ModelField','EntityLabel','Theme')
                 AND NOT starts_with(dst_key, '["__global__",'))
       OR EXISTS (SELECT 1 FROM {schema}.catalog_edges
                  WHERE NOT starts_with(src_key, '["__global__",') OR NOT starts_with(dst_key, '["__global__",'))
    THEN
        RAISE EXCEPTION 'catalog key rewrite incomplete: some keys were not rewritten';
    END IF;
    IF (SELECT relrowsecurity FROM pg_class WHERE oid = '{schema}.edges'::regclass) THEN
        EXECUTE 'ALTER TABLE {schema}.edges FORCE ROW LEVEL SECURITY';
    END IF;
END
$$
-- statement
CREATE OR REPLACE FUNCTION {schema}.newton_catalog_tenant_immutable() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.tenant_id IS DISTINCT FROM OLD.tenant_id THEN
        RAISE EXCEPTION 'the tenant_id of a catalog row cannot change (% -> %)', OLD.tenant_id, NEW.tenant_id
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END
$$
-- statement
CREATE TRIGGER catalog_tenant_immutable BEFORE UPDATE ON {schema}.catalog_models
    FOR EACH ROW EXECUTE FUNCTION {schema}.newton_catalog_tenant_immutable()
-- statement
CREATE TRIGGER catalog_tenant_immutable BEFORE UPDATE ON {schema}.model_fields
    FOR EACH ROW EXECUTE FUNCTION {schema}.newton_catalog_tenant_immutable()
-- statement
CREATE TRIGGER catalog_tenant_immutable BEFORE UPDATE ON {schema}.entity_labels
    FOR EACH ROW EXECUTE FUNCTION {schema}.newton_catalog_tenant_immutable()
-- statement
CREATE TRIGGER catalog_tenant_immutable BEFORE UPDATE ON {schema}.themes
    FOR EACH ROW EXECUTE FUNCTION {schema}.newton_catalog_tenant_immutable()
-- statement
CREATE TRIGGER catalog_tenant_immutable BEFORE UPDATE ON {schema}.catalog_edges
    FOR EACH ROW EXECUTE FUNCTION {schema}.newton_catalog_tenant_immutable()
-- statement
ALTER TABLE {schema}.catalog_models ALTER COLUMN tenant_id DROP DEFAULT
-- statement
ALTER TABLE {schema}.model_fields ALTER COLUMN tenant_id DROP DEFAULT
-- statement
ALTER TABLE {schema}.entity_labels ALTER COLUMN tenant_id DROP DEFAULT
-- statement
ALTER TABLE {schema}.themes ALTER COLUMN tenant_id DROP DEFAULT
-- statement
ALTER TABLE {schema}.catalog_edges ALTER COLUMN tenant_id DROP DEFAULT
-- statement
DROP VIEW {schema}.all_edges
-- statement
CREATE VIEW {schema}.all_edges AS
    SELECT tenant_id, type, src_label, src_key, dst_label, dst_key, props FROM {schema}.edges
    UNION ALL
    SELECT tenant_id, type, src_label, src_key, dst_label, dst_key, props FROM {schema}.catalog_edges
