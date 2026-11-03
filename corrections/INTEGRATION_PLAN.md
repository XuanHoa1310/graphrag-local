# Correction integration batch 2

Status: CODE AND MOCK/FIXTURE TESTS ONLY. No revision has been initialized,
built, sealed, activated or published. Existing live and batch-1 sandbox artifacts
must remain byte-identical. The approved correction manifest is not modified.

## Verified batch-1 contract

Signature v1 uses precisely six fields, sorted JSON keys, UTF-8 without ASCII
escaping and no whitespace separators or alias normalization. Evidence/pages are
not identity fields, but the full original record, evidence SHA-256, complete
source-chunk object SHA-256 and both input file SHA-256 values are checked.
expected_count applies to identical signatures as a group; differences in evidence
or pages under one signature fail closed. Both raw signatures remain on the single
background value. All six reviewed originals, reasons, actions and multiplicities
are retained in correction_audit.json. Names have a kept-record source and an
explicit name_kind; attributes cannot create a new person. The snapshot runner
only operates on input copies under tests/correction_sandbox and is unchanged.
No defect requiring changes to correction_layer.py, its schema or manifest was
found in this review. Remaining provenance and source validity checks are not a
substitute for semantic evaluation of arbitrary triples.

## Integration points

revision_pipeline.graph_stage applies correction before calling resolve_entities.
Only effective triples reach resolution, hence only effective triples reach the
unchanged build_graph accumulators (votes, mentions, contexts and aliases).
Each resolved row additionally retains raw_signature for lineage back to the
raw record and correction audit; the raw and effective JSON records are unchanged.
Canonical map additions, changed targets and removals outside the explicitly
removed entity names fail before graph construction. No map is silently patched.

attach_attributes runs after graph construction and before validation. It attaches
names/background and name aliases to an already existing canonical node. It never
adds nodes or edges or adjusts mentions, contexts or type votes. Person names must
remain on the original person. Provenance stays in the graph attributes and in the
correction sidecar. entity_embedding_text includes attribute values and original
evidence without truncating them via the old contexts limit. report_evidence_rows
supplies the same source rows to the existing report packer without a synthetic
edge; evidence/chunk duplicates are collapsed only for report text. Full signatures
remain in the sidecar/graph attributes. link_entities uses these sourced names,
including uppercase and unaccented spelling. BFS, hops, hubs and path ranking are
unchanged. End-to-end answer correctness is not established by these code tests.

## Explicit revision layout and dependency manifest

The code manifest is revision_pipeline.DEPENDENCIES. A future initialized revision
will materialize revision.json with input hashes, code hashes, stage hashes,
revision identity and staging/ready state. No such release manifest is created by
this batch. Allowed production build root is the absolute direct child
<project>/revisions/correction-2026-11-03-r1; fixture roots are direct children of
<project>/tests/revision_sandbox. Relative paths, live workspace, parent roots,
nested roots and resolved paths escaping these locations are rejected. Root name
must equal correction manifest revision. No build path uses config.project_dir.

| Stage | Reads | Writes inside revision root | Dependency and revision check |
| --- | --- | --- | --- |
| Preparation | Explicit source workspace, approved manifest, current code/config | inputs/triples.json, chunks.json, canonical_map_baseline.json, build_context.json, extraction_summary.json, config.json, correction_manifest.json; revision.json | Verify correction preconditions before creating a new root; all files hashed |
| Correction and graph | Immutable inputs | corrections/effective_triples.json, entity_attributes.json, correction_audit.json; intermediate/resolved_triples.json, canonical_map.json, merge_log.json, graph_report.json, kg_validation.json, knowledge_graph_stage.gpickle | Filter before resolution; guard map; graph.graph.revision; hash complete stage |
| Communities | Initial graph plus snapshot configuration | intermediate/knowledge_graph_community.gpickle, hierarchy.json, community_reports.json, report_chunks.json, report_meta.json | Keep initial graph immutable; hierarchy and report metadata carry revision; hash stage |
| Index and snapshot | Community graph, chunks, hierarchy and reports | chroma_db, index_inventory.json; graph_bfs/knowledge_graph.gpickle, chunks.json, hierarchy.json, community_reports.json, report_chunks.json, report_meta.json, build_info.json | All three new collections and every indexed row carry revision; validate counts; snapshot revision matches |
| Overview | Community graph, snapshot random seed | graph_bfs/knowledge_graph_overview.html | Guard prerequisite hashes before renderer |
| Seal and runtime | All completed stage inventories and hashes | Only candidate revision.json becomes ready | No live pointer update; CLI/dashboard must explicitly select one ready root |

Existing builders 5-8 no longer default to the pipeline_common live paths.
run_pipeline.py and run.py reject a default full build instead of running steps
1-4 and later falling back to live writes. Staged mode only supports steps 5-8.
Every staged build invocation additionally requires --execute-build; that flag is
not permission to execute during the present batch. Steps 1-4, prepare.py,
check_build.py, the existing VS Code tasks and start_dashboard.ps1 remain legacy
helpers: they are not staging entrypoints and must not be used to prepare or
approve a revision. Old build tasks without explicit arguments now stop safely.

pipeline_common still defines legacy roots for current runtime/extraction, but
staged builders do not use those roots for outputs. The embedding model loader
accepts snapshot configuration; visualization gets the snapshot random seed.
CLI/dashboard --revision-root select all runtime data from that same verified root;
no flag means the existing live release, not the latest staging directory. Query
HTML for an explicitly selected revision goes to query_outputs, outside hashed
snapshot files. No dashboard HTML or P0 display contract change is made.

## ChromaDB and unchanged inputs

The previous core.index_pipeline deleted and recreated chunks_bfs, entities_bfs
and reports_bfs. The integrated code removes deletion entirely and rejects any
existing candidate chroma_db directory before importing ChromaDB or loading a model
in the stage runner. All three collections are created only in a fresh revision
root. No selective upsert or embedding reuse is implemented. Chunk/PDF/checkpoint
content can remain unchanged; existing chunk vectors cannot be reused by this
builder without a separately reviewed fingerprint/copy mechanism. Source workspace
and existing collections are never passed to the staged index builder.

Runtime rejects incomplete revisions, changed file/code hashes, mismatched graph,
hierarchy/report metadata, collection revision or counts. It rejects missing index
storage rather than creating a new database. Legacy loading rejects revision-tagged
snapshots/indexes without their revision manifest. Hashes protect the files, not
arbitrary semantic correctness or all vector values. Model/tokenizer resolved
versions and real Chroma client behavior must still be verified in an approved build.

## Tests and the unexecuted acceptance gate

Actual tests use the six-record fixture, manually populated NetworkX objects,
pure helpers, AST checks and mocked entrypoints. The graph-stage boundary test
raises at mocked entity resolution and asserts the real graph builder is never
called. No graph/hierarchy/report/index builder or model is executed by these tests.
Tests cover correction ordering, attribute provenance, no node/edge/mention/context
changes during attachment, kept birthday, two name lookups, no father alias,
canonical drift, explicit paths, stage/input/code drift, revision mismatch, runtime
refusal before Chroma and forwarding of one root. Existing correction and P0 suites
must also pass. Syntax compilation writes no bytecode. No actual new graph metadata,
partition results, report shards, vectors or model answers have been measured.

Before publication in a later approved batch, perform a real build in the new root
and verify: exactly the reviewed signatures are excluded, all remaining canonical
map entries stay stable, aggregate metadata equals a clean effective-input rebuild,
attributes survive every stage, all report sources are grounded, each collection's
IDs/metadata/counts and embedding configuration agree, and benchmark answers/P0
paths remain valid. Do not infer expected new node/report counts in advance.

## Future trial and rollback plan not executed

1. Obtain explicit build approval and verify the raw/chunk hashes still match.
2. Stop writers for a consistent full backup of the current live workspace,
   including Chroma sqlite/WAL/segments and config; record a file inventory/hashes.
3. Initialize a new revision root from the unchanged inputs and pinned manifest.
4. Execute isolated stages 5, 6, 7 and 8 in order, checking dependency hashes at
   every boundary. No extraction, recall or LLM batch is needed. A partial failed
   stage is not publishable and cannot be silently overwritten/resumed.
5. Run the real acceptance gate above. Compare live hashes to the backup baseline.
   Seal only a complete passing candidate. Candidate readiness does not activate it.
6. Request a separate activation approval. Restart CLI/dashboard against the same
   explicit root; do not mix snapshots or reuse old reports/indexes. Preserve the
   old root and old compatible code bundle. No automatic release switch exists.
7. Rollback stops candidate processes and restarts the prior compatible code/root
   together, verifying its complete backup. Never copy individual graph/index files
   across revisions. A failed or incomplete candidate leaves the live release intact.
