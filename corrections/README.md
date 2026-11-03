# Isolated correction layer revision 1

This batch does not integrate with build_graph.py or any runtime loader. It does
not resolve entities, calculate graph metadata, build communities, load models,
or open ChromaDB. Existing pipeline scripts still consume the unchanged raw input.
Do not run them to apply this correction.

## Added files and contract

- ../correction_layer.py: standard-library-only validator and pure correction API.
- manifest.schema.json: JSON Schema draft 2020-12; semantic checks also run locally
  in validate_manifest(), without fetching the schema or installing dependencies.
- approved-2026-11-03-r1.json: six signed-record decisions and two grounded names.
- ../tests/fixtures/correction/: six original records and two complete source chunks.
- ../tests/test_correction_layer.py: unit, drift, provenance and sandbox safety tests.
- ../tests/run_correction_snapshot.py: applies to byte-identical sandbox input copies
  and verifies the live workspace/config file inventory and hashes before/after.

The original source record fields are entity1, entity1_type, relation, entity2,
entity2_type, source_chunk_id, evidence and pages. Resolved fields or unknown fields
are rejected. Raw and chunks file SHA-256 are checked before parsing inputs.
Signature v1 hashes canonical JSON of the six identity fields (excluding evidence
and pages), with sorted keys, ensure_ascii=False, separators=(',', ':'), UTF-8,
and no Unicode or alias normalization. The prefix is triple-v1:. Both evidence
and the entire source chunk object are separately hashed. Full file hashes also
pin unrelated input changes and order. Deliberate reordering therefore requires
an explicitly reviewed new input hash/revision, even though signatures stay stable.
The module never silently refreshes a manifest hash from current live data.

Each rule pins the full original record and expected_count. Equal signatures with
different evidence/pages fail rather than being silently combined. Exact duplicates
are addressed as a group, with multiplicity preserved in the audit/provenance.
A matched keep rule remains unchanged. Three quarantine rules are excluded from
effective triples. Two representation rules become one background attribute with
both source signatures; no type is relabeled. The raw six records remain intact
in the fixture, input copy and correction audit.

## Outputs are test artifacts only

Only child directories of tests/correction_sandbox are accepted as CLI inputs and
outputs. Paths are resolved to reject escapes through symlinks/junctions. Input
and output trees must be disjoint. Outputs are staged together in a temporary
directory and renamed; different existing output is rejected without overwrite.
An identical rerun is a no-op, including file timestamps.

The three outputs are effective_triples.json, entity_attributes.json and
correction_audit.json. Attributes contain a nodes mapping keyed by the existing
subject name, not a newly built graph. Names use value, name_kind and sources;
background uses value, value_kind and sources. Sources retain source_chunk_id,
pages, verbatim evidence, evidence/source-chunk hashes, original signature,
source_record_count and correction_revision. No aliases are normalized away,
no new person is created, and no name-change year is inferred.

The audit records the immutable original, action, reason, multiplicity, provenance,
input hashes, manifest hash and revision. It includes all six reviewed decisions;
it is not a copy of every untouched input record. Full raw inputs remain separate.
Approval here records the user's isolated-layer decision, not permission to publish
or run downstream builds, and is not a cryptographic authorization mechanism.

## Reproduce without live writes

Run from the graphrag-local directory in PowerShell:

~~~powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_*.py' -v
.\.venv\Scripts\python.exe -B -X utf8 tests/run_correction_snapshot.py
node --test tests/test_dashboard_p0.mjs
~~~

Unit tests rebind file hashes only for their synthetic fixture variants. The
snapshot runner uses the pinned approved manifest unchanged, copies the two full
live input files into tests/correction_sandbox/approved-r1-snapshot/input, invokes
the CLI twice, compares all effective records with the approved action filter,
and checks output bytes/timestamps and live file hashes. It refuses to replace a
sandbox snapshot if the source or output has changed. It writes verification.json
beside input/output with before/after hashes. Nothing is published to workspace.

Current snapshot expectations: raw=586, effective=581, quarantine=3,
represented_as_attribute=2, explicit_keep=1. These are not new graph counts.

## Deferred pending explicit approval

Future integration must consume effective triples before resolve_entities() and
build_graph(), and derive votes, mentions, contexts and aliases from that input
only. No subtraction from existing graph metadata is implemented. It must also
consume the grounded attributes in entity embeddings, reports and retrieval;
the current runtime does not yet read the sidecar. End-to-end name lookup and
answer behavior have not been tested by this isolated batch.

No graph/index/report updates, pipeline/config changes, release activation,
backup/rollback machinery or revision-enforcing runtime loader are part of this
batch. Those require a separately approved dependency manifest and consistent
staged release plan. Drift must stop execution, not trigger automatic rebuilds.
