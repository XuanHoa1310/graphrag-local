# Revision build safety, batch 3A (2026-11-04)

Code and fixture tests only. No revision was initialized, no builder/model/Ollama
was executed and no Chroma client was opened during this batch. This is not build
approval or a release activation plan. The existing live config/artifacts remain.

## Changes and execution contract

- build_index.prepare_model no longer stops Ollama. Dashboard query also no longer
  stops it. The remaining pipeline_common helper refuses calls without the explicit
  keyword explicitly_requested=True; no automatic caller remains.
- All staged entrypoints install revision_safety.prepare_environment before model,
  torch, tokenizer or Chroma imports. Already-imported cache-sensitive libraries
  cause refusal. Entry scripts and subprocesses disable bytecode writes.
- pipeline_common reads the snapshot config when GRAPHRAG_REVISION_ROOT is set.
  No stage re-reads the live config to select build inputs or outputs.
- initialize_revision captures and checks source bytes twice before writing; this
  detects a concurrent change, but is NOT a substitute for a consistent backup or
  writer coordination. Every stage verifies input/code/previous output hashes;
  _complete checks them again. The seven-file snapshot input inventory is exact.
- index records embedding_fingerprint.json before index creation. Unknown model or
  tokenizer commit is recorded as unverified and blocks indexing, not silently
  accepted. A failed stage remains staging and partial outputs cannot be overwritten.
- Future explicit revision_pipeline.py validate --revision-root ABS --execute-build
  is the ONLY added validation entrypoint. It verifies all stages before opening a
  fresh candidate's existing ChromaDB. Do NOT execute it without build approval.
- validate reapplies correction from snapshot bytes, compares all three outputs,
  checks resolved multiplicity/signatures/canonical map and independently accounts
  for edge deduplication, type votes, mentions, aliases and contexts from effective
  triples. No graph/hierarchy/index builder is called by the validator.
- It checks sourced attributes, all three graph copies, snapshot equality,
  hierarchy membership/parents/coverage/revision, report evidence against effective
  graph/attributes, exact collection inventory/IDs/documents/metadata, finite vectors,
  dimension and normalization. Unregistered files outside cache/Chroma and .tmp
  artifacts are refused. This is structural/source consistency, NOT a new semantic
  audit of every retained raw triple or proof of model-answer quality.
- acceptance.json binds input/code/output inventories, fingerprint and all ordinary
  Chroma file hashes. Seal and ready runtime verification require it and recheck
  those bindings. Seal never changes a live pointer. Native asynchronous writes
  after validation can invalidate this evidence and must cause refusal; stable
  persistence behavior still needs an approved real candidate experiment.

## Cache/path audit

Read-only inspection of the installed package sources confirmed:

- huggingface_hub/constants.py uses HF_HOME, HF_HUB_CACHE, HF_ASSETS_CACHE,
  HF_XET_CACHE and legacy HUGGINGFACE_* cache variables.
- sentence_transformers/base/model.py uses cache_folder or
  SENTENCE_TRANSFORMERS_HOME. The staged loader passes cache_folder explicitly,
  local_files_only=True and trust_remote_code=False.
- tiktoken/load.py uses TIKTOKEN_CACHE_DIR, then DATA_GYM_CACHE_DIR, otherwise
  tempfile/data-gym-cache. A cache miss normally attempts a download; the revision
  process denies network connections, so missing tokenizer assets fail closed.
- Transformers model/tokenizer loading uses the explicit local model cache and
  offline environment. Legacy TRANSFORMERS_CACHE is set defensively too; it is not
  assumed that every installed Transformers version honors that variable.

All declared writable cache locations are under the candidate:

| Component | Candidate path |
| --- | --- |
| HF / ST / Transformers model cache | cache/hf/hub |
| HF home, assets, Xet | cache/hf, cache/hf/assets, cache/hf/xet |
| tiktoken | cache/tiktoken |
| Torch / extensions | cache/torch, cache/torch_extensions |
| Triton / Numba / CUDA | cache/triton, cache/numba, cache/cuda |
| XDG cache / temporary files | cache/xdg, cache/tmp |

Existing external locations were read, not changed or approved for writing:

- C:/Users/DELL/.cache/huggingface/hub/models--BAAI--bge-m3
- C:/Users/DELL/AppData/Local/Temp/data-gym-cache
- Interpreter, site-packages, project code and OS/GPU libraries remain external
  read dependencies. Source workspace is read only during snapshot capture.

No cache was copied, deleted, downloaded or migrated. A later approved preparation
must COPY verified local assets into the candidate cache, dereferencing links into
the candidate (never leaving links to the live cache). Empty offline caches will
not build successfully. No external writable exceptions are currently approved.

The Python audit hook refuses outside-root writes, subprocesses and network
connections. It is defense in depth, not an OS security sandbox: native DLL/Rust/
GPU writes may bypass Python audit events. CUDA_CACHE_PATH and the other variables
do not prove control of all GPU-driver/Windows caches. Unverified native writable
paths must be assessed with an OS-restricted process before any unconditional
all-writes-isolated claim. No driver/service was changed in this batch.

## Fingerprint status

The runtime manifest includes model/tokenizer identity and commit verification
status, tokenizer options, max sequence length, ordered module/pooling configs,
prompts/default prompt/truncation, package versions, dimension, normalize, actual
explicit encode arguments, device/dtype and local JSON configuration hashes.
It never loads a model to gather these fields. Missing required evidence blocks
indexing/ready. The report tokenizer is named cl100k_base; full tokenizer asset
attestation and any word-fallback use must still be checked in a real candidate.

Installed versions read via distribution metadata, without importing models:
sentence-transformers 6.2.0, transformers 5.21.0, huggingface-hub 2.3.0,
tokenizers 0.23.3, torch 2.15.0, chromadb 1.5.9, tiktoken 0.14.0.

Cached refs/main for BAAI/bge-m3 reads
5617a9f61b028005a4858fdac845db406aefb181. This is a local cache reference,
NOT verification that a loaded model/tokenizer or future vectors use that commit.
No actual dimension/device/dtype/loaded tokenizer revision was measured this batch.

Read-only SHA-256 of available cached configuration files:

    config.json 26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa
    tokenizer_config.json a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4
    config_sentence_transformers.json 1eef72430e7194a1e59680e635aed81ffa083f05668dbc5bb1c56c04c0999c38
    sentence_bert_config.json eb9b44b13c0f52a3b3685c3b1cbdea1ba8b04bea123b98f61610048940776eb1
    modules.json 84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf
    1_Pooling/config.json e54c164a07274f2eb45bb724f54a79d1efcc90c41573887cd9a29aeee0597352

## Verification and remaining approval gate

Fixture suites exercise rejection and a complete acceptance path using a manually
populated graph, fake collection client and ordinary fixture.dat (not a database).
They do not initialize a real revision or call a real builder/model/database.
The old correction, integration and dashboard P0 suites remain regression gates.
Actual cache loading, native I/O isolation, tokenizer commit availability, persisted
Chroma stability and real-data acceptance have NOT been executed or verified.
WAITING_FOR_APPROVAL
