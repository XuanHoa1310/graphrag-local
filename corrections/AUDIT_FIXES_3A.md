# Audit fixes after batch 3A

Date: 2026-11-04. Code/fixture changes only. NO build approval.

## Outcome and explicit blockers

Production indexing, initialization and ready finalization remain CLOSED. The
independent baseline at safety/embedding_baseline.json is NOT_VERIFIED. It has no
approved commit, tokenizer identity/configuration, pooling, dimension, sequence
length, prompt/truncation policy or execution environment. The non-null model ID,
normalize and batch settings describe existing configured intent, not measured
model evidence. Cached refs/main is not converted into approval.

candidate_session.exclusive_candidate deliberately refuses execution. There is no
verified Windows/native writer exclusion or persisted read-only Chroma backend.
A cooperative file lock, a candidate-owned JSON assertion or extra hash passes
would not prove those properties. This batch DOES NOT claim to fix the real race
by hashing twice. It removes the unsafe production finalization path and adds a
guarded protocol that cannot run without a future trusted backend.

## Model policy and runtime compatibility

- model_policy.py reads the trust anchor from a fixed project path, outside the
  candidate. Candidate snapshots must equal that approved anchor. The anchor file
  and policy code are included in the revision code hash inventory.
- Baseline semantic fields include model/tokenizer ID and commit, actual tokenizer
  settings, ordered modules/pooling configuration, dimension, normalization,
  encode settings, max sequence length, prompts/truncation, device/dtype/packages.
- Candidate observations are not self-approved merely because a commit is 40 hex
  characters. Model ID is read from the loaded model config, tokenizer settings
  from actual object attributes. Verified flags are set only after baseline match.
- Initialization/indexing refuse an unapproved baseline before model loading.
  Local-only loaders pin both model revision and tokenizer processor revision.
- Core index and runtime entrypoints check the loaded model against both baseline
  and saved index fingerprint before importing/opening Chroma or retrieving.
  ask.py, run.py ask and dashboard engine creation flow through this guard.
- Query model loading remains unchanged for legacy live projects; candidate queries
  use the explicit revision cache and pinned revisions. Ollama is not contacted
  when ask fails compatibility. No retrieval/BFS/ranking algorithm is changed.

## Guarded validation/seal protocol

The future backend must establish OS exclusion of unrelated Python/native writers,
prevent new files as well as modifications/deletions/link substitutions, confirm
Chroma persistence and expose a read-only client bound to the same candidate bytes.
It must remain held until the controller completes the ready-state update. It must
not trust isolation flags supplied by the candidate. No backend is enabled today.

guarded_finalize performs: verify snapshot and approved baseline; acquire the
exclusive session; verify again; inventory content; validate via the session's
persisted read-only client; close that view; confirm persistence/exclusion; compare
inventory; recheck manifest bytes and revision hashes; atomically replace acceptance
evidence; check content/manifest again; write ready while still holding the session.
The seal command reruns guarded validation, not just an old acceptance hash check.
The validate command also uses the guarded protocol, not PersistentClient directly.

check_acceptance independently compares current content inventory with acceptance.
It rejects added/deleted files, .tmp files, unregistered outputs, modified outputs,
fingerprint drift, snapshot baseline drift and staging manifest byte drift.
The inventory includes cache and database payload bytes, not just collection counts;
this can involve substantial disk reads in a future real candidate. No runtime or
build-time cost estimate was invented.

## Legacy compatibility and paths

Legacy steps 1-4 can write workspace/source/checkpoints/intermediate and may call
Ollama. Existing commands WITHOUT revision flags still work, e.g. the old explicit
from-step/to-step 1-4 invocation. No legacy builder was executed in tests.

Compatibility change: --execute-build or --revision-root now signals revision
intent and is rejected for steps 1-4; previously --execute-build was ignored there.
The new run.py revision-build command requires root and execute approval. Explicit
--mode revision also refuses missing roots or legacy steps. --mode legacy refuses
revision flags. No valid legacy no-flag workflow was removed.

Python write checks reject stable path traversal, root symlink/junction aliases,
known reparse paths and existing hardlinked file targets before Python writes.
Final inventories also reject links. Tests simulate hardlink/reparse metadata;
they do not establish protection against concurrent native link replacement.
Subprocess/network Python audit checks remain in effect for staged builders.

stdout/stderr are inherited; fd 1/2 may point to an outside log controlled by the
launcher. No outside log destination is newly approved here. Native DLL/Rust/GPU
writes, inherited handles, OS caches and link races require OS enforcement and an
approved launcher policy. This is NOT an absolute sandbox guarantee.

## Tests and evidence

Python unittest discovery: 119 tests passed. JavaScript dashboard P0: 10 passed.
Synthetic tests cover valid-but-different commits, pooling/dimension/tokenizer/
encode mismatch, NOT_VERIFIED baseline before model/index, baseline trust-anchor
drift, loaded runtime/index mismatch, CLI/dashboard guards, late .tmp/unregistered
files, modified/deleted outputs, fingerprint/manifest changes, persistence refusal,
writer-during-validation detection, hardlink/reparse checks and preserved legacy.

No real model, database or OS session is used. Existing safety fixtures mock the
independent baseline with explicitly synthetic test data. Model fingerprints and
clients are fake; runtime entrypoint tests mock model loading/core compatibility.
One finalization protocol test uses a fake session and MOCKS the ready-state write;
the on-disk fixture manifest remains staging. It is not a real seal or candidate.
Temporary fixture directories are cleaned up; no revisions directory is created.

AST comparison of graphrag_core.py changed only index_pipeline and
load_pipeline_engine (compatibility guards). BFS/retrieval/ranking/build_graph/
entity resolution/correction algorithms are unchanged. Live/config/approved
correction manifest hashes are in audit-fixes-live-hashes.json; code diff is
audit-fixes-code.diff, generated from pre-edit snapshots because Git is absent.

Remaining P1 status: NOT VERIFIED for real baseline and OS/Chroma finalization.
Before any trial approval, obtain independently sourced model/tokenizer/encode
evidence and explicit baseline approval; implement/review a genuine OS session and
read-only persistence backend; approve cache preparation and launcher policy.
No release switch or service stop occurred.

WAITING_FOR_APPROVAL
