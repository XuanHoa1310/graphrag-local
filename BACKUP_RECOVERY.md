# Local Git protection and recovery

## Scope and first checkpoint

The repository root is this graphrag-local directory. It had no Git repository
in itself or its ancestors at setup. No nested repository was observed in the
inspected project tree (the virtual environment was excluded from traversal).

Initial commit: d363cfe, message checkpoint-before-ai-changes. It preserves the
50 explicitly reviewed existing source/config/test/document files, including the
original .gitignore bytes, without changing application files. It captures the
state as found, not an assertion that previous AI or user changes were correct.
Without earlier version history, attribution of pre-checkpoint changes is unknown.

The second commit adds only this document and ignore safeguards. It does not
change GraphRAG behavior. Repository-local core.autocrlf=false avoids automatic
line-ending conversion. No global Git configuration or remote is changed.
Git controls versions; it does not deny filesystem writes or prevent deletion.
The repository contains local document excerpts and paths: keep it private.

## Tracked and excluded content

Tracked: root Python modules and PowerShell scripts, README, requirements,
config.json, dashboard/index.html, .vscode settings/tasks, correction policy,
schemas/reports/historical diffs, safety/embedding_baseline.json, tests and
synthetic tests/fixtures/correction JSON. List exactly with git ls-files.
The baseline remains NOT_VERIFIED. A checkpoint is not runtime acceptance.
Credential-pattern scanning found no matches in the reviewed allowlist; this
does not prove absence of all secrets. Review new staging before every commit.

Excluded: .venv, __pycache__, workspace, data PDFs, logs, generated images,
correction_sandbox real-data copies and generated dashboard screenshots.
Environment secret files are ignored except .env.example and .env.sample,
which still require review. local-backups is excluded to prevent bundle nesting.
Ignoring a path does not back it up, encrypt it, make it immutable or remove
an already tracked file. Do not use git add -A or git add . without reviewing.
The external F:/bge-m3-probe-preparation kit is outside this repository.

## Data inventory at setup (bytes, not free-space guarantees)

| Group | Path | Files | Bytes | Recovery source / risk |
|---|---|---:|---:|---|
| Input PDF | data/GiaotrinhTTHCM_clean.pdf | 1 | 32685747 | Original document required; not Git-backed |
| Working PDF | workspace/source | 1 | 32685747 | Original PDF; ignored copy, not an independent backup |
| Raw extraction | workspace/checkpoints | 2 | 535251 | Existing extraction/checkpoints; reruns may vary or cost LLM calls |
| Intermediate | workspace/intermediate | 16 | 3047965 | Chunks/triples/registry/map and build metadata; may require multiple upstream stages |
| Graph/reports/HTML | workspace/graph_bfs | 9 | 4157109 | Inputs, correction policy and code; reports/index must share revision |
| ChromaDB | workspace/chroma_db | 1 observed | 24436736 | Requires consistent DB backup; metadata only inspected, database never opened |

The model snapshot outside this repository was previously inventoried at
C:/Users/DELL/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/
5617a9f61b028005a4858fdac845db406aefb181: 2293331623 bytes across 11 files.
It is NOT backed up by Git. That size/hash inventory does not certify upstream
provenance or safe loading. Python packages are also not an offline installer.

Source copies and generated artifacts are not independent backups. No data
backup destination or consistent DB snapshot procedure is established here.
Do not hot-copy a running SQLite/Chroma directory and call it consistent.
Before a data backup, approve a private destination and resource budget, identify
all writers, arrange an approved quiescent/supported snapshot procedure, and
inventory/hash/verify copies as appropriate. Do not stop services implicitly.
Keep the entire graph/hierarchy/reports/index revision together for rollback.

## Offline Git bundle

After the setup commit, a new uniquely named bundle may be created under
local-backups/ with git bundle create <new-name>.bundle --all, verified with
git bundle verify and git bundle list-heads, and hashed. The final setup report
identifies whether this actually succeeded and its exact path/hash.
Never overwrite an existing bundle. A bundle includes committed Git history,
not ignored/untracked files or subsequent uncommitted edits. It has no live DB.
This directory shares the project's physical disk and OneDrive location: it is
not disaster recovery, ransomware protection, or an independently stored copy.
Moving a verified bundle off-device requires a separately approved destination.

## Before and after every AI edit

1. Record git status --short, git rev-parse HEAD, and git diff --name-status.
2. If there are pre-existing edits, record their exact scope; do not stash,
   reset, checkout or overwrite them. A commit is not a snapshot of dirty files.
3. Agree on allowed files and protect uncommitted work before editing. A new
   reviewed checkpoint or separately approved patch backup may be appropriate.
4. Make scoped edits, run only authorized tests, and compare before/after results.
5. Review git diff and git diff --cached, including secrets, fixtures and size.
6. Stage explicit paths, then commit only reviewed changes. Do not auto-push.
7. Record the resulting commit and changed paths. Time/author labels alone do
   not prove which edits were AI-generated; preserve task scope and baseline.

Useful read-only commands:

```powershell
git status --short
git log --oneline --decorate -5
git diff --name-status
git diff --cached --name-status
git diff --cached --no-ext-diff --no-textconv
git ls-files
git ls-files --others --ignored --exclude-standard
```

## Selective recovery (instructions only; not executed)

First inspect git status and compare the affected file against a known checkpoint.
Protect later user edits in an approved backup/patch before changing anything.
Do not restore a whole repository merely because one file is broken.

```powershell
git diff d363cfe -- ask.py
git show d363cfe:ask.py
# ONLY after reviewing and approving replacement of this specific working file:
git restore --source=d363cfe --worktree -- ask.py
```

For mixed user/AI edits in one file, prefer a manually reviewed small patch rather
than whole-file restoration. Do not restore config/baseline simply to pass a test.
Use git fsck --full to check object integrity; it does not test application logic.
A verified bundle can reconstruct committed history in a NEW approved directory;
never clone/restore over live data. Do not run git reset --hard or git clean -fd.
Ignored/untracked files and unsaved editor buffers cannot be recovered from Git.

No builders, model loading, Chroma clients or application tests are required for
this Git setup. No claim of GraphRAG correctness or consistent data backup is made.
