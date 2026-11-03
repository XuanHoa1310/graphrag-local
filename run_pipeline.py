"""Run build steps in isolated Python processes, in notebook order."""
import argparse
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
STEPS = [
    "prepare.py", "chunk_pdf.py", "extract_triples.py",
    "recall_and_clean.py", "build_graph.py",
    "build_communities.py", "build_index.py",
    "visualize_graph.py",
]


def run_step(number: int, revision_root=None) -> None:
    script = ROOT / STEPS[number - 1]
    print(f"\n{'=' * 80}\nBƯỚC {number}: {script.name}\n{'=' * 80}", flush=True)
    command = [sys.executable, "-B", str(script)]
    if revision_root is not None:
        command += ["--revision-root", str(revision_root), "--execute-build"]
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-step", type=int, default=1, choices=range(1, len(STEPS) + 1))
    parser.add_argument("--to-step", type=int, default=len(STEPS), choices=range(1, len(STEPS) + 1))
    parser.add_argument("--revision-root")
    parser.add_argument("--execute-build", action="store_true")
    parser.add_argument("--mode", choices=("legacy", "revision"))
    args = parser.parse_args(argv)
    if args.from_step > args.to_step:
        parser.error("--from-step phải nhỏ hơn hoặc bằng --to-step")
    revision_root = None
    revision_intent = args.mode == "revision" or args.revision_root is not None or args.execute_build
    if args.mode == "legacy" and (args.revision_root is not None or args.execute_build):
        parser.error("legacy mode cannot accept revision execution/root flags")
    if revision_intent and (args.from_step < 5 or not args.revision_root or not args.execute_build):
        parser.error("revision mode requires steps 5-8, --revision-root and --execute-build; never runs legacy")
    if args.to_step >= 5:
        if args.from_step < 5 or not args.revision_root or not args.execute_build:
            parser.error("steps 5-8 require --from-step >= 5, --revision-root and --execute-build; no live fallback")
        from revision_pipeline import build_root, verify_revision
        revision_root = build_root(args.revision_root)
        verify_revision(revision_root)
    elif revision_intent:
        parser.error("revision mode does not run extraction steps 1-4")
    for number in range(args.from_step, args.to_step + 1):
        run_step(number, revision_root)


if __name__ == "__main__":
    main()
