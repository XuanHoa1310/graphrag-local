"""Backward-compatible CLI for building and querying the local project."""
import argparse

from run_pipeline import STEPS, main as pipeline_main


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--from-step", type=int, default=1, choices=range(1, len(STEPS) + 1))
    build_parser.add_argument("--to-step", type=int, default=len(STEPS), choices=range(1, len(STEPS) + 1))
    build_parser.add_argument("--revision-root")
    build_parser.add_argument("--execute-build", action="store_true")
    revision_parser = subparsers.add_parser("revision-build")
    revision_parser.add_argument("--from-step", type=int, default=5, choices=range(5, 9))
    revision_parser.add_argument("--to-step", type=int, default=8, choices=range(5, 9))
    revision_parser.add_argument("--revision-root", required=True)
    revision_parser.add_argument("--execute-build", action="store_true", required=True)
    ask_parser = subparsers.add_parser("ask")
    ask_parser.add_argument("question", nargs="+")
    ask_parser.add_argument("--revision-root")
    args = parser.parse_args(argv)
    if args.command == "ask":
        from ask import ask
        ask(" ".join(args.question), revision_root=args.revision_root)
        return
    if args.from_step > args.to_step:
        parser.error("--from-step phải nhỏ hơn hoặc bằng --to-step")
    arguments = ["--from-step", str(args.from_step), "--to-step", str(args.to_step)]
    if args.revision_root:
        arguments += ["--revision-root", args.revision_root]
    if args.execute_build:
        arguments.append("--execute-build")
    if args.command == "revision-build":
        arguments += ["--mode", "revision"]
    pipeline_main(arguments)


if __name__ == "__main__":
    main()
