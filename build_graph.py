"""Staged graph builder; explicit revision root and execution flag required."""
import sys
sys.dont_write_bytecode = True
from revision_pipeline import graph_stage, stage_argument


def main(argv=None):
    root = stage_argument("graph", argv)
    from revision_safety import prepare_environment
    prepare_environment(root)
    from pipeline_common import core
    graph_stage(root, core)


if __name__ == "__main__":
    main()
