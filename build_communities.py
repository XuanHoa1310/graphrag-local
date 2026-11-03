"""Staged communities builder; explicit revision root and execution flag required."""
import sys
sys.dont_write_bytecode = True
from revision_pipeline import communities_stage, stage_argument


def main(argv=None):
    root = stage_argument("communities", argv)
    from revision_safety import prepare_environment
    prepare_environment(root)
    from pipeline_common import core
    communities_stage(root, core)


if __name__ == "__main__":
    main()
