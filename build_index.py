"""Staged index builder; no Ollama operations."""
import sys
sys.dont_write_bytecode = True
from revision_pipeline import index_stage, stage_argument


def prepare_model(config):
    from pipeline_common import release_memory, memory_report
    release_memory()
    memory_report("Before staged embeddings")


def main(argv=None):
    root = stage_argument("index", argv)
    from revision_safety import prepare_environment
    prepare_environment(root)
    from pipeline_common import core, load_embedding_model
    index_stage(root, core, load_embedding_model, before_model=prepare_model)


if __name__ == "__main__":
    main()
