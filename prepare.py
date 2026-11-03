"""Step 01: prepare folders, source PDF, Ollama server and Qwen model."""
from pipeline_common import (
    CONFIG, copy_source_pdf, ensure_ollama_model, ensure_tiktoken_cache, memory_report,
)


def main() -> None:
    pdf_path = copy_source_pdf()
    ensure_ollama_model()
    ensure_tiktoken_cache()
    print(f"Core patch: {__import__('graphrag_core').CORE_PATCH}")
    print(f"PDF: {pdf_path}")
    print(f"Ollama model: {CONFIG['model']}")
    memory_report("Môi trường local sẵn sàng")


if __name__ == "__main__":
    main()
