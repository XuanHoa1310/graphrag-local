"""Step 02: read, clean and chunk the PDF with the notebook logic."""
import logging

from pipeline_common import (
    CONFIG, INTERMEDIATE_DIR, PDF_PATH, build_signature, copy_source_pdf, core,
    memory_report, release_memory, save_json, sha256_file,
)


def main() -> None:
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    copy_source_pdf()
    raw_pages = core.load_pdf_pages(str(PDF_PATH))
    clean_pages, clean_stats = core.clean_document(raw_pages, start_marker="A. MỤC TIÊU")
    chunks = core.chunk_pages(
        clean_pages,
        CONFIG["pdf_name"],
        max_chars=int(CONFIG["chunk_max_chars"]),
        overlap_sents=int(CONFIG["chunk_overlap_sentences"]),
    )
    assert all(item["pages"] for item in chunks)
    pdf_hash = sha256_file(PDF_PATH)
    context = {
        "signature": build_signature(pdf_hash),
        "pdf_sha256": pdf_hash,
        "pdf_pages": len(raw_pages),
        "content_pages": len(clean_pages),
        "chunks": len(chunks),
        "core_patch": core.CORE_PATCH,
    }
    save_json(INTERMEDIATE_DIR / "chunks.json", chunks, indent=None)
    save_json(INTERMEDIATE_DIR / "clean_stats.json", dict(clean_stats))
    save_json(INTERMEDIATE_DIR / "build_context.json", context)
    print(f"PDF pages: {len(raw_pages)} | content pages: {len(clean_pages)} | chunks: {len(chunks)}")
    print(f"Build signature: {context['signature']}")
    del raw_pages, clean_pages
    release_memory()
    memory_report("Sau chunking")


if __name__ == "__main__":
    main()
