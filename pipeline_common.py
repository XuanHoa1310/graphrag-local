"""Shared local runtime helpers for the VS Code GraphRAG pipeline."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import torch

import graphrag_core as core

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
if os.environ.get("GRAPHRAG_REVISION_ROOT"):
    from revision_pipeline import build_root, verify_revision, revision_file
    PROJECT_DIR = build_root(os.environ["GRAPHRAG_REVISION_ROOT"])
    verify_revision(PROJECT_DIR)
    CONFIG = json.loads(revision_file(PROJECT_DIR, "inputs/config.json").read_bytes())
else:
    CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
    PROJECT_DIR = (ROOT / CONFIG["project_dir"]).resolve()
DATA_DIR = ROOT / "data"
SOURCE_DIR = PROJECT_DIR / "source"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
GRAPH_DIR = PROJECT_DIR / "graph_bfs"
CHROMA_DIR = PROJECT_DIR / "chroma_db"
EVAL_DIR = PROJECT_DIR / "eval"
INTERMEDIATE_DIR = PROJECT_DIR / "intermediate"
LOG_DIR = ROOT / "logs"
PDF_INPUT = DATA_DIR / CONFIG["pdf_name"]
PDF_PATH = SOURCE_DIR / CONFIG["pdf_name"]


def ensure_directories() -> None:
    for path in (DATA_DIR, SOURCE_DIR, CHECKPOINT_DIR, GRAPH_DIR, CHROMA_DIR,
                 EVAL_DIR, INTERMEDIATE_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def require_file(path: Path, message: str | None = None) -> Path:
    if not path.exists():
        raise FileNotFoundError(message or f"Không tìm thấy file bắt buộc: {path}")
    return path


def save_json(path: Path, payload: Any, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")
    temporary.replace(path)


def load_json(path: Path) -> Any:
    require_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def save_pickle(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(payload, stream)
    temporary.replace(path)


def load_pickle(path: Path) -> Any:
    require_file(path)
    with path.open("rb") as stream:
        return pickle.load(stream)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_source_pdf() -> Path:
    ensure_directories()
    require_file(PDF_INPUT, f"Thiếu PDF. Hãy đặt {CONFIG['pdf_name']} vào thư mục {DATA_DIR}")
    if not PDF_PATH.exists() or sha256_file(PDF_INPUT) != sha256_file(PDF_PATH):
        shutil.copy2(PDF_INPUT, PDF_PATH)
    return PDF_PATH


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def memory_report(label: str = "") -> None:
    vm = psutil.virtual_memory()
    message = f"{label} | RAM {vm.used / 2**30:.1f}/{vm.total / 2**30:.1f} GB"
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        message += f" | GPU {(total - free) / 2**30:.1f}/{total / 2**30:.1f} GB"
    print(message)


def ram_guard(config=None) -> None:
    config = CONFIG if config is None else config
    release_memory()
    if psutil.virtual_memory().available < float(config.get("min_free_gb", 1.5)) * 2**30:
        raise MemoryError("RAM trống dưới ngưỡng cấu hình. Checkpoint đã lưu; hãy chạy lại bước hiện tại.")


def device_name(config=None) -> str:
    config = CONFIG if config is None else config
    requested = str(config.get("device", "auto")).lower()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config.json yêu cầu CUDA nhưng PyTorch không nhận GPU CUDA.")
    return requested


def load_embedding_model(config=None):
    from sentence_transformers import SentenceTransformer
    config = CONFIG if config is None else config
    device = device_name(config)
    model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    options = {}
    if config.get("_revision_cache"):
        options = {"cache_folder": config["_revision_cache"], "local_files_only": True,
                   "trust_remote_code": False}
        if config.get("_model_revision"):
            options["revision"] = config["_model_revision"]
            options["processor_kwargs"] = {"revision": config["_tokenizer_revision"]}
    return SentenceTransformer(config["embedding_model"], device=device, model_kwargs=model_kwargs, **options)


def _ollama_ready() -> bool:
    try:
        import ollama
        ollama.list()
        return True
    except Exception:
        return False


def ensure_ollama() -> None:
    if _ollama_ready():
        return
    if shutil.which("ollama") is None:
        raise RuntimeError("Không tìm thấy Ollama. Hãy cài Ollama for Windows rồi mở lại VS Code.")
    log_stream = (LOG_DIR / "ollama.log").open("a", encoding="utf-8")
    env = {**os.environ, "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
           "OLLAMA_KEEP_ALIVE": "2m", "OLLAMA_FLASH_ATTENTION": "1",
           "OLLAMA_KV_CACHE_TYPE": "q8_0"}
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    subprocess.Popen(["ollama", "serve"], stdout=log_stream, stderr=subprocess.STDOUT,
                     env=env, creationflags=flags)
    for _ in range(30):
        if _ollama_ready():
            return
        time.sleep(1)
    raise RuntimeError(f"Ollama không khởi động được. Xem log tại {LOG_DIR / 'ollama.log'}")


def ensure_ollama_model() -> None:
    ensure_ollama()
    subprocess.run(["ollama", "pull", CONFIG["model"]], check=True)


def ensure_tiktoken_cache() -> None:
    """Download the cl100k_base table once so later graph steps can run offline."""
    import tiktoken
    tiktoken.get_encoding("cl100k_base")


def stop_ollama_model(config=None, *, explicitly_requested=False) -> None:
    if not explicitly_requested:
        raise RuntimeError("Stopping Ollama requires an explicit user request")
    config = CONFIG if config is None else config
    if shutil.which("ollama"):
        subprocess.run(["ollama", "stop", config["model"]], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def build_signature(pdf_hash: str) -> str:
    material = pdf_hash + core.EXTRACTION_PROMPT + (
        f"{CONFIG['chunk_max_chars']};{CONFIG['chunk_overlap_sentences']};bfs-v3")
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def load_build_context() -> dict[str, Any]:
    return load_json(INTERMEDIATE_DIR / "build_context.json")


def extraction_checkpoint(signature: str) -> Path:
    return CHECKPOINT_DIR / f"extraction_{signature}.jsonl"


def recall_checkpoint(signature: str) -> Path:
    return CHECKPOINT_DIR / f"recall_{signature}.jsonl"
