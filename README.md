# GraphRAG Tư tưởng Hồ Chí Minh - VS Code

Đây là bản chuyển môi trường từ Google Colab sang VS Code/Windows. Logic trong
`graphrag_core.py` và thứ tự xử lý của notebook được giữ nguyên; mỗi giai đoạn
được tách thành một file độc lập và trao đổi dữ liệu qua `workspace/`.

## Chuẩn bị

1. Cài Python 3.12, VS Code, extension Python và Ollama for Windows.
2. Mở thư mục `graphrag-local` bằng VS Code.
3. Chạy `.\setup.ps1` trong PowerShell.
4. Chọn interpreter `.venv\Scripts\python.exe` trong VS Code.
5. Đặt `GiaotrinhTTHCM_clean.pdf` trong thư mục `data/`.

## Các bước build

| Bước | File | Chức năng |
|---|---|---|
| 01 | `prepare.py` | Tạo thư mục, chép PDF, pull Qwen và cache tokenizer |
| 02 | `chunk_pdf.py` | Đọc, làm sạch OCR, chia chunk |
| 03 | `extract_triples.py` | Trích xuất triple lượt 1, checkpoint JSONL |
| 04 | `recall_and_clean.py` | Recall chunk rỗng và làm sạch triple |
| 05 | `build_graph.py` | Gộp thực thể, dựng và kiểm định graph |
| 06 | `build_communities.py` | Dựng hierarchy và extractive reports |
| 07 | `build_index.py` | BGE-M3, Chroma và artifacts cuối |
| 08 | `visualize_graph.py` | Xuất đồ thị tổng quát HTML |
| 09 | `ask.py` | Hỏi đáp và xuất đồ thị BFS của câu hỏi |

Chạy toàn bộ pipeline:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py
```

Chạy lại từ một bước cụ thể sau khi bị ngắt:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --from-step 3
```

Chạy riêng một bước:

```powershell
.\.venv\Scripts\python.exe build_graph.py
```

Hỏi đáp sau khi build xong:

```powershell
.\.venv\Scripts\python.exe ask.py "Trình bày khái niệm Tư tưởng Hồ Chí Minh theo Đại hội XI của Đảng (2011)?"
```

CLI cũ vẫn dùng được qua `run.py build` và `run.py ask "Câu hỏi"`.
Các tham số model, GPU/CPU, chunk, fuzzy matching, community và batch nằm trong
`config.json`. Checkpoint extraction/recall được giữ lại nên chạy lại sẽ tiếp tục.
