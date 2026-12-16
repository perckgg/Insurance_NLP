# Ứng dụng Xử lý Ngôn ngữ Tự nhiên trong ngành Bảo hiểm: Tự động hóa xử lý bồi thường và trích xuất điều khoản hợp đồng

- **Môn học:** Cách tiếp cận hiện đại trong xử lý ngôn ngữ tự nhiên
- **Đơn vị:** Khoa Khoa học và Kỹ thuật Máy tính – Trường Đại học Bách Khoa, ĐHQG TP.HCM
- **Giảng viên hướng dẫn:** TS. Nguyễn Đức Dũng
- **Học viên thực hiện:** Nguyễn Văn Hoàng Khang (MSHV: 2570754)
- **Báo cáo PDF hoàn chỉnh:** [`Bao_Cao_Khao_Sat_NLP_Bao_Hiem.pdf`](Bao_Cao_Khao_Sat_NLP_Bao_Hiem.pdf) (mã nguồn LaTeX tại [`report/main.tex`](report/main.tex))

---

## 1. Tổng quan & Minh chứng kết quả thực nghiệm (150 lượt chạy)

Thí nghiệm kiểm chứng độc lập các luận điểm cốt lõi của bài báo nền tảng **Lewis và cộng sự (NeurIPS 2020) – *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*** trên văn bản *Quy tắc Bảo hiểm tự nguyện xe ô tô Bảo Việt* (Quyết định 5688/QĐ-BHBV, không chứa dữ liệu cá nhân/PII) và bộ 25 hồ sơ kiểm thử (`8 APPROVE`, `10 DENY`, `7 NEED_REVIEW`), chạy lặp đầy đủ qua **3 cấu hình** trên **2 họ mô hình** ở `temperature = 0.0` (tổng **150 lượt suy luận**):

| Mô hình | Cấu hình | Decision Acc | Macro-F1 | FAR ↓ | Citation Acc | Độ trễ | Nhật ký minh chứng |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Thương mại (đám mây)**<br>`gemini-3.5-flash-lite` | A: Naive RAG (500 ký tự) | 88,0% (22/25) | 0,888 | 30,0% (3/10) | 12,0% (3/25) | **1,17s** | [`detailed_predictions.csv`](results/gemini_3_5_flash_lite/detailed_predictions.csv) |
| | B: Hybrid RAG theo cấu trúc | 92,0% (23/25) | 0,926 | 20,0% (2/10) | 92,0% (23/25) | 1,37s | [`experiment_summary.json`](results/gemini_3_5_flash_lite/experiment_summary.json) |
| | **C: LLM Extraction + Rule Engine** | **100,0% (25/25)** | **1,000** | **0,0% (0/10)** | **100,0% (25/25)** | 1,29s | [`checkpoint_predictions.jsonl`](results/gemini_3_5_flash_lite/checkpoint_predictions.jsonl) |
| **Trọng số mở**<br>`gemma-4-31b-it` (`MINIMAL`) | A: Naive RAG (500 ký tự) | 84,0% (21/25) | 0,842 | 30,0% (3/10) | 16,0% (4/25) | 5,99s | [`detailed_predictions.csv`](results/gemma_4_31b_it/detailed_predictions.csv) |
| | B: Hybrid RAG theo cấu trúc | 92,0% (23/25) | 0,926 | 20,0% (2/10) | 80,0% (20/25) | 7,22s | [`experiment_summary.json`](results/gemma_4_31b_it/experiment_summary.json) |
| | **C: LLM Extraction + Rule Engine** | **100,0% (25/25)** | **1,000** | **0,0% (0/10)** | **100,0% (25/25)** | 8,35s | [`checkpoint_predictions.jsonl`](results/gemma_4_31b_it/checkpoint_predictions.jsonl) |

### Đánh giá tách biệt tầng truy xuất (tái lập offline trong <1 giây bằng `src/evaluate_retriever.py`)
- **Cấu hình A (Naive Dense Top-4, 500 ký tự):** 56,0% (14/25) lấy trúng mảnh nội dung điều khoản chính, nhưng chỉ **32,0% (8/25)** giữ nguyên tiêu đề Điều/Phụ lục cha.
- **Cấu hình B (Hybrid BM25+Dense RRF Top-7, chia đoạn theo cấu trúc):** **88,0% (22/25)** truy xuất đúng khối điều khoản chính và **96,0% (24/25)** trúng nhóm điều khoản liên quan (100% giữ nguyên tiêu đề phân cấp).

### Các ca lỗi tiêu biểu có thể tra cứu trực tiếp trong log
- **`CLM-011`, `CLM-016` (Cấu hình A):** Đứt gãy tiêu đề `Điều 11` và bỏ sót mức khấu trừ riêng 2.000.000 VNĐ của `Phụ lục 04-BVVC` do cắt cứng 500 ký tự.
- **`CLM-015`, `CLM-008` (Cấu hình B):** Truy xuất đúng luật nhưng Gemini tự bịa `"Khoản 3.c Điều 14"`, còn Gemma duyệt `APPROVE` cho số tiền chi trả `0 VNĐ` (`CLM-015`) và đảo thứ tự phép tính giảm trừ/khấu trừ lệch 50.000 VNĐ (`CLM-008`).
- **`CLM-018` (Cấu hình B vs. C):** Cả `gemini-3.5-flash-lite` lẫn `gemma-4-31b-it` ở Cấu hình B đều phát ra `"decision": "APPROVE"` trước rồi tự sửa lại `"dẫn tới DENY"` ngay trong `"reasoning"` khi tính ra quá tải `55,29% > 50%`; trong khi Cấu hình C trích xuất `850 kg` / `1320 kg` và `Deterministic Rule Engine` chốt đúng `DENY` (`Khoản 6 Điều 11`).

---

## 2. Cấu trúc kho mã nguồn

```text
Insurance_NLP/
├── Bao_Cao_Khao_Sat_NLP_Bao_Hiem.pdf           # Bản PDF báo cáo hoàn chỉnh (12 trang)
├── data/
│   ├── quy_tac_bao_hiem_oto_baoviet.md         # Quy tắc BH xe ô tô Bảo Việt chuẩn hóa (Điều 1–15, Phụ lục 01–04)
│   ├── quy_tac_bao_hiem_oto_baoviet.pdf        # Bản PDF 12 trang phục vụ cắt đoạn cố định ở Cấu hình A
│   ├── claims_benchmark.jsonl                  # 25 hồ sơ kiểm thử không chứa PII (8 APPROVE, 10 DENY, 7 NEED_REVIEW)
│   └── policy_embeddings.npz                   # Cache vector embedding (gemini-embedding-001) cho 76 + 25 chunks
├── src/
│   ├── schemas.py                              # Pydantic JSON Schema cho RAG (A, B) & LLM Extraction (C, 18 trường)
│   ├── rule_engine.py                          # Deterministic Rule Engine 3 pha (loại trừ, chứng từ, tính bồi thường)
│   ├── retrieval.py                            # Chia đoạn cố định vs. theo cấu trúc + Dense & Hybrid BM25+Dense RRF
│   ├── metrics.py                              # Tính Decision Acc, Macro-F1, FAR, Citation Acc, Độ trễ
│   ├── evaluate_retriever.py                   # Đánh giá offline tầng Retriever & ma trận nhầm lẫn từ log
│   └── run_experiment.py                       # CLI chạy thực nghiệm, checkpoint resume, JSON sanitizer & xuất bảng
├── results/
│   ├── gemini_3_5_flash_lite/                  # Log gốc 75 lượt chạy (CSV, JSON, JSONL, bảng MD/LaTeX)
│   ├── gemma_4_31b_it/                         # Log gốc 75 lượt chạy (CSV, JSON, JSONL, bảng MD/LaTeX)
│   └── summary_table.tex                       # Bảng LaTeX tổng hợp đối chiếu 2 họ mô hình
├── report/
│   ├── main.tex                                # Mã nguồn LaTeX báo cáo 6 phần + sơ đồ/biểu đồ TikZ
│   ├── title.tex                               # Trang bìa chuẩn Trường ĐH Bách Khoa – ĐHQG TP.HCM
│   ├── references.bib                          # 13 tài liệu tham khảo (BibTeX)
│   └── figures/hcmut.png                       # Logo ĐH Bách Khoa TP.HCM
└── requirements.txt
```

---

## 3. Hướng dẫn kiểm chứng và tái lập thực nghiệm

### Cài đặt môi trường (Python 3.12, chạy 100% trên CPU)
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Bước 1: Kiểm chứng nhanh offline (0 API call, <2 giây)
Kiểm tra bộ chia đoạn, các chỉ số đánh giá, logic `Deterministic Rule Engine` và tái tính trực tiếp kết quả Retriever Recall + ma trận nhầm lẫn từ log lưu sẵn:
```bash
python -m src.run_experiment --self-test
python -m src.evaluate_retriever
```

### Bước 2: Chạy lại toàn bộ thực nghiệm qua Google AI Studio API (tùy chọn)
Tạo file `.env` ở thư mục gốc với nội dung `GEMINI_API_KEY=<your_api_key>` (file `.env` đã được loại trừ trong `.gitignore`), sau đó chạy:
```bash
# Chạy với mô hình thương mại đám mây (75 lượt):
python -m src.run_experiment --configs A B C --model gemini-3.5-flash-lite --output-dir results/gemini_3_5_flash_lite --no-resume

# Chạy với mô hình trọng số mở (75 lượt):
python -m src.run_experiment --configs A B C --model gemma-4-31b-it --thinking-level MINIMAL --output-dir results/gemma_4_31b_it --no-resume
```

### Biên dịch lại báo cáo PDF từ LaTeX (MiKTeX / TeX Live)
```bash
cd report
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
