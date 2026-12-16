# Ứng dụng Xử lý Ngôn ngữ Tự nhiên trong ngành Bảo hiểm: Tự động hóa xử lý bồi thường và trích xuất điều khoản hợp đồng

- **Môn học:** Cách tiếp cận hiện đại trong xử lý ngôn ngữ tự nhiên
- **Đơn vị:** Khoa Khoa học và Kỹ thuật Máy tính – Trường Đại học Bách Khoa, ĐHQG TP.HCM
- **Giảng viên hướng dẫn:** TS. Nguyễn Đức Dũng
- **Học viên thực hiện:** Nguyễn Văn Hoàng Khang (MSHV: 2570754)
- **Báo cáo PDF hoàn chỉnh:** [`Bao_Cao_Khao_Sat_NLP_Bao_Hiem.pdf`](Bao_Cao_Khao_Sat_NLP_Bao_Hiem.pdf) (mã nguồn LaTeX tại [`report/main.tex`](report/main.tex))

---

## 1. Giao thức chống rò rỉ dữ liệu & Thiết kế thí nghiệm đối chứng (395 lượt chạy)

1. **Khóa mã nguồn trước khi viết tập Held-out:** Toàn bộ ví dụ trùng lặp với tập Dev đã được xóa khỏi [`src/schemas.py`](src/schemas.py) (19 trường) và prompt Cấu hình C, đồng thời [`src/rule_engine.py`](src/rule_engine.py) được **đóng băng tại commit `7719e59`** *trước khi* biên soạn 20 hồ sơ kiểm thử độc lập [`data/claims_heldout.jsonl`](data/claims_heldout.jsonl) (`CLM-026`–`CLM-045`, commit `d54411b`).
2. **Dùng chung prompt, `top_k = 5`, và tách bạch thuần thứ tự trường (`B-Ord`):** Năm cấu hình dựa trên văn bản (`A`, `B`, `B-Ord`, `B-CoT`, `FC`) dùng cùng một prompt (`PROMPT_RAG_UNIFIED`) và cùng `top_k = 5` cho `A`/`B`/`B-Ord`/`B-CoT`. Đặc biệt, **`B-Ord`** (`RAGDecisionOrderOnly`) giữ nguyên 100% câu mô tả ngắn của `B`, chỉ đảo thứ tự `reasoning → cited_clauses → decision` để tách sạch yếu tố thứ tự trường khỏi checklist từng bước của `B-CoT`.
3. **Ưu tiên tập Held-out (`n = 20`) làm kết quả chính**, kèm Dev (`n = 25`) / Gộp (`n = 45`) làm tham chiếu phụ; chấm trích dẫn 100% tự động qua `is_citation_accurate()` trong [`src/metrics.py`](src/metrics.py), kèm khoảng tin cậy **95% Wilson**.

---

## 2. Kết quả thực nghiệm chính trên tập Held-out (`n = 20`) và tham chiếu phụ

### A. Kết quả đầu cuối (315 lượt `gemini-3.5-flash-lite` + 80 lượt `gemma-4-31b-it` Held-out = 395 lượt)

| Mô hình | Cấu hình | Acc Held-out (95% CI) | FAR Held-out ↓ (95% CI) | Cite HO | Độ trễ HO | Tham chiếu Dev / Gộp (`n=45`) | Nhật ký gốc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`gemini-3.5-flash-lite`** | 0: Closed-Book (không ngữ cảnh) | 85,0% [64,0–94,8] | 0,0% (0/7) [0,0–35,4] | 15,0% | 1,37s | 76,0% / 80,0% | [`v2_heldout_gemini`](results/v2_heldout_gemini/detailed_predictions.csv) |
| | A: Naive RAG (PDF 500 ký tự, Top-5) | 85,0% [64,0–94,8] | 28,6% (2/7) [8,2–64,1] | 25,0% | **1,11s** | 68,0% / 75,6% | [`v2_dev_gemini`](results/v2_dev_gemini/detailed_predictions.csv) |
| | B: Hybrid RAG (Decision-first, mô tả ngắn) | 85,0% [64,0–94,8] | 28,6% (2/7) [8,2–64,1] | 95,0% | 1,13s | 88,0% / 86,7% | [`ho_summary.json`](results/v2_heldout_gemini/experiment_summary.json) |
| | **B-Ord: Hybrid RAG (chỉ đảo thứ tự)** | **100,0%** [83,9–100] | **0,0% (0/7)** [0,0–35,4] | 90,0% | 1,44s | 96,0% / 97,8% | [`dev_summary.json`](results/v2_dev_gemini/experiment_summary.json) |
| | B-CoT: Hybrid RAG (đảo thứ tự + checklist) | **100,0%** [83,9–100] | **0,0% (0/7)** [0,0–35,4] | 90,0% | 1,50s | 96,0% / 97,8% | |
| | FC: Full-Context (34K, checklist) | 95,0% [76,4–99,1] | 14,3% (1/7) [2,6–51,3] | **100,0%** | 1,61s | 96,0% / 95,6% | |
| | **C: Extraction + Rule Engine (Non-RAG)** | **100,0%** [83,9–100] | **0,0% (0/7)** [0,0–35,4] | 100,0%* | 1,21s | 100,0% / 100,0% | |
| **`gemma-4-31b-it` (`MINIMAL`)**<br>*Chỉ chạy Held-out (`n=20`)* | B: Hybrid RAG (Decision-first, mô tả ngắn) | 90,0% [69,9–97,2] | 0,0% (0/7) [0,0–35,4] | 90,0% | **6,36s** | — | [`v2_heldout_gemma`](results/v2_heldout_gemma/detailed_predictions.csv) |
| | B-CoT: Hybrid RAG (đảo thứ tự + checklist) | 95,0% [76,4–99,1] | 0,0% (0/7) [0,0–35,4] | **95,0%** | 12,20s | — | [`ho_gemma.json`](results/v2_heldout_gemma/experiment_summary.json) |
| | **FC: Full-Context (34K, checklist)** | **100,0%** [83,9–100] | 0,0% (0/7) [0,0–35,4] | **95,0%** | 14,13s | — | |
| | **C: Extraction + Rule Engine (Non-RAG)** | **100,0%** [83,9–100] | 0,0% (0/7) [0,0–35,4] | 100,0%* | 8,91s | — | |

*\*Citation Acc của Cấu hình C được ánh xạ tất định từ mã luật Python khi trích xuất đúng sự kiện, không đo năng lực sinh trích dẫn NLP.*

### B. Đánh giá tách yếu tố tầng truy xuất trên cùng một thước đo văn bản (`top_k = 5`, `n = 45`)

| Biến thể bộ truy xuất (`top_k = 5`, `n = 45`) | Body Hit@5 | Giữ cả tiêu đề + nội dung | Độ dài ngữ cảnh TB (% kho 34K) |
| :--- | :---: | :---: | :---: |
| Naive PDF (500 ký tự) + Dense | 53,3% (24/45) | 17,8% (8/45) | 2.497 ký tự (7,4%) |
| Structured MD + Dense thuần | 82,2% (37/45) | 82,2% (37/45) | 9.932 ký tự (29,3%) |
| Structured MD + BM25 thuần | 77,8% (35/45) | 77,8% (35/45) | 10.788 ký tự (31,8%) |
| **Structured MD + Hybrid RRF** | **84,4% (38/45)** | **84,4% (38/45)** | 10.890 ký tự (32,1%) |

### C. Các phát hiện và giới hạn trung thực
- **Thuần thứ tự trường JSON (`B → B-Ord`) giải thích toàn bộ mức cải thiện quyết định trên Gemini:** Chỉ đảo `reasoning` lên trước mà giữ nguyên mô tả ngắn của `B` đã giảm FAR từ **28,6% → 0,0%** (Held-out) và **20,0% → 0,0%** (Dev), tăng Acc Held-out **85,0% → 100,0%**; thêm checklist (`B-CoT`) không tăng thêm độ chính xác. Trên Gemma 4, `B` vốn đã có FAR 0% (mức tăng 90% → 95% ở `B-CoT` chỉ do sửa 1 ca `APPROVE → NEED_REVIEW` ở `CLM-027`).
- **RAG cải thiện cả trích dẫn lẫn quyết định khi so cùng schema:** Cấu hình `0` (Closed-Book) dùng cùng schema Reasoning-first + checklist với `B-CoT`, nên cặp so sánh công bằng là `0 → B-CoT`: Acc Held-out `85,0% → 100,0%`, gộp `n = 45` `80,0% → 97,8%` (McNemar chính xác `p ≈ 0,02`; riêng Held-out `p = 0,25`), Citation `15,0% → 90,0%` (Held-out). Ở schema Decision-first, `A` và `B` chỉ đạt `85,0%` như Closed-Book vì hiệu ứng chốt nhãn sớm che khuất lợi ích của ngữ cảnh truy xuất. Lưu ý yếu tố gây nhiễu ở bảng Retriever khi khối cấu trúc Top-5 chiếm ~30% kho văn bản so với ~7,4% của Naive.
- **Với quy tắc 34K ký tự, Full-Context ngang B-Ord/B-CoT:** Truy xuất phân đoạn (RAG) chưa thực sự cần thiết trên một bộ quy tắc đơn lẻ.
- **Đánh đổi & giới hạn của Cấu hình C (Non-RAG):** Trên Held-out, `C` hòa `B-Ord/B-CoT` (20/20 Gemini) và hòa `FC` (20/20 Gemma) với CI 95% chồng lấn hoàn toàn (FAR trên 7 ca `DENY` Held-out có CI `[0,0%–35,4%]`), đồng thời toàn bộ ca Held-out đều nằm trong tập luật đã mã hóa sẵn. Lợi thế thực chất của `C` là tính tất định, tính tiền chi trả và kiểm toán tường minh — đổi lại phải sửa code khi quy tắc thay đổi.

---

## 3. Hướng dẫn kiểm chứng nhanh offline (0 API call) và tái lập

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Kiểm thử nhanh offline (0 API):
python -m src.run_experiment --self-test
python -m src.evaluate_retriever

# 2. Chạy lại toàn bộ 7 cấu hình qua Google AI Studio API (file .env chứa GEMINI_API_KEY=...):
python -m src.run_experiment --configs 0 A B B_ORD B_COT FC C --benchmark data/claims_heldout.jsonl --top-k 5 --model gemini-3.5-flash-lite --output-dir results/v2_heldout_gemini --no-resume
python -m src.run_experiment --configs 0 A B B_ORD B_COT FC C --benchmark data/claims_benchmark.jsonl --top-k 5 --model gemini-3.5-flash-lite --output-dir results/v2_dev_gemini --no-resume
python -m src.run_experiment --configs B B_COT FC C --benchmark data/claims_heldout.jsonl --top-k 5 --model gemma-4-31b-it --thinking-level MINIMAL --output-dir results/v2_heldout_gemma --no-resume
```
