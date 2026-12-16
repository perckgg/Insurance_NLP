# Ứng dụng Xử lý Ngôn ngữ Tự nhiên trong ngành Bảo hiểm: Tự động hóa xử lý bồi thường và trích xuất điều khoản hợp đồng

- **Môn học:** Cách tiếp cận hiện đại trong xử lý ngôn ngữ tự nhiên
- **Đơn vị:** Khoa Khoa học và Kỹ thuật Máy tính – Trường Đại học Bách Khoa, ĐHQG TP.HCM
- **Giảng viên hướng dẫn:** TS. Nguyễn Đức Dũng
- **Học viên thực hiện:** Nguyễn Văn Hoàng Khang (MSHV: 2570754)
- **Báo cáo PDF hoàn chỉnh:** [`Bao_Cao_Khao_Sat_NLP_Bao_Hiem.pdf`](Bao_Cao_Khao_Sat_NLP_Bao_Hiem.pdf) (mã nguồn LaTeX tại [`report/main.tex`](report/main.tex))

---

## 1. Giao thức chống rò rỉ dữ liệu & Thiết kế thí nghiệm đối chứng (350 lượt chạy)

Để tránh lỗi *tune on test* và trộn lẫn biến kiểm soát:
1. **Khóa mã nguồn trước khi viết tập Held-out:** Toàn bộ ví dụ trùng lặp với tập Dev đã được xóa khỏi [`src/schemas.py`](src/schemas.py) (19 trường) và prompt Cấu hình C, đồng thời [`src/rule_engine.py`](src/rule_engine.py) được **đóng băng tại commit `7719e59`** *trước khi* tạo 20 hồ sơ kiểm thử độc lập [`data/claims_heldout.jsonl`](data/claims_heldout.jsonl) (`CLM-026`–`CLM-045`, commit `d54411b`).
2. **Dùng chung prompt và `top_k = 5`:** Bốn cấu hình dựa trên văn bản (`A`, `B`, `B-CoT`, `FC`) dùng cùng một prompt chuẩn hóa (`PROMPT_RAG_UNIFIED`) và cùng `top_k = 5` cho `A`/`B`/`B-CoT`; `Cấu hình 0` dùng cùng tiêu chí nhưng bỏ ngữ cảnh quy tắc; `Cấu hình C` hoàn toàn **không dùng RAG** (mã hóa luật bằng Python thuần).
3. **Chấm trích dẫn 100% tự động:** Toàn bộ chỉ số `Citation Acc` được tính tự động qua `is_citation_accurate()` trong [`src/metrics.py`](src/metrics.py), kèm khoảng tin cậy **95% Wilson** cho `Decision Acc` và `FAR`.

---

## 2. Kết quả thực nghiệm có đối chứng (`n = 45`: 25 Dev + 20 Held-out)

### A. Kết quả đầu cuối trên `gemini-3.5-flash-lite` (270 lượt, `n = 45`) và đối chiếu chéo `gemma-4-31b-it` (80 lượt, Held-out `n = 20`)

| Mô hình / Tập | Cấu hình | Decision Acc (95% CI) | Macro-F1 | FAR ↓ (95% CI) | Citation Acc | Độ trễ | Nhật ký gốc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`gemini-3.5-flash-lite`**<br>*Tổng `n = 45` (25 Dev + 20 HO)* | 0: Closed-Book (không ngữ cảnh) | 80,0% [66,2–89,1] | 0,798 | 17,6% (3/17) [6,2–41,0] | 17,8% | 1,39s | [`v2_dev_gemini`](results/v2_dev_gemini/detailed_predictions.csv) |
| | A: Naive RAG (PDF 500 ký tự, Top-5) | 75,6% [61,3–85,8] | 0,759 | 29,4% (5/17) [13,3–53,1] | 22,2% | **1,11s** | [`v2_heldout_gemini`](results/v2_heldout_gemini/detailed_predictions.csv) |
| | B: Hybrid RAG (Top-5, Decision-first) | 86,7% [73,8–93,7] | 0,871 | 23,5% (4/17) [9,6–47,3] | 88,9% | 1,19s | [`dev_summary.json`](results/v2_dev_gemini/experiment_summary.json) |
| | **B-CoT: Hybrid RAG (Top-5, Reasoning-first)** | 97,8% [88,4–99,6] | 0,977 | **0,0% (0/17)** [0,0–18,4] | 86,7% | 1,54s | [`ho_summary.json`](results/v2_heldout_gemini/experiment_summary.json) |
| | FC: Full-Context (34K ký tự, Reasoning-first) | 95,6% [85,2–98,8] | 0,958 | 11,8% (2/17) [3,3–34,3] | **97,8%** | 1,65s | |
| | **C: Extraction + Rule Engine (Non-RAG)** | **100,0%** [92,1–100] | **1,000** | **0,0% (0/17)** [0,0–18,4] | 100,0%* | 1,18s | |
| **`gemma-4-31b-it` (`MINIMAL`)**<br>*Held-out `n = 20` (7 DENY)* | B: Hybrid RAG (Top-5, Decision-first) | 90,0% [69,9–97,2] | 0,897 | 0,0% (0/7) [0,0–35,4] | 90,0% | **6,36s** | [`v2_heldout_gemma`](results/v2_heldout_gemma/detailed_predictions.csv) |
| | B-CoT: Hybrid RAG (Top-5, Reasoning-first) | 95,0% [76,4–99,1] | 0,949 | 0,0% (0/7) [0,0–35,4] | **95,0%** | 12,20s | [`ho_gemma.json`](results/v2_heldout_gemma/experiment_summary.json) |
| | **FC: Full-Context (34K ký tự, Reasoning-first)** | **100,0%** [83,9–100] | **1,000** | 0,0% (0/7) [0,0–35,4] | **95,0%** | 14,13s | |
| | **C: Extraction + Rule Engine (Non-RAG)** | **100,0%** [83,9–100] | **1,000** | 0,0% (0/7) [0,0–35,4] | 100,0%* | 8,91s | |

*\*Citation Acc của Cấu hình C được ánh xạ tất định từ mã luật Python khi trích xuất đúng sự kiện, không đo năng lực sinh trích dẫn NLP như 0/A/B/B-CoT/FC.*

### B. Đánh giá tách yếu tố tầng truy xuất trên cùng một thước đo văn bản (`top_k = 5`, `n = 45`)

| Biến thể bộ truy xuất (`top_k = 5`, `n = 45`) | Body Hit@5 | Giữ cả tiêu đề + nội dung | Độ dài ngữ cảnh TB (% kho 34K) |
| :--- | :---: | :---: | :---: |
| Naive PDF (500 ký tự) + Dense | 53,3% (24/45) | 17,8% (8/45) | 2.497 ký tự (7,4%) |
| Structured MD + Dense thuần | 82,2% (37/45) | 82,2% (37/45) | 9.932 ký tự (29,3%) |
| Structured MD + BM25 thuần | 77,8% (35/45) | 77,8% (35/45) | 10.788 ký tự (31,8%) |
| **Structured MD + Hybrid RRF** | **84,4% (38/45)** | **84,4% (38/45)** | 10.890 ký tự (32,1%) |

### C. Các phát hiện và giới hạn trung thực rút ra từ thực nghiệm
- **Cải thiện quyết định lớn nhất đến từ thứ tự JSON (`B` → `B-CoT`), không phải từ Rule Engine:** Đảo `reasoning` lên trước `decision` (giữ nguyên Top-5 & prompt) giảm FAR từ **20,0% → 0,0%** (Dev) và **28,6% → 0,0%** (Held-out) trên Gemini, bác bỏ nhận định ban đầu rằng chỉ Rule Engine mới đưa được FAR về 0%.
- **RAG chủ yếu cải thiện trích dẫn chứ không cải thiện quyết định:** Trên Held-out, `0`, `A` và `B` cùng đạt `85,0%` Acc nhưng Citation Acc tăng từ `15,0% → 95,0%`; trên Dev, Naive RAG (`68,0%`) còn thấp hơn Closed-Book (`76,0%`). Lưu ý yếu tố gây nhiễu ở bảng Retriever: khối cấu trúc Top-5 mang vào ~30% kho văn bản so với ~7,4% của Naive.
- **Full-Context (`FC`) ngang `B-CoT` trên quy tắc 34K ký tự:** Ở quy mô một bộ quy tắc đơn lẻ ~34K ký tự, truy xuất phân đoạn (RAG) chưa thực sự cần thiết (`FC` đạt `97,8%` trích dẫn trên Gemini và `20/20` trên Gemma 4 Held-out; tuy nhiên Gemini vẫn chia nhẩm sai quá tải ở `CLM-018` và `CLM-039`).
- **Đánh đổi & giới hạn của Cấu hình C (Non-RAG):** Trên Held-out, `C` hòa `B-CoT` (20/20 Gemini) và hòa `FC` (20/20 Gemma) với CI 95% chồng lấn hoàn toàn (FAR trên 7 ca `DENY` Held-out có CI `[0,0%–35,4%]`), nên **không kết luận C chính xác hay an toàn hơn**. Ngoài ra, khoảng nửa số ca Held-out là biến thể gần của Dev và toàn bộ nằm trong tập luật đã mã hóa sẵn (chưa kiểm thử điều khoản chưa viết code). Lợi thế thực chất của C là tính tất định, tính tiền chi trả và kiểm toán tường minh — đổi lại phải sửa code khi đổi quy tắc.

---

## 3. Hướng dẫn kiểm chứng nhanh offline (0 API call) và tái lập

```bash
# Cài đặt môi trường Python 3.12 (chạy 100% CPU)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Kiểm thử nhanh offline (0 API): kiểm tra schema 19 trường, Rule Engine đóng băng,
#    4 biến thể Retriever trên n=45 và tổng hợp số liệu từ log lưu sẵn
python -m src.run_experiment --self-test
python -m src.evaluate_retriever

# 2. Chạy lại toàn bộ 6 cấu hình qua Google AI Studio API (tạo file .env chứa GEMINI_API_KEY=...)
python -m src.run_experiment --configs 0 A B B_COT FC C --benchmark data/claims_benchmark.jsonl --top-k 5 --model gemini-3.5-flash-lite --output-dir results/v2_dev_gemini --no-resume
python -m src.run_experiment --configs 0 A B B_COT FC C --benchmark data/claims_heldout.jsonl --top-k 5 --model gemini-3.5-flash-lite --output-dir results/v2_heldout_gemini --no-resume
python -m src.run_experiment --configs B B_COT FC C --benchmark data/claims_heldout.jsonl --top-k 5 --model gemma-4-31b-it --thinking-level MINIMAL --output-dir results/v2_heldout_gemma --no-resume
```
