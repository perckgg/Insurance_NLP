# Tổng hợp Kết quả Thực nghiệm Đối chiếu 2 Họ Mô hình (150 lượt suy luận)

* **Backbone 1 (Closed-Cloud):** `gemini-3.5-flash-lite` (`temperature = 0.0`)
* **Backbone 2 (Open-Weights):** `gemma-4-31b-it` (`temperature = 0.0`, `thinking_level = MINIMAL`)
* **Embedding:** `gemini-embedding-001` (cache tại `data/policy_embeddings.npz`)

## 1. Bảng kết quả đối chiếu (3 cấu hình × 2 họ mô hình)

| Họ mô hình | Cấu hình | Decision Acc | Macro-F1 | FAR (%) ↓ | Citation Acc | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Closed-Cloud** (`gemini-3.5-flash-lite`) | A – Naive RAG | 88.0% (22/25) | 0.888 | 30.0% (3/10) | 12.0% (3/25) | **1.17s** |
| **Closed-Cloud** (`gemini-3.5-flash-lite`) | B – Structure-Aware Hybrid RAG | 92.0% (23/25) | 0.926 | 20.0% (2/10) | 92.0% (23/25) | 1.37s |
| **Closed-Cloud** (`gemini-3.5-flash-lite`) | **C – LLM Extraction + Rule Engine** | **100.0% (25/25)** | **1.000** | **0.0% (0/10)** | **100.0% (25/25)** | 1.29s |
| **Open-Weights** (`gemma-4-31b-it`) | A – Naive RAG | 84.0% (21/25) | 0.842 | 30.0% (3/10) | 16.0% (4/25) | 5.99s |
| **Open-Weights** (`gemma-4-31b-it`) | B – Structure-Aware Hybrid RAG | 92.0% (23/25) | 0.926 | 20.0% (2/10) | 80.0% (20/25) | 7.22s |
| **Open-Weights** (`gemma-4-31b-it`) | **C – LLM Extraction + Rule Engine** | **100.0% (25/25)** | **1.000** | **0.0% (0/10)** | **100.0% (25/25)** | 8.35s |

## 2. Các phát hiện đối chiếu bổ sung từ `gemma-4-31b-it`
1. **Sự lặp lại có tính quy luật của lỗi tự hồi quy & số học ở Cấu hình B:** Cả `gemini-3.5-flash-lite` và `gemma-4-31b-it` đều mắc sai lầm trên đúng 2 hồ sơ `CLM-015` (tính ra `0 VNĐ` nhưng vẫn duyệt `APPROVE` về nguyên tắc) và `CLM-018` (chốt nhãn `APPROVE` trước khi tính phép chia quá tải `55.29%` rồi tự viết *"Đợi đã, tôi tính lại... phán quyết phải là DENY"* trong `reasoning`). Ngoài ra ở `CLM-008`, `gemma-4-31b-it` ở Cấu hình B dù duyệt đúng `APPROVE` nhưng tính ngược thứ tự ưu tiên `(5.500.000 - 500.000) * 90% = 4.500.000 VNĐ` (lệch `50.000 VNĐ` so với công thức đúng `5.500.000 * 90% - 500.000 = 4.450.000 VNĐ` tại Khoản 3 Điều 14).
2. **Giá trị triển khai On-Premise của Cấu hình C với Open-Weights:** Khi đặt `gemma-4-31b-it` vào Cấu hình C (chỉ trích xuất JSON thô + Python `RuleEngine`), mô hình mở đạt **100.0% Decision Acc, 0.0% FAR và 100.0% Citation Acc** (tính đúng `4.450.000 VNĐ` cho `CLM-008`), xóa nhòa khoảng cách độ chính xác với Cloud LLM đóng và mở ra lộ trình triển khai nội bộ bảo mật PII cho doanh nghiệp bảo hiểm (đánh đổi bằng độ trễ ~8,35s so với 1,29s và cần tầng hậu xử lý cắt ký tự markdown ```` ``` ```` dư thừa).
