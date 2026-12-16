# Tổng hợp Kết quả Thực nghiệm & Phân tích Lỗi (Error Analysis)

* **Model suy luận:** `gemini-3.5-flash-lite` (`temperature = 0.0`)
* **Model nhúng vector:** `gemini-embedding-001` (đã cache tại `data/policy_embeddings.npz`)
* **Quy mô dữ liệu:** Quy tắc Bảo hiểm tự nguyện xe ô tô Bảo Việt (QĐ 5688/QĐ-BHBV – 76 đoạn cắt cố định 500 ký tự ở Cấu hình A; 25 khối cấu trúc Điều/Khoản/Phụ lục ở Cấu hình B) + 25 hồ sơ kiểm thử `claims_benchmark.jsonl` (8 `APPROVE`, 10 `DENY`, 7 `NEED_REVIEW`).

## 1. Bảng kết quả định lượng

| Cấu hình | Decision Acc (%) | Macro-F1 | FAR (%) ↓ | Citation Acc (%) | Latency (s/mẫu) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A – Naive RAG (500-char + Dense)** | 88.0% (22/25) | 0.888 | **30.0% (3/10)** | **12.0% (3/25)** | 1.17s |
| **B – Structure-Aware Hybrid RAG** | 92.0% (23/25) | 0.926 | **20.0% (2/10)** | **92.0% (23/25)** | 1.37s |
| **C – LLM Extraction + Rule Engine** | **100.0% (25/25)** | **1.000** | **0.0% (0/10)** | **100.0% (25/25)** | 1.29s |

---

## 2. Ba nhóm lỗi điển hình dùng để viết Phần 3.3 (Error Analysis) và dẫn nối sang Phần 4

### Lỗi 1: Đứt gãy ngữ cảnh phân cấp & Bỏ sót tham chiếu chéo ở Naive RAG (`CLM-016`, `CLM-011`, `CLM-013`)
* **Hiện tượng:** Cấu hình A chỉ đạt **12.0% Citation Accuracy** và duyệt nhầm hồ sơ `CLM-016` (`Pred: APPROVE | Gold: DENY`).
* **Nguyên nhân:**
  1. Khi cắt cứng 500 ký tự từ PDF, các khoản con (ví dụ Khoản 2, Khoản 4, Khoản 6) bị tách rời khỏi dòng tiêu đề cha `Điều 11. Loại trừ trách nhiệm bảo hiểm`, khiến LLM chỉ biết trích dẫn mã chunk vô nghĩa (`NAIVE-023`, `NAIVE-041`) — vi phạm nghĩa vụ nêu căn cứ pháp lý khi từ chối bồi thường tại Khoản 5 Điều 4.
  2. Ở mẫu `CLM-016` (mất cắp logo và gạt mưa `1.850.000 VNĐ`, đơn có `Phụ lục 04-BVVC` nhưng tiêu đề đơn ghi mức khấu trừ cơ bản `500.000 VNĐ`), Naive RAG bỏ sót đoạn quy định mức khấu trừ riêng tối thiểu `2.000.000 VNĐ/vụ` của Phụ lục `04-BVVC`, dẫn tới so sánh sai `1.850.000 > 500.000` và duyệt chi nhầm (**False Approval**). Cấu hình B (cắt theo cấu trúc + BM25/Dense) khắc phục triệt để lỗi này và nâng Citation Accuracy lên **92.0%**.

### Lỗi 2: Ảo giác suy luận số học đa điều khoản ở cả hai cấu hình RAG thuần LLM (`CLM-015`)
* **Hiện tượng:** Cả Cấu hình A và Cấu hình B đều duyệt nhầm `APPROVE` đối với `CLM-015` (thiệt hại `2.150.000 VNĐ`, mức khấu trừ thỏa thuận `2.000.000 VNĐ`, khai báo trễ 09 ngày làm việc bị giảm trừ 10% theo Khoản 1 Điều 15).
* **Bằng chứng thực nghiệm thú vị từ log Cấu hình B:** LLM thực chất đã nhân đúng $2.150.000 \times (1 - 0,10) = 1.935.000\text{ VNĐ} < 2.000.000\text{ VNĐ}$, nhưng ngay câu sau lại tự mâu thuẫn và **bịa ra một điều khoản không tồn tại (`"Khoản 3.c Điều 14"`)** để lập luận rằng chỉ cần chi phí ban đầu `2.150.000 > 2.000.000` thì vẫn trả bồi thường!
* **Cách Cấu hình C khắc phục:** LLM chỉ trích xuất con số thô (`estimated_repair_cost_vnd = 2150000`, `deductible_vnd = 2000000`, `days_to_notify_or_file = 9`), còn Python `RuleEngine` tính công thức tất định $\max(0, 1.935.000 - 2.000.000) = 0 \implies \texttt{DENY}$.

### Lỗi 3: Cam kết nhãn sớm trong sinh chuỗi tự hồi quy JSON (`CLM-018`)
* **Hiện tượng:** Ở mẫu `CLM-018` (xe bán tải đăng kiểm cho phép chở `850 kg`, thực chở `1.320 kg` gạch men $\rightarrow$ vượt tải $55,29\% > 50\%$, thuộc điểm loại trừ tại Khoản 6 Điều 11), Cấu hình B xuất trường `"decision": "APPROVE"` nhưng ngay trong trường `"reasoning"` phía sau lại tự tính ra và tự sửa lưng chính mình:
  > *"Xe chở 1.320 kg so với mức cho phép 850 kg, tỷ lệ vượt quá là (1.320 - 850) / 850 = 55.29% (trên 50%)... Đợi chút, mức tải 1.320/850 = 1.552 (vượt 55.29%), rơi vào Khoản 6 Điều 11... dẫn tới DENY."*
* **Ý nghĩa học thuật:** Do cơ chế giải mã tự hồi quy (*autoregressive decoding*), khi trường `decision` đứng trước `reasoning` trong JSON schema, LLM đã chốt token `APPROVE` trước khi thực hiện phép chia `(1320 - 850) / 850`. Ở Cấu hình C, việc tách LLM làm nhiệm vụ trích xuất hai số nguyên (`registered_payload_kg = 850`, `actual_cargo_kg = 1320`) và giao phép chia tỷ lệ cho Rule Engine đã đưa **False Approval Rate (FAR) về 0.0% (0/10)** mà độ trễ vẫn chỉ **1.29s/mẫu**.
