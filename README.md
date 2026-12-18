# Ứng dụng Xử lý Ngôn ngữ Tự nhiên trong ngành Bảo hiểm: Tự động hóa xử lý bồi thường và trích xuất điều khoản hợp đồng

**Báo cáo chi tiết:** [`Bao_Cao_Khao_Sat_NLP_Bao_Hiem.pdf`](Bao_Cao_Khao_Sat_NLP_Bao_Hiem.pdf) (mã nguồn LaTeX tại [`report/main.tex`](report/main.tex))

---

## 1. Bài toán

Trong quy trình giải quyết bồi thường bảo hiểm xe cơ giới, thẩm định viên phải đọc tường trình tai nạn, thông tin hợp đồng và đối chiếu với bộ quy tắc bảo hiểm cùng các điều khoản bổ sung để quyết định chấp nhận chi trả (`APPROVE`), từ chối (`DENY`), hay chuyển kiểm tra thêm (`NEED_REVIEW`).

Đồ án này nghiên cứu việc ứng dụng NLP và mô hình ngôn ngữ lớn (LLM) để tự động hóa bước đối chiếu điều khoản và hỗ trợ ra quyết định bồi thường trên bộ Quy tắc bảo hiểm xe cơ giới tiếng Việt (Bảo Việt). Thách thức chính của bài toán nằm ở cấu trúc văn bản pháp lý có nhiều tham chiếu chéo (quy tắc gốc, điểm loại trừ, chế tài giảm trừ, điều khoản bổ sung) và yêu cầu độ chính xác cao ở các điều kiện định lượng (mức quá tải, thời hạn, miễn thường) nhằm hạn chế rủi ro duyệt nhầm hồ sơ thuộc diện loại trừ.

---

## 2. Hướng tiếp cận

Thay vì chỉ thử nghiệm một kiến trúc đơn lẻ, đồ án so sánh trực tiếp nhiều hướng tiếp cận từ đơn giản đến có cấu trúc (số liệu thực nghiệm và phân tích chi tiết được trình bày đầy đủ trong báo cáo PDF):

1. **Closed-Book LLM:** Cho mô hình tự đánh giá hồ sơ mà không cung cấp văn bản quy tắc, dùng làm mốc đối chiếu.
2. **RAG (Naive RAG & Hybrid RAG có cấu trúc):**
   - So sánh giữa cắt đoạn cố định theo độ dài và tách khối theo đúng cấu trúc Điều/Khoản của văn bản pháp lý.
   - Kết hợp tìm kiếm từ khóa (BM25) với tìm kiếm ngữ nghĩa (Dense Retrieval + RRF).
   - Khảo sát ảnh hưởng của thiết kế đầu ra JSON, cụ thể là cho mô hình chốt quyết định trước (*Decision-first*) so với suy luận và trích dẫn trước khi chốt quyết định (*Reasoning-first* / *Chain-of-Thought*).
3. **Full-Context:** Đưa toàn bộ bộ quy tắc vào ngữ cảnh của mô hình để kiểm chứng xem truy xuất phân đoạn (RAG) có thực sự cần thiết ở quy mô một bộ quy tắc đơn lẻ hay không.
4. **Extraction + Rule Engine (Non-RAG):** Tách bài toán thành hai tầng — LLM chỉ làm nhiệm vụ trích xuất thông tin sự cố từ văn bản tự do sang dữ liệu có cấu trúc (JSON), còn toàn bộ phép tính và quy tắc xét duyệt được thực hiện tất định bằng mã Python để đảm bảo khả năng kiểm toán và tính tiền chi trả chính xác.

---

## 3. Các vấn đề chưa xử lý

- **Quy mô và độ đa dạng của dữ liệu kiểm thử:** Tập hồ sơ hiện tại còn nhỏ, do tự tổng hợp trên phạm vi một sản phẩm bảo hiểm duy nhất và chưa có tập đánh giá độc lập từ thẩm định viên thực tế. Tập kiểm thử cũng chưa bao phủ các tình huống nằm ngoài nhóm điều khoản đã mã hóa sẵn trong Rule Engine.
- **Đánh đổi giữa tính linh hoạt và độ chính xác số học:** Các phương án thuần LLM (RAG / Full-Context) dễ cập nhật khi văn bản quy tắc thay đổi nhưng vẫn có nguy cơ tính nhẩm sai trong ngữ cảnh dài; ngược lại, Rule Engine đảm bảo tính tất định nhưng tốn công sửa mã nguồn mỗi khi quy tắc thay đổi. Hướng kết hợp LLM với công cụ tính toán ngoài (*tool-augmented*) hoặc chuyển đổi quy tắc sang mã luật bán tự động chưa được triển khai.
- **Mở rộng sang kho tài liệu đa sản phẩm và đa phương thức:** Chưa giải quyết bài toán quy mô lớn với nhiều sản phẩm, nhiều phiên bản phụ lục ghi đè lẫn nhau (cần biểu diễn quan hệ điều khoản tường minh như GraphRAG), và chưa tích hợp xử lý tài liệu đa phương thức (OCR / ảnh hiện trường, hóa đơn gara, giấy tờ xe).
- **Triển khai nội bộ (on-premise) và bảo mật dữ liệu:** Chưa tối ưu hoặc tinh chỉnh các mô hình trọng số mở kích thước nhỏ (ví dụ QLoRA) để vừa đảm bảo an toàn thông tin cá nhân (PII) vừa đạt độ trễ thấp khi chạy nội bộ.

---

## 4. Cấu trúc thư mục & Chạy thử

- `Bao_Cao_Khao_Sat_NLP_Bao_Hiem.pdf` & `report/`: Báo cáo hoàn chỉnh và mã nguồn LaTeX.
- `data/`: Văn bản quy tắc bảo hiểm và các tập hồ sơ kiểm thử.
- `src/`: Mã nguồn bộ truy xuất, lược đồ dữ liệu, Rule Engine và kịch bản chạy thực nghiệm.
- `results/`: Nhật ký và bảng tổng hợp kết quả từ các lần chạy thực nghiệm.
- `final_semester/`: Tài liệu ôn tập cuối kỳ môn NLP.

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Kiểm tra nhanh offline (không cần API key)
python -m src.run_experiment --self-test
python -m src.evaluate_retriever
```
