| Cấu hình | Decision Acc (95% CI) | Macro-F1 | FAR ↓ (95% CI) | Citation Acc | Độ trễ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0 – Closed-Book LLM (không ngữ cảnh)** | 85.0% (17/20) [64.0–94.8] | 0.846 | 0.0% (0/7) [0.0–35.4] | 15.0% | 1.37s |
| **A – Naive RAG (PDF 500 ký tự, Dense Top-5)** | 85.0% (17/20) [64.0–94.8] | 0.851 | 28.6% (2/7) [8.2–64.1] | 25.0% | 1.11s |
| **B – Hybrid RAG theo cấu trúc (Top-5, Decision-first)** | 85.0% (17/20) [64.0–94.8] | 0.851 | 28.6% (2/7) [8.2–64.1] | 95.0% | 1.13s |
| **B-Ord – Hybrid RAG theo cấu trúc (Top-5, chỉ đảo thứ tự Reasoning-first)** | 100.0% (20/20) [83.9–100.0] | 1.000 | 0.0% (0/7) [0.0–35.4] | 90.0% | 1.44s |
| **B-CoT – Hybrid RAG theo cấu trúc (Top-5, Reasoning-first + Checklist)** | 100.0% (20/20) [83.9–100.0] | 1.000 | 0.0% (0/7) [0.0–35.4] | 90.0% | 1.50s |
| **FC – Full-Context LLM (toàn bộ 34K ký tự, Reasoning-first + Checklist)** | 95.0% (19/20) [76.4–99.1] | 0.952 | 14.3% (1/7) [2.6–51.3] | 100.0% | 1.61s |
| **C – LLM Extraction + Deterministic Rule Engine (Non-RAG)** | 100.0% (20/20) [83.9–100.0] | 1.000 | 0.0% (0/7) [0.0–35.4] | 100.0%* | 1.21s |
