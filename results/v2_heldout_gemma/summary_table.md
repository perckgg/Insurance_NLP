| Cấu hình | Decision Acc (95% CI) | Macro-F1 | FAR ↓ (95% CI) | Citation Acc | Độ trễ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B – Hybrid RAG theo cấu trúc (Top-5, Decision-first)** | 90.0% (18/20) [69.9–97.2] | 0.897 | 0.0% (0/7) [0.0–35.4] | 90.0% | 6.36s |
| **B-CoT – Hybrid RAG theo cấu trúc (Top-5, Reasoning-first)** | 95.0% (19/20) [76.4–99.1] | 0.949 | 0.0% (0/7) [0.0–35.4] | 95.0% | 12.20s |
| **FC – Full-Context LLM (toàn bộ 34K ký tự, Reasoning-first)** | 100.0% (20/20) [83.9–100.0] | 1.000 | 0.0% (0/7) [0.0–35.4] | 95.0% | 14.13s |
| **C – LLM Extraction + Deterministic Rule Engine (Non-RAG)** | 100.0% (20/20) [83.9–100.0] | 1.000 | 0.0% (0/7) [0.0–35.4] | 100.0%* | 8.91s |
