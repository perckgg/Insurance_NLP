| Cấu hình | Decision Acc (95% CI) | Macro-F1 | FAR ↓ (95% CI) | Citation Acc | Độ trễ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0 – Closed-Book LLM (không ngữ cảnh)** | 76.0% (19/25) [56.6–88.5] | 0.761 | 30.0% (3/10) [10.8–60.3] | 20.0% | 1.41s |
| **A – Naive RAG (PDF 500 ký tự, Dense Top-5)** | 68.0% (17/25) [48.4–82.8] | 0.680 | 30.0% (3/10) [10.8–60.3] | 20.0% | 1.11s |
| **B – Hybrid RAG theo cấu trúc (Top-5, Decision-first)** | 88.0% (22/25) [70.0–95.8] | 0.885 | 20.0% (2/10) [5.7–51.0] | 84.0% | 1.24s |
| **B-Ord – Hybrid RAG theo cấu trúc (Top-5, chỉ đảo thứ tự Reasoning-first)** | 96.0% (24/25) [80.5–99.3] | 0.959 | 0.0% (0/10) [0.0–27.8] | 88.0% | 1.25s |
| **B-CoT – Hybrid RAG theo cấu trúc (Top-5, Reasoning-first + Checklist)** | 96.0% (24/25) [80.5–99.3] | 0.959 | 0.0% (0/10) [0.0–27.8] | 84.0% | 1.57s |
| **FC – Full-Context LLM (toàn bộ 34K ký tự, Reasoning-first + Checklist)** | 96.0% (24/25) [80.5–99.3] | 0.963 | 10.0% (1/10) [1.8–40.4] | 96.0% | 1.69s |
| **C – LLM Extraction + Deterministic Rule Engine (Non-RAG)** | 100.0% (25/25) [86.7–100.0] | 1.000 | 0.0% (0/10) [0.0–27.8] | 100.0%* | 1.15s |
