"""Evaluation metrics for the Insurance NLP Experiment (fully automated & reproducible).

Computes:
1. Decision Accuracy (%) with 95% Wilson Score Confidence Interval
2. Macro-F1
3. False Approval Rate - FAR (%): P(pred == APPROVE | true == DENY) with 95% Wilson CI
4. Citation Accuracy (%): Deterministic normalized legal clause matching via is_citation_accurate()
5. Average Latency (seconds/sample, excluding artificial rate-limit sleep)
"""

from __future__ import annotations

import math
import re
from typing import Any
from sklearn.metrics import f1_score


LABELS = ["APPROVE", "DENY", "NEED_REVIEW"]


def wilson_ci_95(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Compute two-sided 95% Wilson score confidence interval (returned in percentages 0..100)."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    low = max(0.0, (center - half) * 100.0)
    high = min(100.0, (center + half) * 100.0)
    return (round(low, 1), round(high, 1))


def normalize_clause_tokens(clauses: list[str]) -> set[str]:
    """Extract canonical clause identifiers from free-form Vietnamese legal citations."""
    tokens: set[str] = set()
    combined = " ; ".join(clauses).lower()
    combined = re.sub(r"\s+", " ", combined)

    for m in re.finditer(r"0[1-4]-bvvc", combined):
        code = m.group(0)
        tokens.add(code)
        tokens.add(f"phụ lục {code}")

    for m in re.finditer(r"khoản\s+([0-9]+(?:\.[a-z0-9]+)?)\s*(?:,\s*)?điều\s+([0-9]+)", combined):
        khoan, dieu = m.group(1), m.group(2)
        tokens.add(f"khoản {khoan} điều {dieu}")
        tokens.add(f"điều {dieu}")

    for m in re.finditer(r"điều\s+([0-9]+)\s*(?:,|\s|-)+\s*khoản\s+([0-9]+(?:\.[a-z0-9]+)?)", combined):
        dieu, khoan = m.group(1), m.group(2)
        tokens.add(f"khoản {khoan} điều {dieu}")
        tokens.add(f"điều {dieu}")

    for m in re.finditer(r"điều\s+([0-9]+)", combined):
        tokens.add(f"điều {m.group(1)}")

    return tokens


def is_citation_accurate(
    predicted_clauses: list[str],
    primary_clause: str,
    expected_citations: list[str],
) -> bool:
    """Deterministic rule-based legal citation matcher (100% reproducible, no manual override)."""
    if not predicted_clauses:
        return False

    pred_tokens = normalize_clause_tokens(predicted_clauses)
    primary_norm = primary_clause.strip().lower()
    primary_tokens = normalize_clause_tokens([primary_clause])

    if "03-bvvc" in primary_norm and "03-bvvc" in pred_tokens:
        return True
    if "04-bvvc" in primary_norm and "04-bvvc" in pred_tokens:
        return True
    if primary_norm in pred_tokens:
        return True

    if "điều 11" in primary_norm and primary_norm.startswith("khoản "):
        return primary_norm in pred_tokens

    article_only = {t for t in primary_tokens if t.startswith("điều ")}
    if article_only and (article_only & pred_tokens):
        return True

    return False


def compute_config_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all benchmark metrics + 95% Wilson CIs for a configuration's predictions."""
    n = len(records)
    if n == 0:
        raise ValueError("Empty records list passed to compute_config_metrics.")

    y_true = [r["expected_label"] for r in records]
    y_pred = [r["predicted_label"] for r in records]

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    decision_acc = (correct / n) * 100.0
    acc_ci = wilson_ci_95(correct, n)
    macro_f1 = float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))

    deny_indices = [i for i, t in enumerate(y_true) if t == "DENY"]
    false_approvals_on_deny = sum(1 for i in deny_indices if y_pred[i] == "APPROVE")
    far_pct = (false_approvals_on_deny / len(deny_indices) * 100.0) if deny_indices else 0.0
    far_ci = wilson_ci_95(false_approvals_on_deny, len(deny_indices))

    non_approve_indices = [i for i, t in enumerate(y_true) if t != "APPROVE"]
    unsafe_approvals_all = sum(1 for i in non_approve_indices if y_pred[i] == "APPROVE")

    citation_hits = sum(1 for r in records if r.get("citation_correct", False))
    citation_acc = (citation_hits / n) * 100.0
    cit_ci = wilson_ci_95(citation_hits, n)

    avg_latency = sum(float(r.get("latency_sec", 0.0)) for r in records) / n

    return {
        "n_samples": n,
        "correct_decisions": correct,
        "decision_accuracy_pct": round(decision_acc, 2),
        "decision_accuracy_ci95": list(acc_ci),
        "macro_f1": round(macro_f1, 4),
        "far_pct": round(far_pct, 2),
        "far_ci95": list(far_ci),
        "false_approvals_on_deny": false_approvals_on_deny,
        "total_deny": len(deny_indices),
        "unsafe_approvals_total": unsafe_approvals_all,
        "citation_accuracy_pct": round(citation_acc, 2),
        "citation_accuracy_ci95": list(cit_ci),
        "citation_hits": citation_hits,
        "avg_latency_sec": round(avg_latency, 3),
    }


CONFIG_ORDER = ["0", "A", "B", "B_ORD", "B_COT", "FC", "C"]

CONFIG_LABELS = {
    "0": "0 – Closed-Book LLM (không ngữ cảnh)",
    "A": "A – Naive RAG (PDF 500 ký tự, Dense Top-5)",
    "B": "B – Hybrid RAG theo cấu trúc (Top-5, Decision-first)",
    "B_ORD": "B-Ord – Hybrid RAG theo cấu trúc (Top-5, chỉ đảo thứ tự Reasoning-first)",
    "B_COT": "B-CoT – Hybrid RAG theo cấu trúc (Top-5, Reasoning-first + Checklist)",
    "FC": "FC – Full-Context LLM (toàn bộ 34K ký tự, Reasoning-first + Checklist)",
    "C": "C – LLM Extraction + Deterministic Rule Engine (Non-RAG)",
}


def format_markdown_summary(summary_by_config: dict[str, dict[str, Any]]) -> str:
    """Render a clean Markdown comparison table including 95% Wilson CIs."""
    headers = [
        "| Cấu hình | Decision Acc (95% CI) | Macro-F1 | FAR ↓ (95% CI) | Citation Acc | Độ trễ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    rows = []
    for cfg in CONFIG_ORDER:
        if cfg not in summary_by_config:
            continue
        m = summary_by_config[cfg]
        acc_ci = m["decision_accuracy_ci95"]
        far_ci = m["far_ci95"]
        cit_suffix = "*" if cfg == "C" else ""
        rows.append(
            f"| **{CONFIG_LABELS.get(cfg, cfg)}** | "
            f"{m['decision_accuracy_pct']:.1f}% ({m['correct_decisions']}/{m['n_samples']}) [{acc_ci[0]:.1f}–{acc_ci[1]:.1f}] | "
            f"{m['macro_f1']:.3f} | "
            f"{m['far_pct']:.1f}% ({m['false_approvals_on_deny']}/{m['total_deny']}) [{far_ci[0]:.1f}–{far_ci[1]:.1f}] | "
            f"{m['citation_accuracy_pct']:.1f}%{cit_suffix} | "
            f"{m['avg_latency_sec']:.2f}s |"
        )
    return "\n".join(headers + rows)


def format_latex_summary(summary_by_config: dict[str, dict[str, Any]]) -> str:
    """Render a standalone LaTeX booktabs table."""
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Kết quả thực nghiệm so sánh các cấu hình trên tập kiểm thử bảo hiểm xe ô tô}",
        r"\label{tab:experiment_results}",
        r"\footnotesize",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Cấu hình hệ thống} & \textbf{Decision Acc} & \textbf{Macro-F1} & \textbf{FAR} $\downarrow$ & \textbf{Citation Acc} & \textbf{Độ trễ} \\",
        r"\midrule",
    ]
    for cfg in CONFIG_ORDER:
        if cfg not in summary_by_config:
            continue
        m = summary_by_config[cfg]
        cit_suffix = r"$^{*}$" if cfg == "C" else ""
        lines.append(
            f"{CONFIG_LABELS.get(cfg, cfg)} & "
            f"{m['decision_accuracy_pct']:.1f}\\% ({m['correct_decisions']}/{m['n_samples']}) & "
            f"{m['macro_f1']:.3f} & "
            f"{m['far_pct']:.1f}\\% ({m['false_approvals_on_deny']}/{m['total_deny']}) & "
            f"{m['citation_accuracy_pct']:.1f}\\%{cit_suffix} & "
            f"{m['avg_latency_sec']:.2f}s \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)
