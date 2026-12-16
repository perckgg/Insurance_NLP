"""Evaluation metrics for the 3-configuration Insurance NLP Mini-Experiment.

Computes:
1. Decision Accuracy (%)
2. Macro-F1
3. False Approval Rate - FAR (%): P(pred == APPROVE | true == DENY)
4. Citation Accuracy (%): Normalized legal clause matching against primary/expected citations
5. Average Latency (seconds/sample, excluding artificial rate-limit sleep)
"""

from __future__ import annotations

import re
from typing import Any
from sklearn.metrics import f1_score


LABELS = ["APPROVE", "DENY", "NEED_REVIEW"]


def normalize_clause_tokens(clauses: list[str]) -> set[str]:
    """Extract canonical clause identifiers from free-form Vietnamese legal citations.

    Examples:
      "Khoản 10 Điều 11" -> {"khoản 10 điều 11", "điều 11"}
      "Phụ lục 03-BVVC (Bảo hiểm ngập nước)" -> {"phụ lục 03-bvvc", "03-bvvc"}
      "Điều 11, Khoản 4" -> {"khoản 4 điều 11", "điều 11"}
    """
    tokens: set[str] = set()
    combined = " ; ".join(clauses).lower()

    # Normalize whitespace
    combined = re.sub(r"\s+", " ", combined)

    # Match Phụ lục XX-BVVC or 0X-BVVC
    for m in re.finditer(r"0[1-4]-bvvc", combined):
        code = m.group(0)
        tokens.add(code)
        tokens.add(f"phụ lục {code}")

    # Match "khoản X(.y) điều Z"
    for m in re.finditer(r"khoản\s+([0-9]+(?:\.[a-z0-9]+)?)\s*(?:,\s*)?điều\s+([0-9]+)", combined):
        khoan, dieu = m.group(1), m.group(2)
        tokens.add(f"khoản {khoan} điều {dieu}")
        tokens.add(f"điều {dieu}")

    # Match reversed order "điều Z khoản X(.y)" or "điều Z, khoản X"
    for m in re.finditer(r"điều\s+([0-9]+)\s*(?:,|\s|-)+\s*khoản\s+([0-9]+(?:\.[a-z0-9]+)?)", combined):
        dieu, khoan = m.group(1), m.group(2)
        tokens.add(f"khoản {khoan} điều {dieu}")
        tokens.add(f"điều {dieu}")

    # Match standalone "điều Z"
    for m in re.finditer(r"điều\s+([0-9]+)", combined):
        tokens.add(f"điều {m.group(1)}")

    return tokens


def is_citation_accurate(
    predicted_clauses: list[str],
    primary_clause: str,
    expected_citations: list[str],
) -> bool:
    """Check whether predicted citations accurately identify the governing legal clause.

    A prediction is scored accurate if:
      - It matches the exact canonical `primary_clause` (e.g. 'khoản 10 điều 11' or '03-bvvc'), OR
      - When `primary_clause` is a sub-clause of an article (e.g. 'khoản 1.a điều 10') and the
        predicted citations match the governing `expected_citations` article/appendix without citing
        contradictory articles only. Specifically:
          * For Điều 11 exclusions (which have 15 distinct sub-clauses), we require matching the
            exact Khoản number (e.g., 'khoản 4 điều 11', not just 'điều 11' generically) OR matching
            the paired endorsement ('03-bvvc', '04-bvvc') if primary is an endorsement!
          * For other articles (Điều 2, 6, 7, 9, 10, 14, 15) and Phụ lục, matching the primary token
            or the parent Điều of primary_clause counts as accurate.
    """
    if not predicted_clauses:
        return False

    pred_tokens = normalize_clause_tokens(predicted_clauses)
    primary_norm = primary_clause.strip().lower()

    # Exact primary match (including appendix code like 03-bvvc)
    primary_tokens = normalize_clause_tokens([primary_clause])
    if "03-bvvc" in primary_norm and "03-bvvc" in pred_tokens:
        return True
    if "04-bvvc" in primary_norm and "04-bvvc" in pred_tokens:
        return True
    if primary_norm in pred_tokens:
        return True

    # For Điều 11 exclusions, require exact sub-clause precision (e.g. Khoản 4 Điều 11 vs Khoản 10 Điều 11)
    if "điều 11" in primary_norm and primary_norm.startswith("khoản "):
        return primary_norm in pred_tokens

    # For general coverage/procedure articles (Điều 2, 6, 7, 9, 10, 14, 15), allow article-level match
    article_only = {t for t in primary_tokens if t.startswith("điều ")}
    if article_only and (article_only & pred_tokens):
        return True

    return False


def compute_config_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all 5 benchmark metrics for a single configuration's 25 predictions."""
    n = len(records)
    if n == 0:
        raise ValueError("Empty records list passed to compute_config_metrics.")

    y_true = [r["expected_label"] for r in records]
    y_pred = [r["predicted_label"] for r in records]

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    decision_acc = (correct / n) * 100.0
    macro_f1 = float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))

    deny_indices = [i for i, t in enumerate(y_true) if t == "DENY"]
    false_approvals_on_deny = sum(1 for i in deny_indices if y_pred[i] == "APPROVE")
    far_pct = (false_approvals_on_deny / len(deny_indices) * 100.0) if deny_indices else 0.0

    # Also track unsafe approvals across (DENY + NEED_REVIEW) for deeper error analysis
    non_approve_indices = [i for i, t in enumerate(y_true) if t != "APPROVE"]
    unsafe_approvals_all = sum(1 for i in non_approve_indices if y_pred[i] == "APPROVE")

    citation_hits = sum(1 for r in records if r.get("citation_correct", False))
    citation_acc = (citation_hits / n) * 100.0

    avg_latency = sum(float(r.get("latency_sec", 0.0)) for r in records) / n

    return {
        "n_samples": n,
        "decision_accuracy_pct": round(decision_acc, 2),
        "macro_f1": round(macro_f1, 4),
        "far_pct": round(far_pct, 2),
        "false_approvals_on_deny": false_approvals_on_deny,
        "total_deny": len(deny_indices),
        "unsafe_approvals_total": unsafe_approvals_all,
        "citation_accuracy_pct": round(citation_acc, 2),
        "citation_hits": citation_hits,
        "avg_latency_sec": round(avg_latency, 3),
    }


def format_markdown_summary(summary_by_config: dict[str, dict[str, Any]]) -> str:
    """Render a clean Markdown comparison table for console and report drafting."""
    headers = [
        "| Cấu hình | Decision Acc (%) | Macro-F1 | FAR (%) ↓ | Citation Acc (%) | Latency (s/mẫu) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    label_map = {
        "A": "A – Naive RAG (500-char + Dense)",
        "B": "B – Structure-Aware Hybrid RAG",
        "C": "C – LLM Extraction + Rule Engine",
    }
    rows = []
    for cfg in ["A", "B", "C"]:
        if cfg not in summary_by_config:
            continue
        m = summary_by_config[cfg]
        rows.append(
            f"| **{label_map.get(cfg, cfg)}** | {m['decision_accuracy_pct']:.1f}% | "
            f"{m['macro_f1']:.3f} | {m['far_pct']:.1f}% ({m['false_approvals_on_deny']}/{m['total_deny']}) | "
            f"{m['citation_accuracy_pct']:.1f}% | {m['avg_latency_sec']:.2f}s |"
        )
    return "\n".join(headers + rows)


def format_latex_summary(summary_by_config: dict[str, dict[str, Any]]) -> str:
    """Render a ready-to-include LaTeX booktabs table for Section 3 of the survey report."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Kết quả thực nghiệm so sánh 3 cấu hình NLP trên 25 hồ sơ bồi thường xe ô tô}",
        r"\label{tab:experiment_results}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Cấu hình hệ thống} & \textbf{Acc (\%)} & \textbf{Macro-F1} & \textbf{FAR (\%)} $\downarrow$ & \textbf{Citation (\%)} & \textbf{Latency (s)} \\",
        r"\midrule",
    ]
    label_map = {
        "A": "Cấu hình A: Naive RAG (Baseline)",
        "B": "Cấu hình B: Structure-Aware Hybrid RAG",
        "C": "Cấu hình C: LLM Extraction + Rule Engine",
    }
    for cfg in ["A", "B", "C"]:
        if cfg not in summary_by_config:
            continue
        m = summary_by_config[cfg]
        bold_open = r"\textbf{" if cfg == "C" else ""
        bold_close = "}" if cfg == "C" else ""
        lines.append(
            f"{label_map.get(cfg, cfg)} & "
            f"{bold_open}{m['decision_accuracy_pct']:.1f}{bold_close} & "
            f"{bold_open}{m['macro_f1']:.3f}{bold_close} & "
            f"{bold_open}{m['far_pct']:.1f}{bold_close} & "
            f"{bold_open}{m['citation_accuracy_pct']:.1f}{bold_close} & "
            f"{m['avg_latency_sec']:.2f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)
