"""Offline evaluation of Retriever Recall@K and 3x3 Confusion Matrices from saved experiment logs.

Runs in <1 second on CPU with 0 API calls:
    python -m src.evaluate_retriever
"""

from __future__ import annotations

import json
import pathlib
import re
from src.retrieval import build_naive_pdf_chunks, build_structured_md_chunks
from src.metrics import is_citation_accurate, LABELS

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent

CLAUSE_TO_STRUCT: dict[str, list[str]] = {
    "Điều 10": ["Điều 10."],
    "Khoản 1.a Điều 10": ["Điều 10."],
    "Khoản 1.b Điều 10": ["Điều 10."],
    "Khoản 1.c Điều 10": ["Điều 10."],
    "Điều 13": ["Điều 13."],
    "Điều 14": ["Điều 14."],
    "Khoản 2 Điều 14": ["Điều 14.", "Phụ lục 03-BVVC", "Phụ lục 04-BVVC"],
    "Khoản 1 Điều 15": ["Điều 15."],
    "Khoản 2 Điều 15": ["Điều 15."],
    "Khoản 2 Điều 11": ["Điều 11. Loại trừ trách nhiệm bảo hiểm (Nhóm khoản 1)"],
    "Khoản 3 Điều 11": ["Điều 11. Loại trừ trách nhiệm bảo hiểm (Nhóm khoản 1)"],
    "Khoản 4 Điều 11": ["Điều 11. Loại trừ trách nhiệm bảo hiểm (Nhóm khoản 1)"],
    "Khoản 6 Điều 11": ["Điều 11. Loại trừ trách nhiệm bảo hiểm (Nhóm khoản 2)"],
    "Khoản 10 Điều 11": ["Điều 11. Loại trừ trách nhiệm bảo hiểm (Nhóm khoản 3)"],
    "Khoản 11 Điều 11": ["Điều 11. Loại trừ trách nhiệm bảo hiểm (Nhóm khoản 3)"],
    "Khoản 12 Điều 11": ["Điều 11. Loại trừ trách nhiệm bảo hiểm (Nhóm khoản 3)"],
    "Phụ lục 03-BVVC": ["Phụ lục 03-BVVC"],
    "Phụ lục 04-BVVC": ["Phụ lục 04-BVVC"],
    "Khoản 3.a Điều 5": ["Điều 5."],
    "Điều 6": ["Điều 6."],
    "Khoản 3 Điều 6": ["Điều 6."],
    "Điều 7": ["Điều 7."],
    "Khoản 2 Điều 7": ["Điều 7."],
    "Khoản 3 Điều 7": ["Điều 7."],
    "Khoản 4 Điều 7": ["Điều 7."],
    "Khoản 5 Điều 7": ["Điều 7."],
    "Khoản 3 Điều 2": ["Điều 2."],
}


def _norm(s: str) -> str:
    s = s.replace("\xad", "-").replace("\xa0", " ").replace("**", "")
    return re.sub(r"\s+", " ", s).strip().lower()


def main() -> None:
    naive_list = build_naive_pdf_chunks(PROJECT_ROOT / "data/quy_tac_bao_hiem_oto_baoviet.pdf")
    naive_by_id = {c.chunk_id: c for c in naive_list}
    struct_list = build_structured_md_chunks(PROJECT_ROOT / "data/quy_tac_bao_hiem_oto_baoviet.md")

    struct_norm = {c.chunk_id: (c.title, _norm(c.text)) for c in struct_list}
    naive_to_struct: dict[str, list[str]] = {}
    for nc in naive_list:
        nt = _norm(nc.text)
        probes = [nt[10:65], nt[len(nt) // 2 - 25 : len(nt) // 2 + 30], nt[-65:-10]]
        naive_to_struct[nc.chunk_id] = [
            stitle
            for _, (stitle, st) in struct_norm.items()
            if any(p and len(p) >= 25 and p in st for p in probes)
        ]

    gem_path = PROJECT_ROOT / "results/gemini_3_5_flash_lite/checkpoint_predictions.jsonl"
    gma_path = PROJECT_ROOT / "results/gemma_4_31b_it/checkpoint_predictions.jsonl"
    rows_gem = [json.loads(line) for line in gem_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows_gma = [json.loads(line) for line in gma_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    rows_a = [r for r in rows_gem if r["config"] == "A"]
    rows_b = [r for r in rows_gem if r["config"] == "B"]

    a_frag_primary, a_header_preserved = 0, 0
    b_exact_primary, b_any_governing = 0, 0

    for ra, rb in zip(rows_a, rows_b):
        p_clause = ra["primary_clause"]
        exp_list = ra["expected_citations"]
        primary_targets = CLAUSE_TO_STRUCT[p_clause]
        all_targets = [ts for e in exp_list for ts in CLAUSE_TO_STRUCT[e]]

        a_mapped = [t for ncid in ra["retrieved_chunks"] for t in naive_to_struct[ncid]]
        if any(any(ts in title for ts in primary_targets) for title in a_mapped):
            a_frag_primary += 1

        a_texts = [_norm(naive_by_id[ncid].text) for ncid in ra["retrieved_chunks"]]
        if is_citation_accurate(a_texts, p_clause, exp_list):
            a_header_preserved += 1

        if any(any(ts in title for ts in primary_targets) for title in rb["retrieved_chunks"]):
            b_exact_primary += 1
        if any(any(ts in title for ts in all_targets) for title in rb["retrieved_chunks"]):
            b_any_governing += 1

    print("=== 1. RETRIEVER QUALITY (25 CLAIMS, MODEL-INDEPENDENT) ===")
    print(f"Config A (Naive 500-char, Dense Top-4):")
    print(f"  - Fragment Content Overlap (Primary Clause) : {a_frag_primary}/25 ({a_frag_primary * 4:.1f}%)")
    print(f"  - Hierarchy-Preserving Recall@4             : {a_header_preserved}/25 ({a_header_preserved * 4:.1f}%)")
    print(f"Config B (Structure-Aware BM25+Dense RRF, Top-7):")
    print(f"  - Primary Clause Recall@7                   : {b_exact_primary}/25 ({b_exact_primary * 4:.1f}%)")
    print(f"  - Governing Clause Hit@7                    : {b_any_governing}/25 ({b_any_governing * 4:.1f}%)")

    print("\n=== 2. CONFUSION MATRICES (ROWS=TRUE, COLS=PRED) ===")
    for model_label, rows in [("gemini-3.5-flash-lite", rows_gem), ("gemma-4-31b-it", rows_gma)]:
        print(f"[{model_label}]")
        for cfg in ["A", "B", "C"]:
            sub = [r for r in rows if r["config"] == cfg]
            cm = {t: {p: 0 for p in LABELS} for t in LABELS}
            for r in sub:
                cm[r["expected_label"]][r["predicted_label"]] += 1
            print(f"  Config {cfg}: {cm}")


if __name__ == "__main__":
    main()
