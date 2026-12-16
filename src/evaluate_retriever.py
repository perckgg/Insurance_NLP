"""Unified apples-to-apples offline evaluation of Retriever Ablations & Controlled Results.

Applies ONE SINGLE text-based metric identically to ALL retriever variants (Naive PDF vs
Structured MD; Dense-only vs BM25-only vs Hybrid BM25+Dense RRF at identical top_k=5),
operating strictly on the raw chunk texts passed to the LLM (never peeking at chunk titles).

Usage (0 API calls, <1s on CPU):
    python -m src.evaluate_retriever
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.metrics import LABELS, compute_config_metrics, wilson_ci_95
from src.retrieval import (
    DenseRetriever,
    HybridStructureRetriever,
    build_naive_pdf_chunks,
    build_structured_md_chunks,
    tokenize_vi,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _norm(s: str) -> str:
    s = s.replace("\xad", "-").replace("\xa0", " ").replace("**", "")
    return re.sub(r"\s+", " ", s).strip().lower()


# Exact verbatim policy phrases verified in BOTH the raw PDF and clean Markdown policy texts,
# paired with the governing parent header string required to identify the legal citation.
CLAUSE_TEXT_SIGNATURES: dict[str, tuple[str, list[str]]] = {
    "Khoản 1.a Điều 10": ("điều 10", ["va chạm với vật thể khác ngoài xe cơ giới", "đâm, va"]),
    "Khoản 1.b Điều 10": ("điều 10", ["hỏa hoạn, cháy, nổ bất ngờ"]),
    "Khoản 1.c Điều 10": ("điều 10", ["tai họa bất khả kháng do thiên nhiên"]),
    "Khoản 1.e Điều 10": ("điều 10", ["hành động ác ý, cố tình phá hoại của người thứ ba"]),
    "Phụ lục 03-BVVC": ("03-bvvc", ["03-bvvc", "3.000.000 vnđ/vụ"]),
    "Phụ lục 04-BVVC": ("04-bvvc", ["04-bvvc", "2.000.000 vnđ/vụ"]),
    "Khoản 1 Điều 9": ("điều 9", ["01 năm kể từ ngày xảy ra sự kiện bảo hiểm"]),
    "Khoản 2 Điều 11": ("điều 11", ["không có giấy chứng nhận kiểm định", "không có đăng kiểm hợp lệ"]),
    "Khoản 3 Điều 11": ("điều 11", ["vi phạm về giấy phép lái xe", "không có giấy phép lái xe"]),
    "Khoản 4 Điều 11": ("điều 11", ["nồng độ cồn trong máu hoặc khí thở", "nồng độ cồn và chất kích thích"]),
    "Khoản 5 Điều 11": ("điều 11", ["đi ngược chiều của đường một chiều", "đi vào đường cấm"]),
    "Khoản 6 Điều 11": ("điều 11", ["quá tải trọng/số người trên 50%", "vượt quá 50%"]),
    "Khoản 9 Điều 11": ("điều 11", ["hao mòn tự nhiên", "hỏng hóc cơ điện nội tại"]),
    "Khoản 10 Điều 11": ("điều 11", ["thiệt hại động cơ do ngập nước", "hiện tượng thủy kích"]),
    "Khoản 11 Điều 11": ("điều 11", ["mất cắp bộ phận rời rạc"]),
    "Khoản 12 Điều 11": ("điều 11", ["tổn thất riêng về săm lốp", "thiệt hại xảy ra riêng lẻ đối với săm, lốp"]),
    "Khoản 1 Điều 15": ("điều 15", ["giảm trừ 10% số tiền bồi thường"]),
    "Khoản 2 Điều 14": ("điều 14", ["nhỏ hơn hoặc bằng (≤) mức khấu trừ", "thấp hơn hoặc bằng mức khấu trừ"]),
    "Khoản 3 Điều 2": ("điều 2", ["thỏa thuận phân kỳ đóng phí"]),
    "Khoản 3 Điều 6": ("điều 6", ["tự ý sửa chữa xong trước khi thông báo"]),
    "Điều 6": ("điều 6", ["trực tiếp giám định để xác định nguyên nhân"]),
    "Khoản 3 Điều 7": ("điều 7", ["30.000.000 vnđ", "xác nhận của cơ quan công an"]),
    "Khoản 5 Điều 7": ("điều 7", ["hồ sơ thiếu chứng từ", "hồ sơ bồi thường"]),
}


def evaluate_retrieved_texts_unified(
    retrieved_chunk_texts: list[str],
    primary_clause: str,
) -> tuple[bool, bool]:
    """Unified text-level evaluator applied identically to ALL retriever variants.

    Returns:
      (body_hit, header_preserved_hit)
      - body_hit: True if any retrieved chunk text contains a verbatim body signature of primary_clause.
      - header_preserved_hit: True if at least one single retrieved chunk contains BOTH the verbatim
        body signature AND the parent Điều/Phụ lục identifier (so an LLM can cite it without guessing).
    """
    hdr, phrases = CLAUSE_TEXT_SIGNATURES[primary_clause]
    normed = [_norm(t) for t in retrieved_chunk_texts]
    body_hit = any(any(p in txt for p in phrases) for txt in normed)
    header_hit = any((hdr in txt) and any(p in txt for p in phrases) for txt in normed)
    return body_hit, header_hit


def run_retriever_ablation(
    claims: list[dict[str, Any]],
    query_vecs: np.ndarray,
    top_k: int = 5,
) -> dict[str, dict[str, Any]]:
    """Run controlled 4-way Retriever ablation at identical top_k using ONE identical metric."""
    naive_chunks = build_naive_pdf_chunks(PROJECT_ROOT / "data/quy_tac_bao_hiem_oto_baoviet.pdf")
    struct_chunks = build_structured_md_chunks(PROJECT_ROOT / "data/quy_tac_bao_hiem_oto_baoviet.md")
    full_chars = len((PROJECT_ROOT / "data/quy_tac_bao_hiem_oto_baoviet.md").read_text(encoding="utf-8"))

    emb = np.load(str(PROJECT_ROOT / "data/policy_embeddings.npz"), allow_pickle=False)
    naive_vecs = emb["naive_vecs"]
    struct_vecs = emb["struct_vecs"]

    naive_dense = DenseRetriever(naive_chunks, naive_vecs)
    struct_dense = DenseRetriever(struct_chunks, struct_vecs)
    struct_hybrid = HybridStructureRetriever(struct_chunks, struct_vecs)
    struct_bm25 = BM25Okapi([tokenize_vi(c.text) for c in struct_chunks])

    variants = {
        "Naive PDF (500-char) + Dense": lambda i, q: [c.text for c in naive_dense.retrieve(query_vecs[i], top_k=top_k)],
        "Structured MD + Dense only": lambda i, q: [c.text for c in struct_dense.retrieve(query_vecs[i], top_k=top_k)],
        "Structured MD + BM25 only": lambda i, q: [
            struct_chunks[int(idx)].text
            for idx in np.argsort(-struct_bm25.get_scores(tokenize_vi(q)))[:top_k]
        ],
        "Structured MD + Hybrid RRF": lambda i, q: [
            c.text for c in struct_hybrid.retrieve(q, query_vecs[i], top_k=top_k)
        ],
    }

    report: dict[str, dict[str, Any]] = {}
    n = len(claims)
    for name, fn in variants.items():
        b_hits, h_hits, total_chars = 0, 0, 0
        for i, claim in enumerate(claims):
            texts = fn(i, claim["narrative"])
            total_chars += sum(len(t) for t in texts)
            bh, hh = evaluate_retrieved_texts_unified(texts, claim["primary_clause"])
            b_hits += int(bh)
            h_hits += int(hh)
        avg_chars = total_chars / max(1, n)
        report[name] = {
            "n": n,
            "top_k": top_k,
            "body_hits": b_hits,
            "body_hit_pct": round(b_hits / n * 100.0, 1),
            "body_ci95": list(wilson_ci_95(b_hits, n)),
            "header_hits": h_hits,
            "header_hit_pct": round(h_hits / n * 100.0, 1),
            "header_ci95": list(wilson_ci_95(h_hits, n)),
            "avg_context_chars": int(round(avg_chars)),
            "corpus_pct": round(avg_chars / full_chars * 100.0, 1),
        }
    return report


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    dev_claims = load_jsonl(PROJECT_ROOT / "data/claims_benchmark.jsonl")
    heldout_path = PROJECT_ROOT / "data/claims_heldout.jsonl"
    heldout_claims = load_jsonl(heldout_path) if heldout_path.exists() else []

    dev_emb_path = PROJECT_ROOT / "results/v2_dev_gemini/query_embeddings.npz"
    heldout_emb_path = PROJECT_ROOT / "results/v2_heldout_gemini/query_embeddings.npz"

    if dev_emb_path.exists() and heldout_emb_path.exists():
        dev_vecs = np.load(str(dev_emb_path), allow_pickle=False)["query_vecs"]
        ho_vecs = np.load(str(heldout_emb_path), allow_pickle=False)["query_vecs"]
        all_claims = dev_claims + heldout_claims
        all_vecs = np.vstack([dev_vecs, ho_vecs])

        print("=== UNIFIED TEXT-LEVEL RETRIEVER ABLATION (top_k=5, n=45: 25 Dev + 20 Held-out) ===")
        res = run_retriever_ablation(all_claims, all_vecs, top_k=5)
        for vname, m in res.items():
            print(
                f"  {vname:30s} | Body Hit@5: {m['body_hit_pct']:5.1f}% ({m['body_hits']:2d}/{m['n']}) "
                f"| Header+Body Hit@5: {m['header_hit_pct']:5.1f}% ({m['header_hits']:2d}/{m['n']}) "
                f"| Avg Context: {m['avg_context_chars']:5d} chars ({m['corpus_pct']:4.1f}% corpus)"
            )
    else:
        print("Waiting for v2_dev_gemini and v2_heldout_gemini query_embeddings.npz to exist.")

    # Print controlled experiment summaries if available
    for tag, folder in [
        ("v2_dev_gemini (n=25)", PROJECT_ROOT / "results/v2_dev_gemini"),
        ("v2_heldout_gemini (n=20)", PROJECT_ROOT / "results/v2_heldout_gemini"),
        ("v2_heldout_gemma (n=20)", PROJECT_ROOT / "results/v2_heldout_gemma"),
    ]:
        summary_file = folder / "experiment_summary.json"
        if not summary_file.exists():
            continue
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        print(f"\n=== {tag} ===")
        for cfg, m in data["metrics"].items():
            print(
                f"  [{cfg:5s}] Acc={m['decision_accuracy_pct']:5.1f}% ({m['correct_decisions']}/{m['n_samples']}) "
                f"CI95={m['decision_accuracy_ci95']} | F1={m['macro_f1']:.3f} | "
                f"FAR={m['far_pct']:5.1f}% ({m['false_approvals_on_deny']}/{m['total_deny']}) CI95={m['far_ci95']} | "
                f"Cite={m['citation_accuracy_pct']:5.1f}% | Lat={m['avg_latency_sec']:.2f}s"
            )


if __name__ == "__main__":
    main()
