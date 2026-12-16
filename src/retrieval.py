"""Chunking, Embedding Cache (policy_embeddings.npz), Dense & Hybrid BM25+Dense Retrieval."""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass
import numpy as np
import pymupdf
from rank_bm25 import BM25Okapi


@dataclass
class PolicyChunk:
    chunk_id: str
    title: str
    text: str


def tokenize_vi(text: str) -> list[str]:
    """Lightweight Vietnamese lexical tokenizer preserving clause numbers (e.g. 03-bvvc, 1.a, 11)."""
    lowered = text.lower()
    return re.findall(r"[0-9a-zA-Zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]+(?:[-.][0-9a-zA-Z]+)*", lowered)


def build_naive_pdf_chunks(
    pdf_path: pathlib.Path,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[PolicyChunk]:
    """Configuration A: Extract raw text from PDF and slice into fixed-length (~500 char) chunks."""
    doc = pymupdf.open(str(pdf_path))
    full_text = "\n".join(page.get_text("text") for page in doc)
    # Collapse excessive blank lines while preserving raw PDF stream flow
    full_text = re.sub(r"\n{3,}", "\n\n", full_text).strip()

    chunks: list[PolicyChunk] = []
    step = max(1, chunk_size - overlap)
    idx = 0
    for start in range(0, len(full_text), step):
        segment = full_text[start : start + chunk_size].strip()
        if not segment:
            continue
        idx += 1
        chunks.append(
            PolicyChunk(
                chunk_id=f"NAIVE-{idx:03d}",
                title=f"Đoạn cắt cố định #{idx} (ký tự {start}–{start + len(segment)})",
                text=segment,
            )
        )
        if start + chunk_size >= len(full_text):
            break
    return chunks


def build_structured_md_chunks(md_path: pathlib.Path) -> list[PolicyChunk]:
    """Configuration B: Parse clean Markdown by legal structure (Phần I, Điều 1..15, Phụ lục 01..04).

    Long articles (such as Điều 11 with 15 sub-clauses) are split cleanly by Khoản groups while
    prepending the parent Điều header to every sub-chunk so legal hierarchy is never lost.
    """
    raw_md = md_path.read_text(encoding="utf-8")
    lines = raw_md.splitlines()

    sections: list[tuple[str, list[str]]] = []
    current_part = ""
    current_heading = "Thông tin chung Quy tắc"
    current_buf: list[str] = []

    for line in lines:
        if line.startswith("## PHẦN "):
            if current_buf and any(x.strip() for x in current_buf):
                sections.append((current_heading, current_buf))
                current_buf = []
            current_part = line.lstrip("# ").strip()
            current_heading = current_part
        elif line.startswith("### "):
            if current_buf and any(x.strip() for x in current_buf):
                sections.append((current_heading, current_buf))
                current_buf = []
            sub_title = line.lstrip("# ").strip()
            current_heading = f"{current_part} | {sub_title}" if current_part else sub_title
        else:
            current_buf.append(line)

    if current_buf and any(x.strip() for x in current_buf):
        sections.append((current_heading, current_buf))

    structured_chunks: list[PolicyChunk] = []
    idx = 0
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body or body == "---":
            continue

        # Keep most Điều / Phụ lục intact; if an article exceeds 3,200 chars (e.g. Điều 11),
        # split cleanly at numbered Khoản boundaries while keeping the parent Điều header attached!
        if len(body) <= 3200:
            idx += 1
            structured_chunks.append(
                PolicyChunk(
                    chunk_id=f"STRUCT-{idx:02d}",
                    title=heading,
                    text=f"[{heading}]\n{body}",
                )
            )
        else:
            # Group numbered sub-clauses into ~1,800-char coherent legal blocks
            clause_blocks = re.split(r"\n(?=\d+\.\s+\*\*Khoản\s+)", body)
            acc: list[str] = []
            acc_len = 0
            part_no = 0
            for block in clause_blocks:
                if acc and acc_len + len(block) > 1900:
                    idx += 1
                    part_no += 1
                    joined = "\n".join(acc).strip()
                    structured_chunks.append(
                        PolicyChunk(
                            chunk_id=f"STRUCT-{idx:02d}",
                            title=f"{heading} (Nhóm khoản {part_no})",
                            text=f"[{heading} - Nhóm khoản {part_no}]\n{joined}",
                        )
                    )
                    acc = [block]
                    acc_len = len(block)
                else:
                    acc.append(block)
                    acc_len += len(block)
            if acc:
                idx += 1
                part_no += 1
                joined = "\n".join(acc).strip()
                structured_chunks.append(
                    PolicyChunk(
                        chunk_id=f"STRUCT-{idx:02d}",
                        title=f"{heading} (Nhóm khoản {part_no})",
                        text=f"[{heading} - Nhóm khoản {part_no}]\n{joined}",
                    )
                )

    return structured_chunks


def embed_texts_gemini(
    client,
    texts: list[str],
    embed_model: str = "gemini-embedding-001",
    batch_size: int = 20,
) -> np.ndarray:
    """Compute L2-normalized dense embeddings via google-genai SDK with retry."""
    import time

    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        for attempt in range(1, 5):
            try:
                resp = client.models.embed_content(
                    model=embed_model,
                    contents=batch,
                )
                for emb in resp.embeddings:
                    vectors.append(list(emb.values))
                break
            except Exception as exc:
                if attempt == 4:
                    raise
                time.sleep(5.0 * attempt)

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def load_or_create_policy_embeddings(
    client,
    cache_path: pathlib.Path,
    naive_chunks: list[PolicyChunk],
    structured_chunks: list[PolicyChunk],
    embed_model: str = "gemini-embedding-001",
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached policy vectors from policy_embeddings.npz or generate & cache on first run."""
    naive_texts = [c.text for c in naive_chunks]
    struct_texts = [c.text for c in structured_chunks]

    if cache_path.exists():
        data = np.load(str(cache_path), allow_pickle=False)
        if (
            "naive_vecs" in data
            and "struct_vecs" in data
            and data["naive_vecs"].shape[0] == len(naive_texts)
            and data["struct_vecs"].shape[0] == len(struct_texts)
        ):
            return data["naive_vecs"], data["struct_vecs"]

    naive_vecs = embed_texts_gemini(client, naive_texts, embed_model=embed_model)
    struct_vecs = embed_texts_gemini(client, struct_texts, embed_model=embed_model)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(cache_path),
        naive_vecs=naive_vecs,
        struct_vecs=struct_vecs,
    )
    return naive_vecs, struct_vecs


class DenseRetriever:
    """Configuration A Retriever: Dense Cosine Similarity over fixed-length chunks."""

    def __init__(self, chunks: list[PolicyChunk], chunk_vecs: np.ndarray):
        self.chunks = chunks
        self.chunk_vecs = chunk_vecs

    def retrieve(self, query_vec: np.ndarray, top_k: int = 4) -> list[PolicyChunk]:
        scores = self.chunk_vecs @ query_vec.reshape(-1)
        top_indices = np.argsort(-scores)[:top_k]
        return [self.chunks[int(i)] for i in top_indices]


class HybridStructureRetriever:
    """Configuration B Retriever: Structure-Aware chunks + BM25 + Dense Reciprocal Rank Fusion."""

    def __init__(self, chunks: list[PolicyChunk], chunk_vecs: np.ndarray):
        self.chunks = chunks
        self.chunk_vecs = chunk_vecs
        tokenized_corpus = [tokenize_vi(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(
        self,
        query_text: str,
        query_vec: np.ndarray,
        top_k: int = 5,
        rrf_k: int = 30,
        bm25_weight: float = 0.45,
        dense_weight: float = 0.55,
    ) -> list[PolicyChunk]:
        dense_scores = self.chunk_vecs @ query_vec.reshape(-1)
        dense_order = np.argsort(-dense_scores)
        dense_ranks = {int(doc_idx): rank for rank, doc_idx in enumerate(dense_order, start=1)}

        bm25_scores = self.bm25.get_scores(tokenize_vi(query_text))
        bm25_order = np.argsort(-bm25_scores)
        bm25_ranks = {int(doc_idx): rank for rank, doc_idx in enumerate(bm25_order, start=1)}

        fused_scores: list[tuple[float, int]] = []
        for idx in range(len(self.chunks)):
            score = (
                dense_weight / (rrf_k + dense_ranks[idx])
                + bm25_weight / (rrf_k + bm25_ranks[idx])
            )
            fused_scores.append((score, idx))

        fused_scores.sort(key=lambda x: x[0], reverse=True)
        return [self.chunks[idx] for _, idx in fused_scores[:top_k]]
