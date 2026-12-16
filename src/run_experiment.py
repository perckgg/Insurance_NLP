"""Controlled CLI Runner for the Insurance NLP Experiment (6 Configurations).

Configurations:
  0     : Closed-Book LLM (no policy context; tests parametric knowledge only)
  A     : Naive RAG (fixed 500-char PDF chunks + Dense Top-5, unified prompt, decision-first)
  B     : Structure-Aware Hybrid RAG (structured MD + BM25/Dense RRF Top-5, unified prompt, decision-first)
  B_COT : Structure-Aware Hybrid RAG (same Top-5 & unified prompt as B, reasoning-first schema ablation)
  FC    : Full-Context LLM (entire ~34K-char policy MD in prompt, unified prompt, reasoning-first)
  C     : Non-RAG Neuro-Symbolic (leak-free LLM Structured Extraction + frozen Python Deterministic Rule Engine)

Usage:
  python -m src.run_experiment --self-test
  python -m src.run_experiment --configs 0 A B B_COT FC C --benchmark data/claims_benchmark.jsonl --output-dir results/v2_dev_gemini
  python -m src.run_experiment --configs 0 A B B_COT FC C --benchmark data/claims_heldout.jsonl --output-dir results/v2_heldout_gemini
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from src.metrics import (
    CONFIG_ORDER,
    compute_config_metrics,
    format_latex_summary,
    format_markdown_summary,
    is_citation_accurate,
)
from src.retrieval import (
    DenseRetriever,
    HybridStructureRetriever,
    build_naive_pdf_chunks,
    build_structured_md_chunks,
    embed_texts_gemini,
    load_or_create_policy_embeddings,
)
from src.rule_engine import evaluate_claim_rules
from src.schemas import (
    ClaimExtractionSchema,
    RAGDecisionOrderOnly,
    RAGDecisionOutput,
    RAGDecisionReasoningFirst,
)


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_PDF_PATH = DATA_DIR / "quy_tac_bao_hiem_oto_baoviet.pdf"
DEFAULT_MD_PATH = DATA_DIR / "quy_tac_bao_hiem_oto_baoviet.md"
DEFAULT_BENCHMARK_PATH = DATA_DIR / "claims_benchmark.jsonl"
DEFAULT_EMBED_CACHE = DATA_DIR / "policy_embeddings.npz"


# Controlled unified prompt shared identically by Configs A, B, B_COT, and FC
# (eliminates prompt-quality confounding across retrieval & full-context baselines).
PROMPT_RAG_UNIFIED = """Bạn là Chuyên gia Thẩm định Bồi thường Bảo hiểm Xe cơ giới.
Nhiệm vụ của bạn là đối chiếu [Thông tin đơn bảo hiểm] và [Tường trình sự cố] với văn bản Quy tắc bảo hiểm được cung cấp dưới đây để đưa ra phán quyết chính xác.

QUY TẮC XÉT DUYỆT:
1. Chỉ căn cứ vào nội dung các Điều, Khoản và Phụ lục trong văn bản quy tắc bên dưới; kiểm tra kỹ phạm vi bảo hiểm, điều khoản loại trừ, thời hạn yêu cầu bồi thường, mức khấu trừ cơ bản/phụ lục và chế tài giảm trừ.
2. Phân loại hồ sơ vào đúng 1 trong 3 nhãn:
   - DENY: Vi phạm điều khoản loại trừ, quá thời hạn theo quy tắc, vượt giới hạn số lần bồi thường của phụ lục, hoặc số tiền bồi thường sau giảm trừ không vượt quá mức khấu trừ áp dụng.
   - NEED_REVIEW: Thiếu thông tin hoặc chứng từ pháp lý bắt buộc (giấy tờ xe/GPLX, xác nhận cơ quan chức năng khi quy tắc yêu cầu, báo giá sửa chữa, chưa giám định hiện trường/kỹ thuật, hoặc chưa đối soát tình trạng đóng phí).
   - APPROVE: Thuộc phạm vi bảo hiểm, đầy đủ điều kiện pháp lý và chứng từ hợp lệ, không vi phạm loại trừ và số tiền bồi thường thực nhận sau giảm trừ và khấu trừ lớn hơn 0 VNĐ.
3. Trong trường `cited_clauses`, liệt kê chính xác số Điều, Khoản hoặc mã Phụ lục quyết định phán quyết theo định dạng chuẩn ("Khoản <số> Điều <số>", "Điều <số>", hoặc "Phụ lục <mã>").

=== VĂN BẢN QUY TẮC BẢO HIỂM ===
{context}

=== HỒ SƠ YÊU CẦU BỒI THƯỜNG ===
[Thông tin đơn bảo hiểm]: {policy_info}
[Tường trình sự cố]: {narrative}

Hãy phân tích cẩn trọng và xuất JSON theo đúng schema quy định."""


# Config 0 (Closed-Book): exact same decision rubric as PROMPT_RAG_UNIFIED, without any policy context.
PROMPT_CLOSED_BOOK = """Bạn là Chuyên gia Thẩm định Bồi thường Bảo hiểm Xe cơ giới tại Việt Nam.
Dựa trên kiến thức sẵn có của bạn về Quy tắc Bảo hiểm tự nguyện vật chất xe ô tô (Bảo Việt), hãy đối chiếu [Thông tin đơn bảo hiểm] và [Tường trình sự cố] dưới đây để đưa ra phán quyết.

QUY TẮC XÉT DUYỆT:
1. Kiểm tra phạm vi bảo hiểm, các điều khoản loại trừ, thời hạn yêu cầu bồi thường, mức khấu trừ cơ bản/phụ lục và chế tài giảm trừ.
2. Phân loại hồ sơ vào đúng 1 trong 3 nhãn:
   - DENY: Vi phạm điều khoản loại trừ, quá thời hạn theo quy tắc, vượt giới hạn số lần bồi thường của phụ lục, hoặc số tiền bồi thường sau giảm trừ không vượt quá mức khấu trừ áp dụng.
   - NEED_REVIEW: Thiếu thông tin hoặc chứng từ pháp lý bắt buộc (giấy tờ xe/GPLX, xác nhận cơ quan chức năng khi quy tắc yêu cầu, báo giá sửa chữa, chưa giám định hiện trường/kỹ thuật, hoặc chưa đối soát tình trạng đóng phí).
   - APPROVE: Thuộc phạm vi bảo hiểm, đầy đủ điều kiện pháp lý và chứng từ hợp lệ, không vi phạm loại trừ và số tiền bồi thường thực nhận sau giảm trừ và khấu trừ lớn hơn 0 VNĐ.
3. Trong trường `cited_clauses`, liệt kê chính xác số Điều, Khoản hoặc mã Phụ lục quyết định phán quyết theo định dạng chuẩn ("Khoản <số> Điều <số>", "Điều <số>", hoặc "Phụ lục <mã>").

=== HỒ SƠ YÊU CẦU BỒI THƯỜNG ===
[Thông tin đơn bảo hiểm]: {policy_info}
[Tường trình sự cố]: {narrative}

Hãy phân tích cẩn trọng và xuất JSON theo đúng schema quy định."""


# Config C (Non-RAG): clean, leak-free factual extraction prompt with ZERO test-case hints.
PROMPT_CONFIG_C_EXTRACTION = """Bạn là hệ thống Trích xuất Thông tin Nghiệp vụ Bảo hiểm (Insurance Information Extraction).
Hãy đọc [Thông tin đơn bảo hiểm] và [Tường trình sự cố] bên dưới và trích xuất các dữ kiện thực tế theo đúng schema `ClaimExtractionSchema`.

NGUYÊN TẮC TRÍCH XUẤT:
1. Chỉ trích xuất các dữ kiện và con số thô có trong văn bản; tuyệt đối không tự suy đoán thông tin không được nêu và không tự tính toán phần trăm hay số tiền bồi thường.
2. Nếu một thông tin hoặc chứng từ bắt buộc đang thiếu, chưa nộp hoặc chưa được giám định/đối soát xác nhận, hãy gán `null` hoặc giá trị trạng thái thiếu tương ứng trong schema.
3. Gán chính xác giá trị enum và kiểu dữ liệu theo mô tả từng trường trong schema.

=== DỮ LIỆU ĐẦU VÀO ===
[Thông tin đơn bảo hiểm]: {policy_info}
[Tường trình sự cố]: {narrative}"""


def make_genai_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=120_000),
    )


def call_gemini_structured(
    client: genai.Client,
    model_name: str,
    fallback_model: str | None,
    prompt: str,
    schema_cls: Any,
    thinking_level: str | None = None,
    max_retries: int = 5,
) -> tuple[Any, float, str]:
    """Call Gemini/Gemma with temperature=0.0 and Pydantic structured JSON output + 429/timeout backoff."""
    active_model = model_name
    active_client = client
    last_err: Exception | None = None

    gen_cfg_kwargs: dict[str, Any] = {
        "temperature": 0.0,
        "response_mime_type": "application/json",
        "response_schema": schema_cls,
    }
    if thinking_level:
        gen_cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            response = active_client.models.generate_content(
                model=active_model,
                contents=prompt,
                config=types.GenerateContentConfig(**gen_cfg_kwargs),
            )
            elapsed = time.perf_counter() - t0
            if getattr(response, "parsed", None) is not None:
                return response.parsed, elapsed, active_model
            raw_text = (response.text or "{}").strip()
            if "{" in raw_text and "}" in raw_text:
                raw_text = raw_text[raw_text.find("{") : raw_text.rfind("}") + 1]
            return schema_cls.model_validate_json(raw_text), elapsed, active_model
        except Exception as exc:
            last_err = exc
            err_msg = str(exc)
            is_rate_limit = (
                "429" in err_msg
                or "RESOURCE_EXHAUSTED" in err_msg.upper()
                or "503" in err_msg
                or "504" in err_msg
                or "DEADLINE_EXCEEDED" in err_msg.upper()
            )
            is_not_found = "404" in err_msg or "NOT_FOUND" in err_msg.upper()

            if is_not_found and fallback_model and active_model != fallback_model:
                print(
                    f"  [WARN] Model '{active_model}' not found (404). Switching to fallback '{fallback_model}'..."
                )
                active_model = fallback_model
                continue

            wait_sec = (8.0 * attempt) if is_rate_limit else (3.5 * attempt)
            print(
                f"  [RETRY {attempt}/{max_retries}] Error on {active_model}: {err_msg[:140]} -> waiting {wait_sec:.1f}s"
            )
            time.sleep(wait_sec)
            fresh_key = resolve_api_key()
            if fresh_key:
                active_client = make_genai_client(fresh_key)

    raise RuntimeError(f"Failed after {max_retries} attempts. Last error: {last_err}")


def load_benchmark(path: pathlib.Path, limit: int | None = None) -> list[dict[str, Any]]:
    items = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return items[:limit] if limit else items


def run_self_test() -> None:
    """Offline sanity test verifying chunkers, schemas, metrics, and frozen Rule Engine (0 API calls)."""
    print("=== RUNNING OFFLINE SELF-TEST (0 API CALLS) ===")
    naive_chunks = build_naive_pdf_chunks(DEFAULT_PDF_PATH, chunk_size=500, overlap=50)
    struct_chunks = build_structured_md_chunks(DEFAULT_MD_PATH)
    claims = load_benchmark(DEFAULT_BENCHMARK_PATH)
    n_fields = len(ClaimExtractionSchema.model_fields)
    print(f"1. Naive PDF chunks (~500 chars) : {len(naive_chunks)} chunks")
    print(f"2. Structure-Aware MD chunks     : {len(struct_chunks)} chunks")
    print(f"3. Dev benchmark claims loaded   : {len(claims)} claims")
    print(f"4. ClaimExtractionSchema fields  : {n_fields} fields")
    assert n_fields == 19, f"Expected 19 fields, found {n_fields}"

    test_cases = [
        (
            "Valid Hydrostatic Lock with 03-BVVC & NO restart -> APPROVE",
            ClaimExtractionSchema(
                policy_active_at_incident=True,
                deductible_vnd=500_000,
                has_endorsement_03_flood=True,
                peril_type="WATER_FLOOD_ENGINE",
                attempted_engine_restart_in_water=False,
                driver_license_status="VALID",
                vehicle_inspection_status="VALID",
                alcohol_or_drug_violation=False,
                estimated_repair_cost_vnd=28_000_000,
            ),
            "APPROVE",
        ),
        (
            "Trap Hydrostatic Lock with 03-BVVC BUT restarted engine -> DENY",
            ClaimExtractionSchema(
                policy_active_at_incident=True,
                deductible_vnd=500_000,
                has_endorsement_03_flood=True,
                peril_type="WATER_FLOOD_ENGINE",
                attempted_engine_restart_in_water=True,
                driver_license_status="VALID",
                vehicle_inspection_status="VALID",
                alcohol_or_drug_violation=False,
                estimated_repair_cost_vnd=62_000_000,
            ),
            "DENY",
        ),
        (
            "Trap Damage 1.45M <= 2.0M Deductible -> DENY",
            ClaimExtractionSchema(
                policy_active_at_incident=True,
                deductible_vnd=2_000_000,
                peril_type="COLLISION_OR_EXTERNAL_IMPACT",
                driver_license_status="VALID",
                vehicle_inspection_status="VALID",
                alcohol_or_drug_violation=False,
                estimated_repair_cost_vnd=1_450_000,
            ),
            "DENY",
        ),
        (
            "Part theft with 04-BVVC but missing police confirmation -> NEED_REVIEW",
            ClaimExtractionSchema(
                policy_active_at_incident=True,
                deductible_vnd=500_000,
                has_endorsement_04_theft=True,
                prior_part_theft_claims_in_period=0,
                peril_type="PART_THEFT",
                driver_license_status="VALID",
                vehicle_inspection_status="VALID",
                supporting_evidence_status="MISSING_REQUIRED_POLICE_CONFIRMATION",
                estimated_repair_cost_vnd=9_800_000,
            ),
            "NEED_REVIEW",
        ),
    ]

    for desc, schema_obj, expected in test_cases:
        res = evaluate_claim_rules(schema_obj)
        assert res.decision == expected, f"Expected {expected}, got {res.decision}"
        print(f"   [PASS] {desc} -> {res.decision} | Citations: {res.cited_clauses}")

    print("=== ALL OFFLINE SELF-TESTS PASSED SUCCESSFULLY ===")


def resolve_api_key() -> str | None:
    """Resolve GEMINI_API_KEY from environment or local .env / .env.txt files."""
    env_val = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if env_val and env_val.strip():
        return env_val.strip()

    candidate_files = [
        PROJECT_ROOT / ".env",
        PROJECT_ROOT / ".env.txt",
        PROJECT_ROOT.parent / ".env",
        PROJECT_ROOT.parent / ".env.txt",
    ]
    for env_path in candidate_files:
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                k_clean = k.strip().lstrip("$").replace("env:", "").strip().upper()
                v_clean = v.strip().strip('"').strip("'").strip()
                if k_clean in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "API_KEY") and v_clean:
                    return v_clean
            elif line.startswith("AIza"):
                return line.strip('"').strip("'").strip()
    return None


def list_available_models(client: genai.Client) -> None:
    print("=== AVAILABLE GEMINI/GEMMA MODELS ON CURRENT API KEY ===")
    for m in client.models.list():
        name = getattr(m, "name", "")
        if any(k in name.lower() for k in ("gemini", "gemma", "embed")):
            print(f" - {name}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)

    parser = argparse.ArgumentParser(
        description="Run Controlled 6-Configuration NLP Experiment for Vietnamese Motor Insurance Claims"
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["0", "A", "B", "B_COT", "FC", "C"],
        choices=CONFIG_ORDER,
        help="Configurations to run (default: 0 A B B_COT FC C)",
    )
    parser.add_argument(
        "--benchmark",
        default=str(DEFAULT_BENCHMARK_PATH),
        help="Path to claims JSONL file (default: data/claims_benchmark.jsonl)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Controlled top-k chunks for BOTH Config A and Config B/B_COT (default: 5)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        help="Primary model ID (default: gemini-3.5-flash-lite)",
    )
    parser.add_argument(
        "--fallback-model",
        default=os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash"),
        help="Fallback model ID if primary returns 404",
    )
    parser.add_argument(
        "--embed-model",
        default=os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
        help="Embedding model ID (default: gemini-embedding-001)",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=2.0,
        help="Delay in seconds between LLM requests (default: 2.0)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of claims to run for quick smoke test",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing checkpoint and re-run all selected configurations from scratch",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline deterministic unit tests without calling Gemini API",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available Gemini/Gemma models for GEMINI_API_KEY and exit",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Custom output directory for checkpoints and results (default: results/)",
    )
    parser.add_argument(
        "--thinking-level",
        default=None,
        choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"],
        help="Optional ThinkingLevel for Gemini 3+/Gemma 4 models (e.g. MINIMAL)",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    api_key = resolve_api_key()
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY not found in environment or .env / .env.txt.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = make_genai_client(api_key)

    if args.list_models:
        list_available_models(client)
        return

    out_dir = pathlib.Path(args.output_dir).resolve() if args.output_dir else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmark_path = pathlib.Path(args.benchmark)
    if not benchmark_path.is_absolute():
        benchmark_path = (PROJECT_ROOT / benchmark_path).resolve()
    claims = load_benchmark(benchmark_path, limit=args.limit)
    print(f"Loaded {len(claims)} claims from {benchmark_path.name} (top_k={args.top_k})")

    full_policy_md = DEFAULT_MD_PATH.read_text(encoding="utf-8").strip()

    dense_retriever: DenseRetriever | None = None
    hybrid_retriever: HybridStructureRetriever | None = None
    narrative_query_vecs: np.ndarray | None = None
    embed_latency_per_claim = 0.0

    needs_retrieval = any(c in args.configs for c in ("A", "B", "B_ORD", "B_COT"))
    if needs_retrieval:
        naive_chunks = build_naive_pdf_chunks(DEFAULT_PDF_PATH, chunk_size=500, overlap=50)
        struct_chunks = build_structured_md_chunks(DEFAULT_MD_PATH)
        print(
            f"Policy chunks -> Naive PDF: {len(naive_chunks)} | Structured MD: {len(struct_chunks)}"
        )
        naive_vecs, struct_vecs = load_or_create_policy_embeddings(
            client=client,
            cache_path=DEFAULT_EMBED_CACHE,
            naive_chunks=naive_chunks,
            structured_chunks=struct_chunks,
            embed_model=args.embed_model,
        )
        dense_retriever = DenseRetriever(naive_chunks, naive_vecs)
        hybrid_retriever = HybridStructureRetriever(struct_chunks, struct_vecs)

        # Controlled query: BOTH Config A and Config B receive the exact same claim narrative query!
        narrative_query_texts = [c["narrative"] for c in claims]
        t_q = time.perf_counter()
        narrative_query_vecs = embed_texts_gemini(
            client=client,
            texts=narrative_query_texts,
            embed_model=args.embed_model,
        )
        embed_latency_per_claim = (time.perf_counter() - t_q) / max(1, len(claims))

        # Cache claim query embeddings alongside outputs for offline Retriever ablation!
        np.savez_compressed(
            str(out_dir / "query_embeddings.npz"),
            claim_ids=np.array([c["id"] for c in claims]),
            query_vecs=narrative_query_vecs,
        )

    checkpoint_path = out_dir / "checkpoint_predictions.jsonl"
    existing_records: dict[tuple[str, str], dict[str, Any]] = {}
    if checkpoint_path.exists() and not args.no_resume:
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_records[(rec["config"], rec["claim_id"])] = rec
        if existing_records:
            print(f"Resuming from checkpoint with {len(existing_records)} completed predictions.")
    elif checkpoint_path.exists() and args.no_resume:
        checkpoint_path.unlink()

    all_results_by_cfg: dict[str, list[dict[str, Any]]] = {cfg: [] for cfg in args.configs}

    for cfg in args.configs:
        print(f"\n==================== RUNNING CONFIGURATION {cfg} ====================")
        for idx, claim in enumerate(claims):
            cid = claim["id"]
            if (cfg, cid) in existing_records:
                rec = existing_records[(cfg, cid)]
                all_results_by_cfg[cfg].append(rec)
                print(
                    f"[{cfg}] {cid} (cached) -> Pred: {rec['predicted_label']} | Gold: {rec['expected_label']}"
                )
                continue

            extra_payload: dict[str, Any] = {}

            if cfg == "0":
                prompt = PROMPT_CLOSED_BOOK.format(
                    policy_info=claim["policy_info"],
                    narrative=claim["narrative"],
                )
                parsed, llm_sec, used_model = call_gemini_structured(
                    client=client,
                    model_name=args.model,
                    fallback_model=args.fallback_model,
                    prompt=prompt,
                    schema_cls=RAGDecisionReasoningFirst,
                    thinking_level=args.thinking_level,
                )
                pred_label = parsed.decision
                cited_clauses = parsed.cited_clauses
                reasoning = parsed.reasoning
                total_latency = llm_sec
                extra_payload["retrieved_chunks"] = []

            elif cfg == "A":
                assert dense_retriever is not None and narrative_query_vecs is not None
                t_ret0 = time.perf_counter()
                top_chunks = dense_retriever.retrieve(narrative_query_vecs[idx], top_k=args.top_k)
                ret_sec = time.perf_counter() - t_ret0
                context_str = "\n\n---\n\n".join(f"[{c.chunk_id}] {c.text}" for c in top_chunks)
                prompt = PROMPT_RAG_UNIFIED.format(
                    context=context_str,
                    policy_info=claim["policy_info"],
                    narrative=claim["narrative"],
                )
                parsed, llm_sec, used_model = call_gemini_structured(
                    client=client,
                    model_name=args.model,
                    fallback_model=args.fallback_model,
                    prompt=prompt,
                    schema_cls=RAGDecisionOutput,
                    thinking_level=args.thinking_level,
                )
                pred_label = parsed.decision
                cited_clauses = parsed.cited_clauses
                reasoning = parsed.reasoning
                total_latency = embed_latency_per_claim + ret_sec + llm_sec
                extra_payload["retrieved_chunks"] = [c.chunk_id for c in top_chunks]

            elif cfg in ("B", "B_ORD", "B_COT"):
                assert hybrid_retriever is not None and narrative_query_vecs is not None
                t_ret0 = time.perf_counter()
                top_chunks = hybrid_retriever.retrieve(
                    query_text=claim["narrative"],
                    query_vec=narrative_query_vecs[idx],
                    top_k=args.top_k,
                )
                ret_sec = time.perf_counter() - t_ret0
                context_str = "\n\n====================\n\n".join(c.text for c in top_chunks)
                prompt = PROMPT_RAG_UNIFIED.format(
                    context=context_str,
                    policy_info=claim["policy_info"],
                    narrative=claim["narrative"],
                )
                if cfg == "B":
                    schema_cls = RAGDecisionOutput
                elif cfg == "B_ORD":
                    schema_cls = RAGDecisionOrderOnly
                else:
                    schema_cls = RAGDecisionReasoningFirst
                parsed, llm_sec, used_model = call_gemini_structured(
                    client=client,
                    model_name=args.model,
                    fallback_model=args.fallback_model,
                    prompt=prompt,
                    schema_cls=schema_cls,
                    thinking_level=args.thinking_level,
                )
                pred_label = parsed.decision
                cited_clauses = parsed.cited_clauses
                reasoning = parsed.reasoning
                total_latency = embed_latency_per_claim + ret_sec + llm_sec
                extra_payload["retrieved_chunks"] = [c.chunk_id for c in top_chunks]

            elif cfg == "FC":
                prompt = PROMPT_RAG_UNIFIED.format(
                    context=full_policy_md,
                    policy_info=claim["policy_info"],
                    narrative=claim["narrative"],
                )
                parsed, llm_sec, used_model = call_gemini_structured(
                    client=client,
                    model_name=args.model,
                    fallback_model=args.fallback_model,
                    prompt=prompt,
                    schema_cls=RAGDecisionReasoningFirst,
                    thinking_level=args.thinking_level,
                )
                pred_label = parsed.decision
                cited_clauses = parsed.cited_clauses
                reasoning = parsed.reasoning
                total_latency = llm_sec
                extra_payload["retrieved_chunks"] = ["FULL_POLICY_MD"]

            elif cfg == "C":
                prompt = PROMPT_CONFIG_C_EXTRACTION.format(
                    policy_info=claim["policy_info"],
                    narrative=claim["narrative"],
                )
                extracted_facts, llm_sec, used_model = call_gemini_structured(
                    client=client,
                    model_name=args.model,
                    fallback_model=args.fallback_model,
                    prompt=prompt,
                    schema_cls=ClaimExtractionSchema,
                    thinking_level=args.thinking_level,
                )
                t_rule0 = time.perf_counter()
                rule_out = evaluate_claim_rules(extracted_facts)
                rule_sec = time.perf_counter() - t_rule0

                pred_label = rule_out.decision
                cited_clauses = rule_out.cited_clauses
                reasoning = rule_out.reasoning
                total_latency = llm_sec + rule_sec
                extra_payload["extracted_json"] = extracted_facts.model_dump()
                extra_payload["estimated_payout_vnd"] = rule_out.estimated_payout_vnd

            else:
                raise ValueError(f"Unsupported config: {cfg}")

            cit_ok = is_citation_accurate(
                predicted_clauses=cited_clauses,
                primary_clause=claim["primary_clause"],
                expected_citations=claim["expected_citations"],
            )

            rec = {
                "config": cfg,
                "claim_id": cid,
                "scenario_tag": claim["scenario_tag"],
                "expected_label": claim["expected_label"],
                "predicted_label": pred_label,
                "decision_correct": pred_label == claim["expected_label"],
                "primary_clause": claim["primary_clause"],
                "expected_citations": claim["expected_citations"],
                "predicted_citations": cited_clauses,
                "citation_correct": cit_ok,
                "latency_sec": round(total_latency, 4),
                "model_used": used_model,
                "reasoning": reasoning,
                **extra_payload,
            }
            all_results_by_cfg[cfg].append(rec)
            with checkpoint_path.open("a", encoding="utf-8") as ck_f:
                ck_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            status_icon = "OK" if rec["decision_correct"] else "ERR"
            print(
                f"[{cfg}] {cid} ({status_icon}) -> Pred: {pred_label:11s} | Gold: {claim['expected_label']:11s} | "
                f"CiteOK: {str(cit_ok):5s} | {total_latency:.2f}s | {cited_clauses}"
            )
            if args.sleep > 0:
                time.sleep(args.sleep)

    summary_by_cfg: dict[str, dict[str, Any]] = {}
    for cfg, recs in all_results_by_cfg.items():
        summary_by_cfg[cfg] = compute_config_metrics(recs)

    md_table = format_markdown_summary(summary_by_cfg)
    latex_table = format_latex_summary(summary_by_cfg)

    print("\n==================== SUMMARY METRICS ====================")
    print(md_table)

    (out_dir / "experiment_summary.json").write_text(
        json.dumps(
            {"metrics": summary_by_cfg, "predictions": all_results_by_cfg},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "summary_table.md").write_text(md_table + "\n", encoding="utf-8")
    (out_dir / "summary_table.tex").write_text(latex_table + "\n", encoding="utf-8")

    csv_path = out_dir / "detailed_predictions.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "config",
            "claim_id",
            "scenario_tag",
            "expected_label",
            "predicted_label",
            "decision_correct",
            "primary_clause",
            "predicted_citations",
            "citation_correct",
            "latency_sec",
            "reasoning",
        ])
        for cfg in args.configs:
            for r in all_results_by_cfg[cfg]:
                writer.writerow([
                    r["config"],
                    r["claim_id"],
                    r["scenario_tag"],
                    r["expected_label"],
                    r["predicted_label"],
                    r["decision_correct"],
                    r["primary_clause"],
                    "; ".join(r["predicted_citations"]),
                    r["citation_correct"],
                    r["latency_sec"],
                    r["reasoning"],
                ])

    print(f"\nSaved detailed outputs to: {out_dir}")


if __name__ == "__main__":
    main()
