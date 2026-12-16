"""Main CLI Runner for the 3-Configuration Insurance NLP Mini-Experiment.

Usage examples:
  # 1. Verify available models on your GEMINI_API_KEY:
  python -m src.run_experiment --list-models

  # 2. Run offline deterministic unit check on Rule Engine (0 API calls):
  python -m src.run_experiment --self-test

  # 3. Run full 3-configuration experiment on 25 benchmark claims (~75 LLM calls, ~6 mins on Free Tier):
  python -m src.run_experiment --configs A B C

  # 4. Run on a small subset (e.g. first 3 claims) to smoke-test API key quickly:
  python -m src.run_experiment --limit 3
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
from src.schemas import ClaimExtractionSchema, RAGDecisionOutput


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_PDF_PATH = DATA_DIR / "quy_tac_bao_hiem_oto_baoviet.pdf"
DEFAULT_MD_PATH = DATA_DIR / "quy_tac_bao_hiem_oto_baoviet.md"
DEFAULT_BENCHMARK_PATH = DATA_DIR / "claims_benchmark.jsonl"
DEFAULT_EMBED_CACHE = DATA_DIR / "policy_embeddings.npz"


PROMPT_CONFIG_A = """Bạn là chuyên viên xét duyệt bồi thường bảo hiểm vật chất xe ô tô.
Dựa trên các đoạn trích Quy tắc bảo hiểm được truy xuất dưới đây, hãy đưa ra phán quyết cho hồ sơ yêu cầu bồi thường gồm 1 trong 3 nhãn:
- APPROVE: Hồ sơ thuộc phạm vi bảo hiểm, đủ điều kiện hợp lệ và chi phí sửa chữa vượt mức khấu trừ.
- DENY: Hồ sơ vi phạm điều khoản loại trừ, quá thời hạn nộp hồ sơ, hoặc chi phí thiệt hại nhỏ hơn hoặc bằng mức khấu trừ.
- NEED_REVIEW: Hồ sơ thiếu thông tin/chứng từ bắt buộc hoặc chưa giám định xác minh xong, cần chuyển thẩm định viên.

=== CÁC ĐOẠN TRÍCH QUY TẮC BẢO HIỂM TRUY XUẤT ĐƯỢC ===
{context}

=== HỒ SƠ YÊU CẦU BỒI THƯỜNG ===
[Thông tin đơn bảo hiểm]: {policy_info}
[Tường trình sự cố]: {narrative}

Hãy trả về kết quả JSON theo đúng schema quy định."""


PROMPT_CONFIG_B = """Bạn là Chuyên gia Thẩm định Bồi thường Bảo hiểm Xe cơ giới.
Nhiệm vụ của bạn là đối chiếu chặt chẽ [Thông tin đơn bảo hiểm] và [Tường trình sự cố] với các Điều, Khoản và Phụ lục Quy tắc bảo hiểm được truy xuất dưới đây để đưa ra phán quyết chính xác.

QUY TẮC XÉT DUYỆT BẮT BUỘC:
1. Chỉ căn cứ vào nội dung các Điều, Khoản và Phụ lục xuất hiện trong phần văn bản truy xuất bên dưới; kiểm tra kỹ mọi điều kiện tham chiếu chéo giữa phạm vi bảo hiểm, các khoản loại trừ, thời hạn yêu cầu bồi thường, mức khấu trừ, chế tài giảm trừ và điều kiện riêng của từng Phụ lục bổ sung.
2. Phân biệt rõ 3 nhãn phán quyết:
   - DENY: Hồ sơ vi phạm điều khoản loại trừ, quá thời hạn nộp hồ sơ theo quy tắc, vượt giới hạn số lần bồi thường của phụ lục, hoặc tổng chi phí thiệt hại nhỏ hơn hoặc bằng mức khấu trừ áp dụng.
   - NEED_REVIEW: Hồ sơ thiếu thông tin/chứng từ pháp lý bắt buộc (chưa cung cấp GPLX/đăng kiểm, thiếu xác nhận của Công an khi quy tắc bắt buộc, chưa có báo giá chi phí sửa chữa, tự ý sửa xe xong trước khi giám định làm mất hiện trường, chưa đối soát được phí đóng phân kỳ, hoặc chưa tháo rã giám định kỹ thuật khi lời khai chưa rõ ràng).
   - APPROVE: Hồ sơ thuộc phạm vi bảo hiểm, đủ điều kiện pháp lý và chứng từ hợp lệ, không vi phạm điều khoản loại trừ và số tiền bồi thường thực nhận sau giảm trừ/khấu trừ lớn hơn 0 VNĐ.
3. Trong trường `cited_clauses`, CHỈ liệt kê đúng số Khoản + số Điều hoặc mã Phụ lục thực sự quyết định phán quyết của hồ sơ này theo định dạng chuẩn (ví dụ định dạng: "Khoản <số> Điều <số>", "Điều <số>", hoặc "Phụ lục <mã>"). Tuyệt đối không trích dẫn các điều khoản không liên quan tới vụ việc.

=== ĐIỀU KHOẢN & PHỤ LỤC QUY TẮC BẢO HIỂM TRUY XUẤT ĐƯỢC ===
{context}

=== HỒ SƠ YÊU CẦU BỒI THƯỜNG ===
[Thông tin đơn bảo hiểm]: {policy_info}
[Tường trình sự cố]: {narrative}

Hãy phân tích cẩn trọng và xuất JSON theo đúng schema."""


PROMPT_CONFIG_C_EXTRACTION = """Bạn là hệ thống Trích xuất Thông tin Nghiệp vụ Bảo hiểm (Insurance Information Extraction).
Hãy đọc kỹ [Thông tin đơn bảo hiểm] và [Tường trình sự cố] bên dưới để trích xuất dữ liệu thực tế có cấu trúc JSON theo schema `ClaimExtractionSchema`.

NGUYÊN TẮC TRÍCH XUẤT NGHIÊM NGẶT (ZERO HALLUCINATION):
1. CHỈ trích xuất dữ kiện và con số thô từ văn bản, KHÔNG tự suy diễn thông tin không được nêu. Nếu thông tin đang thiếu, chưa nộp chứng từ xác nhận, chưa tháo máy giám định hoặc chưa có báo giá sửa chữa, BẮT BUỘC gán `null` hoặc trạng thái thiếu tương ứng (`MISSING_UNVERIFIED`, `MISSING_REQUIRED_POLICE_CONFIRMATION`, `NO_ONSCENE_ADJUSTER_AND_NO_POLICE_REPORT`, `PENDING_TECHNICAL_INSPECTION`).
2. Lưu ý phân biệt loại rủi ro (`peril_type`):
   - Nếu săm/lốp bị nổ hoặc rách ĐỒNG THỜI cùng với hư hỏng thân vỏ/gầm/càng xe trong cùng một vụ đâm va tai nạn -> gán `COLLISION_OR_EXTERNAL_IMPACT`.
   - Chỉ gán `STANDALONE_TIRE_DAMAGE` khi CHỈ hỏng riêng săm/lốp mà các bộ phận khác của xe nguyên vẹn.
3. Lưu ý hạng Giấy phép lái xe (`driver_license_status`) & Đăng kiểm (`vehicle_inspection_status`):
   - Bằng B1 chỉ được lái xe con đến 9 chỗ hoặc xe tải dưới 3.500 kg không kinh doanh; nếu dùng bằng B1 lái xe tải 5.000 kg -> gán `INVALID_OR_EXPIRED_OR_WRONG_CLASS`.
   - Nếu xe mới mua 100% (có hóa đơn/biển tạm) đang đi đăng kiểm lần đầu -> gán `vehicle_inspection_status = NEW_VEHICLE_WAITING_FIRST_INSPECTION` và trích xuất số ngày kể từ ngày hiệu lực bảo hiểm vào `days_since_policy_start_for_new_car`.
4. Lưu ý hiện trường (`supporting_evidence_status`):
   - Nếu chủ xe tự gọi cứu hộ rời hiện trường ngay trong đêm mà KHÔNG gọi giám định viên ra hiện trường lúc tai nạn và KHÔNG có xác nhận của Công an -> gán `NO_ONSCENE_ADJUSTER_AND_NO_POLICE_REPORT`.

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
    """Offline sanity test verifying chunkers, metrics, and Rule Engine across representative cases."""
    print("=== RUNNING OFFLINE SELF-TEST (0 API CALLS) ===")
    naive_chunks = build_naive_pdf_chunks(DEFAULT_PDF_PATH, chunk_size=500, overlap=50)
    struct_chunks = build_structured_md_chunks(DEFAULT_MD_PATH)
    claims = load_benchmark(DEFAULT_BENCHMARK_PATH)
    print(f"1. Naive PDF chunks (~500 chars): {len(naive_chunks)} chunks")
    print(f"2. Structure-Aware MD chunks    : {len(struct_chunks)} chunks")
    print(f"3. Benchmark claims loaded      : {len(claims)} claims")

    # Test deterministic Rule Engine on 4 tricky scenarios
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
    print("=== AVAILABLE GEMINI MODELS ON CURRENT API KEY ===")
    for m in client.models.list():
        name = getattr(m, "name", "")
        if "gemini" in name.lower() or "embed" in name.lower():
            print(f" - {name}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)

    parser = argparse.ArgumentParser(
        description="Run 3-Configuration NLP Mini-Experiment for Vietnamese Motor Insurance Claims"
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["A", "B", "C"],
        choices=["A", "B", "C"],
        help="Configurations to run (default: A B C)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        help="Primary Gemini model ID (default: gemini-3.5-flash-lite)",
    )
    parser.add_argument(
        "--fallback-model",
        default=os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash"),
        help="Fallback Gemini model ID if primary returns 404 (default: gemini-3.8-flash)",
    )
    parser.add_argument(
        "--embed-model",
        default=os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
        help="Embedding model ID (default: gemini-embedding-001)",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=4.5,
        help="Delay in seconds between LLM requests to respect Free Tier ~15 RPM (default: 4.5)",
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
        help="List available Gemini models for GEMINI_API_KEY and exit",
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
            "ERROR: GEMINI_API_KEY not found in environment or .env / .env.txt.\n"
            "Set it in PowerShell or place GEMINI_API_KEY=... in .env.txt.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = make_genai_client(api_key)

    if args.list_models:
        list_available_models(client)
        return

    out_dir = pathlib.Path(args.output_dir).resolve() if args.output_dir else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    claims = load_benchmark(DEFAULT_BENCHMARK_PATH, limit=args.limit)
    print(f"Loaded {len(claims)} benchmark claims from {DEFAULT_BENCHMARK_PATH.name}")

    # Build chunks & load/cache embeddings if Config A or B is selected
    dense_retriever: DenseRetriever | None = None
    hybrid_retriever: HybridStructureRetriever | None = None
    claim_query_vecs: np.ndarray | None = None

    if "A" in args.configs or "B" in args.configs:
        naive_chunks = build_naive_pdf_chunks(DEFAULT_PDF_PATH, chunk_size=500, overlap=50)
        struct_chunks = build_structured_md_chunks(DEFAULT_MD_PATH)
        print(
            f"Policy chunks prepared -> Config A (Naive PDF): {len(naive_chunks)} | "
            f"Config B (Structured MD): {len(struct_chunks)}"
        )
        t_emb = time.perf_counter()
        naive_vecs, struct_vecs = load_or_create_policy_embeddings(
            client=client,
            cache_path=DEFAULT_EMBED_CACHE,
            naive_chunks=naive_chunks,
            structured_chunks=struct_chunks,
            embed_model=args.embed_model,
        )
        print(
            f"Policy embeddings ready ({DEFAULT_EMBED_CACHE.name}) in {time.perf_counter() - t_emb:.2f}s"
        )
        dense_retriever = DenseRetriever(naive_chunks, naive_vecs)
        hybrid_retriever = HybridStructureRetriever(struct_chunks, struct_vecs)

        # Batch-embed claim narratives (clean incident queries without header boilerplate for Config B)
        # and full query strings (for Naive Config A)
        full_query_texts = [f"{c['policy_info']}\n{c['narrative']}" for c in claims]
        narrative_query_texts = [c["narrative"] for c in claims]
        t_q = time.perf_counter()
        claim_query_vecs = embed_texts_gemini(
            client=client,
            texts=full_query_texts,
            embed_model=args.embed_model,
        )
        narrative_query_vecs = embed_texts_gemini(
            client=client,
            texts=narrative_query_texts,
            embed_model=args.embed_model,
        )
        embed_latency_per_claim = (time.perf_counter() - t_q) / max(1, 2 * len(claims))
    else:
        claim_query_vecs = None
        narrative_query_vecs = None
        embed_latency_per_claim = 0.0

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

            query_str = f"{claim['policy_info']}\n{claim['narrative']}"
            extra_payload: dict[str, Any] = {}

            if cfg == "A":
                assert dense_retriever is not None and claim_query_vecs is not None
                t_ret0 = time.perf_counter()
                top_chunks = dense_retriever.retrieve(claim_query_vecs[idx], top_k=4)
                ret_sec = time.perf_counter() - t_ret0
                context_str = "\n\n---\n\n".join(
                    f"[{c.chunk_id}] {c.text}" for c in top_chunks
                )
                prompt = PROMPT_CONFIG_A.format(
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

            elif cfg == "B":
                assert hybrid_retriever is not None and narrative_query_vecs is not None
                t_ret0 = time.perf_counter()
                top_chunks = hybrid_retriever.retrieve(
                    query_text=claim["narrative"],
                    query_vec=narrative_query_vecs[idx],
                    top_k=7,
                )
                ret_sec = time.perf_counter() - t_ret0
                context_str = "\n\n====================\n\n".join(
                    c.text for c in top_chunks
                )
                prompt = PROMPT_CONFIG_B.format(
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
                extra_payload["retrieved_chunks"] = [c.title for c in top_chunks]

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
            time.sleep(args.sleep)

    # Compute & export metrics
    summary_by_cfg: dict[str, dict[str, Any]] = {}
    for cfg, recs in all_results_by_cfg.items():
        summary_by_cfg[cfg] = compute_config_metrics(recs)

    md_table = format_markdown_summary(summary_by_cfg)
    latex_table = format_latex_summary(summary_by_cfg)

    print("\n==================== SUMMARY METRICS ====================")
    print(md_table)

    # Save full JSON, CSV, Markdown, and LaTeX outputs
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

    # Export flat CSV for manual Citation Accuracy audit & Error Analysis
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
