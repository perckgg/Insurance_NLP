"""Deterministic Python Rule Engine for Motor Insurance Claims (Configuration C - Step 2).

Aligned strictly with Quy tắc Bảo hiểm Vật chất Xe ô tô Bảo Việt (Quyết định 5688/QĐ-BHBV).
"""

from __future__ import annotations

from src.schemas import ClaimExtractionSchema, RuleEngineResult


PERIL_TO_COVERAGE_CLAUSE: dict[str, str] = {
    "COLLISION_OR_EXTERNAL_IMPACT": "Khoản 1.a Điều 10",
    "FIRE_EXPLOSION": "Khoản 1.b Điều 10",
    "NATURAL_DISASTER": "Khoản 1.c Điều 10",
    "WHOLE_VEHICLE_THEFT": "Khoản 1.d Điều 10",
    "THIRD_PARTY_VANDALISM": "Khoản 1.e Điều 10",
    "WATER_FLOOD_ENGINE": "Phụ lục 03-BVVC",
    "PART_THEFT": "Phụ lục 04-BVVC",
}


def evaluate_claim_rules(facts: ClaimExtractionSchema) -> RuleEngineResult:
    """Evaluate extracted claim facts sequentially:
    1. Hard Statutory & Policy Exclusions -> DENY
    2. Missing Mandatory Evidence / Unverified Triage -> NEED_REVIEW
    3. Deductible Threshold, Penalty Arithmetic & Final Payout -> DENY (if net <= 0) or APPROVE
    """

    # ------------------------------------------------------------------
    # PHASE 1: HARD STATUTORY & POLICY EXCLUSIONS (DENY)
    # ------------------------------------------------------------------
    if (
        facts.days_to_notify_or_file is not None
        and facts.days_to_notify_or_file > 365
        and not facts.force_majeure_for_delay
    ):
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=["Khoản 1 Điều 9"],
            reasoning=(
                f"Hồ sơ nộp sau {facts.days_to_notify_or_file} ngày (> 365 ngày) kể từ ngày xảy ra sự kiện bảo hiểm "
                "và không có trở ngại bất khả kháng, quá thời hạn yêu cầu bồi thường 01 năm."
            ),
        )

    if facts.policy_active_at_incident is False:
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=["Khoản 8 Điều 11", "Điều 2"],
            reasoning="Sự kiện xảy ra ngoài thời hạn hiệu lực bảo hiểm hoặc hợp đồng đã mất hiệu lực do chưa đóng phí.",
        )

    if facts.peril_type == "INTENTIONAL_SELF_DAMAGE":
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=["Khoản 1 Điều 11"],
            reasoning="Loại trừ trách nhiệm bảo hiểm đối với hành động cố ý gây thiệt hại.",
        )

    # Check vehicle inspection validity including 30-day new-car exception (Khoản 2 Điều 11)
    new_car_exempt = False
    if facts.vehicle_inspection_status == "INVALID_OR_EXPIRED_OR_WRONG_CLASS":
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=["Khoản 2 Điều 11"],
            reasoning="Tại thời điểm xảy ra tổn thất, xe không có Giấy chứng nhận đăng kiểm còn hiệu lực hợp lệ.",
        )
    elif facts.vehicle_inspection_status == "NEW_VEHICLE_WAITING_FIRST_INSPECTION":
        if (
            facts.days_since_policy_start_for_new_car is not None
            and facts.days_since_policy_start_for_new_car <= 30
        ):
            new_car_exempt = True
        elif (
            facts.days_since_policy_start_for_new_car is not None
            and facts.days_since_policy_start_for_new_car > 30
        ):
            return RuleEngineResult(
                decision="DENY",
                cited_clauses=["Khoản 2 Điều 11"],
                reasoning="Xe mới mua quá 30 ngày kể từ ngày hiệu lực bảo hiểm nhưng vẫn chưa hoàn tất đăng kiểm lần đầu.",
            )

    if facts.driver_license_status == "INVALID_OR_EXPIRED_OR_WRONG_CLASS":
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=["Khoản 3 Điều 11"],
            reasoning="Người điều khiển xe không có GPLX hợp lệ hoặc sử dụng GPLX không phù hợp với hạng xe đang điều khiển.",
        )

    if facts.alcohol_or_drug_violation is True:
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=["Khoản 4 Điều 11"],
            reasoning="Người điều khiển xe có nồng độ cồn trong máu/khí thở (> 0) hoặc chất kích thích vi phạm quy định.",
        )

    if facts.other_traffic_prohibition_violation:
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=["Khoản 5 Điều 11"],
            reasoning="Vi phạm điều khoản loại trừ về đường cấm, ngược chiều đường một chiều hoặc đua xe.",
        )

    # Deterministic cargo overload percentage arithmetic (Khoản 6 Điều 11 vs Khoản 1 Điều 15)
    overload_ratio = 0.0
    if (
        facts.registered_payload_kg is not None
        and facts.registered_payload_kg > 0
        and facts.actual_cargo_kg is not None
        and facts.actual_cargo_kg > facts.registered_payload_kg
    ):
        overload_ratio = (
            facts.actual_cargo_kg - facts.registered_payload_kg
        ) / facts.registered_payload_kg
        if overload_ratio > 0.50:
            return RuleEngineResult(
                decision="DENY",
                cited_clauses=["Khoản 6 Điều 11"],
                reasoning=(
                    f"Xe chở hàng vượt quá tải trọng cho phép trên 50% "
                    f"(thực chở {facts.actual_cargo_kg:,} kg / cho phép {facts.registered_payload_kg:,} kg -> vượt {overload_ratio * 100:.1f}% > 50%), "
                    "thuộc điểm loại trừ tại Khoản 6 Điều 11."
                ),
            )

    if facts.peril_type == "WEAR_AND_TEAR_MECHANICAL":
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=["Khoản 9 Điều 11"],
            reasoning="Tổn thất do hao mòn tự nhiên, lão hóa vật liệu hoặc hỏng hóc cơ khí/điện nội tại không do tai nạn.",
        )

    if facts.peril_type == "STANDALONE_TIRE_DAMAGE":
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=["Khoản 12 Điều 11"],
            reasoning="Thiệt hại xảy ra riêng lẻ đối với săm, lốp xe mà không kèm hư hỏng bộ phận khác của xe trong cùng tai nạn.",
        )

    if facts.peril_type == "WATER_FLOOD_ENGINE":
        if not facts.has_endorsement_03_flood:
            return RuleEngineResult(
                decision="DENY",
                cited_clauses=["Khoản 10 Điều 11"],
                reasoning="Thiệt hại động cơ do ngập nước (thủy kích) bị loại trừ do hợp đồng không tham gia Phụ lục 03-BVVC.",
            )
        if facts.attempted_engine_restart_in_water is True:
            return RuleEngineResult(
                decision="DENY",
                cited_clauses=["Khoản 10 Điều 11", "Phụ lục 03-BVVC", "Khoản 3.a Điều 5"],
                reasoning=(
                    "Từ chối bồi thường hoàn toàn theo Khoản 10 Điều 11 và Mục 2 Phụ lục 03-BVVC do người lái "
                    "cố tình khởi động lại (đề nổ lại máy) sau khi xe đã tắt máy trong vùng ngập nước."
                ),
            )

    if facts.peril_type == "PART_THEFT":
        if not facts.has_endorsement_04_theft:
            return RuleEngineResult(
                decision="DENY",
                cited_clauses=["Khoản 11 Điều 11"],
                reasoning="Mất cắp bộ phận rời rạc bị loại trừ do hợp đồng không tham gia Phụ lục 04-BVVC.",
            )
        if facts.prior_part_theft_claims_in_period >= 2:
            return RuleEngineResult(
                decision="DENY",
                cited_clauses=["Phụ lục 04-BVVC", "Khoản 11 Điều 11"],
                reasoning=(
                    f"Đã vượt quá giới hạn tối đa 02 vụ mất cắp bộ phận/năm của Phụ lục 04-BVVC "
                    f"(trước đó đã bồi thường {facts.prior_part_theft_claims_in_period} vụ)."
                ),
            )

    # ------------------------------------------------------------------
    # PHASE 2: HUMAN-IN-THE-LOOP TRIAGE FOR MISSING / UNVERIFIED FACTS
    # ------------------------------------------------------------------
    if facts.policy_active_at_incident is None:
        return RuleEngineResult(
            decision="NEED_REVIEW",
            cited_clauses=["Khoản 3 Điều 2", "Khoản 5 Điều 7"],
            reasoning="Chưa xác thực được trạng thái đóng phí bảo hiểm phân kỳ trên hệ thống kế toán, cần đối soát chứng từ nộp phí.",
        )

    if facts.repaired_before_inspection:
        return RuleEngineResult(
            decision="NEED_REVIEW",
            cited_clauses=["Khoản 3 Điều 6", "Khoản 5 Điều 7", "Khoản 2 Điều 15"],
            reasoning="Chủ xe tự ý sửa chữa trước khi giám định hiện trường/thiệt hại, cần thẩm định viên xác minh thực tế và xét mức chế tài.",
        )

    if (
        facts.peril_type == "PART_THEFT"
        and facts.supporting_evidence_status != "COMPLETE_WITH_ONSCENE_OR_POLICE"
    ):
        return RuleEngineResult(
            decision="NEED_REVIEW",
            cited_clauses=["Phụ lục 04-BVVC", "Khoản 3 Điều 7", "Khoản 5 Điều 7"],
            reasoning="Hồ sơ mất cắp bộ phận theo Phụ lục 04-BVVC thiếu Đơn trình báo có đóng dấu xác nhận của Công an địa phương nơi xảy ra mất cắp.",
        )

    if (
        facts.peril_type == "WATER_FLOOD_ENGINE"
        and facts.attempted_engine_restart_in_water is None
    ):
        return RuleEngineResult(
            decision="NEED_REVIEW",
            cited_clauses=["Điều 6", "Khoản 5 Điều 7", "Phụ lục 03-BVVC"],
            reasoning="Chưa có biên bản tháo rã/giám định kỹ thuật động cơ để xác minh xe có bị đề nổ lại sau khi chết máy trong vùng ngập hay không.",
        )

    if (
        facts.driver_license_status == "MISSING_UNVERIFIED"
        or facts.vehicle_inspection_status == "MISSING_UNVERIFIED"
    ):
        return RuleEngineResult(
            decision="NEED_REVIEW",
            cited_clauses=["Khoản 2 Điều 7", "Khoản 5 Điều 7"],
            reasoning="Hồ sơ thiếu bản sao/ảnh chụp Giấy phép lái xe của người cầm lái hoặc Giấy chứng nhận đăng kiểm để đối chiếu điều kiện bảo hiểm.",
        )

    if (
        facts.supporting_evidence_status
        in ("MISSING_REQUIRED_POLICE_CONFIRMATION", "PENDING_TECHNICAL_INSPECTION")
        or facts.alcohol_or_drug_violation is None
    ):
        return RuleEngineResult(
            decision="NEED_REVIEW",
            cited_clauses=["Khoản 3 Điều 7", "Khoản 5 Điều 7"],
            reasoning="Thiếu hồ sơ giải quyết tai nạn/phiếu đo nồng độ cồn của cơ quan Công an hoặc biên bản giám định bắt buộc.",
        )

    if facts.estimated_repair_cost_vnd is None:
        return RuleEngineResult(
            decision="NEED_REVIEW",
            cited_clauses=["Khoản 4 Điều 7", "Khoản 5 Điều 7", "Điều 14"],
            reasoning="Chưa có biên bản giám định báo giá chi phí sửa chữa nên chưa thể đối chiếu với ngưỡng mức miễn thường.",
        )

    # Khoản 3 Điều 7: Tổn thất >= 30.000.000 VNĐ không có giám định viên hiện trường trực tiếp bắt buộc phải có xác nhận Công an
    if (
        facts.estimated_repair_cost_vnd >= 30_000_000
        and facts.supporting_evidence_status == "NO_ONSCENE_ADJUSTER_AND_NO_POLICE_REPORT"
    ):
        return RuleEngineResult(
            decision="NEED_REVIEW",
            cited_clauses=["Khoản 3 Điều 7", "Khoản 5 Điều 7"],
            reasoning=(
                f"Tổn thất ước tính {facts.estimated_repair_cost_vnd:,} VNĐ (>= 30.000.000 VNĐ) nhưng không có giám định viên "
                "hiện trường trực tiếp và chưa có hồ sơ/xác nhận của cơ quan Công an theo bắt buộc tại Khoản 3 Điều 7."
            ),
        )

    if facts.peril_type == "OTHER":
        return RuleEngineResult(
            decision="NEED_REVIEW",
            cited_clauses=["Điều 6", "Khoản 5 Điều 7"],
            reasoning="Nguyên nhân rủi ro chưa rõ ràng trong phạm vi chuẩn, cần thẩm định viên rà soát.",
        )

    # ------------------------------------------------------------------
    # PHASE 3: DEDUCTIBLE THRESHOLD, PENALTY ARITHMETIC & PAYOUT
    # ------------------------------------------------------------------
    repair_cost = facts.estimated_repair_cost_vnd
    base_deductible = facts.deductible_vnd if facts.deductible_vnd is not None else 500_000

    if facts.peril_type == "WATER_FLOOD_ENGINE":
        endorsement_deductible = max(3_000_000, int(round(0.10 * repair_cost)))
        effective_deductible = max(base_deductible, endorsement_deductible)
    elif facts.peril_type == "PART_THEFT":
        endorsement_deductible = max(2_000_000, int(round(0.20 * repair_cost)))
        effective_deductible = max(base_deductible, endorsement_deductible)
    else:
        effective_deductible = base_deductible

    if repair_cost <= effective_deductible:
        deny_clauses = ["Khoản 2 Điều 14"]
        if facts.peril_type == "WATER_FLOOD_ENGINE":
            deny_clauses.insert(0, "Phụ lục 03-BVVC")
        elif facts.peril_type == "PART_THEFT":
            deny_clauses.insert(0, "Phụ lục 04-BVVC")
        else:
            deny_clauses.append("Điều 14")
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=deny_clauses,
            reasoning=(
                f"Tổng chi phí sửa chữa hợp lý ({repair_cost:,} VNĐ) nhỏ hơn hoặc bằng mức khấu trừ áp dụng "
                f"({effective_deductible:,} VNĐ), thuộc phần tự chịu của Chủ xe theo Khoản 2 Điều 14."
            ),
            effective_deductible_vnd=effective_deductible,
            estimated_payout_vnd=0,
        )

    # Check 10% reduction penalties (Khoản 1 Điều 15): late notice (5 < days <= 365) or overload 20%-50%
    penalty_rate = 0.0
    if (
        facts.days_to_notify_or_file is not None
        and 5 < facts.days_to_notify_or_file <= 365
        and not facts.force_majeure_for_delay
    ):
        penalty_rate = max(penalty_rate, 0.10)
    if 0.20 <= overload_ratio <= 0.50:
        penalty_rate = max(penalty_rate, 0.10)

    net_after_penalty = int(round(repair_cost * (1.0 - penalty_rate)))
    payout_vnd = max(0, net_after_penalty - effective_deductible)

    if payout_vnd <= 0:
        return RuleEngineResult(
            decision="DENY",
            cited_clauses=["Khoản 2 Điều 14", "Khoản 1 Điều 15"],
            reasoning=(
                f"Sau khi áp dụng chế tài giảm trừ {int(penalty_rate * 100)}% theo Khoản 1 Điều 15 "
                f"(còn {net_after_penalty:,} VNĐ) và trừ mức khấu trừ {effective_deductible:,} VNĐ theo Khoản 3 Điều 14, "
                "số tiền bồi thường thực nhận bằng 0 VNĐ nên từ chối chi trả."
            ),
            effective_deductible_vnd=effective_deductible,
            penalty_rate=penalty_rate,
            estimated_payout_vnd=0,
        )

    citations: list[str] = []
    coverage_clause = PERIL_TO_COVERAGE_CLAUSE.get(facts.peril_type, "Điều 10")
    citations.append(coverage_clause)
    if new_car_exempt:
        citations.append("Khoản 2 Điều 11")
    if facts.peril_type == "WATER_FLOOD_ENGINE":
        citations.append("Khoản 10 Điều 11")
    elif facts.peril_type == "PART_THEFT":
        citations.append("Khoản 11 Điều 11")
        citations.append("Khoản 3 Điều 7")
    if penalty_rate > 0:
        citations.append("Khoản 1 Điều 15")
    citations.append("Điều 14")

    penalty_note = (
        f" (áp dụng chế tài giảm trừ {int(penalty_rate * 100)}%)" if penalty_rate > 0 else ""
    )
    return RuleEngineResult(
        decision="APPROVE",
        cited_clauses=citations,
        reasoning=(
            f"Hồ sơ hợp lệ thuộc phạm vi bảo hiểm ({coverage_clause}), đủ điều kiện pháp lý và vượt mức khấu trừ"
            f"{penalty_note}. Số tiền chi trả dự kiến: {payout_vnd:,} VNĐ."
        ),
        effective_deductible_vnd=effective_deductible,
        penalty_rate=penalty_rate,
        estimated_payout_vnd=payout_vnd,
    )
