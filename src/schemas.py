"""Pydantic schemas for Structured Output across Configurations 0, A, B, B_COT, FC, and C.

All field descriptions use purely general domain definitions from Quy tắc Bảo Việt
(Decision 5688/QĐ-BHBV) with zero test-case examples or benchmark-specific hints.
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


DecisionLabel = Literal["APPROVE", "DENY", "NEED_REVIEW"]

PerilType = Literal[
    "COLLISION_OR_EXTERNAL_IMPACT",
    "FIRE_EXPLOSION",
    "NATURAL_DISASTER",
    "WHOLE_VEHICLE_THEFT",
    "THIRD_PARTY_VANDALISM",
    "WATER_FLOOD_ENGINE",
    "PART_THEFT",
    "STANDALONE_TIRE_DAMAGE",
    "WEAR_AND_TEAR_MECHANICAL",
    "INTENTIONAL_SELF_DAMAGE",
    "OTHER",
]

DocumentValidityStatus = Literal[
    "VALID",
    "NEW_VEHICLE_WAITING_FIRST_INSPECTION",
    "INVALID_OR_EXPIRED_OR_WRONG_CLASS",
    "NOT_APPLICABLE_PARKED",
    "MISSING_UNVERIFIED",
]

SupportingEvidenceStatus = Literal[
    "COMPLETE_WITH_ONSCENE_OR_POLICE",
    "NO_ONSCENE_ADJUSTER_AND_NO_POLICE_REPORT",
    "MISSING_REQUIRED_POLICE_CONFIRMATION",
    "PENDING_TECHNICAL_INSPECTION",
]


class RAGDecisionOutput(BaseModel):
    """Decision-first structured output used in Configurations A and B."""

    decision: DecisionLabel = Field(
        description=(
            "Phán quyết bồi thường: 'APPROVE' (duyệt bồi thường), "
            "'DENY' (từ chối bồi thường), hoặc 'NEED_REVIEW' (thiếu chứng từ/thông tin cần thẩm định viên)."
        )
    )
    cited_clauses: list[str] = Field(
        description=(
            "Danh sách chính xác các số Điều, Khoản hoặc Phụ lục áp dụng từ Quy tắc bảo hiểm."
        )
    )
    reasoning: str = Field(
        description="Giải thích ngắn gọn căn cứ pháp lý và tính toán nghiệp vụ dẫn tới phán quyết."
    )


class RAGDecisionOrderOnly(BaseModel):
    """Pure field-order ablation (B_ORD): IDENTICAL field descriptions to RAGDecisionOutput,
    changing ONLY the field order (reasoning -> cited_clauses -> decision).
    """

    reasoning: str = Field(
        description="Giải thích ngắn gọn căn cứ pháp lý và tính toán nghiệp vụ dẫn tới phán quyết."
    )
    cited_clauses: list[str] = Field(
        description=(
            "Danh sách chính xác các số Điều, Khoản hoặc Phụ lục áp dụng từ Quy tắc bảo hiểm."
        )
    )
    decision: DecisionLabel = Field(
        description=(
            "Phán quyết bồi thường: 'APPROVE' (duyệt bồi thường), "
            "'DENY' (từ chối bồi thường), hoặc 'NEED_REVIEW' (thiếu chứng từ/thông tin cần thẩm định viên)."
        )
    )


class RAGDecisionReasoningFirst(BaseModel):
    """Reasoning-first (CoT-before-decision) structured output used in Configurations B_COT and FC."""

    reasoning: str = Field(
        description=(
            "Phân tích từng bước điều kiện hiệu lực, loại trừ, tỷ lệ tải trọng/giảm trừ, mức khấu trừ áp dụng "
            "và tính số tiền chi trả dự kiến trước khi đưa ra kết luận."
        )
    )
    cited_clauses: list[str] = Field(
        description=(
            "Danh sách chính xác các số Điều, Khoản hoặc Phụ lục quyết định phán quyết từ Quy tắc bảo hiểm."
        )
    )
    decision: DecisionLabel = Field(
        description=(
            "Phán quyết cuối cùng nhất quán với phần phân tích phía trên: 'APPROVE', 'DENY', hoặc 'NEED_REVIEW'."
        )
    )


class ClaimExtractionSchema(BaseModel):
    """Structured facts extracted by LLM in Configuration C (19 fields, leak-free).

    LLM extracts raw factual attributes and numeric figures from the text (leaving Optional
    fields as null when unstated/unverified). Arithmetic, thresholds, and legal rules are
    evaluated deterministically by the frozen Python Rule Engine.
    """

    policy_active_at_incident: Optional[bool] = Field(
        default=None,
        description=(
            "True nếu hợp đồng đang trong thời hạn hiệu lực và đã thanh toán đủ phí bảo hiểm; "
            "False nếu xảy ra ngoài thời hạn hiệu lực hoặc đã chấm dứt do nợ phí xác thực; "
            "null nếu tình trạng thanh toán phí chưa được đối soát xác nhận."
        ),
    )
    days_since_policy_start_for_new_car: Optional[int] = Field(
        default=None,
        description=(
            "Nếu là xe mới mua chưa qua sử dụng đang chờ đăng kiểm lần đầu, ghi số ngày từ ngày bắt đầu "
            "hiệu lực bảo hiểm đến ngày xảy ra sự cố; để null đối với xe thông thường."
        ),
    )
    deductible_vnd: Optional[int] = Field(
        default=None,
        description="Mức khấu trừ cơ bản hoặc thỏa thuận ghi trên Giấy chứng nhận bảo hiểm (tính bằng VNĐ, số nguyên); null nếu không nêu.",
    )
    has_endorsement_03_flood: bool = Field(
        default=False,
        description="True nếu đơn bảo hiểm có tham gia Phụ lục 03-BVVC (Bảo hiểm ngập nước / thủy kích).",
    )
    has_endorsement_04_theft: bool = Field(
        default=False,
        description="True nếu đơn bảo hiểm có tham gia Phụ lục 04-BVVC (Bảo hiểm mất cắp bộ phận).",
    )
    prior_part_theft_claims_in_period: int = Field(
        default=0,
        description="Số vụ mất cắp bộ phận đã được giải quyết bồi thường trước đó trong cùng năm bảo hiểm (mặc định 0).",
    )
    peril_type: PerilType = Field(
        description=(
            "Nhóm nguyên nhân rủi ro chính gây thiệt hại: "
            "COLLISION_OR_EXTERNAL_IMPACT (đâm, va, lật, đổ, vật thể khác rơi/va vào thân xe), "
            "FIRE_EXPLOSION (hỏa hoạn, cháy, nổ bất ngờ), "
            "NATURAL_DISASTER (tai họa thiên nhiên như bão, lũ, cây đổ do bão, mưa đá), "
            "WHOLE_VEHICLE_THEFT (mất trộm/cướp toàn bộ xe), "
            "THIRD_PARTY_VANDALISM (hành động ác ý phá hoại của người thứ ba), "
            "WATER_FLOOD_ENGINE (hư hỏng động cơ/hệ thống khởi động do xe đi vào vùng ngập nước), "
            "PART_THEFT (mất cắp bộ phận, phụ tùng gắn trên xe), "
            "STANDALONE_TIRE_DAMAGE (hư hỏng riêng lẻ đối với săm/lốp xe, không kèm thiệt hại bộ phận khác), "
            "WEAR_AND_TEAR_MECHANICAL (hao mòn tự nhiên, lão hóa hoặc hỏng hóc cơ điện nội tại), "
            "INTENTIONAL_SELF_DAMAGE (hành động cố ý gây thiệt hại), "
            "OTHER (nguyên nhân khác hoặc chưa xác định rõ)."
        )
    )
    attempted_engine_restart_in_water: Optional[bool] = Field(
        default=None,
        description=(
            "Áp dụng khi xe bị ngập nước/thủy kích: True nếu người lái cố tình khởi động lại động cơ sau khi tắt máy; "
            "False nếu xác nhận rõ không khởi động lại; null nếu chưa rõ hoặc chưa giám định kỹ thuật động cơ."
        ),
    )
    driver_license_status: DocumentValidityStatus = Field(
        description=(
            "Tình trạng Giấy phép lái xe (GPLX) của người điều khiển: "
            "VALID (hợp lệ, còn hạn và phù hợp với hạng/tải trọng xe theo quy định pháp luật), "
            "INVALID_OR_EXPIRED_OR_WRONG_CLASS (không có GPLX, đã hết hạn, bị tước, hoặc hạng GPLX không đủ điều kiện điều khiển loại xe đó), "
            "NOT_APPLICABLE_PARKED (xe đang đỗ tắt máy không có người điều khiển), "
            "MISSING_UNVERIFIED (xe đang lưu thông nhưng hồ sơ chưa cung cấp GPLX để kiểm tra)."
        )
    )
    vehicle_inspection_status: DocumentValidityStatus = Field(
        description=(
            "Tình trạng Giấy chứng nhận kiểm định an toàn kỹ thuật (đăng kiểm): "
            "VALID (còn hiệu lực hợp lệ), "
            "NEW_VEHICLE_WAITING_FIRST_INSPECTION (xe mới mua chưa từng đăng kiểm, có chứng từ mua xe/đăng ký tạm đang chờ kiểm định lần đầu), "
            "INVALID_OR_EXPIRED_OR_WRONG_CLASS (không có đăng kiểm hoặc đã hết hạn đăng kiểm), "
            "MISSING_UNVERIFIED (chưa cung cấp được giấy đăng kiểm để đối chiếu)."
        )
    )
    alcohol_or_drug_violation: Optional[bool] = Field(
        default=None,
        description=(
            "True nếu người lái có nồng độ cồn trong máu/khí thở (> 0) hoặc sử dụng chất kích thích trái phép; "
            "False nếu không vi phạm (hoặc xe đang đỗ tĩnh); null nếu chưa có kết quả kiểm tra khi cần xác minh."
        ),
    )
    registered_payload_kg: Optional[int] = Field(
        default=None,
        description="Khối lượng hàng hóa chuyên chở cho phép ghi trên Giấy đăng kiểm (tính bằng kg, số nguyên); null nếu không nêu.",
    )
    actual_cargo_kg: Optional[int] = Field(
        default=None,
        description="Khối lượng hàng hóa thực tế đang chở trên xe tại thời điểm xảy ra sự cố (tính bằng kg, số nguyên); null nếu không nêu.",
    )
    other_traffic_prohibition_violation: bool = Field(
        default=False,
        description="True nếu xe tham gia đua xe, đi vào đường cấm, đi ngược chiều đường một chiều hoặc chở hàng cấm trái pháp luật.",
    )
    days_to_notify_or_file: Optional[int] = Field(
        default=None,
        description="Số ngày kể từ ngày xảy ra sự cố đến ngày thông báo hoặc nộp hồ sơ yêu cầu bồi thường (số nguyên); null hoặc 0 nếu khai báo kịp thời.",
    )
    force_majeure_for_delay: bool = Field(
        default=False,
        description="True nếu việc thông báo/nộp hồ sơ chậm xuất phát từ sự kiện bất khả kháng khách quan.",
    )
    repaired_before_inspection: bool = Field(
        default=False,
        description="True nếu chủ xe tự ý sửa chữa xong trước khi doanh nghiệp bảo hiểm giám định thiệt hại.",
    )
    supporting_evidence_status: SupportingEvidenceStatus = Field(
        default="COMPLETE_WITH_ONSCENE_OR_POLICE",
        description=(
            "Tình trạng chứng từ hiện trường và xác nhận cơ quan chức năng: "
            "COMPLETE_WITH_ONSCENE_OR_POLICE (đã có giám định viên hiện trường xác nhận hoặc có biên bản/xác nhận Công an đầy đủ), "
            "NO_ONSCENE_ADJUSTER_AND_NO_POLICE_REPORT (di chuyển xe rời hiện trường mà không có giám định viên trực tiếp và không có xác nhận của Công an), "
            "MISSING_REQUIRED_POLICE_CONFIRMATION (thiếu đơn trình báo/xác nhận của Công an địa phương hoặc CSGT khi quy tắc bắt buộc), "
            "PENDING_TECHNICAL_INSPECTION (chưa hoàn tất giám định kỹ thuật/tháo rã bộ phận hư hỏng)."
        )
    )
    estimated_repair_cost_vnd: Optional[int] = Field(
        default=None,
        description="Tổng chi phí sửa chữa hoặc dự toán thiệt hại hợp lý tính bằng VNĐ (số nguyên); null nếu chưa có báo giá.",
    )


class RuleEngineResult(BaseModel):
    """Deterministic output produced by Python RuleEngine in Configuration C (Step 2)."""

    decision: DecisionLabel
    cited_clauses: list[str]
    reasoning: str
    effective_deductible_vnd: Optional[int] = None
    penalty_rate: float = 0.0
    estimated_payout_vnd: Optional[int] = None
