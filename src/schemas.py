"""Pydantic schemas for Structured Output across Configurations A, B, and C."""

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
    """Structured output returned directly by LLM in Configurations A and B."""

    decision: DecisionLabel = Field(
        description=(
            "Phán quyết bồi thường: 'APPROVE' (duyệt bồi thường), "
            "'DENY' (từ chối bồi thường do vi phạm loại trừ/quá hạn/số tiền sau giảm trừ không vượt mức khấu trừ), "
            "hoặc 'NEED_REVIEW' (thiếu thông tin/chứng từ bắt buộc, cần thẩm định viên)."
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


class ClaimExtractionSchema(BaseModel):
    """Structured facts extracted by LLM in Configuration C (Step 1: NLP Extraction).

    LLM only extracts raw factual attributes and numeric figures from the text (leaving Optional
    fields as null when unstated/unverified). All arithmetic, threshold comparisons, overload
    percentages, endorsement sub-deductibles, and legal rules are computed deterministically by Python RuleEngine!
    """

    policy_active_at_incident: Optional[bool] = Field(
        default=None,
        description=(
            "True nếu hợp đồng đang trong thời hạn hiệu lực VÀ đã đóng đủ phí; "
            "False nếu xảy ra ngoài thời hạn bảo hiểm hoặc đã chấm dứt do nợ phí xác thực; "
            "null nếu trạng thái thanh toán phí phân kỳ đang chờ đối soát ủy nhiệm chi/kế toán."
        ),
    )
    days_since_policy_start_for_new_car: Optional[int] = Field(
        default=None,
        description=(
            "Nếu là xe mới mua 100% đang chờ/đi làm thủ tục đăng kiểm lần đầu, ghi số ngày kể từ ngày bắt đầu hiệu lực bảo hiểm đến ngày xảy ra tai nạn (ví dụ 14); để null nếu là xe thông thường đã từng đăng kiểm."
        ),
    )
    deductible_vnd: Optional[int] = Field(
        default=None,
        description="Mức khấu trừ cơ bản/thỏa thuận ghi trên thông tin đơn bảo hiểm tính bằng VNĐ (ví dụ: 500000, 1000000, 2000000).",
    )
    has_endorsement_03_flood: bool = Field(
        default=False,
        description="True nếu đơn bảo hiểm CÓ tham gia Phụ lục 03-BVVC (Bảo hiểm ngập nước / thủy kích).",
    )
    has_endorsement_04_theft: bool = Field(
        default=False,
        description="True nếu đơn bảo hiểm CÓ tham gia Phụ lục 04-BVVC (Bảo hiểm mất cắp bộ phận).",
    )
    prior_part_theft_claims_in_period: int = Field(
        default=0,
        description="Số vụ mất cắp bộ phận đã được bồi thường trước đó trong cùng kỳ hạn bảo hiểm 1 năm (mặc định 0).",
    )
    peril_type: PerilType = Field(
        description=(
            "Loại rủi ro chính gây thiệt hại: "
            "COLLISION_OR_EXTERNAL_IMPACT (đâm va, lật đổ, vật thể rơi/va vào, kể cả nổ/rách lốp ĐỒNG THỜI cùng hư hỏng gầm/thân vỏ do đâm va), "
            "FIRE_EXPLOSION (cháy, nổ đột ngột), "
            "NATURAL_DISASTER (bão, lũ, cây gãy do giông bão, mưa đá...), "
            "WHOLE_VEHICLE_THEFT (mất trộm/cướp toàn bộ xe), "
            "THIRD_PARTY_VANDALISM (người thứ ba ác ý phá hoại), "
            "WATER_FLOOD_ENGINE (xe đi vào vùng ngập nước gây chết máy / hư hỏng động cơ hoặc cảm biến khởi động), "
            "PART_THEFT (mất cắp bộ phận rời như gương, logo, gạt mưa...), "
            "STANDALONE_TIRE_DAMAGE (chỉ hư hỏng/nổ riêng săm lốp đơn thuần, các bộ phận khác nguyên vẹn), "
            "WEAR_AND_TEAR_MECHANICAL (hao mòn tự nhiên, rỉ sét, lão hóa, hỏng cơ khí/điện nội tại không do tai nạn), "
            "INTENTIONAL_SELF_DAMAGE (cố ý gây thiệt hại)."
        )
    )
    attempted_engine_restart_in_water: Optional[bool] = Field(
        default=None,
        description=(
            "Chỉ xét khi xe ngập nước/thủy kích: True nếu tài xế cố tình bấm nút/vặn khóa đề nổ lại máy sau khi tắt máy trong vùng ngập; "
            "False nếu xác nhận rõ KHÔNG đề nổ lại máy; "
            "null nếu lời khai không nhớ rõ hoặc chưa mở máy giám định kỹ thuật để xác minh."
        ),
    )
    driver_license_status: DocumentValidityStatus = Field(
        description=(
            "Tình trạng GPLX của người điều khiển: "
            "VALID (hợp lệ, đúng hạng xe, còn hạn), "
            "INVALID_OR_EXPIRED_OR_WRONG_CLASS (không có GPLX, hết hạn, bị tước, hoặc sai hạng xe như bằng B1 lái xe tải 5.000 kg), "
            "NOT_APPLICABLE_PARKED (xe đang đỗ tĩnh tắt máy không có người lái khi bị mất cắp/cây đổ/phá hoại), "
            "MISSING_UNVERIFIED (xe đang lưu thông có người lái nhưng chưa nộp được bản sao/ảnh chụp GPLX)."
        )
    )
    vehicle_inspection_status: DocumentValidityStatus = Field(
        description=(
            "Tình trạng Giấy đăng kiểm xe: "
            "VALID (còn hạn hiệu lực hợp lệ), "
            "NEW_VEHICLE_WAITING_FIRST_INSPECTION (xe mới mua 100% có hóa đơn/biển tạm đang chờ hoặc đi đăng kiểm lần đầu), "
            "INVALID_OR_EXPIRED_OR_WRONG_CLASS (xe đã qua sử dụng nhưng hết hạn đăng kiểm hoặc không có đăng kiểm), "
            "MISSING_UNVERIFIED (chưa nộp/chưa cung cấp được sổ đăng kiểm để kiểm tra)."
        )
    )
    alcohol_or_drug_violation: Optional[bool] = Field(
        default=None,
        description=(
            "True nếu người lái có nồng độ cồn (> 0 mg/L khí thở hoặc > 0 mg/100ml máu) hoặc ma túy/chất kích thích; "
            "False nếu không uống rượu bia / nồng độ cồn = 0 (hoặc sự cố xảy ra khi xe đang đỗ tĩnh); "
            "null nếu vụ tai nạn tranh chấp đang chờ lấy phiếu đo nồng độ cồn từ Công an."
        ),
    )
    registered_payload_kg: Optional[int] = Field(
        default=None,
        description="Khối lượng hàng chuyên chở cho phép trên Giấy đăng kiểm tính bằng kg (nếu văn bản có nêu, ví dụ 850); để null nếu không nêu.",
    )
    actual_cargo_kg: Optional[int] = Field(
        default=None,
        description="Khối lượng hàng hóa thực tế chở trên xe lúc tai nạn tính bằng kg (nếu văn bản có nêu, ví dụ 1320); để null nếu không nêu.",
    )
    other_traffic_prohibition_violation: bool = Field(
        default=False,
        description="True nếu đua xe, đi ngược chiều đường một chiều, đi vào đường cấm hoặc chở hàng cấm trái pháp luật.",
    )
    days_to_notify_or_file: Optional[int] = Field(
        default=None,
        description="Số ngày trễ hạn từ lúc xảy ra sự cố đến lúc thông báo/nộp hồ sơ (ví dụ 8, 9, 411; để null hoặc 0 nếu báo ngay trong vòng 5 ngày làm việc).",
    )
    force_majeure_for_delay: bool = Field(
        default=False,
        description="True nếu việc thông báo/nộp hồ sơ trễ có sự kiện bất khả kháng hợp pháp.",
    )
    repaired_before_inspection: bool = Field(
        default=False,
        description="True nếu chủ xe tự ý mang xe đi sửa chữa xong trước khi Bảo Việt giám định thiệt hại.",
    )
    supporting_evidence_status: SupportingEvidenceStatus = Field(
        default="COMPLETE_WITH_ONSCENE_OR_POLICE",
        description=(
            "Tình trạng giám định hiện trường & xác nhận Công an: "
            "COMPLETE_WITH_ONSCENE_OR_POLICE (đã có giám định viên xác nhận hiện trường/đối chiếu dấu vết khớp hiện trường hoặc có biên bản Công an đầy đủ), "
            "NO_ONSCENE_ADJUSTER_AND_NO_POLICE_REPORT (chủ xe tự rời hiện trường/cẩu xe đi nơi khác mà KHÔNG có giám định viên hiện trường trực tiếp và KHÔNG có xác nhận Công an), "
            "MISSING_REQUIRED_POLICE_CONFIRMATION (vụ mất cắp bộ phận hoặc tai nạn tranh chấp có Công an thụ lý nhưng chưa nộp đơn xác nhận/hồ sơ Công an), "
            "PENDING_TECHNICAL_INSPECTION (xe chưa tháo rã động cơ/giám định kỹ thuật tại xưởng)."
        )
    )
    estimated_repair_cost_vnd: Optional[int] = Field(
        default=None,
        description="Tổng chi phí sửa chữa / báo giá thiệt hại hợp lý tính bằng VNĐ; để null nếu chưa giám định báo giá.",
    )


class RuleEngineResult(BaseModel):
    """Deterministic output produced by Python RuleEngine in Configuration C (Step 2)."""

    decision: DecisionLabel
    cited_clauses: list[str]
    reasoning: str
    effective_deductible_vnd: Optional[int] = None
    penalty_rate: float = 0.0
    estimated_payout_vnd: Optional[int] = None
