"""Safe persistence/resume helpers for NovelAI generation tasks."""

from __future__ import annotations

import hashlib
from typing import Any

from ..shared.nai_clean_context import add_reference_metadata
from ..shared.nai_reference import normalize_outfit_strength
from ..shared.types import ImageData

CURRENT_NAI_REFERENCE_STATE_VERSION = 2
VALID_REQUESTED_REFERENCE_MODES = {"auto", "precise", "img2img"}


def normalize_requested_reference_mode(value: Any) -> str:
    mode = str(value or "auto").strip().lower()
    return mode if mode in VALID_REQUESTED_REFERENCE_MODES else "auto"


def _image_bytes(item: Any) -> bytes:
    if isinstance(item, ImageData):
        return item.data or b""
    if isinstance(item, (tuple, list)) and item:
        return item[0] if isinstance(item[0], bytes) else b""
    return b""


def build_reference_fingerprints(images_data: list[Any] | None) -> list[str]:
    """Return SHA-256 content hashes in reference order."""
    return [
        hashlib.sha256(_image_bytes(item)).hexdigest()
        for item in (images_data or [])
    ]


def effective_nai_reference_mode(
    requested_mode: str, *, image_count: int
) -> str:
    mode = normalize_requested_reference_mode(requested_mode)
    if image_count <= 0:
        return ""
    return "nai_img2img" if mode == "img2img" else "nai_precise"


def validate_and_rebuild_resume_context(
    *,
    record: Any,
    images: list[ImageData],
    generator: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate persisted NAI state and rebuild reference metadata.

    Returns ``(new_context, error)``. Any missing field on an older record is
    an error: the caller must not guess reference roles or silently drop
    persisted reference/outfit information.
    """
    version = getattr(record, "reference_state_version", 0)
    if version != CURRENT_NAI_REFERENCE_STATE_VERSION:
        return None, (
            "旧任务记录缺少参考模式/参考图指纹/清洗状态，无法安全恢复；"
            "请重新提交任务"
        )
    status = str(getattr(record, "nai_clean_status", "") or "")
    if status == "cleaning":
        return None, (
            "上次 NAI 提示词清洗状态不确定，为避免重复付费清洗，"
            "不自动恢复；请重新提交任务"
        )
    if status not in {"pending", "cleaned", "disabled"}:
        return None, (
            "任务记录的 NAI 清洗状态无法识别，无法安全恢复；请重新提交任务"
        )
    if bool(getattr(record, "nai_generation_attempted", False)):
        return None, (
            "上次 NAI 生图请求已发起，结果状态不确定；为避免重复付费，"
            "不自动恢复，请检查图库后重新提交任务"
        )
    if status == "cleaned" and (
        not str(getattr(record, "cleaned_prompt", "") or "").strip()
        or not str(getattr(record, "cleaned_negative_prompt", "") or "").strip()
    ):
        return None, (
            "任务记录缺少已清洗的正面或负面提示词，无法安全恢复；"
            "请重新提交任务"
        )

    requested_mode = str(
        getattr(record, "requested_reference_mode", "") or ""
    ).strip().lower()
    if requested_mode not in VALID_REQUESTED_REFERENCE_MODES:
        return None, "任务记录的参考模式无效，无法安全恢复；请重新提交任务"

    expected_count = int(getattr(record, "reference_image_count", 0) or 0)
    persisted = list(getattr(record, "reference_fingerprints", []) or [])
    if (
        len(images) != expected_count
        or len(persisted) != expected_count
        or build_reference_fingerprints(images) != persisted
    ):
        return None, (
            "任务参考图缺失、损坏或顺序与创建记录不一致，无法安全恢复；"
            "请重新提交任务"
        )

    try:
        outfit_count = int(getattr(record, "outfit_reference_count", 0) or 0)
    except (TypeError, ValueError):
        return None, "任务记录的服装参考数量无效，无法安全恢复；请重新提交任务"
    if outfit_count < 0 or outfit_count > len(images):
        return None, "任务记录的服装参考数量超出参考图范围，无法安全恢复"
    requested_outfit_strength = getattr(
        record, "outfit_reference_strength", 1.0
    )
    outfit_strength, outfit_error = normalize_outfit_strength(
        requested_outfit_strength
    )
    if outfit_count and outfit_error:
        return None, f"任务记录的服装参考强度无效：{outfit_error}"
    if outfit_count and requested_mode == "img2img":
        return None, "任务记录同时包含服装参考和图生图模式，无法安全恢复"

    effective_mode = effective_nai_reference_mode(
        requested_mode, image_count=len(images)
    )
    context = add_reference_metadata(
        getattr(record, "nai_clean_context", {}) or {},
        generator=generator,
        image_count=len(images),
        reference_mode=effective_mode,
        outfit_reference_count=outfit_count,
        outfit_reference_strength=float(outfit_strength or 1.0),
    )
    return context, None


__all__ = (
    "CURRENT_NAI_REFERENCE_STATE_VERSION",
    "build_reference_fingerprints",
    "effective_nai_reference_mode",
    "normalize_requested_reference_mode",
    "validate_and_rebuild_resume_context",
)
