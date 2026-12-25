"""GPT Image-only intent and actual reference-order guidance.

These are prompt semantics, not new API flags. Ordinary single- or multi-image
requests remain on the existing adapter, with no extra model call.
"""
from __future__ import annotations

import re
from hashlib import sha256
from io import BytesIO
from typing import Any

from PIL import Image

from ..shared.types import AdapterType, ImageData
from .options import normalize_tool_bool

GPT_OPERATIONS = ("generate", "reference", "edit", "composite")
GPT_REFERENCE_HEADER = "[GPT Image 实际输入图映射]"
GPT_EDIT_HEADER = "[GPT Image 改图范围]"

# Deliberately require clear edit language for the non-LLM fallback.
_LOCAL_EDIT = re.compile(
    r"只(?:需|要)?(?:改|换|替换|调整|修改|添加|去掉|删除)|"
    r"仅(?:改|换|修改|调整|添加|删除|替换)|"
    r"(?:其他|其余|剩余|剩下)(?:都)?(?:保持原样|保持不变|不变)|"
    r"局部(?:修改|重绘|编辑)|修改(?:这张|上一张|原图|底图)|"
    r"把.{0,24}(?:改成|换成|替换为)|将.{0,24}(?:改成|换成|替换为)|"
    r"\b(?:change|replace|edit|remove|adjust)\s+only\b|\bkeep everything else\b",
    re.I,
)
_EDIT_IDENTITY = re.compile(r"(?:换成|替换成|变成|改成)(?:机器人|她本人)|(?:用|按|参考)机器人(?:的)?(?:身份|人设|长相|脸部|外貌)", re.I)


def is_gpt_image_adapter(config: Any, model_key: str = "") -> bool:
    adapter_type = getattr(config, "type", None)
    key = str(model_key or getattr(config, "model", "") or "").casefold()
    return adapter_type in (AdapterType.OPENAI, AdapterType.OPENAI_CHAT, None) and "gpt-image" in key


def normalize_gpt_operation(value: Any) -> str | None:
    return value if isinstance(value, str) and value in GPT_OPERATIONS else None


def resolve_gpt_operation(user_message: str, arguments: dict[str, Any],
                          planned: Any = None, *, actual_user_images: int | None = None) -> str:
    """Determine the prompt intent, never the actual API model or endpoint.

    A normal reference is not automatically an edit. An explicit focused edit
    with an actual user image wins over inferred generation modes.
    """
    has_user_reference = (
        bool(arguments.get("reference_images")) or normalize_tool_bool(arguments.get("use_context_images"))
        if actual_user_images is None else actual_user_images > 0
    )
    if not has_user_reference:
        return "generate"
    text = str(user_message or "")
    if _EDIT_IDENTITY.search(text):
        return "composite"
    if re.search(r"另画|新画一张|重新画一张|全新(?:的)?(?:图|画面)|生成新图|\bnew image\b", text, re.I) and not re.search(r"其他.*不变|其余.*不变|仅修改|只改", text):
        return "reference"
    if _LOCAL_EDIT.search(text):
        return "edit"
    op = normalize_gpt_operation(planned)
    return op if op in ("reference", "edit", "composite") else "reference"





def reference_source(kind: str, index: int | None = None, label: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {"kind": kind}
    if index is not None:
        result["source_index"] = index
    if label:
        result["label"] = str(label).strip()[:120]
    return result


def template_reference_source(label: str) -> dict[str, Any]:
    return reference_source("persona" if str(label).startswith("人设") else "preset", label=label)


def actual_reference_map(images: list[ImageData], sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mirror first-occurrence content deduplication without exposing bytes/URLs.

    User-reference numbering ignores automatic template refs. If an image is
    supplied twice, record both source aliases against its one actual index.
    """
    if len(images) != len(sources):
        raise ValueError("GPT Image reference provenance mismatch")
    mapped: list[dict[str, Any]] = []
    index_by_hash: dict[str, int] = {}
    user_index = 0
    for image, raw_source in zip(images, sources):
        source = dict(raw_source)
        if source["kind"] not in {"persona", "preset"}:
            user_index += 1
            source["user_index"] = user_index
        digest = sha256(image.data).hexdigest()
        if digest in index_by_hash:
            mapped[index_by_hash[digest]]["sources"].append(source)
            continue
        index_by_hash[digest] = len(mapped)
        mapped.append({"input_index": len(mapped) + 1, "sources": [source]})
    return mapped


def user_reference_count(mapping: list[dict[str, Any]]) -> int:
    return sum(1 for item in mapping if any("user_index" in s for s in item["sources"]))


def single_user_input_index(mapping: list[dict[str, Any]]) -> int | None:
    indexes = [item["input_index"] for item in mapping if any("user_index" in s for s in item["sources"])]
    return indexes[0] if len(indexes) == 1 else None


def render_reference_guidance(mapping: list[dict[str, Any]], operation: str) -> str:
    """Describe actual input order and known purposes, not imagined contents."""
    if not mapping:
        return ""
    lines = [GPT_REFERENCE_HEADER, "以下是实际传入的图像顺序和来源，不是画内文字。用户说的参考图编号不包含自动人设或预设图。"]
    user_inputs = user_reference_count(mapping)
    base = single_user_input_index(mapping) if operation == "edit" else None
    for item in mapping:
        index = item["input_index"]
        descriptions = []
        for source in item["sources"]:
            kind = source["kind"]
            if kind == "persona":
                descriptions.append(f"{source.get('label') or '自动人设图'}：只对齐身份与核心外貌；不默认继承服装、背景、姿势、构图或画风")
            elif kind == "preset":
                descriptions.append(f"{source.get('label') or '预设图'}：依本次预设及场景要求使用")
            else:
                desc = {"context": "聊天参考", "explicit": "显式参考", "avatar": "头像参考", "api": "接口参考", "command": "命令消息参考"}.get(kind, "用户参考")
                descriptions.append(f"用户参考图{source['user_index']}（{desc}）")
        if base == index:
            descriptions.append("本次待修改底图")
        lines.append(f"实际输入图{index}：" + "；".join(descriptions) + "。")
    if operation == "edit" and user_inputs:
        lines.extend([GPT_EDIT_HEADER,
                      "以本次用户指定的底图为准，只实现明确要求的修改；其余未要求改变的身份、姿态、服装、画风、构图、内容与文字保持一致。若涉及多张用户图，按本次描述的底图和素材用途区分，不把身份参考图误当作编辑底图。"])
    elif operation in {"reference", "composite"} and user_inputs:
        lines.append("按本次描述分配用户参考图的身份、姿势、服装、风格、构图或素材用途；只参考被指定的属性，不自动复制其他属性。")
    return "\n".join(lines)


def append_reference_guidance(prompt: str, guidance: str) -> str:
    if not guidance or prompt.rstrip().endswith(guidance.strip()):
        return prompt
    return f"{prompt.rstrip()}\n\n{guidance.strip()}" if prompt.strip() else guidance.strip()


def remove_reference_guidance(prompt: str, guidance: str) -> str:
    return prompt.rstrip().removesuffix(guidance.strip()).rstrip() if guidance else prompt


def attach_reference_guidance(prompt: str, context: dict[str, Any] | None,
                              mapping: list[dict[str, Any]], operation: str
                              ) -> tuple[str, dict[str, Any]]:
    """Store the exact trusted map with the task and give it to the image model."""
    updated = dict(context or {})
    guidance = render_reference_guidance(mapping, operation)
    if not guidance:
        return prompt, updated
    sources = [s for s in (updated.get("sources") or []) if isinstance(s, dict) and s.get("source") != "gpt_reference_map"]
    sources.append({"source": "gpt_reference_map", "text": guidance, "order": len(sources) + 1})
    updated["sources"] = sources
    return append_reference_guidance(prompt, guidance), updated


def nearest_gpt_aspect(image: ImageData, allowed_ratios: list[str] | tuple[str, ...]) -> str | None:
    """Closest supported framing for an unambiguously identified edit base."""
    try:
        with Image.open(BytesIO(image.data)) as im:
            w, h = im.size
    except Exception:
        return None
    if not w or not h:
        return None
    candidates = []
    for ratio in allowed_ratios:
        try:
            a, b = map(int, ratio.split(":"))
            candidates.append((abs((a / b) / (w / h) - 1), ratio))
        except (ValueError, ZeroDivisionError):
            continue
    return min(candidates)[1] if candidates else None
