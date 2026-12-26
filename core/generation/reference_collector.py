"""Reference image collection helpers."""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from astrbot.api import logger

from ..shared.logging import log_prefix, mask_sensitive, safe_log_text, safe_log_url
from ..shared.types import AdapterType, ImageCapability, ImageData
from .gpt_image_context import (
    actual_reference_map, is_gpt_image_adapter,
    reference_source, template_reference_source,
)

if TYPE_CHECKING:
    from astrbot.api.event import AstrMessageEvent

    from .image_processor import ImageProcessor


LOG = log_prefix("Reference")
MAX_CONTEXT_IMAGE_SCAN_MESSAGES = 20


class ReferenceImageFetchError(RuntimeError):
    """A required reference image could not be downloaded or decoded."""

    def __init__(self, message: str, failures: list[str] | None = None):
        super().__init__(message)
        self.failures = list(failures or [])


def validate_outfit_reference_mode(
    reference_mode: str, outfit_reference_count: int
) -> str | None:
    """Return an error when Outfit Reference is combined with img2img."""
    try:
        count = int(outfit_reference_count or 0)
    except (TypeError, ValueError):
        count = 0
    if count > 0 and str(reference_mode or "auto").strip().lower() == "img2img":
        return (
            "Outfit Reference 仅支持精准参考模式；"
            "请在参考方式选择自动或精准参考，不要选择图生图"
        )
    return None


def merge_reference_images_by_priority(
    normal_images: list[ImageData] | None,
    outfit_images: list[ImageData] | None,
    *,
    task_id: str | None = None,
    log_context: str = "Reference",
) -> tuple[list[ImageData], int]:
    """Deduplicate by content; an image used as Outfit Reference wins.

    Normal references keep their order, followed by all distinct outfit
    references in their original order.  Any duplicate content is removed from
    the normal list so a clothing image is never also counted as a character
    reference.
    """
    normal = deduplicate_reference_images(
        list(normal_images or []),
        task_id=task_id,
        log_context=log_context,
    )
    outfit = deduplicate_reference_images(
        list(outfit_images or []),
        task_id=task_id,
        log_context=log_context,
    )
    outfit_hashes = {
        hashlib.sha256(image.data or b"").hexdigest() for image in outfit
    }
    kept_normal = [
        image
        for image in normal
        if hashlib.sha256(image.data or b"").hexdigest() not in outfit_hashes
    ]
    removed = len(normal) - len(kept_normal)
    if removed:
        task_log = log_prefix(log_context, task_id) if task_id else LOG
        logger.info(
            f"{task_log} 已将 {removed} 张重复图仅作为服装参考，"
            "不重复放入普通参考"
        )
    return [*kept_normal, *outfit], len(outfit)


def filter_template_images_for_adapter(template_images: list[tuple[str, str]], *,
    personas: list[str] | None, generator: Any, gpt_operation: str | None = None,
) -> list[tuple[str, str]]:
    """Retain all configured references; focused GPT edits skip persona-only defaults."""
    if gpt_operation == "edit" and is_gpt_image_adapter(getattr(generator,"adapter_config", None)):
        return [(label, ref) for label, ref in template_images if not str(label).startswith("人设「")]
    return template_images

# Reference sources stay in separate collectors. Add a source only in the
# collector that already owns it; do not merge these rules behind switches.
#
# | Source | Command | Tool | Current-message cache |
# | --- | --- | --- | --- |
# | Current image | yes | only with use_context_images | stores direct images |
# | Replied image | yes | only with use_context_images | no |
# | Mention avatar | yes | only avatar_references IDs | no |
# | Explicit URL/path | no | reference_images | no |
# | Preset/persona image | supplied names | supplied names | no |
# | Recent context cache | no | fallback for use_context_images | owner |


class ContextReferenceImageNotFoundError(Exception):
    """Raised when an image edit requested chat context but none was usable."""


def ensure_image_data(item: ImageData | tuple[bytes, str]) -> ImageData:
    """Normalize legacy (data, mime) tuples into ImageData."""
    if isinstance(item, ImageData):
        return item
    data, mime = item
    return ImageData(data=data, mime_type=mime)


def normalize_string_items(raw: Any) -> list[str]:
    """Normalize one or many string-like values from tool arguments."""
    if raw is None:
        return []
    if isinstance(raw, str):
        item = raw.strip()
        return [item] if item else []
    if isinstance(raw, dict):
        for key in ("url", "path", "file", "name"):
            if items := normalize_string_items(raw.get(key)):
                return items
        return []
    if isinstance(raw, Iterable):
        items: list[str] = []
        for value in raw:
            items.extend(normalize_string_items(value))
        return items
    item = str(raw).strip()
    return [item] if item else []


def image_reference_from_part(part: Any) -> str | None:
    """Extract one image reference from an OpenAI-style or AstrBot content part.

    AstrBot persists ``ImageURLPart`` as ``{"image_url": "https://..."}``, while
    assembled provider context uses ``{"image_url": {"url": "data:image/..."}}``.
    """
    part_type = (
        part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
    )
    if part_type != "image_url":
        return None

    image_url = (
        part.get("image_url")
        if isinstance(part, dict)
        else getattr(part, "image_url", None)
    )
    if isinstance(image_url, dict):
        image_url = image_url.get("url")
    elif isinstance(image_url, str):
        image_url = image_url.strip()
    else:
        image_url = getattr(image_url, "url", None)

    if isinstance(image_url, str) and image_url.strip():
        return image_url.strip()
    return None


def extract_latest_user_context_images(
    messages: Any,
    *,
    message_limit: int = MAX_CONTEXT_IMAGE_SCAN_MESSAGES,
    required_sender_id: str = "",
) -> list[str]:
    """Return image references from the latest recent image-bearing user message."""
    if (
        not isinstance(messages, Iterable)
        or isinstance(
            messages,
            (str, bytes, bytearray, dict),
        )
        or message_limit <= 0
    ):
        return []

    recent_messages = deque(messages, maxlen=message_limit)
    for message in reversed(recent_messages):
        role = (
            message.get("role")
            if isinstance(message, dict)
            else getattr(
                message,
                "role",
                None,
            )
        )
        if role != "user":
            continue
        if required_sender_id:
            sender = message.get("sender_id") if isinstance(message, dict) else getattr(message, "sender_id", None)
            if str(sender or "").strip() != required_sender_id:
                continue
        content = (
            message.get("content")
            if isinstance(message, dict)
            else getattr(
                message,
                "content",
                None,
            )
        )
        if not isinstance(content, Iterable) or isinstance(
            content,
            (str, bytes, bytearray, dict),
        ):
            continue

        references = [
            reference
            for part in content
            if (reference := image_reference_from_part(part))
        ]
        if references:
            return references
    return []


def resolve_avatar_user_id(event: Any, ref: str) -> str | None:
    """Resolve an avatar reference into a platform user id."""
    normalized = ref.strip().lower()
    if not normalized:
        return None
    if normalized == "self" and hasattr(event, "get_self_id"):
        return str(event.get_self_id())
    if normalized == "sender" and hasattr(event, "get_sender_id"):
        return str(event.get_sender_id() or event.unified_msg_origin)

    cleaned = normalized.removeprefix("qq:").removeprefix("@").strip()
    if cleaned.isdigit():
        return cleaned
    return None


def finalize_reference_images(
    images: list[ImageData],
    sources: list[dict[str, Any]],
    *,
    reference_map_out: list[dict[str, Any]] | None = None,
    task_id: str | None = None,
    log_context: str = "Reference",
) -> list[ImageData]:
    if reference_map_out is not None:
        reference_map_out.extend(actual_reference_map([ensure_image_data(img) for img in images], sources))
    return deduplicate_reference_images(images, task_id=task_id, log_context=log_context)


def deduplicate_reference_images(
    images_data: list[ImageData],
    *,
    task_id: str | None = None,
    log_context: str = "Reference",
) -> list[ImageData]:
    """Remove duplicate reference images by content hash."""
    if len(images_data) < 2:
        return images_data

    unique_images: list[ImageData] = []
    seen_hashes: set[str] = set()
    duplicate_count = 0
    for image in images_data:
        image = ensure_image_data(image)
        digest = hashlib.sha256(image.data).hexdigest()
        if digest in seen_hashes:
            duplicate_count += 1
            continue
        seen_hashes.add(digest)
        unique_images.append(image)

    if duplicate_count:
        task_log = log_prefix(log_context, task_id) if task_id else LOG
        logger.debug(f"{task_log} 已忽略 {duplicate_count} 张重复参考图")
    return unique_images


async def collect_reference_images_from_templates(
    image_processor: ImageProcessor,
    template_images: list[tuple[str, str]],
    *,
    task_id: str | None = None,
    log_context: str = "Reference",
    workspace_dir: str | None = None,
) -> list[ImageData]:
    """Download all configured preset and persona reference images.

    Args:
        image_processor: Image processor used to download or read each image.
        template_images: ``(label, reference)`` pairs in application order.
        task_id: Optional task id used in log prefixes.
        log_context: Log prefix context name.
        workspace_dir: Workspace directory used to allow local file reads.

    Returns:
        Downloaded reference images.

    Raises:
        ReferenceImageFetchError: A required template reference could not be
            obtained; the caller must stop generation instead of continuing
            with a silently incomplete reference set.
    """
    images_data: list[ImageData] = []
    failures: list[str] = []
    task_log = log_prefix(log_context, task_id) if task_id else LOG
    for template_label, template_image in template_images:
        if image_data := await image_processor.download_image(
            template_image,
            workspace_dir=workspace_dir,
        ):
            images_data.append(image_data)
        else:
            failures.append(str(template_label))
            logger.warning(
                f"{task_log} 参考图获取失败: {safe_log_text(template_label)}"
            )
    if failures:
        raise ReferenceImageFetchError(
            f"必要参考图获取失败（{len(failures)} 张）："
            + "、".join(failures[:3]),
            failures,
        )
    return images_data


async def download_reference_images(
    image_processor: ImageProcessor,
    references: Any,
    *,
    reference_label: str,
    task_id: str | None = None,
    log_context: str = "Reference",
    workspace_dir: str | None = None,
) -> list[ImageData]:
    """Download explicit reference images from URLs or local file paths."""
    images_data: list[ImageData] = []
    failures: list[str] = []
    task_log = log_prefix(log_context, task_id) if task_id else LOG
    for reference in normalize_string_items(references):
        if image_data := await image_processor.download_image(
            reference,
            workspace_dir=workspace_dir,
        ):
            images_data.append(image_data)
        else:
            failures.append(f"{reference_label}#{len(images_data) + len(failures) + 1}")
            logger.warning(
                f"{task_log} {reference_label}参考图获取失败: {safe_log_url(reference)}"
            )
    if failures:
        raise ReferenceImageFetchError(
            f"必要{reference_label}参考图获取失败（{len(failures)} 张）",
            failures,
        )
    return images_data


async def collect_command_reference_images(
    image_processor: ImageProcessor,
    event: AstrMessageEvent,
    template_images: list[tuple[str, str]],
    *,
    task_id: str,
    reference_map_out: list[dict[str, Any]] | None = None,
) -> list[ImageData]:
    """Collect command template and message reference images."""
    workspace_dir = image_processor.workspace_dir_for_origin(
        getattr(event, "unified_msg_origin", None)
    )
    images_data = await collect_reference_images_from_templates(
        image_processor,
        template_images,
        task_id=task_id,
        log_context="Task",
        workspace_dir=workspace_dir,
    )
    expected_urls = []
    url_collector = getattr(image_processor, "collect_event_image_urls", None)
    if callable(url_collector):
        expected_urls = list(dict.fromkeys(url_collector(event) or []))
    event_images = await image_processor.fetch_images_from_event(event)
    if expected_urls and len(event_images) < len(expected_urls):
        raise ReferenceImageFetchError(
            f"命令消息参考图获取不完整：期望 {len(expected_urls)} 张，"
            f"实际 {len(event_images)} 张"
        )
    images_data.extend(event_images)
    sources = [template_reference_source(label) for label, _ in template_images]
    sources.extend(reference_source("command", i) for i in range(1, len(event_images)+1))
    return finalize_reference_images(
        images_data, sources, reference_map_out=reference_map_out,
        task_id=task_id, log_context="Task",
    )


async def collect_tool_reference_images(
    image_processor: ImageProcessor,
    event: Any,
    *,
    capabilities: ImageCapability,
    reference_images: Any = None,
    context_images: Any = None,
    cached_context_images: list[ImageData] | None = None,
    use_context_images: bool = False,
    avatar_references: Any = None,
    template_images: list[tuple[str, str]] | None = None,
    task_id: str | None = None,
    reference_map_out: list[dict[str, Any]] | None = None,
) -> list[ImageData]:
    """Collect LLM tool message, template, URL/path, and avatar reference images."""
    task_log = log_prefix("LLMTool", task_id) if task_id else LOG
    if not (capabilities & ImageCapability.IMAGE_TO_IMAGE):
        if (
            reference_images
            or use_context_images
            or avatar_references
            or template_images
        ):
            logger.warning(f"{task_log} 当前适配器不支持参考图，已忽略工具参考图参数")
        return []

    images_data: list[ImageData] = []
    reference_sources: list[dict[str, Any]] = []
    avatar_user_ids: set[str] = set()
    workspace_dir = image_processor.workspace_dir_for_origin(
        getattr(event, "unified_msg_origin", None)
    )

    context_source_images: list[ImageData] = []
    if use_context_images:
        # Only actual message images count here. Mention avatars are collected
        # later through avatar_references and must not block history or cache.
        expected_urls = []
        url_collector = getattr(image_processor, "collect_event_image_urls", None)
        if callable(url_collector):
            expected_urls = list(dict.fromkeys(url_collector(event) or []))
        context_source_images = await image_processor.fetch_message_images_from_event(event)
        if expected_urls and len(context_source_images) < len(expected_urls):
            raise ReferenceImageFetchError(
                f"聊天参考图获取不完整：期望 {len(expected_urls)} 张，"
                f"实际 {len(context_source_images)} 张"
            )
        if not context_source_images and cached_context_images:
            context_source_images = [
                ensure_image_data(image) for image in cached_context_images
            ]
        if not context_source_images and context_images:
            context_source_images = await download_reference_images(
                image_processor,
                context_images,
                reference_label="上下文",
                task_id=task_id,
                log_context="LLMTool",
                workspace_dir=workspace_dir,
            )
        if not context_source_images:
            raise ContextReferenceImageNotFoundError

    if template_images:
        template_data = await collect_reference_images_from_templates(
            image_processor, template_images, task_id=task_id,
            log_context="LLMTool", workspace_dir=workspace_dir,
        )
        images_data.extend(template_data)
        reference_sources.extend(template_reference_source(label) for label, _ in template_images)

    images_data.extend(context_source_images)
    reference_sources.extend(reference_source("context", i) for i in range(1, len(context_source_images)+1))

    explicit_data = await download_reference_images(
        image_processor, reference_images, reference_label="显式",
        task_id=task_id, log_context="LLMTool", workspace_dir=workspace_dir,
    )
    images_data.extend(explicit_data)
    reference_sources.extend(reference_source("explicit", i) for i in range(1, len(explicit_data)+1))

    avatar_failures: list[str] = []
    for ref in normalize_string_items(avatar_references):
        user_id = resolve_avatar_user_id(event, ref)
        if not user_id or user_id in avatar_user_ids:
            continue
        avatar_user_ids.add(user_id)
        if avatar_data := await image_processor.get_avatar(user_id):
            images_data.append(ImageData(data=avatar_data, mime_type="image/jpeg"))
            reference_sources.append(reference_source("avatar"))
            logger.debug(
                f"{task_log} 已添加 {mask_sensitive(user_id)} 的头像作为参考图"
            )
        else:
            avatar_failures.append("头像")
    if avatar_failures:
        raise ReferenceImageFetchError(
            f"必要头像参考图获取失败（{len(avatar_failures)} 张）",
            avatar_failures,
        )

    return finalize_reference_images(
        images_data, reference_sources, reference_map_out=reference_map_out,
        task_id=task_id, log_context="LLMTool",
    )
