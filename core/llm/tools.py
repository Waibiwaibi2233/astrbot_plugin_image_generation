"""LLM callable image generation tools."""

from __future__ import annotations

import json
import os
import re
import hashlib
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

from astrbot.api import logger
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.tool import FunctionTool, ToolExecResult
from astrbot.core.astr_agent_context import AstrAgentContext
from pydantic import Field
from pydantic.dataclasses import dataclass as pydantic_dataclass

try:
    from astrbot.core.astr_agent_runtime.tools.message_tools import (
        SendMessageToUserTool,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {
        "astrbot.core.astr_agent_runtime",
        "astrbot.core.astr_agent_runtime.tools",
        "astrbot.core.astr_agent_runtime.tools.message_tools",
    }:
        raise
    from astrbot.core.tools.message_tools import SendMessageToUserTool

from ..shared.constants import UNSPECIFIED_OPTION
from ..shared.resolution import (
    ORIENTATION_DEFAULT_ASPECT,
    detect_explicit_canvas_request,
    infer_size_sources,
    normalize_requested_resolution,
    novelai_dimensions_for_aspect_ratio,
    orientation_for,
    parse_pixel_resolution,
)
from ..config.templates import (
    STYLE_INJECTIONS,
    STYLE_INJECTION_KEYS,
    build_generation_prompt,
    extract_templates_from_prompt,
    find_named_entry,
    format_template_summary,
    normalize_name_items,
    resolve_named_templates,
)
from ..generation.image_planner import (
    CAMERA_PRESETS, PERSONAL_CAMERA_PRESETS, ImagePlanner, explicit_style, merge_plan,
    can_use_personal_camera_presets, restrict_personal_camera_presets,
)
from ..generation.options import is_explicit_size, normalize_tool_bool, split_gif_prompt_option
from ..generation.gpt_image_context import (
    attach_reference_guidance, is_gpt_image_adapter, nearest_gpt_aspect,
    normalize_gpt_operation, resolve_gpt_operation,
    single_user_input_index,
)
from ..generation.reference_collector import (
    ContextReferenceImageNotFoundError,
    ReferenceImageFetchError,
    collect_tool_reference_images,
    download_reference_images,
    extract_latest_user_context_images,
    filter_template_images_for_adapter,
    merge_reference_images_by_priority,
    normalize_string_items,
    validate_outfit_reference_mode,
)
from ..shared.logging import (
    log_prefix,
    mask_sensitive,
    safe_log_error_body,
    safe_log_text,
)
from ..shared.nai_reference import normalize_outfit_strength
from ..shared.nai_recipe_catalog import recent_recipe_ids
from ..shared.nai_artist_pool import CATEGORY_IDS, MAX_ARTISTS, MAX_CATEGORIES
from ..shared.nai_artist_pool import CHARACTER_FACETS
from ..shared.nai_clean_context import (
    add_reference_metadata,
    build_nai_clean_context,
    build_prompt_sources,
    collect_locked_tags,
)
from ..shared.types import AdapterType, ImageCapability, ImageData
from ..tasks.ids import new_task_id
from ..tasks.models import GenerationTaskCreationError
from .preset_text import (
    ASPECT_RATIO_OPTIONS,
    RESOLUTION_OPTIONS,
    _format_persona_detail,
    _format_preset_detail,
    normalize_preset_edit_action,
    normalize_preset_query_category,
    normalize_task_action,
    validate_preset_options,
)

LOG = log_prefix("LLMTool")


def extract_event(context: ContextWrapper[AstrAgentContext] | dict[str, Any]) -> Any:
    """Extract AstrBot message event from different tool context wrappers."""
    wrapped_context = getattr(context, "context", None)
    if event := getattr(wrapped_context, "event", None):
        return event
    if event := getattr(context, "event", None):
        return event
    if isinstance(context, dict):
        return context.get("event")
    return None


async def _start_generation_task(
    plugin: Any,
    event: Any,
    *,
    gif_requested: bool = False,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    size_sources: dict[str, str] | None = None,
    reference_images: Any = None,
    context_images: Any = None,
    cached_context_images: list[ImageData] | None = None,
    use_context_images: bool = False,
    avatar_references: Any = None,
    template_images: list[tuple[str, str]] | None = None,
    preset_or_persona: str | None = None,
    preset_label: str = "预设",
    presets: list[str] | None = None,
    personas: list[str] | None = None,
    image_count: int = 1,
    bound_model_key: str,
    bound_adapter_type: AdapterType | None = None,
    reference_mode: str = "auto",
    outfit_reference_images: Any = None,
    outfit_reference_strength: float = 1.0,
    outfit_reference_from_context: bool = False,
    nai_clean_context: dict[str, Any] | None = None,
    gpt_operation: str | None = None,
    gpt_preserve_frame: bool = False,
) -> ToolExecResult:
    """Validate and schedule using the server-bound model snapshot, never LLM arguments."""
    if not bound_model_key:
        return "❌ 当前会话尚未配置生图模型，请使用 /生图模型 查看。"
    try:
        generator, model_key = plugin.prepare_generation_model(
            event.unified_msg_origin, requested_model=bound_model_key, server_bound=True
        )
    except GenerationTaskCreationError as exc:
        if exc.code == "model_not_found":
            return f"❌ {exc.message}。请使用 /生图模型 查看或切换。"
        return f"❌ {exc.message}"

    adapter_type = getattr(
        getattr(generator, "adapter_config", None), "type", None
    )
    gpt_image = is_gpt_image_adapter(getattr(generator, "adapter_config", None), model_key)
    if model_key != bound_model_key or (bound_adapter_type is not None and adapter_type != bound_adapter_type):
        return "❌ 当前生图模型配置已变化，请重新发起生图。"
    normalized_resolution, resolution_error = normalize_requested_resolution(
        resolution, adapter_type
    )
    if resolution_error:
        return f"❌ {resolution_error}"
    if normalized_resolution is not None:
        resolution = normalized_resolution

    outfit_strength = 1.0
    if adapter_type == AdapterType.NOVELAI:
        outfit_strength, outfit_error = normalize_outfit_strength(
            outfit_reference_strength
        )
        if outfit_error:
            return f"❌ {outfit_error}"
        outfit_strength = float(outfit_strength)
    else:
        # Outfit Reference is a NovelAI-only feature.
        outfit_reference_images = None
        outfit_reference_from_context = False

    capabilities = generator.adapter.get_capabilities()
    if use_context_images and not (capabilities & ImageCapability.IMAGE_TO_IMAGE):
        return "❌ 当前模型不支持图生图，无法按要求修改图片"
    outfit_mode_error = validate_outfit_reference_mode(
        reference_mode,
        1 if (outfit_reference_images or outfit_reference_from_context) else 0,
    )
    if adapter_type == AdapterType.NOVELAI and outfit_mode_error:
        return (
            "❌ Outfit Reference 仅支持精准参考模式，不能与图生图同时使用；"
            "请保持 reference_mode=auto（或 precise）。"
        )

    image_count = plugin.normalize_image_count(image_count)
    is_usage_limit_admin = plugin.is_usage_limit_admin(event)

    check_result = plugin.usage_manager.check_rate_limit(
        event.unified_msg_origin,
        is_admin=is_usage_limit_admin,
        requested_count=image_count,
        sender_id=event.get_sender_id(),
        message_type=event.get_message_type(),
        group_id=event.get_group_id(),
    )
    if isinstance(check_result, str):
        if check_result:
            masked_uid = mask_sensitive(event.unified_msg_origin)
            logger.info(f"{LOG} 工具调用触发限制: {check_result} (用户: {masked_uid})")
        return check_result

    prompt_allowed, prompt_reason = await plugin.safety_auditor.audit_prompt(
        prompt,
        event.unified_msg_origin,
    )
    if not prompt_allowed:
        return f"❌ 提示词审核未通过: {prompt_reason}"

    if rejection := plugin.task_manager.get_generation_queue_rejection():
        code, message = rejection
        return f"❌ 生图任务提交失败: {message} ({code})"

    task_id = new_task_id()
    try:
        template_images = filter_template_images_for_adapter(
            template_images or [], personas=personas, generator=generator,
            **({"gpt_operation": gpt_operation} if gpt_image else {}),
        )
        explicit_nai_edit = adapter_type == AdapterType.NOVELAI and str(reference_mode or "auto").strip().lower() == "img2img"
        if explicit_nai_edit:
            template_images = []
        gpt_reference_map: list[dict[str, Any]] = []
        try:
            images_data = await collect_tool_reference_images(
                plugin.image_processor,
                event,
                capabilities=capabilities,
                reference_images=reference_images,
                context_images=context_images,
                cached_context_images=cached_context_images,
                use_context_images=use_context_images,
                avatar_references=avatar_references,
                template_images=template_images,
                task_id=task_id,
                **({"reference_map_out": gpt_reference_map} if gpt_image else {}),
            )
        except ContextReferenceImageNotFoundError:
            raise
        except ReferenceImageFetchError as exc:
            logger.warning(
                f"{log_prefix('LLMTool', task_id)} {safe_log_text(str(exc), 240)}"
            )
            return f"❌ 必要参考图获取失败，已停止生图: {exc}"
        except Exception as exc:
            logger.error(
                f"{log_prefix('LLMTool', task_id)} 处理参考图失败: {safe_log_error_body(exc, 200)}",
                exc_info=True,
            )
            return (
                f"❌ 参考图处理失败，已停止生图: "
                f"{safe_log_error_body(exc, 160)}"
            )

        if explicit_nai_edit and len(images_data) != 1:
            return "❌ NAI 图生图需要且仅允许一张明确底图，请重新指定用户图片。已停止生图。"
        outfit_reference_count = 0
        outfit_requested = bool(outfit_reference_images or outfit_reference_from_context)
        if outfit_requested and (
            capabilities & ImageCapability.IMAGE_TO_IMAGE
        ):
            outfit_images: list[ImageData] = []
            try:
                workspace_dir = plugin.image_processor.workspace_dir_for_origin(
                    event.unified_msg_origin
                )
                if outfit_reference_images:
                    outfit_images.extend(
                        await download_reference_images(
                            plugin.image_processor,
                            outfit_reference_images,
                            reference_label="服装参考",
                            task_id=task_id,
                            log_context="LLMTool",
                            workspace_dir=workspace_dir,
                        )
                    )
                if outfit_reference_from_context:
                    url_collector = getattr(
                        plugin.image_processor,
                        "collect_event_image_urls",
                        None,
                    )
                    expected_urls = (
                        list(dict.fromkeys(url_collector(event) or []))
                        if callable(url_collector)
                        else []
                    )
                    context_outfits = await plugin.image_processor.fetch_message_images_from_event(event)
                    if expected_urls and len(context_outfits) < len(expected_urls):
                        raise ReferenceImageFetchError(
                            f"服装参考聊天图获取不完整：期望 {len(expected_urls)} 张，"
                            f"实际 {len(context_outfits)} 张"
                        )
                    if (
                        not context_outfits
                        and not expected_urls
                        and cached_context_images
                    ):
                        context_outfits = [
                            image for image in cached_context_images if image
                        ]
                    if (
                        not context_outfits
                        and not expected_urls
                        and context_images
                    ):
                        context_outfits = await download_reference_images(
                            plugin.image_processor,
                            context_images,
                            reference_label="服装上下文",
                            task_id=task_id,
                            log_context="LLMTool",
                            workspace_dir=workspace_dir,
                        )
                    if not context_outfits:
                        return (
                            "❌ 未找到可用于服装参考的聊天图片；"
                            "请重新发送服装图或引用该图片后再试。"
                        )
                    outfit_images.extend(context_outfits)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    f"{log_prefix('LLMTool', task_id)} 处理服装参考图失败: "
                    f"{safe_log_error_body(exc, 200)}",
                    exc_info=True,
                )
                return f"❌ 服装参考图处理失败: {safe_log_error_body(exc, 160)}"

            images_data, outfit_reference_count = (
                merge_reference_images_by_priority(
                    images_data,
                    outfit_images,
                    task_id=task_id,
                    log_context="LLMTool",
                )
            )
            if not outfit_reference_count:
                return "❌ 未获取到可用的服装参考图，请检查图片或重新发送后再试。"
            logger.info(
                f"{log_prefix('LLMTool', task_id)} 已收集服装参考图 {outfit_reference_count} 张"
                f"（来源：{'聊天图片' if outfit_reference_from_context else 'URL'}），"
                f"强度 {outfit_strength:g}"
            )

        reference_image_count = len(images_data)
        final_reference_mode = ""
        if adapter_type == AdapterType.NOVELAI and images_data:
            final_reference_mode = (
                "nai_img2img"
                if str(reference_mode or "auto").strip().lower() == "img2img"
                else "nai_precise"
            )
        nai_clean_context = add_reference_metadata(
            nai_clean_context,
            generator=generator,
            image_count=len(images_data),
            reference_mode=final_reference_mode,
            outfit_reference_count=outfit_reference_count,
            outfit_reference_strength=outfit_strength,
        )

        if gpt_image and gpt_reference_map:
            operation = normalize_gpt_operation(gpt_operation) or "reference"
            prompt, nai_clean_context = attach_reference_guidance(
                prompt, nai_clean_context, gpt_reference_map, operation
            )
            if gpt_preserve_frame and operation == "edit":
                base_index = single_user_input_index(gpt_reference_map)
                if base_index is not None:
                    aspect_ratio = nearest_gpt_aspect(images_data[base_index - 1], ASPECT_RATIO_OPTIONS) or aspect_ratio
        record = plugin.create_generation_task(
            task_id=task_id,
            source="LLM工具",
            prompt=prompt,
            images_data=images_data,
            unified_msg_origin=event.unified_msg_origin,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            size_sources=size_sources,
            image_count=image_count,
            is_usage_limit_admin=is_usage_limit_admin,
            preset=preset_or_persona,
            preset_label=preset_label,
            presets=presets,
            personas=personas,
            source_event=event,
            gif_requested=gif_requested,
            model=model_key,
            reference_mode=reference_mode,
            requested_model=bound_model_key,
            server_bound_model=True,
            server_bound_adapter_type=bound_adapter_type,
            outfit_reference_count=outfit_reference_count,
            outfit_reference_strength=outfit_strength,
            nai_clean_context=nai_clean_context or None,
        )
    except GenerationTaskCreationError as exc:
        return f"❌ 生图任务提交失败: {exc.message} ({exc.code})"
    except ContextReferenceImageNotFoundError:
        return "❌ 未找到可用的聊天图片，已取消改图任务；请重新发送或引用图片后再试"
    except Exception as exc:
        logger.error(
            f"{log_prefix('LLMTool', task_id)} 生图任务提交前处理失败: {safe_log_error_body(exc, 200)}",
            exc_info=True,
        )
        return f"❌ 生图任务提交失败: {safe_log_error_body(exc, 160)}"

    return plugin.llm_result_handler.format_tool_start_result(
        prompt=prompt,
        reference_image_count=reference_image_count,
        preset=preset_or_persona,
        preset_label=preset_label,
        presets=presets,
        personas=personas,
        aspect_ratio=aspect_ratio,
        resolution=resolution,
        image_count=image_count,
        task_id=task_id,
        model=record.model,
    )


_GENERIC_PORTRAIT_PATTERN = re.compile(
    r"^(?:请|帮我|给我)?(?:拍|画|来|出)?(?:一?[张个])?"
    r"(?:照|照片|自拍|人像|肖像)"
    r"(?:吧|呗)?[。！!？?，,\s]*$"
)


def resolve_persona_selection(
    kwargs: dict[str, Any],
    personas: dict[str, Any],
    prompt_text: str,
) -> tuple[list[str], str | None]:
    """决定本次生图要不要套用已配置的人设。

    主角由 subject 明确声明，只有 self 可使用配置中的机器人角色人设。
    无已配置人设时不猜测身份；多个可选人设时要求明确选择。
    other/none 不注入机器人身份参考或角色描述。

    Args:
        kwargs: 工具调用的原始参数，可能被写入标准化后的 persona。
        personas: 已配置的人设字典。
        prompt_text: 本次画面描述，仅用于识别「完全没提对象」的泛指人像请求。

    Returns:
        (要解析的人设名列表, 错误文案)。列表为空表示不套任何人设。
    """
    raw_subject = kwargs.get("subject")
    subject = str(raw_subject or "").strip().lower()
    names = normalize_name_items(kwargs.get("persona"))

    if subject and subject not in {"self", "other", "none"}:
        return [], "❌ subject 只能填 self、other 或 none，请按用户要求重新调用。"

    if not subject:
        if names:
            subject = "self"
        elif _GENERIC_PORTRAIT_PATTERN.match(str(prompt_text or "").strip()):
            subject = "self"
        else:
            return [], (
                "❌ 缺少 subject，请按用户原话重新调用："
                "拍机器人本人、或没指定对象的拍照/自拍/人像选 self；"
                "指定了别的角色选 other；纯风景或物品选 none。"
            )

    kwargs["subject"] = subject
    if subject in {"other", "none"}:
        if names:
            return [], (
                f"❌ subject={subject} 时 persona 必须留空，"
                "其他角色的名字和外貌请写进 prompt。"
            )
        return [], None

    if not names:
        available = [name for name, value in personas.items() if value is not None]
        if len(available) == 1:
            kwargs["persona"] = available[0]
            names = available
        elif len(available) > 1:
            return [], (
                "❌ 已配置多个人设，subject=self 时请明确传入 persona，"
                "不要猜测要使用哪个身份。"
            )
        # A public installation may have no persona at all. Make a generic
        # image from the supplied prompt, without injecting a made-up identity.
    kwargs["subject"] = subject
    return names, None


def _orientation_of_nai_ratio(value: Any) -> str | None:
    dims, error = novelai_dimensions_for_aspect_ratio(value)
    if error or dims is None:
        return None
    return orientation_for(*dims)


def _orientation_of_nai_resolution(value: Any) -> str | None:
    dims = parse_pixel_resolution(value)
    if dims is None:
        return None
    return orientation_for(*dims)


def _select_tool_size_choices(
    *,
    user_intent: dict[str, Any],
    raw_aspect_ratio: Any,
    raw_resolution: Any,
) -> dict[str, str | None]:
    """Reconcile a user's explicit framing with LLM structured arguments.

    Returns the LLM/user override values and their sources.  No template or
    global default is accepted here as an explicit choice; those remain the
    caller's baseline when the returned value is None.
    """
    llm_aspect = (
        str(raw_aspect_ratio).strip()
        if is_explicit_size(raw_aspect_ratio)
        else None
    )
    llm_resolution = (
        str(raw_resolution).strip()
        if is_explicit_size(raw_resolution)
        else None
    )
    user_aspect = user_intent.get("aspect_ratio")
    user_orientation = user_intent.get("orientation")
    user_resolution = user_intent.get("resolution")

    chosen_aspect: str | None = None
    aspect_source: str | None = None
    chosen_resolution: str | None = None
    resolution_source: str | None = None

    if user_aspect:
        chosen_aspect = str(user_aspect)
        aspect_source = "user"
        if user_resolution:
            chosen_resolution = str(user_resolution)
            resolution_source = "user"
        elif llm_resolution is not None:
            chosen_resolution = llm_resolution
            resolution_source = "llm"
        return {
            "aspect_ratio": chosen_aspect,
            "aspect_ratio_source": aspect_source,
            "resolution": chosen_resolution,
            "resolution_source": resolution_source,
            "orientation_source": "user" if user_orientation else None,
        }

    if user_resolution:
        chosen_resolution = str(user_resolution)
        resolution_source = "user"

    if user_orientation:
        aspect_ok = (
            llm_aspect is not None
            and _orientation_of_nai_ratio(llm_aspect) == user_orientation
        )
        resolution_ok = (
            llm_resolution is not None
            and _orientation_of_nai_resolution(llm_resolution)
            == user_orientation
        )
        if aspect_ok:
            chosen_aspect = llm_aspect
            aspect_source = "llm"
        if resolution_ok and resolution_source != "user":
            chosen_resolution = llm_resolution
            resolution_source = "llm"
        if chosen_aspect is None and chosen_resolution is None:
            chosen_aspect = ORIENTATION_DEFAULT_ASPECT[user_orientation]
            aspect_source = "user"
        return {
            "aspect_ratio": chosen_aspect,
            "aspect_ratio_source": aspect_source,
            "resolution": chosen_resolution,
            "resolution_source": resolution_source,
            "orientation_source": "user",
        }

    if chosen_resolution is None:
        if llm_aspect is not None:
            chosen_aspect = llm_aspect
            aspect_source = "llm"
        if llm_resolution is not None:
            chosen_resolution = llm_resolution
            resolution_source = "llm"
    elif llm_aspect is not None:
        # User explicitly chose a pixel size; LLM's ratio stays a lower-priority
        # candidate and the shared resolver will honor the user pixel size.
        chosen_aspect = llm_aspect
        aspect_source = "llm"

    return {
        "aspect_ratio": chosen_aspect,
        "aspect_ratio_source": aspect_source,
        "resolution": chosen_resolution,
        "resolution_source": resolution_source,
        "orientation_source": None,
    }


@pydantic_dataclass
class ImageGenerationTool(FunctionTool[AstrAgentContext]):
    """Unified image generation tool callable by the LLM."""

    name: str = "generate_image"
    description: str = (
        "使用当前会话已生效的生图模型生成或修改图片；支持普通生图、多预设、自拍、人像、头像和多个人设照片。"
        "生图模型只能由用户通过 /生图模型 指令或受信任的管理入口切换。不得自行换模型；"
        "用户要求换模型时，先请用户执行 /生图模型 切换，不用自然语言代替该指令。"
        "插件会自主规划画幅、拍摄预设和画风；NovelAI 还会规划美术方向和人物视觉偏好。只需描述画面与明确要求。"
        "每次调用必须先填 subject 声明画面主角：画机器人本人、或用户只说“拍张照/来张自拍/画个人像”"
        "没指定对象时填 self；用户要别的角色或别的人时填 other，并把该角色的外貌、名字写进 prompt，"
        "此时 persona 必须留空；只画风景、物品、场景时填 none。"
        "persona 只在 subject=self 时按需填写，仅配置一个人设时可自动套用，多个时明确选择。"
        "修改用户当前消息、引用消息或此前聊天中的图片时，必须将 use_context_images 设为 true，"
        "不要只在 prompt 中描述‘参考图’。"
        "当用户发来服装/穿搭图并说要让人物穿这套/这件/同款衣服时，必须使用服装参考功能："
        "若图在聊天中（当前消息或引用消息）设置 outfit_reference_from_context=true，"
        "若图是 URL 则填 outfit_reference_images；不要把服装图当普通参考图，"
        "不要让用户去 WebUI 手动配置。服装参考仅适用于 NovelAI 精准参考。"
    )
    parameters: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "生图时使用的额外提示词。仅在用户明确要求 GIF 动图时，在提示词末尾加空格和 gif。设置 preset 或 persona 时可留空。",
                },
                "preset": {
                    "type": "string",
                    "description": "拍摄方式明确时须在本字段填写对应的预设名称：别人拍机器人填「他拍」，前置直拍填「自拍」，拍镜中像填「对镜自拍」；仅在 prompt 描述拍法不算填写。未指定拍法的普通插画可省略本字段。一个或多个已配置的预设名称，多个名称用空格分隔。预设自带的宽高比/分辨率是低优先级默认；如果本次构图需要主动选择画幅，仍应在 aspect_ratio 明确写出，以覆盖预设默认。",
                },
                "persona": {
                    "type": "string",
                    "description": (
                        "可选，已配置的人设名，多个用空格分隔。"
                        "subject=self 且只有一个已配置人设时可留空；"
                        "subject=other 或 none 时必须留空，其他角色的名字和外貌写进 prompt。"
                    ),
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": (
                        "本次成图的宽高比。必须把最终选定的画幅写在 aspect_ratio 或 resolution 中，"
                        "不能只写在自然语言 prompt 里。用户明确提出横图、竖图、方图、宽高比或像素尺寸时，"
                        "必须优先遵守。用户未明确提出时，你应根据人物数量与空间关系、姿势动作与取景范围、"
                        "场景布局与环境规模、主体与背景的视觉平衡、叙事、景别和构图美感，主动设计并选择一个比例："
                        "不要默认竖图，不要每次让用户补充画幅，也不要机械地根据单个姿势或关键词决定。"
                        "可参考但不必强制绑定：单人半身/肖像可优先考虑 3:4；直立全身可考虑 2:3；"
                        "双人并肩或横向展开的场景可考虑 4:3、3:2；宽景或横向动作可考虑 16:9；"
                        "手机壁纸可考虑 9:16；方形头像可考虑 1:1。可依据实际构图自主调整。"
                        "不要把「横躺」「侧卧」「全身」等姿势描述当作画幅依据。"
                        "resolution 与 aspect_ratio 不应同时填写相互冲突的值。"
                        "「不指定」和省略只用于确实想沿用预设/默认设置的少数情况，不能成为逃避自主构图决策的常用选项。"
                    ),
                    "enum": ASPECT_RATIO_OPTIONS,
                    "default": "不指定",
                },
                "resolution": {
                    "type": "string",
                    "description": (
                        "输出像素尺寸/分辨率。对 NovelAI，通常应通过 aspect_ratio 表达画幅，本字段留空或填'不指定'，"
                        "由系统把比例映射到合法尺寸；只有用户明确指定像素尺寸（或确有必要指定特殊尺寸）时才填写，"
                        "例如 832×1216（竖图）、1216×832（横图）、1024×1024（方图）、"
                        "512×768、768×512、1344×768（宽屏近似16:9）、768×1344（竖屏近似9:16），"
                        "或自定义 '宽×高'（64–1600、64 的倍数、总像素≤1048576）。"
                        "resolution 与 aspect_ratio 不应同时填写相互冲突的值；若同时填写，二者必须合理近似。"
                        "通用档位 1K/1.5K/2K/4K 对 NovelAI 不当作像素尺寸；其他模型沿用各自的分辨率规则。"
                        "'不指定'仅用于确实想沿用预设/全局默认的情况。"
                    ),
                    "default": "不指定",
                },
                "image_count": {
                    "type": "integer",
                    "description": "本次任务要生成的图片数量。",
                    "minimum": 1,
                    "default": 1,
                },
                "avatar_references": {
                    "type": "array",
                    "description": "可选。使用头像作为参考图时填写：'self' 表示自己，'sender' 表示发送者，也可填写用户 ID。",
                    "items": {"type": "string"},
                },
                "artist_categories": {
                    "type": "array",
                    "description": (
                        "仅 NovelAI。常规应主动填写 1～3 个最适配的美术类别代码，即使用户未指定风格也自主决定。"
                        "不要输出全部类别，不因分不清就省略。类别与独立的人物视觉偏好分别选择。"
                        "可以跨类别搭配，插件会随机抽取候选画师；如确有主画风，可另填 artist_primary_category。"
                        "A动画赛璐璐、B清新日系日常、C清透唯美细线、D柔和渐变与光泽、"
                        "E高精度商业游戏CG、F动漫厚涂与绘画感、G水彩淡彩与传统媒介、"
                        "H电影感与强光影、I幻想与华丽设计、J现代图形化与强配色、"
                        "K漫画与清线同人、L动漫半写实／2.5D、M风格化3D／精细动漫NPR／三渲二（动漫游戏渲染、三维体积、分材质高光）、"
                        "N精致角色立绘、O环境概念艺术。"
                        "精细动漫三维游戏渲染、NPR／三渲二优先考虑 M 类；普通二维商业游戏 CG 属于 E 等适配方向。多类别中若明确以三维渲染为主，可选 M 为主类，辅助类别按实际媒介相容性决定。"
                        "不要依据类别规模决定画风。仅在用户明确不要新增画师时可填空数组；非 NovelAI 会话省略。"
                        "旧入口未提供类别时全库抽样只是兼容兜底，不是推荐流程。"
                        "用户明确指定的画师用 artist:原名 写入 prompt。"
                    ),
                    "items": {"type": "string", "enum": list(CATEGORY_IDS)},
                    "maxItems": MAX_CATEGORIES,
                },
                "artist_primary_category": {
                    "type": "string",
                    "enum": list(CATEGORY_IDS),
                    "description": (
                        "仅 NovelAI。可选的主画风类别，必须是 artist_categories 已选的 2～3 个类别之一。"
                        "仅当画面具有清晰主导艺术方向时选定一个，其余已选类别作为兼容辅助。"
                        "只有一个类别、无明确主画风或多个风格同等重要时省略。不必选择辅助类别凑数。"
                    ),
                },
                "artist_character_style": {
                    "type": "object",
                    "description": (
                        "仅 NovelAI。独立于 artist_categories 的人物视觉风格偏好，不占美术类别名额。"
                        "有人物时主动判断哪些维度适合本次设计；用户直接提出人物视觉要求时优先匹配对应维度。"
                        "无明确要求时可根据角色设定、美术方向和画面情绪自主推断确实有用的维度；"
                        "偏好只用于画师软排序，不是对人物外貌的强制改写。"
                        "无人物或没有适用维度时填 {}，不能为了填参数强行猜测。"
                        "各维度可多选、不必填全；不得猜测或修改角色年龄、身份、锁定特征。"
                        "如果选择了人物风格维度，还应按实际来源填写 artist_character_style_source。"
                    ),
                    "properties": {
                        "eyes": {
                            "type": "array",
                            "description": "眼形：round圆润，natural自然，slender修长。",
                            "items": {"type": "string", "enum": list(CHARACTER_FACETS["eyes"])},
                        },
                        "face": {
                            "type": "array",
                            "description": "脸部轮廓：round圆润，soft柔和，defined棱角较明确。",
                            "items": {"type": "string", "enum": list(CHARACTER_FACETS["face"])},
                        },
                        "presentation": {
                            "type": "array",
                            "description": (
                                "视觉气质：cute可爱、gentle温柔、cool清冷、elegant优雅、"
                                "cartoon卡通化、neutral中性自然。气质不等同于真实年龄。"
                            ),
                            "items": {"type": "string", "enum": list(CHARACTER_FACETS["presentation"])},
                        },
                    },
                    "additionalProperties": False,
                },
                "artist_character_style_source": {
                    "type": "string",
                    "enum": ["explicit", "inferred"],
                    "description": (
                        "仅 NovelAI。人物视觉偏好的来源：只有所有已选维度均由用户直接明确指定，才填 explicit；"
                        "自行推断、混合明确与推断、或者不确定来源，一律填 inferred。"
                        "若 artist_character_style 为空对象，填 inferred（插件不记录空偏好）；兼容旧入口时缺省按 inferred。"
                    ),
                },
                "artist_count": {
                    "type": "integer",
                    "description": f"仅 NovelAI。可选画师数量提示，0～{MAX_ARTISTS}；0 表示不新增，省略则由清洗器自主决定。包括指定画师在内总数不得超过 {MAX_ARTISTS} 位，不设常规数量、不要求凑数。",
                    "minimum": 0,
                    "maximum": MAX_ARTISTS,
                },
                "reference_images": {
                    "type": "array",
                    "description": "可选。普通参考图（人物/姿势/构图/画风）列表，支持 http(s) 网络图片 URL。仅 NovelAI 的默认 Character 精准参考只保留角色身份与外貌，不锁定画风与原始服装；其他模型仍按普通参考图用于人物、姿势、构图和画风参考。若图片是服装/穿搭参考、目的是让人物穿这套/同款衣服，不要放这里，改用 outfit_reference_images 或 outfit_reference_from_context。",
                    "items": {"type": "string"},
                },
                "outfit_reference_images": {
                    "type": "array",
                    "description": (
                        "可选，仅 NovelAI：服装参考图（Outfit Reference）列表，"
                        "支持 http(s) 图片 URL。只参考图里的服装，不作为角色参考；"
                        "可与默认人设参考图并存，默认精准参考会按 costume 发送。"
                        "若服装图在聊天消息中，不要填这个字段，改用 "
                        "outfit_reference_from_context=true。"
                    ),
                    "items": {"type": "string"},
                },
                "outfit_reference_from_context": {
                    "type": "boolean",
                    "description": (
                        "仅 NovelAI：当用户在当前消息或引用消息里发来服装/穿搭图片，"
                        "并说让人物“穿这套/穿这件/同款衣服/参考这套服装”时设为 true；"
                        "插件会自动取当前消息（或最近的聊天图片）作为 Outfit Reference，"
                        "只参考服装，强度用 outfit_reference_strength（1.0–1.5，默认 1.0）。"
                        "不要为了取这张服装图而设置 use_context_images=true；"
                        "如果该图还要作为人物/姿势/画风参考，才另外设置 use_context_images。"
                        "纯文生图或服装图是 URL 时不用这个参数。"
                    ),
                },
                "outfit_reference_strength": {
                    "type": "number",
                    "description": (
                        "仅 NovelAI 服装参考强度，范围 1.0–1.5，默认 1.0。"
                        "用户指定强度时按指定值传，用户未指定时用 1.0。"
                    ),
                    "minimum": 1.0,
                    "maximum": 1.5,
                    "default": 1.0,
                },
                "use_context_images": {
                    "type": "boolean",
                    "description": "是否使用聊天中的图片作为普通参考图（改图，参考人物、姿势、构图或画风）。修改当前消息、引用消息、上一张图或近期聊天图片时必须设为 true，插件会自动取图；纯文生图设为 false。仅 NovelAI 的默认 Character 精准参考只保留角色身份与外貌，不锁定画风与原始服装；其他模型仍允许按普通参考图参考姿势、构图和画风。如果聊天图片只是服装/穿搭参考（让角色穿这套/同款衣服），应改用 outfit_reference_from_context=true，而不是本参数。",
                },
                "reference_mode": {
                    "type": "string",
                    "enum": ["auto", "precise", "img2img"],
                    "description": (
                        "仅 NovelAI：参考模式。默认 auto——只要有参考图就走精准参考"
                        "（Character，仅参考角色身份与外貌，不锁定画风与原始服装），"
                        "不是图生图。只有用户明确说"
                        "「用图生图」「img2img」「改图/重绘」时才填 img2img；"
                        "用户明确要求精准参考/角色参考时填 precise。"
                        "use_context_images 只负责取聊天图片，不代表模式选择。"
                    ),
                },
                "subject": {
                    "type": "string",
                    "enum": ["self", "other", "none"],
                    "description": (
                        "必填。本次画面主角是谁，决定要不要套用机器人自己的人设："
                        "self = 机器人本人（含没指定对象的「拍张照」「来张自拍」「画个人像」）；"
                        "other = 指定了别的角色或别的人（哪怕只给了外貌描述、或要求画参考图里的人）；"
                        "none = 只画风景、物品、场景，明确不要人物。"
                        "只在用户确实指机器人或完全没指对象时选 self，不要因为画面里有女孩就选 self。"
                    ),
                },
                "style": {
                    "type": "string",
                    "description": "旧画风预设。非 NovelAI：机器人普通新图沿用原来从库内画风自主选择的规则；用户点名库内画风时填对应档，需要照片级实拍质感时可填「写实照片」，「半写实」填「半写实插画」；库外画风如水彩时省略并由 prompt 描述。Q 版表情包及保留底图画风的编辑沿用原流程。NovelAI：用 artist_categories 主动选择美术方向；只有用户明确点名对应旧预设时才填 style，未指定则省略，避免额外套入不必要的固定画风。NAI 会将真人实拍转换成 ACG 表现。",
                    "enum": ["柔和 2.5D", "水光质感", "手绘厚涂", "半写实插画", "写实照片"],
                },
            },
            "required": ["subject"],
        }
    )

    plugin: Any = None

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Execute the image generation tool call."""
        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        prompt, gif_requested = split_gif_prompt_option(kwargs.get("prompt", ""))
        prompt = prompt.strip()
        raw_aspect_ratio = kwargs.get("aspect_ratio")
        raw_resolution = kwargs.get("resolution")

        probe_event = extract_event(context)
        _umo = getattr(probe_event, "unified_msg_origin", None)
        if kwargs.get("model"):
            # Old or injected tool calls may still contain this retired field.
            # Never route it to model resolution, log only the fact of omission.
            logger.warning(f"{LOG} 已忽略 LLM 的旧 model 覆盖参数；使用当前会话模型")
        if not probe_event or not _umo:
            return "❌ 缺少当前会话，无法确定生图模型。"
        try:
            _model_setting, _resolved_cfg = plugin.resolve_session_model(_umo)
            _model_setting = str(_model_setting or "")
            _resolved_adapter_type = getattr(_resolved_cfg, "type", None)
        except Exception:
            return "❌ 当前会话生图模型解析失败，请检查模型配置。"
        if not _model_setting:
            return "❌ 当前会话尚未配置生图模型，请使用 /生图模型 查看。"
        _model_setting_lower = _model_setting.lower()
        _is_novelai = _resolved_adapter_type == AdapterType.NOVELAI or (
            _resolved_adapter_type is None
            and (
                _model_setting_lower.startswith("novelai/")
                or "nai-diffusion" in _model_setting_lower
            )
        )

        def _ornamental_default(value: Any, fallback: str) -> str:
            """Old non-NAI behavior: omitted/不指定 falls back to the default."""
            text = str(value or "").strip()
            if not text or text == UNSPECIFIED_OPTION:
                return str(fallback)
            return text

        raw_user_message = getattr(probe_event, "message_str", "") or ""
        if not isinstance(raw_user_message, str):
            raw_user_message = str(raw_user_message)
        persona_names, subject_error = resolve_persona_selection(
            kwargs, plugin.config_manager.personas, prompt
        )
        if subject_error:
            return subject_error
        # The three personal camera presets must never cross the subject
        # boundary, regardless of legacy input or planner availability.
        restrict_personal_camera_presets(kwargs)
        if _is_novelai:
            # The declared subject takes precedence even over old optional
            # upstream facets, including the planner-disabled/fallback path.
            if kwargs.get("subject") == "none":
                kwargs.pop("artist_character_style", None)
                kwargs.pop("artist_character_style_source", None)
            _, canvas_error = detect_explicit_canvas_request(raw_user_message)
            if canvas_error:
                return f"❌ {canvas_error}"
        if kwargs.get("avatar_references"):
            return "❌ 当前工具不支持头像参考参数，请明确发送或引用图片。未发起生图。"
        # Stage planning before templates and canvas; no model override or image API call.
        _is_gpt_image = is_gpt_image_adapter(_resolved_cfg, _model_setting)
        gpt_operation = None
        gpt_preserve_frame = False
        if _is_gpt_image:
            # Older runners may still supply NAI-only outfit fields. Translate
            # them into ordinary references instead of silently dropping images.
            legacy_outfits = normalize_string_items(kwargs.get("outfit_reference_images"))
            legacy_outfit_context = normalize_tool_bool(kwargs.get("outfit_reference_from_context"))
            if legacy_outfits:
                kwargs["reference_images"] = list(dict.fromkeys([*normalize_string_items(kwargs.get("reference_images")), *legacy_outfits]))
            if legacy_outfit_context:
                kwargs["use_context_images"] = True
            if legacy_outfits or legacy_outfit_context:
                prompt += "\nUse the user-designated outfit reference only for the requested garment, not character identity."
        planning_status = None
        planning_reason = None
        planning_brief = None
        planning_framing = None
        if _is_novelai:
            kwargs.pop("recipe_id", None)
            kwargs.pop("recipe_selection_source", None)
            kwargs["_recent_recipe_ids"] = recent_recipe_ids(getattr(plugin,"task_manager",None), str(getattr(probe_event,"unified_msg_origin","") or ""), str(getattr(probe_event,"get_sender_id",lambda:"")() or ""))
        if _is_novelai or _is_gpt_image:
            if probe_event is not None and all(callable(f) for f in (getattr(plugin,"normalize_image_count",None),getattr(plugin,"is_usage_limit_admin",None),getattr(getattr(plugin,"usage_manager",None),"check_rate_limit",None),getattr(getattr(plugin,"task_manager",None),"get_generation_queue_rejection",None))):
                preview_count = plugin.normalize_image_count(kwargs.get("image_count") or plugin.config_manager.default_image_count)
                limit_result = plugin.usage_manager.check_rate_limit(probe_event.unified_msg_origin, is_admin=plugin.is_usage_limit_admin(probe_event), requested_count=preview_count, sender_id=probe_event.get_sender_id(), message_type=probe_event.get_message_type(), group_id=probe_event.get_group_id())
                if isinstance(limit_result, str):
                    return limit_result
                if rejection := plugin.task_manager.get_generation_queue_rejection():
                    code, message = rejection
                    return f"❌ 生图任务提交失败: {message} ({code})"
            planner = ImagePlanner(plugin.config_manager)
            plan = await planner.plan(
                nai=_is_novelai, prompt=prompt, user_message=raw_user_message, arguments=kwargs
            )
            planning_status = "planned" if plan is not None else "fallback"
            planning_reason = planner.failure_reason if plan is None else None
            if plan is not None:
                if _is_novelai:
                    planning_brief = plan.get("visual_brief")
                    planning_framing = plan.get("framing")
                kwargs = merge_plan(kwargs, plan, nai=_is_novelai, user_message=raw_user_message)
                restrict_personal_camera_presets(kwargs)
                raw_aspect_ratio = kwargs.get("aspect_ratio")
                raw_resolution = kwargs.get("resolution")
                logger.info(f"{LOG} 图像规划完成 (adapter={'NAI' if _is_novelai else 'GPT Image'})")
        if _is_gpt_image:
            gpt_operation = resolve_gpt_operation(raw_user_message, kwargs, kwargs.get("gpt_operation"))
            if gpt_operation == "edit":
                kwargs["style"] = explicit_style(raw_user_message)
                kwargs["preset"] = " ".join(name for name in normalize_name_items(kwargs.get("preset")) if name in raw_user_message) or None
                edited_canvas, canvas_error = detect_explicit_canvas_request(raw_user_message)
                gpt_preserve_frame = not canvas_error and not (
                    edited_canvas.get("orientation") or edited_canvas.get("aspect_ratio")
                    or parse_pixel_resolution(edited_canvas.get("resolution"))
                )
        if _is_novelai:
            # Apply the same explicit-only rule when planning fails; never
            # inject an old preset just because the upstream guessed one.
            kwargs["style"] = None
            user_canvas_intent, user_canvas_error = detect_explicit_canvas_request(
                raw_user_message
            )
            if user_canvas_error:
                return f"❌ {user_canvas_error}"
            # Start from global defaults; presets may override them below.
            # The LLM/user structured choices are applied only after template
            # matching so that their source and priority are preserved.
            aspect_ratio = str(plugin.config_manager.default_aspect_ratio)
            resolution = str(plugin.config_manager.default_resolution)
        else:
            # Preserve the pre-existing GPT/non-NAI handling exactly: raw
            # explicit values seed the templates/default path and are re-applied
            # after template matching below.
            user_canvas_intent = {"aspect_ratio": None, "orientation": None, "resolution": None}
            aspect_ratio = _ornamental_default(
                raw_aspect_ratio, plugin.config_manager.default_aspect_ratio
            )
            resolution = _ornamental_default(
                raw_resolution, plugin.config_manager.default_resolution
            )

        (
            preset_prompts,
            aspect_ratio,
            resolution,
            matched_presets,
            preset_images,
            error,
        ) = resolve_named_templates(
            normalize_name_items(kwargs.get("preset")),
            plugin.config_manager.presets,
            kind="preset",
            aspect_ratio=str(aspect_ratio),
            resolution=str(resolution),
        )
        if error:
            return f"❌ {error}"
        persona_prompts, _, _, matched_personas, persona_images, error = (
            resolve_named_templates(
                persona_names,
                plugin.config_manager.personas,
                kind="persona",
                aspect_ratio=str(aspect_ratio),
                resolution=str(resolution),
            )
        )
        if error:
            return f"❌ {error}"
        template_images = [*preset_images, *persona_images]
        if _is_gpt_image and gpt_operation == "edit":
            # The user image already contains the base character. Do not replay
            # its default pose/style/identity descriptions or automatic images.
            persona_prompts = []
            template_images = list(preset_images)
        if plugin.config_manager.match_templates_in_prompt_body and not (_is_gpt_image and gpt_operation == "edit"):
            # subject=other/none 时绝不能扫正文人设：prompt_body_personas() 返回
            # 全部人设，只要正文里出现「机器人」二字就会把机器人的身份描述和参考图
            # 注入到别人的角色图里——这正是 resolve_persona_selection 要防的。
            # 机器人专用拍摄预设同样受主体限制；表情包等其他预设照常扫描。
            _allow_body_persona = str(kwargs.get("subject") or "").strip().lower() == "self"
            (
                prompt,
                aspect_ratio,
                resolution,
                extra_preset_prompts,
                extra_persona_prompts,
                extra_presets,
                extra_personas,
                extra_template_images,
            ) = extract_templates_from_prompt(
                prompt,
                {
                    name: item for name, item in plugin.config_manager.prompt_body_presets().items()
                    if (planning_status != "planned" or name not in CAMERA_PRESETS)
                    and (can_use_personal_camera_presets(kwargs) or name not in PERSONAL_CAMERA_PRESETS)
                },
                (
                    plugin.config_manager.prompt_body_personas()
                    if _allow_body_persona
                    else {}
                ),
                aspect_ratio=str(aspect_ratio),
                resolution=str(resolution),
                skip_names=[*matched_presets, *matched_personas],
            )
            preset_prompts.extend(extra_preset_prompts)
            persona_prompts.extend(extra_persona_prompts)
            matched_presets.extend(extra_presets)
            matched_personas.extend(extra_personas)
            template_images.extend(extra_template_images)
        if _is_novelai:
            size_choice = _select_tool_size_choices(
                user_intent=user_canvas_intent,
                raw_aspect_ratio=raw_aspect_ratio,
                raw_resolution=raw_resolution,
            )
            if size_choice["aspect_ratio"] is not None:
                aspect_ratio = str(size_choice["aspect_ratio"])
            if size_choice["resolution"] is not None:
                resolution = str(size_choice["resolution"])
            size_sources = infer_size_sources(
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                default_aspect_ratio=plugin.config_manager.default_aspect_ratio,
                default_resolution=plugin.config_manager.default_resolution,
                matched_presets=matched_presets,
                presets=plugin.config_manager.presets,
                explicit_aspect_ratio=size_choice["aspect_ratio"],
                explicit_resolution=size_choice["resolution"],
                explicit_source="user",
                explicit_aspect_source=size_choice["aspect_ratio_source"],
                explicit_resolution_source=size_choice["resolution_source"],
            )
            if size_choice.get("orientation_source"):
                size_sources["orientation"] = str(size_choice["orientation_source"])
        else:
            # Non-NAI old behavior: raw explicit parameters are re-applied
            # after template matching. No NAI framing inference/fallback runs.
            if is_explicit_size(raw_aspect_ratio):
                aspect_ratio = raw_aspect_ratio
            if is_explicit_size(raw_resolution):
                resolution = raw_resolution
            size_sources = {}
        raw_prompt = prompt
        style_key = kwargs.get("style")
        if isinstance(style_key, str):
            style_key = style_key.strip() or None
        if style_key is not None and style_key not in STYLE_INJECTION_KEYS:
            return f"❌ 未知画风档位：{style_key}"
        prompt = build_generation_prompt(
            preset_prompts=preset_prompts,
            persona_prompts=persona_prompts,
            extra_prompt=prompt,
            style=style_key,
        )
        if not prompt:
            return "❌ 请提供图片生成的提示词、预设或人设"

        # Legacy GPT template cleanup is not a NAI rendering restriction.
        # Keep native NAI 3D/NPR terms intact, including cleaner-disabled calls.
        if not _is_novelai and not _is_gpt_image and any(k in prompt for k in ("3D", "写实照片", "厚涂", "水彩")) and "不要3D" not in prompt and "不要写实" not in prompt:
            prompt = prompt.replace("3D render, ", "", 1)
            prompt = prompt.replace("默认清晰描边、柔和赛璐璐平涂、清透配色；", "", 1)
            prompt += "  画风：按本次请求的指定画法执行，不要套用默认二次元平涂。"

        pose_text = raw_prompt
        is_side = any(k in pose_text for k in ("侧躺", "侧卧", "侧身躺", "侧着躺"))
        is_prone = "趴" in pose_text or "俯卧" in pose_text
        is_general_lying = (
            any(k in pose_text for k in ("卧姿", "卧倒", "躺下", "躺着", "横躺", "卧在"))
            or ("躺" in pose_text and "躺赢" not in pose_text and "躺平" not in pose_text)
        )
        # NAI handles support/occlusion in its own cleaner; do not append
        # legacy Chinese pose boilerplate to native direct-pass prompts.
        if not _is_novelai and not _is_gpt_image and not is_prone and (is_side or is_general_lying):
            prompt += "  【躺姿约束】承重部位自然贴合实际支撑面。"
            if is_side:
                prompt += "远侧肢体按当前机位自然遮挡。"
            prompt += "【手部兜底】不补画被遮挡的手。【腿部兜底】不新增腿。"

        # 旧模型画幅不可控，用软提示给方向；2.6 由尺寸参数控制，不重复。
        # The server-bound session model controls NAI-specific prompt and canvas handling.
        if not _is_novelai and not _is_gpt_image and "2.6" not in _model_setting:
            if any(k in prompt for k in ("横躺", "趴", "侧卧", "侧躺")):
                prompt += "  构图：横向展开。"
            elif "全身" in prompt:
                prompt += "  构图：纵向取景；头顶、脚底留边。"

        preset_or_persona, preset_label = format_template_summary(
            matched_presets,
            matched_personas,
        )

        event = extract_event(context)
        if not event:
            logger.warning(f"{LOG} 工具调用上下文缺少事件。上下文类型: {type(context)}")
            return "❌ 无法获取当前消息上下文"

        use_context_images = normalize_tool_bool(kwargs.get("use_context_images"))

        reference_images = normalize_string_items(kwargs.get("reference_images"))
        context_references: list[str] = []
        cached_context_images: list[ImageData] = []
        if use_context_images:
            history_messages = list(getattr(context, "messages", None) or [])
            # The current turn is appended to the live context before tools run.
            # Its images are collected from the event, so skip that trailing copy
            # and let an earlier cached image win over older history.
            if (
                history_messages
                and getattr(history_messages[-1], "role", None) == "user"
            ):
                history_messages = history_messages[:-1]
            group_id = str(event.get_group_id() or "").strip() if hasattr(event, "get_group_id") else ""
            sender_id = str(event.get_sender_id() or "").strip() if hasattr(event, "get_sender_id") else ""
            context_references = extract_latest_user_context_images(history_messages, required_sender_id=(sender_id or "__unknown__") if group_id else "")
            if context_references:
                logger.debug(
                    f"{LOG} 已从聊天上下文选取最近一条用户消息中的 "
                    f"{len(context_references)} 张参考图"
                )
            else:
                logger.warning(f"{LOG} 已请求使用聊天上下文图片，但未找到可用图片")
            cache_getter = getattr(plugin, "get_recent_context_images", None)
            if callable(cache_getter):
                cached_context_images = cache_getter(event)
                if cached_context_images:
                    logger.debug(
                        f"{LOG} 已从会话缓存取得 {len(cached_context_images)} 张参考图"
                    )
        outfit_reference_from_context = normalize_tool_bool(kwargs.get("outfit_reference_from_context"))
        if outfit_reference_from_context and not use_context_images:
            # Collect cached/recent chat images without treating them as normal
            # references. Current-message images are fetched inside
            # _start_generation_task via fetch_message_images_from_event.
            history_messages = list(getattr(context, "messages", None) or [])
            if (
                history_messages
                and getattr(history_messages[-1], "role", None) == "user"
            ):
                history_messages = history_messages[:-1]
            group_id = str(event.get_group_id() or "").strip() if hasattr(event, "get_group_id") else ""
            sender_id = str(event.get_sender_id() or "").strip() if hasattr(event, "get_sender_id") else ""
            context_references = extract_latest_user_context_images(history_messages, required_sender_id=(sender_id or "__unknown__") if group_id else "")
            cache_getter = getattr(plugin, "get_recent_context_images", None)
            if callable(cache_getter):
                cached_context_images = cache_getter(event) or []

        blocked_cache = getattr(plugin, "is_recent_context_image_blocked", None)
        if (use_context_images or outfit_reference_from_context) and callable(blocked_cache) and blocked_cache(event):
            context_references = []
        prompt_sources = build_prompt_sources(
            persona_prompts=persona_prompts,
            persona_names=matched_personas,
            preset_prompts=preset_prompts,
            preset_names=matched_presets,
            extra_prompt=raw_prompt,
            extra_prompt_source="upstream" if (_is_novelai or _is_gpt_image) else "user",
            user_message=raw_user_message if (_is_novelai or _is_gpt_image) else None,
            style_preset=style_key,
            style_body=STYLE_INJECTIONS.get(style_key or ""),
            extra_sources=([{"source": "art_direction", "text": planning_brief}] if _is_novelai and planning_brief else [])
            + ([{"source": "composition_plan", "text": planning_framing}] if _is_novelai and planning_framing else []),
        )
        nai_clean_context = build_nai_clean_context(
            style_preset=style_key,
            locked_tags=collect_locked_tags(
                persona_names=matched_personas,
                personas=plugin.config_manager.personas,
                fragments=[
                    *persona_prompts, *preset_prompts,
                    (raw_user_message if (_is_novelai or _is_gpt_image) else raw_prompt) or "",
                ],
            ),
            sources=prompt_sources,
            subject=kwargs.get("subject") if _is_novelai else None,
            planning_status=planning_status,
            planning_reason=planning_reason,
            recipe_id=kwargs.get("recipe_id") if _is_novelai else None,
            recipe_selection_source=kwargs.get("recipe_selection_source") if _is_novelai else None,
            artist_categories=None,

        )

        return await _start_generation_task(
            plugin,
            event,
            prompt=prompt,
            gif_requested=gif_requested,
            aspect_ratio=str(aspect_ratio),
            resolution=str(resolution),
            size_sources=size_sources,
            reference_images=reference_images,
            context_images=context_references,
            cached_context_images=cached_context_images,
            use_context_images=use_context_images,
            avatar_references=kwargs.get("avatar_references"),
            template_images=template_images,
            preset_or_persona=preset_or_persona,
            preset_label=preset_label,
            presets=matched_presets,
            personas=matched_personas,
            image_count=kwargs.get("image_count")
            or plugin.config_manager.default_image_count,
            bound_model_key=_model_setting,
            bound_adapter_type=_resolved_adapter_type,
            reference_mode=str(kwargs.get("reference_mode") or "auto"),
            outfit_reference_images=kwargs.get("outfit_reference_images"),
            outfit_reference_strength=kwargs.get("outfit_reference_strength", 1.0),
            outfit_reference_from_context=outfit_reference_from_context,
            nai_clean_context=nai_clean_context or None,
            **({"gpt_operation": gpt_operation, "gpt_preserve_frame": gpt_preserve_frame} if _is_gpt_image else {}),
        )


@pydantic_dataclass
class ImageModelListTool(FunctionTool[AstrAgentContext]):
    """List configured image models and the effective model for the session."""

    name: str = "list_image_models"
    description: str = (
        "查看可用的生图模型、当前会话使用的模型和全局默认模型。"
        "这是只读查询工具；用户可使用 /生图模型 指令切换当前会话模型。generate_image 不支持模型覆盖。"
    )
    parameters: dict = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []}
    )

    plugin: Any = None

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Read the current model choices without changing model bindings."""
        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        event = extract_event(context)
        models, session_model, global_model = plugin.get_generation_models(
            event.unified_msg_origin if event else None
        )
        lines = [f"全局默认模型: {global_model or '未配置'}"]
        if event:
            lines.insert(0, f"当前会话模型: {session_model or '未配置'}")

        if models:
            lines.append("可用生图模型:")
            lines.extend(f"- {model}" for model in models)
        else:
            lines.append("当前没有配置可用生图模型")
        return "\n".join(lines)


@pydantic_dataclass
class PresetQueryTool(FunctionTool[AstrAgentContext]):
    """Preset and persona query tool callable by the LLM."""

    name: str = "query_image_presets"
    description: str = (
        "查询可用的生图预设或人设。默认返回名称列表；填写 name 查看某个预设或人设的详情。"
        "查询到的预设名称可用于 generate_image 的 preset 参数，人设名称可用于 persona 参数。"
    )
    parameters: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "查询类别。preset 查询生图预设，persona 查询人设。默认 preset。",
                    "enum": ["preset", "persona"],
                    "default": "preset",
                },
                "name": {
                    "type": "string",
                    "description": "可选。填写后查看指定预设或人设的详情；留空只返回名称列表。",
                },
            },
            "required": [],
        }
    )

    plugin: Any = None

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Execute the preset/persona query tool call."""
        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        event = extract_event(context)
        if (
            event
            and not plugin.usage_manager.is_limit_exempt(
                event.unified_msg_origin,
                is_admin=plugin.is_usage_limit_admin(event),
            )
            and plugin.usage_manager.is_session_blocked(event.unified_msg_origin)
        ):
            return plugin.config_manager.usage_settings.blacklist_block_message

        category = normalize_preset_query_category(
            str(kwargs.get("category", "preset") or "preset")
        )
        name = str(kwargs.get("name", "") or "").strip()

        if category == "persona":
            if name:
                matched_name = find_named_entry(plugin.config_manager.personas, name)
                if not matched_name:
                    return f"❌ 人设不存在: {name}"
                return _format_persona_detail(
                    matched_name, plugin.config_manager.personas[matched_name]
                )

            if not plugin.config_manager.personas:
                return "👤 当前没有人设"
            lines = ["👤 人设列表:"]
            for idx, (persona_name, persona) in enumerate(
                plugin.config_manager.personas.items(),
                1,
            ):
                image_mark = "有参考图" if persona.image else "无参考图"
                lines.append(f"{idx}. {persona_name} [{image_mark}]")
            return "\n".join(lines)

        if name:
            matched_name = find_named_entry(plugin.config_manager.presets, name)
            if not matched_name:
                return f"❌ 预设不存在: {name}"
            return _format_preset_detail(
                matched_name, plugin.config_manager.presets[matched_name]
            )

        if not plugin.config_manager.presets:
            return "📋 当前没有预设"
        lines = ["📋 预设列表:"]
        for idx, (preset_name, preset) in enumerate(
            plugin.config_manager.presets.items(),
            1,
        ):
            image_mark = "有参考图" if preset.image else "无参考图"
            lines.append(f"{idx}. {preset_name} [{image_mark}]")
        return "\n".join(lines)


@pydantic_dataclass
class PresetEditTool(FunctionTool[AstrAgentContext]):
    """Preset editing tool callable by the LLM."""

    name: str = "edit_image_presets"
    description: str = (
        "创建或删除生图预设。创建时用 prompt 传入提示词，并可选用 aspect_ratio、"
        "resolution 和 reference_image 补充预设参数。只编辑预设，不编辑人设。"
    )
    parameters: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "要执行的操作。create_preset 创建或覆盖预设，delete_preset 删除预设。",
                    "enum": ["create_preset", "delete_preset"],
                },
                "name": {
                    "type": "string",
                    "description": "预设名称。创建和删除均必填。",
                },
                "prompt": {
                    "type": "string",
                    "description": "创建预设时必填的预设提示词，直接填写普通提示词文本。",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": f"可选。预设宽高比，可选值：{'、'.join(ASPECT_RATIO_OPTIONS)}。",
                },
                "resolution": {
                    "type": "string",
                    "description": (
                        f"可选。预设分辨率，可选值：{'、'.join(RESOLUTION_OPTIONS)}；"
                        "也可传 '宽×高' 自定义（64–1600、64 的倍数、总像素≤1048576）。"
                    ),
                },
                "reference_image": {
                    "type": "string",
                    "description": "可选。预设参考图，支持 http(s) 图片 URL。",
                },
            },
            "required": ["action", "name"],
        }
    )

    plugin: Any = None

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Execute the preset editing tool call."""
        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        event = extract_event(context)
        if (
            event
            and not plugin.usage_manager.is_limit_exempt(
                event.unified_msg_origin,
                is_admin=plugin.is_usage_limit_admin(event),
            )
            and plugin.usage_manager.is_session_blocked(event.unified_msg_origin)
        ):
            return plugin.config_manager.usage_settings.blacklist_block_message

        action = normalize_preset_edit_action(
            str(kwargs.get("action", "create_preset") or "")
        )
        name = str(kwargs.get("name", "") or "").strip()
        if not name:
            return "❌ 请提供预设名称"

        if action == "create_preset":
            prompt = str(kwargs.get("prompt", "") or "").strip()
            if not prompt:
                return "❌ 请提供预设内容"
            ratio = str(kwargs.get("aspect_ratio", "") or "").strip()
            size = str(kwargs.get("resolution", "") or "").strip()
            if error := validate_preset_options(ratio, size):
                return f"❌ {error}"
            plugin.config_manager.save_preset_template(
                name=name,
                prompt=prompt,
                aspect_ratio=ratio,
                resolution=size,
                image=str(kwargs.get("reference_image", "") or "").strip(),
            )
            return f"✅ 预设已保存: {name}"

        if action == "delete_preset":
            matched_name = find_named_entry(plugin.config_manager.presets, name)
            if not matched_name:
                return f"❌ 预设不存在: {name}"
            plugin.config_manager.delete_preset(matched_name)
            return f"✅ 预设已删除: {matched_name}"

        return "❌ 不支持的操作，请使用 create_preset 或 delete_preset"


@pydantic_dataclass
class ImageTaskTool(FunctionTool[AstrAgentContext]):
    """Image task management tool callable by the LLM."""

    name: str = "manage_image_tasks"
    description: str = (
        "管理当前会话的生图任务。list 列出正在进行的任务；"
        "detail 查看进行中或已结束任务的详情；cancel 取消仍在排队或运行中的任务。"
        "已发送给用户的结果不要重复发送。"
    )
    parameters: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "操作类型。list 查看任务列表；detail 查看任务详情；cancel 取消任务。默认 list。",
                    "enum": ["list", "detail", "cancel"],
                    "default": "list",
                },
                "task": {
                    "type": "string",
                    "description": "任务编号或任务ID。detail 和 cancel 时填写；编号取自 list 的结果，已结束任务只能用任务ID。",
                },
            },
            "required": [],
        }
    )

    plugin: Any = None

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Execute the image task management tool call."""
        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        event = extract_event(context)
        if not event:
            logger.warning(
                f"{LOG} 任务工具调用上下文缺少事件。上下文类型: {type(context)}"
            )
            return "❌ 无法获取当前消息上下文"

        unified_msg_origin = event.unified_msg_origin
        action = normalize_task_action(str(kwargs.get("action", "list") or "list"))
        task_ref = str(kwargs.get("task", "") or "").strip()

        if action == "list":
            records = plugin.task_manager.list_generation_tasks(
                unified_msg_origin=unified_msg_origin,
                include_finished=False,
                limit=10,
            )
            output = plugin.format_task_list(records)
            unsent_lines: list[str] = []
            for finished in plugin.task_manager.list_generation_tasks(
                unified_msg_origin=unified_msg_origin,
                include_finished=True,
                limit=20,
            ):
                if finished.is_active or not finished.result_paths:
                    continue
                unsent_paths = plugin.llm_result_handler.get_unsent_delivery_paths(
                    finished
                )
                if not unsent_paths:
                    continue
                unsent_lines.append(
                    f"- {finished.task_id}（未发送 {len(unsent_paths)}/{len(finished.result_paths)} 张，可用 detail 获取路径）"
                )
                if len(unsent_lines) >= 5:
                    break
            if unsent_lines:
                output += "\n\n📦 有未发送图片的近期任务:\n" + "\n".join(unsent_lines)
            return output

        if action == "detail":
            if not task_ref:
                return "❌ 请提供要查看的任务编号或任务ID"
            record = plugin.resolve_task_reference(
                unified_msg_origin,
                task_ref,
                include_finished=True,
            )
            if not record:
                if task_ref.isdigit():
                    return (
                        "❌ 未找到编号对应的进行中任务；已结束任务请使用完整任务ID查看"
                    )
                return f"❌ 任务不存在或已被清理: {task_ref}"
            detail = plugin.format_task_detail(record)
            if not record.is_active and record.result_paths:
                unsent_paths = plugin.llm_result_handler.get_unsent_delivery_paths(
                    record
                )
                if unsent_paths:
                    detail += (
                        "\n\n📎 未发送图片路径（仅在需要发送给用户时通过 send_message_to_user 发送）:\n"
                        + "\n".join(f"- {path}" for path in unsent_paths)
                    )
            return detail

        if action == "cancel":
            if not task_ref:
                active_records = plugin.task_manager.list_generation_tasks(
                    unified_msg_origin=unified_msg_origin,
                    include_finished=False,
                    limit=5,
                )
                if active_records:
                    return "❌ 请提供要取消的编号或任务ID\n" + plugin.format_task_list(
                        active_records
                    )
                return "📭 当前没有可取消的生图任务"

            record = plugin.resolve_active_task_reference(unified_msg_origin, task_ref)
            if not record:
                return f"❌ 未找到对应的进行中任务，请检查编号或任务ID: {task_ref}"
            _, message = plugin.task_manager.cancel_generation_task(
                record.task_id,
                unified_msg_origin=unified_msg_origin,
            )
            logger.debug(
                f"{log_prefix('Task', record.task_id)} LLM 工具请求取消任务: "
                f"用户={mask_sensitive(unified_msg_origin)}，结果={safe_log_text(message)}"
            )
            return message

        return "❌ 不支持的操作，请使用 list、detail 或 cancel"


def delivery_reference_key(reference: str) -> str:
    """Compare local image references without changing remote URLs."""
    if reference.lower().startswith("file:"):
        uri = urlsplit(reference)
        path = uri.path
        if uri.netloc and uri.netloc.lower() != "localhost":
            path = f"//{uri.netloc}{path}"
        reference = url2pathname(path)
    if "://" in reference or reference.startswith("data:"):
        return reference
    return os.path.normcase(os.path.realpath(reference))


VOICE_MOODS = ("轻声", "温柔", "犯困", "开心", "撒娇", "得意", "害羞", "委屈", "生气")
VOICE_SPEEDS = ("很慢", "慢", "稍慢", "快", "稍快", "正常")
_VOICE_BODY = (
    r"语音(?:\s*[:：·・]\s*(?:%s)(?:\s*[·・]\s*(?:%s))?\s*)?"
    % ("|".join(VOICE_MOODS), "|".join(VOICE_SPEEDS))
)
VOICE_MARKER_RE = re.compile(
    r"(?:〔\s*%s\s*〕|【\s*%s\s*】|\[\s*%s\s*\]|「\s*%s\s*」|[(（]\s*%s\s*[)）])"
    % (_VOICE_BODY, _VOICE_BODY, _VOICE_BODY, _VOICE_BODY, _VOICE_BODY)
)


def _sanitize_delivery_messages(messages: list) -> tuple[list, bool]:
    """剥掉纯文本里的语音标记，返回 (剩余消息, 是否丢弃过纯标记消息)。

    只在成对、单行、语气白名单成立时剥除；认不出的原样保留，避免误吞正文。
    """
    remaining: list = []
    dropped = False
    for item in messages:
        if isinstance(item, dict) and str(item.get("type", "")).lower() == "plain":
            raw = str(item.get("text") or "")
            stripped = VOICE_MARKER_RE.sub("", raw)
            if stripped == raw:
                remaining.append(item)
                continue
            cleaned = re.sub(r"[ \t]{2,}", " ", stripped).strip()
            if not cleaned:
                dropped = True
                continue
            item = {**item, "text": cleaned}
        remaining.append(item)
    return remaining, dropped


@pydantic_dataclass
class DeliverySendMessageToUserTool(SendMessageToUserTool):
    """Proactive-delivery variant of `send_message_to_user`.

    Whether a proactive turn reports its result is the AI's own decision, so this
    variant only records what the AI actually delivered (for task bookkeeping)
    and refuses to deliver the same content twice within one run.
    """

    delivered: bool = False
    failed_notification: bool = False
    failed_task_paths: set[str] = Field(default_factory=set)
    result_paths_by_reference: dict[str, str] = Field(default_factory=dict)
    delivered_paths: list[str] = Field(default_factory=list)
    delivered_texts: list[str] = Field(default_factory=list)
    sent_signatures: set[str] = Field(default_factory=set)
    sent_image_keys: set[str] = Field(default_factory=set)

    @property
    def delivery_failed(self) -> bool:
        """Whether a delivery failure remained after the agent could retry."""
        return self.failed_notification or bool(self.failed_task_paths)

    async def call(
        self,
        context: ContextWrapper[AstrAgentContext],
        **kwargs: Any,
    ) -> ToolExecResult:
        """Deliver new images in order and record confirmed task results."""
        origin = context.context.event.unified_msg_origin
        session = kwargs.get("session")
        if session and session != origin:
            return "error: image task results can only be sent to their source session."
        messages = kwargs.get("messages")
        if not isinstance(messages, list) or not messages:
            return "error: messages parameter is empty or invalid."
        messages, dropped_marker_only = _sanitize_delivery_messages(messages)
        if not messages:
            return "error: message contained only voice markers; nothing was sent."
        signature = json.dumps(messages, sort_keys=True, default=str)
        if signature in self.sent_signatures:
            return "This content was already sent. Do not send it again."

        remaining = []
        image_keys: set[str] = set()
        task_paths: list[str] = []
        plain_texts: list[str] = []
        for item in messages:
            if isinstance(item, dict) and str(item.get("type", "")).lower() == "image":
                reference = item.get("path") or item.get("url")
                if isinstance(reference, str) and reference.strip():
                    key = delivery_reference_key(reference.strip())
                    task_path = self.result_paths_by_reference.get(key)
                    if task_path:
                        key = delivery_reference_key(task_path)
                    if key in self.sent_image_keys or key in image_keys:
                        continue
                    image_keys.add(key)
                    if task_path:
                        task_paths.append(task_path)
            elif (
                isinstance(item, dict) and str(item.get("type", "")).lower() == "plain"
            ):
                text = str(item.get("text", "") or "").strip()
                if text:
                    plain_texts.append(text)
            remaining.append(item)
        if not remaining:
            return "These images were already sent. Do not send them again."

        kwargs["messages"] = remaining
        try:
            result = await super().call(context, **kwargs)
        except Exception:
            self.failed_task_paths.update(task_paths)
            self.failed_notification = True
            raise
        if isinstance(result, str) and result.lstrip().startswith("error"):
            self.failed_task_paths.update(task_paths)
            self.failed_notification = True
            return result

        self.sent_signatures.add(signature)
        self.sent_image_keys.update(image_keys)
        self.failed_task_paths.difference_update(task_paths)
        self.failed_notification = False
        self.delivered = True
        self.delivered_paths.extend(task_paths)
        self.delivered_texts.extend(plain_texts)
        return result


def adjust_tool_parameters(
    tool: FunctionTool[AstrAgentContext], capabilities: ImageCapability
) -> None:
    """Adjust tool parameters dynamically based on adapter capabilities."""
    props = tool.parameters.get("properties", {})

    unsupported_parameters = (
        (ImageCapability.ASPECT_RATIO, "aspect_ratio", "宽高比"),
        (ImageCapability.RESOLUTION, "resolution", "分辨率"),
    )
    for capability, key, label in unsupported_parameters:
        if not (capabilities & capability) and props.pop(key, None) is not None:
            logger.debug(f"{LOG} 适配器不支持{label}，已从工具参数中移除")

    if not (capabilities & ImageCapability.IMAGE_TO_IMAGE):
        for key in (
            "avatar_references",
            "reference_images",
            "outfit_reference_images",
            "outfit_reference_strength",
            "outfit_reference_from_context",
            "use_context_images",
        ):
            props.pop(key, None)
        logger.debug(f"{LOG} 适配器不支持参考图，已从工具参数中移除参考图相关参数")


__all__ = (
    "ImageGenerationTool",
    "ImageModelListTool",
    "ImageTaskTool",
    "PresetEditTool",
    "PresetQueryTool",
    "adjust_tool_parameters",
)
