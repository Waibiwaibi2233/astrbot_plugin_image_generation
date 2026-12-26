"""Shared background submission flow for Page and the inter-plugin API."""

from __future__ import annotations

from base64 import b64decode
from typing import TYPE_CHECKING, Any

from astrbot.api import logger

from ...service_protocol import DEFAULT_SOURCE
from ..config.templates import (
    build_generation_prompt,
    extract_templates_from_prompt,
    format_template_summary,
    normalize_name_items,
    resolve_named_templates,
)
from ..generation.options import is_explicit_size, split_gif_prompt_option
from ..generation.gpt_image_context import (
    attach_reference_guidance, is_gpt_image_adapter, nearest_gpt_aspect,
    reference_source, resolve_gpt_operation, single_user_input_index,
    template_reference_source, user_reference_count,
)
from ..generation.reference_collector import (
    collect_reference_images_from_templates,
    deduplicate_reference_images,
    download_reference_images,
    filter_template_images_for_adapter,
    finalize_reference_images,
    merge_reference_images_by_priority,
    validate_outfit_reference_mode,
)
from ..shared.logging import (
    format_log_event,
    log_prefix,
    mask_sensitive,
    safe_log_error_body,
    safe_log_text,
)
from ..shared.nai_reference import normalize_outfit_strength
from ..shared.constants import SUPPORTED_ASPECT_RATIOS
from ..shared.nai_clean_context import (
    add_reference_metadata,
    build_nai_clean_context,
    build_prompt_sources,
    collect_locked_tags,
)
from ..shared.resolution import (
    infer_size_sources,
    normalize_requested_resolution,
)
from ..shared.types import AdapterType, ImageCapability, ImageData
from ..tasks.ids import new_task_id
from ..tasks.models import GenerationTaskCreationError
from .models import ImageGenerationSubmitResult, PublicAPIResultCode

if TYPE_CHECKING:
    from ...main import ImageGenerationPlugin
    from ...service_protocol import ReferenceImageData, ReferenceImageSource
    from ..adapters.generator import ImageGenerator
    from ..config.manager import ConfigManager

LOG = log_prefix("PublicAPI")
_TASK_CREATION_ERROR_CODES = {
    "rate_limited": PublicAPIResultCode.RATE_LIMITED,
    PublicAPIResultCode.QUEUE_FULL.value: PublicAPIResultCode.QUEUE_FULL,
    PublicAPIResultCode.TASK_MANAGER_CLOSED.value: PublicAPIResultCode.TASK_MANAGER_CLOSED,
    PublicAPIResultCode.TASK_ID_CONFLICT.value: PublicAPIResultCode.TASK_ID_CONFLICT,
    PublicAPIResultCode.GENERATOR_NOT_INITIALIZED.value: PublicAPIResultCode.GENERATOR_NOT_INITIALIZED,
    PublicAPIResultCode.API_KEY_MISSING.value: PublicAPIResultCode.API_KEY_MISSING,
    PublicAPIResultCode.MODEL_NOT_FOUND.value: PublicAPIResultCode.MODEL_NOT_FOUND,
    PublicAPIResultCode.INVALID_REFERENCE_IMAGE.value: PublicAPIResultCode.INVALID_REFERENCE_IMAGE,
}


async def submit_image_generation(
    plugin: ImageGenerationPlugin,
    *,
    prompt: str = "",
    unified_msg_origin: str | None = None,
    source: str = DEFAULT_SOURCE,
    image_count: int | None = None,
    aspect_ratio: str | None = None,
    resolution: str | None = None,
    reference_image_sources: ReferenceImageSource | None = None,
    reference_image_data: list[ReferenceImageData] | None = None,
    outfit_reference_sources: ReferenceImageSource | None = None,
    outfit_reference_strength: float = 1.0,
    presets: str | list[str] | None = None,
    personas: str | list[str] | None = None,
    is_admin: bool = False,
    sender_id: str | None = None,
    group_id: str | None = None,
    caller_type: str = "auto",
    requested_model: str | None = None,
    reference_mode: str = "auto",
) -> ImageGenerationSubmitResult:
    """Prepare a background job for Page or the inter-plugin service."""
    scope = str(unified_msg_origin or "").strip()
    try:
        generator, resolved_model = plugin.prepare_generation_model(
            scope or None, requested_model=requested_model
        )
    except GenerationTaskCreationError as exc:
        return _submit_error(
            _TASK_CREATION_ERROR_CODES.get(exc.code, PublicAPIResultCode.REJECTED),
            exc.message,
            error=exc.code,
        )

    request_source = str(source or DEFAULT_SOURCE).strip() or DEFAULT_SOURCE
    use_usage_scope = bool(scope)
    safe_is_admin = bool(is_admin) if use_usage_scope else False
    task_id = new_task_id()

    requested_count = plugin.normalize_image_count(
        image_count
        if image_count is not None
        else plugin.config_manager.default_image_count
    )
    explicit_aspect_ratio = (
        str(aspect_ratio).strip() if is_explicit_size(aspect_ratio) else None
    )
    explicit_resolution = (
        str(resolution).strip() if is_explicit_size(resolution) else None
    )
    final_aspect_ratio = aspect_ratio or plugin.config_manager.default_aspect_ratio
    final_resolution = resolution or plugin.config_manager.default_resolution
    prompt, gif_requested = split_gif_prompt_option(prompt)

    (
        final_prompt,
        final_aspect_ratio,
        final_resolution,
        matched_presets,
        matched_personas,
        template_images,
        parse_error,
        prompt_clean_context,
    ) = _build_prompt(
        plugin.config_manager,
        prompt=prompt,
        presets=presets,
        personas=personas,
        aspect_ratio=str(final_aspect_ratio),
        resolution=str(final_resolution),
        fixed_aspect_ratio=(
            str(aspect_ratio) if is_explicit_size(aspect_ratio) else None
        ),
        fixed_resolution=(str(resolution) if is_explicit_size(resolution) else None),
    )
    if parse_error:
        return _submit_error(
            PublicAPIResultCode.TEMPLATE_NOT_FOUND,
            parse_error,
        )
    if not final_prompt:
        return _submit_error(
            PublicAPIResultCode.EMPTY_PROMPT,
            "请提供图片生成提示词、预设或人设",
        )
    adapter_type = getattr(
        getattr(generator, "adapter_config", None), "type", None
    )
    gpt_image = is_gpt_image_adapter(getattr(generator, "adapter_config", None), resolved_model)
    normalized_resolution, resolution_error = normalize_requested_resolution(
        final_resolution, adapter_type
    )
    if resolution_error:
        return _submit_error(
            PublicAPIResultCode.REJECTED,
            resolution_error,
            error="invalid_resolution",
        )
    if normalized_resolution is not None:
        final_resolution = normalized_resolution
    size_sources: dict[str, str] | None = None
    if adapter_type == AdapterType.NOVELAI:
        size_sources = infer_size_sources(
            aspect_ratio=final_aspect_ratio,
            resolution=final_resolution,
            default_aspect_ratio=plugin.config_manager.default_aspect_ratio,
            default_resolution=plugin.config_manager.default_resolution,
            matched_presets=matched_presets,
            presets=plugin.config_manager.presets,
            explicit_aspect_ratio=explicit_aspect_ratio,
            explicit_resolution=explicit_resolution,
            explicit_source="user",
        )
    outfit_strength = 1.0
    if adapter_type == AdapterType.NOVELAI:
        outfit_strength, outfit_error = normalize_outfit_strength(
            outfit_reference_strength
        )
        if outfit_error:
            return _submit_error(
                PublicAPIResultCode.REJECTED,
                outfit_error,
                error="invalid_outfit_reference_strength",
            )
        outfit_strength = float(outfit_strength)
    else:
        # Outfit Reference is a NovelAI-only feature.
        outfit_reference_sources = None
    template_images = filter_template_images_for_adapter(
        template_images, personas=matched_personas, generator=generator
    )
    if outfit_reference_sources and validate_outfit_reference_mode(
        reference_mode, 1
    ):
        return _submit_error(
            PublicAPIResultCode.REJECTED,
            "Outfit Reference 仅支持精准参考模式；"
            "请在参考方式选择自动或精准参考，不要选择图生图",
            error="outfit_reference_img2img_conflict",
        )

    if use_usage_scope:
        check_result = plugin.usage_manager.check_rate_limit(
            scope,
            is_admin=safe_is_admin,
            requested_count=requested_count,
            sender_id=str(sender_id or "").strip(),
            group_id=str(group_id or "").strip(),
        )
        if isinstance(check_result, str):
            logger.info(
                f"{LOG} "
                + format_log_event(
                    "公共接口使用限制",
                    调用方=request_source,
                    用户=mask_sensitive(scope),
                    原因=safe_log_text(check_result),
                )
            )
            return _submit_error(
                PublicAPIResultCode.RATE_LIMITED,
                check_result,
            )

    prompt_allowed, prompt_reason = await plugin.safety_auditor.audit_prompt(
        final_prompt,
        scope,
    )
    if not prompt_allowed:
        return _submit_error(
            PublicAPIResultCode.PROMPT_BLOCKED,
            f"提示词审核未通过: {prompt_reason}",
            error=prompt_reason,
        )

    if rejection := plugin.task_manager.get_generation_queue_rejection():
        code, message = rejection
        return _submit_error(
            _TASK_CREATION_ERROR_CODES.get(code, PublicAPIResultCode.REJECTED),
            message,
            error=code,
        )

    try:
        explicit_nai_edit = adapter_type == AdapterType.NOVELAI and str(reference_mode or "auto").strip().lower() == "img2img"
        if explicit_nai_edit:
            template_images = []
        gpt_reference_map: list[dict[str, Any]] = []
        references = await _collect_reference_images(
            plugin,
            reference_image_sources=reference_image_sources,
            reference_image_data=reference_image_data,
            template_images=template_images,
            task_id=task_id,
            unified_msg_origin=scope,
            request_source=request_source,
            generator=generator,
            **({"reference_map_out": gpt_reference_map} if gpt_image else {}),
        )
        if explicit_nai_edit and len(references) != 1:
            return _submit_error(PublicAPIResultCode.REJECTED, "NAI 图生图需要且仅允许一张明确底图", error="invalid_img2img_base")
        outfit_references: list[ImageData] = []
        if outfit_reference_sources:
            outfit_references = await download_reference_images(
                plugin.image_processor,
                outfit_reference_sources,
                reference_label="服装参考",
                task_id=task_id,
                log_context="PublicAPI",
                workspace_dir=plugin.image_processor.workspace_dir_for_origin(scope),
            )
        references, outfit_reference_count = merge_reference_images_by_priority(
            references,
            outfit_references,
            task_id=task_id,
            log_context="PublicAPI",
        )

        normalized_requested_mode = str(reference_mode or "auto").strip().lower()
        if normalized_requested_mode not in {"auto", "precise", "img2img"}:
            normalized_requested_mode = "auto"
        final_reference_mode = ""
        if adapter_type == AdapterType.NOVELAI and references:
            final_reference_mode = (
                "nai_img2img"
                if normalized_requested_mode == "img2img"
                else "nai_precise"
            )
        nai_clean_context = add_reference_metadata(
            prompt_clean_context,
            generator=generator,
            image_count=len(references),
            reference_mode=final_reference_mode,
            outfit_reference_count=outfit_reference_count,
            outfit_reference_strength=outfit_strength,
        )
        if gpt_image and gpt_reference_map:
            operation = resolve_gpt_operation(
                prompt, {}, actual_user_images=user_reference_count(gpt_reference_map)
            )
            final_prompt, nai_clean_context = attach_reference_guidance(
                final_prompt, nai_clean_context, gpt_reference_map, operation
            )
            if operation == "edit" and not explicit_aspect_ratio:
                index = single_user_input_index(gpt_reference_map)
                if index is not None:
                    final_aspect_ratio = nearest_gpt_aspect(references[index-1], SUPPORTED_ASPECT_RATIOS) or final_aspect_ratio

        preset_summary, preset_label = format_template_summary(
            matched_presets,
            matched_personas,
        )
        record = plugin.create_generation_task(
            task_id=task_id,
            source=request_source,
            prompt=final_prompt,
            images_data=references,
            gif_requested=gif_requested,
            unified_msg_origin=scope,
            aspect_ratio=str(final_aspect_ratio),
            resolution=str(final_resolution),
            size_sources=size_sources,
            image_count=requested_count,
            is_usage_limit_admin=safe_is_admin,
            sender_id=sender_id,
            group_id=group_id,
            caller_type=caller_type,
            preset=preset_summary,
            preset_label=preset_label,
            presets=matched_presets,
            personas=matched_personas,
            auto_send=False,
            model=resolved_model,
            requested_model=requested_model,
            reference_mode=reference_mode,
            outfit_reference_count=outfit_reference_count,
            outfit_reference_strength=outfit_strength,
            nai_clean_context=nai_clean_context or None,
        )
        logger.debug(
            f"{log_prefix('PublicAPI', task_id)} "
            + format_log_event(
                "公共接口任务提交",
                调用方=request_source,
                用户=mask_sensitive(scope),
                数量=f"{requested_count}张",
                参考图=f"{len(references)}张",
            )
        )
    except GenerationTaskCreationError as exc:
        # create_generation_task() rolls back its own quota reservation.
        return _submit_error(
            _TASK_CREATION_ERROR_CODES.get(exc.code, PublicAPIResultCode.REJECTED),
            exc.message,
            error=exc.code,
        )
    except Exception as exc:
        logger.error(
            f"{log_prefix('PublicAPI', task_id)} "
            + format_log_event(
                "公共接口提交失败",
                调用方=request_source,
                错误=safe_log_error_body(exc, 200),
            ),
            exc_info=True,
        )
        return _submit_error(
            PublicAPIResultCode.REJECTED,
            f"生图任务提交失败: {safe_log_error_body(exc, 160)}",
            error=safe_log_error_body(exc, 200),
        )
    return ImageGenerationSubmitResult(
        ok=True,
        code=PublicAPIResultCode.ACCEPTED.value,
        message="任务已提交",
        task_id=record.task_id,
    )


def _submit_error(
    code: PublicAPIResultCode,
    message: str,
    *,
    error: str = "",
) -> ImageGenerationSubmitResult:
    return ImageGenerationSubmitResult(
        ok=False,
        code=code.value,
        message=message,
        error=error or message,
    )


def _build_prompt(
    config_manager: ConfigManager,
    *,
    prompt: str,
    presets: str | list[str] | None,
    personas: str | list[str] | None,
    aspect_ratio: str,
    resolution: str,
    fixed_aspect_ratio: str | None = None,
    fixed_resolution: str | None = None,
) -> tuple[
    str,
    str,
    str,
    list[str],
    list[str],
    list[tuple[str, str]],
    str | None,
    dict[str, Any],
]:
    (
        preset_prompts,
        aspect_ratio,
        resolution,
        matched_presets,
        template_images,
        error,
    ) = resolve_named_templates(
        normalize_name_items(presets),
        config_manager.presets,
        kind="preset",
        aspect_ratio=aspect_ratio,
        resolution=resolution,
    )
    if error:
        return "", aspect_ratio, resolution, [], [], [], error, {}
    (
        persona_prompts,
        aspect_ratio,
        resolution,
        matched_personas,
        persona_images,
        error,
    ) = resolve_named_templates(
        normalize_name_items(personas),
        config_manager.personas,
        kind="persona",
        aspect_ratio=aspect_ratio,
        resolution=resolution,
    )
    if error:
        return "", aspect_ratio, resolution, [], [], [], error, {}
    # Persona reference images belong to the same reference-image pipeline as
    # preset images; the LLM tool and /生图 commands already merge both lists.
    template_images.extend(persona_images)
    extra_prompt = str(prompt or "").strip()
    if config_manager.match_templates_in_prompt_body:
        (
            extra_prompt,
            aspect_ratio,
            resolution,
            extra_preset_prompts,
            extra_persona_prompts,
            extra_presets,
            extra_personas,
            extra_template_images,
        ) = extract_templates_from_prompt(
            extra_prompt,
            config_manager.prompt_body_presets(),
            config_manager.prompt_body_personas(),
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            skip_names=[*matched_presets, *matched_personas],
        )
        preset_prompts.extend(extra_preset_prompts)
        persona_prompts.extend(extra_persona_prompts)
        matched_presets.extend(extra_presets)
        matched_personas.extend(extra_personas)
        template_images.extend(extra_template_images)

    if fixed_aspect_ratio:
        aspect_ratio = fixed_aspect_ratio
    if fixed_resolution:
        resolution = fixed_resolution

    final_prompt = build_generation_prompt(
        preset_prompts=preset_prompts,
        persona_prompts=persona_prompts,
        extra_prompt=extra_prompt,
    )
    prompt_sources = build_prompt_sources(
        persona_prompts=persona_prompts,
        persona_names=matched_personas,
        preset_prompts=preset_prompts,
        preset_names=matched_presets,
        extra_prompt=extra_prompt,
    )
    clean_context = build_nai_clean_context(
        locked_tags=collect_locked_tags(
            persona_names=matched_personas,
            personas=config_manager.personas,
            fragments=[*persona_prompts, *preset_prompts, extra_prompt],
        ),
        sources=prompt_sources,
    )
    return (
        final_prompt,
        aspect_ratio,
        resolution,
        matched_presets,
        matched_personas,
        template_images,
        None,
        clean_context,
    )


async def _collect_reference_images(
    plugin: ImageGenerationPlugin,
    *,
    reference_image_sources: ReferenceImageSource | None,
    reference_image_data: list[ReferenceImageData] | None,
    template_images: list[tuple[str, str]],
    task_id: str,
    unified_msg_origin: str,
    request_source: str,
    generator: ImageGenerator,
    reference_map_out: list[dict[str, Any]] | None = None,
) -> list[ImageData]:
    capabilities = generator.adapter.get_capabilities()
    has_references = bool(
        template_images or reference_image_sources or reference_image_data
    )
    if not (capabilities & ImageCapability.IMAGE_TO_IMAGE):
        if has_references:
            logger.debug(
                f"{log_prefix('PublicAPI', task_id)} "
                + format_log_event(
                    "公共接口参考图忽略",
                    调用方=request_source,
                    原因="当前适配器不支持参考图",
                )
            )
        return []

    encoded_images = _decode_reference_images(plugin, reference_image_data)
    images_data: list[ImageData] = []
    sources: list[dict[str, Any]] = []
    workspace_dir = plugin.image_processor.workspace_dir_for_origin(unified_msg_origin)
    if template_images:
        images_data.extend(
            await collect_reference_images_from_templates(
                plugin.image_processor,
                template_images,
                task_id=task_id,
                log_context="PublicAPI",
                workspace_dir=workspace_dir,
            )
        )
        sources.extend(template_reference_source(label) for label, _ in template_images)
    url_images = await download_reference_images(
        plugin.image_processor, reference_image_sources, reference_label="公共接口",
        task_id=task_id, log_context="PublicAPI", workspace_dir=workspace_dir,
    )
    images_data.extend(url_images)
    sources.extend(reference_source("explicit", i) for i in range(1, len(url_images)+1))
    images_data.extend(encoded_images)
    sources.extend(reference_source("api", i) for i in range(1, len(encoded_images)+1))
    return finalize_reference_images(
        images_data, sources, reference_map_out=reference_map_out,
        task_id=task_id, log_context="PublicAPI",
    )


def _decode_reference_images(
    plugin: ImageGenerationPlugin,
    reference_image_data: list[ReferenceImageData] | None,
) -> list[ImageData]:
    error_code = PublicAPIResultCode.INVALID_REFERENCE_IMAGE.value
    if reference_image_data is None:
        return []
    if not isinstance(reference_image_data, list):
        raise GenerationTaskCreationError(error_code, "reference_image_data 必须为列表")

    images_data: list[ImageData] = []
    max_mb = plugin.config_manager.usage_settings.max_image_size_mb
    max_bytes = max_mb * 1024 * 1024
    max_encoded_length = ((max_bytes + 2) // 3) * 4
    for index, item in enumerate(reference_image_data, start=1):
        if not isinstance(item, dict):
            raise GenerationTaskCreationError(error_code, f"参考图 {index} 必须为字典")
        encoded = item.get("data_base64")
        mime_type = item.get("mime_type")
        source_url = item.get("source_url")
        if (
            not isinstance(encoded, str)
            or not encoded
            or not isinstance(mime_type, str)
            or not mime_type.strip()
            or (source_url is not None and not isinstance(source_url, str))
        ):
            raise GenerationTaskCreationError(error_code, f"参考图 {index} 的字段无效")
        size_error = f"参考图 {index} 超过大小限制 ({max_mb}MB)"
        if len(encoded) > max_encoded_length:
            raise GenerationTaskCreationError(error_code, size_error)
        try:
            data = b64decode(encoded, validate=True)
        except ValueError as exc:
            raise GenerationTaskCreationError(
                error_code, f"参考图 {index} 的 Base64 编码无效"
            ) from exc
        if len(data) > max_bytes:
            raise GenerationTaskCreationError(error_code, size_error)
        image_data = plugin.image_processor.validate_image_data(
            data,
            source_url=source_url,
            log_source=f"公共接口参考图 {index}",
        )
        if not image_data:
            raise GenerationTaskCreationError(
                error_code, f"参考图 {index} 不是受支持的图片"
            )
        images_data.append(image_data)
    return images_data
