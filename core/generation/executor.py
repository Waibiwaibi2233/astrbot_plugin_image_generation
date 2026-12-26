from __future__ import annotations

import asyncio
import time
from typing import Any

from astrbot.api import logger
from astrbot.api.event import MessageChain
from astrbot.api.star import Context

from ..adapters.generator import ImageGenerator, ImageGeneratorPool
from ..audit.safety import SafetyAuditor
from ..config.manager import ConfigManager
from ..formatting.result import (
    build_result_info_message,
    format_generation_failure_message,
)
from ..shared.constants import UNSPECIFIED_OPTION
from ..shared.logging import log_prefix, safe_log_error_body, safe_log_text
from ..shared.model_family import model_family_for
from ..shared.nai_clean_context import add_reference_metadata
from ..shared.nai_recipe_catalog import (assemble_recipe, compatible_recipe, fallback_recipe, recipe_for, recipe_summary, stabilize_numeric_suffix_weights)
from .gpt_image_context import (
    append_reference_guidance, is_gpt_image_adapter, remove_reference_guidance,
)
from ..shared.nai_reference import normalize_outfit_strength
from ..shared.nai_sampling import novelai_sampling_settings
from ..shared.resolution import (
    resolve_novelai_canvas,
    validate_novelai_target_canvas,
)
from ..shared.types import (
    AdapterType,
    GenerationRequest,
    GenerationResult,
    ImageCapability,
    ImageData,
)
from ..tasks.ids import new_task_id
from ..tasks.manager import TaskManager
from ..tasks.usage import UsageManager
from .image_processor import ImageProcessor
from .image_utils import validate_aspect_ratio, validate_resolution
from .nai_prompt_cleaner import NAIPromptCleaner
from .nai_task_state import normalize_requested_reference_mode
from .prompt_cleaner import PromptCleaner
from .reference_collector import ensure_image_data

LOG = log_prefix("GenerationExecutor")


class GenerationExecutor:
    """Execute image generation tasks and delivery side effects."""

    def __init__(
        self,
        *,
        context: Context,
        config_manager: ConfigManager,
        image_processor: ImageProcessor,
        task_manager: TaskManager,
        usage_manager: UsageManager,
        safety_auditor: SafetyAuditor,
        generator_pool: ImageGeneratorPool | None = None,
    ):
        """Initialize the generation executor.

        Args:
            context: AstrBot runtime context used to send messages.
            config_manager: Runtime plugin configuration manager.
            image_processor: Image persistence and validation helper.
            task_manager: Generation task state manager.
            usage_manager: Usage accounting manager.
            safety_auditor: Prompt and generated image auditor.
            generator_pool: Optional pooled generator registry used for
                cross-channel retry and fallback model failover.
        """
        self.context = context
        self.config_manager = config_manager
        self.image_processor = image_processor
        self.task_manager = task_manager
        self.usage_manager = usage_manager
        self.safety_auditor = safety_auditor
        self.generator_pool = generator_pool
        self.prompt_cleaner = PromptCleaner(config_manager, context)
        self.nai_prompt_cleaner = NAIPromptCleaner(config_manager, context)
        self.generator: ImageGenerator | None = None
        self.request_semaphore: asyncio.Semaphore | None = None

    def update_generator(self, generator: ImageGenerator | None) -> None:
        """Update the active image generator.

        Args:
            generator: Current generator instance, or ``None`` when unavailable.
        """
        self.generator = generator

    def refresh_request_semaphore(self) -> None:
        """Refresh request-level concurrency limit from current configuration."""
        target = max(1, int(self.config_manager.max_concurrent_tasks))
        if not hasattr(self, "_request_capacity_event"):
            self._request_capacity_event = asyncio.Event()
            self._request_in_flight = 0
        self._request_limit = target
        if getattr(self, "request_semaphore", None) is None:
            self.request_semaphore = asyncio.Semaphore(target)
        self._request_capacity_event.set()

    def _get_task_record(self, task_id: str) -> Any:
        getter = getattr(self.task_manager, "get_generation_task", None)
        if not callable(getter):
            return None
        try:
            return getter(task_id)
        except Exception:  # noqa: BLE001
            return None

    def _update_task_nai_state(self, task_id: str, **changes: Any) -> bool:
        """Persist NAI state; return False when the durable write failed."""
        updater = getattr(self.task_manager, "update_generation_task_nai_state", None)
        if not callable(updater):
            logger.error(
                f"{log_prefix('Task', task_id)} TaskManager 缺少 NAI 状态持久化接口"
            )
            return False
        try:
            updater(task_id, **changes)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error(
                f"{log_prefix('Task', task_id)} NAI 关键任务状态保存失败: "
                f"{safe_log_text(type(exc).__name__, 80)}: "
                f"{safe_log_text(str(exc), 160)}"
            )
            return False

    @staticmethod
    def _cleaner_meta(result: Any) -> dict[str, Any]:
        if result is None:
            return {}
        return {
            "finish_reason": getattr(result, "finish_reason", None),
            "prompt_tokens": getattr(result, "prompt_tokens", None),
            "completion_tokens": getattr(result, "completion_tokens", None),
            "total_tokens": getattr(result, "total_tokens", None),
            "elapsed_seconds": getattr(result, "elapsed_seconds", 0.0),
            "attempts": getattr(result, "attempts", 1),
            "nai_positive_tokens": getattr(result, "nai_positive_tokens", None),
            "nai_negative_tokens": getattr(result, "nai_negative_tokens", None),
            "nai_token_limit": getattr(result, "nai_token_limit", None),
        }

    async def _fail_before_generation(
        self,
        task_id: str,
        error: str,
        *,
        unified_msg_origin: str,
        deliver_via_ai: bool,
        auto_send: bool,
        task_log: str,
    ) -> None:
        """Fail a task before spending generation credits and release quota."""
        logger.warning(f"{task_log} {safe_log_text(error, 300)}")
        try:
            self.task_manager.mark_generation_task_failed(task_id, error)
        except Exception:  # noqa: BLE001
            # The in-memory record is normally already failed before the
            # persistence attempt.  Keep the quota release/reply path alive even
            # when the disk is unwritable.
            logger.warning(
                f"{task_log} 标记 NAI 任务失败时持久化异常", exc_info=True
            )
        try:
            self.settle_generation_task_quota_once(task_id, actual_count=0)
        except Exception:  # noqa: BLE001
            logger.warning(
                f"{task_log} 释放 NAI 任务额度预留失败", exc_info=True
            )
        if (
            unified_msg_origin
            and auto_send
            and not deliver_via_ai
            and getattr(self, "context", None) is not None
        ):
            try:
                sent = await self.context.send_message(
                    unified_msg_origin,
                    MessageChain().message(
                        format_generation_failure_message(error)
                    ),
                )
                if sent:
                    self.task_manager.mark_generation_task_delivered(task_id)
            except Exception:  # noqa: BLE001
                logger.warning(
                    f"{task_log} 发送 NAI 清洗失败提示失败", exc_info=True
                )

    async def generate_and_send_image_async(
        self,
        prompt: str,
        unified_msg_origin: str,
        images_data: list[ImageData | tuple[bytes, str]] | None = None,
        aspect_ratio: str = "1:1",
        resolution: str = "1K",
        image_count: int = 1,
        task_id: str | None = None,
        is_usage_limit_admin: bool = False,
        deliver_via_ai: bool = False,
        auto_send: bool = True,
        gif_requested: bool = False,
        generator: ImageGenerator | None = None,
        existing_result_paths: list[str] | None = None,
        existing_result_count: int = 0,
        personas: list[str] | None = None,
        requested_reference_mode: str = "auto",
        outfit_reference_count: int = 0,
        outfit_reference_strength: float = 1.0,
        nai_clean_context: dict[str, Any] | None = None,
        target_canvas: dict[str, Any] | None = None,
        size_sources: dict[str, str] | None = None,
    ) -> None:
        """Generate images and optionally send them to the user.

        Args:
            prompt: Final prompt sent to the image model.
            unified_msg_origin: Target session and usage scope.
            images_data: Optional reference images.
            aspect_ratio: Requested aspect ratio or unspecified marker.
            resolution: Requested resolution or unspecified marker.
            image_count: Requested sub-request count.
            task_id: Existing task ID, or ``None`` for a fallback task ID.
            is_usage_limit_admin: Whether usage limits are bypassed for display.
            deliver_via_ai: Whether results are handed back to the AI tool flow.
            auto_send: Whether to send generated images to the user directly.
            gif_requested: Whether the original input explicitly requested GIF.
            generator: Optional per-task generator; defaults to the executor's
                global generator.
            existing_result_paths: Existing output paths preserved across a
                plugin reload for a partially completed task.
            existing_result_count: Number of primary generated images already
                produced before reload.
            personas: Image-generation persona names selected for this task.
            requested_reference_mode: ``auto`` (default), ``precise`` or
                ``img2img``. For NAI, auto with references uses precise
                reference; only an explicit ``img2img`` selects img2img.
            outfit_reference_count: Number of trailing images that are NAI
                Outfit References (``base_caption=costume``).
            outfit_reference_strength: NAI Outfit Reference strength, 1.0–1.5.
            nai_clean_context: Optional metadata context for the NAI prompt
                cleaner (style/preset, locked tags, reference metadata, sources).
        """
        active_generator = generator or self.generator
        if not active_generator or not active_generator.adapter:
            if task_id:
                self.task_manager.mark_generation_task_failed(
                    task_id, "生图生成器未初始化"
                )
                logger.warning(
                    f"{log_prefix('Task', task_id)} 生成器未初始化，任务提前结束"
                )
            return

        if not task_id:
            task_id = new_task_id()

        capabilities = active_generator.adapter.get_capabilities()
        task_log = log_prefix("Task", task_id)
        adapter_config = getattr(active_generator, "adapter_config", None)
        adapter_type = getattr(adapter_config, "type", None)
        logger.debug(
            f"{task_log} 请求尺寸: 宽高比={safe_log_text(aspect_ratio)}，"
            f"分辨率={safe_log_text(resolution)}"
        )
        try:
            image_count = int(image_count)
        except (TypeError, ValueError):
            image_count = self.config_manager.default_image_count
        image_count = max(1, min(image_count, self.config_manager.max_image_count))
        if not (capabilities & ImageCapability.IMAGE_TO_IMAGE) and images_data:
            logger.warning(
                f"{task_log} 当前适配器不支持参考图，已忽略 {len(images_data)} 张图片"
            )
            images_data = None

        if (
            not (capabilities & ImageCapability.ASPECT_RATIO)
            and aspect_ratio != UNSPECIFIED_OPTION
        ):
            logger.debug(
                f"{task_log} 当前适配器不支持指定比例，已忽略参数: {safe_log_text(aspect_ratio)}"
            )
            aspect_ratio = UNSPECIFIED_OPTION

        if (
            not (capabilities & ImageCapability.RESOLUTION)
            and resolution != UNSPECIFIED_OPTION
        ):
            logger.debug(
                f"{task_log} 当前适配器不支持指定分辨率，已忽略参数: {safe_log_text(resolution)}"
            )
            resolution = UNSPECIFIED_OPTION

        final_ar = validate_aspect_ratio(aspect_ratio) or None
        if final_ar == UNSPECIFIED_OPTION:
            final_ar = None
        resolved_target_canvas: dict[str, Any] | None = None
        if adapter_type == AdapterType.NOVELAI:
            record_for_canvas = self._get_task_record(task_id)
            persisted_target = getattr(record_for_canvas, "target_canvas", None)
            canvas_input = target_canvas or persisted_target or None
            if canvas_input:
                canvas, canvas_error = validate_novelai_target_canvas(
                    canvas_input
                )
            else:
                canvas, canvas_error = resolve_novelai_canvas(
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                    size_sources=size_sources,
                )
            if canvas_error or canvas is None:
                self.task_manager.mark_generation_task_failed(
                    task_id, canvas_error or "NovelAI 画幅解析失败"
                )
                logger.warning(
                    f"{task_log} 画幅无效: "
                    f"{safe_log_text(canvas_error or 'NovelAI 画幅解析失败')}"
                )
                return
            resolved_target_canvas = canvas.to_target_dict()
            final_ar = canvas.aspect_ratio
            final_res = f"{canvas.width}×{canvas.height}"
            # Persist the exact canvas before the cleaner or any paid request.
            # Newly created tasks already contain it; this also covers resumed
            # and direct executor calls with an equivalent resolved canvas.
            result_sources = dict(size_sources or {})
            if not result_sources.get("effective"):
                result_sources["effective"] = canvas.source
            if (
                persisted_target != resolved_target_canvas
                or dict(getattr(record_for_canvas, "size_sources", {}) or {})
                != result_sources
            ):
                if not self._update_task_nai_state(
                    task_id,
                    target_canvas=resolved_target_canvas,
                    size_sources=result_sources,
                ):
                    await self._fail_before_generation(
                        task_id,
                        "NovelAI 最终画布状态保存失败；已停止生图，"
                        "未发出任何付费请求",
                        unified_msg_origin=unified_msg_origin,
                        deliver_via_ai=deliver_via_ai,
                        auto_send=auto_send,
                        task_log=task_log,
                    )
                    return
        else:
            final_res = validate_resolution(resolution)
            if final_res == UNSPECIFIED_OPTION:
                final_res = None

        images: list[ImageData] = []
        if images_data:
            for image in images_data:
                images.append(ensure_image_data(image))
        self.task_manager.update_generation_task_references(
            task_id,
            reference_image_count=len(images),
        )

        logger.debug(
            f"{task_log} 生图请求已规范化: 数量={image_count}张，参考图={len(images)}张，"
            f"宽高比={safe_log_text(final_ar or UNSPECIFIED_OPTION)}，"
            f"分辨率={safe_log_text(final_res or UNSPECIFIED_OPTION)}"
        )

        normalized_requested_mode = normalize_requested_reference_mode(
            requested_reference_mode
        )
        reference_mode = ""
        if adapter_type == AdapterType.NOVELAI and normalized_requested_mode == "img2img" and len(images) != 1:
            await self._fail_before_generation(task_id, "NAI 图生图需要且仅允许一张明确底图", unified_msg_origin=unified_msg_origin, deliver_via_ai=deliver_via_ai, auto_send=auto_send, task_log=task_log)
            return
        if adapter_type == AdapterType.NOVELAI and images:
            reference_mode = (
                "nai_img2img"
                if normalized_requested_mode == "img2img"
                else "nai_precise"
            )
        try:
            outfit_count = int(outfit_reference_count or 0)
        except (TypeError, ValueError):
            outfit_count = 0
        if adapter_type != AdapterType.NOVELAI:
            outfit_count = 0
        elif outfit_count < 0 or outfit_count > len(images):
            message = (
                "服装参考数量超出参考图数量，无法对齐参考角色元数据；"
                "已停止生图"
            )
            self._update_task_nai_state(
                task_id, nai_clean_status="failed"
            )
            await self._fail_before_generation(
                task_id,
                message,
                unified_msg_origin=unified_msg_origin,
                deliver_via_ai=deliver_via_ai,
                auto_send=auto_send,
                task_log=task_log,
            )
            return
        outfit_strength, outfit_error = normalize_outfit_strength(
            outfit_reference_strength
        )
        if outfit_strength is None:
            outfit_strength = 1.0
        if outfit_count and outfit_error:
            self.task_manager.mark_generation_task_failed(task_id, outfit_error)
            logger.warning(
                f"{task_log} 服装参考强度无效: {safe_log_text(outfit_error)}"
            )
            return
        if outfit_count and reference_mode == "nai_img2img":
            message = (
                "Outfit Reference 仅支持精准参考模式；"
                "请在参考方式选择自动或精准参考，不要选择图生图"
            )
            self.task_manager.mark_generation_task_failed(task_id, message)
            logger.warning(f"{task_log} {message}")
            return
        negative_prompt: str | None = None
        if adapter_type == AdapterType.NOVELAI:
            # NAI uses its own adapter prompt cleaner. When enabled, any
            # cleaner failure must stop the task before spending NAI credits.
            record = self._get_task_record(task_id)
            previous_clean_status = str(
                getattr(record, "nai_clean_status", "") or ""
            )
            extra = getattr(adapter_config, "extra", {}) or {}
            original_negative = str(extra.get("negative_prompt") or "")
            quality_preset = str(extra.get("quality_preset") or "standard").strip().lower() or "standard"
            persisted_context = getattr(record, "nai_clean_context", None) or {}
            clean_context = add_reference_metadata(
                nai_clean_context,
                generator=active_generator,
                image_count=len(images),
                reference_mode=reference_mode,
                outfit_reference_count=outfit_count,
                outfit_reference_strength=outfit_strength,
            )

            async def _persist_nai_state_or_fail(
                step: str, **changes: Any
            ) -> bool:
                if self._update_task_nai_state(task_id, **changes):
                    return True
                save_error = (
                    f"NAI 关键任务状态保存失败（{step}）；"
                    "未发出任何后续付费请求，已停止任务并结算额度"
                )
                await self._fail_before_generation(
                    task_id,
                    save_error,
                    unified_msg_origin=unified_msg_origin,
                    deliver_via_ai=deliver_via_ai,
                    auto_send=auto_send,
                    task_log=task_log,
                )
                return False

            if previous_clean_status not in {
                "",
                "pending",
                "cleaning",
                "cleaned",
                "disabled",
            }:
                error = (
                    "任务记录的 NAI 提示词清洗状态无效，已停止生图；"
                    "请重新提交任务"
                )
                self._update_task_nai_state(
                    task_id, nai_clean_status="failed"
                )
                await self._fail_before_generation(
                    task_id,
                    error,
                    unified_msg_origin=unified_msg_origin,
                    deliver_via_ai=deliver_via_ai,
                    auto_send=auto_send,
                    task_log=task_log,
                )
                return
            if previous_clean_status == "cleaning":
                error = (
                    "上次 NAI 提示词清洗状态不确定，为避免重复付费清洗，"
                    "已停止；请重新提交任务"
                )
                self._update_task_nai_state(
                    task_id, nai_clean_status="failed"
                )
                await self._fail_before_generation(
                    task_id,
                    error,
                    unified_msg_origin=unified_msg_origin,
                    deliver_via_ai=deliver_via_ai,
                    auto_send=auto_send,
                    task_log=task_log,
                )
                return
            # Every newly submitted NAI job has exactly one validated community recipe.
            # Direct command/API or invalid planner output uses a local compatible fallback.
            for old_key in ("artist_plan", "artist_categories", "artist_primary_category",
                            "artist_character_style", "artist_character_style_source", "artist_count"):
                clean_context.pop(old_key, None)
            source_items = clean_context.get("sources") or []
            raw_intent = next((str(x.get("text") or "") for x in source_items
                               if isinstance(x, dict) and x.get("source") == "user_message"), "")
            if not raw_intent:
                raw_intent = next((str(x.get("text") or "") for x in source_items
                                   if isinstance(x, dict) and x.get("source") in ("user", "upstream")), prompt)
            prior_id = persisted_context.get("recipe_id")
            try:
                rid = compatible_recipe(prior_id or clean_context.get("recipe_id"), raw_intent)
                if previous_clean_status in ("cleaned", "disabled") and (not prior_id or rid != prior_id):
                    raise ValueError("legacy task lacks recipe snapshot")
                selection_source = (persisted_context.get("recipe_selection_source")
                                    or clean_context.get("recipe_selection_source") or "planned") if rid else "fallback"
                if not rid:
                    rid = fallback_recipe(raw_intent, subject=str(clean_context.get("subject") or ""), nonce=task_id)
                recipe = recipe_for(rid)
                clean_context["recipe_id"] = rid
                clean_context["recipe_selection_source"] = selection_source
            except (ValueError, OSError, TypeError, KeyError) as exc:
                await self._fail_before_generation(
                    task_id, "NAI 画风配方无法读取或旧任务缺少配方，请重新提交任务",
                    unified_msg_origin=unified_msg_origin, deliver_via_ai=deliver_via_ai,
                    auto_send=auto_send, task_log=task_log,
                )
                return
            if previous_clean_status == "cleaned":
                persisted_positive = str(
                    getattr(record, "cleaned_prompt", "") or ""
                ).strip()
                persisted_negative = str(
                    getattr(record, "cleaned_negative_prompt", "") or ""
                ).strip()
                if not persisted_positive or not persisted_negative:
                    error = (
                        "任务记录缺少已清洗的正面或负面提示词，无法安全恢复；"
                        "请重新提交任务"
                    )
                    self._update_task_nai_state(
                        task_id, nai_clean_status="failed"
                    )
                    await self._fail_before_generation(
                        task_id,
                        error,
                        unified_msg_origin=unified_msg_origin,
                        deliver_via_ai=deliver_via_ai,
                        auto_send=auto_send,
                        task_log=task_log,
                    )
                    return
                prompt = persisted_positive
                negative_prompt = persisted_negative
                if not await _persist_nai_state_or_fail(
                    "确认沿用的清洗结果",
                    effective_reference_mode=reference_mode,
                    nai_clean_context=clean_context,
                ):
                    return
                logger.info(
                    "[ImageGen] NovelAI 沿用任务记录中已清洗的正负面词，跳过重复清洗"
                )
            elif previous_clean_status == "disabled":
                # Resume only a durable composed prompt; never add the same recipe twice.
                prompt = str(getattr(record, "cleaned_prompt", "") or "")
                negative_prompt = str(getattr(record, "cleaned_negative_prompt", "") or "")
                if not prompt:
                    await self._fail_before_generation(task_id, "NAI 配方拼装状态缺失，请重新提交",
                        unified_msg_origin=unified_msg_origin, deliver_via_ai=deliver_via_ai,
                        auto_send=auto_send, task_log=task_log)
                    return
                if not await _persist_nai_state_or_fail(
                    "确认沿用的参考上下文",
                    effective_reference_mode=reference_mode,
                    nai_clean_context=clean_context,
                ):
                    return
                logger.info("[ImageGen] NAI 提示词清洗器在任务中已显式停用，原生提示词直通")
            else:
                if not await _persist_nai_state_or_fail(
                    "记录参考上下文",
                    effective_reference_mode=reference_mode,
                    nai_clean_context=clean_context,
                ):
                    return
                if self.nai_prompt_cleaner.is_enabled():
                    if not await _persist_nai_state_or_fail(
                        "记录清洗中状态及选中配方",
                        nai_clean_status="cleaning",
                        nai_clean_context=clean_context,
                    ):
                        return
                    clean_exception = ""
                    # The adapter's global UC is a baseline, not an explicit
                    # negative instruction from the current message. Preserve
                    # the existing negative field and identify its provenance.
                    cleaner_sources = list((clean_context or {}).get("sources") or [])
                    if original_negative.strip():
                        cleaner_sources.append({
                            "source": "configured_negative",
                            "text": original_negative,
                            "order": len(cleaner_sources) + 1,
                        })
                    try:
                        nai_cleaned = await self.nai_prompt_cleaner.clean(
                            prompt,
                            negative=original_negative,
                            quality_preset=quality_preset,
                            style_preset=(clean_context or {}).get("style_preset"),
                            locked_tags=(clean_context or {}).get("locked_tags"),
                            references=(clean_context or {}).get("references"),
                            sources=cleaner_sources,
                            target_canvas=resolved_target_canvas,
                            recipe=recipe,
                        )
                    except Exception as exc:  # noqa: BLE001
                        nai_cleaned = None
                        clean_exception = type(exc).__name__
                        logger.warning(
                            f"{task_log} NAI 提示词清洗器调用异常: {clean_exception}"
                        )
                    meta = self._cleaner_meta(nai_cleaned)
                    if clean_exception:
                        error = (
                            "NAI 提示词清洗失败：清洗器调用异常"
                            f"（{clean_exception}）；已停止生图"
                        )
                    elif nai_cleaned is None:
                        error = (
                            "NAI 提示词清洗器已启用但没有返回结果；已停止生图"
                        )
                    elif nai_cleaned.error:
                        error = f"NAI 提示词清洗失败：{nai_cleaned.error}"
                    else:
                        error = ""
                    if error:
                        self._update_task_nai_state(
                            task_id,
                            nai_clean_status="failed",
                            nai_cleaner_meta=meta,
                        )
                        await self._fail_before_generation(
                            task_id,
                            error,
                            unified_msg_origin=unified_msg_origin,
                            deliver_via_ai=deliver_via_ai,
                            auto_send=auto_send,
                            task_log=task_log,
                        )
                        return
                    prompt = nai_cleaned.positive
                    negative_prompt = nai_cleaned.negative
                    if not await _persist_nai_state_or_fail(
                        "保存清洗结果",
                        nai_clean_status="cleaned",
                        cleaned_prompt=prompt,
                        cleaned_negative_prompt=negative_prompt,
                        nai_cleaner_meta=meta,
                    ):
                        return
                    logger.info(
                        "[ImageGen] NovelAI 提示词清洗器已整理最终正负面提示词"
                    )
                    if nai_cleaned.warnings:
                        logger.warning(
                            "[ImageGen] NovelAI 提示词清洗器 warnings: "
                            + safe_log_text("; ".join(nai_cleaned.warnings), 500)
                        )
                else:
                    # Cleaner-off still requires exactly one recipe. No additional LLM.
                    try:
                        prompt, negative_prompt = assemble_recipe(prompt, original_negative, recipe, quality_preset=quality_preset)
                        from ..shared.nai_v5_tokenizer import get_nai_v5_token_counter, NAI_V5_FULL_TOKEN_LIMIT
                        counter = get_nai_v5_token_counter()
                        if max(counter.count(stabilize_numeric_suffix_weights(prompt)), counter.count(stabilize_numeric_suffix_weights(negative_prompt))) > NAI_V5_FULL_TOKEN_LIMIT:
                            raise ValueError("over token budget")
                    except Exception:
                        await self._fail_before_generation(task_id, "NAI 配方拼装或长度校验失败",
                            unified_msg_origin=unified_msg_origin, deliver_via_ai=deliver_via_ai,
                            auto_send=auto_send, task_log=task_log)
                        return
                    if not await _persist_nai_state_or_fail(
                        "记录清洗器停用后的配方拼装", nai_clean_status="disabled",
                        cleaned_prompt=prompt, cleaned_negative_prompt=negative_prompt,
                        nai_clean_context=clean_context,
                    ):
                        return
                    logger.info("[ImageGen] NAI 清洗器已显式停用，已加载唯一配方")
        else:
            gpt_image = is_gpt_image_adapter(adapter_config)
            reference_guidance = ""
            if gpt_image:
                sources = list((nai_clean_context or {}).get("sources") or [])
                reference_guidance = next(
                    (str(s.get("text") or "") for s in sources
                     if isinstance(s, dict) and s.get("source") == "gpt_reference_map"),
                    "",
                )
                cleaned_prompt = await self.prompt_cleaner.clean(
                    remove_reference_guidance(prompt, reference_guidance), unified_msg_origin,
                    gpt_image=True, sources=sources,
                )
            else:
                cleaned_prompt = await self.prompt_cleaner.clean(prompt, unified_msg_origin)
            if cleaned_prompt:
                logger.info("[ImageGen] 提示词清洗器已整理最终提示词")
                if gpt_image:
                    cleaned_prompt = append_reference_guidance(cleaned_prompt, reference_guidance)
                self.task_manager.set_generation_task_cleaned_prompt(task_id, cleaned_prompt)
                prompt = cleaned_prompt
            elif gpt_image:
                # Cleaner-disabled and fallback paths retain the exact actual
                # reference-number mapping, without any new model request.
                prompt = append_reference_guidance(prompt, reference_guidance)

        if adapter_type == AdapterType.NOVELAI:
            # Persist before any paid request. A resume of an in-flight task
            # must fail instead of silently submitting the same request again.
            # Record the actual request settings rather than current UI defaults.
            # Reuse the existing durable metadata; older task records remain valid.
            last_record = self._get_task_record(task_id)
            nai_meta = dict(getattr(last_record, "nai_cleaner_meta", {}) or {})
            nai_meta["sampling"] = novelai_sampling_settings()
            nai_meta["recipe"] = recipe_summary(recipe, source=selection_source)
            weight_guard_changes = {}
            # Last serialization boundary: preserve the intended numeric
            # weight while ensuring digit-ending tags cannot be interpreted
            # as another weight opener by the image backend.
            safe_prompt = stabilize_numeric_suffix_weights(prompt)
            safe_negative = stabilize_numeric_suffix_weights(str(negative_prompt or ""))
            if safe_prompt != prompt or safe_negative != str(negative_prompt or ""):
                prompt, negative_prompt = safe_prompt, safe_negative
                weight_guard_changes["cleaned_prompt"] = prompt
                nai_meta["numeric_suffix_guard"] = True
                from ..shared.nai_v5_tokenizer import get_nai_v5_token_counter, NAI_V5_FULL_TOKEN_LIMIT
                counter = get_nai_v5_token_counter()
                if max(counter.count(prompt), counter.count(negative_prompt)) > NAI_V5_FULL_TOKEN_LIMIT:
                    await self._fail_before_generation(
                        task_id, "NAI 权重语法修复后超出提示词长度上限",
                        unified_msg_origin=unified_msg_origin, deliver_via_ai=deliver_via_ai,
                        auto_send=auto_send, task_log=task_log,
                    )
                    return

            if not await _persist_nai_state_or_fail(
                "记录已发起生图请求",
                nai_generation_attempted=True,
                nai_cleaner_meta=nai_meta,
                cleaned_negative_prompt=str(negative_prompt or ""),
                **weight_guard_changes,
            ):
                return

        try:
            await self._do_generate_and_send(
                prompt,
                unified_msg_origin,
                images,
                final_ar,
                final_res,
                image_count,
                task_id,
                is_usage_limit_admin,
                deliver_via_ai,
                auto_send,
                gif_requested=gif_requested,
                negative_prompt=negative_prompt,
                reference_mode=reference_mode,
                outfit_reference_count=outfit_count,
                outfit_reference_strength=outfit_strength,
                nai_clean_context=nai_clean_context,
                target_canvas=resolved_target_canvas,
                size_sources=dict(size_sources or {}),
                generator=active_generator,
                existing_result_paths=existing_result_paths,
                existing_result_count=existing_result_count,
            )
        except Exception:
            self.settle_generation_task_quota_once(task_id)
            raise

    def settle_generation_task_quota_once(
        self, task_id: str, *, actual_count: int | None = None
    ) -> None:
        """Persist usage and its receipt before marking task history settled."""
        record = self.task_manager.get_generation_task(task_id)
        if not record or record.quota_settled or record.quota_released:
            return
        if actual_count is None:
            if not record.usage_scope:
                return
            actual_count = record.result_count or len(record.result_paths)
        if not self.usage_manager.settle_task(record, actual_count=actual_count):
            return
        record.quota_usage_summary = self.usage_manager.format_usage(record)
        self.task_manager.mark_generation_task_quota_settled(task_id)

    async def retry_quota_settlements(self) -> None:
        """Retry quota writes independently of task completion callbacks."""
        while True:
            await asyncio.sleep(2)
            for task_id, actual_count in self.usage_manager.pending_settlements():
                self.settle_generation_task_quota_once(
                    task_id, actual_count=actual_count
                )

    async def _do_generate_and_send(
        self,
        prompt: str,
        unified_msg_origin: str,
        images: list[ImageData],
        aspect_ratio: str | None,
        resolution: str | None,
        image_count: int,
        task_id: str,
        is_usage_limit_admin: bool,
        deliver_via_ai: bool = False,
        auto_send: bool = True,
        *,
        gif_requested: bool = False,
        negative_prompt: str | None = None,
        reference_mode: str = "",
        outfit_reference_count: int = 0,
        outfit_reference_strength: float = 1.0,
        nai_clean_context: dict[str, Any] | None = None,
        target_canvas: dict[str, Any] | None = None,
        size_sources: dict[str, str] | None = None,
        generator: ImageGenerator | None = None,
        existing_result_paths: list[str] | None = None,
        existing_result_count: int = 0,
    ) -> None:
        """Execute generation logic and deliver results."""
        start_time = time.time()
        task_log = log_prefix("Task", task_id)
        skip_direct_delivery = deliver_via_ai or not auto_send or not unified_msg_origin
        active_generator = generator or self.generator
        if not active_generator:
            logger.warning(f"{task_log} 生成器未初始化，跳过生成请求")
            self.task_manager.mark_generation_task_failed(task_id, "生图生成器未初始化")
            return
        logger.debug(
            f"{task_log} 调用生图适配器: 数量={image_count}张，参考图={len(images)}张，"
            f"宽高比={safe_log_text(aspect_ratio or UNSPECIFIED_OPTION)}，"
            f"分辨率={safe_log_text(resolution or UNSPECIFIED_OPTION)}"
        )

        preserved_paths = list(existing_result_paths or [])
        preserved_count = max(0, existing_result_count)
        remaining_count = max(0, image_count - preserved_count)

        used_models: list[str] = []
        if remaining_count > 0:
            converted_images = await active_generator.convert_reference_images(images)
            (
                new_file_paths,
                new_count,
                errors,
                used_models,
            ) = await self._generate_image_requests_concurrently(
                task_id=task_id,
                task_log=task_log,
                prompt=prompt,
                images=converted_images,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                target_canvas=target_canvas,
                size_sources=size_sources,
                image_count=image_count,
                gif_requested=gif_requested,
                negative_prompt=negative_prompt,
                reference_mode=reference_mode,
                outfit_reference_count=outfit_reference_count,
                outfit_reference_strength=outfit_reference_strength,
                generator=active_generator,
                start_index=preserved_count + 1,
                initial_generated_count=preserved_count,
            )
            generated_file_paths = [*preserved_paths, *new_file_paths]
            generated_count = preserved_count + new_count
        else:
            generated_file_paths = preserved_paths
            generated_count = preserved_count
            errors = []

        duration = time.time() - start_time

        if not generated_file_paths:
            error = "; ".join(errors) or "模型未返回图片"
            self.task_manager.mark_generation_task_failed(task_id, error)
            if skip_direct_delivery:
                return
            sent = await self.context.send_message(
                unified_msg_origin,
                MessageChain().message(format_generation_failure_message(error)),
            )
            if sent:
                self.task_manager.mark_generation_task_delivered(task_id)
            return

        logger.debug(
            f"{task_log} 生成请求汇总: 耗时={duration:.2f}秒，"
            f"结果={generated_count}/{image_count}张，失败={len(errors)}项"
        )

        image_allowed, image_reason = await self.safety_auditor.audit_generated_images(
            prompt=prompt,
            image_paths=generated_file_paths,
            unified_msg_origin=unified_msg_origin,
        )
        if not image_allowed:
            self.settle_generation_task_quota_once(
                task_id,
                actual_count=generated_count,
            )
            self.task_manager.mark_generation_task_failed(
                task_id,
                f"图片内容审核未通过: {image_reason}",
            )
            if skip_direct_delivery:
                return
            sent = await self.context.send_message(
                unified_msg_origin,
                MessageChain().message(f"❌ 图片内容审核未通过: {image_reason}"),
            )
            if sent:
                self.task_manager.mark_generation_task_delivered(task_id)
            return

        result_message = "图片已生成"
        if errors:
            result_message = f"{result_message}；部分失败: {'; '.join(errors)}"

        self.settle_generation_task_quota_once(
            task_id,
            actual_count=generated_count,
        )

        model_label = ""
        if used_models:
            model_label = ", ".join(used_models)
        elif active_generator.adapter_config:
            cfg = active_generator.adapter_config
            model_label = f"{cfg.name}/{cfg.model}" if cfg.name else cfg.model

        task_record = self.task_manager.get_generation_task(task_id)
        if task_record and model_label and model_label != task_record.model:
            task_record.model = model_label

        if skip_direct_delivery:
            self.task_manager.mark_generation_task_succeeded(
                task_id,
                result_count=generated_count,
                result_paths=generated_file_paths,
                message=result_message,
            )
            return

        info_message = build_result_info_message(
            self.config_manager,
            self.usage_manager,
            unified_msg_origin=unified_msg_origin,
            is_usage_limit_admin=is_usage_limit_admin,
            duration=duration,
            result_count=generated_count,
            task_id=task_id,
            quota_record=task_record,
            model=model_label,
        )

        sent_batches, send_errors, acknowledged_paths = await self._send_generated_images(
            unified_msg_origin,
            generated_file_paths,
            info_message=info_message, task_id=task_id,
        )
        if send_errors:
            delivery_message = (
                f"图片已生成；已发送 {sent_batches} 批，"
                f"发送失败 {len(send_errors)} 批: {'; '.join(send_errors)}"
            )
        else:
            delivery_message = "图片已发送"
        if errors:
            delivery_message = f"{delivery_message}；部分生成失败: {'; '.join(errors)}"

        self.task_manager.mark_generation_task_succeeded(
            task_id,
            result_count=generated_count,
            result_paths=generated_file_paths,
            message=delivery_message,
        )
        if acknowledged_paths:
            self.task_manager.mark_generation_task_delivered(
                task_id, paths=acknowledged_paths,
            )

    async def _send_generated_images(
        self,
        unified_msg_origin: str,
        image_paths: list[str],
        *,
        info_message: str = "",
        task_id: str | None = None,
    ) -> tuple[int, list[str], list[str]]:
        """Send generated images in configured batches; retain actual confirmations."""
        max_per_message = max(1, self.config_manager.max_images_per_message)
        total = len(image_paths)
        sent_batches = 0
        errors: list[str] = []
        acknowledged_paths: list[str] = []
        for start in range(0, total, max_per_message):
            batch_paths = image_paths[start : start + max_per_message]
            chain = MessageChain()
            for file_path in batch_paths:
                chain.file_image(file_path)

            is_last_batch = start + max_per_message >= total
            if is_last_batch and info_message:
                chain.message("\n" + info_message)

            batch_index = start // max_per_message + 1
            try:
                result = await self.context.send_message(unified_msg_origin, chain)
                if result is False:
                    raise RuntimeError("消息平台明确返回发送失败")
                sent_batches += 1
                acknowledged_paths.extend(batch_paths)
                if task_id:
                    self.task_manager.record_generation_task_delivery_confirmation(task_id, batch_paths)
            except Exception as exc:
                error_message = (
                    f"第 {batch_index} 批发送失败: {safe_log_error_body(exc, 160)}"
                )
                errors.append(error_message)
                logger.error(f"{LOG} {error_message}", exc_info=True)
        return sent_batches, errors, acknowledged_paths

    async def _generate_image_requests_concurrently(
        self,
        *,
        task_id: str,
        task_log: str,
        prompt: str,
        images: list[ImageData],
        aspect_ratio: str | None,
        resolution: str | None,
        target_canvas: dict[str, Any] | None,
        size_sources: dict[str, str] | None,
        image_count: int,
        gif_requested: bool = False,
        negative_prompt: str | None = None,
        reference_mode: str = "",
        outfit_reference_count: int = 0,
        outfit_reference_strength: float = 1.0,
        generator: ImageGenerator | None = None,
        start_index: int = 1,
        initial_generated_count: int = 0,
    ) -> tuple[list[str], int, list[str], list[str]]:
        """Generate all requested images concurrently under request-level limits."""
        generated_file_paths: list[str] = []
        generated_count = 0
        total_generated_count = max(0, initial_generated_count)
        errors: list[str] = []
        used_models: list[str] = []
        pending_tasks: dict[asyncio.Task, int] = {}
        next_index = max(1, start_index)
        remaining_requests = max(0, image_count - next_index + 1)
        max_pending_requests = min(
            remaining_requests,
            max(1, self.config_manager.max_concurrent_tasks),
        )

        async def schedule_next_request() -> None:
            nonlocal next_index
            if next_index > image_count:
                return
            current_index = next_index
            next_index += 1
            self.task_manager.update_generation_task_item_result(
                task_id,
                index=current_index,
                status="running",
            )
            self.task_manager.update_generation_task_progress(
                task_id,
                current_index=current_index,
                result_count=total_generated_count,
                message=(
                    f"子请求 {current_index}/{image_count} 已调度，"
                    f"结果图片 {total_generated_count} 张"
                ),
            )
            task = asyncio.create_task(
                self._generate_one_image_request(
                    GenerationRequest(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        reference_mode=reference_mode,
                        outfit_reference_count=outfit_reference_count,
                        outfit_reference_strength=outfit_reference_strength,
                        images=images,
                        aspect_ratio=aspect_ratio,
                        resolution=resolution,
                        target_canvas=target_canvas,
                        size_sources=dict(size_sources or {}),
                        task_id=task_id,
                        batch_index=current_index,
                        batch_count=image_count,
                        gif_requested=gif_requested,
                        retry_status_callback=lambda retry_attempt, max_retry_attempts, current_index=current_index: (
                            self.task_manager.update_generation_task_retry_status(
                                task_id,
                                current_index=current_index,
                                retry_attempt=retry_attempt,
                                max_retry_attempts=max_retry_attempts,
                            )
                        ),
                    ),
                    generator=generator,
                ),
                name=f"image_generation_request:{task_id}:{current_index}",
            )
            pending_tasks[task] = current_index

        try:
            while len(pending_tasks) < max_pending_requests:
                await schedule_next_request()
            while pending_tasks:
                done_tasks, _ = await asyncio.wait(
                    pending_tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                for done_task in done_tasks:
                    current_index = pending_tasks.pop(done_task)
                    used_model = ""
                    request_failed = False
                    try:
                        outcome = done_task.result()
                        if isinstance(outcome, tuple):
                            result, used_model = outcome
                        else:
                            result = outcome
                    except Exception as exc:
                        result = None
                        request_failed = True
                        error_message = (
                            f"第 {current_index} 张生成失败: "
                            f"{safe_log_error_body(exc, 200)}"
                        )
                        errors.append(error_message)
                        self.task_manager.update_generation_task_item_result(
                            task_id,
                            index=current_index,
                            status="failed",
                            error=str(exc),
                        )
                        logger.debug(
                            f"{task_log} {safe_log_error_body(error_message, 200)}"
                        )

                    if result is None:
                        if not request_failed:
                            error_message = f"第 {current_index} 张生成失败: 模型未返回结果"
                            errors.append(error_message)
                            self.task_manager.update_generation_task_item_result(task_id,index=current_index,status="failed",error=error_message)
                        await schedule_next_request()
                        continue

                    if result.error:
                        error_message = f"第 {current_index} 张生成失败: {result.error}"
                        errors.append(error_message)
                        self.task_manager.update_generation_task_item_result(
                            task_id,
                            index=current_index,
                            status="failed",
                            error=result.error,
                        )
                        log_failed_item = (
                            logger.warning if image_count > 1 else logger.debug
                        )
                        log_failed_item(
                            f"{task_log} {safe_log_error_body(error_message, 200)}"
                        )
                    elif not result.images:
                        error_message = f"第 {current_index} 张生成失败: 模型未返回图片"
                        errors.append(error_message)
                        self.task_manager.update_generation_task_item_result(
                            task_id,
                            index=current_index,
                            status="failed",
                            error="模型未返回图片",
                        )
                        log_failed_item = (
                            logger.warning if image_count > 1 else logger.debug
                        )
                        log_failed_item(f"{task_log} {error_message}")
                    else:
                        saved_count = 0
                        for img_bytes in result.images:
                            # Adapters can return more than one image per request.
                            # Never save/charge more images than were admitted.
                            if total_generated_count >= image_count:
                                self.task_manager.update_generation_task_item_result(
                                    task_id,
                                    index=current_index,
                                    status="succeeded",
                                    result_count=saved_count,
                                )
                                break
                            file_path = self.image_processor.save_generated_image(
                                task_id, img_bytes
                            )
                            if file_path:
                                generated_file_paths.append(file_path)
                                generated_count += 1
                                total_generated_count += 1
                                saved_count += 1
                                self.task_manager.record_generation_task_output(
                                    task_id, file_path
                                )
                            else:
                                error_message = (
                                    f"第 {current_index} 张生成失败: 未能保存图片"
                                )
                                errors.append(error_message)
                                self.task_manager.update_generation_task_item_result(
                                    task_id,
                                    index=current_index,
                                    status="failed",
                                    result_count=saved_count,
                                    error="未能保存图片",
                                )
                                log_failed_item = (
                                    logger.warning if image_count > 1 else logger.debug
                                )
                                log_failed_item(f"{task_log} {error_message}")
                                break
                        else:
                            self.task_manager.update_generation_task_item_result(
                                task_id,
                                index=current_index,
                                status="succeeded",
                                result_count=saved_count,
                            )
                        if saved_count:
                            if used_model and used_model not in used_models:
                                used_models.append(used_model)
                            for image in result.auxiliary_images:
                                if path := self.image_processor.save_generated_image(
                                    task_id, image
                                ):
                                    generated_file_paths.append(path)
                                    self.task_manager.record_generation_task_output(
                                        task_id, path, counted=False
                                    )

                    self.task_manager.update_generation_task_progress(
                        task_id,
                        current_index=min(next_index, image_count),
                        result_count=total_generated_count,
                        message=(
                            f"子请求 {min(next_index - 1, image_count)}/{image_count} 已完成，"
                            f"结果图片 {total_generated_count} 张"
                        ),
                    )

                    if next_index <= image_count:
                        await schedule_next_request()
        except asyncio.CancelledError:
            if not self.task_manager.is_preserving_active_tasks_for_reload():
                self.task_manager.mark_unfinished_generation_task_items_cancelled(
                    task_id,
                    reason="任务已取消",
                )
            raise
        finally:
            for pending_task in pending_tasks:
                pending_task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)

        return generated_file_paths, generated_count, errors, used_models

    async def _run_generator_request(
        self,
        active_generator: ImageGenerator,
        request: GenerationRequest,
    ) -> GenerationResult:
        """Execute one generation call on `active_generator` under the semaphore."""
        if self.request_semaphore is None:
            return await active_generator.generate_preconverted(
                request,
                images=request.images,
            )
        if not hasattr(self, "_request_capacity_event"):
            async with self.request_semaphore:
                return await active_generator.generate_preconverted(request, images=request.images)
        while self._request_in_flight >= self._request_limit:
            self._request_capacity_event.clear()
            await self._request_capacity_event.wait()
        self._request_in_flight += 1
        try:
            return await active_generator.generate_preconverted(request, images=request.images)
        finally:
            self._request_in_flight -= 1
            self._request_capacity_event.set()

    async def _generate_one_image_request(
        self,
        request: GenerationRequest,
        *,
        generator: ImageGenerator | None = None,
    ) -> tuple[GenerationResult | None, str]:
        """Run one adapter generation request with optional cross-channel/fallback retry."""
        active_generator = generator or self.generator
        if not active_generator:
            return None, ""

        primary_key = (
            ImageGeneratorPool.model_key(active_generator.adapter_config)
            if active_generator.adapter_config
            else ""
        )
        primary_result = await self._run_generator_request(active_generator, request)
        if primary_result and not primary_result.error and primary_result.images:
            return primary_result, primary_key

        if primary_result is not None and not getattr(primary_result, "retry_allowed", True):
            return primary_result, primary_key
        if not self.generator_pool or not primary_key:
            return primary_result, primary_key
        primary_adapter_type = getattr(
            getattr(active_generator, "adapter_config", None), "type", None
        )
        if primary_adapter_type == AdapterType.NOVELAI:
            logger.info(
                "[ImageGen] NAI 请求失败后不自动重试或跨模型回退，"
                "避免重复付费请求"
            )
            return primary_result, primary_key

        candidates = self.config_manager.resolve_failover_candidates(primary_key)
        if not candidates:
            return primary_result, primary_key

        task_log = log_prefix("Task", request.task_id)
        primary_error = (
            primary_result.error
            if primary_result and primary_result.error
            else "模型未返回图片"
        )
        attempt_errors = [f"{primary_key}: {primary_error}"]
        primary_family = model_family_for(
            primary_key,
            getattr(active_generator, "adapter_config", None),
        )

        for cand_key, reason, cand_cfg in candidates:
            candidate_family = model_family_for(cand_key, cand_cfg)
            if candidate_family != primary_family:
                logger.info(
                    f"{task_log} 跳过跨模型家族回退: "
                    f"{safe_log_text(primary_family)} -> "
                    f"{safe_log_text(candidate_family)}"
                )
                continue
            cand_gen = self.generator_pool.get_or_create(cand_cfg)
            if not cand_gen.adapter:
                continue
            if (
                getattr(cand_gen.adapter, "requires_api_key", True)
                and not cand_cfg.api_keys
            ):
                logger.debug(
                    f"{task_log} 跳过未配置 API Key 的候选模型: {safe_log_text(cand_key)}"
                )
                continue
            cand_caps = cand_gen.adapter.get_capabilities()
            if request.images and not (cand_caps & ImageCapability.IMAGE_TO_IMAGE):
                logger.debug(
                    f"{task_log} 跳过不支持图生图的候选模型: {safe_log_text(cand_key)}"
                )
                continue

            reason_label = (
                "同模型跨渠道重试" if reason == "cross_channel" else "回退模型"
            )
            logger.warning(
                f"{task_log} 模型 {safe_log_text(primary_key)} 生成失败，"
                f"尝试{reason_label} -> {safe_log_text(cand_key)}"
            )
            if request.task_id:
                existing_record = self.task_manager.get_generation_task(request.task_id)
                self.task_manager.update_generation_task_progress(
                    request.task_id,
                    current_index=request.batch_index,
                    result_count=existing_record.result_count if existing_record else 0,
                    message=f"主模型失败，正在尝试{reason_label}: {cand_key}",
                )

            cand_request = GenerationRequest(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                reference_mode=request.reference_mode,
                outfit_reference_count=request.outfit_reference_count,
                outfit_reference_strength=request.outfit_reference_strength,
                images=request.images,
                aspect_ratio=(
                    request.aspect_ratio
                    if (cand_caps & ImageCapability.ASPECT_RATIO)
                    else None
                ),
                resolution=(
                    request.resolution
                    if (cand_caps & ImageCapability.RESOLUTION)
                    else None
                ),
                target_canvas=request.target_canvas,
                size_sources=dict(request.size_sources or {}),
                task_id=request.task_id,
                batch_index=request.batch_index,
                batch_count=request.batch_count,
                retry_status_callback=request.retry_status_callback,
                gif_requested=request.gif_requested,
            )
            cand_result = await self._run_generator_request(cand_gen, cand_request)
            if cand_result and not cand_result.error and cand_result.images:
                logger.info(f"{task_log} {reason_label}成功: {safe_log_text(cand_key)}")
                return cand_result, cand_key

            if cand_result is not None and not getattr(cand_result, "retry_allowed", True):
                return cand_result, cand_key
            cand_err = (
                cand_result.error
                if cand_result and cand_result.error
                else "模型未返回图片"
            )
            attempt_errors.append(f"{cand_key}: {cand_err}")

        return (
            GenerationResult(images=None, error="；".join(attempt_errors)),
            primary_key,
        )
