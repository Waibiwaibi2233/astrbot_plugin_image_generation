"""AstrBot image generation plugin entrypoint."""

from __future__ import annotations

import asyncio
import copy
import shutil
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star
from astrbot.core.config.astrbot_config import AstrBotConfig
from astrbot.core.star.star_tools import StarTools
from astrbot.core.utils.astrbot_path import get_astrbot_temp_path

from .core.adapters.generator import ImageGenerator, ImageGeneratorPool, create_adapter
from .core.api.service import ImageGenerationServiceImpl
from .core.audit.safety import SafetyAuditor
from .core.commands import CommandHandlerMixin
from .core.config.manager import (
    LLM_TOOL_IMAGE_GENERATION,
    LLM_TOOL_PRESET_EDIT,
    LLM_TOOL_PRESET_QUERY,
    LLM_TOOL_TASK_MANAGEMENT,
    ConfigManager,
)
from .core.config.session_models import SessionModelStore
from .core.config.templates import format_template_summary
from .core.generation.context_image_cache import RecentContextImageCache
from .core.generation.executor import GenerationExecutor
from .core.generation.image_processor import (
    GENERATED_IMAGE_EXTENSIONS,
    ImageProcessor,
    ensure_image_dir,
)
from .core.generation.options import (
    is_explicit_size,
    parse_generation_options,
    split_gif_prompt_option,
)
from .core.generation.gpt_image_context import (
    attach_reference_guidance, is_gpt_image_adapter, nearest_gpt_aspect,
    resolve_gpt_operation, single_user_input_index, user_reference_count,
)
from .core.shared.constants import SUPPORTED_ASPECT_RATIOS
from .core.generation.quoted_text import collect_quoted_text, has_quoted_text_source
from .core.generation.reference_collector import (
    ReferenceImageFetchError,
    collect_command_reference_images,
    ensure_image_data,
    filter_template_images_for_adapter,
)
from .core.llm.result_handler import LLMResultHandler
from .core.llm.tools import (
    ImageGenerationTool,
    ImageModelListTool,
    ImageTaskTool,
    PresetEditTool,
    PresetQueryTool,
    adjust_tool_parameters,
)
from .core.oauth import CodexOAuthStore
from .core.page import ImageGenerationPageAPI
from .core.generation.nai_task_state import (
    build_reference_fingerprints,
    normalize_requested_reference_mode,
    validate_and_rebuild_resume_context,
)
from .core.shared.logging import (
    log_prefix,
    mask_sensitive,
    safe_log_error_body,
    safe_log_text,
)
from .core.shared.resolution import (
    infer_size_sources,
    normalize_requested_resolution,
    resolve_novelai_canvas,
)
from .core.shared.nai_clean_context import add_reference_metadata
from .core.shared.types import AdapterConfig, AdapterType, ImageCapability, ImageData
from .core.tasks.ids import new_task_id
from .core.tasks.manager import TaskManager
from .core.tasks.models import (
    GenerationTaskCreationError,
    GenerationTaskRecord,
)
from .core.tasks.usage import UsageManager
from .service_protocol import ImageGenerationService

LOG = log_prefix("Plugin")


class ImageGenerationPlugin(CommandHandlerMixin, Star):
    """Main image generation plugin class."""

    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.context = context

        # Store persistent data in the plugin directory and images in AstrBot temp.
        self.data_dir = StarTools.get_data_dir()
        self.astrbot_temp_dir = Path(get_astrbot_temp_path())
        self.image_temp_dir = self.astrbot_temp_dir / "astrbot_plugin_image_generation"
        self.persisted_image_dir = self.data_dir / "generated_images"
        self.pending_task_refs_dir = self.data_dir / "pending_task_refs"
        self.page_upload_dir = ensure_image_dir(self.image_temp_dir / "page_uploads")

        # Initialize configuration management and per-session model bindings.
        self.codex_oauth_store = CodexOAuthStore(self.data_dir)
        self.config_manager = ConfigManager(
            config,
            settings_file=self.data_dir / "settings.json",
            oauth_store=self.codex_oauth_store,
        )
        self.session_model_store = SessionModelStore(
            self.data_dir / "session_models.json"
        )
        self.generator_pool = ImageGeneratorPool(oauth_store=self.codex_oauth_store)

        # Initialize usage accounting.
        self.usage_manager = UsageManager(
            str(self.data_dir), self.config_manager.usage_settings
        )

        # Initialize image processing.
        self.image_processor = ImageProcessor(
            str(self.image_temp_dir),
            self.config_manager.usage_settings.max_image_size_mb,
            str(self.data_dir),
            allowed_local_base_dirs=[str(self.astrbot_temp_dir)],
        )
        self.image_processor.configure_generated_output(
            enabled=self.config_manager.persist_generated_images,
            persist_dir=self.persisted_image_dir,
            limit=self.config_manager.persisted_image_limit,
        )
        self.recent_context_image_cache = RecentContextImageCache()

        # Initialize task management.
        self.task_manager = TaskManager(
            generation_history_limit=self.config_manager.generation_task_history_limit,
            generation_history_retention_days=self.config_manager.generation_task_history_retention_days,
            enable_generation_task_history=self.config_manager.enable_generation_task_history,
            max_queued_generation_tasks=self.config_manager.max_queued_generation_tasks,
            persistence_file=self.data_dir / "generation_tasks.json",
        )

        # Initialize LLM tool result handling.
        self.llm_result_handler = LLMResultHandler(
            context=self.context,
            config_manager=self.config_manager,
            task_manager=self.task_manager,
            image_processor=self.image_processor,
            create_background_task=self.create_background_task,
        )

        # Initialize safety auditing.
        self.safety_auditor = SafetyAuditor(self.context, self.config_manager)

        # Initialize generation execution.
        self.generation_executor = GenerationExecutor(
            context=self.context,
            config_manager=self.config_manager,
            image_processor=self.image_processor,
            task_manager=self.task_manager,
            usage_manager=self.usage_manager,
            safety_auditor=self.safety_auditor,
            generator_pool=self.generator_pool,
        )

        # Initialize the generator lazily after configuration is loaded.
        self.generator: ImageGenerator | None = None

        # Register WebUI Plugin Page APIs.
        self.page_api = ImageGenerationPageAPI(self)
        self.page_api.register()

    # Lifecycle.

    async def initialize(self):
        """Run when the plugin is loaded."""
        if self.config_manager.adapter_config:
            self.generator = self.generator_pool.get_or_create(
                self.config_manager.adapter_config
            )
            self.generation_executor.update_generator(self.generator)
            self.generation_executor.refresh_request_semaphore()
            logger.info(
                f"{LOG} 初始化生图生成器: "
                f"供应商={safe_log_text(self.config_manager.adapter_config.name)}，"
                f"模型={safe_log_text(self.config_manager.adapter_config.model)}，"
                f"最大并发生图请求={self.config_manager.max_concurrent_tasks}，"
                f"最大并发完整任务={self.config_manager.max_running_generation_tasks}，"
                f"最大排队任务={self.config_manager.max_queued_generation_tasks}"
            )
        else:
            logger.error(f"{LOG} 适配器配置加载失败，插件未初始化")

        resumable_records = self.task_manager.load_generation_history(
            self.usage_manager,
            resume_tasks_on_reload=self.config_manager.resume_tasks_on_reload,
            resume_max_age_minutes=self.config_manager.resume_task_max_age_minutes,
        )
        self.task_manager.create_task(
            self.generation_executor.retry_quota_settlements(),
            name="image_generation_quota_retry",
        )
        self.task_manager.configure_generation_queue(
            max_queued_generation_tasks=self.config_manager.max_queued_generation_tasks
        )
        self.task_manager.start_generation_workers(
            self.config_manager.max_running_generation_tasks
        )
        self._resume_persisted_tasks(resumable_records)
        self._cleanup_orphan_reference_dirs()

        # Register LLM tools.
        self._sync_llm_tools()
        self.context.service.provide(
            (ImageGenerationService, ImageGenerationServiceImpl(self))
        )

        logger.info(
            f"{LOG} 插件加载完成，模型: {safe_log_text(self.config_manager.adapter_config.model if self.config_manager.adapter_config else '未知')}"
        )

    async def terminate(self):
        """Run when the plugin is unloaded."""
        try:
            self.recent_context_image_cache.clear()
            await self.task_manager.cancel_all(
                preserve_active_tasks=self.config_manager.resume_tasks_on_reload
            )
            await self.generator_pool.close_all()
            self.generator = None
            logger.info(f"{LOG} 插件已卸载")
        except Exception as exc:
            logger.error(f"{LOG} 卸载清理出错: {exc}", exc_info=True)

    # Internal helpers.

    def context_image_cache_key(self, event: AstrMessageEvent, req: ProviderRequest | None = None) -> str:
        """Cache only a known sender within a verified conversation."""
        sender_id = str(event.get_sender_id() or "").strip() if hasattr(event, "get_sender_id") else ""
        source_request = req or (event.get_extra("provider_request") if hasattr(event, "get_extra") else None)
        conversation_id = str(getattr(getattr(event, "agent_session", None), "session_id", None) or getattr(getattr(source_request, "conversation", None), "cid", None) or "").strip()
        if not sender_id or not conversation_id:
            return ""
        return f"{event.unified_msg_origin}\n{conversation_id}\n{sender_id}"

    def get_recent_context_images(self, event: AstrMessageEvent) -> list[ImageData]:
        """Return recent validated images cached for one sender."""
        return self.recent_context_image_cache.get(self.context_image_cache_key(event))

    def is_recent_context_image_blocked(self, event: AstrMessageEvent) -> bool:
        cache = getattr(self, "recent_context_image_cache", None)
        return bool(cache and cache.is_blocked(self.context_image_cache_key(event)))

    @filter.on_llm_request(priority=230000)
    async def cache_current_request_images(
        self,
        event: AstrMessageEvent,
        req: ProviderRequest,
    ) -> None:
        """Cache images attached directly to the current message.

        Read the event message chain because image-captioning plugins may clear
        ``req.image_urls`` before this hook runs. Replied images are excluded so
        a text reply cannot replace the sender's previously cached image.
        """
        references = self.image_processor.collect_direct_event_image_urls(event)
        if not references and req.image_urls:
            # Some runners replace message images with bare base64 before hooks.
            references = [
                reference.strip()
                for reference in req.image_urls
                if isinstance(reference, str) and reference.strip()
            ]
        if not references:
            return

        cache_key = self.context_image_cache_key(event, req)
        if not cache_key:
            return
        # Invalidate the old image before downloading a newer one. A partial
        # fetch must not resurrect some stale picture as its replacement.
        self.recent_context_image_cache.put(cache_key, [], block_empty=True)
        references = list(dict.fromkeys(references))
        workspace_dir = self.image_processor.workspace_dir_for_origin(
            event.unified_msg_origin
        )
        images: list[ImageData] = []
        for reference in references:
            if image := await self.image_processor.download_image(
                reference,
                workspace_dir=workspace_dir,
                trusted_source=True,
            ):
                images.append(image)
        if len(images) != len(references):
            return

        self.recent_context_image_cache.put(cache_key, images)
        logger.debug(
            f"{LOG} 已缓存当前发送者最近一条图片消息: "
            f"用户={mask_sensitive(self.context_image_cache_key(event))}，"
            f"图片={len(images)}张"
        )

    @filter.on_llm_request(priority=-20)
    async def inject_recent_image_tasks(
        self,
        event: AstrMessageEvent,
        req: ProviderRequest,
    ) -> None:
        """Inject ephemeral recent LLM image task state without persisting to history."""
        self.llm_result_handler.inject_recent_task_context(event, req)
        self._apply_nai_artist_tool_contract(event, req)

    def _apply_nai_artist_tool_contract(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        """Advertise the server-selected adapter and delegate art planning to the plugin.

        AstrBot builds the request ToolSet before on_llm_request. Clone the
        tool/schema, never mutate shared registrations or other sessions.
        Older/custom runners without a ToolSet keep the descriptive fallback;
        runtime model locking in ImageGenerationTool still applies to them.
        """
        toolset = getattr(req, "func_tool", None)
        tools = getattr(toolset, "tools", None)
        if not isinstance(tools, list):
            return
        try:
            model_key, config = self.resolve_session_model(event.unified_msg_origin)
        except Exception:
            return
        adapter_type = getattr(config, "type", None)
        if adapter_type is None:
            return
        is_nai = adapter_type == AdapterType.NOVELAI
        is_gpt_image = "gpt-image" in str(model_key).lower() and adapter_type in (AdapterType.OPENAI, AdapterType.OPENAI_CHAT)
        for index, tool in enumerate(tools):
            if not isinstance(tool, ImageGenerationTool) or not getattr(tool, "active", True):
                continue
            params = copy.deepcopy(tool.parameters)
            fields = ("artist_categories", "artist_primary_category", "artist_character_style", "artist_character_style_source")
            if is_nai:
                fields += ("artist_count", "style")
            if is_gpt_image:
                fields += ("artist_count", "outfit_reference_images", "outfit_reference_from_context",
                           "outfit_reference_strength", "reference_mode")
            # The planner owns these decisions. Keep legacy runtime arguments
            # compatible, but do not burden the upstream model with them.
            for field in fields:
                params.get("properties", {}).pop(field, None)
            params["required"] = [k for k in params.get("required", []) if k not in fields]
            if is_nai:
                mode_notice = (
                    "【当前会话生图适配器为 NovelAI】插件自主规划拍法、画幅、美术方案并选出唯一画风配方。"
                    "除非用户明确提出，不需要填写画风、预设、画幅。画面描述以用户意图及必要可见内容为主，不堆通用质量、材质或光效套词。不得切换模型。"
                )
            else:
                mode_notice = (
                    "【当前会话生图适配器非 NovelAI】GPT Image 自动规划拍法、画幅和画风；"
                    "其他模型按原规则。不得切换模型。"
                )
            if is_nai or is_gpt_image:
                for name in ("preset", "aspect_ratio", "style"):
                    if name in params.get("properties", {}):
                        params["properties"][name]["description"] = {
                            "preset": "可选，仅用户明确指定的已配置预设；插件自动规划拍法。多个名称以空格隔开。",
                            "aspect_ratio": "可选，用户明确要求的画幅；未指定由插件自动规划。不得与 resolution 冲突。",
                            "style": "可选，用户明确要求的库内画风档位；未指定由插件自动规划，库外画风写在 prompt。",
                        }[name]
            if is_nai:
                if "subject" in params.get("properties", {}):
                    params["properties"]["subject"]["description"] += (
                        " 泛指一个女孩、大姐姐、成年女生等普通新角色为 other；只有明确要机器人本人或向机器人索要其本人照片才选 self。 "
                    )
                params["properties"]["prompt"]["description"] = (
                    "自然语言忠实传达主体、动作、明确人物设定、场景和用户要求。简短需求可直接用用户原话或等义短句；仅补理解画面、承接明确上下文所必需的信息。未指定角色造型、服装、配色、镜头、光照、配饰及背景道具由插件自主设计，不预先填充；"
                    "用户指定画风、光影、材质或原生标签时忠实保留，未指定的美术表现由下游规划器与所选配方完成。不自行选择画师或拼接画风串。不要机械套用游戏CG、2.5D、"
                    "精致插画、电影光、画质词串或画师组合；一般高清要求不等于指定媒介。不改变用户核心意图。仅明确GIF时追加 gif。"
                )
            if is_gpt_image:
                # Plain-language visual brief, inspired by the public Image
                # Prompting guide. This contract works even with cleaner off.
                params["properties"]["prompt"]["description"] = (
                    "用自然语言描写本次需要的画面：主体和动作、取景构图、场景、画风、配色光照材质以及必要限制。"
                    "简单需求可补合理而有用的可见细节，详细需求保留原设定与文案，不堆质量套词。"
                    "指定画内文字用引号保留原文、位置与排版。参考图按聊天图顺序及显式 URL 顺序称呼用户参考图1/2，"
                    "区分身份、服装、姿势、画风、构图和待编辑底图，不假装看过不可见图片；"
                    "局部改图先说明改什么，再说明要保持的属性，不为改图重新设计全画面。"
                    "仅明确 GIF 时使用 gif 后缀。"
                )
                params["properties"]["use_context_images"]["description"] = (
                    "普通参考图与底图都使用该字段获取聊天图片。用户要修改已有聊天图或以聊天图参考身份、服装、姿势、风格、构图时填 true；"
                    "新绘制且无聊天图参考填 false。用途写入 prompt。"
                )
                params["properties"]["reference_images"]["description"] = (
                    "可选，显式 URL 参考图，顺序与 prompt 描述一致；仅传本次必要素材。"
                    "GPT Image 的服装参考使用普通参考图，并在 prompt 说明只参考服装，不填 NovelAI 专属参数。"
                )
            replacement = copy.copy(tool)
            replacement.parameters = params
            replacement.description = mode_notice + (
                "生成或编辑用户所需图像。按本次主角选择 subject：self 为机器人本人（或泛指给机器人拍照），"
                "other 为其他人物，none 为无人物；只有 self 套用机器人人设。"
                "把视觉意图写成自然语言，不需要强行填旧画风、拍法或画幅。修改已有聊天图时实际取图，"
                "区分新图借鉴参考、局部编辑和多图合成。普通参考图可用于人物、服装、姿势、画风或构图，"
                "每张图用途由 prompt 说明。禁止自行切换模型。"
                if is_gpt_image else tool.description
            )
            request_toolset = copy.copy(toolset)
            request_toolset.tools = list(tools)
            request_toolset.tools[index] = replacement
            req.func_tool = request_toolset
            return

    @filter.on_llm_tool_respond()
    async def track_external_image_delivery(
        self,
        event: AstrMessageEvent,
        tool: Any,
        tool_args: dict[str, Any] | None,
        tool_result: Any,
    ) -> None:
        """Settle unsent task images delivered via the core send_message_to_user tool."""
        self.llm_result_handler.record_external_tool_delivery(
            event, tool, tool_args, tool_result
        )

    def _sync_llm_tools(self) -> None:
        """Synchronize enabled LLM tools with current configuration at runtime."""
        tool_specs: list[tuple[str, str, Any]] = [
            (LLM_TOOL_IMAGE_GENERATION, "generate_image", ImageGenerationTool),
            (LLM_TOOL_IMAGE_GENERATION, "list_image_models", ImageModelListTool),
            (LLM_TOOL_PRESET_QUERY, "query_image_presets", PresetQueryTool),
            (LLM_TOOL_TASK_MANAGEMENT, "manage_image_tasks", ImageTaskTool),
            (LLM_TOOL_PRESET_EDIT, "edit_image_presets", PresetEditTool),
        ]
        llm_tool_manager = None
        if hasattr(self.context, "get_llm_tool_manager"):
            llm_tool_manager = self.context.get_llm_tool_manager()

        tools_to_add = []
        for config_key, tool_name, tool_cls in tool_specs:
            enabled = self.config_manager.is_llm_tool_enabled(config_key)
            if tool_cls is ImageGenerationTool and enabled and not self.generator:
                logger.warning(f"{LOG} 生图工具已启用，但生成器未初始化")
                enabled = False
            if enabled:
                tool = tool_cls(plugin=self)
                if isinstance(tool, ImageGenerationTool):
                    self._adjust_tool_parameters(tool)
                tools_to_add.append(tool)
            elif llm_tool_manager is not None and hasattr(
                llm_tool_manager, "remove_func"
            ):
                llm_tool_manager.remove_func(tool_name)

        if tools_to_add:
            self.context.add_llm_tools(*tools_to_add)
            logger.info(
                f"{LOG} 已注册 LLM 工具: "
                + ", ".join(tool.name for tool in tools_to_add)
            )

    def _combined_provider_capabilities(self) -> ImageCapability:
        """Return the union of capabilities across all configured providers."""
        combined = ImageCapability.NONE
        for provider_cfg in self.config_manager.all_provider_configs:
            try:
                combined |= create_adapter(
                    provider_cfg, oauth_store=self.codex_oauth_store
                ).get_capabilities()
            except ValueError:
                continue
        if (
            combined == ImageCapability.NONE
            and self.generator
            and self.generator.adapter
        ):
            combined = self.generator.adapter.get_capabilities()
        return combined

    def _adjust_tool_parameters(self, tool: ImageGenerationTool) -> None:
        """Adjust LLM tool parameters based on all configured provider capabilities."""
        capabilities = self._combined_provider_capabilities()
        if capabilities == ImageCapability.NONE:
            return
        adjust_tool_parameters(tool, capabilities)
        props = tool.parameters.get("properties", {})
        if not self.config_manager.personas:
            props.pop("persona", None)
            return
        persona_props = props.get("persona")
        if not isinstance(persona_props, dict):
            return
        persona_props.pop("enum", None)
        if persona_names := "、".join(self.config_manager.personas):
            persona_props["description"] = (
                str(persona_props.get("description", "")).rstrip("。")
                + f"。可用人设: {persona_names}"
            )

    def create_background_task(
        self, coro: Coroutine[Any, Any, Any], name: str | None = None
    ) -> asyncio.Task:
        """Create a background task and register it with the task manager."""
        return self.task_manager.create_task(coro, name=name)

    def resolve_session_model(
        self,
        unified_msg_origin: str | None = None,
        *,
        explicit_model: str | None = None,
    ) -> tuple[str, AdapterConfig | None]:
        """Resolve the effective `provider/model` and adapter config for a session.

        Resolution priority: explicit model > per-session override > global default.

        Args:
            unified_msg_origin: Optional session UMO.
            explicit_model: Optional explicit `provider/model` override.

        Returns:
            A `(model_key, adapter_config)` tuple.
        """
        explicit = str(explicit_model or "").strip()
        if explicit:
            cfg = self.config_manager.resolve_adapter_config(
                explicit,
                fallback_to_default=False,
                require_listed_model=False,
            )
            if cfg is not None:
                return ImageGeneratorPool.model_key(cfg), cfg

        session_override = self.session_model_store.get(unified_msg_origin)
        if session_override:
            cfg = self.config_manager.resolve_adapter_config(
                session_override,
                fallback_to_default=False,
                require_listed_model=True,
            )
            if cfg is not None:
                return ImageGeneratorPool.model_key(cfg), cfg

        default_cfg = self.config_manager.adapter_config
        if default_cfg is None:
            return "", None
        return ImageGeneratorPool.model_key(default_cfg), default_cfg

    def get_generator_for_session(
        self,
        unified_msg_origin: str | None = None,
        *,
        explicit_model: str | None = None,
    ) -> tuple[ImageGenerator | None, str]:
        """Return a pooled generator and canonical model key for one session."""
        model_key, adapter_config = self.resolve_session_model(
            unified_msg_origin,
            explicit_model=explicit_model,
        )
        if adapter_config is None:
            return None, ""
        return self.generator_pool.get_or_create(adapter_config), model_key

    def get_generation_models(
        self, unified_msg_origin: str | None = None
    ) -> tuple[list[str], str, str]:
        """Return the selectable models, effective session model and global default."""
        global_model, _ = self.resolve_session_model()
        effective_model = global_model
        if unified_msg_origin:
            effective_model, _ = self.resolve_session_model(unified_msg_origin)
        return self.config_manager.available_models, effective_model, global_model

    def prepare_generation_model(
        self,
        unified_msg_origin: str | None = None,
        *,
        requested_model: str | None = None,
        server_bound: bool = False,
    ) -> tuple[ImageGenerator, str]:
        """Select a generator for a new request and validate its credentials.

        An external explicit request must match a selectable model. An omitted
        model uses the current session binding or global default. A trusted
        server-bound snapshot (only from the LLM entrypoint) may be an existing
        configured global default not listed in selectable models; it must
        resolve to precisely the same key and cannot fall back.

        Raises:
            GenerationTaskCreationError: If the model, adapter or API key is unavailable.
        """
        model = str(requested_model or "").strip()
        if server_bound and not model:
            raise GenerationTaskCreationError("model_not_found", "当前会话未绑定有效生图模型")
        if model and not server_bound and model not in self.config_manager.available_models:
            raise GenerationTaskCreationError(
                "model_not_found", f"未知生图模型: {model}"
            )
        generator, model_key = self.get_generator_for_session(
            unified_msg_origin, explicit_model=model
        )
        if server_bound and model_key != model:
            raise GenerationTaskCreationError("model_not_found", "当前生图模型配置已变化，请重新发起生图")
        if not generator or not generator.adapter:
            raise GenerationTaskCreationError(
                "generator_not_initialized", "生图生成器未初始化"
            )
        if not self._generator_has_required_api_key(generator):
            raise GenerationTaskCreationError(
                "api_key_missing", "未配置 API Key，无法生成图片"
            )
        return generator, model_key

    def set_session_model(self, unified_msg_origin: str, model: str) -> str:
        """Bind a session UMO to a configured model without changing global default.

        Args:
            unified_msg_origin: Target session UMO.
            model: Model identifier in `provider/model` form.

        Returns:
            Canonical bound model string.

        Raises:
            ValueError: When `unified_msg_origin` is empty or `model` is unknown.
        """
        umo = str(unified_msg_origin or "").strip()
        normalized_model = str(model or "").strip()
        if not umo:
            raise ValueError("缺少会话 UMO")
        if not normalized_model:
            self.session_model_store.delete(umo)
            return ""
        if normalized_model not in self.config_manager.available_models:
            raise ValueError(f"未知模型: {normalized_model}")
        self.session_model_store.set(umo, normalized_model)
        return normalized_model

    def reset_session_model(self, unified_msg_origin: str) -> bool:
        """Remove a session's model override so it follows the global default."""
        return self.session_model_store.delete(unified_msg_origin)

    def has_required_api_key(
        self,
        unified_msg_origin: str | None = None,
        *,
        explicit_model: str | None = None,
    ) -> bool:
        """Return whether the resolved adapter has all required credentials."""
        generator, _ = self.get_generator_for_session(
            unified_msg_origin,
            explicit_model=explicit_model,
        )
        return self._generator_has_required_api_key(generator)

    @staticmethod
    def _generator_has_required_api_key(generator: ImageGenerator | None) -> bool:
        adapter = generator.adapter if generator else None
        if not bool(getattr(adapter, "requires_api_key", True)):
            return True
        adapter_config = generator.adapter_config if generator else None
        return bool(adapter_config and adapter_config.api_keys)

    def reload_runtime_settings(self) -> None:
        """Refresh runtime helpers after config values are reloaded."""
        self.usage_manager.update_settings(self.config_manager.usage_settings)
        self.image_processor.update_settings(
            self.config_manager.usage_settings.max_image_size_mb
        )
        self.image_processor.configure_generated_output(
            enabled=self.config_manager.persist_generated_images,
            persist_dir=self.persisted_image_dir,
            limit=self.config_manager.persisted_image_limit,
        )
        self.generation_executor.update_generator(self.generator)
        self.generation_executor.refresh_request_semaphore()
        self.task_manager.configure_generation_queue(
            max_queued_generation_tasks=self.config_manager.max_queued_generation_tasks
        )
        self.task_manager.configure_generation_history(
            generation_history_limit=self.config_manager.generation_task_history_limit,
            generation_history_retention_days=self.config_manager.generation_task_history_retention_days,
            enable_generation_task_history=self.config_manager.enable_generation_task_history,
            resume_tasks_on_reload=self.config_manager.resume_tasks_on_reload,
        )
        self.task_manager.update_generation_worker_count(
            self.config_manager.max_running_generation_tasks
        )

    async def apply_config_update(self) -> None:
        """Hot-apply updated configuration without reloading the plugin."""
        self.config_manager.reload()
        self.generator_pool.detach_all()
        if self.config_manager.adapter_config:
            self.generator = self.generator_pool.get_or_create(
                self.config_manager.adapter_config
            )
        else:
            self.generator = None
        self.reload_runtime_settings()
        self._sync_llm_tools()

    async def switch_generation_model(self, model: str) -> None:
        """Persist and activate the global default generation model.

        Args:
            model: Full model identifier in `provider/model` form.
        """
        self.config_manager.save_model_setting(model)
        await self.apply_config_update()

    def _stage_task_reference_images(
        self,
        task_id: str,
        images_data: list[ImageData | tuple[bytes, str]] | None,
    ) -> list[str]:
        """Persist task reference images so a reload can resume image-to-image tasks."""
        if not images_data or not self.config_manager.resume_tasks_on_reload:
            return []
        target_dir = ensure_image_dir(self.pending_task_refs_dir / task_id)
        staged_paths: list[str] = []
        for idx, raw_image in enumerate(images_data):
            image = ensure_image_data(raw_image)
            suffix = GENERATED_IMAGE_EXTENSIONS.get(image.mime_type, ".png")
            file_path = target_dir / f"ref_{idx}{suffix}"
            try:
                file_path.write_bytes(image.data)
                staged_paths.append(str(file_path))
            except OSError as exc:
                logger.warning(
                    f"{log_prefix('Task', task_id)} 暂存参考图失败: {safe_log_text(exc, 160)}"
                )
        return staged_paths

    def _load_staged_reference_images(self, paths: list[str]) -> list[ImageData]:
        """Load staged reference images back from disk for a resumed task."""
        images: list[ImageData] = []
        for raw_path in paths:
            file_path = Path(raw_path)
            if not file_path.is_file():
                continue
            try:
                data = file_path.read_bytes()
            except OSError:
                continue
            validated = self.image_processor.validate_image_data(
                data,
                log_source=file_path.name,
            )
            if validated:
                images.append(validated)
        return images

    def _cleanup_task_reference_files(self, task_id: str) -> None:
        """Remove staged reference images once a task reaches terminal state."""
        target_dir = self.pending_task_refs_dir / task_id
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)

    def _cleanup_orphan_reference_dirs(self) -> None:
        """Remove stale reference directories belonging to inactive tasks."""
        if not self.pending_task_refs_dir.is_dir():
            return
        active_ids = {
            record.task_id
            for record in self.task_manager.list_generation_tasks(
                include_finished=False,
                limit=500,
            )
        }
        for child in self.pending_task_refs_dir.iterdir():
            if child.is_dir() and child.name not in active_ids:
                shutil.rmtree(child, ignore_errors=True)

    def _resume_persisted_tasks(
        self,
        resumable_records: list[GenerationTaskRecord],
    ) -> None:
        """Re-enqueue persisted unfinished tasks after plugin reload."""
        if not resumable_records:
            return
        global_model, _ = self.resolve_session_model()
        resumed_count = 0
        def reject_resume(record, message):
            if record.source == "LLM工具" and record.auto_send and getattr(self, "llm_result_handler", None):
                try:
                    self.llm_result_handler.attach_task_wakeup(record, source_event=None)
                except Exception:
                    logger.warning(f"{LOG} 恢复失败通知注册失败")
            self.task_manager.mark_generation_task_failed(record.task_id, message)
            self._handle_generation_task_terminal(record)
        for record in resumable_records:
            model = record.model.strip()
            try:
                if model and model == global_model:
                    generator, resolved_model = self.prepare_generation_model()
                else:
                    generator, resolved_model = self.prepare_generation_model(
                        record.unified_msg_origin or None, requested_model=model
                    )
                if model and resolved_model != model:
                    raise GenerationTaskCreationError(
                        "model_not_found", f"原生图模型不可用: {model}"
                    )
            except GenerationTaskCreationError as exc:
                reject_resume(record, f"插件重载后无法恢复任务: {exc.message}")
                continue
            record.model = resolved_model
            staged_images = self._load_staged_reference_images(
                record.reference_image_paths
            )
            existing_paths = list(record.result_paths)
            existing_count = record.result_count or len(existing_paths)
            resume_context = dict(record.nai_clean_context or {})
            adapter_type = getattr(
                getattr(generator, "adapter_config", None), "type", None
            )
            if adapter_type != AdapterType.NOVELAI:
                expected = int(record.reference_image_count or 0)
                if len(staged_images) != expected or (expected and build_reference_fingerprints(staged_images) != list(record.reference_fingerprints or [])) or ((record.started_at is not None or record.current_index > 0) and existing_count < record.requested_count):
                    reject_resume(record, "原任务参考图或请求状态无法安全确认，插件重载后已停止；请检查结果后重新提交")
                    continue
            if adapter_type == AdapterType.NOVELAI:
                try:
                    rebuilt_context, resume_error = (
                        validate_and_rebuild_resume_context(
                            record=record,
                            images=staged_images,
                            generator=generator,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    rebuilt_context = None
                    resume_error = (
                        "恢复校验异常，旧任务记录无法确认参考图/清洗状态，"
                        f"请重新提交任务（{type(exc).__name__}）"
                    )
                if resume_error:
                    failure_message = f"无法安全恢复 NAI 任务: {resume_error}"
                    reject_resume(record, failure_message)
                    continue
                resume_context = rebuilt_context or {}
                self.task_manager.update_generation_task_nai_state(
                    record.task_id, nai_clean_context=resume_context
                )

            def _make_resume_coro(
                rec: GenerationTaskRecord = record,
                gen: ImageGenerator = generator,
                refs: list[ImageData] = staged_images,
                prev_paths: list[str] = existing_paths,
                prev_count: int = existing_count,
                ctx: dict[str, Any] = resume_context,
            ):
                return self.generation_executor.generate_and_send_image_async(
                    prompt=rec.prompt,
                    images_data=refs or None,
                    unified_msg_origin=rec.unified_msg_origin,
                    aspect_ratio=rec.aspect_ratio,
                    resolution=rec.resolution,
                    target_canvas=dict(rec.target_canvas or {}) or None,
                    size_sources=dict(rec.size_sources or {}) or None,
                    image_count=rec.requested_count,
                    task_id=rec.task_id,
                    is_usage_limit_admin=rec.is_usage_limit_admin,
                    deliver_via_ai=rec.source == "LLM工具" and rec.auto_send,
                    auto_send=rec.auto_send,
                    gif_requested=rec.gif_requested,
                    generator=gen,
                    existing_result_paths=prev_paths,
                    existing_result_count=prev_count,
                    # Do not infer persona identity from a display summary.
                    personas=[],
                    requested_reference_mode=rec.requested_reference_mode,
                    outfit_reference_count=rec.outfit_reference_count,
                    outfit_reference_strength=rec.outfit_reference_strength,
                    nai_clean_context=ctx,
                )

            if self.task_manager.enqueue_resumed_generation_task(
                record.task_id,
                _make_resume_coro,
                terminal_callback=self._handle_generation_task_terminal,
            ):
                resumed_count += 1
                if record.source == "LLM工具" and record.auto_send:
                    try:
                        self.llm_result_handler.attach_task_wakeup(
                            record,
                            source_event=None,
                        )
                    except Exception:
                        logger.error(
                            f"{log_prefix('Task', record.task_id)} 重载恢复任务注册唤醒失败",
                            exc_info=True,
                        )
        if resumed_count:
            logger.info(f"{LOG} 已恢复插件重载前未完成的生图任务: {resumed_count} 个")

    def create_generation_task(
        self,
        *,
        task_id: str,
        source: str,
        prompt: str,
        images_data: list[ImageData | tuple[bytes, str]] | None,
        unified_msg_origin: str,
        aspect_ratio: str,
        resolution: str,
        image_count: int,
        is_usage_limit_admin: bool,
        preset: str | None = None,
        preset_label: str = "预设",
        presets: list[str] | None = None,
        personas: list[str] | None = None,
        source_event: AstrMessageEvent | None = None,
        sender_id: str | None = None,
        group_id: str | None = None,
        caller_type: str = "auto",
        auto_send: bool = True,
        gif_requested: bool = False,
        model: str | None = None,
        requested_model: str | None = None,
        server_bound_model: bool = False,
        server_bound_adapter_type: AdapterType | None = None,
        reference_mode: str = "auto",
        outfit_reference_count: int = 0,
        outfit_reference_strength: float = 1.0,
        nai_clean_context: dict[str, Any] | None = None,
        size_sources: dict[str, str] | None = None,
    ) -> GenerationTaskRecord:
        """Create and track an image generation task in the unified task manager.

        Pass the resolved model key as `model` and an explicit per-request
        choice as `requested_model` so it is revalidated before queueing.
        Only internal LLM tool code passes server_bound_model=True, denoting
        the trusted snapshot from the user-controlled session configuration.
        """
        if preset is None:
            preset, preset_label = format_template_summary(
                presets or [],
                personas or [],
            )
        image_count = self.normalize_image_count(image_count)
        message_type = None
        conversation_id = ""
        wakeup_meta: dict[str, Any] = {}
        if source_event is not None:
            if source_event.unified_msg_origin != unified_msg_origin:
                raise GenerationTaskCreationError(
                    "invalid_identity", "发送者事件与任务会话不一致"
                )
            sender_id = source_event.get_sender_id()
            message_type = source_event.get_message_type()
            group_id = source_event.get_group_id()
            source_request = source_event.get_extra("provider_request")
            conversation_id = str(
                getattr(
                    getattr(source_event, "agent_session", None), "session_id", None
                )
                or getattr(getattr(source_request, "conversation", None), "cid", None)
                or ""
            ).strip()
            if source == "LLM工具":
                wakeup_meta = {
                    "role": str(getattr(source_event, "role", "member") or "member"),
                    "sender_id": str(sender_id or ""),
                    "sender_name": str(
                        source_event.get_sender_name()
                        if hasattr(source_event, "get_sender_name")
                        else ""
                    ),
                    "self_id": str(
                        source_event.get_self_id()
                        if hasattr(source_event, "get_self_id")
                        else ""
                    ),
                    "group_id": str(group_id or ""),
                    "allow_admin_role": source_event.get_extra(
                        "_api_key_allow_admin_role"
                    ),
                }
            caller_type = (
                "user"
                if sender_id
                or self.config_manager.usage_settings.enable_user_daily_limit
                else "legacy"
            )
        sender_id = str(sender_id or "").strip()
        if caller_type == "auto":
            caller_type = (
                "user" if sender_id else ("legacy" if unified_msg_origin else "system")
            )
        if caller_type not in {"user", "system", "legacy"}:
            raise GenerationTaskCreationError("invalid_identity", "无效的调用身份类型")
        if sender_id and not unified_msg_origin:
            raise GenerationTaskCreationError(
                "invalid_identity", "个人额度需要真实发送者及会话 UMO"
            )
        if caller_type == "system" and sender_id:
            raise GenerationTaskCreationError(
                "invalid_identity", "系统调用不能携带用户身份"
            )
        if caller_type == "user" and not sender_id:
            raise GenerationTaskCreationError(
                "invalid_identity", "用户调用缺少真实发送者 ID"
            )
        if sender_id:
            caller_type = "user"
        if server_bound_model:
            resolved_generator, current_model = self.prepare_generation_model(
                unified_msg_origin or None, requested_model=requested_model, server_bound=True
            )
        elif str(requested_model or "").strip():
            resolved_generator, current_model = self.prepare_generation_model(
                unified_msg_origin or None, requested_model=requested_model
            )
        else:
            resolved_generator, current_model = self.get_generator_for_session(
                unified_msg_origin or None, explicit_model=model
            )
        resolved_size_sources = dict(size_sources or {})
        target_canvas: dict[str, Any] | None = None
        resolved_adapter_type = getattr(
            getattr(resolved_generator, "adapter_config", None), "type", None
        )
        if server_bound_model and server_bound_adapter_type is not None and resolved_adapter_type != server_bound_adapter_type:
            raise GenerationTaskCreationError("model_not_found", "当前生图模型适配器已变化，请重新发起生图")
        if resolved_adapter_type == AdapterType.NOVELAI:
            canvas, canvas_error = resolve_novelai_canvas(
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                size_sources=resolved_size_sources,
            )
            if canvas_error or canvas is None:
                raise GenerationTaskCreationError(
                    "invalid_canvas",
                    canvas_error or "NovelAI 画幅解析失败",
                )
            target_canvas = canvas.to_target_dict()
            resolved_size_sources["effective"] = canvas.source
        quota_date, quota_scopes, quota_exempt = self.usage_manager.reserve_task(
            task_id,
            unified_msg_origin,
            image_count,
            sender_id=sender_id,
            message_type=message_type,
            group_id=str(group_id or "").strip(),
            is_admin=is_usage_limit_admin,
        )
        try:
            staged_ref_paths = self._stage_task_reference_images(task_id, images_data)
            requested_reference_mode = normalize_requested_reference_mode(reference_mode)
            reference_fingerprints = build_reference_fingerprints(images_data)
        except BaseException:
            try:
                self._cleanup_task_reference_files(task_id)
            finally:
                self.usage_manager.rollback_task(task_id)
            raise

        def _generation_coro_factory():
            return self.generation_executor.generate_and_send_image_async(
                prompt=prompt,
                images_data=images_data or None,
                unified_msg_origin=unified_msg_origin,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                target_canvas=target_canvas,
                size_sources=resolved_size_sources,
                image_count=image_count,
                task_id=task_id,
                is_usage_limit_admin=is_usage_limit_admin,
                deliver_via_ai=source == "LLM工具" and auto_send,
                auto_send=auto_send,
                gif_requested=gif_requested,
                generator=resolved_generator,
                personas=list(personas or []),
                requested_reference_mode=requested_reference_mode,
                outfit_reference_count=outfit_reference_count,
                outfit_reference_strength=outfit_reference_strength,
                nai_clean_context=nai_clean_context,
            )

        try:
            record = self.task_manager.create_generation_task(
                _generation_coro_factory,
                task_id=task_id,
                source=source,
                unified_msg_origin=unified_msg_origin,
                conversation_id=conversation_id,
                prompt=prompt,
                reference_image_count=len(images_data or []),
                requested_count=image_count,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                target_canvas=target_canvas,
                size_sources=resolved_size_sources,
                model=current_model,
                preset=preset,
                preset_label=preset_label,
                usage_scope=unified_msg_origin,
                quota_version=3,
                sender_id=sender_id,
                quota_caller_type=caller_type,
                quota_scopes=quota_scopes,
                quota_exempt=quota_exempt,
                reserved_count=image_count if quota_scopes and not quota_exempt else 0,
                quota_date=quota_date,
                is_usage_limit_admin=is_usage_limit_admin,
                auto_send=auto_send,
                gif_requested=gif_requested,
                reference_image_paths=staged_ref_paths,
                wakeup_meta=wakeup_meta,
                nai_clean_context=nai_clean_context,
                requested_reference_mode=requested_reference_mode,
                outfit_reference_count=outfit_reference_count,
                outfit_reference_strength=outfit_reference_strength,
                reference_fingerprints=reference_fingerprints,
                terminal_callback=self._handle_generation_task_terminal,
            )
        except BaseException:
            try:
                self._cleanup_task_reference_files(task_id)
            finally:
                self.usage_manager.rollback_task(task_id)
            raise
        # Start the cooldown window only after the task is actually accepted.
        self.usage_manager.record_request_timestamp(
            unified_msg_origin,
            is_admin=is_usage_limit_admin,
        )
        if source == "LLM工具" and auto_send:
            try:
                self.llm_result_handler.attach_task_wakeup(
                    record, source_event=source_event
                )
            except Exception:
                logger.error(f"{LOG} 注册生图结果唤醒失败", exc_info=True)
        return record

    def _handle_generation_task_terminal(self, record: GenerationTaskRecord) -> None:
        """Handle quota and staged file cleanup when a task reaches terminal state.

        Args:
            record: Terminal generation task record.
        """
        self._cleanup_task_reference_files(record.task_id)
        self.generation_executor.settle_generation_task_quota_once(record.task_id)

    # Command handlers.

    @filter.command("生图任务")
    async def image_task_command(self, event: AstrMessageEvent, task_id: str = ""):
        """Show image generation tasks or one task detail."""
        # Command replies must not fall through to the default LLM request.
        event.stop_event()
        user_id = event.unified_msg_origin
        task_id = (task_id or "").strip()

        if task_id:
            record = self.resolve_task_reference(
                user_id,
                task_id,
                include_finished=True,
            )
            if not record:
                if task_id.isdigit():
                    yield event.plain_result(
                        "❌ 未找到编号对应的进行中任务；已结束任务请使用完整任务ID查看"
                    )
                    return
                yield event.plain_result(f"❌ 任务不存在或已被清理: {task_id}")
                return
            if record.unified_msg_origin != user_id and not self.is_usage_limit_admin(
                event
            ):
                yield event.plain_result("❌ 不能查看其他会话的生图任务")
                return
            yield event.plain_result(self.format_task_detail(record))
            return

        records = self.task_manager.list_generation_tasks(
            unified_msg_origin=user_id,
            include_finished=False,
            limit=10,
        )
        yield event.plain_result(self.format_task_list(records))

    @filter.command("生图取消")
    async def cancel_image_task_command(
        self, event: AstrMessageEvent, task_id: str = ""
    ):
        """Cancel one image generation task."""
        # Command replies must not fall through to the default LLM request.
        event.stop_event()
        task_id = (task_id or "").strip()
        if not task_id:
            active_records = self.task_manager.list_generation_tasks(
                unified_msg_origin=event.unified_msg_origin,
                include_finished=False,
                limit=5,
            )
            if active_records:
                yield event.plain_result(
                    "❌ 请提供要取消的编号或任务ID\n"
                    + self.format_task_list(active_records)
                )
            else:
                yield event.plain_result("📭 当前没有可取消的生图任务")
            return

        record = self.resolve_active_task_reference(event.unified_msg_origin, task_id)
        if not record:
            yield event.plain_result(
                f"❌ 未找到对应的进行中任务，请检查编号或任务ID: {task_id}"
            )
            return

        _, message = self.task_manager.cancel_generation_task(
            record.task_id,
            unified_msg_origin=event.unified_msg_origin,
        )
        logger.debug(
            f"{log_prefix('Task', record.task_id)} 用户请求取消任务: "
            f"用户={mask_sensitive(event.unified_msg_origin)}，结果={safe_log_text(message)}"
        )
        yield event.plain_result(message)

    @filter.command("生图")
    async def generate_image_command(self, event: AstrMessageEvent):
        """Handle the image generation command."""
        # Command replies must not fall through to the default LLM request.
        event.stop_event()
        user_id = event.unified_msg_origin
        is_usage_limit_admin = self.is_usage_limit_admin(event)

        user_input = (event.message_str or "").strip()
        masked_uid = mask_sensitive(user_id)
        logger.debug(
            f"{LOG} 收到生图指令: 用户={masked_uid}，输入长度={len(user_input)}"
        )

        cmd_parts = user_input.split(maxsplit=1)
        if not cmd_parts:
            return

        raw_prompt = cmd_parts[1].strip() if len(cmd_parts) > 1 else ""
        session_generator, session_model_key = self.get_generator_for_session(user_id)
        # 引用消息或转发卡片本身也能作为素材，此时允许不写文字直接生图。
        if not raw_prompt and not has_quoted_text_source(event):
            yield event.plain_result(
                self.format_image_command_help(current_model=session_model_key)
            )
            return

        if not session_generator or not session_generator.adapter:
            logger.debug(f"{LOG} 生图指令失败: 生成器未初始化，用户={masked_uid}")
            yield event.plain_result("❌ 生图生成器未初始化")
            return

        prompt, gif_requested = split_gif_prompt_option(raw_prompt)
        image_count, prompt = self._parse_command_image_count(prompt)
        options = parse_generation_options(prompt)
        if options.error:
            yield event.plain_result(f"❌ {options.error}")
            return
        prompt = options.prompt

        aspect_ratio = self.config_manager.default_aspect_ratio
        resolution = self.config_manager.default_resolution
        (
            prompt,
            aspect_ratio,
            resolution,
            matched_presets,
            matched_personas,
            template_images,
            prompt_clean_context,
        ) = self._parse_command_prompt_templates(prompt, aspect_ratio, resolution)
        if is_explicit_size(options.aspect_ratio):
            aspect_ratio = str(options.aspect_ratio)
        if is_explicit_size(options.resolution):
            resolution = str(options.resolution)
        adapter_type = getattr(
            getattr(session_generator, "adapter_config", None), "type", None
        )
        normalized_resolution, resolution_error = normalize_requested_resolution(
            resolution, adapter_type
        )
        if resolution_error:
            yield event.plain_result(f"❌ {resolution_error}")
            return
        if normalized_resolution is not None:
            resolution = normalized_resolution
        size_sources: dict[str, str] | None = None
        if adapter_type == AdapterType.NOVELAI:
            size_sources = infer_size_sources(
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                default_aspect_ratio=self.config_manager.default_aspect_ratio,
                default_resolution=self.config_manager.default_resolution,
                matched_presets=matched_presets,
                presets=self.config_manager.presets,
                explicit_aspect_ratio=(
                    str(options.aspect_ratio)
                    if is_explicit_size(options.aspect_ratio)
                    else None
                ),
                explicit_resolution=(
                    str(options.resolution)
                    if is_explicit_size(options.resolution)
                    else None
                ),
                explicit_source="user",
            )
        preset_or_persona, preset_label = format_template_summary(
            matched_presets,
            matched_personas,
        )

        if not self.has_required_api_key(user_id):
            logger.debug(f"{LOG} 生图指令失败: 未配置 API Key，用户={masked_uid}")
            yield event.plain_result("❌ 未配置 API Key，无法生成图片")
            return

        # 引用消息与合并转发卡片的文字并入提示词；只解析一层。
        # 放在用户自己写的要求前面，作为素材。解析会调用平台接口，故放在前置校验之后。
        has_source = has_quoted_text_source(event)
        quoted_text = await collect_quoted_text(event) if has_source else ""
        if quoted_text:
            prompt = f"{quoted_text}\n{prompt}".strip() if prompt else quoted_text
            prompt_sources = list((prompt_clean_context or {}).get("sources") or [])
            prompt_sources.insert(
                0, {"source": "quoted_message", "text": quoted_text}
            )
            for source_index, source_item in enumerate(prompt_sources, 1):
                if isinstance(source_item, dict):
                    source_item["order"] = source_index
            prompt_clean_context = dict(prompt_clean_context or {})
            prompt_clean_context["sources"] = prompt_sources

        if not prompt:
            if has_source:
                yield event.plain_result(
                    "❌ 未能从引用或转发的消息中读取到文字，请补充提示词！"
                )
            else:
                yield event.plain_result("❌ 请提供图片生成的提示词或预设名称！")
            return

        check_result = self.usage_manager.check_rate_limit(
            user_id,
            is_admin=is_usage_limit_admin,
            requested_count=image_count,
            sender_id=event.get_sender_id(),
            message_type=event.get_message_type(),
            group_id=event.get_group_id(),
        )
        if isinstance(check_result, str):
            if check_result:
                yield event.plain_result(check_result)
            return

        prompt_allowed, prompt_reason = await self.safety_auditor.audit_prompt(
            prompt, event.unified_msg_origin
        )
        if not prompt_allowed:
            logger.warning(
                f"{LOG} 提示词审核未通过: 用户={masked_uid}, 原因={safe_log_text(prompt_reason, 160)}"
            )
            yield event.plain_result(f"❌ 提示词审核未通过: {prompt_reason}")
            return

        if rejection := self.task_manager.get_generation_queue_rejection():
            _code, message = rejection
            yield event.plain_result(f"❌ 生图任务提交失败: {message}")
            return

        task_id = new_task_id()
        try:
            images_data: list[ImageData] | None = None
            gpt_image = is_gpt_image_adapter(getattr(session_generator, "adapter_config", None), session_model_key)
            gpt_reference_map: list[dict[str, Any]] = []
            if (
                session_generator.adapter.get_capabilities()
                & ImageCapability.IMAGE_TO_IMAGE
            ):
                try:
                    template_images = filter_template_images_for_adapter(
                        template_images,
                        personas=matched_personas,
                        generator=session_generator,
                    )
                    images_data = await collect_command_reference_images(
                        self.image_processor,
                        event,
                        template_images,
                        task_id=task_id,
                        **({"reference_map_out": gpt_reference_map} if gpt_image else {}),
                    )
                except ReferenceImageFetchError as exc:
                    logger.warning(
                        f"{log_prefix('Task', task_id)} {safe_log_text(str(exc), 240)}"
                    )
                    yield event.plain_result(
                        f"❌ 必要参考图获取失败，已停止生图: {exc}"
                    )
                    return
                except Exception as exc:
                    logger.error(
                        f"{log_prefix('Task', task_id)} 参考图准备失败: {safe_log_text(exc, 200)}",
                        exc_info=True,
                    )
                    yield event.plain_result(
                        "❌ 参考图准备失败，已停止生图: "
                        + safe_log_error_body(exc, 160)
                    )
                    return

            reference_image_count = len(images_data or [])
            command_reference_mode = ""
            if adapter_type == AdapterType.NOVELAI and images_data:
                command_reference_mode = "nai_precise"
            prompt_clean_context = add_reference_metadata(
                prompt_clean_context,
                generator=session_generator,
                image_count=len(images_data or []),
                reference_mode=command_reference_mode,
            )

            if gpt_image and gpt_reference_map:
                operation = resolve_gpt_operation(raw_prompt, {}, actual_user_images=user_reference_count(gpt_reference_map))
                prompt, prompt_clean_context = attach_reference_guidance(prompt, prompt_clean_context, gpt_reference_map, operation)
                if operation == "edit" and not is_explicit_size(options.aspect_ratio):
                    base_index = single_user_input_index(gpt_reference_map)
                    if base_index is not None and images_data:
                        aspect_ratio = nearest_gpt_aspect(images_data[base_index-1], SUPPORTED_ASPECT_RATIOS) or aspect_ratio

            self.create_generation_task(
                task_id=task_id,
                source="指令",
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
                presets=matched_presets,
                personas=matched_personas,
                source_event=event,
                gif_requested=gif_requested or options.gif_requested,
                model=session_model_key,
                requested_model=session_model_key,
                server_bound_model=True,
                server_bound_adapter_type=getattr(getattr(session_generator,"adapter_config",None),"type",None),
                nai_clean_context=prompt_clean_context or None,
            )
        except GenerationTaskCreationError as exc:
            yield event.plain_result(f"❌ 生图任务提交失败: {exc.message}")
            return
        except Exception as exc:
            logger.error(
                f"{log_prefix('Task', task_id)} 生图任务提交前处理失败: {safe_log_error_body(exc, 200)}",
                exc_info=True,
            )
            yield event.plain_result(
                f"❌ 生图任务提交失败: {safe_log_error_body(exc, 160)}"
            )
            return

        msg = self.format_start_task_message(
            prompt=prompt,
            reference_image_count=reference_image_count,
            image_count=image_count,
            preset=preset_or_persona,
            preset_label=preset_label,
            presets=matched_presets,
            personas=matched_personas,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            task_id=task_id,
            model=session_model_key,
        )
        if msg:
            yield event.plain_result(msg)

    @filter.on_decorating_result(priority=230000)
    async def drop_internal_task_note(self, event: AstrMessageEvent) -> None:
        """Drop internal image-task notes if they ever become a reply."""
        result = event.get_result()
        if result is None:
            return
        text = result.get_plain_text()
        if "[ImageGenerationTask]" in text and "do not send them again" in text:
            logger.info(f"{LOG} 已拦截内部生图任务摘要，不发送给用户")
            event.clear_result()

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("提示词清洗")
    async def cleaner_toggle_command(self, event: AstrMessageEvent):
        """Toggle the prompt cleaner for future image requests."""
        event.stop_event()
        # 两种清洗器按当前会话生效的模型二选一：NovelAI 用 nai_prompt_cleaner，
        # 其他模型用原有 prompt_cleaner。两个开关都只存在于 settings.json，
        # 不能写 _config（原生面板配置里没有这些 key）。
        origin = str(getattr(event, "unified_msg_origin", "") or "")
        effective_model = ""
        try:
            _, effective_model, _ = self.get_generation_models(origin)
        except Exception:
            effective_model = ""
        adapter_config = None
        if effective_model:
            try:
                adapter_config = self.config_manager.resolve_adapter_config(
                    effective_model
                )
            except Exception:
                adapter_config = None
        is_nai = getattr(adapter_config, "type", None) == AdapterType.NOVELAI
        section = "nai_prompt_cleaner" if is_nai else "prompt_cleaner"
        cfg = dict(self.config_manager._page_settings.get(section) or {})
        enabled = not bool(cfg.get("enabled", True))
        cfg["enabled"] = enabled
        self.config_manager._page_settings[section] = cfg
        self.config_manager._save_page_settings()
        label = "NovelAI 提示词清洗" if is_nai else "提示词清洗"
        yield event.plain_result(
            f"✅ {label}已开启" if enabled else f"✅ {label}已关闭"
        )

    @filter.command("生图模型")
    async def model_command(self, event: AstrMessageEvent):
        """View or switch the image generation model for current session or globally."""
        # Command replies must not fall through to the default LLM request.
        event.stop_event()
        origin = event.unified_msg_origin
        models, effective_model, global_model = self.get_generation_models(origin)
        if not self.config_manager.adapter_config and not models:
            yield event.plain_result("❌ 适配器未初始化")
            return

        session_override = self.session_model_store.get(origin)
        is_override_valid = bool(session_override and session_override in models)

        message_str = (event.message_str or "").strip()
        cmd_parts = message_str.split(maxsplit=1)
        arg_text = cmd_parts[1].strip() if len(cmd_parts) > 1 else ""
        tokens = arg_text.split() if arg_text else []

        if not tokens:
            if not models:
                yield event.plain_result(
                    f"📋 当前没有配置可用模型\n\n当前使用: {effective_model or '未配置'}"
                )
                return

            lines = ["📋 可用模型列表:"]
            for idx, model in enumerate(models, 1):
                markers: list[str] = []
                if model == effective_model:
                    markers.append("当前")
                if model == global_model:
                    markers.append("全局默认")
                suffix = f" [{' / '.join(markers)}]" if markers else ""
                lines.append(f"{idx}. {model}{suffix}")

            if is_override_valid:
                lines.append(f"\n当前会话: {effective_model}（独立配置）")
                lines.append(f"全局默认: {global_model}")
            elif session_override:
                lines.append(
                    f"\n当前会话: {effective_model}（原绑定 {session_override} 已失效，已回退全局默认）"
                )
            else:
                lines.append(f"\n当前会话: {effective_model}（跟随全局默认）")
            lines.extend(
                [
                    "",
                    "用法:",
                    "/生图模型 <序号> - 为当前会话切换模型",
                    "/生图模型 重置 - 当前会话恢复跟随全局默认",
                    "/生图模型 全局 <序号> - 切换全局默认模型（仅管理员）",
                ]
            )
            yield event.plain_result("\n".join(lines))
            return

        first = tokens[0].lower()
        if first in {"重置", "默认", "恢复", "reset", "default"}:
            removed = self.reset_session_model(origin)
            if removed:
                yield event.plain_result(
                    f"✅ 当前会话已恢复跟随全局默认模型: {global_model}"
                )
            else:
                yield event.plain_result(
                    f"ℹ️ 当前会话本来就跟随全局默认模型: {global_model}"
                )
            return

        if first in {"全局", "global"}:
            if not self.is_usage_limit_admin(event):
                yield event.plain_result("❌ 仅管理员可切换全局默认模型")
                return
            if len(tokens) < 2:
                yield event.plain_result("❌ 用法: /生图模型 全局 <序号>")
                return
            try:
                index = int(tokens[1]) - 1
            except ValueError:
                yield event.plain_result("❌ 请输入有效的数字序号")
                return
            if not (0 <= index < len(models)):
                yield event.plain_result("❌ 无效的序号")
                return
            raw_model = models[index]
            await self.switch_generation_model(raw_model)
            yield event.plain_result(f"✅ 全局默认模型已切换: {raw_model}")
            return

        try:
            index = int(tokens[0]) - 1
        except ValueError:
            yield event.plain_result(
                "❌ 无效参数\n用法:\n"
                "/生图模型 <序号> - 切换当前会话模型\n"
                "/生图模型 重置 - 恢复跟随全局默认\n"
                "/生图模型 全局 <序号> - 切换全局默认（管理员）"
            )
            return

        if not (0 <= index < len(models)):
            yield event.plain_result("❌ 无效的序号")
            return

        raw_model = models[index]
        self.set_session_model(origin, raw_model)
        yield event.plain_result(
            f"✅ 当前会话模型已切换: {raw_model}\n"
            f"（仅本会话生效；发送 /生图模型 重置 可恢复跟随全局默认）"
        )

    async def _set_generation_option(
        self, key: str, value: str, allowed: set[str]
    ) -> str:
        """Set one provider-level generation option and reload the adapter."""
        # api_providers 归 settings.json 管（PAGE_CONFIG_KEYS）；_config 里那份是
        # v2.0.0 迁移前的遗留副本，改了不生效。上游 manager 也是读 _page_settings。
        provider_name = (
            self.config_manager.adapter_config.name
            if self.config_manager.adapter_config
            else ""
        )
        providers = self.config_manager._page_settings.get("api_providers") or []
        target = next((p for p in providers if p.get("name") == provider_name), None)
        if target is None:
            return "❌ 适配器未初始化"

        label = {"quality": "生图质量", "complexity": "生图复杂度"}.get(key, key)
        allowed_text = "/".join(sorted(allowed))

        # 三态语义（provider 键 → 实际生效值）：
        #   键不存在     = 继承 generation 段的默认值
        #   键 == ""     = 显式不传，模型用服务端默认
        #   键 == 具体值 = 显式设置
        # 查询必须展示"实际会发什么"，否则 provider 没写 quality 时显示
        # "未设置"、实际却发出 generation 默认值，会误导用户。
        gen_cfg = self.config_manager._get_config_section("generation") or {}
        inherited = str(gen_cfg.get(key) or "").strip()

        def _describe() -> str:
            if key not in target:
                if inherited:
                    return f"继承默认值 {inherited}（generation.{key}）"
                return "未设置，不传给模型"
            raw_value = str(target.get(key) or "").strip()
            if not raw_value:
                return "已清空，不传给模型（模型用服务端默认）"
            return f"显式设置 {raw_value}"

        if not value:
            return (
                f"{label}: {_describe()}\n"
                f"可用: {allowed_text}\n"
                f"设置: /{label} <值>    清空: /{label} 清空    恢复继承: /{label} 默认"
            )

        raw = value.strip().lower()
        if raw in {"清空", "none"}:
            # 保留键、置空串 = 显式不传
            target[key] = ""
        elif raw in {"默认", "reset"}:
            # 删键 = 恢复继承 generation 段默认值（与"清空"区分开）
            target.pop(key, None)
        elif raw in allowed:
            target[key] = raw
        else:
            return f"❌ 不支持的值: {value}\n可用: {allowed_text}、清空、默认"

        self.config_manager._save_page_settings()
        # 用上游的热应用入口：它会 reload 配置、detach 在途 adapter 再重建 generator，
        # 直接 update_adapter 会关闭正在跑的请求。
        try:
            await self.apply_config_update()
        except Exception as exc:
            logger.error(f"{LOG} {label} 已写入配置但热应用失败: {exc}")
            return (
                f"⚠️ {label} 已保存为 {_describe()}，但热应用失败：{exc}\n"
                "当前运行中的适配器仍是旧值，请重启插件或稍后重试。"
            )

        # 提示实际生效值：降级/跳过逻辑在 adapter 里，这里给出可预期结果。
        note = ""
        adapter = self.config_manager.adapter_config
        model_name = str(getattr(adapter, "model", "") or "").lower() if adapter else ""
        effective = str(target.get(key) or inherited or "").strip()
        if key == "quality" and effective in {"xhigh", "max"} and model_name.startswith("gpt-image-2"):
            if not (model_name.startswith("gpt-image-2.5") or model_name.startswith("gpt-image-2.6")):
                note = "（该模型不支持此档，实际会降级为 high）"
        if key == "complexity" and effective and not ("2.5" in model_name or "2.6" in model_name):
            note = "（该模型不支持 complexity，实际不会发送）"
        if effective and "-all" in model_name:
            note = "（-all 渠道不发送该参数）"
        return f"✅ {label}: {_describe()}{note}"

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("生图质量")
    async def quality_command(self, event: AstrMessageEvent, value: str = ""):
        """View or switch the provider quality option."""
        event.stop_event()
        yield event.plain_result(
            await self._set_generation_option(
                "quality", value, {"auto", "low", "medium", "high", "xhigh", "max"}
            )
        )

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("生图复杂度")
    async def complexity_command(self, event: AstrMessageEvent, value: str = ""):
        """View or switch the provider complexity option."""
        event.stop_event()
        yield event.plain_result(
            await self._set_generation_option(
                "complexity", value, {"low", "medium", "high"}
            )
        )

    @filter.command("预设")
    async def preset_command(self, event: AstrMessageEvent):
        """Manage image generation presets."""
        # Command replies must not fall through to the default LLM request.
        event.stop_event()
        user_id = event.unified_msg_origin
        masked_uid = mask_sensitive(user_id)
        message_str = (event.message_str or "").strip()
        logger.debug(
            f"{LOG} 收到预设指令: 用户={masked_uid}，输入={safe_log_text(message_str)}"
        )

        parts = message_str.split(maxsplit=1)
        cmd_text = parts[1].strip() if len(parts) > 1 else ""

        if not cmd_text:
            if not self.config_manager.presets and not self.config_manager.personas:
                yield event.plain_result("📋 当前没有预设或人设")
                return
            preset_list = []
            if self.config_manager.presets:
                preset_list.append("📋 预设列表:")
            for idx, (name, preset) in enumerate(
                self.config_manager.presets.items(), 1
            ):
                display = (
                    preset.prompt[:20] + "..."
                    if len(preset.prompt) > 20
                    else preset.prompt
                )
                image_mark = "有参考图" if preset.image else "无参考图"
                preset_list.append(f"{idx}. {name}: {display} [{image_mark}]")

            if self.config_manager.personas:
                if preset_list:
                    preset_list.append("")
                preset_list.append("👤 人设列表:")
                for idx, (name, persona) in enumerate(
                    self.config_manager.personas.items(), 1
                ):
                    display = (
                        persona.prompt[:20] + "..."
                        if len(persona.prompt) > 20
                        else persona.prompt
                    )
                    image_mark = "有参考图" if persona.image else "无参考图"
                    preset_list.append(f"{idx}. {name}: {display} [{image_mark}]")
            yield event.plain_result("\n".join(preset_list))
            return

        if cmd_text.startswith("添加 "):
            preset_text = cmd_text[3:].strip()
            delimiter_positions = [
                (index, delimiter)
                for index, delimiter in (
                    (preset_text.find(":"), ":"),
                    (preset_text.find("："), "："),
                )
                if index >= 0
            ]
            if delimiter_positions:
                split_index, _ = min(delimiter_positions, key=lambda item: item[0])
                name = preset_text[:split_index].strip()
                prompt = preset_text[split_index + 1 :].strip()
                if not name or not prompt:
                    yield event.plain_result("❌ 格式错误: /预设 添加 名称:内容")
                    return
                self.config_manager.save_preset_template(name=name, prompt=prompt)
                yield event.plain_result(f"✅ 预设已添加: {name}")
            else:
                yield event.plain_result("❌ 格式错误: /预设 添加 名称:内容")
        elif cmd_text.startswith("删除 "):
            name = cmd_text[3:].strip()
            if not name:
                yield event.plain_result("❌ 格式错误: /预设 删除 名称")
            elif self.config_manager.delete_preset(name):
                yield event.plain_result(f"✅ 预设已删除: {name}")
            else:
                yield event.plain_result(f"❌ 预设不存在: {name}")
        else:
            yield event.plain_result(
                "❌ 未知操作\n用法:\n"
                "/预设 - 查看预设与人设\n"
                "/预设 添加 名称:内容\n"
                "/预设 删除 名称"
            )
