"""Full offline plugin path: real AstrBot schema/tool, planner, queue, cleaner,
adapter, usage and durable task files. Only network/event delivery are faked.
"""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from astrbot.core.platform import MessageType
from astrbot.core.agent.tool import ToolSet
from astrbot.core.provider.entities import ProviderRequest

from astrbot_plugin_image_generation.main import ImageGenerationPlugin
from astrbot_plugin_image_generation.core.adapters.generator import ImageGenerator
from astrbot_plugin_image_generation.core.config.models import UsageSettings
from astrbot_plugin_image_generation.core.generation.executor import GenerationExecutor
from astrbot_plugin_image_generation.core.generation.image_processor import ImageProcessor
from astrbot_plugin_image_generation.core.llm.tools import ImageGenerationTool
from astrbot_plugin_image_generation.core.shared.types import AdapterConfig, AdapterType, ImageData
from astrbot_plugin_image_generation.core.tasks.manager import TaskManager
from astrbot_plugin_image_generation.core.tasks.models import GenerationTaskStatus
from astrbot_plugin_image_generation.core.tasks.store import GenerationTaskStore
from astrbot_plugin_image_generation.core.tasks.usage import UsageManager
from test_nai_audit_regressions import _png

MODEL = "novelai/nai-diffusion-5-full"


class HTTPFixtures:
    """Emulate wire responses without opening sockets or spending credits."""
    def __init__(self, *, source="inferred", invalid=False, conflict=False,
                 always_conflict=False, invalid_optional=False, planner_error=False, image_error=False, categories=None, simplified=False, design_brief=None, framing=None):
        self.source = source
        self.invalid = invalid
        self.conflict = conflict
        self.always_conflict = always_conflict
        self.invalid_optional = invalid_optional
        self.planner_error = planner_error
        self.image_error = image_error
        self.categories = categories or ["M", "E"]
        self.simplified = simplified
        self.design_brief = design_brief
        self.framing = framing
        self.planner_calls = []
        self.cleaner_calls = []
        self.image_calls = []
        self.png = _png((320, 240))

    class Response:
        def __init__(self, body=None, png=None, status=200):
            self.body = body
            self.png = png
            self.status = status
            self.content = self
        async def json(self, **kwargs):
            return self.body
        async def text(self):
            return json.dumps(self.body, ensure_ascii=False)
        async def read(self):
            return self.png or b""
        async def iter_chunked(self, size):
            yield self.png
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False

    def text_session(self, **kwargs):
        outer = self
        class Session:
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            def post(self, url, *, headers, json):
                payload = __import__("json").loads(json["messages"][1]["content"])
                if "scene" in payload:
                    outer.planner_calls.append((copy.deepcopy(json), payload))
                    if outer.planner_error:
                        return outer.Response({"error": "fixture"}, status=503)
                    facets = {} if outer.simplified else {"eyes": ["natural"], "face": ["soft"]}
                    result = {"preset": None, "aspect_ratio": "16:9", "style": None,
                              "artist_categories": outer.categories, "artist_primary_category": outer.categories[0] if len(outer.categories)>1 else None,
                              "artist_character_style": facets,
                              "artist_character_style_source": outer.source, "artist_count": None}
                    if outer.design_brief:
                        result["visual_brief"] = outer.design_brief
                    if outer.framing:
                        result["framing"] = outer.framing
                    result["recipe_id"] = "P004" if not outer.invalid_optional else "NOT_A_RECIPE"
                else:
                    outer.cleaner_calls.append((copy.deepcopy(json), payload))
                    assert payload["recipe"]["recipe_id"].startswith("P")
                    chosen = ""
                    explicit = []
                    style_vocab = {
                        "A": "cel shading, flat color", "B": "fresh anime illustration",
                        "C": "delicate lineart", "D": "soft gradients",
                        "E": "game cg", "F": "digital painting", "G": "watercolor (medium)",
                        "H": "cinematic lighting", "I": "fantasy illustration",
                        "J": "graphic design, flat color", "K": "monochrome, screentone",
                        "L": "soft 2.5D anime illustration", "M": "3d render",
                        "N": "character illustration", "O": "environmental concept art",
                    }
                    subject = ("garden landscape, distant mountains" if outer.categories == ["O"] else
                               "chibi adult character, dot eyes, simple silhouette" if outer.simplified else
                               "adult woman, closed eyes, sitting, natural posture")
                    parts = [*(f"1.2::{t}::" if t == "artist:synthetic guarded artist" else t for t in explicit),
                             chosen, style_vocab[outer.categories[0]], "anime illustration", subject]
                    result = {"positive": ", ".join(p for p in parts if p), "negative": "lowres, bad anatomy", "warnings": []}
                    if outer.invalid:
                        result["positive"] += ", 1.2::unclosed"
                    if outer.always_conflict or (outer.conflict and len(outer.cleaner_calls) == 1):
                        result["negative"] += ", 3d (medium)"
                envelope = {"choices": [{"finish_reason": "stop", "message": {"content": __import__("json").dumps(result)}}],
                            "usage": {"prompt_tokens": 40, "completion_tokens": 25, "total_tokens": 65}}
                return outer.Response(envelope)
        return Session()

    def image_session(self, manager):
        outer = self
        class Session:
            def post(self, url, **kwargs):
                # Persisted pre-paid guard must be present at the exact HTTP boundary.
                rows = manager.list_generation_tasks(limit=20)
                assert len(rows) == 1 and rows[0].nai_generation_attempted
                outer.image_calls.append((url, copy.deepcopy(kwargs.get("json")), rows[0].nai_clean_status))
                return outer.Response({"error": "fixture"}, png=outer.png, status=503 if outer.image_error else 200)
        return Session()


class FullChainTests(unittest.IsolatedAsyncioTestCase):
    async def run_chain(self, *, use_context=False, outfit=False, explicit=False, disabled=False,
                        conflict=False, always_conflict=False, invalid=False, invalid_optional=False,
                        planner_error=False, image_error=False, subject="other", extra=None, user_message=None, categories=None, simplified=False, raw_prompt=None, design_brief=None, framing=None):
        with tempfile.TemporaryDirectory(prefix="nai-full-chain-") as temp:
            root = Path(temp)
            usage_settings = UsageSettings(rate_limit_seconds=0, enable_user_daily_limit=True,
                                           user_daily_limit_count=100)
            config = NS(presets={}, personas={}, default_aspect_ratio="3:4",
                        default_resolution="不指定", default_image_count=1, max_image_count=4,
                        max_concurrent_tasks=1, resume_tasks_on_reload=True, match_templates_in_prompt_body=False, usage_settings=usage_settings,
                        _get_config_section=lambda section: (
                            {"enabled": not disabled, "api_key": "TEST_ONLY_NOT_REAL",
                             "base_url": "https://text.invalid/v1", "model": "deepseek-flash"} if section == "nai_prompt_cleaner" else {}
                        ))
            adapter_config = AdapterConfig(
                type=AdapterType.NOVELAI, name="novelai", base_url="https://nai.invalid/ai/generate-image",
                api_keys=["TEST_ONLY_NOT_REAL"], model="nai-diffusion-5-full",
                available_models=["nai-diffusion-5-full"],
                capability_options={"text_to_image": True, "image_to_image": True, "resolution": True},
                extra={"img2img_strength": 0.55, "quality_preset": "standard", "negative_prompt": "lowres, 3d render"},
            )
            history_path = root / "history.json"
            manager = TaskManager(persistence_file=history_path)
            generator = ImageGenerator(adapter_config)
            fixture = HTTPFixtures(source="explicit" if explicit else "inferred", invalid=invalid,
                                   conflict=conflict, always_conflict=always_conflict,
                                   invalid_optional=invalid_optional, planner_error=planner_error, image_error=image_error,
                                   categories=categories, simplified=simplified, design_brief=design_brief, framing=framing)
            generator.adapter._get_session = lambda: fixture.image_session(manager)
            processor = ImageProcessor(str(root / "images"), 10)
            # Platform attachment retrieval is mocked, but staging, reference conversion
            # and adapter payload assembly remain real.
            processor.collect_event_image_urls = lambda event: []
            processor.fetch_message_images_from_event = AsyncMock(
                return_value=[ImageData(data=_png((300, 300)), mime_type="image/png")] if use_context or outfit else []
            )
            usage = UsageManager(str(root), usage_settings)
            auditor = NS(audit_prompt=AsyncMock(return_value=(True, "")),
                         audit_generated_images=AsyncMock(return_value=(True, "")))
            execu = GenerationExecutor(context=NS(), config_manager=config, image_processor=processor,
                                       task_manager=manager, usage_manager=usage, safety_auditor=auditor)
            execu.generator = generator
            plugin = object.__new__(ImageGenerationPlugin)
            plugin.config_manager = config
            plugin.task_manager = manager
            plugin.usage_manager = usage
            plugin.image_processor = processor
            plugin.safety_auditor = auditor
            plugin.generation_executor = execu
            plugin.pending_task_refs_dir = root / "pending"
            plugin.resolve_session_model = lambda _: (MODEL, adapter_config)
            plugin.prepare_generation_model = lambda *args, **kw: (generator, MODEL)
            plugin.get_recent_context_images = lambda _: []
            plugin.llm_result_handler = NS(format_tool_start_result=lambda **kw: kw, attach_task_wakeup=Mock())
            event = NS(unified_msg_origin="fixture:FriendMessage:42",
                       message_str=user_message or "横图，保留角色闭眼和自然姿势，动漫三渲二",
                       get_sender_id=lambda: "42", get_message_type=lambda: MessageType.FRIEND_MESSAGE,
                       get_group_id=lambda: "", get_extra=lambda _: None, is_admin=lambda: False)
            if explicit:
                event.message_str += "，自然眼形柔和脸部"
            req = ProviderRequest(func_tool=ToolSet(tools=[ImageGenerationTool(plugin=plugin)]))
            plugin._apply_nai_artist_tool_contract(event, req)
            tool = req.func_tool.tools[0]
            schema = req.func_tool.openai_schema()[0]["function"]["parameters"]
            self.assertNotIn("artist_categories", schema["properties"])
            self.assertNotIn("model", schema["properties"])
            self.assertIn("一般高清要求不等于指定媒介", schema["properties"]["prompt"]["description"])
            self.assertIn("未指定的美术表现由下游规划器与所选配方完成", schema["properties"]["prompt"]["description"])
            manager.start_generation_workers(1)
            raw = raw_prompt or "3d render, cel shading, 1.2::artist:synthetic guarded artist::, adult woman, 侧卧"
            args = dict(prompt=raw, subject=subject, use_context_images=use_context)
            if outfit:
                args.update(outfit_reference_from_context=True, outfit_reference_strength=1.2)
            args.update(extra or {})
            try:
                with patch("aiohttp.ClientSession", fixture.text_session):
                    start = await tool.call(NS(event=event, messages=[]), **args)
                    self.assertIsInstance(start, dict, start)
                    task_id = start["task_id"]
                    record = await manager.wait_generation_task_done(task_id, timeout_seconds=20)
                    self.assertIsNotNone(record)
                    self.assertTrue(record.quota_settled)
                    self.assertEqual(usage.get_session_today_usage(event.unified_msg_origin)["used"], record.result_count)
                    self.assertEqual(record.model, MODEL)
                    restored = GenerationTaskStore(history_path).load()
                    self.assertEqual(len(restored), 1)
                    self.assertEqual(restored[0].status, record.status)
                    self.assertEqual(restored[0].nai_clean_context, record.nai_clean_context)
                    self.assertEqual(restored[0].cleaned_prompt, record.cleaned_prompt)
                    self.assertEqual(restored[0].nai_generation_attempted, record.nai_generation_attempted)
                    if record.status == GenerationTaskStatus.SUCCEEDED:
                        self.assertEqual(record.result_count, record.requested_count)
                        self.assertTrue(all(Path(p).is_file() for p in record.result_paths))
                        self.assertEqual(len(fixture.image_calls), record.requested_count)
                        self.assertTrue(record.nai_generation_attempted)
                        params = fixture.image_calls[0][1]["parameters"]
                        self.assertEqual(params["steps"], 28)
                        self.assertEqual(params["scale"], 6)
                        self.assertEqual(params["sampler"], "k_euler_ancestral")
                        self.assertEqual(params["noise_schedule"], "karras")
                        self.assertNotIn("1.2::artist:synthetic guarded artist::", record.cleaned_prompt)
                    return record, fixture
            finally:
                await manager.cancel_all()

    async def test_full_normal_omitted_artist_metadata(self):
        r, http = await self.run_chain()
        self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED)
        self.assertEqual(len(http.planner_calls), 1)
        self.assertEqual(len(http.cleaner_calls), 1)
        self.assertEqual(r.nai_clean_context["recipe_id"], "P004")
        self.assertNotIn("artist_plan", r.nai_clean_context)
        self.assertEqual(r.nai_clean_context["recipe_selection_source"],"planned")
        payload = http.cleaner_calls[0][1]
        self.assertIn("configured_negative", {s["source"] for s in payload["sources"]})
        self.assertIn("upstream", {s["source"] for s in payload["sources"]})
        self.assertIn("user_message", {s["source"] for s in payload["sources"]})
        self.assertEqual(http.image_calls[0][1]["input"], r.cleaned_prompt)

    async def test_nai_framing_reaches_cleaner_as_advisory_source(self):
        record,http = await self.run_chain(framing="waist_up")
        self.assertEqual(record.status,GenerationTaskStatus.SUCCEEDED,record.error)
        self.assertEqual([x["text"] for x in record.nai_clean_context["sources"] if x["source"]=="composition_plan"],["waist_up"])
        self.assertEqual([x["text"] for x in http.cleaner_calls[0][1]["sources"] if x["source"]=="composition_plan"],["waist_up"])

    async def test_visual_brief_reaches_cleaner_as_optional_source(self):
        text = "角色剪影与窗口的几何色块形成对比"
        record, http = await self.run_chain(design_brief=text)
        self.assertEqual(record.status,GenerationTaskStatus.SUCCEEDED,record.error)
        sources=record.nai_clean_context["sources"]
        self.assertEqual([x["text"] for x in sources if x["source"]=="art_direction"],[text])
        self.assertEqual([x["text"] for x in http.cleaner_calls[0][1]["sources"] if x["source"]=="art_direction"],[text])

    async def test_explicit_action_remains_separate_from_design_brief(self):
        user = "成年女性左手举白杯、右手插兜，侧身看镜头，半身，动作不变"
        optional = "冷色外套与暖色背景形成视觉对比，耳饰点亮面部"
        record, http = await self.run_chain(user_message=user, raw_prompt="成年女性半身", design_brief=optional, framing="waist_up")
        self.assertEqual(record.status, GenerationTaskStatus.SUCCEEDED, record.error)
        payload = http.cleaner_calls[0][1]
        self.assertEqual([x["text"] for x in payload["sources"] if x["source"] == "user_message"], [user])
        self.assertEqual([x["text"] for x in payload["sources"] if x["source"] == "art_direction"], [optional])
        self.assertEqual([x["text"] for x in payload["sources"] if x["source"] == "composition_plan"], ["waist_up"])

    async def test_identity_reference_overrides_only_inferred(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                r, http = await self.run_chain(use_context=True, explicit=explicit)
                self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
                self.assertEqual(r.nai_clean_context["recipe_id"], "P004")
                self.assertNotIn("artist_plan", r.nai_clean_context)
                payload = http.image_calls[0][1]["parameters"]
                self.assertEqual(len(payload["director_reference_secondary_strength_values"]), 1)

    async def test_outfit_only_keeps_preference(self):
        r, http = await self.run_chain(outfit=True)
        self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
        self.assertEqual(r.nai_clean_context["recipe_id"], "P004")
        self.assertEqual(r.nai_clean_context["references"][0]["type"], "outfit")

    async def test_clear_conflict_retries_only_text_and_then_paid_once(self):
        r, http = await self.run_chain(conflict=True)
        self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
        self.assertEqual(len(http.cleaner_calls), 2)
        self.assertEqual(http.cleaner_calls[0][1]["recipe"], http.cleaner_calls[1][1]["recipe"])
        self.assertEqual(len(http.image_calls), 1)

    async def test_invalid_or_repeated_conflict_never_posts_image(self):
        for mode in ("invalid", "always_conflict"):
            with self.subTest(mode=mode):
                r, http = await self.run_chain(**{mode: True})
                self.assertEqual(r.status, GenerationTaskStatus.FAILED)
                self.assertEqual(len(http.cleaner_calls), 2)
                self.assertEqual(len(http.image_calls), 0)
                self.assertFalse(r.nai_generation_attempted)

    async def test_disabled_raw_pass_through(self):
        r, http = await self.run_chain(disabled=True)
        self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
        self.assertEqual(len(http.planner_calls), 0)
        self.assertEqual(len(http.cleaner_calls), 0)
        self.assertEqual(r.nai_clean_status, "disabled")
        from astrbot_plugin_image_generation.core.shared.nai_recipe_catalog import recipe_for,stabilize_numeric_suffix_weights,guard_empirical_recipe_weights
        rid=r.nai_clean_context["recipe_id"]
        expected=stabilize_numeric_suffix_weights(recipe_for(rid)["positive"])
        self.assertIn(expected, http.image_calls[0][1]["input"])
        self.assertNotIn("artist:synthetic guarded artist", http.image_calls[0][1]["input"])
        self.assertNotIn("躺姿约束", http.image_calls[0][1]["input"])

    async def test_optional_metadata_does_not_cause_full_library_fallback(self):
        r, http = await self.run_chain(invalid_optional=True)
        self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
        self.assertEqual(len(http.planner_calls), 1)
        self.assertEqual(r.nai_clean_context["recipe_selection_source"], "fallback")
        self.assertTrue(r.nai_clean_context["recipe_id"].startswith("P"))

    async def test_planner_error_and_paid_error_no_extra_paid_requests(self):
        r, http = await self.run_chain(planner_error=True)
        self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
        self.assertEqual(r.nai_clean_context["recipe_selection_source"],"fallback")
        self.assertTrue(r.nai_clean_context["recipe_id"].startswith("P"))
        self.assertEqual(len(http.image_calls), 1)
        r, http = await self.run_chain(image_error=True)
        self.assertEqual(r.status, GenerationTaskStatus.FAILED)
        self.assertEqual(len(http.image_calls), 1)
        self.assertTrue(r.nai_generation_attempted)

    async def test_string_false_is_not_reference_intent(self):
        r, http = await self.run_chain(extra={"use_context_images": "false"})
        self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
        self.assertFalse(http.planner_calls[0][1]["has_reference"])
        self.assertFalse(http.planner_calls[0][1]["existing"]["use_context_images"])
        self.assertEqual(r.reference_image_count, 0)

    async def test_no_person_cannot_keep_legacy_face_preferences(self):
        r, http = await self.run_chain(subject=" NONE ", extra={
            "artist_character_style": {"eyes": ["round"]},
            "artist_character_style_source": "explicit",
        })
        self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
        self.assertEqual(http.planner_calls[0][1]["subject"], "none")
        self.assertNotIn("artist_plan", r.nai_clean_context)

    async def test_plan_failure_does_not_inject_rejected_legacy_style(self):
        r, http = await self.run_chain(planner_error=True,
            extra={"style": "水光质感"},
            user_message="横图，三渲二，不想要水光质感")
        self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
        self.assertNotIn("style_preset", r.nai_clean_context)
        self.assertNotIn("style_preset", http.cleaner_calls[0][1])

    async def test_two_identical_provider_images_have_distinct_delivery_paths(self):
        with patch("astrbot_plugin_image_generation.core.generation.image_processor.time", NS(time=lambda: 1234)):
            r, http = await self.run_chain(extra={"image_count": 2})
        self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
        self.assertEqual(len(http.planner_calls), 1)
        self.assertEqual(len(http.cleaner_calls), 1)
        self.assertEqual(r.result_count, 2)
        self.assertEqual(len(set(r.result_paths)), 2)

    async def test_all_art_categories_stay_independent_of_character_facets(self):
        for code in "ABCDEFGHIJKLMNO":
            with self.subTest(code=code):
                simplified = code in "AJK"
                r, http = await self.run_chain(categories=[code], simplified=simplified,
                    subject="none" if code == "O" else "other",
                    user_message="无人物的山谷" if code == "O" else
                                 "极简点眼成年人表情包" if simplified else "普通角色插画",
                    raw_prompt="anime landscape" if code == "O" else "anime character")
                self.assertEqual(r.status, GenerationTaskStatus.SUCCEEDED, r.error)
                self.assertTrue(r.nai_clean_context["recipe_id"].startswith("P"))
                self.assertNotIn("artist_plan", r.nai_clean_context)
                self.assertEqual(len(http.image_calls), 1)
