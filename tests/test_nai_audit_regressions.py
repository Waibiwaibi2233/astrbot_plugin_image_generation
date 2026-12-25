from __future__ import annotations

import asyncio
import copy
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image

from astrbot_plugin_image_generation.adapter.novelai_adapter import (
    NAI_V5_MAX_REFERENCES,
    NAI_V5_REFERENCE_BUCKETS,
    NovelAIAdapter,
)
from astrbot_plugin_image_generation.core.config.manager import ConfigManager
from astrbot_plugin_image_generation.core.generation.executor import (
    GenerationExecutor,
)
from astrbot_plugin_image_generation.core.generation.nai_prompt_cleaner import (
    NAIPromptCleaner,
    NAIPromptCleanResult,
)
from astrbot_plugin_image_generation.core.generation.nai_task_state import (
    build_reference_fingerprints,
    validate_and_rebuild_resume_context,
)
from astrbot_plugin_image_generation.core.generation.reference_collector import (
    ReferenceImageFetchError,
    collect_tool_reference_images,
    download_reference_images,
    merge_reference_images_by_priority,
)
from astrbot_plugin_image_generation.core.shared.nai_clean_context import (
    build_reference_metadata,
    build_nai_clean_context,
    collect_locked_tags,
)
from astrbot_plugin_image_generation.core.shared.resolution import (
    detect_explicit_canvas_request,
    infer_size_sources,
    resolve_novelai_canvas,
)
from astrbot_plugin_image_generation.core.shared.nai_v5_tokenizer import (
    NAI_V5_FULL_TOKEN_LIMIT,
    get_nai_v5_token_counter,
)
from astrbot_plugin_image_generation.core.shared.types import (
    AdapterConfig,
    AdapterType,
    GenerationRequest,
    GenerationResult,
    ImageCapability,
    ImageData,
)
from astrbot_plugin_image_generation.core.tasks.models import (
    GenerationTaskRecord,
    GenerationTaskStatus,
)
from astrbot_plugin_image_generation.core.tasks.manager import TaskManager
from astrbot_plugin_image_generation.core.tasks.store import GenerationTaskStore


def _png(size=(300, 200), color=(20, 40, 60)) -> bytes:
    image = Image.new("RGB", size, color)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _api_text(
    *,
    positive: str = "1girl, blue hair, masterpiece",
    negative: str = "lowres, bad anatomy",
    warnings=None,
    finish_reason: str | None = "stop",
    usage: dict | None = None,
    omit_warnings: bool = False,
    content: str | None = None,
) -> str:
    payload = {"positive": positive, "negative": negative}
    if not omit_warnings:
        payload["warnings"] = [] if warnings is None else warnings
    first = {
        "message": {
            "content": content
            if content is not None
            else json.dumps(payload, ensure_ascii=False)
        }
    }
    if finish_reason is not None:
        first["finish_reason"] = finish_reason
    api = {"choices": [first]}
    if usage is not None:
        api["usage"] = usage
    return json.dumps(api, ensure_ascii=False)


def _fake_cleaner_config(**overrides) -> SimpleNamespace:
    cfg = {
        "enabled": True,
        "base_url": "https://cleaner.invalid",
        "model": "deepseek-flash",
        "api_key": "unit-test-key-not-real",
        "reasoning_effort": "high",
        "max_tokens": 32768,
        "response_format": "json_object",
        "timeout": 30,
    }
    cfg.update(overrides)
    return SimpleNamespace(
        _get_config_section=lambda name: cfg if name == "nai_prompt_cleaner" else {}
    )


def _queue_aiohttp(responses: list[dict], calls: list[dict]):
    class _Response:
        def __init__(self, item):
            self.item = item
            self.status = item.get("status", 200)

        async def text(self):
            return self.item.get("text", "")

        async def read(self):
            return self.item.get("data", b"")

    class _Post:
        def __init__(self, item):
            self.item = item

        async def __aenter__(self):
            if isinstance(self.item.get("exc"), BaseException):
                raise self.item["exc"]
            return _Response(self.item)

        async def __aexit__(self, *args):
            return False

    class _Session:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def post(self, url, *, headers=None, json=None):
            calls.append(
                {
                    "url": url,
                    "headers": dict(headers or {}),
                    "body": copy.deepcopy(json),
                }
            )
            return _Post(responses.pop(0))

    return _Session


class _FakeTokenCounter:
    def __init__(self, counts):
        self.counts = list(counts)

    def count(self, text):
        return self.counts.pop(0)


class CleanerStrictTests(unittest.IsolatedAsyncioTestCase):
    async def _clean(self, responses, *, counter=None, **kwargs):
        calls: list[dict] = []
        config = kwargs.pop("config", None) or _fake_cleaner_config()
        cleaner = NAIPromptCleaner(config)
        patches = [
            patch(
                "astrbot_plugin_image_generation.core.generation."
                "nai_prompt_cleaner.aiohttp.ClientSession",
                _queue_aiohttp(list(responses), calls),
            )
        ]
        if counter is not None:
            patches.append(
                patch(
                    "astrbot_plugin_image_generation.core.generation."
                    "nai_prompt_cleaner.get_nai_v5_token_counter",
                    lambda: counter,
                )
            )
        for p in patches:
            p.start()
        try:
            result = await cleaner.clean("raw prompt", **kwargs)
        finally:
            for p in reversed(patches):
                p.stop()
        return result, calls

    async def test_legacy_three_fields_payload_and_metrics(self):
        text = _api_text(
            positive="photorealistic portrait, 3D render",
            negative="bad hands",
            usage={"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33},
        )
        result, calls = await self._clean(
            [{"text": text}], negative="provider negative"
        )
        self.assertIsNotNone(result)
        self.assertFalse(result.error)
        body = calls[0]["body"]
        payload = json.loads(body["messages"][1]["content"])
        self.assertEqual(set(payload), {"positive", "negative", "quality_preset"})
        self.assertEqual(body["reasoning_effort"], "high")
        self.assertEqual(body["max_tokens"], 32768)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.prompt_tokens, 11)
        self.assertEqual(result.completion_tokens, 22)
        self.assertEqual(result.total_tokens, 33)
        self.assertGreater(result.elapsed_seconds, 0)
        self.assertIn("photorealistic", result.positive)  # no sanitizer
        self.assertEqual(result.negative, "bad hands")

    async def test_optional_context_only_when_present_and_no_base64(self):
        text = _api_text(positive="anime portrait", negative="lowres")
        result, calls = await self._clean(
            [{"text": text}],
            style_preset="手绘厚涂",
            locked_tags=["银色短发", "眼镜"],
            references=[
                {
                    "type": "character",
                    "count": 1,
                    "strength": 1.5,
                    "image_base64": "BASE64_SENTINEL_AAA",
                }
            ],
            sources=[
                {
                    "source": "persona",
                    "name": "示例角色",
                    "text": "persona text",
                    "data": "BASE64_SENTINEL_BBB",
                }
            ],
        )
        self.assertFalse(result.error)
        user_text = calls[0]["body"]["messages"][1]["content"]
        payload = json.loads(user_text)
        self.assertEqual(payload["style_preset"], "手绘厚涂")
        self.assertEqual(payload["locked_tags"], ["银色短发", "眼镜"])
        self.assertNotIn("BASE64_SENTINEL", user_text)
        self.assertNotIn("image_base64", payload["references"][0])
        self.assertNotIn("data", payload["sources"][0])
        self.assertEqual(payload["sources"][0]["order"], 1)

        result2, calls2 = await self._clean(
            [{"text": text}],
            style_preset="",
            locked_tags=[],
            references=[],
            sources=[],
        )
        self.assertFalse(result2.error)
        self.assertEqual(
            set(json.loads(calls2[0]["body"]["messages"][1]["content"])),
            {"positive", "negative", "quality_preset"},
        )

    async def test_disabled_cleaner_returns_none_without_http(self):
        calls: list[dict] = []
        cleaner = NAIPromptCleaner(_fake_cleaner_config(enabled=False))
        with patch(
            "astrbot_plugin_image_generation.core.generation."
            "nai_prompt_cleaner.aiohttp.ClientSession",
            _queue_aiohttp([], calls),
        ):
            result = await cleaner.clean("raw", negative="neg")
        self.assertIsNone(result)
        self.assertEqual(calls, [])

    async def test_invalid_outputs_fail_explicitly(self):
        cases = {
            "empty_negative": _api_text(negative="   "),
            "negative_missing": _api_text(content=json.dumps({"positive": "a", "warnings": []})),
            "wrong_warnings": _api_text(warnings="not-a-list"),
            "warnings_none": _api_text(
                content=json.dumps(
                    {"positive": "a", "negative": "b", "warnings": None}
                )
            ),
            "empty_positive": _api_text(positive=" "),
            "truncated": _api_text(finish_reason="length"),
            "finish_reason_missing": _api_text(finish_reason=None),
            "bad_json_content": _api_text(content="```json\n{}\n```"),
            "bad_response_json": "not json at all",
        }
        for name, response_text in cases.items():
            with self.subTest(name=name):
                result, calls = await self._clean([{"text": response_text}])
                self.assertIsNotNone(result)
                self.assertTrue(result.error, name)
                self.assertEqual(len(calls), 1)

    async def test_missing_warnings_key_defaults_to_empty_list(self):
        # Production DeepSeek/Flash occasionally omits this advisory key even
        # though the fixed prompt asks for it.  Valid positive/negative must
        # still proceed instead of failing the whole paid generation.
        result, calls = await self._clean(
            [{"text": _api_text(omit_warnings=True)}]
        )
        self.assertFalse(result.error)
        self.assertEqual(result.warnings, [])
        self.assertEqual(result.positive, "1girl, blue hair, masterpiece")
        self.assertEqual(result.negative, "lowres, bad anatomy")
        self.assertEqual(len(calls), 1)

    async def test_parse_failure_diagnostics_are_safe_and_recorded(self):
        content = json.dumps(
            {
                "positive": "",
                "negative": "SECRET_NEGATIVE_SENTINEL",
                "warnings": ["warn A", "warn B"],
            }
        )
        response = _api_text(
            content=content,
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
        )
        diagnostics = NAIPromptCleaner._response_diagnostics(response)
        self.assertEqual(diagnostics["finish_reason"], "stop")
        self.assertEqual(diagnostics["positive_type"], "str")
        self.assertEqual(diagnostics["positive_len"], 0)
        self.assertIs(diagnostics["positive_empty"], True)
        self.assertEqual(diagnostics["warnings_strings"], 2)
        self.assertEqual(diagnostics["warnings_preview"], ["warn A", "warn B"])
        self.assertNotIn(
            "SECRET_NEGATIVE_SENTINEL", json.dumps(diagnostics)
        )

        result, calls = await self._clean([{"text": response}])
        self.assertTrue(result.error)
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.prompt_tokens, 10)
        self.assertEqual(result.completion_tokens, 20)
        self.assertEqual(result.total_tokens, 30)
        self.assertEqual(len(calls), 1)

    async def test_empty_api_key_fails_without_http(self):
        calls: list[dict] = []
        cleaner = NAIPromptCleaner(_fake_cleaner_config(api_key=""))
        with patch(
            "astrbot_plugin_image_generation.core.generation."
            "nai_prompt_cleaner.aiohttp.ClientSession",
            _queue_aiohttp([], calls),
        ):
            result = await cleaner.clean("raw", negative="neg")
        self.assertTrue(result.error)
        self.assertIn("未配置 API Key", result.error)
        self.assertEqual(calls, [])

    async def test_timeout_fails_without_retry(self):
        result, calls = await self._clean(
            [{"exc": asyncio.TimeoutError()}],
            config=_fake_cleaner_config(timeout=7),
        )
        self.assertTrue(result.error)
        self.assertIn("思考超时", result.error)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["body"]["max_tokens"], 32768)

    async def test_overlong_compression_retry_then_success(self):
        texts = [
            _api_text(positive="overlong first", negative="neg one"),
            _api_text(positive="short final", negative="neg two"),
        ]
        result, calls = await self._clean(
            [{"text": texts[0]}, {"text": texts[1]}],
            counter=_FakeTokenCounter([1600, 20, 100, 20]),
        )
        self.assertFalse(result.error)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(calls), 2)
        self.assertIn("压缩重试要求", calls[1]["body"]["messages"][0]["content"])
        self.assertEqual(calls[1]["body"]["max_tokens"], 32768)
        self.assertIn("压缩", result.warnings[-1])

    async def test_overlong_after_retry_stops_without_truncation(self):
        texts = [
            _api_text(positive="still too long one", negative="neg"),
            _api_text(positive="still too long two", negative="neg"),
        ]
        result, calls = await self._clean(
            [{"text": texts[0]}, {"text": texts[1]}],
            counter=_FakeTokenCounter([1600, 20, 1600, 20]),
        )
        self.assertTrue(result.error)
        self.assertIn("压缩重试后仍超限", result.error)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result.nai_positive_tokens, 1600)
        # failure result carries no truncated positive
        self.assertEqual(result.positive, "")

    def test_real_v5_tokenizer_loads(self):
        counter = get_nai_v5_token_counter()
        self.assertGreater(counter.count("1girl, blue hair"), 0)
        self.assertEqual(NAI_V5_FULL_TOKEN_LIMIT, 1471)

    def test_real_tokenizer_overlong_count(self):
        counter = get_nai_v5_token_counter()
        text = "窗边微笑的蓝发少女，白色短袖和短裤，" * 200
        self.assertGreater(counter.count(text), NAI_V5_FULL_TOKEN_LIMIT)


class AdapterPayloadTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AdapterConfig(
            type=AdapterType.NOVELAI,
            name="novelai",
            base_url="https://nai.invalid/ai/generate-image",
            api_keys=["unit-test-key-not-real"],
            model="nai-diffusion-5-full",
            available_models=["nai-diffusion-5-full"],
            capability_options={
                "text_to_image": True,
                "image_to_image": True,
                "resolution": True,
            },
            max_retry_attempts=3,
            extra={
                "img2img_strength": 0.55,
                "quality_preset": "standard",
                "negative_prompt": "",
            },
        )
        self.adapter = NovelAIAdapter(self.cfg)

    def test_text2img_payload_common(self):
        payload = self.adapter._build_payload(
            GenerationRequest(
                prompt="raw prompt",
                negative_prompt="raw negative",
                resolution="1024×1024",
            )
        )
        self.assertEqual(payload["action"], "generate")
        params = payload["parameters"]
        self.assertIs(params["qualityToggle"], False)
        self.assertEqual(params["negative_prompt"], "raw negative")
        self.assertNotIn("director_reference_images", params)
        self.assertEqual(params["width"], 1024)
        self.assertEqual(params["height"], 1024)

    def test_precise_payload_five_arrays_and_outfit_strength(self):
        images = [
            ImageData(data=_png((300, 200)), mime_type="image/png"),
            ImageData(data=_png((200, 300)), mime_type="image/png"),
        ]
        payload = self.adapter._build_payload(
            GenerationRequest(
                prompt="raw prompt",
                negative_prompt="raw negative",
                images=images,
                reference_mode="nai_precise",
                outfit_reference_count=1,
                outfit_reference_strength=1.2,
                resolution="1024×1024",
            )
        )
        params = payload["parameters"]
        n = len(images)
        for key in (
            "director_reference_images",
            "director_reference_descriptions",
            "director_reference_strength_values",
            "director_reference_secondary_strength_values",
            "director_reference_information_extracted",
        ):
            self.assertEqual(len(params[key]), n, key)
        self.assertEqual(params["director_reference_strength_values"], [1.5, 1.2])
        self.assertEqual(params["director_reference_secondary_strength_values"], [0.0, 0.0])
        self.assertEqual(params["director_reference_information_extracted"], [1.0, 1.0])
        self.assertEqual(
            [
                d["caption"]["base_caption"]
                for d in params["director_reference_descriptions"]
            ],
            ["character", "costume"],
        )
        self.assertIs(params["qualityToggle"], False)
        for encoded in params["director_reference_images"]:
            import base64

            with Image.open(io.BytesIO(base64.b64decode(encoded))) as img:
                self.assertIn(img.size, set(NAI_V5_REFERENCE_BUCKETS))

    def test_character_reference_caption_and_clean_metadata_match_payload(self):
        images = [
            ImageData(data=_png((300, 200)), mime_type="image/png"),
            ImageData(data=_png((200, 300)), mime_type="image/png"),
        ]
        metadata = build_reference_metadata(
            image_count=2,
            reference_mode="nai_precise",
            outfit_reference_count=1,
            outfit_reference_strength=1.2,
        )
        self.assertEqual([item["type"] for item in metadata], ["character", "outfit"])
        self.assertEqual(
            [item["caption"] for item in metadata], ["character", "costume"]
        )
        self.assertEqual([item["strength"] for item in metadata], [1.5, 1.2])
        self.assertEqual(metadata[0]["description"], "纯角色参考，不锁画风及服装")

        payload = self.adapter._build_payload(
            GenerationRequest(
                prompt="p",
                negative_prompt="n",
                images=images,
                reference_mode="nai_precise",
                outfit_reference_count=1,
                outfit_reference_strength=1.2,
                resolution="1024×1024",
            )
        )
        params = payload["parameters"]
        captions = [
            item["caption"]["base_caption"]
            for item in params["director_reference_descriptions"]
        ]
        self.assertEqual(captions, [item["caption"] for item in metadata])
        self.assertEqual(
            params["director_reference_strength_values"],
            [item["strength"] for item in metadata],
        )

        only_character = build_reference_metadata(
            image_count=1, reference_mode="nai_precise"
        )
        self.assertEqual(
            only_character,
            [
                {
                    "type": "character",
                    "count": 1,
                    "strength": 1.5,
                    "caption": "character",
                    "description": "纯角色参考，不锁画风及服装",
                }
            ],
        )
        only_payload = self.adapter._build_payload(
            GenerationRequest(
                prompt="p",
                images=[images[0]],
                reference_mode="nai_precise",
                resolution="1024×1024",
            )
        )
        self.assertEqual(
            only_payload["parameters"]["director_reference_descriptions"][0][
                "caption"
            ]["base_caption"],
            "character",
        )

    def test_precise_rejects_too_many_and_bad_outfit_count(self):
        img = ImageData(data=_png(), mime_type="image/png")
        with self.assertRaises(ValueError) as ctx:
            self.adapter._build_payload(
                GenerationRequest(
                    prompt="p",
                    images=[img] * (NAI_V5_MAX_REFERENCES + 1),
                    reference_mode="nai_precise",
                    resolution="1024×1024",
                )
            )
        self.assertIn("最多支持", str(ctx.exception))
        with self.assertRaises(ValueError):
            self.adapter._build_payload(
                GenerationRequest(
                    prompt="p",
                    images=[img],
                    reference_mode="nai_precise",
                    outfit_reference_count=2,
                    resolution="1024×1024",
                )
            )

    def test_img2img_payload_and_outfit_conflict(self):
        source = ImageData(data=_png((1024, 1536)), mime_type="image/png")
        payload = self.adapter._build_payload(
            GenerationRequest(
                prompt="p",
                negative_prompt="n",
                images=[source],
                reference_mode="nai_img2img",
                resolution="768×512",
            )
        )
        self.assertEqual(payload["action"], "img2img")
        params = payload["parameters"]
        self.assertIs(params["qualityToggle"], False)
        self.assertNotIn("director_reference_images", params)
        import base64

        with Image.open(io.BytesIO(base64.b64decode(params["image"]))) as out:
            self.assertEqual(out.size, (768, 512))
        with self.assertRaises(ValueError):
            self.adapter._build_payload(
                GenerationRequest(
                    prompt="p",
                    images=[source],
                    reference_mode="nai_img2img",
                    outfit_reference_count=1,
                    resolution="768×512",
                )
            )

    def test_nai_retry_is_one_paid_attempt(self):
        calls = []
        original = self.adapter._generate_once

        async def fake_once(request):
            calls.append(1)
            return GenerationResult(images=None, error="API 错误 (504): gateway timeout")

        self.adapter._generate_once = fake_once
        result = asyncio.run(
            self.adapter.generate(
                GenerationRequest(
                    prompt="p",
                    negative_prompt="n",
                    resolution="1024×1024",
                    task_id="retry-test",
                )
            )
        )
        self.assertFalse(result.images)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.cfg.max_retry_attempts, 3)  # direct config value stays explicit
        self.assertFalse(self.adapter._is_retryable_error("timeout"))
        self.adapter._generate_once = original

    def test_provider_parser_nai_never_inherits_global_retry(self):
        parser = object.__new__(ConfigManager)
        base = {
            "__template_key": "novelai",
            "name": "novelai",
            "base_url": "https://nai.invalid/ai/generate-image",
            "api_keys": ["x"],
            "available_models": ["nai-diffusion-5-full"],
            "capability_options": ["文生图"],
        }
        for explicit in (None, 0, 1, 3):
            item = dict(base)
            if explicit is not None:
                item["max_retry_attempts"] = explicit
            cfg = parser._parse_provider_config(item, {"max_retry_attempts": 3})
            self.assertEqual(cfg.max_retry_attempts, 1, explicit)

    def test_actual_generate_http_posts_the_validated_payload(self):
        posted = []
        png = _png((320, 240))

        class Response:
            status = 200

            @property
            def content(self):
                return self

            async def iter_chunked(self, size):
                yield png[:size]
                if len(png) > size:
                    yield png[size:]

        class PostContext:
            async def __aenter__(self):
                return Response()

            async def __aexit__(self, *args):
                return False

        class Session:
            def post(self, url, **kwargs):
                posted.append({"url": url, **kwargs})
                return PostContext()

        self.adapter._get_session = lambda: Session()
        request = GenerationRequest(
            prompt="raw prompt",
            negative_prompt="raw negative",
            images=[ImageData(data=_png((300, 300)), mime_type="image/png")],
            reference_mode="nai_precise",
            resolution="1024×1024",
            task_id="adapter-http-test",
        )
        from astrbot_plugin_image_generation.adapter import (
            novelai_adapter as nai_adapter_module,
        )

        with patch.object(nai_adapter_module.logger, "info") as log_info:
            result = asyncio.run(self.adapter.generate(request))
        self.assertFalse(result.error)
        self.assertEqual(result.images, [png])
        self.assertEqual(len(posted), 1)
        params = posted[0]["json"]["parameters"]
        self.assertEqual(
            len(params["director_reference_secondary_strength_values"]), 1
        )
        self.assertEqual(
            len(params["director_reference_information_extracted"]), 1
        )
        self.assertIs(params["qualityToggle"], False)
        messages = [
            str(call.args[0]) for call in log_info.call_args_list if call.args
        ]
        self.assertTrue(any("character×1" in message for message in messages))
        self.assertFalse(any("character&style" in message for message in messages))


class ReferencePolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_duplicate_outfit_wins_and_order_preserved(self):
        a = ImageData(data=b"A", mime_type="image/png")
        b = ImageData(data=b"B", mime_type="image/png")
        c = ImageData(data=b"C", mime_type="image/png")
        combined, outfit_count = merge_reference_images_by_priority(
            [a, b, a], [b, c], task_id="t"
        )
        self.assertEqual(outfit_count, 2)
        self.assertEqual([x.data for x in combined], [b"A", b"B", b"C"])

    async def test_download_failure_raises(self):
        class Processor:
            async def download_image(self, reference, workspace_dir=None):
                return None

        with self.assertRaises(ReferenceImageFetchError):
            await download_reference_images(
                Processor(),
                ["https://invalid/a.png", "https://invalid/b.png"],
                reference_label="显式",
            )

    async def test_tool_context_partial_download_raises(self):
        class Event:
            unified_msg_origin = "test:private:1"

        class Processor:
            def workspace_dir_for_origin(self, umo):
                return "/tmp"

            def collect_event_image_urls(self, event):
                return ["https://invalid/a.png", "https://invalid/b.png"]

            async def fetch_message_images_from_event(self, event):
                return [ImageData(data=b"A", mime_type="image/png")]

            async def get_avatar(self, user_id):
                return None

        with self.assertRaises(ReferenceImageFetchError):
            await collect_tool_reference_images(
                Processor(),
                Event(),
                capabilities=ImageCapability.IMAGE_TO_IMAGE,
                use_context_images=True,
            )


class TaskStateTests(unittest.TestCase):
    def _record(self, images, **overrides):
        values = dict(
            task_id="t1",
            source="LLM工具",
            unified_msg_origin="test:private:1",
            prompt_summary="p",
            reference_image_count=len(images),
            requested_count=1,
            aspect_ratio="3:4",
            resolution="1024×1024",
            status=GenerationTaskStatus.QUEUED,
            nai_clean_status="pending",
            requested_reference_mode="auto",
            outfit_reference_count=0,
            outfit_reference_strength=1.0,
            reference_fingerprints=build_reference_fingerprints(images),
            reference_state_version=2,
            nai_clean_context={
                "style_preset": "手绘厚涂",
                "locked_tags": ["银色短发"],
                "sources": [{"source": "user", "text": "raw", "order": 1}],
            },
        )
        values.update(overrides)
        return GenerationTaskRecord(**values)

    def test_store_roundtrip_persisted_fields(self):
        record = self._record(
            [ImageData(data=b"A", mime_type="image/png")],
            outfit_reference_count=1,
            outfit_reference_strength=1.2,
            nai_clean_status="cleaned",
            cleaned_prompt="clean pos",
            cleaned_negative_prompt="clean neg",
            nai_cleaner_meta={"finish_reason": "stop", "prompt_tokens": 10},
        )
        store = GenerationTaskStore(None)
        restored = store.record_from_dict(store.record_to_dict(record))
        self.assertIsNotNone(restored)
        for name in (
            "requested_reference_mode",
            "outfit_reference_count",
            "outfit_reference_strength",
            "reference_fingerprints",
            "reference_state_version",
            "nai_clean_status",
            "cleaned_prompt",
            "cleaned_negative_prompt",
            "nai_cleaner_meta",
            "nai_generation_attempted",
        ):
            self.assertEqual(getattr(restored, name), getattr(record, name), name)

    def test_resume_validates_and_rebuilds_references(self):
        images = [
            ImageData(data=b"A", mime_type="image/png"),
            ImageData(data=b"B", mime_type="image/png"),
        ]
        record = self._record(
            images,
            requested_reference_mode="auto",
            outfit_reference_count=1,
            outfit_reference_strength=1.2,
        )
        generator = SimpleNamespace(
            adapter_config=SimpleNamespace(extra={"img2img_strength": 0.55})
        )
        ctx, error = validate_and_rebuild_resume_context(
            record=record, images=images, generator=generator
        )
        self.assertIsNone(error)
        self.assertEqual(
            ctx["references"],
            [
                {
                    "type": "character",
                    "count": 1,
                    "strength": 1.5,
                    "caption": "character",
                    "description": "纯角色参考，不锁画风及服装",
                },
                {
                    "type": "outfit",
                    "count": 1,
                    "strength": 1.2,
                    "caption": "costume",
                    "description": "Outfit Reference；仅作服装参考",
                },
            ],
        )

    def test_resume_rejects_old_missing_state_and_bad_images(self):
        images = [ImageData(data=b"A", mime_type="image/png")]
        generator = SimpleNamespace(
            adapter_config=SimpleNamespace(extra={"img2img_strength": 0.55})
        )
        old = self._record(images, reference_state_version=0)
        _, error = validate_and_rebuild_resume_context(
            record=old, images=images, generator=generator
        )
        self.assertIn("旧任务记录", error)
        record = self._record(images)
        _, error = validate_and_rebuild_resume_context(
            record=record,
            images=[ImageData(data=b"CHANGED", mime_type="image/png")],
            generator=generator,
        )
        self.assertIn("缺失、损坏或顺序", error)
        cleaning = self._record(images, nai_clean_status="cleaning")
        _, error = validate_and_rebuild_resume_context(
            record=cleaning, images=images, generator=generator
        )
        self.assertIn("清洗状态不确定", error)
        attempted = self._record(images, nai_generation_attempted=True)
        _, error = validate_and_rebuild_resume_context(
            record=attempted, images=images, generator=generator
        )
        self.assertIn("已发起", error)

    def test_cleaned_record_requires_both_prompts(self):
        images = [ImageData(data=b"A", mime_type="image/png")]
        generator = SimpleNamespace(
            adapter_config=SimpleNamespace(extra={"img2img_strength": 0.55})
        )
        record = self._record(
            images, nai_clean_status="cleaned", cleaned_prompt="pos"
        )
        _, error = validate_and_rebuild_resume_context(
            record=record, images=images, generator=generator
        )
        self.assertIn("缺少已清洗", error)


class _DummyTaskManager:
    def __init__(self, record):
        self.record = record
        self.failed: list[str] = []
        self.state_updates: list[dict] = []
        self.settled = False

    def get_generation_task(self, task_id):
        return self.record

    def update_generation_task_references(self, *args, **kwargs):
        pass

    def update_generation_task_nai_state(self, task_id, **changes):
        self.state_updates.append(changes)
        for key, value in changes.items():
            setattr(self.record, key, value)

    def mark_generation_task_failed(self, task_id, error):
        self.failed.append(error)
        self.record.error = error

    def mark_generation_task_delivered(self, task_id):
        pass

    def mark_generation_task_quota_settled(self, task_id):
        self.settled = True

    def set_generation_task_cleaned_prompt(self, task_id, prompt):
        self.record.cleaned_prompt = prompt


class _DummyUsageManager:
    def __init__(self):
        self.settled: list[tuple[str, int]] = []

    def settle_task(self, record, *, actual_count):
        self.settled.append((record.task_id, actual_count))
        return True

    def format_usage(self, record):
        return ""


class _FakeNaiGenerator:
    def __init__(self, adapter_type=AdapterType.NOVELAI):
        self.adapter = SimpleNamespace(
            get_capabilities=lambda: (
                ImageCapability.IMAGE_TO_IMAGE
                | ImageCapability.RESOLUTION
                | ImageCapability.ASPECT_RATIO
            )
        )
        self.adapter_config = SimpleNamespace(
            type=adapter_type,
            extra={
                "img2img_strength": 0.55,
                "quality_preset": "standard",
                "negative_prompt": "raw provider negative",
            },
        )


class ExecutorCleanerTests(unittest.IsolatedAsyncioTestCase):
    def _executor(self, cleaner, record, *, generator=None):
        executor = object.__new__(GenerationExecutor)
        executor.generator = generator or _FakeNaiGenerator()
        executor.nai_prompt_cleaner = cleaner
        executor.prompt_cleaner = None
        executor.config_manager = SimpleNamespace(
            default_image_count=1, max_image_count=4
        )
        executor.task_manager = _DummyTaskManager(record)
        executor.usage_manager = _DummyUsageManager()
        executor.context = None
        executor.safety_auditor = None
        executor.image_processor = None
        executor.generator_pool = None
        executor.request_semaphore = None
        return executor

    def _record(self, **values):
        base = dict(
            task_id="t1",
            nai_clean_status="pending",
            cleaned_prompt="",
            cleaned_negative_prompt="",
            nai_generation_attempted=False,
            result_count=0,
            result_paths=[],
            usage_scope="test:private:1",
            quota_settled=False,
            quota_released=False,
            quota_scopes={"session": "test:private:1"},
            quota_version=3,
            nai_cleaner_meta={},
        )
        base.update(values)
        return SimpleNamespace(**base)

    async def _run(self, executor):
        called = []

        async def fake_do(*args, **kwargs):
            called.append({"args": args, "kwargs": kwargs})

        executor._do_generate_and_send = fake_do
        await executor.generate_and_send_image_async(
            prompt="raw GPT Image prompt",
            unified_msg_origin="test:private:1",
            images_data=[],
            aspect_ratio="3:4",
            resolution="不指定",
            image_count=1,
            task_id="t1",
            requested_reference_mode="auto",
            nai_clean_context={},
        )
        return called

    async def test_enabled_cleaner_failure_aborts_and_releases_quota(self):
        class Cleaner:
            def is_enabled(self):
                return True

            async def clean(self, *args, **kwargs):
                return NAIPromptCleanResult(
                    error="cleaner failed: empty negative",
                    finish_reason="stop",
                    attempts=1,
                    elapsed_seconds=0.1,
                )

        record = self._record()
        executor = self._executor(Cleaner(), record)
        called = await self._run(executor)
        self.assertEqual(called, [])
        self.assertTrue(executor.task_manager.failed)
        self.assertIn("NAI 提示词清洗失败", executor.task_manager.failed[0])
        self.assertEqual(executor.usage_manager.settled, [("t1", 0)])
        self.assertEqual(record.nai_clean_status, "failed")

    async def test_enabled_cleaner_returns_none_still_aborts(self):
        class Cleaner:
            def is_enabled(self):
                return True

            async def clean(self, *args, **kwargs):
                return None

        record = self._record()
        executor = self._executor(Cleaner(), record)
        called = await self._run(executor)
        self.assertEqual(called, [])
        self.assertTrue(executor.task_manager.failed)
        self.assertEqual(executor.usage_manager.settled, [("t1", 0)])


    async def test_disabled_cleaner_allows_raw_passthrough(self):
        calls = []

        class Cleaner:
            def is_enabled(self):
                return False

            async def clean(self, *args, **kwargs):
                calls.append(1)
                return None

        record = self._record()
        executor = self._executor(Cleaner(), record)
        called = await self._run(executor)
        self.assertEqual(calls, [])
        self.assertEqual(len(called), 1)
        self.assertEqual(called[0]["args"][0], "raw GPT Image prompt")
        self.assertEqual(record.nai_clean_status, "disabled")
        self.assertTrue(record.nai_generation_attempted)
        self.assertEqual(record.cleaned_negative_prompt, "raw provider negative")
        self.assertEqual(record.nai_cleaner_meta["sampling"]["steps"], 28)
        self.assertEqual(record.nai_cleaner_meta["sampling"]["scale"], 6.0)

    async def test_resumed_cleaned_task_skips_second_clean(self):
        class Cleaner:
            def is_enabled(self):
                return True

            async def clean(self, *args, **kwargs):
                raise AssertionError("resumed cleaned task must not call cleaner again")

        record = self._record(
            nai_clean_status="cleaned",
            cleaned_prompt="saved clean positive",
            cleaned_negative_prompt="saved clean negative",
        )
        executor = self._executor(Cleaner(), record)
        called = await self._run(executor)
        self.assertEqual(len(called), 1)
        args = called[0]["args"]
        kwargs = called[0]["kwargs"]
        self.assertEqual(args[0], "saved clean positive")
        self.assertEqual(kwargs["negative_prompt"], "saved clean negative")
        self.assertTrue(record.nai_generation_attempted)
        self.assertEqual(record.cleaned_negative_prompt, "saved clean negative")
        self.assertEqual(record.nai_cleaner_meta["sampling"]["scale"], 6.0)

    async def test_cleaning_state_is_rejected(self):
        class Cleaner:
            def is_enabled(self):
                return True

            async def clean(self, *args, **kwargs):
                raise AssertionError("uncertain cleaning state must not re-clean")

        record = self._record(nai_clean_status="cleaning")
        executor = self._executor(Cleaner(), record)
        called = await self._run(executor)
        self.assertEqual(called, [])
        self.assertIn("清洗状态不确定", executor.task_manager.failed[0])
        self.assertEqual(executor.usage_manager.settled, [("t1", 0)])

    async def test_cleaner_exception_also_aborts_and_releases_quota(self):
        class Cleaner:
            def is_enabled(self):
                return True

            async def clean(self, *args, **kwargs):
                raise RuntimeError("unexpected cleaner exception")

        record = self._record()
        executor = self._executor(Cleaner(), record)
        called = await self._run(executor)
        self.assertEqual(called, [])
        self.assertTrue(executor.task_manager.failed)
        self.assertIn("清洗器调用异常", executor.task_manager.failed[0])
        self.assertEqual(executor.usage_manager.settled, [("t1", 0)])


class NaiStatePersistenceFailureTests(unittest.IsolatedAsyncioTestCase):
    def _manager_record(self, td, **overrides):
        manager = TaskManager(
            generation_history_limit=20,
            enable_generation_task_history=True,
            max_queued_generation_tasks=20,
            persistence_file=Path(td) / "tasks.json",
        )
        manager._resume_tasks_on_reload = True
        values = dict(
            task_id="t1",
            source="指令",
            unified_msg_origin="test:private:1",
            prompt_summary="p",
            prompt="raw prompt",
            reference_image_count=0,
            requested_count=1,
            aspect_ratio="3:4",
            resolution="不指定",
            target_canvas={
                "width": 768,
                "height": 1024,
                "aspect_ratio": "3:4",
                "orientation": "portrait",
            },
            size_sources={
                "aspect_ratio": "user",
                "resolution": "global",
                "effective": "user",
            },
            usage_scope="test:private:1",
            quota_scopes={"private": "test:private:1"},
            nai_clean_status="pending",
        )
        values.update(overrides)
        record = GenerationTaskRecord(**values)
        manager._generation_tasks[record.task_id] = record
        return manager, record

    def _executor_with_manager(self, manager, cleaner):
        executor = object.__new__(GenerationExecutor)
        executor.generator = _FakeNaiGenerator()
        executor.nai_prompt_cleaner = cleaner
        executor.prompt_cleaner = None
        executor.config_manager = SimpleNamespace(
            resume_tasks_on_reload=True,
            default_image_count=1,
            max_image_count=4,
        )
        executor.task_manager = manager
        executor.usage_manager = _DummyUsageManager()
        executor.context = None
        executor.safety_auditor = None
        executor.image_processor = None
        executor.generator_pool = None
        executor.request_semaphore = None
        return executor

    @staticmethod
    def _cleaner(enabled, calls):
        class Cleaner:
            def is_enabled(self):
                return enabled

            async def clean(self, *args, **kwargs):
                calls.append("cleaner")
                return NAIPromptCleanResult(
                    positive="clean positive", negative="clean negative"
                )

        return Cleaner()

    async def _run(self, executor, manager, generate_calls):
        record = manager.get_generation_task("t1")

        async def fake_do(*args, **kwargs):
            generate_calls.append("nai")

        executor._do_generate_and_send = fake_do
        await executor.generate_and_send_image_async(
            prompt="raw prompt",
            unified_msg_origin="test:private:1",
            images_data=[],
            aspect_ratio="3:4",
            resolution="不指定",
            target_canvas=dict(record.target_canvas or {}),
            size_sources=dict(record.size_sources or {}),
            image_count=1,
            task_id="t1",
            requested_reference_mode="auto",
            nai_clean_context={},
        )

    def test_task_manager_update_raises_and_rolls_back_on_disk_error(self):
        with tempfile.TemporaryDirectory() as td:
            manager, record = self._manager_record(td)
            with patch.object(
                manager,
                "_save_generation_tasks",
                side_effect=OSError("disk full"),
            ):
                with self.assertRaises(OSError):
                    manager.update_generation_task_nai_state(
                        "t1",
                        nai_clean_status="cleaning",
                        cleaned_prompt="must rollback",
                    )
            self.assertEqual(record.nai_clean_status, "pending")
            self.assertEqual(record.cleaned_prompt, "")

    async def test_disk_error_before_cleaning_or_generation_calls_apis_zero_times(self):
        with tempfile.TemporaryDirectory() as td:
            manager, record = self._manager_record(td)
            api_calls = []
            executor = self._executor_with_manager(
                manager, self._cleaner(True, api_calls)
            )
            with patch.object(
                manager,
                "_save_generation_tasks",
                side_effect=OSError("disk full"),
            ):
                await self._run(executor, manager, api_calls)
            self.assertEqual(api_calls, [])
            self.assertEqual(record.status, GenerationTaskStatus.FAILED)
            self.assertIn("关键任务状态保存失败", record.error)
            self.assertEqual(
                executor.usage_manager.settled, [("t1", 0)]
            )

    async def test_disk_error_while_marking_cleaning_state_stops_before_cleaner(self):
        with tempfile.TemporaryDirectory() as td:
            manager, record = self._manager_record(td)
            api_calls = []
            executor = self._executor_with_manager(
                manager, self._cleaner(True, api_calls)
            )
            original_save = manager._save_generation_tasks
            save_count = {"n": 0}

            def flaky_save():
                save_count["n"] += 1
                if save_count["n"] == 2:
                    raise OSError("disk full while marking cleaning")
                original_save()

            with patch.object(
                manager, "_save_generation_tasks", side_effect=flaky_save
            ):
                await self._run(executor, manager, api_calls)
            self.assertGreaterEqual(save_count["n"], 2)
            self.assertEqual(api_calls, [])
            self.assertEqual(record.status, GenerationTaskStatus.FAILED)
            self.assertIn("关键任务状态保存失败", record.error)
            self.assertEqual(
                executor.usage_manager.settled, [("t1", 0)]
            )

    async def test_disk_error_while_marking_generation_attempt_stops_before_nai(self):
        with tempfile.TemporaryDirectory() as td:
            manager, record = self._manager_record(
                td, nai_clean_status="disabled"
            )
            api_calls = []
            executor = self._executor_with_manager(
                manager, self._cleaner(False, api_calls)
            )
            original_save = manager._save_generation_tasks
            save_count = {"n": 0}

            def flaky_save():
                save_count["n"] += 1
                if save_count["n"] == 2:
                    raise OSError("disk full while marking generation attempt")
                original_save()

            with patch.object(
                manager, "_save_generation_tasks", side_effect=flaky_save
            ):
                await self._run(executor, manager, api_calls)
            self.assertEqual(api_calls, [])
            self.assertFalse(record.nai_generation_attempted)
            self.assertEqual(record.status, GenerationTaskStatus.FAILED)
            self.assertIn("关键任务状态保存失败", record.error)
            self.assertEqual(
                executor.usage_manager.settled, [("t1", 0)]
            )





class ContextAndEntryTests(unittest.TestCase):
    def test_explicit_locked_tags_plus_regex(self):
        persona = SimpleNamespace(locked_tags=["银色短发", "蓝眼睛"])
        tags = collect_locked_tags(
            persona_names=["示例角色"],
            personas={"示例角色": persona},
            fragments=["保留眼镜和红色发饰等核心识别特征。"],
        )
        self.assertEqual(tags, ["银色短发", "蓝眼睛", "眼镜", "红色发饰"])
        self.assertEqual(build_nai_clean_context(), {})

    def test_command_helper_context_with_explicit_tags(self):
        from astrbot_plugin_image_generation.core.commands import (
            CommandHandlerMixin,
        )

        class CM:
            preset_list = [
                SimpleNamespace(
                    prompt="保留眼镜和红色发饰等核心识别特征。",
                    aspect_ratio="",
                    resolution="",
                    image="",
                    images=[],
                )
            ]
            persona_list = [
                SimpleNamespace(
                    prompt="persona prompt",
                    image="",
                    images=[],
                    locked_tags=["蓝眼睛"],
                )
            ]
            presets = {"表情包": preset_list[0]}
            personas = {"示例角色": persona_list[0]}
            default_aspect_ratio = "3:4"
            default_resolution = "2K"
            default_image_count = 1
            match_templates_in_prompt_body = False

            def prompt_body_presets(self):
                return {}

            def prompt_body_personas(self):
                return {}

        class Dummy(CommandHandlerMixin):
            config_manager = CM()

        result = Dummy()._parse_command_prompt_templates(
            "表情包 示例角色 窗边微笑", "3:4", "2K"
        )
        self.assertEqual(len(result), 7)
        ctx = result[-1]
        self.assertIn("蓝眼睛", ctx["locked_tags"])
        self.assertIn("眼镜", ctx["locked_tags"])
        self.assertEqual(
            [(x.get("source"), x.get("name")) for x in ctx["sources"][:2]],
            [("persona", "示例角色"), ("preset", "表情包")],
        )

    def test_nai_cleaner_defaults_are_unified(self):
        from astrbot_plugin_image_generation.core.config.store import (
            default_page_settings,
        )

        cfg = default_page_settings()["nai_prompt_cleaner"]
        self.assertEqual(cfg["model"], "deepseek-flash")
        self.assertEqual(cfg["reasoning_effort"], "high")
        self.assertEqual(cfg["max_tokens"], 32768)
        self.assertEqual(cfg["response_format"], "json_object")

    def test_strong_v2_prompt_drops_self_limiting_clauses(self):
        prompt = (
            Path(__file__).resolve().parents[1]
            / "core"
            / "prompts"
            / "nai_prompt_adapter.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("Strong V2", prompt)
        self.assertIn("主动补足符合角色、主题和艺术风格的细节。", prompt)

    def test_prompt_contains_dynamic_optional_artist_library(self):
        prompt = (
            Path(__file__).resolve().parents[1]
            / "core"
            / "prompts"
            / "nai_prompt_adapter.txt"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "### 8.2 本次随机画师候选库",
            prompt,
        )
        self.assertNotIn("64 个不同候选", prompt)
        self.assertNotIn(
            "只有在用户明确要求、或参考图确实是这种画风时才选", prompt
        )
        self.assertIn("A～O 共15类", prompt)
        self.assertIn("{{NAI_ARTIST_PLAN_RULES}}", prompt)
        self.assertIn("{{NAI_MAX_ARTISTS}}", prompt)
        self.assertIn("程序已经抽取本次候选", prompt)
        self.assertNotIn("所有画师类别 A～J", prompt)
        self.assertNotIn("非严谨二维动画，但仍在漫画风内", prompt)
        self.assertNotIn("0～3 位候选", prompt)
        section = prompt.split("### 8.2", 1)[1].split("### 8.3", 1)[0]
        self.assertIn("{{NAI_ARTIST_PLAN_RULES}}", section)
        self.assertNotIn("artist:", section)
        from astrbot_plugin_image_generation.core.shared.nai_artist_pool import load_catalog, render_candidate_prompt
        catalog = load_catalog()
        self.assertEqual(set(catalog), set("ABCDEFGHIJKLMNO"))
        self.assertIn("artist_plan 是上游和程序已完成的本次候选计划", render_candidate_prompt(prompt))

    def test_prompt_open_acg_style_autonomy_without_fixed_default(self):
        prompt = (
            Path(__file__).resolve().parents[1]
            / "core"
            / "prompts"
            / "nai_prompt_adapter.txt"
        ).read_text(encoding="utf-8")
        for phrase in (
            "本引擎专门生成高完成度的 Anime / ACG 艺术作品。所有输出必须具有明确的动漫艺术特征。",
            "用户明确指定画风时，在 ACG 范围内尊重其要求；未指定时，根据主题、角色、环境、叙事、构图、光影、材质及情绪自主选择最合适的艺术表现形式。",
            "各方向均可自主选择，不设固定优先级。允许融合兼容的艺术手法。纯文生图、精准参考与图生图均适用相同的画风选择原则。",
            "固定执行 Strong 级美术润色",
            "按参考图的实际分工保留相关特征，未锁定的视觉内容由模型自主设计。",
            "- Style：借鉴目标艺术风格，不复制参考图的主体与场景。",
            "本节只负责在这些候选内按实际画面需要选择画师及权重。画师服务于创作意图，而非替代美术设计。",
            "画风相关的负面提示词应根据第 2 节的全局约束和本次实际选定的艺术方向动态生成，排斥与目标画风不相容或会造成视觉缺陷的表现。",
            "根据实际失败风险选择 photorealistic, realistic photography, live action, realistic human face, realistic skin pores, plastic skin, wax figure, uncanny face 等针对性描述。",
            "仅当目标画风确实需要避免三维渲染时，可针对性使用 3d render、cgi 等负面标签。若目标是精细动漫 NPR 或其他风格化三维，保留 3d、3d (medium)、3d render、cgi、blender (medium) 等兼容媒介",
            "禁止在负面提示词中加入与正面画风相冲突的标签。",
            "{{NAI_ARTIST_PLAN_RULES}}",
            "smooth gradients、ambient occlusion、specular highlights、semi-realistic、soft 2.5D、refined material rendering 等均为可选视觉工具",
        ):
            self.assertIn(phrase, prompt)
        for phrase in (
            "默认选择高完成度二维日系动漫插画",
            "默认方向：高完成度精致二维日系插画",
            "默认仍是第 2 节的高完成度二维日系动漫",
            "不得自动转换为半写实或三维 CG",
            "用户未选择 2.5D/3D",
            "只有用户明确要求、有效参考图确实是此类画风",
            "禁止把 smooth gradients、ambient occlusion、semi-realistic、soft 2.5D 等当作标准搭配",
            "三维、环境遮蔽、写实反射不作为二维通用补词",
            "半写实、过度平滑、重复词与全部加权",
            "默认创作范围为高完成度",
            "以上方向均具有平等的选择地位",
            "用户明确指定画风时，应充分尊重其要求",
            "没有参考图、没有明确画风指令",
            "当参考图仅用于提供角色身份时",
            "只有当主导方向确实是纯二维平涂或动画赛璐璐",
            "始终根据实际失败风险选择并生成",
            "CG、厚涂、平涂、渐变、环境遮蔽、体积光影、强对比及材质反射等均属于正常的美术表现手法",
            "画面可以精细、立体，具有丰富的材质与光影",
            "当目标为商业游戏 CG、精细厚涂、动漫2.5D、风格化半写实或动漫3D时",
            "若目标为商业游戏 CG、精细厚涂、动漫2.5D、风格化半写实或动漫3D，不要自动负面排斥",
            "商业游戏 CG、厚涂或三渲二不能自动排除",
            "所有结果都必须主动抑制真人摄影及过度拟真方向",
        ):
            self.assertNotIn(phrase, prompt)
        for phrase in (
            "固定执行 Strong 级美术润色",
            "### 8.2 本次随机画师候选库",
            "target_canvas：已经确定的最终输出画布",
            "### 3.1 target_canvas 最终画布约束",
            "## 15. 固定输出",
            '{"positive":"完整的 NAI V5 正面提示词","negative":"完整的 NAI V5 负面提示词","warnings":[]}',
        ):
            self.assertIn(phrase, prompt)

    def test_prompt_moves_style_example_and_refines_scope_rules(self):
        prompt = (
            Path(__file__).resolve().parents[1]
            / "core"
            / "prompts"
            / "nai_prompt_adapter.txt"
        ).read_text(encoding="utf-8")
        self.assertNotIn("### 2.1", prompt)
        section2 = prompt.split("## 2. 全局 ACG 画风强制约束", 1)[1].split(
            "## 3.", 1
        )[0]
        self.assertIn("禁止输出方向：", section2)
        self.assertIn("参考转换：", section2)
        self.assertNotIn(
            "可参考标签：anime game cg, detailed illustration, precise lineart",
            section2,
        )
        self.assertNotIn("以下为可选视觉表达示例", section2)

        section8_tail = prompt.split("### 8.3 动态组合与使用规则", 1)[1].split(
            "## 9.", 1
        )[0]
        self.assertIn("### 8.4 美术风格表达示例", section8_tail)
        self.assertIn(
            "其位置、数量和详略不代表画风优先级",
            section8_tail,
        )
        self.assertIn(
            "精细二维商业游戏 CG：game cg 仅为可选媒介",
            section8_tail,
        )
        self.assertIn(
            "按实际主题选择、拆分、改写或省略其中的表达", section8_tail
        )
        self.assertIn(
            "候选库大小不代表风格优先级。选择真正适配本次画面的",
            section8_tail,
        )
        self.assertNotIn("先依据视觉需求确定类别，再在相应类别内选择适配画师。", section8_tail)
        self.assertIn("需要文字时在 positive 中保留 text 和指定文字", prompt)
        self.assertIn("也不在 negative 中排斥所需文字", prompt)
        self.assertNotIn("若画师已经由参考决定，可以直接删掉画师标签", prompt)
        self.assertIn(
            "当用户明确要求保留参考图画风时，优先通过兼容的线条、光影和上色描述完善作品，"
            "按需选择画师。若参考图仅用于角色身份或其他局部特征，则按本次美术目标自主决定"
            "画师数量及权重，不因存在参考图而限制画师选择。",
            section8_tail,
        )
        self.assertNotIn("若用户给了精确参考图且画风已经明确", prompt)

        self.assertIn(
            "区分用户明确要求、角色锁定设定、参考图实际用途、上游自动填充内容及模型自主设计内容。",
            prompt,
        )
        self.assertIn(
            "全局 ACG 约束、角色锁定属性与 target_canvas 为硬性约束。", prompt
        )
        self.assertIn(
            "不得仅凭拼装提示词中出现某种画风，就将其视为用户明确指定的画风。",
            prompt,
        )
        self.assertIn(
            "negative 由与本轮目标兼容的初始负面词，以及针对当前画面实际风险选择的质量、"
            "结构、画风、构图、参考偏差与场景专项控制组成。",
            prompt,
        )
        self.assertNotIn("negative = 用户原有负面词 +", prompt)
        self.assertIn("全局配置不是本轮用户指定", prompt)
        self.assertIn("natural body proportions", prompt)
        self.assertIn("不补画不可见的身体", prompt)
        self.assertIn("不将细长眼、闭眼", prompt)

    def test_character_reference_descriptions_match_api_caption(self):
        root = Path(__file__).resolve().parents[1]
        prompt = (root / "core" / "prompts" / "nai_prompt_adapter.txt").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("Character & Style", prompt)
        self.assertIn(
            "普通角色参考不锁定画风、原始服装与原始构图", prompt
        )

        tools_source = (root / "core" / "llm" / "tools.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("Character & Style", tools_source)
        self.assertIn(
            "仅参考角色身份与外貌，不锁定画风与原始服装", tools_source
        )
        self.assertIn("普通参考图（人物/姿势/构图/画风）列表", tools_source)
        self.assertIn(
            "仅 NovelAI 的默认 Character 精准参考只保留角色身份与外貌，不锁定画风与原始服装；"
            "其他模型仍按普通参考图用于人物、姿势、构图和画风参考。",
            tools_source,
        )
        self.assertIn(
            "是否使用聊天中的图片作为普通参考图（改图，参考人物、姿势、构图或画风）。",
            tools_source,
        )
        self.assertIn(
            "其他模型仍允许按普通参考图参考姿势、构图和画风。", tools_source
        )

        vue_source = (
            root / "frontend" / "src" / "views" / "GenerateView.vue"
        ).read_text(encoding="utf-8")
        bundle = "\n".join(
            path.read_text(encoding="utf-8")
            for path in (root / "views" / "dashboard" / "assets").glob("*.js")
        )
        for text in (vue_source, bundle):
            self.assertNotIn("Character & Style", text)
            self.assertIn(
                "自动：有参考图时默认用精准参考（Character，仅角色身份与外貌，不锁定画风与服装）",
                text,
            )
            self.assertIn("精准参考（Character，角色身份与外貌）", text)

    def test_persona_loader_preserves_explicit_locked_tags(self):
        m = object.__new__(ConfigManager)
        personas = m._load_personas(
            [
                {
                    "persona_name": "A",
                    "persona_prompt": "prompt",
                    "locked_tags": ["蓝眼睛", "眼镜", "蓝眼睛"],
                },
                {
                    "persona_name": "B",
                    "persona_prompt": "prompt",
                    "locked_tags": "红色发饰\n银色短发",
                },
                {
                    "persona_name": "旧配置",
                    "persona_prompt": "legacy prompt",
                },
            ]
        )
        self.assertEqual(personas["A"].locked_tags, ["蓝眼睛", "眼镜"])
        self.assertEqual(personas["B"].locked_tags, ["红色发饰", "银色短发"])
        self.assertEqual(personas["旧配置"].locked_tags, [])

    def test_built_dashboard_contains_locked_tags_editor_and_legacy_guard(self):
        root = Path(__file__).resolve().parents[1] / "views" / "dashboard" / "assets"
        scripts = list(root.glob("*.js"))
        self.assertTrue(scripts, "views/dashboard/assets has no built JS")
        bundle = "\n".join(path.read_text(encoding="utf-8") for path in scripts)
        self.assertIn("显式锁定标签（locked_tags，可选）", bundle)
        self.assertIn("lockedTags", bundle)
        self.assertRegex(bundle, r"locked_tags:[A-Za-z_$][\w$]*\.lockedTags\.split")
        self.assertRegex(bundle, r"Array\.isArray\(([A-Za-z_$][\w$]*)\.locked_tags\)\?\1\.locked_tags:\[\]")
        self.assertIn("NAI 最终负向提示词", bundle)
        self.assertIn("nai_sampling", bundle)


class PageAndLlmEntryTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _templates():
        preset = SimpleNamespace(
            name="表情包",
            prompt="保留眼镜和红色发饰等核心识别特征。",
            aspect_ratio="",
            resolution="",
            image="",
            images=[],
        )
        persona = SimpleNamespace(
            name="示例角色",
            prompt="示例角色，银色短发。",
            aspect_ratio="",
            resolution="",
            image="",
            images=[],
            locked_tags=["蓝眼睛"],
        )
        cm = SimpleNamespace(
            presets={"表情包": preset},
            personas={"示例角色": persona},
            default_image_count=1,
            default_aspect_ratio="3:4",
            default_resolution="不指定",
            match_templates_in_prompt_body=False,
            prompt_body_presets=lambda: {"表情包": preset},
            prompt_body_personas=lambda: {"示例角色": persona},
            usage_settings=SimpleNamespace(max_image_size_mb=10),
        )
        return preset, persona, cm

    async def test_llm_tool_context_uses_explicit_tags_and_real_sources(self):
        from astrbot_plugin_image_generation.core.llm import tools as llm_tools

        _, _, cm = self._templates()
        captured: dict = {}

        async def fake_start(plugin, event, **kwargs):
            captured.update(kwargs)
            return "captured"

        class DummyPlugin:
            config_manager = cm

            def resolve_session_model(self, umo):
                return ("example/gpt-image-2.6", None)

        tool = llm_tools.ImageGenerationTool(plugin=DummyPlugin())
        context = SimpleNamespace(
            event=SimpleNamespace(unified_msg_origin="test:private:1"),
            messages=[],
        )
        with patch.object(llm_tools, "_start_generation_task", fake_start):
            result = await tool.call(
                context,
                subject="self",
                persona="示例角色",
                preset="表情包",
                prompt="窗边微笑，保留红色发饰。",
                style="手绘厚涂",
            )
        self.assertEqual(result, "captured")
        ctx = captured["nai_clean_context"]
        self.assertEqual(ctx["style_preset"], "手绘厚涂")
        self.assertIn("蓝眼睛", ctx["locked_tags"])
        self.assertIn("眼镜", ctx["locked_tags"])
        self.assertIn("红色发饰", ctx["locked_tags"])
        self.assertTrue(
            any(
                s.get("source") == "persona" and s.get("name") == "示例角色"
                for s in ctx["sources"]
            )
        )
        self.assertTrue(
            any(
                s.get("source") == "style" and "手绘厚涂" in str(s)
                for s in ctx["sources"]
            )
        )
        self.assertNotIn("references", ctx)

    def _page_plugin(self, fail_ref=None):
        from astrbot_plugin_image_generation.adapter.novelai_adapter import (
            NovelAIAdapter,
        )
        from astrbot_plugin_image_generation.core.api import submission
        from astrbot_plugin_image_generation.core.shared.types import (
            AdapterConfig,
            ImageCapability,
        )

        _, _, cm = self._templates()
        generator = SimpleNamespace(
            adapter=SimpleNamespace(
                get_capabilities=lambda: (
                    ImageCapability.IMAGE_TO_IMAGE
                    | ImageCapability.RESOLUTION
                    | ImageCapability.ASPECT_RATIO
                )
            ),
            adapter_config=SimpleNamespace(
                type=AdapterType.NOVELAI,
                extra={
                    "img2img_strength": 0.55,
                    "quality_preset": "standard",
                    "negative_prompt": "",
                },
            ),
        )

        class Processor:
            def __init__(self):
                self.downloads = []

            def workspace_dir_for_origin(self, scope):
                return "/tmp"

            async def download_image(self, reference, workspace_dir=None):
                self.downloads.append(reference)
                if reference == fail_ref:
                    return None
                return ImageData(
                    data={"a.png": b"A", "b.png": b"B"}.get(reference, b"X"),
                    mime_type="image/png",
                )

            def validate_image_data(self, data, **kwargs):
                return ImageData(data=data, mime_type="image/png")

        class Usage:
            def check_rate_limit(self, *args, **kwargs):
                return None

        class Safety:
            async def audit_prompt(self, *args, **kwargs):
                return True, ""

        class TaskManager:
            def get_generation_queue_rejection(self):
                return None

        class Plugin:
            config_manager = cm
            image_processor = Processor()
            usage_manager = Usage()
            safety_auditor = Safety()
            task_manager = TaskManager()
            created = []

            def prepare_generation_model(self, scope, requested_model=None):
                return generator, "novelai/nai-diffusion-5-full"

            def normalize_image_count(self, count):
                return int(count or 1)

            def create_generation_task(self, **kwargs):
                self.created.append(kwargs)
                return SimpleNamespace(task_id=kwargs.get("task_id"))

        plugin = Plugin()
        plugin._submission = submission
        return plugin, generator

    async def test_page_submit_context_includes_actual_references_and_outfit(self):
        plugin, _ = self._page_plugin()
        for persona in plugin.config_manager.personas.values():
            persona.image = "a.png"
            persona.images = ["a.png"]
        from astrbot_plugin_image_generation.core.api.submission import (
            submit_image_generation,
        )

        result = await submit_image_generation(
            plugin,
            prompt="窗边微笑，保留红色发饰。",
            unified_msg_origin="test:private:1",
            presets=["表情包"],
            personas=["示例角色"],
            reference_image_sources=["a.png"],
            outfit_reference_sources=["b.png"],
            reference_mode="auto",
        )
        self.assertTrue(result.ok, result.message)
        self.assertEqual(len(plugin.created), 1)
        kwargs = plugin.created[0]
        self.assertEqual(kwargs["outfit_reference_count"], 1)
        self.assertEqual(len(kwargs["images_data"]), 2)
        self.assertEqual(
            [item.data for item in kwargs["images_data"]], [b"A", b"B"]
        )
        ctx = kwargs["nai_clean_context"]
        self.assertEqual(ctx["style_preset"] if "style_preset" in ctx else None, None)
        self.assertIn("蓝眼睛", ctx["locked_tags"])
        self.assertIn("眼镜", ctx["locked_tags"])
        self.assertEqual(
            [ref["type"] for ref in ctx["references"]],
            ["character", "outfit"],
        )
        self.assertTrue(any(s.get("name") == "示例角色" for s in ctx["sources"]))

    async def test_page_outfit_img2img_conflict_and_download_failure(self):
        from astrbot_plugin_image_generation.core.api.submission import (
            submit_image_generation,
        )

        plugin, _ = self._page_plugin()
        result = await submit_image_generation(
            plugin,
            prompt="p",
            unified_msg_origin="test:private:1",
            outfit_reference_sources=["b.png"],
            reference_mode="img2img",
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.error, "outfit_reference_img2img_conflict")
        self.assertEqual(plugin.image_processor.downloads, [])

        plugin2, _ = self._page_plugin(fail_ref="bad.png")
        result2 = await submit_image_generation(
            plugin2,
            prompt="p",
            unified_msg_origin="test:private:1",
            reference_image_sources=["bad.png"],
        )
        self.assertFalse(result2.ok)
        self.assertIn("参考图获取失败", result2.message)
        self.assertEqual(plugin2.created, [])


class FallbackSafetyTests(unittest.IsolatedAsyncioTestCase):
    def _executor(self, primary, candidates):
        executor = object.__new__(GenerationExecutor)
        executor.generator = primary
        executor.generator_pool = SimpleNamespace(
            get_or_create=self._get_or_create
        )
        self._pool_calls = []

        class Cfg:
            def __init__(self):
                self.resolve_calls = []

            def resolve_failover_candidates(self, key):
                self.resolve_calls.append(key)
                return candidates

        executor.config_manager = Cfg()
        executor.task_manager = SimpleNamespace()
        return executor

    def _get_or_create(self, config):
        self._pool_calls.append(config.name)
        return SimpleNamespace(
            adapter=SimpleNamespace(
                requires_api_key=False,
                get_capabilities=lambda: ImageCapability.RESOLUTION,
            ),
            adapter_config=config,
        )

    async def test_nai_primary_never_auto_fallback(self):
        primary = SimpleNamespace(
            adapter_config=SimpleNamespace(
                type=AdapterType.NOVELAI,
                name="novelai",
                model="nai-diffusion-5-full",
                extra={},
            )
        )
        candidate_cfg = SimpleNamespace(
            type=AdapterType.OPENAI,
            name="other",
            model="gpt-image-2.6",
            available_models=["gpt-image-2.6"],
            capability_options={},
            api_keys=["x"],
            extra={},
        )
        executor = self._executor(primary, [("other/gpt-image-2.6", "fallback", candidate_cfg)])

        async def run_generator(gen, request):
            return GenerationResult(images=None, error="gateway timeout")

        executor._run_generator_request = run_generator
        result, used = await executor._generate_one_image_request(
            GenerationRequest(prompt="p", task_id=""), generator=primary
        )
        self.assertTrue(result.error)
        self.assertEqual(used, "novelai/nai-diffusion-5-full")
        self.assertEqual(self._pool_calls, [])
        self.assertEqual(executor.config_manager.resolve_calls, [])

    async def test_cross_family_fallback_skipped_same_family_allowed(self):
        primary = SimpleNamespace(
            adapter_config=SimpleNamespace(
                type=AdapterType.OPENAI,
                name="apiyi",
                model="gpt-image-2.6-all",
                extra={},
            )
        )
        same_family = SimpleNamespace(
            type=AdapterType.OPENAI,
            name="example",
            model="gpt-image-2.6",
            available_models=["gpt-image-2.6"],
            capability_options={"text_to_image": True},
            api_keys=["x"],
            extra={},
        )
        other_family = SimpleNamespace(
            type=AdapterType.OPENAI,
            name="other",
            model="gemini-3-pro-image",
            available_models=["gemini-3-pro-image"],
            capability_options={"text_to_image": True},
            api_keys=["x"],
            extra={},
        )
        candidates = [
            ("other/gemini-3-pro-image", "fallback", other_family),
            ("example/gpt-image-2.6", "fallback", same_family),
        ]
        executor = self._executor(primary, candidates)

        async def run_generator(gen, request):
            if gen is primary:
                return GenerationResult(images=None, error="primary failed")
            return GenerationResult(images=[b"ok"])

        executor._run_generator_request = run_generator
        result, used = await executor._generate_one_image_request(
            GenerationRequest(prompt="p", task_id=""), generator=primary
        )
        self.assertFalse(result.error)
        self.assertEqual(result.images, [b"ok"])
        self.assertEqual(used, "example/gpt-image-2.6")
        self.assertEqual(self._pool_calls, ["example"])


class PageRouteValidationTests(unittest.IsolatedAsyncioTestCase):
    """Exercise the actual registered /page/generate handler with real tokens."""

    @staticmethod
    def _starlette_request(payload):
        from starlette.requests import Request

        body = json.dumps(payload).encode("utf-8")

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/astrbot_plugin_image_generation/page/generate",
            "raw_path": b"/astrbot_plugin_image_generation/page/generate",
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        return Request(scope, receive)

    async def _invoke_route(self, handler, payload):
        from astrbot.api.web import PluginRequest, bind_request_context

        wrapped = PluginRequest(
            self._starlette_request(payload), username="route-tester"
        )
        with bind_request_context(wrapped):
            return await handler()

    def _build_route(self, plugin):
        from astrbot_plugin_image_generation.core.page.api import (
            ImageGenerationPageAPI,
        )

        api = ImageGenerationPageAPI(plugin)
        routes = {}
        plugin.context = SimpleNamespace(
            register_web_api=lambda path, handler, methods, description: routes.__setitem__(
                path, handler
            )
        )
        api.register()
        handler = routes.get(
            "/astrbot_plugin_image_generation/page/generate"
        )
        self.assertEqual(handler, api.page_generate)
        self.assertIn(
            "/astrbot_plugin_image_generation/page/generate", routes
        )
        return api, handler

    async def test_invalid_reference_tokens_are_400_before_submission(self):
        from astrbot_plugin_image_generation.core.page import api as page_api

        with tempfile.TemporaryDirectory() as td:
            upload_dir = Path(td)
            (upload_dir / "valid.png").write_bytes(b"valid-image")
            (upload_dir / "outfit.png").write_bytes(b"valid-outfit")
            plugin = SimpleNamespace(
                page_upload_dir=upload_dir,
                prepare_calls=0,
            )

            def prepare(*args, **kwargs):
                plugin.prepare_calls += 1
                raise AssertionError("invalid token must not reach submission")

            plugin.prepare_generation_model = prepare
            plugin.normalize_image_count = lambda value: int(value or 1)
            plugin.task_manager = SimpleNamespace(
                get_generation_task=lambda task_id: None
            )
            _api, handler = self._build_route(plugin)
            cases = [
                (
                    {
                        "prompt": "p",
                        "reference_tokens": ["valid.png", "missing.png"],
                    },
                    "reference_tokens",
                    "reference_tokens[1]",
                ),
                (
                    {
                        "prompt": "p",
                        "outfit_reference_tokens": [
                            "outfit.png",
                            "deleted.png",
                        ],
                    },
                    "outfit_reference_tokens",
                    "outfit_reference_tokens[1]",
                ),
                (
                    {
                        "prompt": "p",
                        "reference_tokens": ["../valid.png"],
                    },
                    "reference_tokens",
                    "reference_tokens[0]",
                ),
                (
                    {"prompt": "p", "reference_tokens": [""]},
                    "reference_tokens",
                    "reference_tokens[0]",
                ),
                (
                    {"prompt": "p", "reference_tokens": "valid.png"},
                    "reference_tokens",
                    "必须为字符串数组",
                ),
                (
                    {"prompt": "p", "outfit_reference_tokens": {"x": 1}},
                    "outfit_reference_tokens",
                    "必须为字符串数组",
                ),
            ]
            for payload, expected_field, expected_fragment in cases:
                with self.subTest(payload=payload):
                    with patch.object(
                        page_api, "submit_image_generation", AsyncMock()
                    ) as submit:
                        response = await self._invoke_route(handler, payload)
                    self.assertEqual(response.status_code, 400)
                    body = json.loads(response.body)
                    self.assertEqual(body["status"], "error")
                    self.assertIn(expected_fragment, body["message"])
                    self.assertEqual(
                        body["data"]["code"], "invalid_reference_token"
                    )
                    self.assertEqual(body["data"]["field"], expected_field)
                    submit.assert_not_awaited()
                    self.assertEqual(plugin.prepare_calls, 0)

    async def test_valid_tokens_reach_submission_with_real_upload_paths(self):
        from astrbot_plugin_image_generation.core.page import api as page_api

        with tempfile.TemporaryDirectory() as td:
            upload_dir = Path(td)
            valid = upload_dir / "valid.png"
            outfit = upload_dir / "outfit.png"
            valid.write_bytes(b"valid-image")
            outfit.write_bytes(b"valid-outfit")
            plugin = SimpleNamespace(
                page_upload_dir=upload_dir,
                prepare_calls=0,
                normalize_image_count=lambda value: int(value or 1),
                task_manager=SimpleNamespace(
                    get_generation_task=lambda task_id: None
                ),
            )
            _api, handler = self._build_route(plugin)
            captured = {}

            async def fake_submit(plugin_arg, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    ok=True,
                    message="任务已提交",
                    task_id="route-task",
                    code="accepted",
                    error="",
                )

            with patch.object(
                page_api, "submit_image_generation", new=fake_submit
            ):
                response = await self._invoke_route(
                    handler,
                    {
                        "prompt": "窗边微笑",
                        "reference_tokens": ["valid.png"],
                        "outfit_reference_tokens": ["outfit.png"],
                        "reference_mode": "auto",
                    },
                )
            self.assertEqual(response.status_code, 200)
            body = json.loads(response.body)
            self.assertTrue(body["ok"])
            self.assertEqual(body["task_id"], "route-task")
            self.assertEqual(
                captured["reference_image_sources"], [str(valid)]
            )
            self.assertEqual(
                captured["outfit_reference_sources"], [str(outfit)]
            )
            self.assertEqual(captured["source"], "Page")
            self.assertEqual(captured["unified_msg_origin"], "webui:route-tester")


class NaiCanvasPolicyTests(unittest.IsolatedAsyncioTestCase):
    def _adapter(self) -> NovelAIAdapter:
        return NovelAIAdapter(
            AdapterConfig(
                type=AdapterType.NOVELAI,
                name="novelai",
                base_url="https://nai.invalid/ai/generate-image",
                api_keys=["unit-test-key-not-real"],
                model="nai-diffusion-5-full",
                available_models=["nai-diffusion-5-full"],
                capability_options={
                    "text_to_image": True,
                    "image_to_image": True,
                    "resolution": True,
                    "aspect_ratio": True,
                },
                extra={
                    "img2img_strength": 0.55,
                    "quality_preset": "standard",
                    "negative_prompt": "",
                },
            )
        )

    def _payload(
        self,
        *,
        aspect_ratio: str = "不指定",
        resolution: str = "不指定",
        size_sources: dict[str, str] | None = None,
        target_canvas: dict | None = None,
        images: list[ImageData] | None = None,
        reference_mode: str = "",
    ) -> dict:
        request = GenerationRequest(
            prompt="raw prompt",
            negative_prompt="raw negative",
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            size_sources=dict(size_sources or {}),
            target_canvas=target_canvas,
            images=images or [],
            reference_mode=reference_mode,
            task_id="canvas-test",
        )
        return self._adapter()._build_payload(request)

    async def _call_tool(
        self,
        *,
        message: str,
        prompt: str,
        aspect_ratio: Any = None,
        resolution: Any = None,
        model: str | None = None,
        global_model: str = "novelai/nai-diffusion-5-full",
        session_model: str | None = None,
        artist_character_style: Any = None,
        artist_character_style_source: Any = None,
        artist_categories: Any = None,
        artist_primary_category: Any = None,
    ) -> tuple[Any, dict[str, Any]]:
        from astrbot_plugin_image_generation.core.llm import tools as llm_tools

        captured: dict[str, Any] = {}
        cm = SimpleNamespace(
            presets={},
            personas={},
            default_aspect_ratio="3:4",
            default_resolution="不指定",
            default_image_count=1,
            match_templates_in_prompt_body=False,
        )

        class DummyPlugin:
            config_manager = cm

            def resolve_session_model(self, umo, explicit_model=None):
                chosen = explicit_model or session_model or global_model
                kind = (
                    AdapterType.NOVELAI
                    if "novelai" in str(chosen).lower()
                    else AdapterType.OPENAI
                )
                return chosen, SimpleNamespace(type=kind)

        async def fake_start(plugin, event, **kwargs):
            captured.update(kwargs)
            return "captured"

        tool = llm_tools.ImageGenerationTool(plugin=DummyPlugin())
        context = SimpleNamespace(
            event=SimpleNamespace(
                unified_msg_origin="test:private:1",
                message_str=message,
            ),
            messages=[],
        )
        with patch.object(llm_tools, "_start_generation_task", fake_start):
            result = await tool.call(
                context,
                subject="other",
                prompt=prompt,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                model=model,
                artist_character_style=artist_character_style,
                artist_character_style_source=artist_character_style_source,
                artist_categories=artist_categories,
                artist_primary_category=artist_primary_category,
            )
        return result, captured

    async def test_artist_character_style_only_on_resolved_nai(self):
        style = {"eyes": ["round", "invalid"], "face": "soft", "presentation": ["gentle"]}
        result, captured = await self._call_tool(
            message="画一张动漫肖像", prompt="圆润眼形，柔和脸部轮廓",
            artist_character_style=style, artist_character_style_source="explicit",
        )
        self.assertEqual(result, "captured")
        self.assertEqual(captured["nai_clean_context"]["artist_character_style"],
                         {"eyes": ["round"], "face": ["soft"], "presentation": ["gentle"]})
        self.assertEqual(captured["nai_clean_context"]["artist_character_style_source"], "explicit")
        result, captured = await self._call_tool(
            message="画一张动漫肖像", prompt="圆润眼形，柔和脸部轮廓",
            artist_character_style=style, artist_character_style_source="invalid",
        )
        self.assertEqual(result, "captured")
        self.assertEqual(captured["nai_clean_context"]["artist_character_style_source"], "inferred")
        result, captured = await self._call_tool(
            message="画一张动漫肖像", prompt="圆润眼形，柔和脸部轮廓",
            artist_character_style=style, artist_character_style_source="explicit",
            session_model="openai/gpt-image",
            model="novelai/nai-diffusion-5-full",  # Stale LLM override has no authority.
        )
        self.assertEqual(result, "captured")
        self.assertEqual(captured["bound_model_key"], "openai/gpt-image")
        self.assertNotIn("artist_character_style", captured["nai_clean_context"])
        self.assertNotIn("artist_character_style_source", captured["nai_clean_context"])

    async def test_artist_primary_category_only_on_resolved_nai(self):
        for session, model, primary, expected in (
            (None, None, "E", "E"), (None, None, "A", None),
            (None, "openai/gpt-image", "E", "E"),
            ("openai/gpt-image", "novelai/nai-diffusion-5-full", "E", None),
        ):
            with self.subTest(session=session, model=model, primary=primary):
                result, captured = await self._call_tool(
                    message="画一张动漫肖像", prompt="商业 CG 风格肖像",
                    session_model=session, model=model, artist_categories=["C", "E"], artist_primary_category=primary,
                )
                self.assertEqual(result, "captured")
                self.assertEqual(captured["nai_clean_context"].get("artist_primary_category"), expected)

    async def test_01_user_explicit_landscape_falls_back_horizontal(self):
        result, captured = await self._call_tool(
            message="请画一张横图，女孩站在窗边",
            prompt="女孩站在窗边",
        )
        self.assertEqual(result, "captured")
        self.assertEqual(captured["aspect_ratio"], "3:2")
        self.assertEqual(captured["size_sources"]["aspect_ratio"], "user")
        self.assertEqual(captured["size_sources"].get("orientation"), "user")
        params = self._payload(
            aspect_ratio=captured["aspect_ratio"],
            resolution=captured["resolution"],
            size_sources=captured["size_sources"],
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (1216, 832))
        self.assertGreater(params["width"], params["height"])

    async def test_02_llm_landscape_without_user_hint(self):
        result, captured = await self._call_tool(
            message="画一个女孩在窗边",
            prompt="一个女孩在窗边",
            aspect_ratio="3:2",
        )
        self.assertEqual(result, "captured")
        self.assertEqual(captured["aspect_ratio"], "3:2")
        self.assertEqual(captured["size_sources"]["aspect_ratio"], "llm")
        params = self._payload(
            aspect_ratio=captured["aspect_ratio"],
            resolution=captured["resolution"],
            size_sources=captured["size_sources"],
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (1216, 832))

    async def test_03_llm_portrait_without_user_hint(self):
        result, captured = await self._call_tool(
            message="画一个女孩在窗边",
            prompt="一个女孩在窗边",
            aspect_ratio="2:3",
        )
        self.assertEqual(result, "captured")
        self.assertEqual(captured["size_sources"]["aspect_ratio"], "llm")
        params = self._payload(
            aspect_ratio=captured["aspect_ratio"],
            resolution=captured["resolution"],
            size_sources=captured["size_sources"],
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (832, 1216))

    async def test_04_llm_square_without_user_hint(self):
        result, captured = await self._call_tool(
            message="画一个女孩在窗边",
            prompt="一个女孩在窗边",
            aspect_ratio="1:1",
        )
        self.assertEqual(result, "captured")
        self.assertEqual(captured["size_sources"]["aspect_ratio"], "llm")
        params = self._payload(
            aspect_ratio=captured["aspect_ratio"],
            resolution=captured["resolution"],
            size_sources=captured["size_sources"],
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (1024, 1024))

    async def test_05_llm_aspect_beats_global_vertical_resolution(self):
        sources = infer_size_sources(
            aspect_ratio="16:9",
            resolution="832×1216",
            default_aspect_ratio="3:4",
            default_resolution="832×1216",
            matched_presets=[],
            presets={},
            explicit_aspect_ratio="16:9",
            explicit_aspect_source="llm",
        )
        self.assertEqual(sources["aspect_ratio"], "llm")
        self.assertEqual(sources["resolution"], "global")
        params = self._payload(
            aspect_ratio="16:9",
            resolution="832×1216",
            size_sources=sources,
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (1344, 768))

    async def test_06_llm_aspect_beats_preset_vertical_resolution(self):
        preset = SimpleNamespace(aspect_ratio="", resolution="832×1216")
        sources = infer_size_sources(
            aspect_ratio="16:9",
            resolution="832×1216",
            default_aspect_ratio="3:4",
            default_resolution="不指定",
            matched_presets=["他拍"],
            presets={"他拍": preset},
            explicit_aspect_ratio="16:9",
            explicit_aspect_source="llm",
        )
        self.assertEqual(sources["aspect_ratio"], "llm")
        self.assertEqual(sources["resolution"], "preset")
        params = self._payload(
            aspect_ratio="16:9",
            resolution="832×1216",
            size_sources=sources,
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (1344, 768))

    async def test_07_llm_portrait_beats_global_horizontal_resolution(self):
        sources = infer_size_sources(
            aspect_ratio="2:3",
            resolution="1216×832",
            default_aspect_ratio="3:4",
            default_resolution="1216×832",
            matched_presets=[],
            presets={},
            explicit_aspect_ratio="2:3",
            explicit_aspect_source="llm",
        )
        self.assertEqual(sources["resolution"], "global")
        params = self._payload(
            aspect_ratio="2:3",
            resolution="1216×832",
            size_sources=sources,
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (832, 1216))

    async def test_08_llm_square_beats_default_vertical_resolution(self):
        sources = infer_size_sources(
            aspect_ratio="1:1",
            resolution="832×1216",
            default_aspect_ratio="3:4",
            default_resolution="832×1216",
            matched_presets=[],
            presets={},
            explicit_aspect_ratio="1:1",
            explicit_aspect_source="llm",
        )
        params = self._payload(
            aspect_ratio="1:1",
            resolution="832×1216",
            size_sources=sources,
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (1024, 1024))

    async def test_09_user_custom_pixels_are_preserved(self):
        sources = infer_size_sources(
            aspect_ratio="3:4",
            resolution="896×1152",
            default_aspect_ratio="3:4",
            default_resolution="不指定",
            matched_presets=[],
            presets={},
            explicit_resolution="896×1152",
            explicit_source="user",
        )
        self.assertEqual(sources["aspect_ratio"], "global")
        self.assertEqual(sources["resolution"], "user")
        params = self._payload(
            aspect_ratio="3:4",
            resolution="896×1152",
            size_sources=sources,
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (896, 1152))

    async def test_10_conflicting_user_sizes_error_before_paid_calls(self):
        canvas, error = resolve_novelai_canvas(
            aspect_ratio="16:9",
            resolution="832×1216",
            size_sources={"aspect_ratio": "user", "resolution": "user"},
        )
        self.assertIsNone(canvas)
        self.assertIn("冲突", error or "")
        with self.assertRaises(ValueError):
            self._payload(
                aspect_ratio="16:9",
                resolution="832×1216",
                size_sources={"aspect_ratio": "user", "resolution": "user"},
            )

        helper = ExecutorCleanerTests("runTest")
        record = helper._record()
        clean_calls = []

        class Cleaner:
            def is_enabled(self):
                return True

            async def clean(self, *args, **kwargs):
                clean_calls.append(1)
                return NAIPromptCleanResult(positive="p", negative="n")

        executor = helper._executor(Cleaner(), record)
        do_calls = []

        async def fake_do(*args, **kwargs):
            do_calls.append(1)

        executor._do_generate_and_send = fake_do
        await executor.generate_and_send_image_async(
            prompt="raw",
            unified_msg_origin="test:private:1",
            images_data=[],
            aspect_ratio="16:9",
            resolution="832×1216",
            size_sources={"aspect_ratio": "user", "resolution": "user"},
            image_count=1,
            task_id="t1",
        )
        self.assertEqual(clean_calls, [])
        self.assertEqual(do_calls, [])
        self.assertTrue(executor.task_manager.failed)
        self.assertIn("冲突", executor.task_manager.failed[0])

    async def test_11_vertical_refs_do_not_change_landscape_output(self):
        image = ImageData(data=_png((512, 768)), mime_type="image/png")
        sources = {"aspect_ratio": "user", "resolution": "global"}
        for mode in ("nai_precise", "nai_img2img"):
            with self.subTest(mode=mode):
                params = self._payload(
                    aspect_ratio="16:9",
                    resolution="不指定",
                    size_sources=sources,
                    images=[image],
                    reference_mode=mode,
                )["parameters"]
                self.assertEqual((params["width"], params["height"]), (1344, 768))
                if mode == "nai_img2img":
                    import base64

                    with Image.open(io.BytesIO(base64.b64decode(params["image"]))) as out:
                        self.assertEqual(out.size, (1344, 768))
                else:
                    self.assertTrue(params.get("director_reference_images"))

    async def test_12_horizontal_fullbody_has_no_legacy_vertical_hint(self):
        result, captured = await self._call_tool(
            message="画她全身横躺在沙发上",
            prompt="全身，横躺，横向动作，双人并肩",
            aspect_ratio="3:2",
        )
        self.assertEqual(result, "captured")
        self.assertNotIn("构图：纵向取景", captured["prompt"])
        self.assertNotIn("构图：横向展开", captured["prompt"])
        params = self._payload(
            aspect_ratio=captured["aspect_ratio"],
            resolution=captured["resolution"],
            size_sources=captured["size_sources"],
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (1216, 832))

    async def test_13_no_forced_prompt_and_posture_terms_are_not_framing(self):
        result, captured = await self._call_tool(
            message="画一个女孩在窗边",
            prompt="一个女孩在窗边",
        )
        self.assertEqual(result, "captured")
        self.assertIn("prompt", captured)
        params = self._payload(
            aspect_ratio=captured["aspect_ratio"],
            resolution=captured["resolution"],
            size_sources=captured["size_sources"],
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (832, 1216))
        for phrase in ("横躺", "侧卧", "全身"):
            intent, error = detect_explicit_canvas_request(phrase)
            self.assertIsNone(error)
            self.assertIsNone(intent["aspect_ratio"])
            self.assertIsNone(intent["orientation"])

    async def test_14_cleaner_record_and_payload_share_canvas(self):
        target = {
            "width": 1344,
            "height": 768,
            "aspect_ratio": "7:4",
            "orientation": "landscape",
        }
        sources = {
            "aspect_ratio": "llm",
            "resolution": "global",
            "effective": "llm",
        }
        helper = ExecutorCleanerTests("runTest")
        record = helper._record(
            target_canvas=dict(target),
            size_sources=dict(sources),
        )
        clean_kwargs = []
        do_kwargs = []

        class Cleaner:
            def is_enabled(self):
                return True

            async def clean(self, *args, **kwargs):
                clean_kwargs.append(kwargs)
                return NAIPromptCleanResult(positive="clean p", negative="clean n")

        executor = helper._executor(Cleaner(), record)

        async def fake_do(*args, **kwargs):
            do_kwargs.append(kwargs)

        executor._do_generate_and_send = fake_do
        await executor.generate_and_send_image_async(
            prompt="raw",
            unified_msg_origin="test:private:1",
            images_data=[],
            aspect_ratio="16:9",
            resolution="不指定",
            target_canvas=dict(target),
            size_sources=dict(sources),
            image_count=1,
            task_id="t1",
        )
        self.assertEqual(clean_kwargs[0]["target_canvas"], target)
        self.assertEqual(do_kwargs[0]["target_canvas"], target)
        self.assertEqual(record.target_canvas, target)
        params = self._payload(
            aspect_ratio="16:9",
            resolution="不指定",
            size_sources=sources,
            target_canvas=target,
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (1344, 768))

    async def test_14b_cleaner_request_payload_contains_target_canvas(self):
        target = {
            "width": 1344,
            "height": 768,
            "aspect_ratio": "7:4",
            "orientation": "landscape",
        }
        calls: list[dict] = []
        cleaner = NAIPromptCleaner(_fake_cleaner_config())
        with patch(
            "astrbot_plugin_image_generation.core.generation."
            "nai_prompt_cleaner.aiohttp.ClientSession",
            _queue_aiohttp([{"text": _api_text()}], calls),
        ):
            result = await cleaner.clean("raw", target_canvas=target)
        self.assertFalse(result.error)
        payload = json.loads(calls[0]["body"]["messages"][1]["content"])
        self.assertEqual(payload["target_canvas"], target)

    async def test_15_page_submission_keeps_explicit_landscape_over_default(self):
        from astrbot_plugin_image_generation.core.api.submission import (
            submit_image_generation,
        )

        helper = PageAndLlmEntryTests("runTest")
        plugin, _ = helper._page_plugin()
        plugin.config_manager.default_resolution = "832×1216"
        result = await submit_image_generation(
            plugin,
            prompt="窗边微笑",
            unified_msg_origin="test:private:1",
            aspect_ratio="16:9",
        )
        self.assertTrue(result.ok, result.message)
        kwargs = plugin.created[-1]
        self.assertEqual(kwargs["aspect_ratio"], "16:9")
        self.assertEqual(kwargs["resolution"], "832×1216")
        self.assertEqual(kwargs["size_sources"]["aspect_ratio"], "user")
        self.assertEqual(kwargs["size_sources"]["resolution"], "global")
        canvas, error = resolve_novelai_canvas(
            aspect_ratio=kwargs["aspect_ratio"],
            resolution=kwargs["resolution"],
            size_sources=kwargs["size_sources"],
        )
        self.assertIsNone(error)
        self.assertEqual((canvas.width, canvas.height), (1344, 768))

    def test_16_command_explicit_ratio_and_source_inference(self):
        from astrbot_plugin_image_generation.core.generation.options import (
            parse_generation_options,
        )

        options = parse_generation_options("女孩站在窗边 画幅 16:9")
        self.assertIsNone(options.error)
        self.assertEqual(options.aspect_ratio, "16:9")
        sources = infer_size_sources(
            aspect_ratio=options.aspect_ratio or "",
            resolution="832×1216",
            default_aspect_ratio="3:4",
            default_resolution="832×1216",
            matched_presets=[],
            presets={},
            explicit_aspect_ratio=options.aspect_ratio,
            explicit_resolution=options.resolution,
            explicit_source="user",
        )
        self.assertEqual(sources["aspect_ratio"], "user")
        self.assertEqual(sources["resolution"], "global")
        params = self._payload(
            aspect_ratio=options.aspect_ratio or "",
            resolution="832×1216",
            size_sources=sources,
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (1344, 768))

    async def test_17_task_store_and_resume_keep_persisted_canvas(self):
        target = {
            "width": 1344,
            "height": 768,
            "aspect_ratio": "7:4",
            "orientation": "landscape",
        }
        sources = {
            "aspect_ratio": "user",
            "resolution": "global",
            "effective": "user",
        }
        helper = TaskStateTests("runTest")
        record = helper._record(
            [],
            aspect_ratio="16:9",
            resolution="不指定",
            target_canvas=dict(target),
            size_sources=dict(sources),
        )
        store = GenerationTaskStore(None)
        restored = store.record_from_dict(store.record_to_dict(record))
        self.assertEqual(restored.target_canvas, target)
        self.assertEqual(restored.size_sources, sources)

        clean_targets = []

        class Cleaner:
            def is_enabled(self):
                return True

            async def clean(self, *args, **kwargs):
                clean_targets.append(kwargs.get("target_canvas"))
                return NAIPromptCleanResult(positive="clean p", negative="clean n")

        executor_helper = ExecutorCleanerTests("runTest")
        executor = executor_helper._executor(Cleaner(), restored)

        async def fake_do(*args, **kwargs):
            return None

        executor._do_generate_and_send = fake_do
        await executor.generate_and_send_image_async(
            prompt="raw",
            unified_msg_origin="test:private:1",
            images_data=[],
            aspect_ratio="16:9",
            resolution="不指定",
            size_sources=dict(sources),
            image_count=1,
            task_id="t1",
        )
        self.assertEqual(clean_targets, [target])

    async def test_18_user_session_switch_and_llm_override_denied(self):
        nai="novelai/nai-diffusion-5-full"
        gpt="example/gpt-image-2.5-sunburst"
        for session, legacy, expected in ((nai,None,nai),(nai,gpt,nai),(None,nai,gpt),(gpt,nai,gpt)):
            with self.subTest(session=session, legacy=legacy):
                result, captured = await self._call_tool(
                    message="画她全身站着", prompt="全身", global_model=gpt,
                    session_model=session, model=legacy,
                )
                self.assertEqual(result,"captured")
                self.assertEqual(captured["bound_model_key"],expected)
                self.assertEqual(captured["bound_adapter_type"],AdapterType.NOVELAI if expected==nai else AdapterType.OPENAI)
                self.assertNotIn("model",captured)
                if expected==nai:
                    self.assertNotIn("构图：纵向取景",captured["prompt"])
                    self.assertNotIn("构图：横向展开",captured["prompt"])
                else:
                    self.assertNotIn("构图：纵向取景",captured["prompt"])
                    self.assertIn("全身",captured["prompt"])

    async def test_19_gpt_fullbody_intent_remains_without_boilerplate(self):
        result, captured = await self._call_tool(
            message="画她全身站着",
            prompt="全身",
            global_model="example/gpt-image-2.5-sunburst",
        )
        self.assertEqual(result, "captured")
        self.assertNotIn("构图：纵向取景", captured["prompt"])
        self.assertIn("全身", captured["prompt"])

    def _creation_plugin(self):
        from astrbot_plugin_image_generation.main import ImageGenerationPlugin

        created: list[dict] = []
        reserved: list[tuple] = []

        class Usage:
            def reserve_task(self, *args, **kwargs):
                reserved.append((args, kwargs))
                return "", {}, False

            def record_request_timestamp(self, *args, **kwargs):
                return None

        class Tasks:
            def create_generation_task(self, coro_factory, **kwargs):
                created.append(kwargs)
                return SimpleNamespace(task_id=kwargs.get("task_id"))

        class FakePlugin:
            task_manager = Tasks()
            usage_manager = Usage()

            def normalize_image_count(self, count):
                return max(1, int(count or 1))

            def get_generator_for_session(self, umo, explicit_model=None):
                return _FakeNaiGenerator(), "novelai/nai-diffusion-5-full"

            def prepare_generation_model(self, umo=None, requested_model=None):
                return _FakeNaiGenerator(), "novelai/nai-diffusion-5-full"

            def _stage_task_reference_images(self, task_id, images_data):
                return []

            def _handle_generation_task_terminal(self, record):
                return None

        return ImageGenerationPlugin, FakePlugin(), created, reserved

    def test_20_create_generation_task_persists_resolved_canvas(self):
        method, plugin, created, reserved = self._creation_plugin()
        record = method.create_generation_task(
            plugin,
            task_id="canvas-create",
            source="指令",
            prompt="raw prompt",
            images_data=None,
            unified_msg_origin="test:private:1",
            aspect_ratio="16:9",
            resolution="832×1216",
            size_sources={"aspect_ratio": "llm", "resolution": "global"},
            image_count=1,
            is_usage_limit_admin=False,
            model="novelai/nai-diffusion-5-full",
        )
        self.assertEqual(record.task_id, "canvas-create")
        self.assertEqual(len(reserved), 1)
        self.assertEqual(reserved[0][0], ("canvas-create", "test:private:1", 1))
        self.assertEqual(len(created), 1)
        kwargs = created[0]
        self.assertEqual(
            kwargs["target_canvas"],
            {
                "width": 1344,
                "height": 768,
                "aspect_ratio": "7:4",
                "orientation": "landscape",
            },
        )
        self.assertEqual(kwargs["size_sources"]["effective"], "llm")

    def test_21_create_generation_task_rejects_conflict_before_quota_or_task(self):
        from astrbot_plugin_image_generation.core.tasks.models import (
            GenerationTaskCreationError,
        )

        method, plugin, created, reserved = self._creation_plugin()
        with self.assertRaises(GenerationTaskCreationError) as ctx:
            method.create_generation_task(
                plugin,
                task_id="canvas-conflict",
                source="指令",
                prompt="raw prompt",
                images_data=None,
                unified_msg_origin="test:private:1",
                aspect_ratio="16:9",
                resolution="832×1216",
                size_sources={"aspect_ratio": "user", "resolution": "user"},
                image_count=1,
                is_usage_limit_admin=False,
                model="novelai/nai-diffusion-5-full",
            )
        self.assertEqual(ctx.exception.code, "invalid_canvas")
        self.assertIn("冲突", str(ctx.exception))
        self.assertEqual(created, [])
        self.assertEqual(reserved, [])

    def test_22_recommended_canvases_are_legal_and_prompt_has_canvas_protocol(self):
        from astrbot_plugin_image_generation.core.shared.resolution import (
            NOVELAI_ASPECT_CANVASES,
            validate_novelai_pixel_size,
        )

        for ratio, (width, height) in NOVELAI_ASPECT_CANVASES.items():
            self.assertIsNone(validate_novelai_pixel_size(width, height), ratio)
        self.assertEqual(NOVELAI_ASPECT_CANVASES["3:4"], (832, 1216))
        self.assertEqual(NOVELAI_ASPECT_CANVASES["3:2"], (1216, 832))
        self.assertEqual(NOVELAI_ASPECT_CANVASES["1:1"], (1024, 1024))
        self.assertEqual(NOVELAI_ASPECT_CANVASES["16:9"], (1344, 768))
        self.assertEqual(NOVELAI_ASPECT_CANVASES["9:16"], (768, 1344))
        prompt = (
            Path(__file__).resolve().parents[1]
            / "core"
            / "prompts"
            / "nai_prompt_adapter.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("target_canvas：已经确定的最终输出画布", prompt)
        self.assertIn("### 3.1 target_canvas 最终画布约束", prompt)
        self.assertIn("不得反向修改最终分辨率", prompt)
        self.assertIn("已经确定的最终输出画布", prompt)

    async def test_23_non_nai_keeps_legacy_size_handling_and_gpt_image_2k_size(self):
        from astrbot_plugin_image_generation.adapter.openai_adapter import (
            OpenAIAdapter,
        )

        result, captured = await self._call_tool(
            message="画图：横图，2K",
            prompt="窗边微笑的女孩",
            aspect_ratio="16:9",
            resolution="2K",
            global_model="example/gpt-image-2.6",
        )
        self.assertEqual(result, "captured")
        self.assertEqual(captured["aspect_ratio"], "16:9")
        self.assertEqual(captured["resolution"], "2K")
        self.assertEqual(captured["size_sources"], {})
        openai_adapter = OpenAIAdapter(
            AdapterConfig(
                type=AdapterType.OPENAI,
                name="openai",
                base_url="https://api.openai.com/v1",
                api_keys=["unit-test-key-not-real"],
                model="gpt-image-2.6",
                available_models=["gpt-image-2.6"],
                capability_options={
                    "text_to_image": True,
                    "image_to_image": True,
                    "aspect_ratio": True,
                    "resolution": True,
                },
                extra={},
            )
        )
        payload = openai_adapter._build_payload(
            GenerationRequest(
                prompt="窗边微笑的女孩",
                aspect_ratio=captured["aspect_ratio"],
                resolution=captured["resolution"],
            )
        )
        self.assertEqual(payload["size"], "2048x1152")

        # GPT / non-NAI must also keep old defaults/omission handling and must
        # not interpret "横图" via the NAI-only user-message fallback.
        result, captured = await self._call_tool(
            message="画图：横图，2K",
            prompt="窗边微笑的女孩",
            global_model="example/gpt-image-2.6",
        )
        self.assertEqual(result, "captured")
        self.assertEqual(captured["aspect_ratio"], "3:4")
        self.assertEqual(captured["resolution"], "不指定")

    async def test_24_raw_message_fallback_ignores_ref_time_negation(self):
        intent, error = detect_explicit_canvas_request("参考图832×1216，生成横图")
        self.assertIsNone(error)
        self.assertIsNone(intent["resolution"])
        self.assertIsNone(intent["aspect_ratio"])
        self.assertEqual(intent["orientation"], "landscape")

        intent, error = detect_explicit_canvas_request("不要832×1216，生成横图")
        self.assertIsNone(error)
        self.assertIsNone(intent["resolution"])
        self.assertEqual(intent["orientation"], "landscape")

        intent, error = detect_explicit_canvas_request("画9:16时的夕阳")
        self.assertIsNone(error)
        self.assertIsNone(intent["aspect_ratio"])
        self.assertIsNone(intent["resolution"])
        self.assertIsNone(intent["orientation"])

        # No LLM size: only the unambiguous orientation survives the fallback.
        for message in ("参考图832×1216，生成横图", "不要832×1216，生成横图"):
            with self.subTest(message=message):
                result, captured = await self._call_tool(
                    message=message,
                    prompt="窗边微笑的女孩",
                )
                self.assertEqual(result, "captured")
                self.assertEqual(captured["aspect_ratio"], "3:2")
                self.assertEqual(captured["size_sources"]["aspect_ratio"], "user")
                params = self._payload(
                    aspect_ratio=captured["aspect_ratio"],
                    resolution=captured["resolution"],
                    size_sources=captured["size_sources"],
                )["parameters"]
                self.assertEqual((params["width"], params["height"]), (1216, 832))

        # The time phrase is not a size request: default 3:4 remains.
        result, captured = await self._call_tool(
            message="画9:16时的夕阳",
            prompt="窗边微笑的女孩",
        )
        self.assertEqual(result, "captured")
        self.assertEqual(captured["aspect_ratio"], "3:4")
        params = self._payload(
            aspect_ratio=captured["aspect_ratio"],
            resolution=captured["resolution"],
            size_sources=captured["size_sources"],
        )["parameters"]
        self.assertEqual((params["width"], params["height"]), (832, 1216))

        # If the LLM already picked a valid structured ratio, an ambiguous
        # raw-message size mention must not override it.
        for message in (
            "参考图832×1216，生成横图",
            "不要832×1216，生成横图",
            "画9:16时的夕阳",
        ):
            with self.subTest(llm_choice=message):
                result, captured = await self._call_tool(
                    message=message,
                    prompt="窗边微笑的女孩",
                    aspect_ratio="16:9",
                )
                self.assertEqual(result, "captured")
                self.assertEqual(captured["aspect_ratio"], "16:9")
                self.assertEqual(captured["size_sources"]["aspect_ratio"], "llm")
                params = self._payload(
                    aspect_ratio=captured["aspect_ratio"],
                    resolution=captured["resolution"],
                    size_sources=captured["size_sources"],
                )["parameters"]
                self.assertEqual((params["width"], params["height"]), (1344, 768))

    async def test_25_ratio_match_checks_orientation_before_tolerance(self):
        canvas, error = resolve_novelai_canvas(
            aspect_ratio="1:1",
            resolution="1024×960",
            size_sources={"aspect_ratio": "user", "resolution": "user"},
        )
        self.assertIsNone(canvas)
        self.assertIn("冲突", error or "")
        with self.assertRaises(ValueError):
            self._payload(
                aspect_ratio="1:1",
                resolution="1024×960",
                size_sources={"aspect_ratio": "user", "resolution": "user"},
            )

        # Same-direction tolerance still works for a legal square canvas.
        canvas, error = resolve_novelai_canvas(
            aspect_ratio="1:1",
            resolution="960×960",
            size_sources={"aspect_ratio": "user", "resolution": "user"},
        )
        self.assertIsNone(error)
        self.assertEqual((canvas.width, canvas.height), (960, 960))


if __name__ == "__main__":
    unittest.main()
