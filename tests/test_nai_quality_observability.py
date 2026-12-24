"""Offline regression for fixed NAI sampling, reference normalization and diagnostics."""
import io
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from astrbot_plugin_image_generation.adapter import novelai_adapter as module
from astrbot_plugin_image_generation.adapter.novelai_adapter import NovelAIAdapter
from astrbot_plugin_image_generation.core.shared.nai_sampling import novelai_sampling_settings
from astrbot_plugin_image_generation.core.shared.types import AdapterConfig, AdapterType, GenerationRequest
from astrbot_plugin_image_generation.core.page.payload import PagePayloadMixin
from astrbot_plugin_image_generation.core.tasks.models import GenerationTaskRecord


def png(size=(832, 1216), seed=None):
    buffer = io.BytesIO()
    meta = PngImagePlugin.PngInfo()
    if seed is not None:
        meta.add_text("Comment", json.dumps({"seed": seed, "secret": "test-sentinel"}))
    Image.new("RGB", size, "blue").save(buffer, format="PNG", pnginfo=meta)
    return buffer.getvalue()


class FixedSamplingAndResponses(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.adapter = NovelAIAdapter(AdapterConfig(type=AdapterType.NOVELAI,
            name="test", base_url="https://nai.invalid/ai/generate-image",
            api_keys=["test-key"], model="nai-diffusion-5-full", extra={"nai_cfg": 9}))

    def test_fixed_sampling_ignores_optional_provider_cfg(self):
        expected = {"steps": 28, "scale": 6.0, "sampler": "k_euler_ancestral", "noise_schedule": "karras"}
        self.assertEqual(novelai_sampling_settings(), expected)
        p = self.adapter._build_payload(GenerationRequest(prompt="anime landscape", resolution="832x1216"))
        self.assertEqual({k:p["parameters"][k] for k in expected}, expected)

    def test_matching_bucket_png_preserved_non_png_normalized(self):
        p = png()
        self.assertEqual(self.adapter._prepare_v5_reference_image(p), p)
        buf = io.BytesIO()
        Image.new("RGB", (832, 1216), "blue").save(buf, format="JPEG")
        prepared = self.adapter._prepare_v5_reference_image(buf.getvalue())
        with Image.open(io.BytesIO(prepared)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (832,1216))

    def test_exif_orientation_is_respected(self):
        buf = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (1216,832), "orange").save(buf, format="JPEG", exif=exif)
        for prepared in (self.adapter._prepare_v5_reference_image(buf.getvalue()),
                         self.adapter._prepare_img2img_source(buf.getvalue(),832,1216)):
            with Image.open(io.BytesIO(prepared)) as image:
                self.assertEqual(image.format,"PNG")
                self.assertEqual(image.size,(832,1216))
                self.assertEqual(image.getexif().get(274,1),1)

    def test_corrupt_and_oversize_response_not_success(self):
        good=png((128,128))
        self.assertEqual(self.adapter._extract_png_images(good),[good])
        self.assertEqual(self.adapter._extract_png_images(module.PNG_SIGNATURE+b"truncated"),[])
        self.assertEqual(self.adapter._extract_png_images(good[:40]),[])
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
            z.writestr("meta.txt",b"x"*10000)
            z.writestr("bad.png",module.PNG_SIGNATURE+b"broken")
            z.writestr("large.png",b"x"*10000)
            z.writestr("ok.png",good)
        with patch.object(module,"NAI_MAX_PNG_BYTES",1024):
            self.assertEqual(self.adapter._extract_png_images(buf.getvalue()),[good])

    async def test_response_body_limit(self):
        async def chunks(_):
            yield b"abc"; yield b"def"
        response=SimpleNamespace(content=SimpleNamespace(iter_chunked=chunks))
        self.assertEqual(await self.adapter._read_limited_response(response),b"abcdef")
        with patch.object(module,"NAI_MAX_RESPONSE_BYTES",5):
            with self.assertRaisesRegex(ValueError,"大小限制"):
                await self.adapter._read_limited_response(response)

    def test_nan_img2img_strength_falls_back(self):
        self.adapter.config.extra["img2img_strength"]="nan"
        self.assertEqual(self.adapter._img2img_strength(),0.55)


class DashboardDiagnostics(unittest.TestCase):
    def test_only_task_details_expose_nai_metadata(self):
        record = GenerationTaskRecord(task_id="test",source="test",unified_msg_origin="test",
            prompt_summary="landscape",reference_image_count=0,requested_count=1,
            aspect_ratio="2:3",resolution="832x1216",prompt="landscape",
            cleaned_prompt="landscape, artist:synthetic fixture",cleaned_negative_prompt="blur",
            nai_clean_status="cleaned",nai_cleaner_meta={"sampling":novelai_sampling_settings(),"secret":"test-sentinel"})
        record.nai_clean_context={"artist_plan":{"categories":[{"id":"E","label":"CG"}],
            "primary_category":"","candidates":[{"tag":"artist:synthetic fixture","category":"E"}]}}
        h=PagePayloadMixin()
        summary=h._page_task_payload(record)
        self.assertNotIn("cleaned_negative_prompt",summary)
        self.assertNotIn("nai_sampling",summary)
        details=h._page_task_payload(record,include_detail=True)
        self.assertEqual(details["cleaned_negative_prompt"],"blur")
        self.assertEqual(details["nai_sampling"],novelai_sampling_settings())
        self.assertEqual(details["nai_artist_summary"]["selected_artists"],["artist:synthetic fixture"])
        self.assertEqual(details["nai_artist_summary"]["candidate_count"],1)
        self.assertNotIn("test-sentinel",json.dumps(details))
        record.nai_clean_status="pending"
        record.model="openai/gpt-image"
        self.assertNotIn("cleaned_negative_prompt",h._page_task_payload(record,include_detail=True))
        record.model="provider/nai-diffusion-5-full"
        self.assertIn("cleaned_negative_prompt",h._page_task_payload(record,include_detail=True))

    def test_active_built_dashboard_contains_diagnostics(self):
        root=Path(__file__).resolve().parents[1]/"views/dashboard"
        index=(root/"index.html").read_text()
        scripts=re.findall(r'src="\./(assets/[^"]+\.js)"',index)
        self.assertEqual(len(scripts),1)
        bundle=(root/scripts[0]).read_text()
        for field in ("cleaned_negative_prompt","nai_sampling","nai_artist_summary","nai_seed"):
            self.assertIn(field,bundle)

    def test_seed_metadata_only_when_actual_png_has_valid_seed(self):
        h=PagePayloadMixin()
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"image.png"
            h._result_image_path=lambda *_:path
            path.write_bytes(png((128,128),0))
            self.assertEqual(h._page_nai_image_seed(None,1),0)
            path.write_bytes(png((128,128),3003))
            self.assertEqual(h._page_nai_image_seed(None,1),3003)
            path.write_bytes(png((128,128),-1))
            self.assertIsNone(h._page_nai_image_seed(None,1))
            path.write_bytes(png((128,128)))
            self.assertIsNone(h._page_nai_image_seed(None,1))
            path.write_bytes(b"not image")
            self.assertIsNone(h._page_nai_image_seed(None,1))


if __name__ == "__main__":
    unittest.main()
