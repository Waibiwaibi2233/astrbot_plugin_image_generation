"""Conservative checks of cleaner output, not raw NAI prompts."""
import unittest

from astrbot_plugin_image_generation.core.generation.nai_prompt_cleaner import (
    validate_visual_conflicts,
)
import test_nai_audit_regressions as fixtures


class VisualConflictTests(unittest.TestCase):
    def test_clear_media_and_literal_collisions(self):
        cases = [
            ("1.2::cel shading, flat colors::, portrait", "lowres, flat color"),
            ("watercolor (medium), garden", "1.1::watercolor, bad anatomy::"),
            ("1.3::3d (medium), cel shading::, adult person", "3d render, lowres"),
            ("white background, portrait", "white background, logo"),
            ("monochrome, screentone", "screentone, lowres"),
            ("{artist:sample}, 1.2::watercolor (medium)::", "[watercolor], lowres"),
            ("{watercolor}, garden", "watercolor"),
            ("{sign}, no text, Text: HELLO", "[text], lowres"),
            ("low complexity, flat lighting", "lowres, low complexity"),
            ("sign, no text, Text: HELLO", "lowres"),
            ("sign, text, Text: HELLO", "lowres, text"),
        ]
        for positive, negative in cases:
            with self.subTest(positive=positive):
                self.assertIsNotNone(validate_visual_conflicts(positive, negative))

    def test_deliberately_avoids_guessing(self):
        cases = [
            ("3d render, anime illustration", "photorealistic 3d, lowres"),
            ("cel shading, hard shadows", "harsh cel shading, bad anatomy"),
            ("-1.2::3d render::, watercolor (medium)", "3d render, lowres"),
            ("3d render, stylized anime", "0::3d render::, lowres"),
            ("style, Text: watercolor", "watercolor, lowres"),
            ("1girl, portrait | 2boys, watercolor", "watercolor, lowres"),
            ("-1.2::{{watercolor}}::, anime illustration", "[watercolor], lowres"),
            ("{watercolor, garden", "watercolor"),
            ("white background", "blurry background"),
            ("high complexity, lineart", "low complexity, lowres"),
            ("close-up, round eyes", "lowres, narrow eyes"),
        ]
        for positive, negative in cases:
            with self.subTest(positive=positive):
                self.assertIsNone(validate_visual_conflicts(positive, negative))


class CleanerVisualConflictIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_conflict_uses_existing_retry_then_returns_valid_result(self):
        source = fixtures.CleanerStrictTests()
        bad = fixtures._api_text(positive="1.2::3d render, cel shading::, person",
                                 negative="lowres, 3d (medium)")
        good = fixtures._api_text(positive="1.2::3d render, cel shading::, person",
                                  negative="lowres, bad anatomy")
        result, calls = await source._clean([{"text": bad}, {"text": good}])
        self.assertFalse(result.error)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result.negative, "lowres, bad anatomy")
        self.assertIn("校验重试", calls[1]["body"]["messages"][0]["content"])

    async def test_repeated_conflict_aborts_before_paid_image(self):
        source = fixtures.CleanerStrictTests()
        response = fixtures._api_text(positive="watercolor (medium), park",
                                      negative="watercolor, lowres")
        result, calls = await source._clean([{"text": response}, {"text": response}])
        self.assertTrue(result.error)
        self.assertEqual(len(calls), 2)
        self.assertIn("未发出付费生图请求", result.error)

def test_single_person_framing_conflicts_are_conservative():
    from astrbot_plugin_image_generation.core.generation.nai_prompt_cleaner import validate_visual_conflicts
    for p in ("1girl, solo, close-up, full body", "solo, upper body, full-body", "1girl, cowboy shot, full body", "1boy, bust, full body"):
        assert "景别冲突" in validate_visual_conflicts(p,"lowres")
    for p in ("1girl, solo, portrait, full body", "solo, close-up, -1::full body::", "2girls, close-up, full body", "1girl, 1boy, close-up, full body", "solo, 3girls, close-up, full body",
              "1girl, solo, character sheet, close-up, full body", "1girl, bust, a full body drawing hangs on the wall"):
        assert validate_visual_conflicts(p,"lowres") is None


def test_reproduced_artist_weight_regression(monkeypatch):
    from astrbot_plugin_image_generation.core.shared import nai_artist_pool
    monkeypatch.setattr(nai_artist_pool, "UNWEIGHTED_ARTIST_TAGS", frozenset({"artist:synthetic guarded artist"}))
    from astrbot_plugin_image_generation.core.generation.nai_prompt_cleaner import validate_tested_artist_weight
    plan = {"explicit_artists": []}
    bad = "1.25::artist:synthetic guarded artist::, 1girl, solo"
    assert validate_tested_artist_weight(bad, plan)
    assert validate_tested_artist_weight("1girl, 1.1::artist:synthetic guarded artist, detailed eyes::", plan)
    for good in ("artist:synthetic guarded artist, 1girl", "1.2::artist:someone else::", "0.8::artist:synthetic guarded artist::",
                 "1girl, Text: 1.25::artist:synthetic guarded artist::"):
        assert validate_tested_artist_weight(good, plan) is None
    assert validate_tested_artist_weight(bad, {"explicit_artists": ["artist:synthetic guarded artist"]}) is None
