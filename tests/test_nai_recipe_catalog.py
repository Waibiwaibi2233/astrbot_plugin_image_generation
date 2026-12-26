"""Public recipe workflow tests. All data is synthetic and offline."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from astrbot_plugin_image_generation.core.generation.image_planner import _nai_recipe_system, validate_plan
from astrbot_plugin_image_generation.core.generation.nai_prompt_cleaner import render_recipe_cleaner_system
from astrbot_plugin_image_generation.core.shared import nai_recipe_catalog as catalog
from astrbot_plugin_image_generation.core.shared.nai_v5_tokenizer import get_nai_v5_token_counter, NAI_V5_FULL_TOKEN_LIMIT
from astrbot_plugin_image_generation.core.shared.nai_clean_context import build_nai_clean_context

class RecipeTests(unittest.TestCase):
    def tearDown(self):
        catalog.load_recipes.cache_clear()

    def test_public_default_is_generic_and_valid(self):
        rows=catalog.load_recipes()
        self.assertEqual(len(rows),9)
        counter=get_nai_v5_token_counter()
        for rid,r in rows.items():
            with self.subTest(rid=rid):
                self.assertNotIn("artist:",r["positive"])
                p,n=catalog.assemble_recipe("1girl, standing, blue coat","blurry",r)
                for side in (p,n):
                    self.assertIsNone(catalog.validate_recipe_emphasis(side))
                    self.assertLessEqual(counter.count(side),NAI_V5_FULL_TOKEN_LIMIT)
        self.assertEqual(len(catalog.render_recipe_index().splitlines()),9)

    def test_user_catalog_override(self):
        with tempfile.TemporaryDirectory() as td:
            local=Path(td)/"recipes.json"
            local.write_text(json.dumps({"recipes":[{"recipe_id":"P001","title":"Local","source_model":"v5","tags":["水彩"],"positive":"watercolor","negative":"blurry"}]}))
            with patch.object(catalog,"LOCAL_RECIPE_PATH",local):
                catalog.load_recipes.cache_clear()
                self.assertEqual(catalog.recipe_for("P001")["positive"],"watercolor")
                self.assertEqual(catalog.fallback_recipe("水彩"),"P001")

    def test_invalid_local_catalog_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            local=Path(td)/"recipes.json"
            local.write_text("[]")
            with patch.object(catalog,"LOCAL_RECIPE_PATH",local):
                catalog.load_recipes.cache_clear()
                with self.assertRaises(ValueError):catalog.load_recipes()

    def test_numeric_suffix_and_text_are_preserved(self):
        src="1.6::year 2026::, 1.15::fine lines::, Text: 2026::"
        fixed=catalog.stabilize_numeric_suffix_weights(src)
        self.assertIn("1.6::year 2026 ::",fixed)
        self.assertTrue(fixed.endswith("Text: 2026::"))
        self.assertEqual(catalog._parts(src.split("Text:")[0]),catalog._parts(fixed.split("Text:")[0]))

    def test_composition_retains_recipe_weights_and_deduplicates(self):
        r={"positive":"1.3::lineart::, masterpiece, 2::masterpiece::, no text","negative":"text, blurry"}
        p,n=catalog.assemble_recipe("lineart, blue coat, text, Text: HELLO","text, blurry, extra fingers",r)
        self.assertEqual(p.count("lineart"),1)
        self.assertEqual(p.count("masterpiece"),2)
        self.assertNotIn("no text",p)
        self.assertTrue(p.endswith("Text: HELLO"))
        self.assertNotIn("text",n)
        self.assertEqual(n.count("blurry"),1)

    def test_recipe_in_plan_and_context(self):
        p=validate_plan({"preset":None,"aspect_ratio":"2:3","style":None,"recipe_id":"P002","framing":"bust"},nai=True,presets=[],subject="other",recipe_mode=True)
        self.assertEqual(p["recipe_id"],"P002")
        self.assertNotIn("artist_categories",p)
        ctx=build_nai_clean_context(recipe_id="P002",recipe_selection_source="planned")
        self.assertEqual(ctx["recipe_id"],"P002")
        self.assertIn("配方索引",_nai_recipe_system())
        self.assertNotIn("P153",_nai_recipe_system())

    def test_compact_system_uses_public_source(self):
        src=Path(__file__).resolve().parents[1]/"core/prompts/nai_prompt_adapter.txt"
        original=src.read_text()
        rendered=render_recipe_cleaner_system(original)
        self.assertLess(len(rendered),len(original)//2)
        self.assertIn("recipe",rendered)
        self.assertIn("Text:",rendered)
        self.assertNotIn("{{NAI_ARTIST_PLAN_RULES}}",rendered)
