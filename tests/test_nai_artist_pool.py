"""Offline tests for the artist pool. Runs without AstrBot or provider credentials."""
from __future__ import annotations

import ast
import re
from astrbot_plugin_image_generation.core.generation import nai_art_direction as art_direction
import json
import re
import sys
import tempfile
import types
from dataclasses import dataclass, field
from typing import Any
import importlib.util
import random
import unittest
from unittest.mock import patch
import copy
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("nai_artist_pool", ROOT / "core/shared/nai_artist_pool.py")
pool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pool)
REAL_LOAD_CATALOG = pool.load_catalog
REAL_READ_CATALOG = pool._read_catalog

def fixture_catalog():
    groups = copy.deepcopy(REAL_READ_CATALOG()[0])
    for code, group in groups.items():
        group["tags"] = [f"artist:synthetic fixture {code} {i}" for i in range(60)]
    return groups

def mock_catalog(test):
    p = patch.object(pool, "_read_catalog", side_effect=lambda path=None: (fixture_catalog(), {}, 5) if path is None else REAL_READ_CATALOG(path))
    # Existing tests call load_catalog() with the default path; the runtime loader calls _read_catalog() directly.
    q = patch.object(pool, "load_catalog", side_effect=lambda path=None: fixture_catalog() if path is None else REAL_READ_CATALOG(path)[0])
    p.start(); q.start()
    test.addCleanup(p.stop); test.addCleanup(q.stop)


class ArtistPoolTests(unittest.TestCase):
    def setUp(self):
        mock_catalog(self)

    def plan(self, **kwargs):
        return pool.make_artist_plan(rng=random.Random(42), **kwargs)

    def test_catalog(self):
        catalog = REAL_LOAD_CATALOG()
        self.assertEqual(list(catalog), list("ABCDEFGHIJKLMNO"))
        self.assertEqual(pool.CATEGORY_IDS, tuple("ABCDEFGHIJKLMNO"))
        members = [t for g in catalog.values() for t in g["tags"]]
        self.assertEqual(members, [])
        self.assertEqual(REAL_READ_CATALOG()[1:], ({}, 13))
        self.assertTrue(all(len(group["tags"]) == len(set(group["tags"])) for group in catalog.values()))

    def test_empty_public_catalog_works_without_artists(self):
        groups = REAL_LOAD_CATALOG()
        for group in groups.values():
            group["tags"] = []
        with patch.object(pool, "_read_catalog", return_value=(groups, {}, 5)):
            for categories in (None, ["M"], ["C", "E", "H"]):
                plan = pool.make_artist_plan(categories=categories)
                self.assertEqual(plan["candidates"], [])
                self.assertEqual(pool.validate_artist_plan(plan), plan)
                self.assertIsNone(pool.validate_output_artists("anime scenery", plan))
            plan = pool.make_artist_plan(explicit_prompt="artist:user specified")
            self.assertIsNone(pool.validate_output_artists("artist:user specified, anime scenery", plan))

    def test_select_three_categories(self):
        plan = self.plan(categories=["C", "E", "H"], count=3)
        self.assertEqual(len(plan["candidates"]), 30)
        self.assertEqual({x["category"] for x in plan["candidates"]}, {"C", "E", "H"})
        self.assertEqual(len({x["tag"] for x in plan["candidates"]}), 30)
        self.assertEqual(pool.validate_artist_plan(plan), plan)
        tags = [x["tag"] for x in plan["candidates"]]
        self.assertIsNone(pool.validate_output_artists(f"1.1::{tags[0]}::, {tags[4]}, {tags[8]}", plan))

    def test_randomness(self):
        p1 = self.plan(categories=["C"])
        p2 = pool.make_artist_plan(categories=["C"], rng=random.Random(43))
        self.assertNotEqual(p1["candidates"], p2["candidates"])
        self.assertEqual(len(p1["candidates"]), 16)

    def test_two_category_quota_24(self):
        plan = self.plan(categories=["C", "E"])
        self.assertEqual(len(plan["candidates"]), 24)
        for code in ["C", "E"]:
            self.assertEqual(sum(x["category"] == code for x in plan["candidates"]), 12)
        self.assertEqual(len({x["tag"] for x in plan["candidates"]}), 24)

    def test_fallback_fifteen_categories_stays_within_30(self):
        # 15 categories fall back to 30 // 15 = 2 per category, total 30.
        original = pool.CATEGORY_IDS
        categories = tuple("ABCDEFGHIJKLMNO")
        synthetic = {
            c: {"label": c, "tags": [f"artist:test {c}{i}" for i in range(40)]}
            for c in categories
        }
        try:
            pool.CATEGORY_IDS = categories
            plan = pool.make_artist_plan(catalog=synthetic, rng=random.Random(1))
            self.assertEqual(len(plan["candidates"]), 30)
            for c in categories:
                self.assertEqual(sum(x["category"] == c for x in plan["candidates"]), 2)
        finally:
            pool.CATEGORY_IDS = original

    def test_cooldown_when_enough_alternatives(self):
        catalog = pool.load_catalog()
        recent = catalog["C"]["tags"][:25]
        plan = self.plan(categories=["C"], recent=recent)
        self.assertFalse(set(recent) & {x["tag"] for x in plan["candidates"]})

    def test_small_category_never_exhausts_or_fails(self):
        catalog = pool.load_catalog()
        catalog["G"]["tags"] = ["artist:small category one", "artist:small category two"]
        recent = catalog["G"]["tags"]
        plan = self.plan(categories=["G"], recent=recent, catalog=catalog)
        self.assertEqual({x["tag"] for x in plan["candidates"]}, set(recent))

    def test_empty_category_is_valid_but_yields_no_candidates(self):
        catalog = pool.load_catalog()
        catalog["M"]["tags"] = []
        plan = self.plan(categories=["M"], catalog=catalog)
        self.assertEqual(plan["candidates"], [])

    def test_missing_and_bad_categories_balanced(self):
        catalog = pool.load_catalog()
        catalog["M"]["tags"] = []
        plan = self.plan(categories=["unknown"], catalog=catalog)
        per = {}
        for item in plan["candidates"]:
            per[item["category"]] = per.get(item["category"], 0) + 1
        self.assertTrue(all(n <= 2 for n in per.values()))
        self.assertIn("E", per)
        self.assertNotIn("M", per)
        self.assertLessEqual(len(plan["candidates"]), 28)
        self.assertLessEqual(len(plan["candidates"]), 30)
        self.assertEqual(pool.normalize_categories(["A", "a", "C", "F", "G"]), ["A", "C", "F"])
        self.assertEqual(pool.normalize_categories(["a", "O", "M", "B"]), ["A", "O", "M"])
        self.assertEqual(pool.normalize_categories(["J", "P", "O"]), ["J", "O"])

    def test_no_artist_requested(self):
        plan = self.plan(categories=["E"], count=0)
        self.assertEqual(plan["candidates"], [])
        self.assertIsNone(pool.validate_output_artists("anime forest, trees", plan))
        self.assertIsNotNone(pool.validate_output_artists("artist:synthetic unavailable", plan))

    def test_explicit_custom_artist_preserved(self):
        plan = self.plan(categories=["E"], count=0, explicit_prompt="0.7::artist:example artist (custom)::, scenery")
        self.assertEqual(plan["explicit_artists"], ["artist:example artist (custom)"])
        self.assertIsNone(pool.validate_output_artists("0.8::artist:example artist (custom)::", plan))

    def test_reject_unknown_and_too_many(self):
        plan = self.plan(categories=["E"])
        self.assertIsNotNone(pool.validate_output_artists("artist:unknown-not-in-catalog", plan))
        self.assertIsNone(pool.validate_output_artists(", ".join(x["tag"] for x in plan["candidates"][:8]), plan))
        self.assertIsNotNone(pool.validate_output_artists(", ".join(x["tag"] for x in plan["candidates"][:9]), plan))

    def test_max_count_and_explicit_artists_in_total_limit(self):
        self.assertEqual(pool.normalize_count(8), 8)
        self.assertEqual(pool.normalize_count(5), 5)
        self.assertIsNone(pool.normalize_count(9))
        self.assertEqual(pool.normalize_categories(["A", "B", "C", "D"]), ["A", "B", "C"])
        plan = self.plan(categories=["E"], count=8, explicit_prompt="artist:example")
        first_seven = [x["tag"] for x in plan["candidates"][:7]]
        self.assertIsNone(pool.validate_output_artists(", ".join(["artist:example", *first_seven]), plan))
        self.assertIsNotNone(pool.validate_output_artists(", ".join(["artist:example", *first_seven, plan["candidates"][7]["tag"]]), plan))
        with self.assertRaises(ValueError):
            self.plan(explicit_prompt=", ".join(f"artist:test {i}" for i in range(9)))

    def test_runtime_artist_limit_has_no_old_three_artist_clauses(self):
        prompt = (ROOT / "core/prompts/nai_prompt_adapter.txt").read_text()
        result = pool.render_candidate_prompt(prompt)
        self.assertNotIn("0～3 位画师", result)
        self.assertNotIn("0～5 位画师", result)
        self.assertIn("0～8", result)
        self.assertIn("不设常规数量", result)
        self.assertNotIn(pool.ARTIST_LIMIT_MARKER, result)

    def test_required_artist_missing_and_literal_text(self):
        plan = self.plan(categories=["E"], explicit_prompt="artist:test name")
        self.assertIsNotNone(pool.validate_output_artists("landscape", plan))
        self.assertIsNotNone(pool.validate_output_artists("landscape, Text: artist:test name", plan))
        self.assertIsNone(pool.validate_output_artists("artist:test name, landscape, Text: artist:another", plan))

    def test_short_categories_redistribute_without_unrelated_style(self):
        catalog = pool.load_catalog()
        catalog["E"]["tags"] = [f"artist:large category {i}" for i in range(35)]
        catalog["G"]["tags"] = ["artist:small one", "artist:small two"]
        catalog["M"]["tags"] = []
        plan = self.plan(categories=["E", "G", "M"], catalog=catalog)
        self.assertEqual(len(plan["candidates"]), 30)
        self.assertEqual({x["category"] for x in plan["candidates"]}, {"E", "G"})
        self.assertEqual(len({x["tag"] for x in plan["candidates"]}), 30)
        self.assertEqual(len(self.plan(categories=["G", "M"], catalog=catalog)["candidates"]), 2)
        self.assertEqual(self.plan(categories=["M"], catalog=catalog)["candidates"], [])

    def test_emphasis_valid(self):
        for text in (
            "1.3::window light::, 0.5::clouds::, -2.5::flat color::",
            "{{{{rain ::, [clouds], layered shading",
            "artist:sample (name), {clouds}, [trees]",
            "0::haze::, 6::sunlight::, .5::rocks::",
            r"literal \{, literal \[, Text: {A|B :: 2",
            "1.3::window light:: | 0.8::blue jacket::",
        ):
            with self.subTest(text=text):
                self.assertIsNone(pool.validate_prompt_emphasis(text))

    def test_emphasis_invalid(self):
        for text in (
            "1.3::window light, scenery", "{clouds", "[trees",
            "1.2.3::clouds::", "NaN::clouds::", "inf::clouds::",
            "1e999::clouds::", "1.3::clouds | window",
        ):
            with self.subTest(text=text):
                self.assertIsNotNone(pool.validate_prompt_emphasis(text))

    def test_runtime_schema_and_prompt_use_the_same_fifteen_categories(self):
        catalog = pool.load_catalog()
        tools_source = (ROOT / "core/llm/tools.py").read_text(encoding="utf-8")
        prompt = (ROOT / "core/prompts/nai_prompt_adapter.txt").read_text(encoding="utf-8")
        self.assertIn(
            "from ..shared.nai_artist_pool import CATEGORY_IDS, MAX_ARTISTS, MAX_CATEGORIES",
            tools_source,
        )
        self.assertIn('"enum": list(CATEGORY_IDS)', tools_source)
        self.assertIn('"maxItems": MAX_CATEGORIES', tools_source)
        for label in (
            "A动画赛璐璐", "B清新日系日常", "C清透唯美细线", "D柔和渐变与光泽",
            "E高精度商业游戏CG", "F动漫厚涂与绘画感", "G水彩淡彩与传统媒介",
            "H电影感与强光影", "I幻想与华丽设计", "J现代图形化与强配色",
            "K漫画与清线同人", "L动漫半写实／2.5D", "M风格化3D／精细动漫NPR／三渲二",
            "N精致角色立绘", "O环境概念艺术",
        ):
            self.assertIn(label, tools_source)
        self.assertNotIn("J柔和厚涂/渐变光泽", tools_source)
        self.assertEqual(pool.MAX_CATEGORIES, 3)
        self.assertEqual(pool.MAX_ARTISTS, 8)
        section = prompt.split("### 8.2", 1)[1].split("### 8.3", 1)[0]
        self.assertIn(pool.ARTIST_PLAN_MARKER, section)
        self.assertNotIn("artist:", section)
        rendered = pool.render_candidate_prompt(prompt)
        self.assertIn("A～O 共15类", rendered)
        self.assertIn("artist_plan 是上游和程序已完成的本次候选计划", rendered)
        self.assertIn("在本次已提供的候选内按需选择", rendered)
        self.assertNotIn(pool.ARTIST_PLAN_MARKER, rendered)
        self.assertEqual(len(catalog), 15)

    def test_history_same_sender_and_scope_only(self):
        def r(id, tag, sender="u", scope="s", **kw):
            d = dict(task_id=id, sender_id=sender, unified_msg_origin=scope, status="succeeded",
                     nai_clean_status="cleaned", result_count=1, cleaned_prompt=tag)
            d.update(kw)
            return NS(**d)
        records = [
            r("now", "artist:a"), r("wrong-user", "artist:b", sender="other"),
            r("wrong-room", "artist:c", scope="other"),
            r("gpt", "artist:d", nai_clean_status=""), r("failed", "artist:e", status="failed"),
            r("first", "artist:f"), r("second", "artist:g"),
            r("third", "artist:h"), r("fourth", "artist:i"), r("fifth", "artist:j"),
            r("sixth", "artist:k"),
        ]
        tm = NS(list_generation_tasks=lambda **_: records)
        self.assertEqual(pool.recent_artists(tm, records[0]), [f"artist:{x}" for x in "fghij"])
        self.assertEqual(pool.recent_artists(tm, NS(unified_msg_origin="s")), [])

    def test_persisted_plan_rejects_corruption(self):
        plan = self.plan(categories=["E"])
        plan["candidates"][0]["tag"] = "artist:fake"
        with self.assertRaises(ValueError):
            pool.validate_artist_plan(plan)

    def test_normalize_character_style(self):
        style = pool.normalize_character_style({
            "eyes": ["Round", "slender", 7, "round", "unrecognized"],
            "face": " soft ", "presentation": ["gentle", "cute", "<not-a-label>"],
            "extra": "unsupported",
        })
        self.assertEqual(style, {"eyes": ["round", "slender"], "face": ["soft"],
                                 "presentation": ["cute", "gentle"]})
        self.assertEqual(pool.normalize_character_style("cute"), {})
        self.assertEqual(pool.normalize_character_style({"eyes": {}, "face": ["unknown"]}), {})

    def test_facet_catalog_backward_compatibility(self):
        catalog = {"version": 3, "categories": pool.load_catalog(),
                   "character_facets": {"artist:irrelevant": {"eyes": ["round"]}}}
        tag = catalog["categories"]["C"]["tags"][0]
        catalog["character_facets"][tag] = {"eyes": ["Round", "natural", "invalid"], "face": [],
                                             "confidence": "single_sample"}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "catalog.json"
            path.write_text(json.dumps(catalog))
            groups, facets, version = pool._read_catalog(path)
            self.assertEqual(version, 3)
            self.assertEqual(facets, {tag: {"eyes": ["round", "natural"]}})
            self.assertEqual(groups, pool.load_catalog(path))
            catalog.pop("character_facets")
            catalog["version"] = 2
            path.write_text(json.dumps(catalog))
            self.assertEqual(pool.load_character_facets(path), {})

    def test_facet_soft_matching_and_cooldown(self):
        groups = {c: {"label": c, "tags": []} for c in pool.CATEGORY_IDS}
        tags = [f"artist:synthetic {i}" for i in range(40)]
        groups["E"]["tags"] = tags
        facets = {tag: {"eyes": ["round"], "face": ["soft"]} for tag in tags[:20]}
        facets.update({tag: {"eyes": ["slender"]} for tag in tags[20:30]})
        plan = self.plan(categories=["E"], catalog=groups, character_facets=facets,
                         character_style={"eyes": ["round"], "face": ["soft"]},
                         character_style_source="explicit")
        chosen = {item["tag"] for item in plan["candidates"]}
        self.assertEqual(len(chosen), 16)
        self.assertGreaterEqual(len(chosen & set(tags[:20])), 12)
        self.assertTrue(all("character_facets" in item for item in plan["candidates"]
                            if item["tag"] in facets))
        self.assertEqual(plan["character_style"], {"eyes": ["round"], "face": ["soft"]})
        self.assertEqual(plan["character_style_source"], "explicit")
        # Prefer fresh, even if all matches are recent; unknown/mismatched sample
        # profiles are not hard excluded.
        cooled = self.plan(categories=["E"], catalog=groups, character_facets=facets,
                           character_style={"eyes": ["round"]}, recent=tags[:20])
        self.assertFalse(set(tags[:20]) & {item["tag"] for item in cooled["candidates"]})
        self.assertEqual(len(cooled["candidates"]), 16)
        blocked = self.plan(categories=["E"], catalog=groups, character_facets=facets,
                            character_style={"eyes": ["round"]}, count=0,
                            explicit_prompt=tags[1])
        self.assertEqual(blocked["candidates"], [])
        self.assertEqual(blocked["explicit_artists"], [tags[1]])

    def test_facet_partial_matching_and_randomness(self):
        groups = {c: {"label": c, "tags": []} for c in pool.CATEGORY_IDS}
        tags = [f"artist:synthetic {i}" for i in range(40)]
        groups["C"]["tags"] = tags
        facets = {tag: {"eyes": ["round", "natural"], "face": ["soft"]} for tag in tags[:20]}
        facets.update({tag: {"eyes": ["round"]} for tag in tags[20:30]})
        opts = dict(categories=["C"], catalog=groups, character_facets=facets,
                    character_style={"eyes": ["round", "natural"], "face": ["soft"]},
                    character_style_source="explicit")
        a = pool.make_artist_plan(rng=random.Random(10), **opts)
        b = pool.make_artist_plan(rng=random.Random(11), **opts)
        self.assertGreaterEqual(sum(item["tag"] in tags[:20] for item in a["candidates"]), 12)
        self.assertNotEqual(a["candidates"], b["candidates"])
        self.assertEqual(pool._facet_score(tags[0], {"eyes": ["round", "natural"]}, facets), 1)

    def test_preference_source_budget_and_random_broader_slots(self):
        class NoShuffle:
            def shuffle(self, tags):
                pass

        unrelated = [f"artist:unrelated {i}" for i in range(24)]
        matching = [f"artist:matching {i}" for i in range(24)]
        facets = {tag: {"eyes": ["round"]} for tag in matching}
        for quota in (16, 12, 10, 2):
            for source, expected in (("explicit", 3 * quota // 4), ("inferred", quota // 2)):
                with self.subTest(quota=quota, source=source):
                    deck = pool._rank_fresh_tags(unrelated + matching, quota,
                                                {"eyes": ["round"]}, facets, NoShuffle(),
                                                source=source)
                    self.assertEqual(sum(tag in matching for tag in deck[:quota]), expected)
            random_deck = pool._rank_fresh_tags(unrelated + matching, quota, {}, facets,
                                               NoShuffle(), source="explicit")
            self.assertEqual(random_deck, unrelated + matching)
            # Matching artists remain eligible for every broader random slot.
            all_matching = pool._rank_fresh_tags(matching[:quota], quota,
                                                {"eyes": ["round"]}, facets, NoShuffle(),
                                                source="inferred")
            self.assertEqual(set(all_matching), set(matching[:quota]))

    def test_preference_source_default_no_style_and_persisted_plans(self):
        self.assertEqual(pool.normalize_character_style_source(" EXPLICIT "), "explicit")
        for bad in ("mixed", None, "", True, {"source": "explicit"}, "other"):
            self.assertEqual(pool.normalize_character_style_source(bad), "inferred")
        inferred = self.plan(categories=["C"], character_style={"eyes": ["round"]})
        self.assertEqual(inferred["character_style_source"], "inferred")
        self.assertEqual(pool.validate_artist_plan(inferred), inferred)
        legacy = dict(inferred)
        legacy.pop("character_style_source")
        self.assertEqual(pool.validate_artist_plan(legacy), legacy)
        invalid = dict(inferred, character_style_source={"source": "explicit"})
        self.assertEqual(pool.validate_artist_plan(invalid), inferred)
        baseline = self.plan(categories=["C"])
        self.assertEqual(self.plan(categories=["C"], character_style_source="explicit"), baseline)
        self.assertNotIn("character_style_source", baseline)

    def test_primary_category_quotas_and_invalid_fallback(self):
        catalog = {c: {"label": c, "tags": [f"artist:sample {c}{i}" for i in range(40)]}
                   for c in pool.CATEGORY_IDS}
        for categories, primary, expected in [
            (["C", "E"], "E", {"C": 8, "E": 16}),
            (["C", "E", "F"], "E", {"C": 7, "E": 16, "F": 7}),
        ]:
            plan = self.plan(categories=categories, primary_category=primary, catalog=catalog)
            self.assertEqual(plan["primary_category"], primary)
            self.assertEqual({c: sum(x["category"] == c for x in plan["candidates"]) for c in categories},
                             expected)
            for invalid in (None, "D", 5, []):
                self.assertEqual(self.plan(categories=categories, primary_category=invalid, catalog=catalog),
                                 self.plan(categories=categories, catalog=catalog))
        for categories, primary in [(["A"], "A"), (None, "A"), (["A", "A"], "A")]:
            self.assertEqual(self.plan(categories=categories, primary_category=primary, catalog=catalog),
                             self.plan(categories=categories, catalog=catalog))
        self.assertEqual(pool.normalize_primary_category(" e ", ["C", "E"]), "E")

    def test_main_pool_overlap_is_soft_and_never_duplicates(self):
        class NoShuffle:
            def shuffle(self, tags):
                pass
        groups = {c: {"label": c, "tags": []} for c in pool.CATEGORY_IDS}
        shared = [f"artist:shared {i}" for i in range(12)]
        main_only = [f"artist:main {i}" for i in range(32)]
        aux_only = [f"artist:aux {i}" for i in range(32)]
        groups["A"]["tags"] = main_only + shared
        groups["B"]["tags"] = aux_only + shared
        plan = pool.make_artist_plan(categories=["B", "A"], primary_category="A",
                                     catalog=groups, rng=NoShuffle())
        self.assertEqual(len(plan["candidates"]), 24)
        expected = set(shared[:8])
        self.assertEqual({x["tag"] for x in plan["candidates"] if x["tag"] in shared}, expected)
        self.assertEqual(len({x["tag"] for x in plan["candidates"]}), 24)
        self.assertEqual([x["matched_categories"] for x in plan["candidates"] if x["tag"] in shared],
                         [["B", "A"]] * 8)
        self.assertTrue(all(x["category"] == "A" for x in plan["candidates"] if x["tag"] in shared))
        self.assertTrue(all("matched_categories" not in x for x in plan["candidates"] if x["tag"] not in shared))
        with patch.object(pool, "_read_catalog", return_value=(groups, {}, 2)):
            self.assertEqual(pool.validate_artist_plan(plan), plan)

    def test_overlap_breaks_facet_ties_only_inside_preferred_slots(self):
        class NoShuffle:
            def shuffle(self, tags):
                pass
        broad = [f"artist:unrelated {i}" for i in range(24)]
        stronger = [f"artist:both {i}" for i in range(16)]
        overlap = [f"artist:both overlap {i}" for i in range(8)]
        weaker_overlap = [f"artist:one overlap {i}" for i in range(12)]
        facets = {t: {"eyes": ["round"], "face": ["soft"]} for t in stronger + overlap}
        facets.update({t: {"eyes": ["round"]} for t in weaker_overlap})
        pref = {"eyes": ["round"], "face": ["soft"]}
        for source, slots in [("explicit", 12), ("inferred", 8)]:
            ranked = pool._rank_fresh_tags(broad + weaker_overlap + stronger + overlap,
                                          16, pref, facets, NoShuffle(), source=source,
                                          overlaps=set(overlap + weaker_overlap))
            self.assertEqual(ranked[:8], overlap)
            self.assertEqual(ranked[8:slots], stronger[:slots-8])
            self.assertEqual(ranked[slots:16], broad[:16-slots])
            self.assertFalse(set(weaker_overlap) & set(ranked[:16]))

    def test_primary_sparse_cooldown_and_count_zero(self):
        groups = {c: {"label": c, "tags": []} for c in pool.CATEGORY_IDS}
        recent = [f"artist:main old {i}" for i in range(5)]
        groups["A"]["tags"] = ["artist:main fresh", *recent]
        groups["B"]["tags"] = [f"artist:aux fresh {i}" for i in range(30)]
        groups["C"]["tags"] = ["artist:unrelated"]
        plan = self.plan(categories=["B", "A"], primary_category="A", catalog=groups, recent=recent)
        self.assertEqual(len(plan["candidates"]), 24)
        self.assertFalse(set(recent) & {x["tag"] for x in plan["candidates"]})
        self.assertEqual(sum(x["category"] == "A" for x in plan["candidates"]), 1)
        groups["B"]["tags"] = groups["B"]["tags"][:5]
        sparse = self.plan(categories=["B", "A"], primary_category="A", catalog=groups, recent=recent)
        self.assertEqual(len(sparse["candidates"]), 11)
        self.assertEqual({x["category"] for x in sparse["candidates"]}, {"A", "B"})
        zero = self.plan(categories=["B", "A"], primary_category="A", count=0,
                         catalog=groups, explicit_prompt="artist:custom")
        self.assertEqual(zero["explicit_artists"], ["artist:custom"])
        self.assertEqual(zero["candidates"], [])
        self.assertEqual(zero["primary_category"], "A")
        self.assertIsNone(pool.validate_output_artists("forest, artist:custom", zero))

    def test_primary_snapshot_recovery_and_validation(self):
        tag = "artist:sample overlap"
        groups = {c: {"label": c, "tags": []} for c in pool.CATEGORY_IDS}
        groups["A"]["tags"] = [tag]
        groups["B"]["tags"] = [tag]
        with patch.object(pool, "_read_catalog", return_value=(groups, {}, 4)):
            plan = self.plan(categories=["A", "B"], primary_category="A")
            self.assertEqual(pool.validate_artist_plan(plan), plan)
            invalid = dict(plan, primary_category="E")
            repaired = pool.validate_artist_plan(invalid)
            self.assertNotIn("primary_category", repaired)
            self.assertNotIn("matched_categories", repaired["candidates"][0])
            bad_overlap = dict(plan, candidates=[dict(plan["candidates"][0], matched_categories=["A", "C"])])
            with self.assertRaises(ValueError):
                pool.validate_artist_plan(bad_overlap)
        groups["A"]["tags"] = []
        groups["B"]["tags"] = []
        groups["C"]["tags"] = [tag]
        with patch.object(pool, "_read_catalog", return_value=(groups, {}, 5)):
            self.assertEqual(pool.validate_artist_plan(plan), plan)
            self.assertEqual(pool.validate_artist_plan(pool.validate_artist_plan(plan)), plan)

    def test_current_membership_validation_and_legacy_plan_migration(self):
        catalog = {c: {"label": c, "tags": []} for c in pool.CATEGORY_IDS}
        tag = "artist:sample moved"
        catalog["F"]["tags"] = [tag]
        old = {"categories": [{"id": "E", "label": "E"}],
               "candidates": [{"tag": tag, "category": "E"}],
               "explicit_artists": [], "desired_count": 2}
        with patch.object(pool, "_read_catalog", return_value=(catalog, {}, 3)):
            self.assertEqual(pool.validate_artist_plan(old), old)
            versioned = dict(old, catalog_version=2)
            self.assertEqual(pool.validate_artist_plan(versioned), versioned)
            self.assertEqual(pool.validate_artist_plan(pool.validate_artist_plan(versioned)), versioned)
            self.assertIsNone(pool.validate_output_artists(f"landscape, {tag}", old))
            with self.assertRaises(ValueError):
                pool.validate_artist_plan(dict(old, catalog_version=3))
            with self.assertRaises(ValueError):
                pool.validate_artist_plan(dict(old, candidates=[{"tag": "artist:fake", "category": "E"}]))
            with self.assertRaises(ValueError):
                pool.validate_artist_plan(dict(old, candidates=[{"tag": tag, "category": "F"}]))
            with self.assertRaises(ValueError):
                pool.validate_artist_plan(dict(old, catalog_version=4))

    def test_runtime_replaces_only_artist_section(self):
        source = ("## 2. global rules\n### 8.2 bank\n" + pool.ARTIST_PLAN_MARKER
                  + "\n### 8.3 rules\nmax " + pool.ARTIST_LIMIT_MARKER + "\n## 15. schema")
        result = pool.render_candidate_prompt(source)
        self.assertIn("## 2. global rules", result)
        self.assertIn("## 15. schema", result)
        self.assertIn("artist_plan", result)
        self.assertIn("max 8", result)
        self.assertNotIn("artist:synthetic unavailable", result)
        with self.assertRaises(ValueError):
            pool.render_candidate_prompt("missing marker")

    def test_context_keeps_plan_across_reference_metadata_refresh(self):
        source = ROOT / "core/shared/nai_clean_context.py"
        tree = ast.parse(source.read_text())
        ns = {"Any": Any, "re": re, "normalize_categories": pool.normalize_categories,
              "normalize_count": pool.normalize_count,
              "normalize_character_style": pool.normalize_character_style,
              "normalize_character_style_source": pool.normalize_character_style_source,
              "normalize_primary_category": pool.normalize_primary_category,
              "CHARACTER_REFERENCE_CAPTION": "character", "CHARACTER_REFERENCE_STRENGTH": 1.5}
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign))]
        exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])),
                     str(source), "exec"), ns)
        plan = self.plan(categories=["E", "F"])
        context = ns["build_nai_clean_context"](artist_categories=["E", "F"], artist_count=2,
            artist_primary_category="F",
            artist_character_style={"eyes": ["round"], "presentation": ["gentle"]},
            artist_character_style_source="explicit", artist_plan=plan)
        refreshed = ns["add_reference_metadata"](context, generator=NS(), image_count=1, reference_mode="nai_precise")
        self.assertEqual(refreshed["artist_categories"], ["E", "F"])
        self.assertEqual(refreshed["artist_primary_category"], "F")
        self.assertNotIn("artist_primary_category",
                         ns["build_nai_clean_context"](artist_categories=["E", "F"],
                                                       artist_primary_category="A"))
        self.assertEqual(refreshed["artist_count"], 2)
        self.assertEqual(refreshed["artist_character_style"], {"eyes": ["round"], "presentation": ["gentle"]})
        self.assertEqual(refreshed["artist_character_style_source"], "explicit")
        self.assertEqual(ns["build_nai_clean_context"](artist_character_style={"eyes": ["round"]})[
            "artist_character_style_source"], "inferred")
        self.assertNotIn("artist_character_style_source",
                         ns["build_nai_clean_context"](artist_character_style_source="explicit"))
        self.assertEqual(refreshed["artist_plan"], plan)
        self.assertEqual(refreshed["references"][0]["caption"], "character")

    def test_new_tools_only_metadata_for_nai(self):
        source = (ROOT / "core/llm/tools.py").read_text()
        ast.parse(source)
        self.assertIn('artist_categories=kwargs.get("artist_categories") if _is_novelai else None', source)
        self.assertIn('artist_primary_category=kwargs.get("artist_primary_category") if _is_novelai else None', source)
        self.assertIn('artist_count=kwargs.get("artist_count") if _is_novelai else None', source)
        self.assertIn('artist_character_style=kwargs.get("artist_character_style") if _is_novelai else None', source)
        self.assertIn('artist_character_style_source=kwargs.get("artist_character_style_source") if _is_novelai else None', source)

    def test_runtime_integration_has_stable_plan_and_validates_before_return(self):
        executor = (ROOT / "core/generation/executor.py").read_text()
        cleaner = (ROOT / "core/generation/nai_prompt_cleaner.py").read_text()
        ast.parse(executor); ast.parse(cleaner)
        self.assertLess(executor.index('clean_context["artist_plan"] = artist_plan'),
                        executor.index('nai_cleaned = await self.nai_prompt_cleaner.clean('))
        self.assertIn('persisted_artist_plan = (getattr(record, "nai_clean_context", None) or {}).get("artist_plan")', executor)
        self.assertIn('user_payload["artist_plan"] = artist_plan', cleaner)
        self.assertIn('validate_output_artists(result.positive, validation_plan)', cleaner)


class CleanerRequestTests(unittest.IsolatedAsyncioTestCase):
    """Run actual cleaner class, substituting only imports, tokenizer and transport."""

    def setUp(self):
        mock_catalog(self)

    def load_cleaner(self, template, token_counts=None):
        mod = types.ModuleType("_test_artist_cleaner")
        sys.modules[mod.__name__] = mod
        self.addCleanup(sys.modules.pop, mod.__name__, None)
        def counter(_):
            return next(token_counts) if token_counts is not None else 10
        ns = mod.__dict__
        ns.update(
            Any=Any, dataclass=dataclass, field=field, Path=Path, json=json,
            logger=NS(info=lambda *a: None, warning=lambda *a: None),
            DEFAULT_NAI_CLEANER_ENABLED=True, DEFAULT_NAI_CLEANER_MODEL="deepseek-flash",
            DEFAULT_NAI_CLEANER_MAX_TOKENS=32768, DEFAULT_NAI_CLEANER_REASONING_EFFORT="high",
            DEFAULT_NAI_CLEANER_RESPONSE_FORMAT="json_object", NAI_V5_FULL_TOKEN_LIMIT=1471,
            NAI_CLEANER_MAX_COMPRESSION_RETRIES=1, NAI_CLEANER_PROMPT_PATH=template,
            NAIV5TokenizerUnavailable=RuntimeError,
            get_nai_v5_token_counter=lambda: NS(count=counter),
            build_nai_clean_context=lambda **kw: {},
            safe_log_text=lambda value, *_: str(value),
            render_candidate_prompt=pool.render_candidate_prompt,
            validate_artist_plan=pool.validate_artist_plan,
            validate_output_artists=pool.validate_output_artists,
            extract_artist_tags=pool.extract_artist_tags,
            validate_prompt_emphasis=pool.validate_prompt_emphasis,
            visual_prompt=pool.visual_prompt, re=re, nai_artist_pool=pool,
            normalize_cleaner_upstream=art_direction.normalize_cleaner_upstream,
            tested_artist_notes=art_direction.tested_artist_notes,
            candidate_facet_mismatches=art_direction.candidate_facet_mismatches,
            preserve_explicit_adult_age=art_direction.preserve_explicit_adult_age,
        )
        tree = ast.parse((ROOT / "core/generation/nai_prompt_cleaner.py").read_text())
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        # Never execute or instantiate HTTP implementation in an offline test.
        for cls in classes:
            cls.body = [n for n in cls.body if not (isinstance(n, ast.AsyncFunctionDef) and n.name == "_post_chat")]
        visual_helpers = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in {"_simple_active_tags", "validate_visual_conflicts", "validate_tested_artist_weight"}) or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {"_CONFLICT_MEDIA", "_SIMPLE_WEIGHT"} for t in n.targets))]
        exec(compile(ast.Module(body=visual_helpers + classes, type_ignores=[]), "actual_cleaner_source", "exec"), ns)
        return ns["NAIPromptCleaner"](NS(_get_config_section=lambda _: {"enabled": True, "api_key": "TEST_ONLY"}))

    def template(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = Path(tmp.name) / "prompt.txt"
        p.write_text('## 2. general ACG\n### 8.2 artists\n' + pool.ARTIST_PLAN_MARKER
                     + '\n### 8.3 selection\nmax ' + pool.ARTIST_LIMIT_MARKER + '\n## 15. JSON')
        return p

    def response(self, positive):
        return json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(
            {"positive": positive, "negative": "blurry", "warnings": []}
        )}}]})

    async def test_empty_catalog_cleaner_generates_general_prompt(self):
        cleaner = self.load_cleaner(self.template())
        empty = REAL_LOAD_CATALOG()
        for group in empty.values():
            group["tags"] = []
        calls = []
        async def mock(endpoint, key, body, timeout, **kw):
            calls.append(body)
            return self.response("anime scenery, window light, watercolor (medium)"), None, 0.1
        cleaner._post_chat = mock
        with patch.object(pool, "_read_catalog", return_value=(empty, {}, 5)):
            plan = pool.make_artist_plan(categories=["M", "G"])
            result = await cleaner.clean("scenery", artist_plan=plan)
        self.assertTrue(result.ok)
        self.assertEqual(len(calls), 1)
        self.assertEqual(plan["candidates"], [])

    async def test_one_request_only_and_no_old_prompt(self):
        cleaner = self.load_cleaner(self.template())
        plan = pool.make_artist_plan(categories=["E", "F"], rng=random.Random(42))
        chosen = plan["candidates"][0]["tag"]
        calls = []
        async def mock(endpoint, key, body, timeout, **kw):
            calls.append(body)
            return self.response("anime landscape, " + chosen), None, 0.1
        cleaner._post_chat = mock
        result = await cleaner.clean("sunset over a town", artist_plan=plan)
        self.assertTrue(result.ok)
        self.assertEqual(len(calls), 1)
        self.assertEqual([m["role"] for m in calls[0]["messages"]], ["system", "user"])
        payload = json.loads(calls[0]["messages"][1]["content"])
        self.assertEqual(payload["artist_plan"], plan)
        self.assertNotIn("artist:synthetic unavailable", calls[0]["messages"][0]["content"])
        self.assertNotIn("recent_artists", payload)

    async def test_outside_candidate_output_refused(self):
        cleaner = self.load_cleaner(self.template())
        async def mock(*args, **kwargs):
            return self.response("landscape, artist:unavailable-test"), None, 0.1
        cleaner._post_chat = mock
        result = await cleaner.clean("landscape", artist_plan=pool.make_artist_plan(categories=["E"]))
        self.assertFalse(result.ok)
        self.assertIn("候选库之外", result.error)

    async def test_invalid_emphasis_retries_same_plan_and_then_succeeds(self):
        cleaner = self.load_cleaner(self.template())
        plan = pool.make_artist_plan(categories=["E"], explicit_prompt="artist:sample name")
        outputs = iter(["artist:sample name, 1.3::clouds", "artist:sample name, 1.3::clouds::"])
        calls = []
        async def mock(endpoint, key, body, timeout, **kw):
            calls.append(body)
            return self.response(next(outputs)), None, 0.1
        cleaner._post_chat = mock
        result = await cleaner.clean("artist:sample name, clouds", artist_plan=plan)
        self.assertTrue(result.ok)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["messages"][1], calls[1]["messages"][1])

    async def test_validation_retry_warning_is_not_token_overflow(self):
        cleaner = self.load_cleaner(self.template())
        plan = pool.make_artist_plan(categories=["E"])
        outputs = iter(["1.2::clouds", "clouds"])
        async def mock(*args, **kwargs):
            return self.response(next(outputs)), None, 0.1
        cleaner._post_chat = mock
        result = await cleaner.clean("clouds", artist_plan=plan)
        self.assertTrue(result.ok)
        self.assertEqual(result.attempts, 2)
        self.assertTrue(any("校验重试" in w for w in result.warnings))
        self.assertFalse(any("token 超限" in w for w in result.warnings))

    async def test_missing_required_artist_stops_after_one_retry(self):
        cleaner = self.load_cleaner(self.template())
        plan = pool.make_artist_plan(categories=["E"], explicit_prompt="artist:sample name")
        calls = []
        async def mock(*args, **kwargs):
            calls.append(1)
            return self.response("landscape"), None, 0.1
        cleaner._post_chat = mock
        result = await cleaner.clean("artist:sample name, landscape", artist_plan=plan)
        self.assertFalse(result.ok)
        self.assertIn("遗漏", result.error)
        self.assertEqual(len(calls), 2)

    async def test_legacy_direct_cleaner_keeps_three_fields_and_checks_explicit(self):
        cleaner = self.load_cleaner(self.template())
        calls = []
        async def mock(endpoint, key, body, timeout, **kw):
            calls.append(body)
            return self.response("artist:sample name, text, Text: [A::B"), None, 0.1
        cleaner._post_chat = mock
        result = await cleaner.clean("artist:sample name, text")
        self.assertTrue(result.ok)
        self.assertEqual(set(json.loads(calls[0]["messages"][1]["content"])),
                         {"positive", "negative", "quality_preset"})
        self.assertTrue(result.positive.endswith("Text: [A::B"))

    async def test_validation_and_compression_share_one_retry(self):
        cleaner = self.load_cleaner(self.template(), iter([1500, 10]))
        plan = pool.make_artist_plan(categories=["E"])
        outputs = iter(["1.2::clouds", "clouds"])
        calls = []
        async def mock(*args, **kwargs):
            calls.append(1)
            return self.response(next(outputs)), None, 0.1
        cleaner._post_chat = mock
        result = await cleaner.clean("clouds", artist_plan=plan)
        self.assertFalse(result.ok)
        self.assertEqual(len(calls), 2)

    async def test_bad_negative_emphasis_stops_after_one_retry(self):
        cleaner = self.load_cleaner(self.template())
        plan = pool.make_artist_plan(categories=["E"])
        async def mock(*args, **kwargs):
            response = json.loads(self.response("landscape"))
            content = json.loads(response["choices"][0]["message"]["content"])
            content["negative"] = "1.2::blurry"
            response["choices"][0]["message"]["content"] = json.dumps(content)
            return json.dumps(response), None, 0.1
        cleaner._post_chat = mock
        result = await cleaner.clean("landscape", artist_plan=plan)
        self.assertFalse(result.ok)
        self.assertIn("negative", result.error)
        self.assertEqual(result.attempts, 2)

    async def test_token_compression_reuses_exact_same_plan(self):
        cleaner = self.load_cleaner(self.template(), iter([1500, 10, 10, 10]))
        plan = pool.make_artist_plan(categories=["E", "F"], rng=random.Random(42))
        chosen = plan["candidates"][0]["tag"]
        calls = []
        async def mock(endpoint, key, body, timeout, **kw):
            calls.append(json.loads(body["messages"][1]["content"]))
            return self.response("anime landscape, " + chosen), None, 0.1
        cleaner._post_chat = mock
        result = await cleaner.clean("landscape", artist_plan=plan)
        self.assertTrue(result.ok)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["artist_plan"], calls[1]["artist_plan"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
