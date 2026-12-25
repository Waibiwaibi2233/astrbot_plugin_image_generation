import unittest
from astrbot_plugin_image_generation.core.shared.nai_artist_pool import CATALOG_PATH as LEGACY_CATALOG_PATH
from astrbot_plugin_image_generation.core.generation.nai_art_direction import (
    strip_upstream_art_bundle, normalize_cleaner_upstream, tested_artist_notes as _tested_artist_notes,
    candidate_facet_mismatches, preserve_explicit_adult_age,
)
from astrbot_plugin_image_generation.core.shared.nai_artist_pool import make_artist_plan

STACK="green wool coat, game cg, detailed illustration, refined anime illustration, glossy highlights, high complexity, ceramic cup"

class QualitySourceTests(unittest.TestCase):
    def test_cleaner_uses_specific_art_decisions_without_style_lock(self):
        from pathlib import Path
        prompt = (Path(__file__).resolve().parents[1] / "core/prompts/nai_prompt_adapter.txt").read_text()
        for phrase in ("不为了高级感自动混搭", "可用画外光", "保留中间调",
                       "身体重心、接触点和支撑关系", "简单需求不强行填满所有模块",
                       "用户明确要求的强光、光泽、三维、金属或湿润质感不弱化",
                       "不限制用户指定组合", "不以长词串代替", "画师已建立表现手法时"):
            self.assertIn(phrase, prompt)

    def test_known_auto_bundle_reduced_without_subject_loss(self):
        clean, removed = strip_upstream_art_bundle(STACK, "画一张成年女性在温室喝茶的高完成度插画")
        self.assertEqual(clean, "green wool coat, ceramic cup")
        self.assertIn("game cg", removed)
        self.assertIn("refined anime illustration", removed)

    def test_specific_user_visual_intent_and_references_protected(self):
        for msg in ("我要商业CG和电影光感", "跟上一张一样", "三渲二", "画风参考之前的", "清线水彩画", "改图", "和上次一样来张", "照旧再拍一张", "沿用之前的画法"):
            self.assertEqual(strip_upstream_art_bundle(STACK,msg),(STACK,[]))
        for opts in ({"has_reference":True},{"style_preset":"水光质感"}):
            self.assertEqual(strip_upstream_art_bundle(STACK,"画一张高完成度插画",**opts),(STACK,[]))
        self.assertEqual(strip_upstream_art_bundle("1.2::"+STACK+"::","画一张高完成度插画"),("1.2::"+STACK+"::",[]))

    def test_exact_span_preserves_persona_user_and_locked(self):
        user="成年女性在温室端杯子，暖色光线"
        sources=[{"source":"persona","text":"blue hair","order":1},{"source":"upstream","text":STACK,"order":2},{"source":"user_message","text":user,"order":3}]
        prompt="blue hair\n"+STACK
        changed, ns, removed=normalize_cleaner_upstream(prompt,sources,references=None,style_preset=None,locked_tags=["game cg"])
        self.assertIn("blue hair",changed)
        self.assertIn("game cg",changed)
        self.assertIn("glossy highlights",changed) # light explicitly requested
        self.assertNotIn("detailed illustration",changed)
        self.assertEqual(ns[2]["text"],user)
        self.assertEqual(sources[1]["text"],STACK)
        self.assertEqual(normalize_cleaner_upstream(prompt+"\n"+STACK,sources,references=None,style_preset=None,locked_tags=None)[0],prompt+"\n"+STACK)

    def test_truncated_source_not_rewritten(self):
        long = STACK + ", " + "x" * (4000 - len(STACK) - 2)
        full = long + "untruncated tail"
        sources=[{"source":"upstream","text":long},{"source":"user_message","text":"画一张女性在温室的插画"}]
        self.assertEqual(normalize_cleaner_upstream(full,sources,references=None,style_preset=None,locked_tags=None),(full,sources,[]))

    def test_chinese_stock_prefix_is_not_the_users_art_direction(self):
        scene = "高品质游戏CG质感二次元插画，精致细腻的细节，电影级光影渲染，华丽的材质表现，成年银发女性，白色开衫，坐在书店"
        result, removed = strip_upstream_art_bundle(scene, "画个成年银发女性在书店看书")
        self.assertEqual(result, "成年银发女性，白色开衫，坐在书店")
        self.assertEqual(len(removed), 4)
        self.assertEqual(strip_upstream_art_bundle(scene, "要游戏CG质感的插画"), (scene, []))

    def test_ordinary_adult_is_not_automatically_mature_age(self):
        src=[{"source":"upstream","text":"成年女性"},
             {"source":"user_message","text":"成年女性，蓝眼睛，温柔微笑"}]
        old="1girl, solo, adult, mature female, 1.2::artist:synthetic focus::, blue eyes"
        self.assertEqual(preserve_explicit_adult_age(old,src),"1girl, solo, adult, adult woman, 1.2::artist:synthetic focus::, blue eyes")
        self.assertEqual(preserve_explicit_adult_age("adult woman, mature female",src),"adult woman")
        self.assertEqual(preserve_explicit_adult_age("1.2::mature female::, adult",src),"1.2::mature female::, adult")
        self.assertEqual(preserve_explicit_adult_age(old,[src[0],{"source":"user_message","text":"成年女性，成熟气质"}]),old)
        self.assertEqual(preserve_explicit_adult_age(old,src,references=[{"type":"character"}]),old)
        self.assertEqual(preserve_explicit_adult_age(old,[{"source":"user","text":"mature female"}]),old)
        self.assertEqual(preserve_explicit_adult_age(old,src,locked_tags=["mature female"]),old)

    def test_mismatch_notes_are_known_axes_only(self):
        plan={"character_style":{"eyes":["natural"],"face":["soft"]},"candidates":[
            {"tag":"artist:synthetic style one","character_facets":{"eyes":["slender"],"face":["defined"]}},
            {"tag":"artist:known","character_facets":{"eyes":["natural"]}},
            {"tag":"artist:unknown"},
        ]}
        self.assertEqual(candidate_facet_mismatches(plan),{"artist:synthetic style one":["eyes","face"]})
        self.assertEqual(candidate_facet_mismatches({"candidates":plan["candidates"]}),{})

    @unittest.skip("historical artist-selection runtime retired; recipe integration tested separately")
    def test_notes_only_for_sampled_candidates_not_ranking(self):
        p=make_artist_plan(categories=["D"])
        notes=_tested_artist_notes(p)
        self.assertLessEqual(set(notes),{c["tag"] for c in p["candidates"]})
        self.assertEqual(_tested_artist_notes({"candidates":[{"tag":"artist:synthetic note one"},{"tag":"artist:fake"}]}),{})

if __name__=="__main__": unittest.main()
