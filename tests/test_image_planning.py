"""Adapter-planner validation and tool integration, entirely offline."""
import json
import unittest
from astrbot_plugin_image_generation.core.shared.nai_artist_pool import CATALOG_PATH as LEGACY_CATALOG_PATH
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from astrbot_plugin_image_generation.core.generation.image_planner import ImagePlanner, merge_plan, validate_plan
from astrbot_plugin_image_generation.core.llm import tools
from astrbot_plugin_image_generation.core.shared.types import AdapterType
from astrbot_plugin_image_generation.core.shared.nai_artist_pool import make_artist_plan

NAI_PLAN = {
    "preset": None, "aspect_ratio": "16:9", "style": None,
    "artist_categories": ["M", "H"], "artist_primary_category": "M",
    "artist_character_style": {"eyes": ["round"]},
    "artist_character_style_source": "explicit", "artist_count": None,
}
GPT_PLAN = {"preset": "自拍", "aspect_ratio": "3:4", "style": "水光质感"}

class PlanningValidation(unittest.TestCase):
    def test_character_preference_distinct_from_art_categories(self):
        from pathlib import Path
        from astrbot_plugin_image_generation.core.generation import image_planner
        self.assertIn("自然比例的眼形（natural）与柔和脸部轮廓（soft）", image_planner.NAI)
        self.assertIn("artist_categories 与 primary_category 仍由本次艺术方向独立决定", image_planner.NAI)
        self.assertNotIn("自然比例的眼形", image_planner.GPT)
        self.assertIn("优先仅返回这些明确轴，其他轴留空，source=explicit", image_planner.NAI)
        self.assertIn("闭眼或半闭眼不等同细长眼", image_planner.NAI)
        self.assertIn("点状眼、火柴人或不可见眼睛不匹配具体眼形", image_planner.NAI)
        self.assertIn("空对象{}也填 inferred", image_planner.NAI)
        self.assertIn("不因某个美术类别本身就强制启用或停用", image_planner.NAI)
        self.assertIn("严格保留参考人物身份时，如果未指定可映射新人物偏好，返回{}", image_planner.NAI)
        clean = (Path(__file__).resolve().parents[1] / "core/prompts/nai_prompt_adapter.txt").read_text()
        for phrase in ("intricate iris texture", "natural eye reflections", "眼睛闭合或不可见时不写虹膜", "不因默认人物偏好限制美术媒介"):
            self.assertIn(phrase, clean)
        self.assertIn("各方向均可自主选择，不设固定优先级", clean)

    def test_artist_classification_and_no_person(self):
        valid = validate_plan(NAI_PLAN, nai=True, presets=[], subject="other")
        self.assertEqual(valid["artist_categories"], ["M", "H"])
        self.assertEqual(valid["artist_character_style"]["eyes"], ["round"])
        self.assertEqual(validate_plan(NAI_PLAN,nai=True,presets=[],subject="none")["artist_character_style"], {})
        for cats in ([],["A","B","C","D"],["Q"],["M","M"],"M"):
            self.assertIsNone(validate_plan(dict(NAI_PLAN,artist_categories=cats), nai=True,presets=[],subject="other"))

    def test_framing_is_optional_nai_only_and_not_aspect_ratio(self):
        baseline = validate_plan(NAI_PLAN, nai=True, presets=[], subject="other")
        self.assertNotIn("framing", baseline)
        for invalid in (None, {}, 1, "full body", "portrait"):
            self.assertEqual(validate_plan(dict(NAI_PLAN, framing=invalid), nai=True, presets=[], subject="other"), baseline)
        for framing in ("face_closeup", "bust", "waist_up", "knee_up", "full_body", "wide"):
            result=validate_plan(dict(NAI_PLAN,framing=framing),nai=True,presets=[],subject="other")
            self.assertEqual(result["framing"],framing)
            self.assertEqual(result["aspect_ratio"],"16:9")
        self.assertNotIn("framing",validate_plan(dict(GPT_PLAN,framing="bust"),nai=False,presets=["自拍"],subject="self"))

    def test_visual_brief_is_optional_nai_only(self):
        baseline=validate_plan(NAI_PLAN,nai=True,presets=[],subject="other")
        self.assertNotIn("visual_brief",baseline)
        for value in (None, {}, 4, "x"*301, "one\ntwo"):
            plan=validate_plan(dict(NAI_PLAN,visual_brief=value),nai=True,presets=[],subject="other")
            self.assertEqual(plan,baseline)
        brief="主体轮廓与暖窗光之间形成清楚的明暗层次"
        plan=validate_plan(dict(NAI_PLAN,visual_brief=brief),nai=True,presets=[],subject="other")
        self.assertEqual(plan["visual_brief"],brief)
        self.assertNotIn("visual_brief",validate_plan(dict(GPT_PLAN,visual_brief=brief),nai=False,presets=["自拍"],subject="self"))

    def test_structured_visual_brief_normalizes_without_changing_gpt_or_legacy(self):
        brief={"design":"深蓝外套以细银缝线表现剪裁","gesture":"左手举杯、右手插兜","light_color":"冷暖局部映照","setting":"简洁室内"}
        plan=validate_plan(dict(NAI_PLAN,visual_brief=brief),nai=True,presets=[],subject="other")
        self.assertEqual(plan["visual_brief"],"造型：深蓝外套以细银缝线表现剪裁；动作与构图：左手举杯、右手插兜；光色：冷暖局部映照；环境：简洁室内")
        for invalid in ({"design":4},{"design":"x"*121},{"gesture":"one\ntwo"},{"x":"unexpected"}):
            self.assertNotIn("visual_brief",validate_plan(dict(NAI_PLAN,visual_brief=invalid),nai=True,presets=[],subject="other"))
        self.assertNotIn("visual_brief",validate_plan(dict(GPT_PLAN,visual_brief=brief),nai=False,presets=["自拍"],subject="self"))

    def test_optional_appearance_metadata_never_discards_valid_categories(self):
        for bad in (None, {}, [], "bad"):
            with self.subTest(facets=bad):
                plan = validate_plan(dict(NAI_PLAN, artist_character_style=bad,
                                          artist_character_style_source="reference"),
                                     nai=True, presets=[], subject="other")
                self.assertEqual(plan["artist_categories"], ["M", "H"])
                self.assertEqual(plan["artist_character_style"], {})
                self.assertEqual(plan["artist_character_style_source"], "inferred")
        plan = validate_plan(dict(NAI_PLAN, artist_character_style_source="reference"),
                             nai=True, presets=[], subject="other")
        self.assertEqual(plan["artist_character_style"], {"eyes": ["round"]})
        self.assertEqual(plan["artist_character_style_source"], "inferred")

    def test_explicit_style_handles_negation_and_contrast(self):
        from astrbot_plugin_image_generation.core.generation.image_planner import explicit_style
        for text, expected in (
            ("不要水光质感，要柔和2.5D", "柔和 2.5D"),
            ("不想要水光质感", None),
            ("不需要柔和2.5D", None),
            ("水光质感不要，改成手绘厚涂", "手绘厚涂"),
            ("水光质感不是我想要的", None),
            ("不要改成柔和2.5D", None),
            ("不要水光质感改成手绘厚涂", "手绘厚涂"),
            ("改成柔和 2.5d", "柔和 2.5D"),
            ("柔和2.5D或手绘厚涂", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(explicit_style(text), expected)
        self.assertIsNone(merge_plan({}, GPT_PLAN, nai=False,
                                     user_message="不想要水光质感")["style"])

    def test_explicit_and_legacy_choices(self):
        plan = validate_plan(NAI_PLAN,nai=True,presets=[],subject="other")
        merged = merge_plan({"artist_categories":["E"],"artist_character_style":{},"aspect_ratio":"1:1","artist_count":0},plan,nai=True,user_message="方图，不要画师")
        self.assertEqual(merged["aspect_ratio"],"1:1")
        self.assertEqual(merged["artist_categories"],["E"])
        self.assertEqual(merged["artist_character_style"],{})
        self.assertEqual(merged["artist_count"],0)
        merged = merge_plan({"style":"水光质感"},plan,nai=True,user_message="动漫三渲二")
        self.assertIsNone(merged["style"])
        self.assertEqual(merged["artist_categories"],["M","H"])
        self.assertEqual(merge_plan({"style":"水光质感"},plan,nai=True,user_message="水光质感")["style"],"水光质感")
        self.assertIsNone(validate_plan(dict(GPT_PLAN,preset="unknown"),nai=False,presets=["自拍"],subject="self"))
        self.assertIsNone(validate_plan(dict(GPT_PLAN,aspect_ratio="100:1"),nai=False,presets=["自拍"],subject="self"))

class ArtDirectionContractTests(unittest.TestCase):
    def test_quality_does_not_force_medium(self):
        from astrbot_plugin_image_generation.core.generation.image_planner import NAI, GPT
        self.assertIn("美术类别描述主导媒介而非质量等级", NAI)
        self.assertIn("高质量、精致、高级感", NAI)
        self.assertNotIn("美术类别描述主导媒介而非质量等级", GPT)

    def test_cleaner_uses_medium_specific_choices(self):
        from pathlib import Path
        text=(Path(__file__).resolve().parents[1]/"core/prompts/nai_prompt_adapter.txt").read_text()
        self.assertNotIn("1.2::game cg, detailed illustration, refined anime illustration::",text)
        self.assertIn("避免将 game cg、detailed illustration、refined anime illustration、official art 作为默认加权叠组",text)
        self.assertIn("赛璐璐",text)
        self.assertIn("水彩",text)
        self.assertIn("不为每种风格固定补材质词",text)
        self.assertIn("不限制用户指定组合",text)

class PlanningRuntime(unittest.IsolatedAsyncioTestCase):
    async def test_planner_uses_deepseek_connection_and_no_tools(self):
        for nai, body_value in ((True,NAI_PLAN),(False,GPT_PLAN)):
            cfg = {
                "nai_prompt_cleaner": {"enabled": nai, "api_key": "fixture-key", "base_url": "https://fixture.invalid/v1", "model": "nai-text", "reasoning_effort": "high"},
                "prompt_cleaner": {"enabled": False, "api_key": "unused-key", "base_url": "https://unused.invalid/v1", "model": "gpt-text"},
                "gpt_image_planner": {"enabled": False},  # stale prior patch flag is ignored
            }
            cm=NS(presets={"自拍":NS()}, _get_config_section=cfg.get)
            response=NS(status=200,json=AsyncMock(return_value={"choices":[{"message":{"content":json.dumps(body_value)}}]}))
            class AsyncCM:
                def __init__(self,value): self.value=value
                async def __aenter__(self): return self.value
                async def __aexit__(self,*args): pass
            from unittest.mock import Mock
            post=Mock(return_value=AsyncCM(response))
            with patch("astrbot_plugin_image_generation.core.generation.image_planner.aiohttp.ClientSession",return_value=AsyncCM(NS(post=post))):
                result=await ImagePlanner(cm).plan(nai=nai,prompt="a clothed character on a street",user_message="画张图",arguments={"subject":"other"})
            self.assertIsNotNone(result)
            self.assertEqual(post.call_count,1)
            req=post.call_args.kwargs["json"]
            self.assertEqual(req["model"], "nai-text" if nai else "deepseek-flash")
            self.assertEqual(post.call_args.args[0], "https://fixture.invalid/v1/chat/completions")
            self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer fixture-key")
            self.assertNotIn("tools",req)
            self.assertNotIn("fixture-key",json.dumps(req))
            self.assertEqual(len(req["messages"]),2)
            self.assertEqual(req["response_format"], {"type": "json_object"})
            self.assertEqual(req["reasoning_effort"], "low")
            if not nai:
                from astrbot_plugin_image_generation.core.generation.prompt_cleaner import PromptCleaner
                self.assertIsNone(await PromptCleaner(cm, None).clean("a character"))
                self.assertFalse(cfg["prompt_cleaner"]["enabled"])
                self.assertEqual(cfg["prompt_cleaner"]["model"], "gpt-text")

    async def test_personal_camera_preset_list_and_malformed_selection_scope(self):
        from unittest.mock import Mock
        from astrbot_plugin_image_generation.core.generation.image_planner import PERSONAL_CAMERA_PRESETS
        presets = {name:NS() for name in (*PERSONAL_CAMERA_PRESETS,"表情包")}
        cm = NS(presets=presets, _get_config_section=lambda _:{"api_key":"fixture","model":"text"})
        class AsyncCM:
            def __init__(self,value): self.value=value
            async def __aenter__(self): return self.value
            async def __aexit__(self,*args): pass
        for nai in (True,False):
            for subject,persona,allowed in (("self",None,True),("self","示例角色",True),
                    ("self","其他人设",True),("other",None,False),("none",None,False)):
                for chosen in (*PERSONAL_CAMERA_PRESETS,"表情包"):
                    with self.subTest(nai=nai,subject=subject,persona=persona,chosen=chosen):
                        body_value=dict(NAI_PLAN if nai else GPT_PLAN,preset=chosen)
                        response=NS(status=200,json=AsyncMock(return_value={
                            "choices":[{"message":{"content":json.dumps(body_value)}}]}))
                        post=Mock(return_value=AsyncCM(response))
                        arguments={"subject":subject,"persona":persona,"preset":chosen}
                        with patch("astrbot_plugin_image_generation.core.generation.image_planner.aiohttp.ClientSession",
                                   return_value=AsyncCM(NS(post=post))):
                            result=await ImagePlanner(cm).plan(nai=nai,prompt="ordinary portrait",
                                         user_message="画一张普通插画",arguments=arguments)
                        self.assertIsNotNone(result)
                        self.assertEqual(result["preset"],chosen if allowed or chosen=="表情包" else None)
                        self.assertEqual(post.call_count,1)
                        req=post.call_args.kwargs["json"]
                        data=json.loads(req["messages"][1]["content"])
                        self.assertEqual(data["available_camera_presets"],
                            list(presets) if allowed else ["表情包"])
                        if not allowed:
                            self.assertIn("不得选择",req["messages"][0]["content"])
                            if chosen in PERSONAL_CAMERA_PRESETS: self.assertNotIn("preset",data["existing"])
                        self.assertEqual(arguments["preset"],chosen)  # no mutation

    async def test_personal_camera_preset_tool_boundary_for_plan_and_fallback(self):
        for model,adapter,base_plan in (
            ("novelai/nai-diffusion-5-full",AdapterType.NOVELAI,NAI_PLAN),
            ("openai/gpt-image-2.6",AdapterType.OPENAI,GPT_PLAN)):
            for name in ("自拍","他拍","对镜自拍"):
                for subject,persona,allowed in (("self",None,True),("self","其他人设",True),
                                                  ("other",None,False),("none",None,False)):
                    for planned in (True,False):
                        with self.subTest(adapter=adapter,name=name,subject=subject,persona=persona,planned=planned):
                            args=dict(subject=subject,body_scan=True,
                                      message=f"普通插画 {name}",prompt=f"普通插画 {name}")
                            if persona: args["persona"]=persona
                            plan=dict(base_plan,preset=name) if planned else None
                            _,result=await self._call(model,adapter,plan,**args)
                            self.assertEqual(name in result["presets"],allowed)
                            self.assertEqual(f"{name}专用测试预设" in result["prompt"],allowed)
                            if not allowed:self.assertIn(name,result["prompt"])
                            # Explicit legacy parameter must also respect the boundary.
                            _,result=await self._call(model,adapter,plan,preset=f"{name} 测试风格",**args)
                            self.assertEqual(name in result["presets"],allowed)
                            self.assertIn("测试风格",result["presets"])
            for subject in ("self","other","none"):
                with self.subTest(adapter=adapter, subject=subject):
                    _,result=await self._call(model,adapter,dict(base_plan,preset="表情包"),
                         subject=subject,message="画表情包")
                    self.assertIn("表情包",result["presets"])

    async def test_invalid_response_retries_once_then_returns_valid_plan(self):
        from unittest.mock import Mock
        cm=NS(presets={},_get_config_section=lambda _:{"api_key":"fixture","model":"text"})
        response=NS(status=200,json=AsyncMock(side_effect=[
            {"choices":[{"message":{"content":"{}"}}]},
            {"choices":[{"message":{"content":json.dumps(NAI_PLAN)}}]},
        ]))
        class AsyncCM:
            def __init__(self,value): self.value=value
            async def __aenter__(self): return self.value
            async def __aexit__(self,*args): pass
        post=Mock(return_value=AsyncCM(response))
        with patch("astrbot_plugin_image_generation.core.generation.image_planner.aiohttp.ClientSession",return_value=AsyncCM(NS(post=post))):
            planner=ImagePlanner(cm)
            result=await planner.plan(nai=True,prompt="an anime character",user_message="画图",arguments={"subject":"other"})
        self.assertTrue(result["recipe_id"].startswith("P"))
        self.assertEqual(post.call_count,2)
        self.assertEqual(planner.failure_reason,"")

    async def test_planner_failure_logs_only_protocol_metadata(self):
        from unittest.mock import Mock
        cm=NS(presets={},_get_config_section=lambda _:{"api_key":"fixture","model":"text"})
        results=[
            {"choices":[{"finish_reason":"length","message":{"content":""}}]},
            {"choices":[{"finish_reason":"stop","message":{"content":json.dumps({
                "artist_categories":["C"],"PRIVATE_TEST_MARKER":"ordinary fixture"
            })}}]},
        ]
        response=NS(status=200,json=AsyncMock(side_effect=results))
        class AsyncCM:
            def __init__(self,value): self.value=value
            async def __aenter__(self): return self.value
            async def __aexit__(self,*args): pass
        post=Mock(return_value=AsyncCM(response))
        with patch("astrbot_plugin_image_generation.core.generation.image_planner.aiohttp.ClientSession",
                   return_value=AsyncCM(NS(post=post))), patch(
                   "astrbot_plugin_image_generation.core.generation.image_planner.logger.warning") as log:
            planner=ImagePlanner(cm)
            result=await planner.plan(nai=True,prompt="ordinary portrait",user_message="画一张插画",
                                     arguments={"subject":"other"})
        self.assertIsNone(result)
        self.assertEqual(planner.failure_reason,"invalid_plan")
        self.assertEqual(post.call_count,2)
        lines=" ".join(str(x.args) for x in log.call_args_list)
        self.assertIn("incomplete_finish",lines)
        self.assertIn("missing_required_keys",lines)
        self.assertNotIn("PRIVATE_TEST_MARKER",lines)
        self.assertNotIn("ordinary fixture",lines)

    async def test_disabled_or_unconfigured_no_network(self):
        cm=NS(presets={},_get_config_section=lambda _:{"enabled":False,"api_key":"fixture"})
        with patch("astrbot_plugin_image_generation.core.generation.image_planner.aiohttp.ClientSession") as session:
            self.assertIsNone(await ImagePlanner(cm).plan(nai=True,prompt="landscape",user_message="风景",arguments={"subject":"none"}))
            session.assert_not_called()

    async def test_gpt_planner_requires_deepseek_connection_not_gpt_cleaner_key(self):
        cfg = {"nai_prompt_cleaner": {"enabled": False}, "prompt_cleaner": {"enabled": True, "api_key": "never-use"}}
        cm = NS(presets={}, _get_config_section=cfg.get)
        with patch("astrbot_plugin_image_generation.core.generation.image_planner.aiohttp.ClientSession") as session:
            planner = ImagePlanner(cm)
            self.assertIsNone(await planner.plan(nai=False, prompt="landscape", user_message="风景", arguments={"subject":"none"}))
            self.assertEqual(planner.failure_reason, "unconfigured")
            session.assert_not_called()

    async def _call(self,model,adapter,plan,**kw):
        preset_config = {k: NS(prompt=f"{k}专用测试预设", aspect_ratio="", resolution="", images=[], image="")
                         for k in ("自拍", "他拍", "对镜自拍", "表情包", "测试风格")}
        persona_config = {"示例角色": NS(prompt="示例角色身份测试文本", images=[], image="", locked_tags=[]),
                          "其他人设": NS(prompt="其他身份测试文本", images=[], image="", locked_tags=[])}
        if not kw.get("persona"):
            persona_config.pop("其他人设")
        cm=NS(presets=preset_config, personas=persona_config,
               default_aspect_ratio="3:4",default_resolution="不指定",default_image_count=1,
               match_templates_in_prompt_body=kw.pop("body_scan",False),
               prompt_body_presets=lambda: preset_config, prompt_body_personas=lambda: persona_config)
        plugin=NS(config_manager=cm,resolve_session_model=lambda _: (model,NS(type=adapter)))
        event=NS(unified_msg_origin="test",message_str=kw.pop("message","画一个角色"))
        context=NS(event=event,messages=[])
        start=AsyncMock(return_value="ok")
        prompt = kw.pop("prompt", "anime character")
        with patch.object(tools.ImagePlanner,"plan",AsyncMock(return_value=plan)) as planner, patch.object(tools,"_start_generation_task",start):
            result=await tools.ImageGenerationTool(plugin=plugin).call(context,subject=kw.pop("subject","other"),prompt=prompt,**kw)
        self.assertEqual(result,"ok")
        return planner,start.call_args.kwargs

    async def test_nai_recipe_reaches_context_without_old_metadata(self):
        _,args=await self._call("novelai/nai-diffusion-5-full",AdapterType.NOVELAI,dict(NAI_PLAN, recipe_id="P004",recipe_selection_source="planned"),message="大眼睛，三渲二横图",style="水光质感")
        meta=args["nai_clean_context"]
        self.assertEqual(meta["planning_status"],"planned")
        self.assertEqual(meta["recipe_id"],"P004")
        self.assertNotIn("artist_categories",meta)
        self.assertNotIn("artist_character_style",meta)
        self.assertEqual(args["aspect_ratio"],"16:9")
        self.assertNotIn("style_preset",meta)

    async def test_nai_source_provenance_and_legacy_style_cleanup(self):
        request = "角色闭眼，锁定：金色发夹。"
        upstream = "3D render, cel shading, anime character, 锁定：自动尖下巴。"
        _, args = await self._call(
            "novelai/nai-diffusion-5-full", AdapterType.NOVELAI, NAI_PLAN,
            message=request, prompt=upstream,
        )
        meta = args["nai_clean_context"]
        self.assertIn("3D render, cel shading", args["prompt"])
        self.assertNotIn("不要套用默认二次元平涂", args["prompt"])
        sources = [(s["source"], s["text"]) for s in meta["sources"]]
        self.assertIn(("upstream", upstream), sources)
        self.assertIn(("user_message", request), sources)
        self.assertIn("金色发夹", meta["locked_tags"])
        self.assertNotIn("自动尖下巴", meta["locked_tags"])
        self.assertNotIn(request, args["prompt"])  # intent metadata, not prompt text
        # NAI planner fallback/raw pass-through must also retain native media.
        _, fallback = await self._call(
            "novelai/nai-diffusion-5-full", AdapterType.NOVELAI, None,
            message=request, prompt=upstream,
        )
        self.assertIn("3D render", fallback["prompt"])
        self.assertNotIn("不要套用默认二次元平涂", fallback["prompt"])
        # GPT retains visual intent and source provenance; other adapters retain legacy heuristics.
        _, legacy = await self._call(
            "openai/gpt-image-2.6", AdapterType.OPENAI, GPT_PLAN,
            message=request, prompt=upstream,
        )
        self.assertIn("3D render, cel shading", legacy["prompt"])
        self.assertNotIn("不要套用默认二次元平涂", legacy["prompt"])
        sources = [(s["source"], s["text"]) for s in legacy["nai_clean_context"]["sources"]]
        self.assertIn(("upstream", upstream), sources)
        self.assertIn(("user_message", request), sources)

    async def test_nai_pose_is_not_mutated_by_legacy_gpt_boilerplate(self):
        request = "侧卧的人物，保持动漫造型"
        upstream = "anime illustration, 侧卧, closed eyes"
        _, nai = await self._call(
            "novelai/nai-diffusion-5-full", AdapterType.NOVELAI, None,
            message=request, prompt=upstream,
        )
        self.assertIn(upstream, nai["prompt"])
        self.assertNotIn("躺姿约束", nai["prompt"])
        _, gpt = await self._call(
            "openai/gpt-image-2.6", AdapterType.OPENAI, GPT_PLAN,
            message=request, prompt=upstream,
        )
        self.assertNotIn("躺姿约束", gpt["prompt"])
        self.assertIn(upstream, gpt["prompt"])

    @unittest.skip("historical artist-selection runtime retired; recipe integration tested separately")
    def test_reference_metadata_disables_only_inferred_new_identity_matching(self):
        from astrbot_plugin_image_generation.core.shared.nai_clean_context import (
            add_reference_metadata, build_nai_clean_context, build_prompt_sources,
        )
        style = {"eyes": ["natural"], "face": ["soft"]}
        ctx = build_nai_clean_context(artist_categories=["E"], artist_character_style=style)
        for mode, count, outfit, expected in (
            ("nai_precise", 1, 0, False),
            ("nai_precise", 2, 1, False),
            ("nai_img2img", 1, 0, False),
            ("nai_precise", 1, 1, True),
            ("nai_precise", 0, 0, True),
        ):
            with self.subTest(mode=mode, count=count, outfit=outfit):
                refined = add_reference_metadata(
                    ctx, generator=NS(), image_count=count,
                    reference_mode=mode, outfit_reference_count=outfit,
                )
                self.assertEqual("artist_character_style" in refined, expected)
                self.assertEqual("artist_character_style_source" in refined, expected)
                self.assertEqual(refined["artist_categories"], ["E"])
                self.assertEqual(ctx["artist_character_style"], style)
        explicit = dict(ctx, artist_character_style_source="explicit")
        refined = add_reference_metadata(
            explicit, generator=NS(), image_count=1, reference_mode="nai_precise",
        )
        self.assertEqual(refined["artist_character_style"], style)
        self.assertEqual(refined["artist_character_style_source"], "explicit")
        snapshot = make_artist_plan(categories=["E"], character_style=style)
        resumed = add_reference_metadata(
            dict(ctx, artist_plan=snapshot), generator=NS(), image_count=1,
            reference_mode="nai_precise",
        )
        self.assertEqual(resumed["artist_plan"], snapshot)
        self.assertEqual(resumed["artist_character_style"], style)
        self.assertEqual(build_prompt_sources(extra_prompt="direct API prompt"),
                         [{"source": "user", "text": "direct API prompt", "order": 1}])

    async def test_gpt_planning_and_legacy_fallback(self):
        _,args=await self._call("openai/gpt-image-2.6",AdapterType.OPENAI,GPT_PLAN,message="自拍",subject="self")
        self.assertIn("自拍",args["presets"])
        self.assertEqual(args["nai_clean_context"]["style_preset"],"水光质感")
        from astrbot_plugin_image_generation.core.config.templates import STYLE_INJECTIONS
        self.assertIn(STYLE_INJECTIONS["水光质感"], args["prompt"])
        self.assertNotIn("artist_categories",args["nai_clean_context"])
        _,args=await self._call("openai/gpt-image-2.6",AdapterType.OPENAI,None,aspect_ratio="16:9",resolution="2K",style="手绘厚涂")
        self.assertEqual((args["aspect_ratio"],args["resolution"]),("16:9","2K"))
        self.assertEqual(args["nai_clean_context"]["style_preset"],"手绘厚涂")
        self.assertEqual(args["nai_clean_context"]["planning_status"],"fallback")
        planner,args=await self._call("gemini/imagen",AdapterType.GEMINI,GPT_PLAN)
        planner.assert_not_called()
