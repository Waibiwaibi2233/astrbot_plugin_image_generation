"""Offline engineering regressions for the independent V6.2 audit."""
import asyncio
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

from astrbot_plugin_image_generation.core.generation.options import split_trailing_count_token, parse_generation_options
from astrbot_plugin_image_generation.core.generation.context_image_cache import RecentContextImageCache
from astrbot_plugin_image_generation.core.generation.executor import GenerationExecutor
from astrbot_plugin_image_generation.core.shared.nai_recipe_catalog import (
    assemble_recipe, _parts, stabilize_numeric_suffix_weights, fallback_recipe, recipe_for,
)
from astrbot_plugin_image_generation.core.shared.nai_clean_context import build_nai_clean_context, add_reference_metadata, build_prompt_sources
from astrbot_plugin_image_generation.core.shared.resolution import detect_explicit_canvas_request
from astrbot_plugin_image_generation.core.shared.types import GenerationRequest, GenerationResult, ImageData
from astrbot_plugin_image_generation.core.generation.prompt_cleaner import PromptCleaner
from astrbot_plugin_image_generation.core.generation.nai_prompt_cleaner import NAIPromptCleaner
from astrbot_plugin_image_generation.core.shared.nai_v5_tokenizer import get_nai_v5_token_counter, NAI_V5_FULL_TOKEN_LIMIT
from astrbot_plugin_image_generation.core.tasks.manager import TaskManager
from astrbot_plugin_image_generation.core.tasks.models import GenerationTaskStatus

class EngineeringInputTests(unittest.TestCase):
    def test_spaced_resolution_not_count(self):
        for suffix in ("1216×832", "1216 x 832", "1216 × 832", "1216* 832", "16 : 9"):
            with self.subTest(suffix=suffix):
                raw=f"snow {suffix}"
                p,n=split_trailing_count_token(raw)
                self.assertEqual((p,n),(raw,None))
                opts=parse_generation_options(p)
                self.assertIsNone(opts.error)
                self.assertEqual(opts.prompt,"snow")
        p,n=split_trailing_count_token("snow 1216 x 832 2")
        self.assertEqual((p,n),("snow 1216 x 832","2"))
    def test_pure_numeric_preserved_not_next_weight(self):
        recipe={"positive":"masterpiece","negative":"lowres"}
        for scene,expected in [
            ("2::2026::, yellow umbrella","masterpiece, 2::2026,::, yellow umbrella"),
            ("1.5::32,::, yellow umbrella","masterpiece, 1.5::32,::, yellow umbrella"),
        ]:
            p,_=assemble_recipe(scene,"",recipe)
            self.assertEqual(p,expected)
            self.assertIsNone(_parts(p)[-1][1])
            self.assertEqual(stabilize_numeric_suffix_weights(p),p)
        p="1.5::blue eyes, green hair::, 2::year 2026::"
        self.assertEqual(stabilize_numeric_suffix_weights(p),"1.5::blue eyes, green hair::, 2::year 2026 ::")
    def test_text_suppression_removed_only_in_explicit_text_path(self):
        recipe={"positive":"-2::text::, masterpiece, no text","negative":"text, lowres"}
        p,n=assemble_recipe("yellow umbrella, text, Text: OPEN","blurry",recipe)
        self.assertEqual(p,"masterpiece, yellow umbrella, text Text: OPEN")
        self.assertEqual(n,"lowres, blurry")
        p,n=assemble_recipe("yellow umbrella","blurry",recipe)
        self.assertIn("-2::text::",p)
        self.assertIn("no text",p)
        self.assertIn("text",n)
    def test_object_and_score_are_not_canvas(self):
        opts,error=detect_explicit_canvas_request("画16:9的海报，配正方形二维码")
        self.assertIsNone(error)
        self.assertEqual(opts["aspect_ratio"],"16:9")
        opts,error=detect_explicit_canvas_request("画横图，显示比分1:1")
        self.assertIsNone(error); self.assertEqual(opts["orientation"],"landscape")
    def test_fallback_negation_is_not_positive_preference(self):
        # No hard rule: just ensure the negated keyword does not win every local fallback.
        for medium in ("水彩","3D"):
            chosen=[recipe_for(fallback_recipe(f"不要{medium}，画雪山",nonce=str(i))) for i in range(100)]
            self.assertLess(sum(medium in r["tags"] for r in chosen),100)
        ctx=build_nai_clean_context(subject="none",sources=[{"source":"user","text":"snow"}])
        ctx=add_reference_metadata(ctx,generator=NS(),image_count=0,reference_mode="")
        self.assertEqual(ctx["subject"],"none")
    def test_long_input_retains_tail(self):
        ending="右手举黄伞"
        src=build_prompt_sources(extra_prompt="florist",user_message="A"*4100+ending)
        raw=next(x["text"] for x in src if x["source"]=="user_message")
        self.assertEqual(len(raw),4000);self.assertTrue(raw.endswith(ending))
    def test_partial_cleaner_stream_not_accepted(self):
        fragment='data: {"choices":[{"delta":{"content":"blue coat"}}]}'
        self.assertEqual(PromptCleaner._parse(fragment),"")
        self.assertEqual(PromptCleaner._parse(fragment+"\ndata: [DONE]"),"blue coat")

class EngineeringRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_cache_tombstone_does_not_cross_key(self):
        clock=[0.0]
        cache=RecentContextImageCache(clock=lambda:clock[0],ttl_seconds=10)
        one=ImageData(b"old","image/jpeg")
        cache.put("origin\nconversation-a\nsender", [one])
        self.assertEqual(cache.get("origin\nconversation-a\nsender"),[one])
        self.assertEqual(cache.get("origin\nconversation-b\nsender"),[])
        cache.put("origin\nconversation-a\nsender",[],block_empty=True)
        self.assertTrue(cache.is_blocked("origin\nconversation-a\nsender"))
        self.assertFalse(cache.is_blocked("origin\nconversation-b\nsender"))
        clock[0]=11
        self.assertFalse(cache.is_blocked("origin\nconversation-a\nsender"))
    async def test_ratio_limit_hot_update_counts_inflight(self):
        executor=object.__new__(GenerationExecutor)
        executor.config_manager=NS(max_concurrent_tasks=2)
        executor.request_semaphore=None
        executor.refresh_request_semaphore()
        gates=[asyncio.Event() for _ in range(3)]
        visits=[]
        async def generate(req,**kw):
            i=len(visits);visits.append(i)
            await gates[i].wait()
            return GenerationResult(images=[b"fixture"])
        g=NS(generate_preconverted=generate)
        req=GenerationRequest(prompt="garden")
        t1=asyncio.create_task(executor._run_generator_request(g,req))
        t2=asyncio.create_task(executor._run_generator_request(g,req))
        await asyncio.sleep(0)
        self.assertEqual(visits,[0,1])
        executor.config_manager.max_concurrent_tasks=1
        executor.refresh_request_semaphore()
        t3=asyncio.create_task(executor._run_generator_request(g,req))
        await asyncio.sleep(0); self.assertEqual(visits,[0,1])
        gates[0].set();await asyncio.sleep(0);await asyncio.sleep(0)
        self.assertEqual(visits,[0,1])
        gates[1].set();await asyncio.sleep(0);await asyncio.sleep(0)
        self.assertEqual(visits,[0,1,2])
        gates[2].set();await asyncio.gather(t1,t2,t3)
    async def test_real_tokenizer_guard_before_compression(self):
        c=get_nai_v5_token_counter()
        preset={"positive":"2::2026::, masterpiece","negative":"lowres"}
        long_scene="yellow umbrella"+" coat"*1459
        p,_=assemble_recipe(long_scene,"blurry",preset)
        self.assertEqual(c.count(p),NAI_V5_FULL_TOKEN_LIMIT)
        self.assertEqual(c.count(stabilize_numeric_suffix_weights(p)),NAI_V5_FULL_TOKEN_LIMIT+1)
        cleaner=NAIPromptCleaner(NS(_get_config_section=lambda _:{"enabled":True,"api_key":"fixture"}))
        def response(scene):
            return (json.dumps({"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"positive":scene,"negative":"blurry","warnings":[]})}}]}),None,0.0)
        cleaner._post_chat=AsyncMock(side_effect=[response(long_scene),response("yellow umbrella")])
        result=await cleaner.clean("yellow umbrella",recipe=preset)
        self.assertTrue(result.ok)
        self.assertEqual(cleaner._post_chat.await_count,2)
        self.assertLessEqual(result.nai_positive_tokens,NAI_V5_FULL_TOKEN_LIMIT)

    async def test_partial_delivery_does_not_mark_all_sent(self):
        m=TaskManager()
        async def done():pass
        # Worker not running: create a synthetic record and use public state entry points.
        m.start_generation_workers(1)
        rec=m.create_generation_task(done, task_id="test",source="test",unified_msg_origin="test",prompt="garden",
            reference_image_count=0,requested_count=2,aspect_ratio="1:1",resolution="1K")
        m.record_generation_task_output("test","mock://one")
        m.record_generation_task_output("test","mock://two")
        m.record_generation_task_delivery_confirmation("test",["mock://one"])
        m.mark_generation_task_succeeded("test",result_count=2,result_paths=["mock://one","mock://two"])
        m.mark_generation_task_delivered("test",paths=["mock://one"])
        self.assertFalse(rec.delivered)
        self.assertEqual(rec.delivered_paths,["mock://one"])
        m.mark_generation_task_delivered("test",paths=["mock://two"])
        self.assertTrue(rec.delivered)
        await m.cancel_all()
