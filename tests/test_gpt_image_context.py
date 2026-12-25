import base64
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch
from astrbot.core.platform import MessageType
from astrbot.core.agent.tool import ToolSet
from astrbot.core.provider.entities import ProviderRequest
from astrbot_plugin_image_generation.main import ImageGenerationPlugin
from astrbot_plugin_image_generation.core.adapters.generator import ImageGenerator
from astrbot_plugin_image_generation.core.config.models import UsageSettings, PersonaTemplate
from astrbot_plugin_image_generation.core.generation.executor import GenerationExecutor
from astrbot_plugin_image_generation.core.generation.image_processor import ImageProcessor
from astrbot_plugin_image_generation.core.generation.gpt_image_context import *
from astrbot_plugin_image_generation.core.generation.reference_collector import filter_template_images_for_adapter
from astrbot_plugin_image_generation.core.llm.tools import ImageGenerationTool
from astrbot_plugin_image_generation.core.shared.types import AdapterConfig, AdapterType, ImageData
from astrbot_plugin_image_generation.core.tasks.manager import TaskManager
from astrbot_plugin_image_generation.core.tasks.models import GenerationTaskStatus
from astrbot_plugin_image_generation.core.tasks.store import GenerationTaskStore
from astrbot_plugin_image_generation.core.tasks.usage import UsageManager
from test_nai_audit_regressions import _png
from test_nai_full_chain import HTTPFixtures

class ReferenceTests(unittest.TestCase):
    def test_side_by_name_and_fallback(self):
        images=[("人设「示例角色」","fixture_front.png"),("人设「示例角色」","fixture_side(1).png"),("预设「风景」","landscape.png")]
        g=NS(adapter_config=NS(type=AdapterType.OPENAI,model="gpt-image-2.6"))
        self.assertEqual(filter_template_images_for_adapter(images,personas=["示例角色"],generator=g),images)
        self.assertEqual(filter_template_images_for_adapter(images,personas=["示例角色"],generator=g,gpt_operation="edit"),images[2:])
        self.assertEqual(filter_template_images_for_adapter(images[:1],personas=["示例角色"],generator=g),images[:1])

    def test_actual_map_alias_and_ratio(self):
        a=ImageData(data=_png((128,192)),mime_type="image/png")
        b=ImageData(data=_png((128,128)),mime_type="image/png")
        m=actual_reference_map([a,b,a],[reference_source("persona",label="示例角色"),reference_source("context"),reference_source("explicit")])
        self.assertEqual(len(m),2)
        self.assertIn("用户参考图2",render_reference_guidance(m,"reference"))
        self.assertEqual(user_reference_count(m),2)
        self.assertEqual(nearest_gpt_aspect(a,["1:1","2:3","3:4"]),"2:3")
        self.assertEqual(resolve_gpt_operation("只换背景",{"use_context_images":True},"reference"),"edit")
        self.assertEqual(resolve_gpt_operation("参考图新画一张，把衣服改成蓝色",{"use_context_images":True},"edit"),"reference")
        self.assertEqual(resolve_gpt_operation("只换背景",{},"edit"),"generate")

class GPTFullChain(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, edit=False, cleaner=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); model="openai/gpt-image-2.6-sunburst"
            side=ImageData(data=_png((128,192)),mime_type="image/png")
            front=ImageData(data=_png((160,160)),mime_type="image/png")
            user=ImageData(data=_png((192,288)),mime_type="image/png")
            settings=UsageSettings(rate_limit_seconds=0,enable_user_daily_limit=True,user_daily_limit_count=100)
            sections={"nai_prompt_cleaner":{"enabled":True,"api_key":"fixture","base_url":"https://text.invalid/v1","model":"deepseek-flash"},
                      "prompt_cleaner":{"enabled":cleaner,"api_key":"fixture","base_url":"https://text.invalid/v1","model":"unchanged-gpt-cleaner"}}
            config=NS(presets={},personas={"示例角色":PersonaTemplate("示例角色","蓝色头发，固定身份",images=["fixture_front.png","fixture_side.png"])},default_aspect_ratio="3:4",default_resolution="不指定",default_image_count=1,max_image_count=4,max_concurrent_tasks=1,resume_tasks_on_reload=True,match_templates_in_prompt_body=False,usage_settings=settings,_get_config_section=sections.get)
            cfg=AdapterConfig(type=AdapterType.OPENAI,name="openai",base_url="https://image.invalid",api_keys=["fixture"],model="gpt-image-2.6-sunburst",available_models=["gpt-image-2.6-sunburst"], capability_options={"text_to_image":True,"image_to_image":True,"resolution":True},extra={"enable_streaming":False})
            manager=TaskManager(persistence_file=root/"history.json")
            gen=ImageGenerator(cfg); wire=[]; planner=[]; cleaner_calls=[]
            class Response(HTTPFixtures.Response):
                headers={"Content-Type":"application/json"}
            def image_post(url,**kwargs):
                fields=kwargs["data"]._fields
                wire.append((url,{item[0]["name"]:item[2] for item in fields if item[0]["name"]!="image[]"},[item[2] for item in fields if item[0]["name"]=="image[]"]))
                return Response({"data":[{"b64_json":base64.b64encode(_png((320,240))).decode()}]})
            gen.adapter._get_session=lambda:NS(post=image_post)
            class TextSession:
                async def __aenter__(self): return self
                async def __aexit__(self,*args): pass
                def post(self,url,*,headers,json):
                    payload=__import__("json").loads(json["messages"][1]["content"])
                    if "scene" in payload:
                        planner.append(payload)
                        res=__import__("json").dumps({"preset":None,"aspect_ratio":"3:4","style":"水光质感","operation":"edit" if edit else "reference"})
                    else:
                        cleaner_calls.append((json["model"],payload))
                        res="Cleaned scene with all requested identity and content preserved."
                    return Response({"choices":[{"finish_reason":"stop","message":{"content":res}}]})
            processor=ImageProcessor(str(root/"images"),10)
            processor.collect_event_image_urls=lambda event:[]
            processor.fetch_message_images_from_event=AsyncMock(return_value=[user])
            processor.download_image=AsyncMock(side_effect=lambda ref,**kw: side if ref.endswith("side.png") else front)
            usage=UsageManager(str(root),settings)
            auditor=NS(audit_prompt=AsyncMock(return_value=(True,"")),audit_generated_images=AsyncMock(return_value=(True,"")))
            executor=GenerationExecutor(context=NS(),config_manager=config,image_processor=processor,task_manager=manager,usage_manager=usage,safety_auditor=auditor)
            executor.generator=gen
            plugin=object.__new__(ImageGenerationPlugin)
            plugin.config_manager=config;plugin.task_manager=manager;plugin.usage_manager=usage;plugin.image_processor=processor;plugin.safety_auditor=auditor;plugin.generation_executor=executor;plugin.pending_task_refs_dir=root/"pending"
            plugin.resolve_session_model=lambda _:(model,cfg)
            plugin.prepare_generation_model=lambda *args,**kw:(gen,model)
            plugin.get_recent_context_images=lambda _:[]
            plugin.llm_result_handler=NS(format_tool_start_result=lambda **kw:kw,attach_task_wakeup=Mock())
            event=NS(unified_msg_origin="fixture:FriendMessage:42",message_str="只换背景成书店，其他不变" if edit else "示例角色参考图1的服装画张新图",get_sender_id=lambda:"42",get_message_type=lambda:MessageType.FRIEND_MESSAGE,get_group_id=lambda:"",get_extra=lambda _:None,is_admin=lambda:False)
            req=ProviderRequest(func_tool=ToolSet(tools=[ImageGenerationTool(plugin=plugin)]))
            plugin._apply_nai_artist_tool_contract(event,req)
            schema=req.func_tool.openai_schema()[0]["function"]["parameters"]["properties"]
            for field in ("artist_categories","artist_count","outfit_reference_images","reference_mode","model"): self.assertNotIn(field,schema)
            manager.start_generation_workers(1)
            try:
                with patch("aiohttp.ClientSession",lambda **kw: TextSession()):
                    start=await req.func_tool.tools[0].call(NS(event=event,messages=[]),prompt=event.message_str,subject="self",persona="示例角色",use_context_images=True)
                    self.assertIsInstance(start,dict,start)
                    r=await manager.wait_generation_task_done(start["task_id"],timeout_seconds=20)
                    self.assertEqual(r.status,GenerationTaskStatus.SUCCEEDED,r.error)
                    self.assertEqual(len(planner),1)
                    self.assertEqual(len(cleaner_calls),int(cleaner))
                    self.assertEqual(len(wire),1)
                    url,fields,images=wire[0]
                    self.assertTrue(url.endswith("/edits"))
                    self.assertEqual(images,[user.data] if edit else [front.data,side.data,user.data])
                    self.assertIn("实际输入图1" if edit else "实际输入图3",fields["prompt"])
                    self.assertIn("用户参考图1",fields["prompt"])
                    if edit:
                        self.assertIn("待修改底图",fields["prompt"])
                        self.assertNotIn("固定身份",fields["prompt"])
                        self.assertNotIn("水光质感",fields["prompt"])
                    else:
                        self.assertIn("身份与核心外貌",fields["prompt"])
                    if cleaner:
                        self.assertEqual(cleaner_calls[0][0],"unchanged-gpt-cleaner")
                        self.assertIn("Cleaned scene",fields["prompt"])
                    self.assertEqual(r.cleaned_prompt if cleaner else r.prompt,fields["prompt"])
                    self.assertTrue(r.quota_settled)
                    self.assertEqual(GenerationTaskStore(root/"history.json").load()[0].nai_clean_context,r.nai_clean_context)
            finally:
                await manager.cancel_all()

    async def test_base_edit_cleaner_off(self): await self.run_case(edit=True)
    async def test_new_reference_cleaner_off(self): await self.run_case()
    async def test_base_edit_cleaner_on(self): await self.run_case(edit=True,cleaner=True)
