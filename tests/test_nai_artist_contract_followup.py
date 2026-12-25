"""Real AstrBot serialisation and request-scoped NAI artist decision regression."""
import copy
import unittest
from astrbot_plugin_image_generation.core.shared.nai_artist_pool import CATALOG_PATH as LEGACY_CATALOG_PATH
from types import SimpleNamespace as NS

from astrbot.core.agent.tool import ToolSet, FunctionTool
from astrbot.core.provider.entities import ProviderRequest
from astrbot_plugin_image_generation.main import ImageGenerationPlugin
from astrbot_plugin_image_generation.core.llm.tools import ImageGenerationTool
from astrbot_plugin_image_generation.core.shared.nai_artist_pool import normalize_categories, normalize_character_style, make_artist_plan
from astrbot_plugin_image_generation.core.shared.nai_clean_context import build_nai_clean_context
from astrbot_plugin_image_generation.core.shared.types import AdapterType


class ArtistContract(unittest.TestCase):
    def test_request_schema_delegates_planning_for_nai_and_gpt(self):
        registered = ImageGenerationTool(plugin=NS())
        other = FunctionTool(name="other", description="fixture", parameters={"type":"object", "properties":{}})
        shared = ToolSet(tools=[registered,other])
        original = copy.deepcopy(registered.parameters)
        req = ProviderRequest(func_tool=shared)
        model = NS(resolve_session_model=lambda _: ("provider/nai-diffusion-5-full",NS(type=AdapterType.NOVELAI)))
        ImageGenerationPlugin._apply_nai_artist_tool_contract(model,NS(unified_msg_origin="test"),req)
        self.assertIsNot(req.func_tool,shared)
        self.assertIsNot(req.func_tool.tools[0],registered)
        self.assertIs(req.func_tool.tools[0].plugin,registered.plugin)
        self.assertIn("当前会话生图适配器为 NovelAI",req.func_tool.tools[0].description)
        self.assertNotIn("当前会话生图适配器为 NovelAI",registered.description)
        self.assertIs(req.func_tool.tools[1],other)
        schema=next(item["function"]["parameters"] for item in req.func_tool.openai_schema() if item["function"]["name"]=="generate_image")
        self.assertEqual(set(schema["required"]), {"subject"})
        self.assertNotIn("artist_categories",schema["properties"])
        self.assertNotIn("artist_character_style",schema["properties"])
        self.assertNotIn("model",schema["properties"])
        self.assertEqual(registered.parameters,original)
        self.assertEqual(shared.tools[0].parameters,original)
        # A GPT session's registered tool remains unaffected by a previous NAI request.
        gpt=ProviderRequest(func_tool=shared)
        gpt_model=NS(resolve_session_model=lambda _: ("openai/gpt-image",NS(type=AdapterType.OPENAI)))
        ImageGenerationPlugin._apply_nai_artist_tool_contract(gpt_model,NS(unified_msg_origin="test"),gpt)
        self.assertIsNot(gpt.func_tool,shared)
        self.assertNotIn("artist_categories",gpt.func_tool.tools[0].parameters["properties"])
        self.assertIn("插件自动规划",gpt.func_tool.tools[0].parameters["properties"]["style"]["description"])
        self.assertIn("当前会话生图适配器非 NovelAI",gpt.func_tool.tools[0].description)
        self.assertEqual(gpt.func_tool.tools[0].parameters["required"],["subject"])
        self.assertNotIn("model",gpt.func_tool.tools[0].parameters["properties"])
        empty=ProviderRequest(func_tool=None)
        ImageGenerationPlugin._apply_nai_artist_tool_contract(model,NS(unified_msg_origin="test"),empty)
        self.assertIsNone(empty.func_tool)

    @unittest.skip("historical artist-selection runtime retired; recipe integration tested separately")
    def test_stringified_bridge_fields_are_normalized(self):
        for categories in ("M", "E,H", '["E", "H"]', "E / H"):
            self.assertEqual(normalize_categories(categories), ["M"] if categories=="M" else ["E","H"])
        for categories in ("anime game CG", "all", "[broken", "E nonsense H"):
            self.assertEqual(normalize_categories(categories), [])
        self.assertEqual(normalize_character_style('{"eyes":["round"], "face":"soft"}'), {"eyes":["round"],"face":["soft"]})
        self.assertEqual(normalize_character_style('{broken'),{})
        ctx=build_nai_clean_context(artist_categories="E,H",artist_primary_category="E",artist_character_style='{"eyes":"round"}',artist_character_style_source="explicit")
        self.assertEqual(ctx["artist_categories"],["E","H"])
        self.assertEqual(ctx["artist_character_style"],{"eyes":["round"]})
        plan=make_artist_plan(categories=ctx["artist_categories"],primary_category=ctx["artist_primary_category"],character_style=ctx["artist_character_style"],character_style_source=ctx["artist_character_style_source"])
        self.assertEqual(len(plan["categories"]),2)
        self.assertEqual(plan["primary_category"],"E")
        self.assertEqual(plan["character_style_source"],"explicit")
        self.assertEqual(build_nai_clean_context(artist_categories=[],artist_character_style={},artist_character_style_source="inferred"),{})

    @unittest.skip("historical artist-selection runtime retired; recipe integration tested separately")
    def test_dashboard_marks_fallback_and_character_preference(self):
        from astrbot_plugin_image_generation.core.page.payload import PagePayloadMixin
        from astrbot_plugin_image_generation.core.tasks.models import GenerationTaskRecord
        record=GenerationTaskRecord(task_id="fixture",source="test",unified_msg_origin="test",
            prompt_summary="portrait",reference_image_count=0,requested_count=1,
            aspect_ratio="2:3",resolution="832x1216",prompt="portrait",nai_clean_status="cleaned")
        record.nai_clean_context={"artist_plan":make_artist_plan(categories=["C","E"],character_style={"eyes":["round"]},character_style_source="explicit")}
        h=PagePayloadMixin()
        d=h._page_task_payload(record,include_detail=True)["nai_artist_summary"]
        self.assertEqual(d["selection_mode"],"selected")
        self.assertEqual(d["character_style"],{"eyes":["round"]})
        self.assertEqual(d["character_style_source"],"explicit")
        record.nai_clean_context={"artist_plan":make_artist_plan()}
        d=h._page_task_payload(record,include_detail=True)["nai_artist_summary"]
        self.assertEqual(d["selection_mode"],"fallback")
        self.assertEqual(d["character_style"],{})
        self.assertEqual(d["character_style_source"],"")
        record.nai_clean_context={"artist_plan":make_artist_plan(count=0)}
        self.assertEqual(h._page_task_payload(record,include_detail=True)["nai_artist_summary"]["selection_mode"],"disabled")
        self.assertNotIn("nai_artist_summary",h._page_task_payload(record))


class ServerModelLock(unittest.IsolatedAsyncioTestCase):
    async def test_model_selection_command_changes_only_session(self):
        nai="novelai/nai-diffusion-5-full"
        gpt="openai/gpt-image"
        binding={}
        event=NS(unified_msg_origin="test:scope", message_str="/生图模型 2",
                 stop_event=lambda:None, plain_result=lambda text:text)
        plugin=NS(config_manager=NS(adapter_config=NS(type=AdapterType.NOVELAI)),
                  get_generation_models=lambda scope:([nai,gpt],binding.get(scope,nai),nai),
                  session_model_store=NS(get=binding.get),
                  set_session_model=lambda scope,model:binding.__setitem__(scope,model),
                  reset_session_model=lambda scope:bool(binding.pop(scope,None)))
        replies=[x async for x in ImageGenerationPlugin.model_command(plugin,event)]
        self.assertEqual(binding["test:scope"],gpt)
        self.assertIn(gpt,replies[0]);self.assertEqual(plugin.get_generation_models("other")[1],nai)
        event.message_str="/生图模型 重置"
        replies=[x async for x in ImageGenerationPlugin.model_command(plugin,event)]
        self.assertNotIn("test:scope", binding);self.assertIn(nai,replies[0])

    async def test_pinned_server_model_is_passed_through_to_task(self):
        from unittest.mock import AsyncMock, patch
        from astrbot_plugin_image_generation.core.llm import tools as llm_tools
        from astrbot_plugin_image_generation.core.shared.types import ImageCapability
        nai="novelai/nai-diffusion-5-full";gpt="openai/gpt-image"
        calls=[]; created=[]
        generator=NS(adapter_config=NS(type=AdapterType.NOVELAI),adapter=NS(get_capabilities=lambda:ImageCapability.TEXT_TO_IMAGE))
        # User switched the session to GPT after this tool call began. The
        # already-started generation still uses its trusted NAI snapshot.
        def prepare(scope,requested_model=None,server_bound=False):
            calls.append((scope,requested_model,server_bound))
            return generator,nai if requested_model==nai else gpt
        def create(**kw):
            created.append(kw)
            return NS(task_id="fixture",model=kw["model"],status="pending",created_at=0)
        plugin=NS(prepare_generation_model=prepare,normalize_image_count=lambda n:n,
                  is_usage_limit_admin=lambda e:False,usage_manager=NS(check_rate_limit=lambda *a,**k:None),
                  safety_auditor=NS(audit_prompt=AsyncMock(return_value=(True,""))),
                  task_manager=NS(get_generation_queue_rejection=lambda:None),image_processor=NS(),
                  create_generation_task=create,
                  llm_result_handler=NS(format_tool_start_result=lambda **k:"created"))
        event=NS(unified_msg_origin="test:scope",get_sender_id=lambda:"123",get_message_type=lambda:"private",get_group_id=lambda:"")
        with patch.object(llm_tools,"collect_tool_reference_images",AsyncMock(return_value=[])),patch.object(llm_tools,"filter_template_images_for_adapter",return_value=[]),patch.object(llm_tools,"add_reference_metadata",return_value={}):
            result=await llm_tools._start_generation_task(plugin,event,prompt="anime landscape",aspect_ratio="3:2",resolution="不指定",bound_model_key=nai,bound_adapter_type=AdapterType.NOVELAI)
        self.assertEqual(result,"created")
        self.assertEqual(calls,[('test:scope',nai,True)])
        self.assertEqual(created[0]["model"],nai);self.assertEqual(created[0]["requested_model"],nai)
        self.assertTrue(created[0]["server_bound_model"])
        self.assertEqual(created[0]["server_bound_adapter_type"],AdapterType.NOVELAI)
        # A stale/deconfigured snapshot may never silently reroute to another model.
        plugin.prepare_generation_model=lambda *a,**k:(generator,gpt)
        result=await llm_tools._start_generation_task(plugin,event,prompt="anime landscape",aspect_ratio="3:2",resolution="不指定",bound_model_key=nai,bound_adapter_type=AdapterType.NOVELAI)
        self.assertIn("模型配置已变化",result)
        self.assertEqual(len(created),1)

    def test_trusted_snapshot_accepts_unlisted_configured_default_but_external_override_does_not(self):
        from astrbot_plugin_image_generation.core.tasks.models import GenerationTaskCreationError
        key="provider/configured-default"
        generator=NS(adapter=NS(),adapter_config=NS(type=AdapterType.OPENAI))
        p=NS(config_manager=NS(available_models=["provider/other"]),
             get_generator_for_session=lambda scope,explicit_model=None:(generator,explicit_model),
             _generator_has_required_api_key=lambda g:True)
        actual,actual_key=ImageGenerationPlugin.prepare_generation_model(p,"scope",requested_model=key,server_bound=True)
        self.assertIs(actual,generator);self.assertEqual(actual_key,key)
        with self.assertRaises(GenerationTaskCreationError):
            ImageGenerationPlugin.prepare_generation_model(p,"scope",requested_model=key)
        p.get_generator_for_session=lambda scope,explicit_model=None:(generator,"provider/other")
        with self.assertRaises(GenerationTaskCreationError):
            ImageGenerationPlugin.prepare_generation_model(p,"scope",requested_model=key,server_bound=True)
