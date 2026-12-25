# 社区增强版：NovelAI V5

本版本基于 Railgun19457 的 v2.2.3（AGPL-3.0），不是上游官方发行。

## 配置

1. 在 AstrBot 插件控制台选择 NovelAI 供应商模板。
2. **填写自己有权使用的兼容 API 地址**（完整 `/ai/generate-image` 或兼容服务根地址）和对应 Bearer 密钥。公开版没有默认中转提供商；未填写有效地址即明确报错，不向任何默认服务器发送密钥。不同服务的兼容性和计费以所选服务的合同与文档为准。
3. 模型默认 `nai-diffusion-5-full`。只有服务实际支持对应协议才可正常生成。
4. 可选开启独立的 NovelAI 提示词优化器，默认关闭。当前优化器配置在插件数据目录的 `settings.json`（不是源码文件）；如控制台没有相应项，请停止插件后编辑并重新加载。填写兼容 Chat Completions 的接口、模型、密钥，并按服务支持设置 JSON 输出等参数。默认服务地址为 DeepSeek 官方 API，模型默认值为 `deepseek-flash`；配置后再开启。已有 GPT Image 优化器是另一套配置，不受此开关影响。未启用 NAI 优化器时使用原始提示词。
5. 不要将真实密钥、账号配置、聊天记录、生成图片、任务数据库或私人人设提交到公开仓库。

### 可选优化器配置示例

只合并相应的顶层配置节，不覆盖整个 settings.json：

```json
{
  "nai_prompt_cleaner": {
    "enabled": false,
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-flash",
    "api_key": "",
    "reasoning_effort": "high",
    "max_tokens": 32768,
    "response_format": "json_object",
    "timeout": 180
  },
  "prompt_cleaner": {
    "enabled": false,
    "base_url": "",
    "model": "",
    "api_key": "",
    "timeout": 60
  }
}
```

上述开关在填写相应服务的有效配置后才设为 true；两个优化器互相独立。任何密钥只保存于本地运行配置。

## 使用

- 输出画布由用户明确要求、LLM 结构化选择、预设、全局和适配器默认按优先级确定；宽高尺寸遵守适配器像素约束。参考图不决定输出画布。
- 普通身份参考仅用于角色特征，服装参考单独传递；图生图模式按用户要求选择。配置的模板参考图不会因角色名字或文件名被硬编码过滤。
- NAI 优化器支持独立正负面提示词、可选 ACG 美术设计、本地 tokenizer 计数及权重格式检查；优化失败不回退至未经优化的付费生成。在正常请求中仅一次优化，失败的格式/压缩检查共同最多使用一次额外重试。
- 每次 NAI 请求选择唯一的本地画风配方；配置规划器时以本轮明确需求优先，未配置或规划失效时使用本地兼容选择。清洗器只写场景词；由程序合并配方正负词并删除跨段重复，保留配方内部权重；数字后缀紧邻加权结束符时仅纠正语法，不调整权重。

## 可选人设

- 系统不预置任何角色名字、外貌、图像或私人身份信息。
- `subject=self` 可明确指定已配置人设；只配置一个人设时可自动选用。配置多个人设时须明确选择，未配置任何人设则按文字生成通用画面。
- `subject=other/none` 不强制注入机器人人设。显式请求选择头像或参考图继续由原有机制处理。
- 图像结果配文使用当前会话已配置的语言模型，不硬编码私有 provider ID。

## 维护与验证

`python -m unittest discover -s tests -p test_nai_artist_pool.py -v` 运行本地离线测试（不需要 API Key）。完整回归在兼容的 AstrBot 运行环境中执行 `tests/test_nai_audit_regressions.py`。不要在自动测试中调用真实付费服务。

## 本地画风配方

公开版自带九条原创、通用美术标签示例（无画师名单或第三方数据），不代表其他配方已被验证。部署者可复制 `core/shared/nai_recipe_catalog.json` 为 `core/shared/nai_recipe_catalog.local.json` 并编辑后重启插件。这个本地文件默认被 Git 忽略；不要提交私人数据。

目录形如：

```json
{
  "version": 1,
  "recipes": [{
    "recipe_id": "P001",
    "source_id": "local-1",
    "source_model": "v5",
    "title": "Watercolor",
    "tags": ["二次元", "水彩", "淡彩"],
    "positive": "watercolor, paper texture, very aesthetic",
    "negative": "lowres, blurry",
    "female_specialized": false
  }]
}
```

编号必须是唯一的 P 加三位数字，最多999条；必须至少有一条有效配方。每条正向必填，独立负向可为空。配方只放美术控制词，具体人物、动作、环境由当前请求提供；不在配方中填写文字渲染后缀或角色分隔符。可选 `female_specialized` 标记单女角色定向配方，建议保留通用配方以便其他主体使用。用户自定义配方仅在其运行环境加载，规划器收到短标签与渲染线索，不向站点请求原始配方。

脚本本地校验使用 `tests/test_nai_recipe_catalog.py`，全量回归应在兼容 AstrBot 环境中运行。测试不使用真实 API Key，不调用付费生图端点。

## 任务诊断与模型选择

- NovelAI V5 采样参数统一为固定 28 步、CFG 6、Euler Ancestral 与 Karras。精准参考和图生图入参校验考虑 EXIF 显示方向，响应限制体积并验证 PNG，避免把错误内容当成成功图片。
- 已授权的任务详情显示最终负向提示词、固定采样参数、配方与规划/回退状态及真实图片 Seed（有有效元数据时），不在任务列表中暴露完整诊断。
- `generate_image` 不再接受模型覆盖字段，只使用当前会话已生效的模型，历史调用的 `model` 参数也会被忽略。会话模型由用户执行 `/生图模型` 指令切换，已开始任务固定其服务器所选模型。Page/API 的明确模型选项与原有用户命令保持独立。
