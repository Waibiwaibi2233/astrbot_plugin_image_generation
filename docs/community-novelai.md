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
- 本版保留 `core/shared/nai_artist_catalog.json` 的 A～O 视觉分类，但所有 tags 默认为空。空库可正常生成，优化器依据通用美术特征表达画风，不会从不存在的候选中强行选择。部署者若有权自行添加标签，按 JSON 中对应类别的 tags 数组配置；新任务才使用更新后的名单。支持 1～3 个类别，候选最多 30，最终自动/明确指定画师总计最多 8；不强制使用画师。

## 可选人设

- 系统不预置任何角色名字、外貌、图像或私人身份信息。
- `subject=self` 可明确指定已配置人设；只配置一个人设时可自动选用。配置多个人设时须明确选择，未配置任何人设则按文字生成通用画面。
- `subject=other/none` 不强制注入机器人人设。显式请求选择头像或参考图继续由原有机制处理。
- 图像结果配文使用当前会话已配置的语言模型，不硬编码私有 provider ID。

## 维护与验证

`python -m unittest discover -s tests -p test_nai_artist_pool.py -v` 运行本地离线测试（不需要 API Key）。完整回归在兼容的 AstrBot 运行环境中执行 `tests/test_nai_audit_regressions.py`。不要在自动测试中调用真实付费服务。

公开发行候选版本已在 Python 3.12 / AstrBot 4.30.5 / tiktoken 0.14.0 隔离环境运行全部 133 项回归测试及 55 项子测试并通过（模拟接口，无真实付费请求）。其中包含完全空画师库、用户指定画师、必填接口地址、通用人设、权重校验、画幅及参考图等情形。实际供应商服务兼容性仍需部署者按其配置验证。


### 可选主辅画风与人物视觉偏好

画师库仍然默认空白。自行配置 `core/shared/nai_artist_catalog.json` 时可为标签添加可选 `character_facets`，即以 `artist:标签` 为键的对象，属性如下：

- `eyes`: `round`、`natural`、`slender`；
- `face`: `round`、`soft`、`defined`；
- `presentation`: `cute`、`gentle`、`cool`、`elegant`、`cartoon`、`neutral`。

各属性为字符串数组，可以省略；未知资料不填。旧版仅有类别的库也可使用。标签须存在于类别中，人物维度是软匹配，不修改身份或锁定外貌。

上游工具可选择 1–3 类、可选主类 `artist_primary_category`。单类候选最多 16 位；两类主 16/辅 8；三类主 16/辅各 7；无主类时继续均衡随机（12/12 或 10/10/10）。交集只占一个名额；主类与近期抽样防重复是软规则。用户直接明确的人物偏好优先匹配最多约 75% 的类别候选名额；模型自行推断或不确定来源时约 50%；剩余随机，仍可能匹配。候选不足自动补足，不引入无关类别，也不要求最终使用画师。

`artist_character_style`、`artist_character_style_source` 均为可选的 NovelAI 工具参数，后者只在所有所选维度均明确来自用户时用 `explicit`，否则用 `inferred`。最终画师上限仍为 8。无需新增 LLM 调用。

注意：重新分类且改变库版本时，应保留尚未完成任务所需的标签；旧计划按版本校验和恢复，已从库删除的候选不会被重新加入。公开发行版没有样图、画师名单或私人角色配置。
