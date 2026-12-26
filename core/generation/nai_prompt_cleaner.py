from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
from astrbot.api import logger

from ..shared.constants import (
    DEFAULT_NAI_CLEANER_ENABLED,
    DEFAULT_NAI_CLEANER_MAX_TOKENS,
    DEFAULT_NAI_CLEANER_MODEL,
    DEFAULT_NAI_CLEANER_REASONING_EFFORT,
    DEFAULT_NAI_CLEANER_RESPONSE_FORMAT,
)
from ..shared.logging import safe_log_text
from ..shared import nai_artist_pool
from ..shared.nai_artist_pool import (
    extract_artist_tags, render_candidate_prompt, validate_artist_plan,
    validate_output_artists, validate_prompt_emphasis, visual_prompt,
)
from ..shared.nai_clean_context import build_nai_clean_context
from ..shared.nai_recipe_catalog import assemble_recipe, validate_recipe_emphasis, recipe_visual_profile, stabilize_numeric_suffix_weights
from ..shared.nai_v5_tokenizer import (
    NAI_V5_FULL_TOKEN_LIMIT,
    NAIV5TokenizerUnavailable,
    get_nai_v5_token_counter,
)
from ..shared.resolution import validate_novelai_target_canvas
from .nai_art_direction import (normalize_cleaner_upstream, tested_artist_notes,
    candidate_facet_mismatches, preserve_explicit_adult_age)

NAI_CLEANER_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "nai_prompt_adapter.txt"
)
NAI_CLEANER_MAX_COMPRESSION_RETRIES = 1

def render_recipe_cleaner_system(system_prompt: str) -> str:
    # Keep unrelated reference/format/content policy sections precisely intact.
    def section(heading):
        match=re.search(r'(?ms)^'+re.escape(heading)+r'[^\n]*\n.*?(?=^#{2,3} |\Z)',system_prompt)
        if not match: raise ValueError('missing original section: '+heading)
        return match.group()
    return """# NovelAI V5 Full 场景提示词清洗器（配方模式）
## 1. 职责
本次 recipe 已由前置规划器选定且唯一，并给出可选美术简报。本轮只把场景需求落实为正负提示词；程序负责加载原配方、分别拼装、跨段去重和语法/长度校验。不要再选画师、另选媒介、输出配方 ID、通用画质套词、复制配方艺术词或重调其权重。任何选择都不得改变用户明确意图。
## 2. 输入及优先顺序
positive 是上游描述，negative 是已知负向，quality_preset 是运行设置；recipe 是已选配方的视觉线索，tags、rendering_hints 表示相容媒介，deemphasized_media 表示配方抑制的媒介（不要主动强化）。sources 中 user_message/user 是真实需求，persona 用于相应角色固定身份，preset 是适用拍摄约束，upstream 是上游草稿，art_direction 与 composition_plan 是美术和景别建议。locked_tags、references 和 target_canvas 按实际用途处理。优先保留明确指定的人物身份、年龄、人数、服装、颜色、表情、动作及左右手、所持物、姿态方向、构图、文字和参考用途；区分明确约束与上游自主填充。始终采用 ACG，真人摄影式脸部或照片写实改为忠实于人物、动作、环境的动漫表现；动漫化半写实、2.5D、NPR 和其他非照片媒介均可。不要因角色未指定的特征自行改变已锁定身份。未指定细节可以根据简报自然补足，简报与原意冲突时原意优先。
""" + section("### 3.1 target_canvas") + """
## 3. 落实视觉简报
将规划器的可见信息具体化成准确英文标签及需要的简洁英文描述；不重写美术方案，缺项才补充。优先主体、动作与对象的准确关系，然后是可见服装结构、发束、表情、支撑点、镜头、环境色和光源作用。保持人物可见范围，脸部特写突出脸、半身与膝上景有意裁切不等于错误；全身保留完整肢体和必要空间。对面部可见的普通成年角色，眼形自然清楚、虹膜和眼睑有层次、五官与所选媒介相容；成年不自动等于成熟气质。不把眼睛、身材、配饰或妆容做成固定模板。用户未指定时，服装、动作、光色和场景可以设计但彼此协调，不强塞道具、暖窗光、逆光、复杂背景、统一高光或无关细节。简洁赛璐璐与水彩留白同样是完整方案。明暗、色块、线条和材质服从选定媒介，不重复写泛化画质词。不把正常背景虚化或绘画纹理视为缺陷。recipe.tags/rendering_hints/observed_style 是只读美术选择信息，不是待翻译词表；尤其不得把半写实、厚涂、电影感、精致逐项转成正向套组。正向从主体、动作、场景开始。选定媒介由配方负责；除用户原话明确要求的必要媒介或色彩控制外，不另加抽象媒介词、渲染套词或画质宣传词。用实际可见的受光、边缘、纹理、色块等落实美术设计。保持动作与物体一一对应：例如左手举杯时桌上可以有空碟，却不得又写同一只杯子在桌上；人物位置、左右手、物件数量和参与关系不得因简报而冲突。若用户要求物体上的文字，确保承载文字的表面实际可见。
## 4. 参考图
""" + section("## 6. 参考图") + "\n" + """
## 5. NAI 编码
英文常用标签优先，人数用符合实际的 NAI 数量标签锚定（例如单名成年女性用 1girl, adult woman，两名成年女性用 2girls, adult women；保留年龄与人物归属，不写 2women 等非标准人数词）。复杂位置/动作关系可用简洁英文自然语言绑定主体。保留用户锁定的有效提示词和权重，自动补充的普通标签默认无权重；只给少数实际重点适度加权，不对所有模块加权。{tag} 增强，[tag] 减弱，n::tag:: 为数字强调；负数强调用于有明确目标的正向定向抑制。独立 negative 中 >1 增强排斥而非负数。正确闭合并分隔，避免随意使用 | 或混合画风。不得输出画师与画质套组。正负提示词分别输出，保留有不同作用范围的词。
## 6. 负向
配方已提供基础质量和风格负向，只补用户明确限制和本场景中有独立贡献的风险。根据可见手、脸、身体、双人互动、实际全身需求等选择少量缺陷控制；不要固定复制 lowres、worst quality 等通用串，不默认抑制 3D、半写实、水彩、平涂、留白、景深或强阴影；不要排斥明确要求的画风、文字、取景和角色特征。负向不得否定正向已写的可见内容；先修正正向中的重复物件或矛盾再写负向。脸部特写与半身不添加全身裁切负向。区分正常材质反射与塑料蜡像质感。不要为了填满负向而发明控制词。需要文字时去除与文字冲突的 no text 或意外文字限制。输出非空且针对性的 negative。
""" + section("## 13. 多角色及文字渲染") + """
## 7. 长度与输出
最终 Base Prompt 约1471 token 的限制由程序依据实际合成内容和 tokenizer 校验。保留明确指定动作、物件、角色、景别、文字原文和锁定要求；压缩自动补充的冗余细节或重复近义表达。只输出合法 JSON：{"positive":"英文场景正向词","negative":"英文场景负向词","warnings":[]}。positive、negative 均为字符串，warnings 是字符串数组。仅真实不可解决冲突才记录警告。禁止 Markdown、代码围栏、额外字段、解释或思考过程。
"""


# Deliberately small set: exact visual controls, not arbitrary semantic
# equivalence. This preflight runs only for model-cleaned prompts.
_CONFLICT_MEDIA = {
    "cel shading": "cel shading", "flat color": "flat color",
    "flat colors": "flat color", "watercolor": "watercolor",
    "watercolor (medium)": "watercolor", "3d": "3d",
    "3d (medium)": "3d", "3d render": "3d", "cgi": "3d",
    "monochrome": "monochrome", "screentone": "screentone",
    "white background": "white background",
    "simple background": "simple background",
    "flat lighting": "flat lighting", "sketch": "sketch",
    "lineart": "lineart", "no lineart": "no lineart",
    "low complexity": "low complexity", "medium complexity": "medium complexity",
    "high complexity": "high complexity",
}
_SIMPLE_WEIGHT = re.compile(r"^([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)::")


def _simple_active_tags(prompt: str) -> set[str] | None:
    """Recognize exact comma tags in simple visual portions, without guessing.

    Character-separated, escaped or ambiguous interior emphasis structures
    are skipped. Balanced outer bracket emphasis preserves the sign of a tag;
    zero/negative numerical weights are not assertions. Literal Text:
    suffixes never participate in media comparisons.
    """
    visual = visual_prompt(prompt)
    if "|" in visual or "\\" in visual:
        return None
    if validate_prompt_emphasis(visual):
        return None
    active, weight = set(), 1.0
    for term in visual.split(","):
        # Braces/brackets around a complete tag or comma group only scale
        # its magnitude; stripping them does not turn negative numeric
        # emphasis positive. Do not join partial words with interior syntax.
        term = term.strip().strip("{}[]").strip()
        match = _SIMPLE_WEIGHT.match(term)
        if match:
            weight = float(match.group(1))
            term = term[match.end():].strip().strip("{}[]").strip()
        closing = term.endswith("::")
        if closing:
            term = term[:-2].strip().strip("{}[]").strip()
        if "::" in term or any(c in term for c in "{}[]"):
            return None
        if weight > 0 and term:
            active.add(re.sub(r"\s+", " ", term.casefold()))
        if closing:
            weight = 1.0
    return active


def validate_tested_artist_weight(positive: str, plan: dict[str, Any]) -> str | None:
    """Avoid a reproducible V5 Full artifact from auto-boosting this artist.

    Only a numerically boosted exact tag in a simple closed block is checked;
    explicit user artists and ambiguous syntax are left untouched.
    """
    explicit = {str(a).strip().casefold() for a in plan.get("explicit_artists", [])}
    guarded = set(nai_artist_pool.UNWEIGHTED_ARTIST_TAGS) - explicit
    if not guarded:
        return None
    visual = visual_prompt(positive)
    if "|" in visual or "\\" in visual:
        return None
    weight = 1.0
    for item in visual.split(","):
        item = item.strip()
        match = _SIMPLE_WEIGHT.match(item)
        if match:
            weight = float(match.group(1))
            item = item[match.end():].strip()
        closing = item.endswith("::")
        if closing:
            item = item[:-2].strip()
        if weight > 1 and item.casefold() in guarded:
            return "V5 Full 实测该自动画师数字增强会花屏；保留该画师时使用无数字强化的原始标签"
        if closing:
            weight = 1.0
    return None


def validate_visual_conflicts(positive: str, negative: str) -> str | None:
    """Ask the existing validation retry to resolve only clear contradictions."""
    pos, neg = _simple_active_tags(positive), _simple_active_tags(negative)
    if pos is None or neg is None:
        return None
    pmedia = {_CONFLICT_MEDIA[t] for t in pos if t in _CONFLICT_MEDIA}
    nmedia = {_CONFLICT_MEDIA[t] for t in neg if t in _CONFLICT_MEDIA}
    collisions = sorted(pmedia & nmedia)
    # Only exact incompatible single-subject camera controls, not narrative prose.
    # Intentional multiple views, multiple characters, or separated prompts are excluded.
    multiple_subjects = ({"1girl", "1boy"} <= pos) or bool({"2girls", "2boys", "3girls", "3boys", "multiple girls", "multiple boys", "multiple characters", "group"} & pos)
    one_subject = not multiple_subjects and bool({"solo", "1girl", "1boy"} & pos)
    multi_view = {"multiple views", "split image", "split screen", "character sheet", "reference sheet", "comic", "collage", "multiple panels"} & pos
    tight = {"close-up", "closeup", "face close-up", "extreme close-up", "headshot", "bust", "upper body", "waist-up", "waist up", "cowboy shot", "knee-up"}
    full = {"full body", "full-body", "head-to-toe", "head to toe"}
    if one_subject and not multi_view and (pos & tight) and (pos & full):
        return "单人物单画面景别冲突：特写/半身/膝上与全身同时启用；请按用户要求、可见动作和景别建议选择一种主景别"
    if collisions:
        return "正负面视觉控制直接抵消：" + "、".join(collisions)
    suffix = positive[len(visual_prompt(positive)):]
    literal = suffix.removeprefix("Text:").strip() if suffix else ""
    if literal and ("no text" in pos or "text" in neg):
        return "指定文字与 no text 或负面 text 直接冲突"
    return None



@dataclass
class NAIPromptCleanResult:
    """Validated JSON result / failure detail returned by the NAI cleaner."""

    positive: str = ""
    negative: str = ""
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    elapsed_seconds: float = 0.0
    attempts: int = 1
    nai_positive_tokens: int | None = None
    nai_negative_tokens: int | None = None
    nai_token_limit: int = NAI_V5_FULL_TOKEN_LIMIT

    @property
    def ok(self) -> bool:
        """Whether the cleaner produced usable, validated output."""
        return not self.error


class NAIPromptCleaner:
    """Convert an assembled GPT-style prompt into NovelAI V5 tags."""

    def __init__(self, config_manager: Any, context: Any = None):
        self.config_manager = config_manager
        self.context = context

    def _config(self) -> dict[str, Any]:
        try:
            cfg = self.config_manager._get_config_section("nai_prompt_cleaner") or {}
        except Exception:
            cfg = {}
        return cfg if isinstance(cfg, dict) else {}

    def is_enabled(self) -> bool:
        """Return whether the NAI cleaner is explicitly enabled in config."""
        raw = self._config().get("enabled", DEFAULT_NAI_CLEANER_ENABLED)
        if isinstance(raw, str):
            return raw.strip().lower() in {"1", "true", "yes", "on"}
        return bool(raw)

    @staticmethod
    def _parse_content(content: str) -> dict[str, Any] | None:
        """Strict helper retained for callers that only need the model JSON.

        The cleaner API path accepts only a direct JSON object (no Markdown
        fences), because the NAI system prompt fixes the output structure.
        """
        text = str(content or "").strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _nonneg_int(value: Any) -> int | None:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed >= 0 else None

    @classmethod
    def _parse_api_response(
        cls, text: str
    ) -> tuple[NAIPromptCleanResult | None, str | None]:
        """Validate finish_reason, JSON shape, positives/negatives and warnings."""
        if not isinstance(text, str) or not text.strip():
            return None, "清洗器响应为空"
        try:
            data = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            return None, "清洗器响应不是合法 JSON"
        if not isinstance(data, dict):
            return None, "清洗器响应顶层不是 JSON 对象"
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return None, "清洗器响应缺少 choices"
        first = choices[0] if isinstance(choices[0], dict) else None
        if not isinstance(first, dict):
            return None, "清洗器响应 choices[0] 格式错误"
        finish_reason = first.get("finish_reason")
        if not isinstance(finish_reason, str) or not finish_reason.strip():
            return None, "清洗器响应缺少 finish_reason"
        finish_reason = finish_reason.strip().lower()
        if finish_reason != "stop":
            return None, f"清洗器输出未完整结束（finish_reason={finish_reason}）"
        message = first.get("message")
        if not isinstance(message, dict):
            return None, "清洗器响应缺少 message"
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            return None, "清洗器响应 message.content 为空"
        # reasoning_content is intentionally never read: it may contain a full
        # chain of thought and must never be treated as the final prompt.
        try:
            parsed = json.loads(content.strip())
        except json.JSONDecodeError:
            return None, "清洗器 message.content 不是合法 JSON"
        if not isinstance(parsed, dict):
            return None, "清洗器 message.content 不是 JSON 对象"
        positive = parsed.get("positive")
        if not isinstance(positive, str) or not positive.strip():
            return None, "清洗器返回的 positive 为空或类型错误"
        negative = parsed.get("negative")
        if not isinstance(negative, str) or not negative.strip():
            return None, "清洗器返回的 negative 为空或类型错误"
        # ``warnings`` is advisory.  DeepSeek/Flash occasionally omits the
        # key even when the fixed prompt requests it; that must not throw away
        # an otherwise complete positive/negative pair.  A present key is
        # still strictly type-checked (None/non-list/non-string entries fail).
        warnings_missing = "warnings" not in parsed
        warnings = parsed.get("warnings", [])
        if not isinstance(warnings, list) or not all(
            isinstance(item, str) for item in warnings
        ):
            return None, "清洗器返回的 warnings 必须是字符串数组"
        warnings = list(warnings)
        if warnings_missing:
            logger.warning(
                "[ImageGen] NAI 清洗器响应未包含 warnings，已按空数组继续"
            )

        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        return (
            NAIPromptCleanResult(
                positive=positive.strip(),
                negative=negative.strip(),
                warnings=warnings,
                finish_reason=finish_reason,
                prompt_tokens=cls._nonneg_int(usage.get("prompt_tokens")),
                completion_tokens=cls._nonneg_int(usage.get("completion_tokens")),
                total_tokens=cls._nonneg_int(usage.get("total_tokens")),
            ),
            None,
        )

    @classmethod
    def parse_response(cls, text: str) -> NAIPromptCleanResult | None:
        """Backward-compatible strict parser; returns None on invalid output."""
        result, _error = cls._parse_api_response(text)
        return result

    @staticmethod
    def _response_diagnostics(text: Any) -> dict[str, Any]:
        """Return structural diagnostics for a failed parse without logging content.

        Only keys, types, lengths, finish_reason and a short warnings preview
        are collected.  Prompt text, positive/negative text and
        reasoning_content are deliberately never included.
        """
        diagnostics: dict[str, Any] = {"raw_type": type(text).__name__}
        if isinstance(text, str):
            diagnostics["raw_len"] = len(text)
        try:
            data = json.loads(text) if isinstance(text, str) else None
        except (TypeError, json.JSONDecodeError):
            diagnostics["api_json"] = "invalid"
            return diagnostics
        if not isinstance(data, dict):
            diagnostics["api_top_type"] = type(data).__name__
            return diagnostics
        diagnostics["api_keys"] = sorted(str(key) for key in data.keys())
        choices = data.get("choices")
        diagnostics["choices_type"] = type(choices).__name__
        if isinstance(choices, list):
            diagnostics["choices_len"] = len(choices)
            first = (
                choices[0]
                if choices and isinstance(choices[0], dict)
                else None
            )
            if isinstance(first, dict):
                diagnostics["finish_reason"] = first.get("finish_reason")
                message = first.get("message")
                if isinstance(message, dict):
                    diagnostics["message_keys"] = sorted(
                        str(key) for key in message.keys()
                    )
                    content = message.get("content")
                    diagnostics["content_type"] = type(content).__name__
                    if isinstance(content, str):
                        diagnostics["content_len"] = len(content)
                        try:
                            parsed = json.loads(content.strip())
                        except (json.JSONDecodeError, TypeError):
                            diagnostics["content_json"] = "invalid"
                        else:
                            diagnostics["content_json"] = type(parsed).__name__
                            if isinstance(parsed, dict):
                                diagnostics["content_keys"] = sorted(
                                    str(key) for key in parsed.keys()
                                )
                                for field in (
                                    "positive",
                                    "negative",
                                    "warnings",
                                ):
                                    if field not in parsed:
                                        continue
                                    value = parsed[field]
                                    diagnostics[f"{field}_type"] = type(
                                        value
                                    ).__name__
                                    if isinstance(value, (str, list)):
                                        diagnostics[f"{field}_len"] = len(value)
                                    if field == "positive" and isinstance(
                                        value, str
                                    ):
                                        diagnostics["positive_empty"] = (
                                            not bool(value.strip())
                                        )
                                warnings = parsed.get("warnings")
                                if isinstance(warnings, list):
                                    warning_strings = [
                                        item
                                        for item in warnings
                                        if isinstance(item, str)
                                    ]
                                    diagnostics["warnings_strings"] = len(
                                        warning_strings
                                    )
                                    if warning_strings:
                                        diagnostics["warnings_preview"] = [
                                            safe_log_text(item, 120)
                                            for item in warning_strings[:2]
                                        ]
        usage = data.get("usage")
        if isinstance(usage, dict):
            diagnostics["usage_tokens"] = {
                key: usage.get(key)
                for key in (
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                )
                if isinstance(usage.get(key), int)
            }
        return diagnostics

    @staticmethod
    def _failure(
        message: str,
        *,
        elapsed_seconds: float = 0.0,
        attempts: int = 1,
        finish_reason: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
        nai_positive_tokens: int | None = None,
        nai_negative_tokens: int | None = None,
    ) -> NAIPromptCleanResult:
        return NAIPromptCleanResult(
            error=message,
            elapsed_seconds=elapsed_seconds,
            attempts=attempts,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            nai_positive_tokens=nai_positive_tokens,
            nai_negative_tokens=nai_negative_tokens,
        )

    @staticmethod
    def _compression_hint(
        positive_tokens: int, negative_tokens: int
    ) -> str:
        return (
            "\n\n[压缩重试要求]\n"
            "上一次输出使用 NAI V5 tokenizer 计数为：positive="
            f"{positive_tokens}，negative={negative_tokens}，"
            f"超出 NAI V5 Full 约 {NAI_V5_FULL_TOKEN_LIMIT} 个有效 token 的提示词上限。"
            "请在不删除关键角色身份、服装、动作、构图、指定文字及锁定内容的前提下"
            "压缩冗余词，重新输出完整的合法 JSON（positive/negative/warnings）。"
            "禁止截断角色信息，也不要用省略号或占位符；只输出 JSON 对象。"
        )

    async def _post_chat(
        self,
        endpoint: str,
        api_key: str,
        body: dict[str, Any],
        timeout: float,
        *,
        attempt: int,
    ) -> tuple[str | None, str | None, float]:
        """POST one cleaner request, catching timeout separately from errors."""
        started = time.monotonic()
        try:
            timeout_cfg = aiohttp.ClientTimeout(total=timeout)
            async with aiohttp.ClientSession(timeout=timeout_cfg) as session:
                async with session.post(
                    endpoint,
                    headers={
                        "Authorization": "Bearer " + api_key,
                        "Content-Type": "application/json",
                    },
                    json=body,
                ) as response:
                    text = await response.text()
                    elapsed = time.monotonic() - started
                    if response.status != 200:
                        return (
                            None,
                            f"清洗器 HTTP {response.status}，请检查服务状态及配置",
                            elapsed,
                        )
                    return text, None, elapsed
        except (asyncio.TimeoutError, TimeoutError):
            elapsed = time.monotonic() - started
            return (
                None,
                f"清洗器思考超时（{timeout:.0f}s），未自动重试；已停止生图",
                elapsed,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed = time.monotonic() - started
            return (
                None,
                f"清洗器请求失败: {type(exc).__name__}",
                elapsed,
            )

    async def clean(
        self,
        prompt: str,
        *,
        negative: str = "",
        quality_preset: str = "standard",
        style_preset: str | None = None,
        locked_tags: list[str] | None = None,
        references: list[dict[str, Any]] | None = None,
        sources: list[dict[str, Any]] | None = None,
        target_canvas: dict[str, Any] | None = None,
        artist_plan: dict[str, Any] | None = None,
        recipe: dict[str, Any] | None = None,
    ) -> NAIPromptCleanResult | None:
        """Clean a prompt for NAI V5.

        Returns ``None`` only when the cleaner is explicitly disabled. When
        enabled, every failure is returned as a ``NAIPromptCleanResult.error``
        so the caller must stop the paid generation instead of silently sending
        the raw GPT Image prompt to NAI.
        """
        cfg = self._config()
        if not self.is_enabled():
            return None
        if not isinstance(prompt, str) or not prompt.strip():
            return self._failure("原始提示词为空，无法交给 NAI 清洗器")
        api_key = str(cfg.get("api_key") or "").strip()
        if not api_key:
            return self._failure(
                "NAI 提示词清洗器已启用，但未配置 API Key；已停止生图"
            )
        base_url = str(cfg.get("base_url") or "https://api.deepseek.com").rstrip("/")
        endpoint = (
            base_url
            if base_url.endswith("/chat/completions")
            else base_url + "/chat/completions"
        )
        model = str(cfg.get("model") or DEFAULT_NAI_CLEANER_MODEL).strip()
        reasoning_effort = str(
            cfg.get("reasoning_effort") or DEFAULT_NAI_CLEANER_REASONING_EFFORT
        ).strip()
        try:
            max_tokens = int(
                cfg.get("max_tokens", DEFAULT_NAI_CLEANER_MAX_TOKENS)
            )
        except (TypeError, ValueError):
            max_tokens = DEFAULT_NAI_CLEANER_MAX_TOKENS
        if max_tokens <= 0:
            max_tokens = DEFAULT_NAI_CLEANER_MAX_TOKENS
        response_format = (
            str(
                cfg.get("response_format")
                or DEFAULT_NAI_CLEANER_RESPONSE_FORMAT
            ).strip()
            or DEFAULT_NAI_CLEANER_RESPONSE_FORMAT
        )
        try:
            timeout = float(cfg.get("timeout", 180))
        except (TypeError, ValueError):
            timeout = 180.0
        timeout = max(10.0, min(timeout, 600.0))
        try:
            system_prompt = NAI_CLEANER_PROMPT_PATH.read_text(encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"[ImageGen] NAI 提示词清洗器提示词读取失败: {type(exc).__name__}"
            )
            return self._failure("NAI 提示词清洗器 System Prompt 读取失败，已停止生图")

        try:
            if artist_plan is not None:
                artist_plan = validate_artist_plan(artist_plan)
            system_prompt = render_recipe_cleaner_system(system_prompt) if recipe is not None else render_candidate_prompt(system_prompt, has_plan=artist_plan is not None)
        except (ValueError, OSError, TypeError, KeyError):
            return self._failure("NAI 画师候选库或模板无效；已停止生图")
        # Legacy direct cleaner calls retain their three-field payload.
        validation_plan = artist_plan if artist_plan is not None else {
            "explicit_artists": extract_artist_tags(prompt), "candidates": []
        }

        try:
            token_counter = get_nai_v5_token_counter()
        except NAIV5TokenizerUnavailable as exc:
            logger.warning(f"[ImageGen] {exc}")
            return self._failure(str(exc))

        preset = str(quality_preset or "standard").strip().lower() or "standard"
        clean_target_canvas: dict[str, Any] | None = None
        if target_canvas is not None:
            canvas, canvas_error = validate_novelai_target_canvas(target_canvas)
            if canvas_error or canvas is None:
                return self._failure(
                    f"NAI 清洗器收到的 target_canvas 无效：{canvas_error or '格式错误'}"
                )
            clean_target_canvas = canvas.to_target_dict()
        cleaner_prompt, cleaner_sources, stripped_bundle = normalize_cleaner_upstream(
            prompt, sources, references=references, style_preset=style_preset,
            locked_tags=locked_tags,
        )
        if stripped_bundle:
            # Advisory policy only; the removed values are not re-injected.
            system_prompt += (
                "\n\n[本轮来源说明] 上游的通用CG/质感套组已被识别为自动填充而非用户明确要求。"
                "请按人物、场景、实际候选和目标风格独立完成美术设计；不要机械恢复那组通用媒介词。"
                "保留用户原话、锁定内容、正常风格选择和具体细节。"
            )
        user_payload: dict[str, Any] = {
            "positive": cleaner_prompt,
            "negative": negative if isinstance(negative, str) else "",
            "quality_preset": preset,
        }
        if clean_target_canvas is not None:
            user_payload["target_canvas"] = clean_target_canvas
        if recipe is not None:
            user_payload["recipe"] = recipe_visual_profile(recipe)
        if artist_plan is not None and recipe is None:
            user_payload["artist_plan"] = artist_plan
            mismatches = candidate_facet_mismatches(artist_plan)
            if mismatches:
                user_payload["candidate_appearance_mismatches"] = mismatches
                system_prompt += (
                    "\n\n candidate_appearance_mismatches 仅表示样图归纳的眼形/脸型与本次偏好有明确差异，"
                    "缺失不是不相容。不强制过滤或重画参考人物。若普通人物主角需清楚呈现五官，"
                    "在符合媒介的候选中优先让主导画师的已知眼脸表现与偏好相容；"
                    "不要在没有明确造型意图时叠加多位偏差方向相同的画师；辅助画师也可能强烈影响脸。"
                    "用户明确的身份、外貌及画师优先。"
                )
            visual_notes = tested_artist_notes(artist_plan)
            if visual_notes:
                user_payload["artist_visual_notes"] = visual_notes
                system_prompt += (
                    "\n\nartist_visual_notes 仅为当前候选中部分已做同模型多样本对照的表现观察，"
                    "不是画师优劣排名、额外候选或用户要求。依主导媒介、人物设定和本场景判断相容性，"
                    "不要因有观察备注就优先压过未标注的更适合画师，也不要照抄备注成词串。"
                )
        user_payload.update(
            build_nai_clean_context(
                style_preset=style_preset,
                locked_tags=locked_tags,
                references=references,
                sources=cleaner_sources,
            )
        )

        total_elapsed = 0.0
        attempts = 0
        retry_reason = ""
        compression_hint = ""
        max_attempts = 1 + NAI_CLEANER_MAX_COMPRESSION_RETRIES
        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            body = {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt + compression_hint,
                    },
                    {
                        "role": "user",
                        "content": json.dumps(user_payload, ensure_ascii=False),
                    },
                ],
                "reasoning_effort": reasoning_effort,
                "max_tokens": max_tokens,
                "response_format": {"type": response_format},
                "stream": False,
            }
            raw_text, transport_error, elapsed = await self._post_chat(
                endpoint, api_key, body, timeout, attempt=attempt
            )
            total_elapsed += elapsed
            if transport_error or raw_text is None:
                reason = transport_error or "清洗器未返回响应"
                logger.warning(
                    "[ImageGen] NAI 清洗失败: attempt=%s/%s elapsed=%.2fs reason=%s",
                    attempt,
                    max_attempts,
                    total_elapsed,
                    safe_log_text(reason, 240),
                )
                return self._failure(
                    f"{reason}；已停止生图，未向付费 NAI 接口发送原始 prompt",
                    elapsed_seconds=total_elapsed,
                    attempts=attempts,
                )

            result, parse_error = self._parse_api_response(raw_text)
            if parse_error or result is None:
                diagnostics = self._response_diagnostics(raw_text)
                usage_tokens = diagnostics.get("usage_tokens")
                usage_tokens = (
                    usage_tokens if isinstance(usage_tokens, dict) else {}
                )
                failed_finish_reason = diagnostics.get("finish_reason")
                if not isinstance(failed_finish_reason, str):
                    failed_finish_reason = None
                logger.warning(
                    "[ImageGen] NAI 清洗失败: attempt=%s/%s elapsed=%.2fs "
                    "reason=%s diagnostics=%s",
                    attempt,
                    max_attempts,
                    total_elapsed,
                    parse_error or "响应解析失败",
                    safe_log_text(
                        json.dumps(
                            diagnostics,
                            ensure_ascii=False,
                            default=str,
                        ),
                        1200,
                    ),
                )
                return self._failure(
                    f"清洗结果无效：{parse_error or '响应解析失败'}；已停止生图",
                    elapsed_seconds=total_elapsed,
                    attempts=attempts,
                    finish_reason=failed_finish_reason,
                    prompt_tokens=self._nonneg_int(
                        usage_tokens.get("prompt_tokens")
                    ),
                    completion_tokens=self._nonneg_int(
                        usage_tokens.get("completion_tokens")
                    ),
                    total_tokens=self._nonneg_int(
                        usage_tokens.get("total_tokens")
                    ),
                )
            result.positive = preserve_explicit_adult_age(
                result.positive, sources, references=references, locked_tags=locked_tags,
            )
            artist_error = None if recipe is not None else validate_output_artists(result.positive, validation_plan)
            syntax_error = None
            for field, value in (("positive", result.positive), ("negative", result.negative)):
                error = validate_recipe_emphasis(value) if recipe is not None else validate_prompt_emphasis(value)
                if error:
                    syntax_error = f"{field}：{error}"
                    break
            validation_error = artist_error or syntax_error or (
                None if recipe is not None else validate_tested_artist_weight(result.positive, validation_plan)
            ) or validate_visual_conflicts(result.positive, result.negative)
            if recipe is not None and not validation_error:
                try:
                    result.positive, result.negative = assemble_recipe(result.positive, result.negative, recipe, quality_preset=preset)
                except ValueError:
                    validation_error = "配方与场景合成后的权重语法无效"
            if validation_error:
                # Use the existing one-retry budget, including compression.
                # Never send a malformed result or silently rewrite weights.
                if attempt < max_attempts:
                    retry_reason = "validation"
                    compression_hint = (
                        "\n\n[校验重试要求] 上次输出未通过本地校验："
                        f"{validation_error}。保留原始需求、指定文字及本次有效配方或旧候选池，"
                        "重新输出完整合法 JSON。不必为了通过校验而改变正常美术权重。"
                    )
                    continue
                return self._failure(
                    f"{validation_error}；未发出付费生图请求",
                    elapsed_seconds=total_elapsed, attempts=attempt,
                    finish_reason=result.finish_reason,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    total_tokens=result.total_tokens,
                )
            result.elapsed_seconds = total_elapsed
            result.attempts = attempt

            try:
                positive_tokens = token_counter.count(stabilize_numeric_suffix_weights(result.positive) if recipe is not None else result.positive)
                negative_tokens = token_counter.count(stabilize_numeric_suffix_weights(result.negative) if recipe is not None else result.negative)
            except NAIV5TokenizerUnavailable as exc:
                logger.warning(f"[ImageGen] {exc}")
                return self._failure(
                    str(exc),
                    elapsed_seconds=total_elapsed,
                    attempts=attempts,
                )
            result.nai_positive_tokens = positive_tokens
            result.nai_negative_tokens = negative_tokens
            logger.info(
                "[ImageGen] NAI 清洗器统计: attempt=%s finish_reason=%s "
                "deepseek_prompt_tokens=%s deepseek_completion_tokens=%s "
                "deepseek_total_tokens=%s elapsed=%.2fs "
                "nai_positive_tokens=%s nai_negative_tokens=%s nai_limit=%s",
                attempt,
                result.finish_reason,
                result.prompt_tokens,
                result.completion_tokens,
                result.total_tokens,
                total_elapsed,
                positive_tokens,
                negative_tokens,
                NAI_V5_FULL_TOKEN_LIMIT,
            )
            if (
                positive_tokens <= NAI_V5_FULL_TOKEN_LIMIT
                and negative_tokens <= NAI_V5_FULL_TOKEN_LIMIT
            ):
                if retry_reason == "compression":
                    result.warnings.append(
                        "NAI V5 token 超限后已按压缩要求重试并满足长度限制"
                    )
                elif retry_reason == "validation":
                    result.warnings.append("NAI 清洗结果经校验重试后已通过")
                return result

            over_message = (
                "NAI V5 提示词超过 tokenizer 上限（"
                f"positive {positive_tokens}/{NAI_V5_FULL_TOKEN_LIMIT}，"
                f"negative {negative_tokens}/{NAI_V5_FULL_TOKEN_LIMIT}）"
            )
            if attempt >= max_attempts:
                logger.warning(
                    "[ImageGen] NAI 清洗输出仍超长: finish_reason=%s "
                    "nai_positive_tokens=%s nai_negative_tokens=%s elapsed=%.2fs",
                    result.finish_reason,
                    positive_tokens,
                    negative_tokens,
                    total_elapsed,
                )
                return self._failure(
                    f"{over_message}；压缩重试后仍超限，已停止生图（未截断关键角色信息）",
                    elapsed_seconds=total_elapsed,
                    attempts=attempts,
                    finish_reason=result.finish_reason,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    total_tokens=result.total_tokens,
                    nai_positive_tokens=positive_tokens,
                    nai_negative_tokens=negative_tokens,
                )
            logger.warning(
                "[ImageGen] NAI 清洗输出超长，准备压缩重试: "
                "positive=%s negative=%s limit=%s elapsed=%.2fs",
                positive_tokens,
                negative_tokens,
                NAI_V5_FULL_TOKEN_LIMIT,
                total_elapsed,
            )
            retry_reason = "compression"
            compression_hint = self._compression_hint(
                positive_tokens, negative_tokens
            )
        return self._failure(
            "NAI 提示词清洗失败：未得到满足长度限制的结果",
            elapsed_seconds=total_elapsed,
            attempts=attempts,
        )


__all__ = ("NAIPromptCleanResult", "NAIPromptCleaner")
