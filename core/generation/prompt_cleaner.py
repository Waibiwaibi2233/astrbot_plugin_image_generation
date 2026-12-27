from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import aiohttp
from astrbot.api import logger

CLEANER_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "image_prompt_cleaner.txt"


class PromptCleaner:
    """Clean the final image prompt with a dedicated text model."""

    def __init__(self, config_manager: Any, context: Any = None):
        self.config_manager = config_manager
        self.context = context

    def _config(self) -> dict[str, Any]:
        try:
            cfg = self.config_manager._get_config_section("prompt_cleaner") or {}
        except Exception:
            cfg = {}
        return cfg if isinstance(cfg, dict) else {}

    async def clean(self, prompt: str, umo: str | None = None) -> str | None:
        cfg = self._config()
        if not cfg.get("enabled", True):
            return None
        if not prompt or not prompt.strip():
            return None
        base_url = str(cfg.get("base_url") or "").strip().rstrip("/")
        api_key = str(cfg.get("api_key") or "").strip()
        model = str(cfg.get("model") or "").strip()
        # timeout 可能被写成 null/字符串/负数，float() 会抛 TypeError/ValueError。
        # 这一行在下面的 try 之外，异常会直接冒到 executor 中断整次生图，
        # 所以必须自己兜住，坏值一律退回 60 秒。
        try:
            timeout = float(cfg.get("timeout", 60))
        except (TypeError, ValueError):
            timeout = 60.0
        timeout = max(5.0, min(timeout, 180.0))
        if not api_key or not base_url or not model:
            logger.debug("[ImageGen] 清洗器需配置接口地址、模型及 api_key")
            return None
        try:
            system_prompt = CLEANER_PROMPT_PATH.read_text(encoding="utf-8")
        except Exception as exc:
            logger.debug(f"[ImageGen] 清洗器提示词读取失败: {exc}")
            return None

        async def request_once(max_tokens: int) -> str:
            body = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens,
            }
            timeout_cfg = aiohttp.ClientTimeout(total=timeout)
            async with aiohttp.ClientSession(timeout=timeout_cfg) as session:
                async with session.post(
                    base_url + "/chat/completions",
                    headers={
                        "Authorization": "Bearer " + api_key,
                        "Content-Type": "application/json",
                    },
                    json=body,
                ) as response:
                    text = await response.text()
                    if response.status != 200:
                        logger.debug(
                            f"[ImageGen] 清洗器 HTTP {response.status}: {text[:160]}"
                        )
                        return ""
                    return self._parse(text)

        try:
            cleaned = (await request_once(4000)).strip()
            if not cleaned:
                logger.debug("[ImageGen] 清洗器首次返回空文本，重试一次")
                cleaned = (await request_once(6000)).strip()
            if not cleaned:
                logger.debug("[ImageGen] 清洗器返回空文本，回退原文")
                return None
            return cleaned
        except Exception as exc:
            logger.debug(f"[ImageGen] 提示词清洗失败: {type(exc).__name__}: {exc}")
            return None

    @staticmethod
    def _parse(text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        if text.startswith("{"):
            try:
                data = json.loads(text)
                choices = data.get("choices") or []
                if not choices or not isinstance(choices, list):
                    return ""
                content = (choices[0] or {}).get("message", {}).get("content")
                # content 可能是 null / 数组 / 对象：str() 会得到 "None" 或
                # 把整个结构塞进提示词，并让调用方误判为清洗成功。
                # 只接受非空字符串，其余按失败回退原文。
                if not isinstance(content, str):
                    return ""
                return content
            except Exception:
                pass
        parts: list[str] = []
        for line in text.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            try:
                data = json.loads(payload)
                parts.append(
                    data.get("choices", [{}])[0].get("delta", {}).get("content", "")
                    or ""
                )
            except Exception:
                continue
        return "".join(parts)
