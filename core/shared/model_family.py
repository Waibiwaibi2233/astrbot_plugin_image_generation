"""Best-effort model family names used to prevent unsafe cross-family fallback."""

from __future__ import annotations

from typing import Any

from .types import AdapterType


def model_family_for(
    model_key: str, adapter_config: Any = None
) -> str:
    """Return a coarse model family, not a provider/channel name.

    GPT Image model keys from different channels share one family; a NovelAI
    key never shares a family with an OpenAI-compatible/GPT Image model.
    """
    adapter_type = getattr(adapter_config, "type", None)
    if adapter_type == AdapterType.NOVELAI:
        return "novelai"
    key = str(model_key or "").strip().lower()
    name = key.split("/", 1)[1] if "/" in key else key
    model = str(getattr(adapter_config, "model", "") or "").strip().lower()
    probe = name or model
    if probe.startswith("nai-") or "novelai" in probe:
        return "novelai"
    if "gpt-image" in probe or probe.startswith("gpt-"):
        return "gpt-image"
    if "flux" in probe:
        return "flux"
    if "gemini" in probe:
        return "gemini"
    if "grok" in probe:
        return "grok"
    if "qwen-image" in probe or "qwen_image" in probe:
        return "qwen-image"
    if "z-image" in probe or "zimage" in probe:
        return "z-image"
    if "krea" in probe:
        return "krea"
    if "moss" in probe:
        return "moss"
    if not probe:
        return key
    return probe.split("-", 1)[0]


__all__ = ("model_family_for",)
