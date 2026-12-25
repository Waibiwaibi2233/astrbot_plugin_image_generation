"""Conservative source-aware reduction of an upstream default style bundle.

This is not a style allowlist or a rewriting filter for user-native prompts.
It applies only to known automatically assembled text with an independent
current user message. An explicit or inherited style and references win.
"""
from __future__ import annotations

import re
from typing import Any

# Narrow exact aliases; do not guess from substrings or rewrite natural prose.
_GENERIC_BUNDLE = frozenset({
    "game cg", "anime game cg", "commercial game cg",
    "refined anime game cg", "high-precision anime game cg",
    "detailed illustration", "refined anime illustration",
    "official art", "polished game illustration", "commercial quality",
    "高品质游戏cg质感二次元插画", "高精度游戏cg质感", "高品质商业游戏cg",
    "精致动漫插画", "高品质二次元插画", "高质量二次元插画",
})
# These are only removed in the presence of the above redundant bundle.
_BUNDLE_FOLLOWERS = frozenset({
    "high complexity", "ultra complexity", "cinematic lighting",
    "glossy highlights", "water gloss", "水光质感",
    "精致细腻的细节", "电影级光影渲染", "华丽的材质表现", "高复杂度",
})
_MEDIA_INTENT = re.compile(
    r"赛璐璐|平涂|清线|线稿|漫画|厚涂|水彩|油画|插画风格|手绘|三渲二|三维|"
    r"2\.?5\s*d|3\s*d|NPR|(?<![a-z])CG(?![a-z])|游戏(?:宣传|美术|画风|渲染)|写真|摄影|"
    r"像素|复古|国风|日系|画师|画风|风格|同款|同样|参考|原图|上一张|上张|之前|"
    r"接着|继续|再来|改图|保持|照着|上次|照旧|一样|沿用|类似|原样|按.{0,8}画|artist:|style|render|"
    r"cel shading|watercolor|oil painting|lineart|animation|photorealistic|realistic",
    re.I,
)
_LIGHT_INTENT = re.compile(r"光|亮|反射|材质|质感|渐变|电影|gloss|lighting|highlight|reflect", re.I)
_DETAIL_INTENT = re.compile(r"细节丰富|超(?:高|多)细节|高复杂度|繁复|复杂(?:度|构图)|rich detail|high complexity|ultra complexity", re.I)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def strip_upstream_art_bundle(
    scene: str,
    user_message: str,
    *,
    has_reference: bool = False,
    style_preset: str | None = None,
    locked_tags: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Remove a redundant auto-CG bundle only when provenance is unambiguous.

    No alteration for a user-specified style, continuations/reference imagery,
    explicit raw syntax, weights, character-separated prompts or literal text.
    At least three exact bundle terms, including a generic medium/quality anchor, establish the bundle. Retain all
    unrelated visual content and any exact user/locked concepts.
    """
    if not isinstance(scene, str) or not isinstance(user_message, str):
        return scene, []
    current = user_message.strip()
    if (
        not current or len(current) < 5 or has_reference or style_preset
        or _MEDIA_INTENT.search(current) or "artist:" in scene.casefold()
        or any(marker in scene for marker in ("::", "{", "}", "[", "]", "|", "\\", "\n"))
        or re.search(r"(?<!\w)text:", scene, re.I)
    ):
        return scene, []
    parts = re.split(r"[,，]", scene)
    normalized = [_norm(p) for p in parts]
    hits = set(normalized) & (_GENERIC_BUNDLE | _BUNDLE_FOLLOWERS)
    if not (hits & _GENERIC_BUNDLE) or len(hits) < 3:
        return scene, []
    protected = _norm(current + " " + " ".join(str(t) for t in (locked_tags or [])))
    removed, kept = [], []
    for part, tag in zip(parts, normalized):
        is_generic = tag in _GENERIC_BUNDLE
        is_follower = (
            tag in _BUNDLE_FOLLOWERS
            and not (_LIGHT_INTENT.search(current) if tag not in {"high complexity", "ultra complexity", "高复杂度", "精致细腻的细节"} else _DETAIL_INTENT.search(current))
        )
        if (is_generic or is_follower) and tag and tag not in protected:
            removed.append(part.strip())
        else:
            kept.append(part.strip())
    if not removed or not any(kept):
        return scene, []
    separator = "，" if "，" in scene and "," not in scene else ", "
    return separator.join(p for p in kept if p), removed


def normalize_cleaner_upstream(
    prompt: str,
    sources: list[dict[str, Any]] | None,
    *,
    references: list[dict[str, Any]] | None,
    style_preset: str | None,
    locked_tags: list[str] | None,
) -> tuple[str, list[dict[str, Any]] | None, list[str]]:
    """Only replace the exact auto-source span in the cleaner's local input.

    The durable raw task/source metadata is unchanged. Skip when the
    upstream fragment cannot be located uniquely, or a direct user source
    was supplied; template/persona fragments remain untouched.
    """
    if not sources or any(isinstance(s, dict) and s.get("source") == "user" for s in sources):
        return prompt, sources, []
    messages = [s.get("text") for s in sources if isinstance(s, dict) and s.get("source") == "user_message"]
    upstream = [s for s in sources if isinstance(s, dict) and s.get("source") == "upstream"]
    if len(messages) != 1 or len(upstream) != 1:
        return prompt, sources, []
    source = upstream[0]
    original = source.get("text")
    if not isinstance(original, str) or not isinstance(messages[0], str) or not original or len(original) >= 4000 or prompt.count(original) != 1:
        return prompt, sources, []
    changed, removed = strip_upstream_art_bundle(
        original, messages[0], has_reference=bool(references),
        style_preset=style_preset, locked_tags=locked_tags,
    )
    if not removed:
        return prompt, sources, []
    cleaned_sources = [dict(s, text=changed) if s is source else dict(s) if isinstance(s, dict) else s for s in sources]
    return prompt.replace(original, changed, 1), cleaned_sources, removed

# Model-side observations of these exact tags in controlled multi-sample tests.
# This is not a global score or a restriction on untested artists.
_ARTIST_OBSERVATIONS: dict[str, str] = {}


def tested_artist_notes(plan: dict[str, Any] | None) -> dict[str, str]:
    """Show observations only for already sampled, known exact candidate tags."""
    if not isinstance(plan, dict):
        return {}
    return {
        item["tag"]: _ARTIST_OBSERVATIONS[item["tag"]]
        for item in plan.get("candidates", [])
        if isinstance(item, dict) and isinstance(item.get("tag"), str)
        and item["tag"] in _ARTIST_OBSERVATIONS
    }


def candidate_facet_mismatches(plan: dict[str, Any] | None) -> dict[str, list[str]]:
    """Describe known conflicts with requested eyes/face; missing data isn't a conflict.

    Only advisory information about the already-sampled candidates. Never
    exclude or draw an artist, invent unknown visual traits or constrain age,
    style or expression. Explicit requested artists are outside this heuristic.
    """
    if not isinstance(plan, dict):
        return {}
    pref = plan.get("character_style")
    if not isinstance(pref, dict):
        return {}
    result = {}
    for candidate in plan.get("candidates", []):
        if not isinstance(candidate, dict):
            continue
        tag, known = candidate.get("tag"), candidate.get("character_facets")
        if not isinstance(tag, str) or not isinstance(known, dict):
            continue
        different = []
        for axis in ("eyes", "face"):
            want = pref.get(axis)
            actual = known.get(axis)
            if isinstance(want,list) and isinstance(actual,list) and want and actual and not set(want).intersection(actual):
                different.append(axis)
        if different:
            result[tag] = different
    return result


_ADULT_WOMAN = re.compile(r"成年(?:女|女性|女子)|成人女性|adult\s+(?:woman|female)|young adult woman", re.I)
_ADULT_MAN = re.compile(r"成年(?:男|男性|男子)|成人男性|adult\s+(?:man|male)|young adult man", re.I)
_MATURITY = re.compile(r"成熟|御姐|中年|老年|年长|高龄|大叔|mature|middle.aged|elderly|older", re.I)
_NUMERIC_PREFIX = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?::")


def preserve_explicit_adult_age(
    positive: str, sources: list[dict[str, Any]] | None,
    *, references: list[dict[str, Any]] | None = None,
    locked_tags: list[str] | None = None,
) -> str:
    """Do not silently convert a generic adult into a mature-aged character.

    Only exact unweighted generated mature female/male tags are replaced
    (or deduplicated) when the current user expressly requested an adult.
    Preserve explicit maturity, all native/direct prompts, references,
    weighted scopes, unspecified age, multiple-person/segment ambiguity.
    """
    if not sources or references or any(
        isinstance(s, dict) and s.get("source") == "user" for s in sources
    ) or not any(isinstance(s, dict) and s.get("source") == "upstream" for s in sources):
        return positive
    messages = [s.get("text") for s in sources if isinstance(s, dict) and s.get("source") == "user_message"]
    if len(messages) != 1 or not isinstance(messages[0],str):
        return positive
    usr = messages[0]
    if _MATURITY.search(usr + " " + " ".join(str(x) for x in (locked_tags or []))):
        return positive
    female, male = bool(_ADULT_WOMAN.search(usr)), bool(_ADULT_MAN.search(usr))
    if female == male or re.search(r"多(?:个|位|人)|两(?:个|位|人)|双人|三人|\b(?:2girls|2boys|multiple|pair|couple)\b", usr, re.I):
        return positive
    if any(marker in positive for marker in ("|", chr(92), "{", "}", "[", "]", chr(10))) or re.search(r"(?<!\w)Text:",positive):
        return positive
    old, new, synonyms = (
        ("mature female", "adult woman", {"adult woman","adult female"}) if female
        else ("mature male","adult man",{"adult man","adult male"})
    )
    if old not in positive.casefold():
        return positive
    parts=positive.split(",")
    tags=[_norm(t) for t in parts]
    if any(t in {"2girls","2boys","multiple girls","multiple boys","group"} for t in tags):
        return positive
    already = any(t in synonyms for t in tags)
    out=[]
    weighted=False
    changed=False
    for part, tag in zip(parts,tags):
        term=part.strip()
        if _NUMERIC_PREFIX.match(term):
            weighted=True
        if not weighted and tag == old:
            changed=True
            if not already:
                out.append(new)
                already=True
        else:
            out.append(term)
        if term.endswith("::"):
            weighted=False
    return ", ".join(out) if changed else positive
