"""Local style-candidate sampling; no model or network calls."""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any

CATALOG_PATH = Path(__file__).with_name("nai_artist_catalog.json")
CATEGORY_IDS = tuple("ABCDEFGHIJKLMNO")
MAX_CATEGORIES = 3
# Independent character-appearance facets. These are sample-derived selection
# hints, not rendering categories or requirements to alter a character.
CHARACTER_FACETS = {
    "eyes": ("round", "natural", "slender"),
    "face": ("round", "soft", "defined"),
    "presentation": ("cute", "gentle", "cool", "elegant", "cartoon", "neutral"),
}
# Delimiters used in NAI prompt syntax; artist names may contain parentheses.
_ARTIST_RE = re.compile(r"(?<![A-Za-z0-9_])artist:[^,，。；！？、\n\r:{}\[\]|]+", re.IGNORECASE)
HISTORY_TASKS = 5
MAX_ARTISTS = 8
ARTIST_PLAN_MARKER = "{{NAI_ARTIST_PLAN_RULES}}"
ARTIST_LIMIT_MARKER = "{{NAI_MAX_ARTISTS}}"
_TEXT_SUFFIX_RE = re.compile(r"(?<!\w)Text:")
_WEIGHT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_WEIGHT_LIKE_RE = re.compile(r"(?:[+\-.0-9][+\-.0-9eE]*|[+-]?(?:nan|inf(?:inity)?))\Z", re.I)


def visual_prompt(prompt: str) -> str:
    """Text: is a literal rendering suffix, not additional visual tags."""
    match = _TEXT_SUFFIX_RE.search(prompt)
    return prompt[:match.start()] if match else prompt


def validate_prompt_emphasis(prompt: str) -> str | None:
    """Check closed emphasis for cleaner output, not an arbitrary NAI grammar limit.

    A bare :: resets all active emphasis, including curly/square brackets
    (official NAI syntax). The literal Text: suffix and escaped delimiters are
    excluded. Parentheses in tag names are not NAI emphasis.
    Unclosed emphasis at EOF is rejected as a cleaner quality policy.
    """
    visual = visual_prompt(prompt)
    for segment in re.split(r"(?<!\\)\|", visual):
        # The current adapter does not construct separate character captions.
        # Existing character segments are checked independently, never merged.
        level = 0
        numeric = False
        i = 0
        while i < len(segment):
            char = segment[i]
            if char == "\\":
                i += 2
                continue
            if segment.startswith("::", i):
                prefix = re.search(r"[^\s,{}\[\]:|]+$", segment[:i])
                token = prefix.group() if prefix else ""
                if token and _WEIGHT_LIKE_RE.fullmatch(token):
                    if not _WEIGHT_RE.fullmatch(token):
                        return "数字权重格式无效"
                    try:
                        if not math.isfinite(float(token)):
                            return "数字权重必须为有限数值"
                    except (OverflowError, ValueError):
                        return "数字权重格式无效"
                    if numeric:
                        return "前一个数字权重块未闭合"
                    numeric = True
                else:
                    if not numeric and level == 0:
                        return "存在无对应起始的权重结束符"
                    numeric = False
                    level = 0
                i += 2
                continue
            # NAI symbols act as inverse multipliers; do not impose strict
            # stack nesting beyond the official equivalent net balance.
            if char in "{]":
                level += 1
            elif char in "}[":
                level -= 1
            i += 1
        if numeric:
            return "数字权重块未闭合"
        if level:
            return "花括号或方括号权重未闭合"
    return None


def normalize_categories(value: Any) -> list[str]:
    # Some tool-call bridges stringify an array. Accept only unambiguous
    # category codes or a JSON array, never infer codes from prose.
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("["):
            try:
                value = json.loads(value)
            except (ValueError, TypeError):
                return []
        elif re.fullmatch(r"[A-Oa-o](?:[\s,，/、+]+[A-Oa-o])*", value):
            value = re.split(r"[\s,，/、+]+", value)
        else:
            return []
    if not isinstance(value, (tuple, list)):
        return []
    out = []
    for item in value:
        if isinstance(item, str):
            code = item.strip().upper()
            if code in CATEGORY_IDS and code not in out:
                out.append(code)
    return out[:MAX_CATEGORIES]


def normalize_primary_category(value: Any, categories: Any) -> str | None:
    """Only a main style among 2–3 explicitly chosen categories is meaningful."""
    chosen = normalize_categories(categories)
    if len(chosen) < 2 or not isinstance(value, str):
        return None
    code = value.strip().upper()
    return code if code in chosen else None


def normalize_character_style(value: Any) -> dict[str, list[str]]:
    """Whitelist independent, optional visual preferences; never pass free text."""
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return {}
    if not isinstance(value, dict):
        return {}
    out = {}
    for key, allowed in CHARACTER_FACETS.items():
        values = value.get(key)
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, (tuple, list)):
            continue
        seen = {
            item.strip().casefold()
            for item in values
            if isinstance(item, str) and item.strip().casefold() in allowed
        }
        labels = [label for label in allowed if label in seen]
        if labels:
            out[key] = labels
    return out


def normalize_character_style_source(value: Any) -> str:
    """A missing, malformed or mixed-origin preference is treated as inferred."""
    if isinstance(value, str) and value.strip().casefold() == "explicit":
        return "explicit"
    return "inferred"


def normalize_count(value: Any) -> int | None:
    # An omitted value is distinct from explicitly selecting no artists.
    return value if type(value) is int and 0 <= value <= MAX_ARTISTS else None


def extract_artist_tags(prompt: Any) -> list[str]:
    if not isinstance(prompt, str):
        return []
    out = []
    for match in _ARTIST_RE.finditer(visual_prompt(prompt)):
        tag = match.group().strip()
        if len(tag) > 7 and tag not in out:
            out.append(tag)
    return out


def _key(tag: str) -> str:
    return " ".join(tag.strip().casefold().split())


# Optional artist stability exceptions; the community build ships no private rules.
UNWEIGHTED_ARTIST_TAGS: frozenset[str] = frozenset()
_EMPHASIS_TOKENS = re.compile(r"\\.|::|[{}\[\]|]")


def _weight_group_spans(text: str) -> list[tuple[int, int, int, int, str, str]]:
    """Find balanced numerical and bracket groups without interpreting tag text."""
    stack: list[tuple[int, int, str]] = []
    groups = []
    for match in _EMPHASIS_TOKENS.finditer(text):
        value = match.group()
        if value.startswith("\\"):
            continue
        if value == "|":
            stack.clear()
        elif value == "::":
            prefix = re.search(r"[^\s,{}\[\]:|]+$", text[:match.start()])
            weight = prefix.group() if prefix else ""
            if _WEIGHT_RE.fullmatch(weight):
                stack.append((prefix.start(), match.end(), "number"))
            else:
                # A bare :: resets all emphasis. Only rewrite a normally
                # closed numerical group; do not invent semantics for malformed
                # or mixed-reset syntax.
                if stack and stack[-1][2] == "number":
                    start, body, _ = stack[-1]
                    groups.append((start, body, match.start(), match.end(),
                                   text[start:body], "::"))
                stack.clear()
        elif value in "{[":
            stack.append((match.start(), match.end(), value))
        elif stack and stack[-1][2] == ("{" if value == "}" else "["):
            start, body, _ = stack.pop()
            groups.append((start, body, match.start(), match.end(), text[start:body], value))
    return groups


def neutralize_unstable_artist_weights(prompt: str) -> str:
    """Neutralize named artist emphasis only, preserving other tag weights.

    For example 1.1::artist:x, artist:example guarded artist, hair:: becomes
    1.1::artist:x::, artist:example guarded artist, 1.1::hair::. Literal Text: and
    explicit zero/negative numeric emphasis are never altered. The raw
    malformed prompt is left intact rather than guessing its grammar.
    """
    original_visual = visual_prompt(prompt)
    if not (UNWEIGHTED_ARTIST_TAGS & {_key(t) for t in extract_artist_tags(original_visual)}):
        return prompt
    if validate_prompt_emphasis(original_visual):
        return prompt
    visual = original_visual
    # Each successful rewrite removes at least one enclosing weight operator
    # from a protected tag. Re-scan from innermost to outermost for nesting.
    while True:
        changed = False
        groups = _weight_group_spans(visual)
        for start, body, end_body, end, left, right in sorted(groups, key=lambda g: g[3]-g[0]):
            if any(
                outer_start <= start and end <= outer_end
                and outer_left.endswith("::") and float(outer_left[:-2]) <= 0
                for outer_start, _, _, outer_end, outer_left, _ in groups
            ):
                continue
            pieces = re.split(r"(?<!\\),", visual[body:end_body])
            matches = [_key(p) in UNWEIGHTED_ARTIST_TAGS for p in pieces]
            if not any(matches):
                continue
            result = []
            pending = []
            for piece, match in zip(pieces, matches):
                if match:
                    if pending:
                        run = ",".join(pending).strip(" ,\t\n\r")
                        if run:
                            result.append(left + run + right)
                        pending.clear()
                    result.append(piece.strip())
                else:
                    pending.append(piece)
            run = ",".join(pending).strip(" ,\t\n\r")
            if run:
                result.append(left + run + right)
            candidate = visual[:start] + ", ".join(result) + visual[end:]
            if candidate != visual and not validate_prompt_emphasis(candidate):
                visual = candidate
                changed = True
                break
        if not changed:
            break
    return visual + prompt[len(original_visual):]


def _read_catalog(path: Path = CATALOG_PATH) -> tuple[
    dict[str, dict[str, Any]], dict[str, dict[str, list[str]]], int
]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("NAI artist catalog invalid")
    groups = data.get("categories")
    if not isinstance(groups, dict) or set(groups) != set(CATEGORY_IDS):
        raise ValueError("NAI artist catalog invalid categories")
    for code, group in groups.items():
        if not isinstance(group, dict) or not isinstance(group.get("label"), str):
            raise ValueError(f"NAI artist catalog invalid group {code}")
        tags = group.get("tags")
        if not isinstance(tags, list) or any(
            not isinstance(t, str) or extract_artist_tags(t) != [t] for t in tags
        ):
            raise ValueError(f"NAI artist catalog invalid tags {code}")
    version = data.get("version", 2)
    if type(version) is not int or version < 2:
        raise ValueError("NAI artist catalog invalid version")
    all_tags = {t for group in groups.values() for t in group["tags"]}
    raw_facets = data.get("character_facets", {})
    # Unknown sample features remain unknown. Incomplete data is not fatal;
    # old catalogs without facets must continue to work.
    facets = {}
    if isinstance(raw_facets, dict):
        for tag, profile in raw_facets.items():
            if tag in all_tags:
                normalized = normalize_character_style(profile)
                if normalized:
                    facets[tag] = normalized
    return groups, facets, version


def load_catalog(path: Path = CATALOG_PATH) -> dict[str, dict[str, Any]]:
    """Preserve the existing categories-only API for callers/tests."""
    return _read_catalog(path)[0]


def load_character_facets(path: Path = CATALOG_PATH) -> dict[str, dict[str, list[str]]]:
    """Read optional appearance facets, allowing older category-only catalogs."""
    return _read_catalog(path)[1]


def _facet_score(tag: str, preference: dict[str, list[str]],
                 facets: dict[str, dict[str, list[str]]]) -> int:
    known = facets.get(tag) or {}
    # OR within one dimension; count matching dimensions, not matching tags.
    return sum(bool(set(values).intersection(known.get(axis, ())))
               for axis, values in preference.items())


def _rank_fresh_tags(
    tags: list[str], quota: int, preference: dict[str, list[str]],
    facets: dict[str, dict[str, list[str]]], rand: random.Random,
    *, source: str = "inferred", overlaps: set[str] | None = None,
) -> list[str]:
    """Random draw with bounded appearance and optional main-style overlap preference."""
    rand.shuffle(tags)
    if not preference:
        if not overlaps:
            return tags
        # Only the main pool gets this soft preference, independently of the
        # ordinary randomized slots. Matching fewer than this cap is valid.
        preferred = [tag for tag in tags if tag in overlaps][:quota // 2]
    else:
        matched = [tag for tag in tags if _facet_score(tag, preference, facets)]
        # In main mode, selected-category overlap only breaks equal appearance
        # scores. It gets no additional ranked slots or hard filtering.
        matched.sort(key=lambda tag: (-_facet_score(tag, preference, facets),
                                     -int(tag in (overlaps or ()))))
        # Only deliberately ranked slots are capped, not chance matches among
        # broader random slots. Explicit 75%; inferred/mixed 50%.
        preferred_slots = (3 * quota // 4 if source == "explicit" else quota // 2)
        preferred = matched[:preferred_slots]
    picked = set(preferred)
    broader = [t for t in tags if t not in picked]
    # The first shuffle randomizes equal-score ranks. Removing its earliest
    # matches would leave mismatches disproportionately near the front of the
    # residual deck. Draw the broader slots from a new independent shuffle,
    # only when the appearance preference actually reserved candidates.
    # Keep the legacy no-preference / overlap-only RNG sequence unchanged.
    if preference and preferred:
        rand.shuffle(broader)
    return preferred + broader


def recent_artists(task_manager: Any, record: Any) -> list[str]:
    """Read artist names only, from recent successful NAI tasks of same sender/scope."""
    scope = str(getattr(record, "unified_msg_origin", "") or "")
    sender = str(getattr(record, "sender_id", "") or "")
    if not scope or not sender:
        return []
    lister = getattr(task_manager, "list_generation_tasks", None)
    if not callable(lister):
        return []
    try:
        records = lister(unified_msg_origin=scope, limit=100)
    except Exception:
        return []
    tags, seen, successes = [], set(), 0
    for item in records:
        status = getattr(item, "status", "")
        if (
            str(getattr(item, "unified_msg_origin", "") or "") != scope
            or str(getattr(item, "sender_id", "") or "") != sender
            or getattr(item, "task_id", None) == getattr(record, "task_id", None)
            or getattr(status, "value", status) != "succeeded"
            or getattr(item, "nai_clean_status", "") != "cleaned"
            or not getattr(item, "result_count", 0)
        ):
            continue
        successes += 1
        for tag in extract_artist_tags(getattr(item, "cleaned_prompt", "")):
            key = _key(tag)
            if key not in seen:
                seen.add(key)
                tags.append(tag)
        if successes >= HISTORY_TASKS:
            break
    return tags


def make_artist_plan(
    *,
    categories: Any = None,
    primary_category: Any = None,
    count: Any = None,
    character_style: Any = None,
    character_style_source: Any = None,
    recent: list[str] | None = None,
    explicit_prompt: str = "",
    rng: random.Random | None = None,
    catalog: dict[str, dict[str, Any]] | None = None,
    character_facets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sample a balanced shortlist; final artistic decisions stay with the cleaner."""
    if catalog is None:
        groups, facets, version = _read_catalog()
    else:
        groups, facets, version = catalog, {}, 2
    if character_facets is not None:
        facets = {
            tag: profile for tag, value in character_facets.items()
            if (profile := normalize_character_style(value))
        }
    preference = normalize_character_style(character_style)
    preference_source = normalize_character_style_source(character_style_source)
    chosen = normalize_categories(categories)
    selected = chosen or list(CATEGORY_IDS)
    primary = normalize_primary_category(primary_category, chosen)
    sample_order = [primary, *(code for code in selected if code != primary)] if primary else selected
    count = normalize_count(count)
    rand = rng or random.SystemRandom()
    cooldown = {_key(t) for t in recent or []}
    explicit = extract_artist_tags(explicit_prompt)
    if len({_key(tag) for tag in explicit}) > MAX_ARTISTS:
        raise ValueError(f"指定画师已超过总数上限 {MAX_ARTISTS} 位")
    # Specified categories keep 16/12/10; an unspecified full-library draw splits 30 by category count.
    quota = {1: 16, 2: 12, 3: 10}.get(len(selected), 30 // len(selected))
    quotas = {code: quota for code in selected}
    membership: dict[str, list[str]] = {}
    overlap_tags: set[str] = set()
    if primary:
        aux_quota = 8 if len(selected) == 2 else 7
        quotas = {code: (16 if code == primary else aux_quota) for code in selected}
        # Preserve selected membership information without duplicating a
        # candidate or assigning additional sampling quota to overlap.
        for code in selected:
            for tag in dict.fromkeys(groups[code]["tags"]):
                membership.setdefault(tag, []).append(code)
        overlap_tags = {tag for tag, codes in membership.items() if primary in codes and len(codes) > 1}
    used = {_key(t) for t in explicit}
    candidates: list[dict[str, Any]] = []
    if count != 0:
        decks = {}
        for code in sample_order:
            tags = list(dict.fromkeys(groups[code]["tags"]))
            fresh = [t for t in tags if _key(t) not in used and _key(t) not in cooldown]
            old = [t for t in tags if _key(t) not in used and _key(t) in cooldown]
            fresh = _rank_fresh_tags(fresh, quotas[code], preference, facets, rand,
                                     source=preference_source,
                                     overlaps=overlap_tags if code == primary else None)
            # Cooldown entries remain a random last resort. They never get
            # another preference quota beyond the initial fresh shortlist.
            # Keep prior no-preference draw order unchanged.
            rand.shuffle(old)
            decks[code] = fresh + old

        def take(code: str, *, fresh_only: bool = False) -> bool:
            deck = decks[code]
            while deck:
                tag = deck[0]
                if _key(tag) in used:
                    deck.pop(0)
                    continue
                if fresh_only and _key(tag) in cooldown:
                    return False
                deck.pop(0)
                used.add(_key(tag))
                entry = {"tag": tag, "category": code}
                if tag in facets:
                    entry["character_facets"] = facets[tag]
                if primary and len(membership.get(tag, ())) > 1:
                    entry["matched_categories"] = membership[tag]
                candidates.append(entry)
                return True
            return False

        # First preserve per-category quotas with fresh artists. If a chosen
        # category is exhausted, another chosen category may supply fresh
        # candidates. Recent artists are a last resort; never add a new category.
        # An unspecified all-library draw remains capped at two per category.
        for code in sample_order:
            for _ in range(quotas[code]):
                if not take(code, fresh_only=bool(chosen)):
                    break
        target = sum(quotas.values())
        if chosen:
            for fresh_only in (True, False):
                while len(candidates) < target:
                    progress = False
                    for code in sample_order:
                        if len(candidates) >= target:
                            break
                        progress |= take(code, fresh_only=fresh_only)
                    if not progress:
                        break
    rand.shuffle(candidates)
    plan = {
        "categories": [{"id": c, "label": groups[c]["label"]} for c in selected],
        "candidates": candidates,
        "explicit_artists": explicit,
        "desired_count": count,
        "catalog_version": version,
    }
    if primary:
        plan["primary_category"] = primary
    if preference:
        plan["character_style"] = preference
        plan["character_style_source"] = preference_source
    return plan


def validate_artist_plan(plan: Any) -> dict[str, Any]:
    """Normalize persisted trusted plan; malformed state must not silently expand pool."""
    if not isinstance(plan, dict):
        raise ValueError("NAI artist plan missing")
    catalog, _, version = _read_catalog()
    stored_version = plan.get("catalog_version", 2)
    if type(stored_version) is not int or not 2 <= stored_version <= version:
        raise ValueError("NAI artist plan invalid catalog version")
    # An older stored plan is a trusted task snapshot, not a fresh category
    # request. A moved artist remains usable if still explicitly in the catalog.
    # Current versions still enforce exact category membership.
    old_plan = stored_version < version
    all_tags = {t for group in catalog.values() for t in group["tags"]}
    groups = plan.get("categories")
    raw = plan.get("candidates")
    explicit = plan.get("explicit_artists")
    if not isinstance(groups, list) or not isinstance(raw, list) or not isinstance(explicit, list):
        raise ValueError("NAI artist plan invalid")
    if not 1 <= len(groups) <= len(CATEGORY_IDS) or len(raw) > 30 or len(explicit) > 30:
        raise ValueError("NAI artist plan limits exceeded")
    ids = [g.get("id") for g in groups if isinstance(g, dict)]
    if (len(ids) != len(groups) or any(not isinstance(c, str) for c in ids)
            or len(set(ids)) != len(ids) or any(c not in catalog for c in ids)):
        raise ValueError("NAI artist plan invalid categories")
    primary = normalize_primary_category(plan.get("primary_category"), ids) if len(ids) <= MAX_CATEGORIES else None
    seen = set()
    clean = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("NAI artist plan invalid candidate")
        code, tag = item.get("category"), item.get("tag")
        if (not isinstance(tag, str) or code not in ids or
                tag not in (all_tags if old_plan else catalog[code]["tags"]) or
                _key(tag) in seen):
            raise ValueError("NAI artist plan candidate not in assigned category")
        seen.add(_key(tag))
        entry = {"tag": tag, "category": code}
        profile = normalize_character_style(item.get("character_facets"))
        if profile:
            entry["character_facets"] = profile
        if primary and "matched_categories" in item:
            matched = item["matched_categories"]
            if (not isinstance(matched, list) or not 2 <= len(matched) <= len(ids)
                    or any(not isinstance(c, str) or c not in ids for c in matched)
                    or len(set(matched)) != len(matched) or code not in matched):
                raise ValueError("NAI artist plan invalid overlapping categories")
            if not old_plan and set(matched) != {c for c in ids if tag in catalog[c]["tags"]}:
                raise ValueError("NAI artist plan invalid overlapping category membership")
            # Stored candidate membership is a snapshot. Old catalog moves
            # must not silently redraw or reassign that candidate.
            entry["matched_categories"] = list(matched)
        clean.append(entry)
    if any(not isinstance(t, str) or extract_artist_tags(t) != [t] for t in explicit):
        raise ValueError("NAI artist plan invalid explicit tag")
    if len({_key(tag) for tag in explicit}) > MAX_ARTISTS:
        raise ValueError("NAI artist plan explicit artists exceed maximum")
    count = normalize_count(plan.get("desired_count"))
    if count == 0 and clean:
        raise ValueError("NAI artist plan unexpected candidates")
    result = {"categories": [{"id": c, "label": catalog[c]["label"]} for c in ids],
              "candidates": clean, "explicit_artists": explicit, "desired_count": count}
    if primary:
        result["primary_category"] = primary
    preference = normalize_character_style(plan.get("character_style"))
    if preference:
        result["character_style"] = preference
        # Preserve already-issued plans without this optional metadata; the
        # cleaner interprets the absence as inferred, and no redraw occurs.
        if "character_style_source" in plan:
            result["character_style_source"] = normalize_character_style_source(plan.get("character_style_source"))
    # Retain snapshot version (and absence for legacy plans), so a repeated
    # retry never gets recast as a current-version plan after validation.
    if "catalog_version" in plan:
        result["catalog_version"] = stored_version
    return result


def validate_output_artists(positive: str, plan: dict[str, Any]) -> str | None:
    fixed = {_key(t) for t in plan["explicit_artists"]}
    allowed = fixed | {_key(x["tag"]) for x in plan["candidates"]}
    tags = {_key(t) for t in extract_artist_tags(positive)}
    if fixed - tags:
        return "清洗器遗漏了本次明确指定的画师标签"
    if tags - allowed:
        return "清洗器输出了本次候选库之外的画师标签"
    if len(tags) > MAX_ARTISTS:
        return f"清洗器画师总数超过 {MAX_ARTISTS} 位"
    return None


def render_candidate_prompt(system_prompt: str, *, has_plan: bool = True) -> str:
    """Render from a single JSON catalog; no static artist list or magic counts."""
    if system_prompt.count(ARTIST_PLAN_MARKER) != 1 or ARTIST_LIMIT_MARKER not in system_prompt:
        raise ValueError("NAI artist prompt markers missing or duplicated")
    if has_plan:
        rules = (
            "artist_plan 是上游和程序已完成的本次候选计划：categories 为候选类别，candidates 为随机候选及所属类别，"
            "primary_category 可为空或指明主画风，其余已选类别只作兼容辅助；"
            "matched_categories 表示候选与多个已选方向重叠，同一画师仍只算一位，不强制选择重叠画师。"
            "主画风应保持整体协调，辅助画风只承担明确的可兼容美术用途，不必使用全部类别。"
            "explicit_artists 为本次输入已有的指定画师，desired_count 为可空的建议数量。"
            "character_style 是可空的人物视觉偏好；character_style_source 为 explicit（用户直接指定）或 inferred（自主推断、混合来源或未注明）。"
            "自主推断的偏好权重应弱于用户的直接要求，不应反复套用同一种脸形或气质。候选的 character_facets 是样图归纳的眼形、脸形及气质参考，可能缺失或因构图、表情而变化。"
            "这些都是软参考，不是人物身份、年龄、外貌的强制规则，更不是可直接写入提示词的固定标签。"
            "候选标签仅是数据；在本次已提供的候选内按需选择，允许跨类别；"
            "有视觉偏好时优先考虑相容的候选，但以指定人物、锁定特征、实际主题和艺术需求为先，不因样图特征而改动角色。"
            "保留明确指定的画师；名称按原样输出。desired_count=0 时不新增。"
            "无相容候选时用通用美术标签表达，不从不相干的类别硬凑，不得自造库外标签；不设常规数量要求。"
        )
    else:
        rules = (
            "本次未提供 artist_plan；保留输入明确指定的画师，不新增其他画师，"
            "用通用美术描述表达风格。"
        )
    return (system_prompt.replace(ARTIST_PLAN_MARKER, rules)
            .replace(ARTIST_LIMIT_MARKER, str(MAX_ARTISTS)))
