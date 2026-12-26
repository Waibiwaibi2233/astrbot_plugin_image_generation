"""Single, deterministic community-art recipe selection and assembly.

The immutable original archive is kept separately. The runtime catalog contains
only source-derived art controls (with their original effective weights), not
unrelated scene instructions. No external site or extra model call at runtime.
"""
from __future__ import annotations
import hashlib, json, re
from functools import lru_cache
from pathlib import Path
from typing import Any
from .nai_artist_pool import validate_prompt_emphasis

RECIPE_PATH=Path(__file__).with_name("nai_recipe_catalog.json")
LOCAL_RECIPE_PATH=RECIPE_PATH.with_name("nai_recipe_catalog.local.json")
_NUMBER=re.compile(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))::")
_TEXT=re.compile(r"(?<!\w)Text:")
_RECIPE_ID=re.compile(r"P\d{3}\Z",re.I)

def _canonical(t:str)->str:
    return re.sub(r"\s+"," ",t.replace("_"," ").strip()).casefold()

def _parts(prompt:str):
    """Parse comma-level tags with NAI's numeric/bracket emphasis scope.
    Do not parse the literal Text suffix or cross character caption delimiters.
    """
    text=str(prompt or "")
    weight=None;level=0;paren=0;buf="";out=[];i=0
    def flush():
        nonlocal buf
        t=buf.strip(" \t\r\n,，")
        if t:out.append((t,weight,level))
        buf=""
    while i<len(text):
        c=text[i]
        if c=="\\" and i+1<len(text):
            buf+=text[i:i+2];i+=2;continue
        m=_NUMBER.match(text,i) if weight is None and not buf.strip() else None
        if m:
            flush();weight=m.group(1);level=0;i=m.end();continue
        if text.startswith("::",i):
            flush();weight=None;level=0;i+=2;continue
        if c in "{}[]" and paren==0:
            flush();level+=1 if c in "{]" else -1;i+=1;continue
        if c=="(":paren+=1
        elif c==")":paren=max(0,paren-1)
        if c in ",，\n\r" and not paren:flush()
        else:buf+=c
        i+=1
    flush();return out

def _tag_text(item):
    t,w,l=item
    if l>0:t="{"*l+t+"}"*l
    elif l<0:t="["*(-l)+t+"]"*(-l)
    if w is None:return t
    # A standalone number is literal tag data when inside an active scope.
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)",t):t+=","
    return f"{w}::{t}::"

def validate_recipe_emphasis(prompt:str)->str|None:
    """Explicit numeric weight must begin a tag, not end a year or artist name."""
    visual=_TEXT.split(prompt,1)[0]
    for segment in visual.split("|"):
        i=0;numeric=False;level=0;boundary=0
        while i<len(segment):
            ch=segment[i]
            if ch=="\\" and i+1<len(segment):i+=2;continue
            if segment.startswith("::",i):
                prefix=segment[boundary:i].strip()
                opener=not numeric and bool(re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)",prefix))
                if opener:
                    numeric=True
                else:
                    if not numeric and not level:return "orphan emphasis closer"
                    numeric=False;level=0
                i+=2
                if not opener:boundary=i
                continue
            if ch in ",，\n\r":boundary=i+1
            if ch in "{]":level+=1
            if ch in "}[":level-=1
            i+=1
        if numeric or level:return "unclosed emphasis"
    return None

@lru_cache(maxsize=1)
def load_recipes()->dict[str,dict]:
    path = LOCAL_RECIPE_PATH if LOCAL_RECIPE_PATH.is_file() else RECIPE_PATH
    d=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d,dict):raise ValueError("invalid recipe catalog object")
    rows=d.get("recipes")
    if not isinstance(rows,list) or not 1 <= len(rows) <= 999:raise ValueError("invalid recipe catalog length")
    result={}
    for r in rows:
        if not isinstance(r,dict):raise ValueError("invalid recipe row")
        if not isinstance(r.get("source_model"),str) or not r["source_model"].strip() or "\n" in r["source_model"] or len(r["source_model"])>32:
            raise ValueError("invalid recipe source model")
        if not isinstance(r.get("tags",[]),list) or not all(isinstance(t,str) and len(t)<=80 and "\n" not in t for t in r.get("tags",[])):
            raise ValueError("invalid recipe tags")
        rid=r.get("recipe_id")
        if not isinstance(rid,str) or not _RECIPE_ID.fullmatch(rid) or rid in result:raise ValueError("invalid recipe id")
        if not isinstance(r.get("positive"),str) or not r["positive"].strip():raise ValueError("empty recipe")
        for v in (r["positive"],r.get("negative",""),r.get("runtime_positive_override",r["positive"]),r.get("runtime_negative_override",r.get("negative",""))):
            if not isinstance(v,str) or "|" in v or _TEXT.search(v) or validate_recipe_emphasis(v):
                raise ValueError("invalid recipe syntax")
        if not r.get("runtime_positive_override",r["positive"]).strip():raise ValueError("empty effective recipe")
        result[rid]=r
    return result

def normalize_recipe_id(value:Any)->str|None:
    if not isinstance(value,str):return None
    rid=value.strip().upper()
    return rid if _RECIPE_ID.fullmatch(rid) and rid in load_recipes() else None

def recipe_for(value:Any)->dict:
    rid=normalize_recipe_id(value)
    if rid is None:raise ValueError("unknown recipe id")
    return load_recipes()[rid]

# Only for compatibility fallback when the LLM has no valid selected id.
# Literal, scene-specific style requests are preferred; no embeddings or new calls.
_STYLE_HINTS={
 "水彩":("水彩","watercolor","watercolour","水粉"),"油画":("油画","oil painting"),
 "赛璐璐":("赛璐璐","cel shading","动画风"),"平涂":("平涂","flat color"),
 "漫画":("漫画","manga","comic"),"厚涂":("厚涂","painterly","厚重笔触"),
 "古风":("古风","汉服","古装","国风"),"国漫":("国漫","国风"),
 "游戏CG":("游戏cg","game cg","角色立绘","商业插画"),
 "3D":("三渲二","三维","3d","npr","2.5d","2.5D"),"电影感":("电影感","cinematic","电影光影"),
 "光影":("光影","光线","lighting"),"清新":("清新","日常","自然光","fresh"),
 "淡彩":("淡彩","低饱和","淡色"),"高饱和":("高饱和","强烈色彩","vibrant"),
 "精致":("精致","细腻","高级","高质量"),"线条感":("细线","线条","lineart"),
 "半写实":("半写实","semi-realistic","2.5d"),"萌系":("萌系","可爱","q版","chibi"),
 "Q版":("q版","chibi","贴纸","表情包"),"黑白":("黑白","monochrome"),
 "像素":("像素","pixel art"),"暗调":("暗调","暗色","dark tone"),
 "手绘":("手绘","手绘风","drawn"),"动画":("动画","anime"),
 "质感":("质感","材质","material"),
}
_PROMPT_STYLE_HINTS=("photorealistic","realistic","semi-realistic","3d","3d rendering","game cg","anime screencap","watercolor","cel shading","flat color","painterly","oil painting","lineart","lineartless","no lineart","soft lighting","cinematic lighting","realistic material texture","high contrast","subsurface scattering","depth of field","detailed hair","detailed eyes")
def recipe_visual_profile(r:dict)->dict:
    """Describe active style controls, not raw strings or misleading artist counts."""
    pos=r.get("runtime_positive_override",r["positive"])
    neg=r.get("runtime_negative_override",r.get("negative",""))
    positive=set();suppressed=set()
    for side,source in (("positive",pos),("negative",neg)):
        for tag,weight,_ in _parts(source):
            key=_canonical(tag)
            value=float(weight) if weight is not None else 1.0
            if key not in _PROMPT_STYLE_HINTS or value==0:continue
            active=(side=="positive" and value>0) or (side=="negative" and value<0)
            (positive if active else suppressed).add(key)
    out={k:r[k] for k in ("recipe_id","source_model","tags","observed_style") if k in r}
    out["rendering_hints"]=[h for h in _PROMPT_STYLE_HINTS if h in positive][:6]
    out["deemphasized_media"]=[h for h in _PROMPT_STYLE_HINTS if h in suppressed][:4]
    return out


def _avoid_female(prompt:str,subject:str="")->bool:
    s=str(prompt or "").casefold()
    return subject=="none" or bool(re.search(r"\b(?:1boy|[2-9]boys?|[2-9]girls?|multiple people|male protagonist|adult man|no humans)\b|男性|男生|男人|男孩|男主|两人|二人|多人|三人|两(?:个|位|名)(?:成年)?(?:女[生性孩人]|男[生性孩人]|人物|人)|无人物|无人|没有人物|纯风景|纯景物",s))

def compatible_recipe(value:Any,prompt:str,subject:str="")->str|None:
    rid=normalize_recipe_id(value)
    if rid and _avoid_female(prompt,subject) and recipe_for(rid).get("female_specialized"):return None
    return rid

def fallback_recipe(prompt:str,subject:str="",nonce:str="",preferred:Any=None)->str:
    s=str(prompt or "").casefold()
    def affirmatively_mentioned(term):
        for match in re.finditer(re.escape(term.casefold()),s):
            prefix=s[max(0,match.start()-20):match.start()]
            if not re.search(r"(?:不要|不想要|不使用|不用|避免|拒绝|别用|别|非|\bno|\bnot|\bwithout|\bavoid)\s*(?:任何|采用|使用|做成|是|a |the )?\s*$",prefix):
                return True
        return False
    requested={tag for tag,terms in _STYLE_HINTS.items() if any(affirmatively_mentioned(t) for t in terms)}
    avoid=_avoid_female(prompt,subject)
    rows=[r for r in load_recipes().values() if not (avoid and r.get("female_specialized"))]
    if not rows:raise ValueError("no compatible recipe")
    def score(r):
        tags=set(r.get("tags",[]))
        if requested:
            n=5*len(tags&requested)
        else:
            n=3*("二次元" in tags)+2*("精致" in tags)+1*("清新" in tags or "淡彩" in tags)
        if not requested.intersection({"3D","半写实"}) and tags.intersection({"写实","3D拟真","3D写实"}):n-=2
        return n
    best=max(map(score,rows));eligible=sorted((r for r in rows if score(r)==best),key=lambda r:r["recipe_id"])
    # Avoid recently used IDs only among equally suitable recipes. Never
    # choose an incompatible or weaker match just for variety.
    if isinstance(preferred,(list,tuple,set)):
        recent={rid for x in preferred if (rid:=normalize_recipe_id(x))}
        unused=[r for r in eligible if r["recipe_id"] not in recent]
        if unused:eligible=unused
    # Stable for a durable task ID; varied across fresh tasks.
    h=hashlib.sha256((str(nonce)+"\0"+str(prompt)).encode()).digest()
    return eligible[int.from_bytes(h[:8],"big")%len(eligible)]["recipe_id"]

def recent_recipe_ids(task_manager:Any,scope:str,sender:str,limit:int=5)->list[str]:
    if not scope or not sender:return []
    try:records=task_manager.list_generation_tasks(unified_msg_origin=scope,limit=100)
    except Exception:return []
    result=[]
    for r in records:
        status=getattr(r,"status","")
        if (str(getattr(r,"unified_msg_origin","") or "")!=scope or
            str(getattr(r,"sender_id","") or "")!=sender or
            getattr(status,"value",status)!="succeeded" or not getattr(r,"result_count",0)):
            continue
        c=getattr(r,"nai_clean_context",None) or {}
        rid=normalize_recipe_id(c.get("recipe_id")) if isinstance(c,dict) else None
        if rid and rid not in result: result.append(rid)
        if len(result)>=limit:break
    return result

def render_recipe_index()->str:
    lines=[]
    for r in load_recipes().values():
        tags="/".join(r.get("tags",[])) or "二次元"
        profile=recipe_visual_profile(r)
        hints=profile["rendering_hints"]
        avoid=profile["deemphasized_media"]
        note=(";"+",".join(hints[:4])) if hints else ""
        if avoid:note+=";抑制:"+",".join(avoid[:2])
        flags=(";单女" if r.get("female_specialized") else "")
        ts=set(r.get("tags",[]))
        if ts.intersection({"3D","半写实","游戏CG","厚涂","质感"}):flags+=";体积材质"
        elif ts.intersection({"漫画","平涂","赛璐璐"}):flags+=";线色块面"
        if r.get("observed_style"):flags+=";"+str(r["observed_style"])
        lines.append(f'{r["recipe_id"]}|{r["source_model"]}|{tags}{note}{flags}')
    return "\n".join(lines)

def recipe_summary(recipe:dict,*,source:str="planned")->dict:
    return {k:recipe[k] for k in ("recipe_id","source_id","source_model","title","tags","repair_status") if k in recipe}|{"selection_source":source}

def _merge_side(scene:str,preset:str,*,positive:bool,explicit_text:bool=False)->str:
    # Literal Text: suffix must remain last and be copied byte-for-byte.
    m=_TEXT.search(scene) if positive else None
    visual=scene[:m.start()] if m else scene
    literal=scene[m.start():] if m else ""
    # If user needs literal text, omit only the render-time no-text control, not
    # the source recipe. Keep the source's ordered internal duplicates.
    def blocks_text(item):
        t,w,_=item
        if not explicit_text:return False
        key=_canonical(t);v=float(w) if w is not None else 1.0
        active=(positive and v>0) or (not positive and v<0)
        suppressed=(positive and v<0) or (not positive and v>0)
        return (key=="no text" and active) or (key=="text" and suppressed)
    if explicit_text:
        parts=_parts(preset)
        if any(blocks_text(x) for x in parts):
            preset=", ".join(_tag_text(x) for x in parts if not blocks_text(x))
    recipe_tags={_canonical(t) for t,_,_ in _parts(preset)}
    # Character caption separator is retained. Dedup within the BASE/CAPTION
    # portions with no flattening across the literal text suffix.
    sections=[]
    for segment in visual.split("|"):
        tags=[]
        for item in _parts(segment):
            key=_canonical(item[0])
            if key in recipe_tags or key.startswith("artist:") or blocks_text(item):
                continue
            tags.append(_tag_text(item))
        sections.append(", ".join(tags))
    base=sections[0] if sections else ""
    composed=", ".join(x for x in (preset.strip(" ,"),base) if x)
    if len(sections)>1:composed+=" | "+" | ".join(sections[1:])
    if literal:composed=composed.rstrip(" ,")+" "+literal
    return composed.strip()

def assemble_recipe(positive:str,negative:str,recipe:dict,*,quality_preset:str="standard")->tuple[str,str]:
    explicit_text=bool(_TEXT.search(positive))
    style=recipe.get("runtime_positive_override",recipe["positive"])
    # Source quality weights always win. Only fill an absent configured quality
    # module, e.g. a source recipe containing only artist names. Never add a
    # second quality preset. This is separate from the unchanged source data.
    quality_keys={"very aesthetic","masterpiece","best quality","amazing quality","high quality","ultra quality","aesthetic"}
    if not any(_canonical(t) in quality_keys for t,_,_ in _parts(style)):
        if quality_preset=="standard":style+=", very aesthetic, masterpiece"+("" if explicit_text else ", no text")
        elif quality_preset=="light":style+=", very aesthetic, amazing quality"+("" if explicit_text else ", no text")
    p=_merge_side(str(positive or ""),style,positive=True,explicit_text=explicit_text)
    n=_merge_side(str(negative or ""),recipe.get("runtime_negative_override",recipe.get("negative","")),positive=False,explicit_text=explicit_text)
    if not p:raise ValueError("empty composed positive")
    for s in (p,n):
        err=validate_recipe_emphasis(s)
        if err:raise ValueError("invalid composed emphasis")
    return p,n

def stabilize_numeric_suffix_weights(prompt:str)->str:
    """Disambiguate only an actually adjacent digit and numeric closing marker.

    Preserve original grouped emphasis, internal commas, literals, and valid
    space-delimited closes. Same-seed tests verified comma AND space variants
    avoid V5 noise whereas digit:: can corrupt. The separator is not a change
    to the intended weight. Never alter a literal Text: suffix.
    """
    m=_TEXT.search(prompt)
    visual=prompt[:m.start()] if m else prompt
    literal=prompt[m.start():] if m else ""
    def fix(segment:str)->str:
        out=[];last=0;i=0;boundary=0;numeric=False;level=0
        while i<len(segment):
            ch=segment[i]
            if ch=="\\" and i+1<len(segment):i+=2;continue
            if segment.startswith("::",i):
                prefix=segment[boundary:i].strip()
                opening=bool(re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)",prefix)) and not numeric
                if opening:
                    numeric=True
                    level=0
                else:
                    if numeric and i and segment[i-1].isdigit():
                        out.append(segment[last:i]);out.append("," if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)",prefix) else " ");last=i
                    numeric=False;level=0
                i+=2;boundary=i
                continue
            if ch in ",，\n\r":boundary=i+1
            if ch in "{]":level+=1
            if ch in "}[":level-=1
            i+=1
        out.append(segment[last:])
        return "".join(out)
    return "|".join(fix(segment) for segment in visual.split("|"))+literal

def guard_empirical_recipe_weights(prompt:str,recipe_id:str|None=None)->str:
    """Compatibility alias; V6.1 no longer changes any recipe artist weight."""
    return stabilize_numeric_suffix_weights(prompt)
