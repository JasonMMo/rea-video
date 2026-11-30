"""What kind of video this is, and the hands-on steps to make one like it.

The kind decides which steps there are and in what order (a talking head is shot, voiced, cut and subtitled; an
AI short needs references, first frames and generation units; a beat montage starts from the music). The content
of every step comes from this breakdown (measured framing, light, cutting, sound, packaging, the generation plan)
or from what this tool produces (files and commands). A step with no data behind it is left out.

The kind comes from what is already measured: the share of each picture class, the live-action format (talking
head / desk / vlog), the sound type (song, voice-over, location sound), beat-synced cutting and the cast.
"""
from __future__ import annotations

import re

from . import dance, entities, narrative, performance
from .i18n import LangDict, T, model_name

NAME_ZH = LangDict({
    "talking_head": "인물 내레이션", "desk": "테이블 촬영 / 언박싱 / 판매", "vlog": "vlog 스냅", "live_drama": "실사 드라마",
    "ai_drama": "AI 드라마 단편", "ai_product": "AI 상품 광고", "ai_mv": "AI 뮤직비디오", "avatar": "디지털 휴먼 내레이션",
    "ai_clip": "AI 비주얼 단편 / 테마 믹스", "animation": "3D / 애니메이션",
    "film": "영상물 해설 / 믹스", "explainer": "모션 그래픽 해설 / 데이터 애니메이션", "screen": "화면 녹화 튜토리얼 / 소프트웨어 시연",
    "slideshow": "이미지 줌 영상(카드뉴스 / 이야기 / 트윗)", "beat": "비트 맞춤 믹스", "dance": "댄스 / 동작 퍼포먼스",
}, en={
    "talking_head": "talking head", "desk": "tabletop / unboxing / product", "vlog": "vlog", "live_drama": "live-action skit",
    "ai_drama": "AI story short", "ai_product": "AI product ad", "ai_mv": "AI music video", "avatar": "digital-avatar talking head",
    "ai_clip": "AI visual short / montage", "animation": "3D / animation",
    "film": "film commentary / film-clip montage", "explainer": "motion-graphics explainer", "screen": "screen tutorial / software demo",
    "slideshow": "stills with pan and zoom (photo story)", "beat": "beat-synced montage", "dance": "dance / action performance",
})

_LIVE = ("live_action",)
_AI = ("ai_video",)
_ANIM = ("cg_3d", "anim_2d", "stop_motion")
_STILL = ("still_motion", "static_hold")
_LIVE_KINDS = ("talking_head", "desk", "vlog", "live_drama")
_GENERATED_KINDS = ("ai_drama", "ai_product", "ai_mv", "avatar", "ai_clip", "animation")


def _shares(b: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for m in (b.get("summary") or {}).get("production_mix") or []:
        out[m["label"]] = out.get(m["label"], 0.0) + float(m.get("ratio") or 0)
    return out


def _format(b: dict) -> str:
    return (((b.get("aspects") or {}).get("format") or {}).get("result") or {}).get("format") or ""


def _sound_type(b: dict) -> str:
    return ((b.get("sound_sources") or {}).get("format_context") or {}).get("video_type") or ""


def _has_product(b: dict, cast: dict) -> bool:
    if any(c.get("kind") == "product" for c in cast.get("characters") or []):
        return True
    return any(a.get("kind") in ("product_photo", "logo") for r in b.get("shots", []) for a in (r.get("material") or {}).get("references", []))


def _people(cast: dict) -> int:
    return sum(1 for c in cast.get("characters") or [] if c.get("kind") in ("person", "animal", "cartoon", "avatar"))


def _group(shares: dict[str, float]) -> list[tuple[str, float]]:
    g = {"live": sum(shares.get(k, 0) for k in _LIVE), "ai": sum(shares.get(k, 0) for k in _AI),
         "avatar": shares.get("avatar", 0), "anim": sum(shares.get(k, 0) for k in _ANIM),
         "code": shares.get("code_render", 0), "screen": shares.get("screen_capture", 0),
         "still": sum(shares.get(k, 0) for k in _STILL), "film": shares.get("film_footage", 0)}
    return sorted(((k, v) for k, v in g.items() if v > 0), key=lambda x: -x[1])


def _type_of_group(b: dict, grp: str, cast: dict) -> str:
    s, audio = b.get("summary") or {}, b.get("audio") or {}
    if grp == "live":
        fmt = _format(b)
        if fmt == "talking_head":
            return "talking_head"
        if fmt in ("desk", "product"):
            return "desk"
        talkers = (b.get("speakers") or {}).get("count") or 0
        return "live_drama" if _people(cast) >= 2 or (talkers >= 2 and s.get("shots", 0) >= 6) else "vlog"
    if grp in ("ai", "anim"):
        if _sound_type(b) == "music_mv":
            return "ai_mv"
        if _has_product(b, cast):
            return "ai_product"
        if grp == "anim":
            return "animation"
        long_story = float((b.get("source") or {}).get("duration") or 0) >= 40 or _people(cast) >= 2
        talks = bool((audio.get("voice") or {}).get("present"))
        return "ai_drama" if long_story and (talks or s.get("shots", 0) >= 8) else "ai_clip"
    return {"avatar": "avatar", "code": "explainer", "screen": "screen", "still": "slideshow", "film": "film"}[grp]


def kinds(b: dict) -> list[tuple[str, float]]:
    """[(type, share)], the main type first; a second type is listed when it covers at least a quarter of the time."""
    shares = _shares(b)
    groups = _group(shares)
    if not groups:
        return []
    cast = entities.cast(b)
    s, audio = b.get("summary") or {}, b.get("audio") or {}
    if dance.is_motion_video(b):  # the moves carry the video, however it was cut or made
        return [("dance", dance.share(b))]
    voice = float((audio.get("voice") or {}).get("ratio") or 0) if (audio.get("voice") or {}).get("present") else 0.0
    avg, music = float(s.get("avg_shot_s") or 9), bool((audio.get("music") or {}).get("present"))
    if _sound_type(b) != "music_mv" and ((audio.get("beat_synced_edit") and avg <= 1.6 and voice < 0.3)
                                         or (music and avg <= 1.2 and voice < 0.1)):
        return [("beat", 1.0)]
    out = [(_type_of_group(b, groups[0][0], cast), groups[0][1])]
    for g, v in groups[1:]:
        t = _type_of_group(b, g, cast)
        if v >= 0.25 and t != out[0][0]:
            out.append((t, v))
            break
    return out


def _after_colon(x: str) -> str:
    for sep in ("：", ": "):
        if sep in x:
            return x.split(sep, 1)[1].strip()
    return x.strip()


_UNKNOWN = ("측정 못 함", "not measured")


def _aspect(b: dict, key: str) -> str:
    lines = ((b.get("aspects") or {}).get(key) or {}).get("lines") or []
    if not lines:
        return ""
    sep = T("；", "; ")
    parts = [p for p in _after_colon(lines[0]).split(sep) if p.strip() and not any(u in p for u in _UNKNOWN)]
    return sep.join(parts)


def _src(b: dict, k: str) -> str:
    v = (b.get("sound_sources") or {}).get(k) or {}
    if not v.get("source_zh"):
        return ""
    sure = v.get("source") != "unknown" and (v.get("probs") or {}).get(v.get("leaning"), 0) >= 0.6
    z = v["source_zh"]
    return z + ("" if sure or T("확인 필요", "to confirm") in z else T("(경향, 확인 필요)", " (leaning, to confirm)"))


def _cut(b: dict) -> str:
    s, src = b.get("summary") or {}, b.get("source") or {}
    n, dur = int(s.get("shots") or 0), float(src.get("duration") or 0)
    if n <= 1:
        return T("원본은 원테이크({d:.0f}초)", "the original is a single {d:.0f} s take", d=dur)
    return T("원본은 {n}샷, 평균 {a:.1f}초에 한 컷", "the original has {n} shots at {a:.1f}s each", n=n, a=float(s.get("avg_shot_s") or 0))


# Every step below is built from this video's breakdown or from what this tool produces (files, commands).
# None of them carries a rule of thumb from elsewhere: when the data for a step is missing, the step is left out.

def _content(b: dict) -> str | None:
    beats = narrative.beats(b)
    lines = entities.script(b)
    if beats:
        return T("**내용 쓰기**: 원본의 {k}개 단락 순서대로 자기 버전을 씁니다(서사 흐름은 「내용과 구조」)",
                 "**Write the content**: write yours in the same {k} steps as the original (narrative line under “Content and structure”)",
                 k=len(beats))
    n = (b.get("summary") or {}).get("shots") or 0
    if n <= 1 and not lines:
        if any(c.get("kind") == "subtitle" for c in (b.get("packaging") or {}).get("text_cues") or []):
            return T("**내용 쓰기**: 원본은 원테이크이므로 무슨 말을 하는지는 「편집 패키징 층」의 자막 원문을 보고 자기 버전을 씁니다",
                     "**Write the content**: the original is one take; what it says is in the subtitle text under “Packaging layer”; write your own")
        return T("**내용 쓰기**: 원본은 원테이크이며 화면 내용은 콘티표를 보고 자기 버전을 씁니다", "**Write the content**: the original is one take, described in the shot list; write your own")
    if lines:
        return T("**내용 쓰기**: 원본의 대사 {k}문장을 자기 말로 바꾸고(대본표는 「소리」), 화면은 콘티표를 따릅니다",
                 "**Write the content**: replace the original's {k} lines with your own (script table under “Sound”); pictures follow the shot list", k=len(lines))
    return T("**내용 쓰기**: 콘티표의 샷 {n}개를 하나씩 보며 자기 화면을 씁니다", "**Write the content**: one picture of your own for each of the {n} shots in the shot list", n=n)


def _all_generated(b: dict) -> bool:
    """The user remakes the whole video with a model (people, animals or products swapped): nothing is filmed or reused."""
    return (b.get("intent") or {}).get("generate") == "all"


def model_chosen(b: dict) -> bool:
    """The remake part has a model to plan for: the one the user named, their usual one, or the default."""
    return bool((b.get("intent") or {}).get("model") or (b.get("production_plan") or {}).get("model"))


def _material(b: dict, live: bool, refs: bool) -> str | None:
    s = b.get("summary") or {}
    rm = {} if _all_generated(b) else (s.get("real_material") or {})
    kinds: list[str] = []
    for k in rm.get("kinds") or {}:
        k = k.split("（")[0].split(" (")[0].strip()
        if k not in kinds and not (live and k in ("실사 영상 소재", "live footage")):
            kinds.append(k)
    cast = entities.cast(b)
    recurring = [c.get("name") for c in cast.get("characters") or [] if c.get("name") and len(c.get("shots") or []) >= 2]
    swaps = (b.get("intent") or {}).get("swaps") or []
    out = []
    if swaps:  # the remake intent says what goes in; the source's own cast is not what needs a picture
        have = [x["to"] or x["from"] for x in swaps if x.get("image")]
        bare = [x["to"] or x["from"] for x in swaps if not x.get("image")]
        if have:
            out.append(T("참고 이미지가 이미 있음: {h}", "reference images in hand: {h}", h=T("；", "; ").join(have)))
        if bare:
            out.append(T("글 설명만 있음(각각 참고 이미지를 한 장씩 주면 더 안정적이고 샷이 바뀌어도 모습이 유지됨): {h}", "described in words only (an image each keeps them the same across shots): {h}",
                         h=T("、", ", ").join(re.split(r"[，,;；]", x)[0].strip() for x in bare)))
        recurring = []
    if kinds:
        out.append(T("화면 속 실제 소재({k})는 원본 파일을 구해야 하며, 목록은 「준비할 소재」 참조", "the real material in the picture ({k}) needs the original files, listed under “What to prepare”",
                     k=T("、", ", ").join(kinds)))
    if recurring and refs:
        out.append(T("여러 샷에 나오는 캐릭터는 설정 참고 이미지를 한 장씩 준비해 외모를 고정: {w}", "one reference image per recurring character to lock appearance across shots: {w}", w=T("、", ", ").join(recurring[:6])))
    if s.get("references") and refs:
        out.append(T("상품, 로고 등의 참고 이미지는 「재현에 준비할 참고 소재」 참조", "product and logo references under “Reference material to prepare”"))
    return (T("**소재 준비**: ", "**Collect material**: ") + T("；", "; ").join(out)) if out else None


def _first(x: str) -> str:
    """The plain-words head of a measured line: before the first dash, semicolon or full stop."""
    return re.split(r"——|；|; |。|\. ", _after_colon(x), maxsplit=1)[0].strip()


def _shoot(b: dict) -> list[str]:
    """One step: how many scenes, how it is framed and lit, in words a person can set up. The numbers stay under “Shoot”."""
    if _all_generated(b):
        return []
    plan, sp = b.get("production_plan") or {}, b.get("shooting_plan") or {}
    shoot = plan.get("shoot") or []
    if not shoot and not sp:
        return []
    bits = []
    if len(shoot) > 1:
        bits.append(T("장면 {n}곳, 같은 장면의 샷은 몰아서 촬영", "{n} scenes, shoot each scene in one go", n=len(shoot)))
    look = next((_after_colon(x) for x in sp.get("steps") or [] if x.startswith((T("구도", "Framing")))), "") or _first(_aspect(b, "framing"))
    if look:
        ar = (b.get("source") or {}).get("aspect_ratio") or ""
        bits.append((T("휴대폰 세로 촬영, ", "phone held vertical, ") if ar == "9:16" else "") + look)
    light = next((_first(x) for x in sp.get("steps") or [] if x.startswith(T("조명", "Light"))), "") or _first(_aspect(b, "lighting"))
    gear = (sp.get("gear") or [""])[0]
    if light or gear:
        bits.append(T("조명: ", "light: ") + T("，", ", ").join(x for x in (light, gear) if x))
    grade = _first(_aspect(b, "grade"))
    if grade:
        bits.append(T("색보정{g}", "grade: {g}", g=grade))
    if not bits:
        return []
    return [T("**촬영**: ", "**Shoot**: ") + T("；", "; ").join(bits) + T("(카메라 배치 목록은 「촬영」)", " (setups under “Shoot”)")]


def _units(b: dict) -> list[dict]:
    return [u for u in (b.get("production_plan") or {}).get("units") or [] if u.get("kind", "generate") == "generate"]


def _generate(b: dict) -> list[str]:
    """Generate, then rewrite the prompts for the model actually used: every model reads prompts its own way."""
    plan, units = b.get("production_plan") or {}, _units(b)
    if not units:
        return []
    if not model_chosen(b):  # the split, the calls and the prompts depend on a model the user has not named yet
        n = sum(len(u.get("shots") or []) for u in units)
        secs = sum(float(u.get("duration") or 0) for u in units)
        return [T("**AI 샷**: 샷 {n}개(총 {s:.0f}초)를 영상 모델로 생성해야 합니다. 먼저 모델을 고르세요: 어떤 모델을 쓸지 agent에게 알려 주면, "
                  "그 모델의 능력에 맞춰 구간, 입력, 프롬프트를 구성합니다(`rea-video plan <분석 디렉터리> --model <모델>`)",
                  "**AI shots**: {n} shots ({s:.0f} s) to make with a video model. Pick the model first: tell the agent which one and it "
                  "plans the stretches, inputs and prompts for it (`rea-video plan <folder> --model <model>`)", n=n, s=secs)]
    L = []
    if any(u.get("prompt_missing") for u in units):
        L.append(T("**프롬프트 보충**: 이번에는 그림 확인을 하지 않아 생성 단위의 샷 설명이 비어 있습니다. 먼저 agent에게 그림을 보고 보충하게 하세요",
                   "**Fill in the prompts**: this run had no image reading, so the shot descriptions in the units are empty; have the agent read the shots first"))
    secs = sum(float(u.get("duration") or 0) for u in units)
    chained = any(any(i.get("kind") == "first_frame" and i.get("need") == "yes" and "shot_" not in (i.get("source") or "") for i in u.get("inputs") or [])
                  for u in units)
    from .generation import effective_native_audio

    spec = plan.get("spec") or {}
    can_native = effective_native_audio(spec, plan.get("strategy") or "") if spec else True
    native = ((b.get("sound_sources") or {}).get("voice") or {}).get("source") == "ai_video_native" and can_native
    calls = plan.get("calls") or len(units)
    if plan.get("strategy") == "edit":
        L.append(T("**AI 생성(동작 고정 편집)**: {c}회 생성(총 {s:.0f}초). 자막을 지운 원본을 기준 영상으로 모델에 넣고, 아주 간결한 증분 편집 프롬프트를 함께 씁니다(바꿀 외형/속성만 쓰고 원본의 컷, 카메라 움직임, 동작 자세는 고정). 기준 영상은 `remake/refs/`",
                   "**Generate (motion-locked edit)**: {c} call{p} ({s:.0f} s). Feeds the subtitle-erased source clip as base video with a delta-only edit prompt (locking cuts, camera and poses while editing look/attributes); clips are in `remake/refs/`",
                   c=calls, p="" if calls == 1 else "s", s=secs))
    elif plan.get("strategy") == "remix":
        L.append(T("**AI 생성**: {c}회 생성(총 {s:.0f}초). 매번 원본의 해당 구간을 참고 영상으로 모델에 넣으면 모델이 그 콘티와 리듬대로 그 구간의 샷을 만듭니다. "
                   "프롬프트에는 샷마다 무엇으로 바꿀지만 씁니다. 참고 영상은 자막을 지우고 잘라 `remake/refs/`에 있습니다",
                   "**Generate**: {c} call{p} ({s:.0f} s). Each call gets its stretch of the source as the reference video and the model follows "
                   "its shots and pacing; the prompt says only what each shot becomes. The reference clips, subtitles erased, are in `remake/refs/`", c=calls, p="" if calls == 1 else "s", s=secs))
    elif plan.get("strategy") == "keyframes":
        L.append(T("**AI 생성**: {c}회 생성(총 {s:.0f}초), 한 번에 여러 샷을 연속 생성합니다. 샷마다 원본 화면 한 장으로 구도를 정하고(자막을 지워 `remake/refs/`에 있음), "
                   "바꿔 넣을 사람, 동물, 상품마다 참고 이미지를 한 장씩 주며, 프롬프트에는 샷 순서대로 동작을 씁니다",
                   "**Generate**: {c} call{p} ({s:.0f} s), several shots each. Each shot gets one source frame for composition (subtitles "
                   "erased, in `remake/refs/`), the swapped-in people, animals and products get reference images, and the prompt lists the shots in order",
                   c=calls, p="" if calls == 1 else "s", s=secs))
    else:
        L.append(T("**AI 생성**: {u}개 구간(총 {s:.0f}초), 구간별 첫 프레임 이미지, 참고 이미지, 프롬프트는 「AI 생성」", "**Generate**: {u} unit{p} ({s:.0f} s); first frame, references and prompt for each under “AI generation”",
                   u=len(units), p="" if len(units) == 1 else "s", s=secs)
                 + (T("; 몇 구간은 앞 구간의 끝 프레임에 이어지므로 순서대로 생성", "; some start on the previous unit's last frame, so go in order") if chained else ""))
    L[-1] = (L[-1]
             + (T("; 원본 대사는 화면과 함께 생성되므로 대사를 프롬프트에 씁니다", "; the original's dialogue was generated with the picture, so the lines go in the prompt") if native else ""))
    m = model_name(plan.get("model_name"))
    done = plan.get("prompts") or {}
    if done and all(u["id"] in done for u in units):
        errs = [c for c in plan.get("checks") or [] if c["level"] == "error"]
        L.append(T("**프롬프트**: {m}의 작성법에 맞춰 이미 써 두었으며 「AI 생성」의 각 구간에 있습니다", "**Prompts**: written in {m}'s format, in each part under “AI generation”", m=m)
                 + (T(", 고칠 곳이 {n}곳 있음", ", {n} to fix", n=len(errs)) if errs else ""))
        return L
    if all(u.get("draft_format") for u in units):
        L.append(T("**모델에 맞춰 프롬프트 수정**: 구간별 초안은 {m}의 콘티, 소재 태그, 소리 필드에 맞춰 배열해 두었습니다. 생성 전에 해당 모델의 프롬프트 가이드를 보고 다듬으세요(또는 `rea-video plan <분석 디렉터리> --rewrite-prompts`를 실행해 `remake/prompts.json`에 자동으로 다시 쓰기)",
                   "**Adapt the prompts to your model**: each unit's draft is already laid out in {m}'s shot, tag and audio format; refine it against the model's prompt guide before generating (or run `rea-video plan <folder> --rewrite-prompts`)", m=m))
        return L
    L.append(T("**모델에 맞춰 프롬프트 수정**: 리포트의 프롬프트는 범용 작성법이며, 모델마다 작성법이 다릅니다(샷 나누는 법, 참고 이미지 지칭법, 대사 쓰는 법 모두 다름). "
               "생성 전에 실제로 쓰는 모델의 공식 프롬프트 가이드를 따라 한 번 고치거나, agent에게 그 모델의 프롬프트 skill로 다듬게 하세요",
               "**Adapt the prompts to your model**: the prompts in this report are generic, and every model reads them differently (how shots are "
               "split, how references are addressed, how dialogue is written). Before generating, rewrite them following the official prompt guide "
               "of the model you actually use, or have the agent refine them with that model's prompting skill")
             + (T("; {m}에 맞춰 쓸 때의 요점은 「AI 생성」 첫머리에 있음", "; notes for {m} at the top of “AI generation”", m=m) if m and plan.get("prompting") else ""))
    return L


def _drive(b: dict) -> str | None:
    drive = (b.get("production_plan") or {}).get("drive") or []
    if not drive:
        return None
    if not model_chosen(b):
        n = sum(len(u["shots"]) for u in drive)
        return T("**동작 샷**: 댄스 / 동작 샷 {n}개는 원본을 동작 구동 소재로 삼아 생성해야 합니다. 먼저 모델을 고른 뒤 경로를 정합니다(`rea-video plan <분석 디렉터리> --model <모델>`)",
                 "**Motion shots**: {n} dance / action shots to generate driven by the source motion; pick the model first "
                 "(`rea-video plan <folder> --model <model>`)", n=n)
    n = sum(len(u["shots"]) for u in drive)
    s = sum(u["duration"] for u in drive)
    k = sum(u["segments_est"] for u in drive)
    kling = all(u["movers"] < 2 and len(u["shots"]) == 1 and u["full_body"] is not False and not u["camera_moves"] for u in drive)
    tool = T("Kling 모션 컨트롤 또는 Seedance 2.5", "Kling Motion Control or Seedance 2.5") if kling else T("Seedance 2.5 올라운드 참고", "Seedance 2.5 omni-reference")
    first = drive[0]
    how = (T("원본을 그대로 참고 영상으로 사용({t})", "the source clip as the reference video ({t})", t=tool) if first["pick"]["key"] == "ref"
           else T("깊이 영상 구동(`rea-video drive --depth`)", "a depth-video drive (`rea-video drive --depth`)"))
    return T("**동작 구동**: 샷 {n}개({s:.0f}초)의 동작은 원본을 구동 소재로 쓰고, 첫·끝 프레임 생성은 쓰지 않습니다. agent에게 자막을 지우고 멈추는 곳에서 약 {k}개 구간으로 자르게 하세요; "
             "캐릭터 설정 이미지 한 장을 모든 구간에 씁니다. 이 영상은 먼저 {h}을(를) 사용합니다. {w}. 새 장면이 원본과 많이 다르면 깊이 영상으로, 공간과 카메라 위치까지 바꾸려면 화이트 모델을 만듭니다. 구간별 경로와 프롬프트는 아래 「동작 구동」 참조",
             "**Motion drive**: the moves of {n} shot{p} ({s:.0f} s) are driven from the source, not generated from frames. The agent "
             "erases the captions and cuts about {k} segments at calm moments; one character sheet for every segment; start with {h}. {w}. If the new setting "
             "is far from the original, switch to a depth video, and to clay when the space and camera change too; routes and prompts per unit under “Motion drive” below",
             n=n, p="" if n == 1 else "s", s=s, k=k, h=how, w=first["pick"]["why"])


def _shoot_few(b: dict) -> str | None:
    """A handful of live shots inside a generated video: point at the plan instead of measuring the whole film as if it were shot."""
    shoot = (b.get("production_plan") or {}).get("shoot") or []
    if not shoot or _all_generated(b):
        return None
    n = sum(len(x.get("shots") or []) for x in shoot)
    return T("**실사 샷**: 샷 {n}개는 직접 촬영해야 하며, 카메라 배치와 조명은 아래 「촬영」 참조", "**Live shots**: {n} shots to film yourself; camera and light under “Shoot” below", n=n)


def _avatar(b: dict) -> str | None:
    av = (b.get("production_plan") or {}).get("avatar") or []
    if not av:
        return None
    return T("**디지털 휴먼**: 디지털 휴먼 내레이션 {k}개 구간, 모습, 음색, 구간별 대사는 아래 「AI 생성」 참조", "**Avatar**: {k} avatar segments; face, voice and lines per segment under “AI generation” below", k=len(av))


def _code(b: dict) -> str | None:
    if not (b.get("production_plan") or {}).get("code"):
        return None
    return T("**모션 화면**: agent에게 고칠 수 있는 프로젝트를 한 벌 만들게 한 뒤 거기서 글자와 화면을 바꾸세요. 처음부터 쓰지 마세요; "
             "첫 버전은 출발점일 뿐이며, 원본과 다른 점은 「코드 합성」 참조",
             "**Motion graphics**: have the agent make an editable first version and change the text and pictures "
             "on top of it rather than starting from scratch; the first version is only a start, where it differs from the original is under “Code build”")


def _local(b: dict) -> str | None:
    if not (b.get("production_plan") or {}).get("local"):
        return None
    return T("**정지 이미지 줌**: 자기 이미지로 바꾸면 agent가 원본의 줌 방향과 속도대로 만들어 줍니다",
             "**Stills with moves**: swap in your images; the agent moves them the way the original does")


def _footage(b: dict) -> str | None:
    if not (b.get("production_plan") or {}).get("footage"):
        return None
    return T("**영상물 클립**: 필요한 클립과 길이는 아래 「영상물 원본」 참조. 남의 영상물 화면을 쓸 때는 먼저 사용 권한을 확인하세요",
             "**Film clips**: the clips and lengths are under “Film / TV source” below; check that you have the right to use them")


def _voice(b: dict) -> str | None:
    if not ((b.get("audio") or {}).get("voice") or {}).get("present"):
        return None
    from .generation import effective_native_audio

    plan = b.get("production_plan") or {}
    spec = plan.get("spec") or {}
    can_native = effective_native_audio(spec, plan.get("strategy") or "") if spec else True
    if ((b.get("sound_sources") or {}).get("voice") or {}).get("source") == "ai_video_native" and _units(b) and can_native:
        return None  # generated with the picture: the generate step says so
    src = _src(b, "voice")
    k = len(entities.script(b))
    acted = performance.table(b)[0]
    src = src.strip()
    if src in (T("확인 필요", "to confirm"),) or src.startswith(T("확인 필요", "to confirm")):
        bits = [T("원본 목소리의 출처는 확인 필요", "where the original voice comes from is to confirm")]
    else:
        bits = [T("원본은 {sp}{s}", "the original is {s}", s=src, sp=" " if src[:1].isascii() else "")] if src else []
    bits.append(T("직접 녹음하거나 TTS로 더빙", "record it yourself or use TTS"))
    if k:
        bits.append(T("대사 {k}문장과 문장별 말 속도는 「소리」의 대본표", "{k} lines with their pace in the script table under “Sound”", k=k))
    if acted:
        bits.append(T("말투는 「연기와 감정」 참조", "delivery per “Acting and emotion”"))
    return T("**더빙**: ", "**Voice**: ") + T("；", "; ").join(bits)


def _edit_detail(b: dict) -> list[str]:
    """The measured editing facts that say something: no zero counts, no pause-cutting without speech."""
    e = _aspect(b, "editing")
    talk = ((b.get("audio") or {}).get("voice") or {}).get("present")
    single = int((b.get("summary") or {}).get("shots") or 0) <= 1
    out = []
    for part in e.split(T("；", "; "))[1:]:
        p = part.strip()
        if not p or re.search(r"(?<![\d.])0(\.0)? ?(곳|개|%|cuts?|setups?|scenes?)", p) or ((T("말이 멈추는 곳", "pause") in p) and not talk):
            continue
        if p in (T("실사 샷 없음", "no live-action shots"),) or (single and re.search(r"\b1 ?(개|곳|setup|scene)", p)):
            continue
        out.append(p)
    return out


def _edit(b: dict) -> str:
    trans = {k: v for k, v in ((b.get("summary") or {}).get("transitions") or {}).items() if k not in ("start", "cut")}
    return (T("**편집**: 콘티표의 순서와 길이대로 자르고, {c}", "**Edit**: follow the order and lengths in the shot list; {c}", c=_cut(b))
            + (T("; 전환 {n}곳은 「편집」 참조", "; {n} transitions under “Edit”", n=sum(trans.values())) if trans else ""))


def _packaging(b: dict) -> str | None:
    pk = (b.get("summary") or {}).get("packaging") or []
    files = (b.get("packaging") or {}).get("files") or {}
    subs = [c for c in (b.get("packaging") or {}).get("text_cues") or [] if c.get("kind") == "subtitle"]
    if not pk and not subs:
        return None
    bits = []
    if subs and files.get("srt"):
        sub = next((x for x in pk if x.startswith(T("자막", "Subtitle"))), "")
        style = _first(sub) if sub else ""
        style = T("、", ", ").join(w for w in re.split(r"[、,]\s*", style) if not re.search(r"글자 높이|height", w))
        bits.append(T("자막 `{f}`을(를) 가져와 자기 말로 바꾸기", "import `{f}` and replace the words", f=files["srt"])
                    + (T(", 스타일: {s}", ", style: {s}", s=style) if style else ""))
    # counts only ("꾸밈 글자 5곳"), as the verdict states them; what each one is stays under “Packaging layer”
    verdict = str((b.get("summary") or {}).get("verdict") or "")
    rest = [x.strip() for x in re.split(r"[、,]\s*", verdict.split(T("편집 패키징: ", "editing package: "))[-1])
            if x.strip().startswith((T("꾸밈 글자", "styled"), T("제목", "title"), T("스티커", "sticker"))) and re.search(r"\d", x)] if T("편집 패키징: ", "editing package: ") in verdict else []
    if rest:
        bits.append(T("、", ", ").join(rest))
    bits.append(T("시간과 스타일은 「편집 패키징 층」 참조", "timing and style under “Packaging layer”"))
    return T("**자막과 꾸밈 글자**: ", "**Subtitles and styled text**: ") + T("；", "; ").join(bits)


def _music(b: dict) -> str | None:
    audio = b.get("audio") or {}
    m = audio.get("music") or {}
    if not m.get("present"):
        return None
    bits = []
    src = _src(b, "music")
    if src:
        bits.append(T("출처{s}", "source: {s}", s=src))
    bpm = audio.get("tempo_bpm") or m.get("tempo_bpm")
    if bpm:
        bits.append(T("약 {b:.0f} BPM", "about {b:.0f} BPM", b=float(bpm)))
    key = m.get("key") or {}
    if key.get("tonic") and float(key.get("confidence") or 0) >= 0.6:
        bits.append(T("{t} {m}", "{t} {m}", t=key["tonic"], m=T("장조", "major") if key.get("mode") == "major" else T("단조", "minor")))
    if audio.get("beat_synced_edit"):
        bits.append(T("컷이 비트에 맞음", "cuts land on the beat"))
    x = T("，", ", ").join(bits) or T("배경음악 있음", "music present")
    if dance.is_motion_video(b):  # the moves were set to this track: another song moves every hit
        return T("**배경음악**: {x}; 동작이 이 곡에 맞춰 짜였으므로 원곡(상업 이용 시 저작권 확인) 또는 BPM과 강박 위치가 같은 곡을 쓰고, 생성과 이어 붙이기 모두 이 곡에 맞춤",
                 "**Music**: {x}; the moves were set to this song, so use it (check the rights for commercial use) or one at the same BPM with the "
                 "accents in the same places, and generate and assemble against it", x=x)
    return T("**배경음악**: 속도와 분위기가 같은 곡 찾기({x})", "**Music**: find a track at the same tempo and mood ({x})", x=x)


def _sfx(b: dict) -> str | None:
    sfx = [e for e in (b.get("audio_plan") or {}).get("sfx_merged", []) if not e.get("in_scene")]
    if not sfx:
        return None
    return T("**효과음**: {k}곳, 「소리」의 시점에 맞춰 효과음 라이브러리에서 비슷한 것을 찾아 넣기", "**Sound effects**: {k}; place similar ones from a library at the times under “Sound”",
             k=len(sfx))


def _assemble() -> str:
    return T("**이어 붙여 비교**: 완성한 샷은 agent에게 원본 타임라인에 이어 붙이게 하고(아직 안 만든 곳은 원본으로 자리 채움), 원본과 나란히 놓은 비교 영상을 뽑으세요",
             "**Put it together and compare**: hand the shots you made to the agent; it places them on the original timeline, keeps the original where yours are missing, and renders a side-by-side comparison with the original")


# Kinds with their own order. "content" and "material" stand for the per-video steps filled in by steps().
_ORDER_SPEC: dict[str, list] = {
    "beat": [_music, "material", _edit, _packaging],
    "film": ["material", _footage, "content", _voice, _edit, _packaging, _music],
    "explainer": ["content", "material", _voice, _code, _local, _packaging, _music, _sfx],
    "screen": ["content", "material", _voice, _edit, _packaging, _music],
    "slideshow": ["content", "material", _voice, _local, _edit, _packaging, _music],
    "avatar": ["content", "material", _voice, _avatar, _edit, _packaging, _music],
    "ai_mv": [_music, "content", "material", _generate, _shoot_few, _local, _edit, _packaging, _sfx],  # the picture follows the song
    "dance": [_music, "material", _drive, _shoot, _generate, _edit, _packaging, _sfx],  # the moves were set to the track
}


def steps(b: dict, kind: str, also: str | None = None) -> list[str]:
    """The steps for this video in the order its kind is made; only steps with data behind them appear.
    `also`: a second kind covering a good part of the time; then every making step with data is listed."""
    live = kind in _LIVE_KINDS and not also
    content, mat = _content(b), _material(b, live, refs=kind in _GENERATED_KINDS + ("dance",) or bool(also))
    spec = None if also else _ORDER_SPEC.get(kind)
    order = [{"content": content, "material": mat}.get(x, x) if isinstance(x, str) else x for x in spec] if spec else None
    if order is None:
        if live:
            order = [content, mat, _shoot, _generate, _drive, _voice, _edit, _packaging, _music, _sfx]
        else:  # a few live shots inside a generated video get one pointer; a real live share gets the full shoot steps
            shoot = _shoot if also in _LIVE_KINDS or kind in _LIVE_KINDS else _shoot_few
            order = [content, mat, _generate, _drive, _avatar, shoot, _code, _local, _voice, _edit, _packaging, _music, _sfx]
    out: list[str] = []
    for x in order:
        got = x(b) if callable(x) else x
        for line in got if isinstance(got, list) else [got]:
            if line and line not in out:
                out.append(line)
    return out + [_assemble()]


def md(b: dict) -> list[str]:
    """The hands-on part of the remake section: the kind of video, then numbered steps built from this breakdown."""
    if ((b.get("intent") or {}).get("mode") or "") == "shoot":
        L = [T("현재 「실제 카메라 촬영(--mode shoot)」 기준으로 계획합니다: 원본 화면을 현장 카메라 배치와 조명 방안으로 옮겼으며 아래 순서대로 진행합니다.",
               "Planned for a live camera shoot (--mode shoot): translating the source pictures into real-world camera setups and lighting."), ""]
        L += [f"{i}. {x}" for i, x in enumerate(steps(b, "live_drama"), 1)]
        return L + [""]
    ks = kinds(b)
    if not ks:
        return []
    main = ks[0][0]
    L = [T("이 영상은 「{k}」에 해당합니다. 아래 순서대로 진행하며, 단계별 세부 사항은 뒤의 해당 절에 있습니다.",
           "This is a {k}. Do the steps in this order; the detail for each is in the matching subsection below.", k=NAME_ZH[main])]
    if len(ks) > 1:
        L[0] += T("또 길이의 {p:.0%}는 「{k}」이며, 단계에 함께 넣었습니다.", " {p:.0%} of the time is a {k}; its steps are included.", p=ks[1][1], k=NAME_ZH[ks[1][0]])
    L.append("")
    L += [f"{i}. {x}" for i, x in enumerate(steps(b, main, also=ks[1][0] if len(ks) > 1 else None), 1)]
    return L + [""]
