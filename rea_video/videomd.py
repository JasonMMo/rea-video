"""VIDEO.md: a video breakdown laid out for models. Read the card, then the map, then open only the file you need.

The output directory is the package. Levels, each cheaper than the next:
  L0  VIDEO.md front matter  the card: what the video is, how it was made, how sure        ~150 tokens
  L1  VIDEO.md body          overview, open questions and the map of every file below       ~1k tokens
  L2  video/<topic>.md       one topic per file; video/timeline.md is the spine: one line per shot
  L3  video/shots/07.md      everything about one shot: what is visible, what is inferred and why, remake prompts
  L4  breakdown.json, shots/, stems/, sfx/, packaging/   raw data and media
Every file opens with front matter saying what it covers and roughly how many tokens it holds, so a reader can decide
before opening it. Paths are relative to the package root. In timeline lines a key ending in `~` is the tools'
inference; keys without it are what is visible on screen or measured directly. The spec is https://github.com/videomd/videomd; reading and checking use the `videomd` package.
"""
from __future__ import annotations

import html
import re
import shutil
from pathlib import Path

import yaml

from .readings import shot_description
from . import entities, narrative, performance
from .classify import LABEL_ZH
from .i18n import T, join

FORMAT = "videomd"
VERSION = 1
ENTRY = "VIDEO.md"
DIR = "video"
BLOCK = "videomd-timeline"
MAP_BLOCK = "videomd-map"

# producer-side values -> the neutral ids in the spec
DECIDED_BY = {"deterministic": "tools", "fused": "model", "fused_agent": "agent", "user": "human"}
OVERLAY_ID = {"huazi": "styled_text"}
# shot-boundary kinds from the cut detector -> transition ids in the spec (`x-` = not in the taxonomy); plain cuts are not written
TRANSITION_ID = {"jump": "jump_cut", "fade": "fade_through", "dissolve": "dissolve", "wipe": "wipe", "flash": "flash",
                 "slide": "slide", "whip": "whip", "zoom": "zoom", "spin": "spin", "blur": "x-blur", "glitch": "glitch",
                 "shake": "x-shake", "effect": "x-effect", "mg_transition": "x-mg_transition",
                 "morph": "x-morph", "match": "x-match"}

# timeline keys, in line order; `~` = inferred by the tools
KEYS = ("story", "seen", "act", "layers", "camera", "transition", "overlay", "made~", "material~", "remake", "flag")


# ------------------------------------------------------------------ helpers ---------------------------------------

def tokens(text: str) -> int:
    """Rough token count: ~4 ASCII characters per token, ~1.5 tokens per 2 CJK characters."""
    ascii_n = sum(c.isascii() for c in text)
    return int(ascii_n / 4 + (len(text) - ascii_n) * 0.75) + 1


def _one_line(s, limit: int | None = None) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).replace(" | ", " / ").replace("|", "/").strip()
    return s[:limit] + "…" if limit and len(s) > limit else s


def _front(meta: dict, body: str) -> str:
    fm = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, width=1000).strip()
    return f"---\n{fm}\n---\n\n{body.strip()}\n"


def _sized(meta: dict, body: str) -> str:
    """Front matter + body, with the body's size in the front matter."""
    return _front({**meta, "tokens": tokens(body)}, body)


_RE_DETAILS = re.compile(r'^<details(?: class="ref")?><summary>(.*)</summary>$')
_RE_INLINE_IMG = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")


def _plain(lines: list[str]) -> str:
    """A report section without the HTML folds: a model reads the whole file it opened."""
    out = []
    for ln in lines:
        s = ln.strip()
        m = _RE_DETAILS.match(s)
        if m:
            out.append(f"**{html.unescape(m.group(1))}**")
        elif s != "</details>" and not ln.startswith("![") and not (s.startswith("<!--") and s.endswith("-->")):
            out.append(_RE_INLINE_IMG.sub(r"`\1`", ln))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _shot_name(i: int) -> str:
    return f"{i:02d}"


# ------------------------------------------------------------------ timeline (the spine) --------------------------

_TRANSITION_WORDS = {"jump_cut": ("점프 컷", "jump cut"), "fade_through": ("검은/흰 화면 전환", "fade through"), "dissolve": ("디졸브", "dissolve"),
                     "wipe": ("와이프", "wipe"), "flash": ("흰 섬광", "flash"), "slide": ("푸시 전환", "slide"), "whip": ("휩 팬", "whip pan"),
                     "zoom": ("줌 전환", "zoom"), "spin": ("회전 전환", "spin"), "x-blur": ("블러 전환", "blur"), "glitch": ("글리치 전환", "glitch"),
                     "x-shake": ("흔들림 전환", "shake"), "x-effect": ("전환 효과", "transition effect"),
                     "x-mg_transition": ("레이아웃 전환", "layout change"), "x-morph": ("형태 변화 전환", "morph"),
                     "x-match": ("매치 컷", "match cut")}


def _transition_in(r: dict) -> dict:
    """The spec's transition_in for a shot record: type, and time / direction when measured; {} for a plain cut."""
    tid = TRANSITION_ID.get(r.get("transition_in") or "cut")
    if not tid:
        return {}
    tr = r.get("transition") or {}
    # the spec's time spans the start of the shot
    span = ({"time": [round(min(tr["start"], r["start"]), 3), round(max(tr["end"], r["start"]), 3)]}
            if tr.get("start") is not None and tr.get("end") is not None and "start" in r else {})
    return {"type": tid, **span, **{k: tr[k] for k in ("direction", "via", "mode") if tr.get(k)}}


def timeline_line(r: dict, roles: dict, units: dict) -> str:
    from .report import CAMERA_ZH, _layers, _origin, _route

    base = r["base"]
    f = {}
    n = roles.get(r["index"]) or {}
    if n.get("role_zh") or n.get("point"):
        f["story"] = _one_line(join(x for x in (n.get("role_zh"), n.get("point")) if x), 48)
    desc = shot_description(r)
    if desc:
        f["seen"] = _one_line(desc, 60)
    act = performance.of(r)
    if act:
        f["act"] = _one_line(performance.summary(act), 40)
    f["camera"] = CAMERA_ZH.get((r.get("features") or {}).get("camera", "unknown"), "—")
    trans = TRANSITION_ID.get(r.get("transition_in") or "cut")
    if trans:
        dur = (r.get("transition") or {}).get("duration")
        f["transition"] = T(*_TRANSITION_WORDS[trans]) + (f" {dur:.1f}s" if dur and dur >= 0.1 else "")
    if _layers(r) != "—":
        f["overlay"] = _layers(r)
    made = f"{base['label_zh']} {base['confidence']:.0%}"
    alt = next(((k, v) for k, v in sorted(base["probs"].items(), key=lambda kv: -kv[1]) if k != base["label"] and v >= 0.01), None)
    if alt and base["decided_by"] != "user":
        made += T(" · 차선 {l} {p:.0%}", " · runner-up {l} {p:.0%}", l=LABEL_ZH[alt[0]], p=alt[1])
    f["made~"] = made
    f["material~"] = _one_line(_origin(r), 40)
    f["remake"] = _one_line(_route(r, units), 30)
    flags = []
    if base["decided_by"] == "user":
        flags.append(T("사용자 수정", "user correction"))
    elif base["confidence"] < 0.6:
        flags.append(T("낮은 신뢰도", "low confidence"))
    if base.get("uncertain"):
        flags.append(T("확인 필요", "to confirm"))
    if base.get("disputed"):
        flags.append(T("의견 상이", "disputed"))
    if flags:
        f["flag"] = ",".join(flags)
    head = f"#{_shot_name(r['index'])} {r['start']:.1f}-{r['end']:.1f}"
    return " | ".join([head] + [f"{k} {f[k]}" for k in KEYS if f.get(k)])


def _legend() -> list[str]:
    return [T("한 줄에 샷 하나: `#번호 시작-끝(초) | 키 값 | …`. 키 뒤에 `~`가 있으면 도구의 추론, 없으면 화면에서 보이거나 직접 측정한 것입니다.",
              "One shot per line: `#<n> start-end (s) | key value | …`. A key ending in `~` is the tools' inference; keys without it are visible on screen or measured directly."),
            T("`story` 서사에서의 역할과 요점 · `seen` 화면에서 본 것 · `act` 연기(감정, 강도, 표정) · `camera` 카메라 움직임 · `overlay` 겹침 층 · `made~` 제작 방식(추론) · "
              "`material~` 소재 출처(추론) · `remake` 재현 경로 · `flag` 검토 필요",
              "`story` job in the story and the point · `seen` what is on screen · `act` acting (emotion, strength, face) · `camera` camera move · `overlay` overlays · `made~` how it was made (inferred) · "
              "`material~` where the material came from (inferred) · `remake` remake route · `flag` needs a second look"),
            T("샷 하나의 모든 세부는 `{d}/shots/번호.md`에 있습니다(예: `{d}/shots/07.md`).", "Full detail for a shot is in `{d}/shots/<n>.md` (e.g. `{d}/shots/07.md`).", d=DIR)]


# ------------------------------------------------------------------ per-shot files ---------------------------------

def _beats(r: dict) -> list[dict]:
    """The shot's key frames as the spec's `beats`: moments worth finding without splitting a long shot."""
    out = []
    for k in r.get("keyframes") or []:
        t = k.get("t")
        role = k.get("role", "")
        if t is None or role in ("first", "last") or not r["start"] <= t <= r["end"]:
            continue
        out.append({"time": [round(t, 3), round(t, 3)], "what": T(*KEY_ROLE_WORDS.get(role, (role or "화면 변화", role or "change")))})
    return out


def _pip_layers(r: dict, stickers: list[dict]) -> list[dict]:
    """A composite picture, when a picture-in-picture window covers at least half of the shot."""
    span = max(1e-3, r["end"] - r["start"])
    pips = [s for s in stickers if s.get("kind") == "pip" and s.get("confidence") != "low" and s.get("bbox")
            and not s.get("in_picture") and (min(s["t1"], r["end"]) - max(s["t0"], r["start"])) / span >= 0.5]
    if not pips:
        return []
    layers = [{"id": "main", "role": "base", "region": [0, 0, 1, 1]}]
    for n, s in enumerate(pips, 1):
        x, y, w, h = (max(0.0, min(1.0, float(v))) for v in s["bbox"])
        layers.append({"id": f"pip{n}", "role": "pip", "region": [x, y, min(w, round(1 - x, 4)), min(h, round(1 - y, 4))],
                       **({"seen": _one_line(s["what"], 60)} if s.get("what") else {})})
    return layers


def _shot_file(r: dict, *, scene: int | None = None, stickers: list[dict] | None = None) -> str:
    from .report import _shot_detail_md

    base = r["base"]
    probs = sorted(base["probs"].items(), key=lambda kv: -kv[1])
    assets = r.get("assets") or {}
    beats = _beats(r)
    layers = _pip_layers(r, stickers or [])
    meta = {
        FORMAT: VERSION, "part": "shot", "shot": r["index"], "time": [round(r["start"], 3), round(r["end"], 3)],
        "camera": (r.get("features") or {}).get("camera", "unknown"),
        "overlays": sorted({OVERLAY_ID.get(l["kind"], l["kind"]) for l in r.get("layers", [])}),
        "inferred": {"made": base["label"], "p": base["confidence"],
                     "alternatives": dict([(k, v) for k, v in probs if k != base["label"] and v > 0][:2]),
                     "decided_by": DECIDED_BY.get(base["decided_by"], base["decided_by"]), "real_material": bool((r.get("material") or {}).get("has_real_material"))},
        "flags": [k for k in ("uncertain", "disputed") if base.get(k)] + (["low_confidence"] if base["confidence"] < 0.6 and base["decided_by"] != "user" else []),
        **({"scene": scene} if scene else {}),
        **({"beats": beats} if beats else {}),
        **({"layers": layers} if layers else {}),
        **({"transition_in": _transition_in(r)} if _transition_in(r) else {}),
        **({"keyframes": [[k["t"], k.get("role", "")] for k in r["keyframes"]]} if r.get("keyframes") else {}),
        "frames": {k: v for k, v in (("sheet", assets.get("sheet")), ("first", assets.get("first_frame")), ("last", assets.get("last_frame"))) if v},
    }
    title = T("# 샷 {i} · {a}–{z}s · {v}", "# Shot {i} · {a}–{z}s · {v}", i=r["index"], a=f"{r['start']:.1f}", z=f"{r['end']:.1f}", v=r.get("verdict", ""))
    return _sized(meta, title + "\n\n" + _plain(_shot_detail_md(r)))


# ------------------------------------------------------------------ topic files ------------------------------------

def _topics(b: dict) -> list[tuple[str, str, str, list[str]]]:
    """(file stem, title, when to read it, report section lines)."""
    from .moments import videomd as moments_md
    from .report import _audio_md, _cast_md, _content_md, _expand_md_marks, _remake_md, _visual_md, packaging_md

    return [
        ("moments", T("특별한 순간", "Special moments"), T("마술 공개, 반전, 클라이맥스, 들통: 시간, 핵심 프레임, 클립", "reveals, twists, climaxes, goofs: times, key frames, clips"), moments_md(b)),
        ("content", T("내용과 구조", "Content and structure"), T("말하려는 것, 서사 흐름, 구조 타임라인, 대사", "what it says, the narrative line, structure, the script"), _content_md(b)),
        ("cast", T("캐릭터, 장면, 소품", "Cast, scenes and props"), T("캐릭터 참조 이미지 제작, 첫 프레임 프롬프트 작성", "reference images for characters, first-frame prompts"), _cast_md(b)),
        ("sound", T("소리", "Sound"), T("목소리, BGM, 효과음, 박자, 출처", "voice, music, sound effects, beats and sources"), _expand_md_marks(_audio_md(b), b)),
        ("rhythm", T("리듬과 키프레임", "Rhythm and key frames"), T("컷 지점과 전환 시간, 샷 길이, 화면 변화 곡선, 샷별 키프레임", "when cuts and transitions happen, shot lengths, the change curve, key frames of each shot"), rhythm_md(b)),
        ("look", T("촬영 기법, 조명, 편집", "Camera, lighting and editing"), T("실사 샷이 있을 때: 샷 크기, 카메라 위치, 조명, 장비", "for filmed shots: framing, camera, lighting, kit"), _visual_md(b)),
        ("packaging", T("편집 패키징", "Packaging"), T("자막, 꾸밈 글자, 스티커, 화면 속 화면의 시간과 스타일", "subtitles, styled text, stickers, picture-in-picture: timing and style"), packaging_md(b)),
        ("remake", T("재현 방안", "Remake plan"), T("생성 단위, 촬영 세션, 코드 합성, 준비할 실제 소재, 연기와 감정", "generation units, shoots, code builds, real material to collect, acting and emotion"), _remake_md(b)),
    ]


KEY_ROLE_WORDS = {"first": ("첫 프레임", "first"), "last": ("끝 프레임", "last"), "move_start": ("동작 시작", "move starts"),
                  "move_end": ("동작 완료", "move ends"), "extreme": ("전환점 / 극값", "turn / extreme"), "enter": ("요소 등장", "element in"),
                  "exit": ("요소 이탈", "element out"), "framing": ("구도 변화", "framing change"), "expression": ("표정 정점", "expression peak"),
                  "transition_mid": ("전환 중간", "mid-transition"), "light": ("색·빛 급변", "colour / light change"),
                  "beat": ("박자 맞춤", "on the beat"), "missed": ("보충 키프레임", "added key frame"), "change": ("화면 변화", "change")}


def _curve(vals: list[float], every: float, per: float = 0.5) -> str:
    """The change curve as one digit (0-9) per `per` seconds: the rhythm at a glance, a few tokens per second."""
    k = max(1, int(round(per / every)))
    return "".join(str(min(9, int(max(vals[i:i + k]) * 10))) for i in range(0, len(vals), k))


def rhythm_md(b: dict) -> list[str]:
    """Cuts, transitions, shot lengths, the change curve and every shot's key frames, with times."""
    rh, sv = b.get("rhythm") or {}, b.get("survey") or {}
    if not rh and not any(r.get("keyframes") for r in b.get("shots", [])):
        return []
    out = [T("# 리듬과 키프레임", "# Rhythm and key frames"), ""]
    fps = float((b.get("source") or {}).get("fps") or 0)
    if fps:
        out += [T("프레임률 {f:g}fps. 시간 뒤의 @숫자는 원본 프레임 번호(0부터): 재현할 때 프레임 번호로 컷과 키프레임을 맞추세요. 초를 반올림하면 한 프레임이 어긋납니다.",
                  "{f:g} fps. The @number after a time is the original's frame number (from 0): line cuts and key frames up by "
                  "frame number, rounded seconds can be a frame off.", f=fps), ""]

    def at(t: float, frame=None) -> str:
        f = frame if frame is not None else (int(round(t * fps)) if fps else None)
        return f"{t:.3f}s" + (f" @{f}" if f is not None else "")
    if rh:
        out += [T("분당 {n}컷, 평균 샷 {m}s; 샷 길이: {l}", "{n} cuts a minute, mean shot {m}s; shot lengths: {l}",
                  n=rh.get("cuts_per_min"), m=rh.get("mean_shot_s"), l=" ".join(f"{x:.1f}" for x in rh.get("shot_lengths", []))), ""]
        if rh.get("change"):
            out += [T("화면 변화 곡선(0.5초당 한 자리, 0 정지 – 9 전부 변함):", "Change curve (one digit per 0.5 s, 0 still – 9 all new):"),
                    "", f"`{_curve(rh['change'], float(rh.get('change_step_s') or 0.25))}`", ""]
    if sv.get("cuts"):
        out += [T("## 컷 지점과 전환", "## Cuts and transitions"), ""]
        names = sv.get("scenes") or []  # what each stretch shows, as the closer looks named it

        last = [""]

        def named(t0: float, t1: float) -> str:
            got = [n["name"] for n in names if t0 - 0.05 <= n["t"] < t1 - 0.05 and n["name"] != last[0]]
            if not got:
                return ""
            last[0] = got[-1]
            return f" → {got[-1]}"
        ends = [c["t"] for c in sv["cuts"]] + [1e9]
        if (first := named(0.0, ends[0])):
            out.append(f"- {at(0.0, 0)}{first}")
        for k, c in enumerate(sv["cuts"]):
            span = c.get("span") or [c["t"], c["t"]]
            dur = f" {span[1] - span[0]:.2f}s" if span[1] > span[0] and c.get("kind", "cut") not in ("cut", "jump") else ""
            dur = f" {span[1] - span[0]:.2f}s ({at(span[0])} – {at(span[1])})" if dur else ""
            out.append(f"- {at(c['t'], c.get('frame'))} {c.get('kind', 'cut')}{dur}" + (T("(확인 필요)", " (to confirm)") if c.get("unsure") else "")
                       + named(span[0], ends[k + 1]))
        out.append("")
    rows = [(r["index"], r["keyframes"]) for r in b.get("shots", []) if r.get("keyframes")]
    if rows:
        out += [T("## 샷별 키프레임", "## Key frames per shot"), ""]
        for i, kf in rows:
            out.append(f"- #{i}: " + ", ".join(f"{at(k['t'], k.get('frame'))} {T(*KEY_ROLE_WORDS.get(k.get('role', ''), (k.get('role', ''), k.get('role', ''))))}" for k in kf))
    return out


def _has_body(text: str) -> bool:
    return sum(1 for ln in text.splitlines() if ln.strip() and not ln.startswith("#")) >= 1


# ------------------------------------------------------------------ entry (L0 + L1) -----------------------------------

def _card(b: dict, *, scenes: int = 0, transcript: str | None = None) -> dict:
    s, src = b["summary"], b["source"]
    from . import __version__

    readers = ["tools"] + (["model"] if b["analysis"]["vlm"].get("used") else []) + (["agent"] if (b["analysis"].get("review") or {}).get("shots") else [])
    if any(r["base"]["decided_by"] == "user" for r in b["shots"]):
        readers.append("human")
    source = {"file": src["filename"]}
    digest = _sha256(src.get("path"))
    if digest:
        source["sha256"] = digest
    source.update({"duration": src["duration"], "size": f"{src['width']}x{src['height']}", "fps": src["fps"], "aspect": src["aspect_ratio"]})
    return {
        FORMAT: VERSION, "name": slug(Path(src["filename"]).stem), "description": _description(b),
        "source": source, "shots": len(b["shots"]), **({"scenes": scenes} if scenes else {}),
        **({"tracks": {"transcript": transcript}} if transcript else {}), "lang": b.get("lang", "zh"),
        "made_mix": {m["label"]: m["ratio"] for m in s["production_mix"]}, "confidence": s["confidence"],
        "readers": readers, "open_questions": len(entities.open_questions(b)),
        "generator": {"name": "rea-video", "version": __version__},
    }


def slug(stem: str) -> str:
    """A card name: lowercase letters, digits and single hyphens, at most 64 characters."""
    s = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:64].strip("-")
    return s or "video"


def _description(b: dict) -> str:
    """What the video is about first, then how it was made: an agent picks a package by this line."""
    about = _about(b)
    made = join(f"{m['label_zh']} {m['ratio']:.0%}" for m in b["summary"]["production_mix"])
    made = T("제작 방식(추론): {m}", "Made with (inferred): {m}", m=made)
    return _one_line(f"{about} {made}" if about else made, 1000)


def _about(b: dict) -> str:
    """What the video shows or says, from the best source this run has: the whole-video read, the story beats, what
    the shots show, the opening lines, the file's title. Empty only when none of them says anything."""
    whole = _one_line((b.get("review_story") or {}).get("summary") or (b.get("whole_video_vlm") or {}).get("summary"), 600)
    if whole:
        return whole
    points = list(dict.fromkeys(p for st in narrative.beats(b) for p in st.get("points") or [] if p))[:3]
    if points:
        return _one_line(T("；", "; ").join(points), 600)
    seen = [d for d in (shot_description(r) for r in b.get("shots", [])) if d][:2]
    if seen:
        return _one_line(T("；", "; ").join(seen), 400)
    said = [str(ln.get("text") or "").strip() for ln in ((b.get("speech") or {}).get("lines") or [])[:3]]
    said = [x for x in said if x]
    if said:
        return T("도입 대사: 「{x}」.", "Opens with: “{x}”.", x=_one_line(" ".join(said), 160))
    title = re.sub(r"[_\-\s]*\d{6,}[_\-\s\d]*", " ", Path(str((b.get("source") or {}).get("filename") or "")).stem).strip(" _-")
    return T("《{t}》。", "“{t}”.", t=_one_line(title, 80)) if re.search(r"[^\W\d_]", title) else ""


LONG_VIDEO_S = 120.0  # past this, a reader wants the parts of the video before its timeline


def _scenes(b: dict) -> list[dict]:
    """The story beats as the spec's scenes, for a long video. Nothing unless they cover every shot once, in order."""
    shots = b.get("shots") or []
    if float((b.get("source") or {}).get("duration") or 0) < LONG_VIDEO_S or len(shots) < 2:
        return []
    steps = narrative.beats(b)
    if len(steps) < 2 or [i for st in steps for i in st["shots"]] != [r["index"] for r in shots]:
        return []
    by = {r["index"]: r for r in shots}
    return [{"n": n, "first": st["shots"][0], "last": st["shots"][-1], "shots": st["shots"],
             "start": by[st["shots"][0]]["start"], "end": by[st["shots"][-1]]["end"],
             "story": _one_line(join(x for x in (st.get("role_zh"), (st.get("points") or [""])[0]) if x), 60)}
            for n, st in enumerate(steps, 1)]


def _scenes_md(scenes: list[dict]) -> str:
    lines = [f"#S{s['n']:02d} {s['start']:.3f}-{s['end']:.3f} | shots {s['first']}-{s['last']}" + (f" | story {s['story']}" if s["story"] else "")
             for s in scenes]
    body = "\n".join([T("# 장면", "# Scenes"), "", T("긴 영상은 여기를 먼저 읽고 해당 샷을 여세요.", "For a long video, read this first, then open the shots you need."),
                      "", "```videomd-scenes", *lines, "```"])
    return _sized({FORMAT: VERSION, "part": "scenes", "scenes": len(scenes)}, body)


def _vtt_time(t: float) -> str:
    ms = int(round(max(0.0, float(t)) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _transcript(b: dict) -> str:
    """Who says what, when, as WebVTT. Empty when no speech was recognised."""
    out = ["WEBVTT", ""]
    for ln in (b.get("speech") or {}).get("lines") or []:
        text = html.escape(_one_line(ln.get("text"), 500), quote=False) if isinstance(ln, dict) else ""
        if not text or ln.get("start") is None or ln.get("end") is None or float(ln["end"]) <= float(ln["start"]):
            continue
        who = re.sub(r"[<>&\n]", "", str(ln.get("speaker") or "")).strip()
        out += [f"{_vtt_time(ln['start'])} --> {_vtt_time(ln['end'])}", f"<v {who}>{text}" if who else text, ""]
    return "\n".join(out) if len(out) > 2 else ""


def _sha256(path) -> str | None:
    """sha256 of the whole source file, when it is still where the breakdown found it."""
    import hashlib

    if not path or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _next_steps(b: dict) -> list[str]:
    """The commands to run next for this video, so a reader of this page alone takes the right route."""
    labels = {sh["base"]["label"] for sh in b["shots"]}
    L = []
    if not (b.get("analysis") or {}).get("review") and not ((b.get("analysis") or {}).get("vlm") or {}).get("used"):
        L.append(T("VLM 미사용: 이미지를 볼 수 있으면 먼저 검토, `rea-video review <이 디렉터리>` → `review_answers.json` 작성 → `rea-video apply-review <이 디렉터리>`",
                   "No VLM ran: if you can see images, review first: `rea-video review <this dir>` → fill `review_answers.json` → `rea-video apply-review <this dir>`"))
    L.append(T("재현: 생성, 이어 붙이기, 검수는 Capsule Cinema가 담당합니다. `rea-video remake <이 디렉터리>`가 넘겨 주며 자동 가능한 것은 먼저 처리하고 나머지는 원본으로 자리를 채웁니다. 샷별 남은 작업은 `remake/status.md`에 있습니다. 새 샷을 얻으면 `remake/mine.json`에 적고 다시 실행",
               "Remake: Capsule Cinema does the generation, assembly and checks. `rea-video remake <this dir>` hands over to it, does what can be done automatically and keeps the original elsewhere; `remake/status.md` "
               "says per shot what is left. Add incoming clips to `remake/mine.json` and run it again"))
    if "code_render" in labels:
        L.append(T("코드 렌더링 샷은 코딩 능력이 강한 모델(예: Claude Opus 5.5 이상, Gemini 4 계열)이 `video/rhythm.md`의 리듬과 키프레임에 따라 코드로 다시 만드는 것을 권장하며 HyperFrames, Remotion을 참고할 수 있습니다; "
                   "`rea-video code-remake <이 디렉터리>`는 입자 / 데이터 시각화류 화면의 빠른 초안만 만듭니다",
                   "Code-rendered shots are best rebuilt in code by a strong coding model (such as Claude Opus 5.5 or later, or the Gemini 4 series), optionally on HyperFrames or Remotion, from the rhythm and key frames in "
                   "`video/rhythm.md`; `rea-video code-remake <this dir>` only makes a quick draft for particles / data-visualisation pictures"))
    mo = b.get("moments") or {}
    if mo.get("status") == "pending" and mo.get("genre") in ("magic", "drama"):  # other videos: only when the user asks
        L.append(T("특별한 순간(마술 공개, 반전, 클라이맥스, 들통)은 아직 찾지 않음: `rea-video moments <이 디렉터리>`를 실행하고 출력을 보고 답하세요" +
                   ("; 마술 영상이므로 권장" if mo.get("genre") == "magic" else ""),
                   "Special moments (reveals, twists, climaxes, goofs) not looked for yet: `rea-video moments <this dir>`, answer from the images" +
                   ("; a magic video: worth doing" if mo.get("genre") == "magic" else "")))
    if (b.get("production_plan") or {}).get("drive"):
        L.append(T("춤 / 동작 샷은 첫·끝 프레임 생성을 쓰지 않음: `rea-video drive <이 디렉터리>`가 자막을 지우고 멈춤 지점에서 자른 구동 영상을 만들며, 생성한 구간은 `--join`으로 이어 붙입니다. 경로와 프롬프트는 `video/remake.md`의 「동작 구동」",
                   "Dance / action shots are not generated from first / last frames: `rea-video drive <this dir>` writes caption-free drive clips cut at calm moments, "
                   "and `--join` puts the generated segments back; routes and prompts under “Motion drive” in `video/remake.md`"))
    if labels & {"ai_video", "cg_3d", "anim_2d", "stop_motion", "avatar"}:
        L.append(T("AI류 샷: 프롬프트는 `video/remake.md`의 「생성 단위」; 자동 생성은 Capsule Cinema 사용: `scripts/remake_reference.py prepare <이 디렉터리>` 후 `run <jobs.json> --dry-run`. 과금되므로 먼저 사용자에게 확인",
                   "AI shots: prompts are in the generation units of `video/remake.md`; for automatic generation use Capsule Cinema: `scripts/remake_reference.py prepare <this dir>`, then `run <jobs.json> --dry-run` (paid: ask the user first)"))
    return L


def _overview(b: dict, files: list[tuple[str, str, str, int]]) -> str:
    s = b["summary"]
    w = b.get("whole_video_vlm") or {}
    story_sum = (b.get("review_story") or {}).get("summary") or w.get("summary")
    L = [f"# {b['source']['filename']}", "", T("**결론**(추론): {v}", "**Verdict** (inferred): {v}", v=s["verdict"])]
    if story_sum:
        L.append(T("**주제**: {s}", "**What it says**: {s}", s=_one_line(story_sum, 200)))
    steps = narrative.beats(b)
    if steps:
        L.append(T("**서사 흐름**: ", "**Narrative**: ") + " → ".join(
            f"#{st['shots'][0]:02d}" + (f"-{st['shots'][-1]:02d}" if len(st["shots"]) > 1 else "") + f" {st['role_zh'] or _one_line((st['points'] or ['?'])[0], 16)}"
            for st in steps))
    L.append(T("**제작 방식**(추론, 길이 기준): ", "**Made with** (inferred, by duration): ") + join(f"{m['label_zh']} {m['ratio']:.0%}" for m in s["production_mix"]))
    if s.get("production"):
        L.append(T("**재현**: {p}", "**Remake**: {p}", p=s["production"]))
    rm = s.get("real_material") or {}
    if rm.get("shots"):
        L.append(T("**확보할 실제 소재**: 샷 {n}개({r:.0%} 길이), 목록은 `{d}/remake.md`", "**Real material to collect**: {n} shots ({r:.0%} of the duration), list in `{d}/remake.md`", d=DIR,
                   n=len(rm["shots"]), r=rm["ratio"]))
    L += ["", T("## 다음 단계", "## Next steps"), ""] + [f"- {x}" for x in _next_steps(b)]
    qs = entities.open_questions(b)
    L += ["", T("## 불확실한 점", "## Open questions"), ""] + ([f"- {_one_line(q, 160)}" for q in qs[:8]] or [T("- 없음", "- None")])
    if len(qs) > 8:
        L.append(T("- 그 밖에 {n}곳, `{d}/timeline.md`에서 `flag`가 있는 줄 참조", "- {n} more, see the `flag` lines in `{d}/timeline.md`", d=DIR, n=len(qs) - 8))
    L += ["", T("## 지도", "## Map"), "",
          T("이 페이지를 먼저 읽고 세부가 필요할 때만 해당 파일을 여세요. 각 줄은 `경로 | 약 token | 내용 · 언제 읽는지`이며 경로는 이 디렉터리 기준입니다.",
            "Read this page first; for detail, open only the file you need. Each line is `path | ~tokens | what is in it · when to read it`; paths are relative to this directory."), "",
          f"```{MAP_BLOCK}"]
    L += [f"{p} | {n if n else '-'} | {_one_line(title)} · {_one_line(when)}" for p, title, when, n in files] + ["```"]
    L += ["", T("## 읽는 법", "## How to read"), ""] + [f"- {x}" for x in _legend()] + [
        T("- 「본 것」은 스크린샷으로 대조할 수 있고 「추론」은 도구와 이미지 판독 모델의 판단이며 근거는 샷별 파일의 「판단 근거」에 있습니다. 둘이 맞지 않으면 스크린샷이 기준입니다.",
          "- What is “seen” can be checked against the frames; what is “inferred” is the tools' and image readers' judgement, with the basis in each shot file. When they disagree, trust the frames.")]
    return "\n".join(L)


# ------------------------------------------------------------------ write -------------------------------------------

def write(b: dict, out: Path) -> Path:
    """Write the package into `out` (the breakdown's output directory). Returns the entry file."""
    from .report import _unit_of

    d = out / DIR
    if d.is_dir():
        shutil.rmtree(d, ignore_errors=True)  # generated: a re-run with a different shot count must not leave stale shot files
        for old in list(d.rglob("*")) if d.is_dir() else []:
            if old.is_file():
                old.unlink(missing_ok=True)
    (d / "shots").mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, str, str, int]] = []

    def put(rel: str, text: str, title: str, when: str) -> None:
        (out / rel).write_text(text, encoding="utf-8")
        files.append((rel, title, when, tokens(text)))

    roles, units = narrative.shot_roles(b), _unit_of(b)
    lines = [timeline_line(r, roles, units) for r in b["shots"]]
    body = "\n".join([T("# 타임라인", "# Timeline"), ""] + _legend() + ["", f"```{BLOCK}"] + lines + ["```"])
    put(f"{DIR}/timeline.md", _sized({FORMAT: VERSION, "part": "timeline", "shots": len(lines)}, body),
        T("타임라인: 한 줄에 샷 하나", "Timeline: one line per shot"), T("어느 구간의 내용, 검토가 필요한 샷, 샷 제작법을 알고 싶을 때", "what a stretch says, which shots need review, how a shot was made"))
    scenes = _scenes(b)
    if scenes:
        put(f"{DIR}/scenes.md", _scenes_md(scenes), T("장면: 긴 영상의 분할", "Scenes: the parts of a long video"),
            T("긴 영상은 여기를 먼저 읽고 해당 샷 열기", "read first for a long video, then open the shots you need"))
    for stem, title, when, section in _topics(b):
        text = _plain(section)
        if _has_body(text):
            put(f"{DIR}/{stem}.md", _sized({FORMAT: VERSION, "part": stem}, text), title, when)
    transcript_rel = None
    transcript = _transcript(b)
    if transcript:
        transcript_rel = f"{DIR}/transcript.vtt"
        put(transcript_rel, transcript, T("대사 트랙: 누가 언제 무엇을 말했는지", "Transcript: who says what, when"),
            T("대사 인용, 자막과 더빙 제작", "quoting speech, subtitles and voice-over"))
    scene_of = {i: s["n"] for s in scenes for i in s["shots"]}
    stickers = (b.get("packaging") or {}).get("stickers") or []
    shot_tokens = 0
    for r in b["shots"]:
        text = _shot_file(r, scene=scene_of.get(r["index"]), stickers=stickers)
        (d / "shots" / f"{_shot_name(r['index'])}.md").write_text(text, encoding="utf-8")
        shot_tokens += tokens(text)
    files.append((f"{DIR}/shots/*.md", T("샷별 세부, token은 파일당 평균값", "Per-shot detail, tokens per file on average"),
                  T("샷 검증: 본 것, 추론과 근거, 프롬프트, 프레임 이미지", "checking one shot: what is seen, the inference and its basis, prompts, frames"),
                  shot_tokens // max(1, len(b["shots"]))))
    if (out / "breakdown.json").is_file():
        files.append(("breakdown.json", T("전체 원시 데이터", "Full raw data"), T("프로그램용; 모델은 보통 열 필요 없음", "for programs; a model rarely needs it"),
                      tokens((out / "breakdown.json").read_text(encoding="utf-8"))))
    for rel, what, when in (
            ("shots/", T("샷별 콘택트 시트와 첫·끝 프레임", "contact sheet, first and last frame of each shot"), T("이미지로 검증", "checking by eye")),
            ("storyboard.jpg", T("영상 전체 스토리보드", "storyboard of the whole video"), T("전체를 한눈에 보기", "the whole video at a glance")),
            ("stems/", T("목소리, 배경음, 효과음 분리 트랙", "voice, music and effects stems"), T("소리 듣기, 더빙과 배경음 재현", "listening, remaking the sound")),
            ("sfx/", T("효과음별 미리듣기 클립", "a clip of each sound effect"), T("같은 효과음 찾기", "finding matching effects")),
            ("packaging/", T("자막 파일, 패키징 타임라인, 스티커 캡처", "subtitle files, packaging timeline, sticker frames"), T("자막과 패키징 재현", "remaking subtitles and packaging")),
            ("moments/", T("특별한 순간의 핵심 프레임, 공개 도해, 슬로 숏폼", "key frames, step diagrams and slow-motion clips of special moments"), T("마술 공개와 핵심 순간 보기", "checking reveals and key moments")),
            ("frames/", T("화면 장면: 장면별 원본 크기 프레임, 위에 그린 층의 누끼와 샘플점, 측정값", "picture scenes: full-size frames, the drawn layer cut out and sampled, measurements"),
             T("코드 렌더링 화면 재현", "remaking rendered pictures")),
            ("audio.png", T("음성 파형과 박자 이미지", "waveform and beat chart"), T("리듬 보기", "seeing the rhythm"))):
        if rel == "packaging/" and not any(f[0] == f"{DIR}/packaging.md" for f in files):
            continue
        if (out / rel.rstrip("/")).exists():
            files.append((rel, what, when, 0))
    entry = out / ENTRY
    card = _card(b, scenes=len(scenes), transcript=transcript_rel)
    entry.write_text(_front(card, _overview(b, files)), encoding="utf-8")
    import subprocess
    import sys

    if sys.platform == "darwin" and shutil.which("dot_clean"):
        subprocess.run(["dot_clean", "-m", str(d), str(out)], capture_output=True, check=False)
    return entry


# ------------------------------------------------------------------ read and check: the videomd reference library --

def read(root: Path) -> dict:
    """The package as data: {"card", "map", "timeline": [shot dicts], "shots": {n: front matter}}."""
    import videomd

    return videomd.read(root)


def check(root: Path) -> list[str]:
    """Problems that make `root` a non-conforming package (empty list = conforms), per the VIDEO.md spec."""
    import videomd

    return videomd.check(root)
