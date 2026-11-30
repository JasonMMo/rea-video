"""The generation part of a remake: which shots a video model makes and how they are fed to it.

Three inputs, kept apart:
  - the breakdown: the source's shots, scenes and timing (facts, the same whatever model is used)
  - the remake intent (remake/intent.yaml, filled in with the user): the model, whether every shot is generated or only
    the ones the source generated, and what is swapped for what (people, animals, products), with images where given
  - the model's limits from the capability map: seconds per call, shots per call, reference video / images it takes

One packer turns them into generation units. The feed is chosen from what the model takes, best first:
  remix      the source stretch as reference video; the model copies cuts, camera and pacing
  keyframes  no reference video but several shots and images per call: one source frame per shot fixes composition
  frames     one shot per call from its first (and last) frame
  text       prompt only
and consecutive shots go into as few calls as the limits allow (a long stretch is cut where the scene changes).

Prompts come in two layers: a brief per unit (what each shot is in the source, what changes, which image is which) with a
generic draft, and the final prompt the agent writes for the model's own format (remake/prompts.json). `checks()` reports
what would go wrong before anything is paid for: images or reference seconds over the limit, very short units, too many
calls, swaps with nothing to show them, prompts that break the model's format.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from .readings import shot_description
from . import entities, performance
from .classify import LABEL_ZH
from .i18n import T, join, lang, model_name, semi, shot_ids, using
from .plan import camera_move_words, framing_words, hailuo_bracket, shot_prompts, with_acting

REF_CLIP_S = 15.0  # one reference video: Seedance / Kling take clips up to about 15 s each
SHORT_UNIT_S = 3.0  # a call this short on its own is unstable and wasteful
CALLS_PER_MIN = 12  # more calls than this per generated minute: the plan is cutting too finely
UNKNOWN_IMAGES = 4  # a model that takes reference images without a stated limit is planned for this many
REMIX_MIN_REF_S = 5.0  # reference video shorter than this per call is a motion / look reference, too short to carry a stretch of shots

GEN_LABELS = ("ai_video", "cg_3d", "anim_2d")
# generate = all: filmed and clipped shots are generated too (the user swaps people / products and remakes it by model);
# code, screen and still inserts are still built locally
ALL_GEN_LABELS = GEN_LABELS + ("live_action", "stop_motion", "film_footage", "avatar")
INSERT_LABELS = ("code_render", "screen_capture", "still_motion", "static_hold")
INTENT_FILE = Path("remake") / "intent.yaml"
REDRAWN_DIR = Path("remake") / "redrawn"
PROMPTS_FILE = Path("remake") / "prompts.json"

STRATEGY_ZH = {
    "edit": ("원본 다시 그리기(동작과 카메라는 원본 그대로)", "edit the source (action and camera kept)"),
    "remix": ("원본을 참고해 생성", "generate from the source as reference video"),
    "keyframes": ("키프레임 참조, 한 번에 여러 샷 생성", "multi-shot from key frames"),
    "frames": ("첫 프레임 / 첫·끝 프레임으로 샷별 생성", "first / last frame, shot by shot"),
    "text": ("텍스트로 영상 생성", "text to video"),
}
VALID_MODES = ("match", "ai", "shoot")
VALID_STRATEGIES = ("edit", "remix", "keyframes", "frames", "text")
VALID_VIDEO_REFS = ("auto", "none", "source", "depth", "edge")
VALID_IMAGE_REFS = ("auto", "none", "source", "depth", "edge")
VIDEO_REF_ZH = {
    "none": ("원본 미전달", "no source video"),
    "source": ("원본(자막 제거)", "source video (subtitles erased)"),
    "depth": ("원본의 깊이 영상", "depth video of the source"),
    "edge": ("원본의 윤곽선 영상", "edge video of the source"),
}


def strategy_name(s: str) -> str:
    zh, en = STRATEGY_ZH.get(s, (s, s))
    return T(zh, en)


def video_ref_name(vref: str) -> str:
    zh, en = VIDEO_REF_ZH.get(vref, (vref, vref))
    return T(zh, en)


# ---------------------------------------------------------------- intent
def clean_intent(d) -> dict:
    """The intent as the planner reads it; anything malformed is dropped, not guessed."""
    d = d if isinstance(d, dict) else {}
    raw_mode = str(d.get("mode") or "").strip().lower()
    raw_gen = str(d.get("generate") or "").strip().lower()
    if raw_mode in VALID_MODES:
        mode = raw_mode
    elif raw_gen == "all":
        mode = "ai"
    elif raw_gen == "none":
        mode = "shoot"
    else:
        mode = "match"
    gen_val = "all" if mode == "ai" else ("none" if mode == "shoot" else "ai")
    out: dict = {"mode": mode, "generate": gen_val, "swaps": []}
    if isinstance(d.get("model"), str) and d["model"].strip():
        out["model"] = d["model"].strip()
    st = str(d.get("strategy") or "").strip().lower()
    if st in VALID_STRATEGIES:
        out["strategy"] = st
    vref = str(d.get("video_ref") or "").strip().lower()
    if vref in VALID_VIDEO_REFS and vref != "auto":
        out["video_ref"] = vref
    iref = str(d.get("image_ref") or "").strip().lower()
    if iref in VALID_IMAGE_REFS and iref != "auto":
        out["image_ref"] = iref
    if isinstance(d.get("max_images"), (int, float)) and int(d["max_images"]) > 0:
        out["max_images"] = int(d["max_images"])
    if isinstance(d.get("max_ref_video_s"), (int, float)) and float(d["max_ref_video_s"]) > 0:
        out["max_ref_video_s"] = float(d["max_ref_video_s"])
    for s in d.get("swaps") or []:
        if not isinstance(s, dict) or not (s.get("to") or s.get("image")):
            continue
        img = s.get("image")
        img = str(Path(img).expanduser().resolve()) if isinstance(img, str) and img.strip() else None
        out["swaps"].append({"from": str(s.get("from") or "").strip(), "to": str(s.get("to") or "").strip(), "image": img})
    if d.get("notes"):
        out["notes"] = str(d["notes"]).strip()
    if d.get("native_dialogue"):
        out["native_dialogue"] = True
    return out


def load_intent(out: Path) -> dict:
    p = Path(out) / INTENT_FILE
    if not p.is_file():
        return clean_intent({})
    try:
        return clean_intent(yaml.safe_load(p.read_text(encoding="utf-8")))
    except yaml.YAMLError as exc:
        return {**clean_intent({}), "error": str(exc)[:200]}


def save_intent(out: Path, intent: dict) -> Path:
    p = Path(out) / INTENT_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    keep_keys = ("model", "mode", "generate", "strategy", "video_ref", "image_ref", "max_images", "max_ref_video_s",
                 "swaps", "notes", "native_dialogue")
    keep = {k: v for k, v in intent.items() if k in keep_keys and v not in (None, "", [])}
    p.write_text(yaml.safe_dump(keep, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def load_prompts(out: Path) -> dict[str, str]:
    """remake/prompts.json: {"G1": "<final prompt>"}, written for the chosen model's own format."""
    p = Path(out) / PROMPTS_FILE
    try:
        got = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in got.items() if isinstance(v, str) and v.strip()} if isinstance(got, dict) else {}


def save_prompts(out: Path, prompts: dict[str, str]) -> Path:
    p = Path(out) / PROMPTS_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v.strip() for k, v in prompts.items() if isinstance(k, str) and isinstance(v, str) and v.strip()}
    p.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------- what the model takes
def spec_of(model: dict | None, intent: dict | None = None) -> dict:
    m = model or {}
    it = intent or {}
    lim, prim = m.get("limits") or {}, set(m.get("primitives") or [])
    d, refs = lim.get("duration_s") or {}, lim.get("refs") or {}
    rv = (lim.get("ref_video_s") or {}).get("max")
    multi_ref = "video.multi_reference" in prim
    plan = m.get("planning") or {}
    max_img_ov = int(it["max_images"]) if it.get("max_images") else None
    max_rv_ov = float(it["max_ref_video_s"]) if it.get("max_ref_video_s") else None
    base_images = int(refs.get("image") or (UNKNOWN_IMAGES if multi_ref else 0))
    return {"max": float(d.get("max") or 10), "min": float(d.get("min") or 0),
            "steps": [float(x) for x in d.get("steps") or []], "steps_with_refs": [float(x) for x in lim.get("duration_with_refs_s") or []],
            "multi_shot": "video.multi_shot" in prim, "shots": int(lim.get("shots_per_generation") or 0) or None,
            "ref_video": "video.reference_video" in prim, "ref_videos": int(refs.get("video") or 1),
            "control_video": "video.control_video" in prim,
            "edit_v2v": "video.edit_v2v" in prim,
            "pinned_keyframes": "video.keyframes" in prim,
            "ref_total": max_rv_ov if max_rv_ov else (float(rv) if rv else REF_CLIP_S * max(1, int(refs.get("video") or 1))),
            "multi_ref": multi_ref, "images": (max_img_ov if max_img_ov is not None and multi_ref else base_images),
            "images_stated": bool(refs.get("image") or (max_img_ov and multi_ref)),
            "prefer": plan.get("strategy"), "plan_images": None if max_img_ov is not None else plan.get("images"),
            "no_real_faces": bool(plan.get("no_real_faces")),
            "no_audio_with_ref_video": bool(plan.get("no_audio_with_ref_video")),
            "max_hardcut_s": float(plan["max_hardcut_s"]) if plan.get("max_hardcut_s") else None,
            "api_params": dict(plan["api_params"]) if isinstance(plan.get("api_params"), dict) else {},
            "first": "video.i2v_first_frame" in prim, "last": "video.i2v_first_last" in prim,
            "ref_audio": "video.reference_audio" in prim,
            "exclusive": bool(lim.get("exclusive_inputs")), "native_audio": bool((m.get("audio") or {}).get("native"))}


def effective_native_audio(spec: dict, strategy: str) -> bool:
    """Whether the chosen strategy can actually generate native sound on this model."""
    return bool(spec.get("native_audio")) and not (strategy in ("remix", "edit") and spec.get("no_audio_with_ref_video"))


def call_seconds(spec: dict, secs: float, refs: bool = False) -> int:
    """The length one call asks for: the model's allowed lengths when it only takes some (Veo: 4 / 6 / 8 s, 8 s with
    reference images), else whole seconds within its range; the clip is trimmed to `secs` afterwards."""
    steps = (spec.get("steps_with_refs") if refs else None) or spec.get("steps") or []
    if steps:
        return int(next((x for x in sorted(steps) if x >= secs - 0.05), max(steps)))
    lo, hi = int(spec.get("min") or 1), int(spec.get("max") or 15)
    return int(min(hi, max(lo, -(-round(secs, 2) // 1))))


def planned_images(spec: dict) -> int:
    """Images a plan uses per call: the model's limit, or the narrower default its capability entry sets."""
    return min(spec["images"], spec.get("plan_images") or spec["images"])


def is_discontinuous_montage(b: dict | None, gen_shot_ids: list[int], new_scene: set[int], own: list[dict]) -> bool:
    """Routing rule S01 guard: whether generated shots form an anthology/montage of disjoint one-off characters where
    packing into an unpinned `video.multi_reference` pool causes cross-shot identity bleed and unpinned poses."""
    if not b or len(gen_shot_ids) < 3 or own:
        return False
    chars = entities.cast(b).get("characters") or []
    if not chars:
        return False
    gen_set = set(gen_shot_ids)
    shot_chars: dict[int, set[str]] = {}
    has_recurring = False
    for k, ch in enumerate(chars):
        s_in = [int(i) for i in (ch.get("shots") or []) if int(i) in gen_set]
        if len(s_in) >= 2:
            has_recurring = True
        cid = str(ch.get("id") or ch.get("name") or f"C{k}")
        for i in s_in:
            shot_chars.setdefault(i, set()).add(cid)
    if has_recurring or len(shot_chars) < 3:
        return False
    pairs = [(a, c) for a, c in zip(gen_shot_ids, gen_shot_ids[1:]) if a in shot_chars and c in shot_chars]
    if len(pairs) < 2:
        return False
    disjoint = sum(1 for a, c in pairs if not (shot_chars[a] & shot_chars[c]))
    scene_jumps = sum(1 for _, c in zip(gen_shot_ids, gen_shot_ids[1:]) if c in new_scene)
    return disjoint >= 0.75 * len(pairs) and (disjoint == len(pairs) or scene_jumps >= 0.5 * (len(gen_shot_ids) - 1))


def choose_strategy(spec: dict, n_own: int, override: str | None = None, video_ref: str | None = None,
                    discontinuous: bool = False) -> str:
    vref = (video_ref or "").strip().lower()
    if override == "edit" and vref not in ("none", "depth", "edge") and spec.get("edit_v2v"):
        return "edit"
    can_remix = spec["ref_video"] and spec["ref_total"] >= REMIX_MIN_REF_S
    if vref in ("depth", "edge") and spec.get("control_video"):
        return "remix"
    if vref == "source":
        if can_remix:
            return "remix"
        if spec.get("edit_v2v"):
            return "edit"
    if override == "text":
        return "text"
    if override == "frames" and spec["first"]:
        return "frames"
    if vref != "none" and override == "remix" and can_remix:
        return "remix"
    if override == "keyframes" and spec["multi_shot"] and (spec["multi_ref"] or spec.get("pinned_keyframes")) and planned_images(spec) >= n_own + 1:
        return "keyframes"
    pref = spec.get("prefer")
    if pref == "text":
        return "text"
    if pref == "frames" and spec["first"]:
        return "frames"
    if vref != "none" and can_remix and (spec["multi_shot"] or pref == "remix") and pref in (None, "remix"):
        return "remix"
    if spec["multi_shot"] and (spec["multi_ref"] or spec.get("pinned_keyframes")) and (pref in (None, "keyframes") or vref == "none") and planned_images(spec) >= n_own + 2:
        return "keyframes"
    if spec["multi_shot"] and not spec["multi_ref"] and n_own == 0:
        return "text"
    if spec["first"]:
        return "frames"
    return "text"


# ---------------------------------------------------------------- packing
def runs(shots: list[dict], labels: tuple, skip: set[int], joinable_inserts: bool) -> list[list[dict]]:
    """Stretches of consecutive shots to generate. Inserts made elsewhere (code, screen, stills, a clip reused from
    another unit) do not break a stretch when the strategy can carry them; anything else does."""
    out, cur = [], []
    for r in shots:
        lab = r["base"]["label"]
        if lab in labels and r["index"] not in skip:
            cur.append(r)
            continue
        if cur and joinable_inserts and (lab in INSERT_LABELS or r["index"] in skip):
            continue
        if cur:
            out.append(cur)
        cur = []
    if cur:
        out.append(cur)
    return out


def pack(run: list[dict], max_s: float, max_shots: int | None, new_scene: set[int], new_part: set[int] | None = None) -> list[list[dict]]:
    """Fewest calls within the per-call seconds and shots; where there is a choice, cut where a part of the story
    starts (a new caption card or narrative step) and at a scene change, and avoid calls shorter than SHORT_UNIT_S.
    A single shot longer than max_s stays one unit (made in parts)."""
    new_part = new_part or set()
    n = len(run)
    best = [0.0] + [float("inf")] * n
    prev = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            seg = run[i:j]
            dur = sum(r["duration"] for r in seg)
            if len(seg) > 1 and (dur > max_s + 1e-6 or (max_shots and len(seg) > max_shots)):
                break
            # a story part (caption card, narrative step) is the stronger seam; a colour-histogram scene change the weaker
            cost = (1.0 + (0.3 if i > 0 and run[i]["index"] not in new_part else 0.0) + (0.2 if i > 0 and run[i]["index"] not in new_scene else 0.0)
                    + (0.5 if dur < SHORT_UNIT_S else 0.0))
            if best[i] + cost < best[j]:
                best[j], prev[j] = best[i] + cost, i
    out, j = [], n
    while j > 0:
        out.append(run[prev[j]:j])
        j = prev[j]
    return out[::-1]


def _ranges(seg: list[dict]) -> list[list[float]]:
    out: list[list[float]] = []
    for r in seg:
        if out and abs(out[-1][1] - r["start"]) < 1e-3:
            out[-1][1] = r["end"]
        else:
            out.append([r["start"], r["end"]])
    return [[round(a, 3), round(z, 3)] for a, z in out]


def _clips(ranges: list[list[float]], each: float) -> list[list[list[float]]]:
    """Source ranges as reference clips of at most `each` seconds."""
    clips, cur, used = [], [], 0.0
    for a, z in ranges:
        while z - a > 1e-3:
            take = min(z - a, each - used)
            cur.append([round(a, 3), round(a + take, 3)])
            used += take
            a += take
            if used >= each - 1e-3:
                clips.append(cur)
                cur, used = [], 0.0
    if cur:
        clips.append(cur)
    return clips


# ---------------------------------------------------------------- one unit
_WORD_NUMS = ("ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN", "ELEVEN", "TWELVE")
_STATIC_ZH_RE = re.compile(r"^(?:(?:竖屏|横屏|方屏|세로 화면|가로 화면|정사각)(?:\s*\d+:\d+)?[，,；;\s]*)*(?:(?:大?远景|大?全景|中近景|中全景|中景|近景|大?特写|平视|略?[俯仰]拍|顶拍|익스트림 클로즈업|클로즈업|근경|중경|전경|원경|눈높이|약간 부감|부감|탑뷰|약간 앙각|앙각)[，,。；;\s]*)+")
_STATIC_EN_RE = re.compile(r"^(?:(?:vertical|horizontal|square)(?:\s*\d+:\d+)?[,;.\s]*)*(?:(?:extreme\s+|medium\s+)?(?:wide|full|medium|close-up)(?:\s+shot)?[,;.\s]*|(?:eye-level|slightly\s+(?:high|low)\s+angle|high\s+angle|low\s+angle|top-down)[,;.\s]*)+", re.I)
_LANG_MAP = {"zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean", "es": "Spanish", "fr": "French"}
_REAL_FACE_LABELS = ("live_action", "film_footage", "avatar")


def _shot_text(r: dict) -> str:
    """What happens in the shot, in the report's language when the reader wrote it in both."""
    p = shot_prompts(r)
    if lang() == "en" and p.get("video_prompt_en"):
        return p["video_prompt_en"]
    return p.get("video_prompt") or shot_description(r)


def _motion_text(r: dict, en: bool = False) -> str:
    """Motion-only text for first/last-frame image-to-video: prefers an explicit motion_prompt, else strips static
    framing prefixes from the video prompt so the text does not repeat what the input frame already shows."""
    p = shot_prompts(r)
    if en:
        if p.get("motion_prompt_en"):
            return p["motion_prompt_en"]
        base = p.get("video_prompt_en") or ""
        return _STATIC_EN_RE.sub("", base).strip() or base
    if lang() == "en" and p.get("motion_prompt_en"):
        return p["motion_prompt_en"]
    if p.get("motion_prompt"):
        return p["motion_prompt"]
    base = _shot_text(r)
    return (_STATIC_EN_RE if lang() == "en" else _STATIC_ZH_RE).sub("", base).strip() or base


def _line_lang(text: str, default_code: str = "") -> str:
    if re.search(r"[\u3040-\u30ff]", text):
        return "Japanese"
    if re.search(r"[\uac00-\ud7af]", text):
        return "Korean"
    if re.search(r"[\u3400-\u9fff]", text):
        return "Chinese"
    return _LANG_MAP.get(default_code.lower(), "English")


def _shot_audio(b: dict | None, r: dict, want_dialogue: bool, want_sfx: bool) -> tuple[list[dict], list[str]]:
    """Spoken lines and diegetic SFX falling inside shot `r`."""
    if not b:
        return [], []
    dlg: list[dict] = []
    if want_dialogue:
        narr_lang = str(((b.get("whole_video_vlm") or {}).get("narration") or {}).get("language") or "")
        for idx, ln in enumerate(entities.script(b), 1):
            a, z = ln.get("start"), ln.get("end")
            if isinstance(a, (int, float)) and isinstance(z, (int, float)) and r["start"] <= (a + z) / 2 < r["end"]:
                txt = str(ln.get("text") or "").strip()
                if not txt:
                    continue
                spk = str(ln.get("voice") or ln.get("speaker") or f"S{idx}").strip()
                dlg.append({"speaker": spk, "text": txt, "lang": _line_lang(txt, narr_lang),
                            **({"delivery": ln["delivery"]} if ln.get("delivery") else {})})
    sfx: list[str] = []
    if want_sfx:
        for e in (b.get("audio_plan") or {}).get("sfx_merged") or []:
            t = e.get("t")
            if not (isinstance(t, (int, float)) and r["start"] <= t < r["end"]):
                continue
            if e.get("confidence") == "low" or e.get("sync_with") == "text_pop" or e.get("on"):
                continue
            # unverified stem-separator transients (drum hits / clicks on a music bed) must not pollute video prompts
            if e.get("source") == "effects_stem" and not e.get("description"):
                continue
            desc = str(e.get("description") or e.get("type") or "").strip()
            if desc and desc not in sfx:
                sfx.append(desc)
    return dlg, sfx


def _has_real_face(r: dict, person_shots: set[int]) -> bool:
    """Whether a shot likely shows a real / identifiable face (not a tabletop, product or scenery shot)."""
    lab = (r.get("base") or {}).get("label")
    if lab == "avatar":
        return True
    faces = r.get("faces")
    if isinstance(faces, (int, float)) and faces >= 0.15:
        return True
    if lab in ("live_action", "film_footage"):
        if r["index"] in person_shots or performance.of(r):
            return True
        if faces is None:  # breakdown without face detection: be conservative on live/film shots
            return True
    return False


def _brief(seg: list[dict], keyframe_tag: dict[int, str], b: dict | None = None,
           want_dialogue: bool = False, want_sfx: bool = False) -> list[dict]:
    person_shots = {s for c in (entities.cast(b).get("characters") or []) if c.get("kind") == "person" for s in (c.get("shots") or [])} if b else set()
    out, acc = [], 0.0
    for r in seg:
        act = performance.of(r)
        mv_loc, mv_en = camera_move_words(r)
        dlg, sfx = _shot_audio(b, r, want_dialogue, want_sfx)
        has_face = _has_real_face(r, person_shots)
        out.append({"shot": r["index"], "time": [round(r["start"], 3), round(r["end"], 3)], "at": round(acc, 3),
                    "duration": round(r["duration"], 3), "label": r["base"]["label"],
                    "source": shot_description(r),
                    "action": with_acting(_shot_text(r), act, en=lang() == "en"),
                    "motion": with_acting(_motion_text(r, en=lang() == "en"), act, en=lang() == "en"),
                    "framing": framing_words(r)[0], "camera_move": mv_loc,
                    "action_en": with_acting(shot_prompts(r).get("video_prompt_en") or "", act, en=True),
                    "motion_en": with_acting(_motion_text(r, en=True), act, en=True),
                    "framing_en": framing_words(r)[1], "camera_move_en": mv_en,
                    "bracket": hailuo_bracket(r), "real_face": has_face,
                    "composition": keyframe_tag.get(r["index"]),
                    **({"dialogue": dlg} if dlg else {}),
                    **({"sfx": sfx} if sfx else {}),
                    **({"acting": performance.summary(act)} if act else {})})
        acc += r["duration"]
    return out


REF_TAG = re.compile(r"@(图片|视频)(\d+)")


def _swap_line(sw: dict) -> str:
    # the words describe what the shot shows, not an edit: Seedance-style models read 바꿔 / 교체 / 변경 as an edit task
    f = sw.get("from") or T("주체", "subject")
    t = sw.get("to") or sw.get("tag") or T("사용자가 지정한 주체", "the user's subject")
    return (T("원본의 {f} 자리, 이번에는 {t}", "where the source has {f}, this video has {t}", f=f, t=t)
            + (T("(참조 {k})", " (see {k})", k=sw["tag"]) if sw.get("tag") else ""))


def _format_audio_bits(x: dict, fmt: dict, en: bool) -> str:
    """Format a shot's spoken lines and SFX in the chosen model's own syntax."""
    bits = []
    sfx_tpl = fmt.get("sfx_fmt")
    for s in x.get("sfx") or []:
        if en and not s.isascii():
            continue
        bits.append(sfx_tpl.format(speaker="", lang="English", text=s, emotion="") if sfx_tpl else T("효과음: {s}", "SFX: {s}", s=s))
    dlg_tpl = fmt.get("dialogue_fmt")
    for idx, d in enumerate(x.get("dialogue") or [], 1):
        spk = d.get("speaker") or f"S{idx}"
        if en and not spk.isascii():
            spk = f"S{idx}"
        elif dlg_tpl and "({speaker})" in dlg_tpl and not re.fullmatch(r"S\d+", spk):
            spk = f"S{idx}"  # MiniMax H3 expects speaker codes (S1), (S2)
        txt = d["text"].replace('"', "'")
        if dlg_tpl:
            bits.append(dlg_tpl.format(speaker=spk, lang=d.get("lang", "Chinese"), text=txt, emotion=""))
        else:
            bits.append(T('{p}："{t}"', '{p}: "{t}"', p=spk, t=txt))
    return (". " if en else "。") + (". ".join(b.rstrip(".") for b in bits) if en else "；".join(bits)) if bits else ""


def _tail_lines(raw_tail: list[str] | None, brief: list[dict], ambience: str = "") -> list[str]:
    """Populate soundscape tail fields (such as MiniMax H3's overall_soundscape:) with measured SFX / ambience when available."""
    if not raw_tail:
        return []
    sfx_en = list(dict.fromkeys(s for x in brief for s in (x.get("sfx") or []) if s.isascii()))
    amb_en = ambience.strip() if ambience and ambience.isascii() else ""
    out = []
    for line in raw_tail:
        if line.startswith("overall_soundscape:") and (sfx_en or amb_en):
            parts = [amb_en.rstrip(".")] if amb_en else []
            if sfx_en:
                parts.append("Distinct action sounds: " + ", ".join(sfx_en[:5]))
            out.append("overall_soundscape: " + ". ".join(parts) + ".")
        else:
            out.append(line)
    return out


def _draft(strategy: str, refs: list[dict], brief: list[dict], swaps: list[dict], style, fmt: dict | None = None,
           ambience: str = "", lint_rules: dict | None = None, video_ref: str = "source") -> str:
    """A prompt from the brief: what to keep, what changes, shot by shot. `fmt` (the model's `draft` block in
    prompting.yaml) sets the prompt language, the shot lines, how images / videos are named, camera brackets, dialogue
    syntax and the fixed fields, so the draft is already in the model's own shape."""
    raw = dict(fmt or {})
    lrules = lint_rules or {}
    if not raw.get("tail") and "overall_soundscape:" in (lrules.get("require") or []):
        raw.setdefault("negatives_line", False)
        raw["tail"] = ["overall_soundscape: Only the natural sounds of the actions on screen.", "non_diegetic_music: N/A"]
    dl = raw.get("lang") or (lrules.get("language") if lrules.get("language") in ("zh", "en") else None) or lang()
    with using(dl):
        # any field may be split by language ({zh: …, en: …}); a field missing for this language falls back to the generic shape
        fmt = {k: (v.get(lang()) if isinstance(v, dict) else v) for k, v in raw.items()}
        en = lang() == "en"
        vids = T("、", ", ").join(dict.fromkeys(r["tag"] for r in refs if r["tag"].startswith("@视频")))
        head = []
        if strategy == "edit":
            head.append(T("{v}은(는) 기준 원본: 모든 컷 시점, 3D 카메라 위치와 이동 궤적, 주체 방향, 자세 변화 리듬, 배경 공간 구도를 엄격히 고정하고 분할 샷을 다시 연출하지 않음; 아래의 추가 설정 변경만 반영",
                          "{v} is the base video: strictly lock every shot-cut timestamp, 3D camera trajectory, subject orientation, body pose progression and spatial layout without re-staging actions; apply only the delta changes below", v=vids or "@视频1"))
        elif strategy == "remix":
            if video_ref == "depth":
                head.append(T("{v}은(는) 이 구간의 그레이스케일 깊이 제어 영상: 컷 지점, 푸시/풀 카메라 궤적, 전경 가림, 3차원 공간 깊이를 엄격히 맞추되 흑백 그레이스케일로 렌더링하지 않음; 인물 외형, 재질, 색, 빛과 그림자는 참조 이미지와 아래 설명대로 풀컬러 렌더링",
                              "{v} is a grayscale depth control video: strictly follow its shot cuts, camera movement, foreground occlusion and 3D spatial depth while rendering full rich color, lighting and textures from the reference images and descriptions below (never output grayscale)", v=vids))
            elif video_ref == "edge":
                head.append(T("{v}은(는) 이 구간의 구조 엣지 제어 영상: 컷 지점, 윤곽 구도 비율, 카메라 움직임, 동작 리듬을 엄격히 맞추되 와이어프레임이나 흑백 선으로 렌더링하지 않음; 색, 재질, 빛과 그림자는 참조 이미지와 아래 설명대로 풀컬러 렌더링",
                              "{v} is a structural edge control video: strictly follow its shot cuts, silhouette framing, camera movement and motion rhythm while rendering full rich color, lighting and textures from the reference images and descriptions below (never output wireframe or line-art)", v=vids))
            else:
                head.append(T("{v}은(는) 원본: 원본의 샷 분할대로 생성하며 샷 수, 샷별 길이, 샷 크기, 카메라 위치, 카메라 움직임, 동작, 편집 리듬을 모두 일치시키고 화면 내용은 아래대로 작성",
                              "{v} is the source: follow its shots (count, length, size, camera, movement, action and cutting rhythm); the picture is as written below", v=vids))
        elif strategy == "keyframes":
            head.append(T("아래 샷 순서대로 한 번에 생성하고 샷 사이는 하드 컷; 각 샷의 구도, 샷 크기, 카메라 위치는 대응하는 원본 화면 이미지를 참조",
                          "Generate the shots below in order in one go, hard cuts between them; each shot takes composition, size and camera from its source frame image"))
        head += [_swap_line(sw) for sw in swaps]
        # in first/last-frame or motion-locked edit mode, repeating static scene descriptions weakens motion/pose locking
        if strategy not in ("frames", "edit"):
            st = style.get(lang(), "") if isinstance(style, dict) else style
            if st:
                head.append(st)
        if fmt.get("negatives_line", True):
            head.append(T("화면에 자막, 글자, 워터마크를 넣지 않음", "No subtitles, captions or watermarks in the picture"))
        lines = []
        if strategy == "edit" and not any(x.get("dialogue") or x.get("sfx") or x.get("composition") for x in brief):
            lines.append(T("그 외 모든 화면 내용은 완전히 그대로 유지(모든 컷 시점, 카메라 움직임, 인물 방향과 자세, 동작 폭, 의상과 소품, 장면과 빛 모두 원본대로)",
                           "Keep everything else the same (preserve every cut timestamp, camera movement, subject orientation, pose motion, outfit, props, scene and lighting unchanged)"))
        else:
            for i, x in enumerate(brief, 1):
                if strategy == "edit":
                    text = T("{v}의 해당 구간 카메라 위치와 움직임, 주체 방향, 동작 자세, 빛과 구도를 모두 그대로 사용하고 위 설정만 일관되게 유지",
                             "Preserve the exact camera trajectory, subject orientation, pose motion and lighting layout of the matching segment in {v}, applying only the specified delta",
                             v=vids or "@视频1")
                    if x.get("composition"):
                        text += T("(외형 참조 {k})", " (appearance reference: {k})", k=x["composition"])
                elif strategy == "frames":
                    text = (x.get("motion_en") if en and x.get("motion_en") else x.get("motion") or x.get("action")) \
                        or T("(샷 설명 없음: 먼저 이미지 검토로 보완)", "(no description: write one in the image review)")
                    mv = x.get("camera_move_en") if en else x.get("camera_move")
                    if fmt.get("camera_brackets") and x.get("bracket") and "[" not in text:
                        text = f"{x['bracket']} {text}"
                    elif mv and mv.lower() not in text.lower():
                        text = mv + T("，", ", ") + text
                else:
                    text = (x.get("action_en") if en and x.get("action_en") else x["action"]) \
                        or T("(샷 설명 없음: 먼저 이미지 검토로 보완)", "(no description: write one in the image review)")
                    framing = x.get("framing_en") if en else x.get("framing")
                    if strategy == "keyframes" and not x.get("composition") and framing:
                        text = framing + T("。", ". ") + text
                    if x.get("composition"):
                        text += T("(구도 참조 {k})", " (composition: {k})", k=x["composition"])
                    if fmt.get("camera_brackets") and x.get("bracket") and "[" not in text:
                        text = f"{x['bracket']} {text}"
                audio_tail = _format_audio_bits(x, fmt, en)
                if audio_tail:
                    text = text.rstrip("。.；;") + audio_tail
                a, z = x["at"], x["at"] + x["duration"]
                i_word = _WORD_NUMS[i - 1] if i <= len(_WORD_NUMS) else str(i)
                keys = {"i": i, "I_WORD": i_word, "text": text, "a": _mmss(a), "z": _mmss(z), "at": _mmss(a, ms=True),
                        "s0": int(round(a)), "s1": max(int(round(z)), int(round(a)) + 1), "d": max(1, int(round(x["duration"])))}
                shot_tpl = fmt.get("remix_shot") if strategy in ("remix", "edit") and fmt.get("remix_shot") else fmt.get("shot")
                if shot_tpl:
                    if len(brief) == 1 and strategy in ("frames", "edit") and not fmt.get("first_shot"):
                        lines.append(text)
                    else:
                        lines.append((fmt.get("first_shot") if i == 1 and fmt.get("first_shot") else shot_tpl).format(**keys))
                elif len(brief) == 1:
                    lines.append(text)
                elif strategy in ("remix", "edit"):
                    lines.append(T("샷{i}: {t}", "Shot {i}: {t}", i=i, t=text))
                else:
                    lines.append(T("샷{i}({a:.1f}초부터): {t}", "Shot {i} (from {a:.1f}s): {t}", i=i, a=a, t=text))
        sep = T("。", ". ")
        join_str = fmt.get("join") if isinstance(fmt.get("join"), str) else "\n"
        body_lines = join_str.join(ln.rstrip(".") + "." if join_str == " " and not ln.rstrip().endswith((".", "!", "?", '"')) else ln for ln in lines)
        prefix = (sep.join(h.rstrip("。.") for h in head) + sep.rstrip() + (" " if join_str == " " else "\n")) if head else ""
        out = (fmt.get("head") or "") + prefix + body_lines
        tail = _tail_lines(fmt.get("tail"), brief, ambience=ambience)
        if tail:
            out += "\n" + "\n".join(tail)
    tags = {"图片": fmt.get("image_tag"), "视频": fmt.get("video_tag")}
    return REF_TAG.sub(lambda m: tags[m.group(1)].format(n=m.group(2), n0=max(0, int(m.group(2)) - 1)) if tags[m.group(1)] else m.group(0), out)


def _mmss(t: float, ms: bool = False) -> str:
    return f"{int(t // 60):02d}:{t % 60:06.3f}" if ms else f"{int(t // 60):02d}:{int(round(t)) % 60:02d}"


def _inputs(strategy: str, refs: list[dict], seg: list[dict], spec: dict, b: dict | None = None) -> list[dict]:
    own = [r for r in refs if r.get("user")]
    kf = [r for r in refs if r.get("keyframe")]
    vids = [r for r in refs if r["tag"].startswith("@视频")]
    out = [{"kind": "text", "need": "yes", "source": T("아래 프롬프트 참조", "see the prompt below"),
            "why": T("이 모델의 작성법으로 최종본 작성(remake/prompts.json)", "final version in this model's format (remake/prompts.json)")}]
    if vids:
        out.append({"kind": "ref_video", "need": "yes", "source": semi().join(f"`{r['tag']}` " + r["what"] for r in vids),
                    "why": T("모델이 이를 따라 같은 장면 전환, 카메라 움직임, 동작을 내며 이 구간의 샷을 한 번에 생성", "the model copies its cuts, camera and action and makes the stretch in one go")})
    if own:
        out.append({"kind": "ref_image", "need": "yes", "source": semi().join(f"`{r['tag']}` " + r["what"] for r in own),
                    "why": T("바꿔 넣는 사람, 동물, 상품. 샷 간 일관성 유지", "what is swapped in, the same in every shot")})
    if kf:
        out.append({"kind": "ref_image", "need": "yes", "source": T("원본 샷 {s}의 화면(자막 제거)", "source frames of shots {s} (subtitles erased)",
                                                                     s=join(f"#{r['keyframe']}" for r in kf)),
                    "why": T("샷마다 원본 한 프레임으로 구도와 카메라 위치 고정", "one source frame per shot fixes composition and camera")})
    if strategy == "frames":
        r = seg[0]
        out.append({"kind": "first_frame", "need": "yes", "source": T("원본 `{f}`(자막 제거; 인물·물건을 바꿀 때는 먼저 이를 따라 다시 그림)", "source `{f}` (subtitles erased; redraw it first when people or products change)",
                                                                       f=r["assets"]["first_frame"]),
                    "why": T("구도, 샷 크기, 주체 위치 고정", "locks composition, size and subject position")})
        rf = r.get("features") or {}
        moves = (rf.get("camera") not in (None, "static", "unknown")
                 or rf.get("camera_traj") not in (None, "static")
                 or rf.get("motion_regime") == "articulated_action")
        if spec["last"] and (moves or r["duration"] >= 3):
            out.append({"kind": "last_frame", "need": "opt", "source": T("원본 `{f}`, 처리 방식은 첫 프레임과 동일", "source `{f}`, treated like the first frame", f=r["assets"]["last_frame"]),
                        "why": T("카메라 움직임이나 동작이 있으면 끝점을 제공해 동작과 마무리가 원본에 가까워짐", "with a move, pinning the end keeps action and final framing close to the source")})
    if b and spec.get("ref_audio") and (strategy != "frames" or not spec.get("exclusive")) and ((b.get("stems") or {}).get("ok")):
        vtype = (((b.get("sound_sources") or {}).get("format_context") or {}).get("video_type") or "")
        audio = b.get("audio") or {}
        if vtype == "music_mv" or any(r["base"]["label"] == "avatar" for r in seg):
            out.append({"kind": "ref_audio", "need": "opt", "source": T("보컬 원음 `stems/vocals.wav`(노래·대사를 바꾸면 새 원음 전달)", "vocal stem `stems/vocals.wav` (or your new vocal track)"),
                        "why": T("노래/말하기 입 모양과 리듬을 구동", "drives singing / lip-sync timing")})
        elif audio.get("beat_synced_edit") and (audio.get("music") or {}).get("present"):
            out.append({"kind": "ref_audio", "need": "opt", "source": T("배경음 트랙 `stems/music.wav`(또는 교체한 같은 BPM의 배경음)", "music stem `stems/music.wav` (or your replacement track at the same BPM)"),
                        "why": T("동작과 컷이 박자에 맞도록 보조", "helps align motion and cuts to the beat")})
    return out


def build_unit(seg: list[dict], k: int, strategy: str, spec: dict, own: list[dict], swaps: list[dict], style,
               model: dict | None, fmt: dict | None = None, b: dict | None = None, lint_rules: dict | None = None,
               video_ref: str = "source") -> dict:
    t0, t1 = seg[0]["start"], seg[-1]["end"]
    dur = round(sum(r["duration"] for r in seg), 3)
    ranges = _ranges(seg)
    votes: dict[str, float] = {}
    for r in seg:
        votes[r["base"]["label"]] = votes.get(r["base"]["label"], 0.0) + r["duration"]
    label = max(votes.items(), key=lambda kv: kv[1])[0]
    parts = int(-(-dur // spec["max"])) if len(seg) == 1 and dur > spec["max"] + 1e-6 else 1
    can_ref_img = (spec.get("multi_ref") or int(spec.get("images") or 0) > 0) and (strategy != "frames" or not spec["exclusive"])
    refs = [dict(r) for r in own] if can_ref_img else []
    kept_tags = {r["tag"] for r in refs}
    unit_swaps = [sw if sw.get("tag") in kept_tags else {**sw, "tag": None} for sw in swaps]
    keyframe_tag: dict[int, str] = {}
    eff_vref = "source" if strategy == "edit" else (video_ref if strategy == "remix" else "none")
    if strategy in ("remix", "edit"):
        each = min(REF_CLIP_S, spec["ref_total"])
        v_desc_tpl = {
            "depth": (T("원본 {s}의 그레이스케일 깊이 제어 영상(공간 깊이, 카메라 움직임, 컷 리듬만 참조)", "grayscale depth video of {s} (3D spatial depth, camera and cuts only)"), "depth"),
            "edge": (T("원본 {s}의 구조 엣지 제어 영상(윤곽 구도, 카메라 움직임, 컷 리듬만 참조)", "structural edge video of {s} (silhouette framing, camera and cuts only)"), "edge"),
            "source": (T("원본 {s}(자막과 스티커 제거)", "source {s} (subtitles and stickers erased)"), "source"),
        }
        for part in range(parts):
            a0 = t0 + dur * part / parts
            pr = [[a0, a0 + dur / parts]] if parts > 1 else ranges
            for c, rr in enumerate(_clips(pr, each), 1):
                span_s = join(f"{a:.1f}–{z:.1f}s" for a, z in rr)
                desc_txt, vkind = v_desc_tpl.get(eff_vref, v_desc_tpl["source"])
                refs.append({"tag": f"@视频{c}", "part": part + 1, "ranges": rr, "video_kind": vkind,
                             "what": (T("{k}번째:", "call {k}: ", k=part + 1) if parts > 1 else "") + desc_txt.format(s=span_s)})
        # For appearance-free control videos (depth / edge) or edit_v2v without global swap image, attach per-shot appearance keyframes if available
        if eff_vref in ("depth", "edge") and can_ref_img and not own:
            room = max(0, planned_images(spec) - sum(1 for x in refs if x["tag"].startswith("@图片")))
            framed = {r["index"] for r in sorted(seg, key=lambda r: -r["duration"])[:room]}
            for r in seg:
                if r["index"] not in framed:
                    continue
                tag = f"@图片{sum(1 for x in refs if x['tag'].startswith('@图片')) + 1}"
                keyframe_tag[r["index"]] = tag
                refs.append({"tag": tag, "keyframe": r["index"], "t": round(r["start"] + min(0.3, r["duration"] / 2), 3),
                             "what": T("샷 #{i}의 첫 프레임 외형 참조 이미지(remake/redrawn/shot{i:03d}.png 우선 사용)", "appearance keyframe for shot #{i} (uses remake/redrawn/shot{i:03d}.png when present)", i=r["index"])})
    elif strategy == "keyframes":
        # image slots left after the user's own: when they run short, the longest shots keep their source frame and the
        # rest get their framing in words (a call kept whole beats a frame for every shot when subjects have no image)
        room = max(0, planned_images(spec) - len(refs))
        framed = {r["index"] for r in sorted(seg, key=lambda r: -r["duration"])[:room]}
        for r in seg:
            if r["index"] not in framed:
                continue
            tag = f"@图片{sum(1 for x in refs if x['tag'].startswith('@图片')) + 1}"
            keyframe_tag[r["index"]] = tag
            refs.append({"tag": tag, "keyframe": r["index"], "t": round(r["start"] + min(0.3, r["duration"] / 2), 3),
                         "what": T("원본 샷 #{i}의 화면(자막 제거): 구도, 샷 크기, 카메라 위치만 참조", "source shot #{i} (subtitles erased): composition, size and camera only", i=r["index"])})
    can_audio = effective_native_audio(spec, strategy)
    vsrc = (((b or {}).get("sound_sources") or {}).get("voice") or {}).get("source")
    want_dlg = can_audio and (vsrc == "ai_video_native" or bool(((b or {}).get("intent") or {}).get("native_dialogue")))
    ambience = str(((b or {}).get("whole_video_vlm") or {}).get("ambience") or "")
    brief = _brief(seg, keyframe_tag, b=b, want_dialogue=want_dlg, want_sfx=can_audio)
    call_s = call_seconds(spec, dur / parts, refs=bool(refs))
    unit = {"id": f"G{k}", "kind": "generate", "strategy": strategy, "video_ref": eff_vref, "label": label, "label_zh": LABEL_ZH[label],
            "shots": [r["index"] for r in seg], "start": round(t0, 3), "end": round(t1, 3), "duration": dur, "ranges": ranges,
            "mode": "multi_shot" if len(seg) > 1 else ("split" if parts > 1 else "single"), "calls": parts,
            "generate_s": round(dur / parts, 3), "call_s": call_s, "model": (model or {}).get("id"), "model_name": model_name((model or {}).get("name")),
            "refs": refs, "brief": brief, "draft": _draft(strategy, refs, brief, unit_swaps, style, fmt, ambience=ambience, lint_rules=lint_rules, video_ref=eff_vref),
            "draft_format": bool(fmt),
            "inputs": _inputs(strategy, refs, seg, spec, b=b)}
    unframed = [x["shot"] for x in brief if strategy == "keyframes" and not x.get("composition")]
    missing = [x["shot"] for x in brief if not x["action"]]
    if missing:
        unit["prompt_missing"] = missing
    acting = [{"shot": r["index"], "line": performance.summary(a), "key": a["key"],
               "how": performance.ROUTE_ZH[performance.route_kind(a, r["base"]["label"])]} for r in seg for a in [performance.of(r)] if a]
    if acting:
        unit["acting"] = acting
    if unframed:
        unit["unframed"] = unframed
        unit["note"] = T("참조 이미지 수 부족: 샷 {s}에는 원본 화면을 배정하지 못해 구도를 프롬프트에 기재", "not enough image slots: shots {s} have no source frame, their framing is written in the prompt",
                         s=shot_ids(unframed))
    if len(ranges) > 1:
        unit["note"] = (unit.get("note", "") + semi() if unit.get("note") else "") + T("이 샷들은 완성본에서 삽입 화면으로 끊김: 이어서 생성하고 편집 때 삽입 화면을 다시 넣음",
                         "these shots are separated by inserts in the cut: generate them together and put the inserts back in the edit")
    return unit


# ---------------------------------------------------------------- the whole generation part
def part_starts(b: dict) -> set[int]:
    """Shots where a part of the video begins: a narrative step starts, or a caption card / title changes there."""
    from .narrative import beats

    out = {x["shots"][0] for x in beats(b) if x.get("shots")}
    cues = [c for c in (b.get("packaging") or {}).get("text_cues") or [] if c.get("kind") in ("subtitle", "title", "huazi", "label")]
    for r in b["shots"]:
        if any(abs(c["t0"] - r["start"]) <= 0.5 for c in cues):
            out.add(r["index"])
    return out


def _fallback_image_prompt(r: dict, style_str: str, aspect_ratio: str) -> str:
    """Reverse-engineered still-image prompt for a shot: explicit image_prompt first, else synthesized from framing + description + style."""
    p = shot_prompts(r)
    if lang() == "zh" and p.get("image_prompt"):
        return p["image_prompt"]
    orient = {"9:16": T("세로 화면 9:16", "Vertical 9:16"), "16:9": T("가로 화면 16:9", "Horizontal 16:9"),
              "1:1": T("정사각 1:1", "Square 1:1"), "3:4": T("세로 화면 3:4", "Vertical 3:4"),
              "4:3": T("가로 화면 4:3", "Horizontal 4:3")}.get(aspect_ratio, aspect_ratio)
    fr_loc, fr_en = framing_words(r)
    fr = fr_en if lang() == "en" else fr_loc
    desc = (p.get("video_prompt_en") if lang() == "en" else None) or shot_description(r) or _shot_text(r)
    bits = [x for x in (orient, fr, desc, style_str if lang() == "zh" else "") if x]
    sep = "。" if lang() == "zh" else ". "
    return sep.join(x.rstrip("。. ") for x in bits)


def build_image_tasks(b: dict, units: list[dict], intent: dict) -> list[dict]:
    """Plan upstream still-image generation (Text-to-Image vs Image-to-Image) with reverse-engineered prompts and reference files."""
    gen_ids = list(dict.fromkeys(s for u in units for s in u.get("shots") or []))
    if not gen_ids or all(u.get("strategy") == "text" for u in units):
        return []
    rec_by_idx = {r["index"]: r for r in b.get("shots") or []}
    cast = entities.cast(b)
    style_str = str(cast.get("style") or "").strip()
    ar = str((b.get("source") or {}).get("aspect_ratio") or "9:16")
    swaps = [s for s in (intent.get("swaps") or []) if s.get("from") or s.get("to") or s.get("image")]
    # recurring characters across >= 2 generated shots: first shot establishes anchor image, later shots use I2I reference
    recurring_anchor: dict[int, tuple[int, str]] = {}
    anchor_shots: set[int] = set()
    for ch in cast.get("characters") or []:
        c_shots = [i for i in (ch.get("shots") or []) if i in gen_ids]
        if len(c_shots) >= 2:
            anchor = c_shots[0]
            anchor_shots.add(anchor)
            cname = str(ch.get("name") or ch.get("id") or T("주인공", "character"))
            for s_idx in c_shots[1:]:
                recurring_anchor.setdefault(s_idx, (anchor, cname))
    tasks: list[dict] = []
    img_ref = str(intent.get("image_ref") or "auto").strip().lower()
    for idx in gen_ids:
        r = rec_by_idx.get(idx)
        if not r:
            continue
        u = next((u for u in units if idx in u["shots"]), {})
        first_ref = (r.get("assets") or {}).get("first_frame") or ""
        base_p = _fallback_image_prompt(r, style_str, ar)
        if swaps:
            method = "i2i"
            method_zh = T("이미지 → 이미지(원본 구도를 유지하고 주체 교체)", "image-to-image (keep composition, swap subject)")
            ctrl_ref = f"remake/refs/shot{idx:03d}_{img_ref}.jpg" if img_ref in ("depth", "edge") else first_ref
            refs_in = ([f"`{ctrl_ref}`" + (T("(구조 제어 이미지로 공간 구도 결정)", " (structural control frame for spatial layout)") if img_ref in ("depth", "edge")
                                           else T("(원본 첫 프레임으로 구도와 빛 결정)", " (source first frame for composition and lighting)"))] if ctrl_ref else [])
            refs_in += [f"`{Path(s['image']).name}`" + (T("（{w}）", " ({w})", w=s.get("to") or T("교체 주체", "replacement subject"))) for s in swaps if s.get("image")]
            swap_txt = semi().join(_swap_line(s) for s in swaps)
            prompt = (f"{swap_txt}。{base_p}" if lang() == "zh" else f"{swap_txt}. {base_p}").strip(" 。.")
        elif idx in recurring_anchor:
            anchor, cname = recurring_anchor[idx]
            method = "i2i"
            method_zh = T("이미지 → 이미지 / 다중 참조 이미지 생성(캐릭터 외형 고정)", "image-to-image / reference edit (lock character look)")
            refs_in = [T("샷 #{a}에서 생성한 첫 프레임 기준 이미지({n}의 외형과 의상 고정)", "anchor frame from shot #{a} (locks {n} look and outfit)", a=anchor, n=cname)]
            if img_ref in ("depth", "edge"):
                refs_in.append(f"`remake/refs/shot{idx:03d}_{img_ref}.jpg`" + T("(구조 제어 이미지로 이 샷의 샷 크기와 카메라 위치 결정)", " (structural frame for shot framing and pose)"))
            elif img_ref != "none" and first_ref:
                refs_in.append(f"`{first_ref}`" + T("(원본 첫 프레임: 이 샷의 샷 크기와 구도 대조)", " (source first frame: shot framing and pose reference)"))
            prefix = T("샷 #{a} 기준 이미지와 완전히 같은 인물 이목구비와 의상 유지:", "Keep the exact facial features and outfit from shot #{a}'s anchor image: ", a=anchor)
            prompt = (prefix + base_p).strip()
        elif img_ref == "none":
            method = "t2i"
            method_zh = (T("순수 텍스트 → 이미지(원본 프레임을 깔지 않음; 이후 샷의 캐릭터 기준 이미지 겸용)", "pure text-to-image (no source frame; serves as character anchor)")
                         if idx in anchor_shots else
                         T("순수 텍스트 → 이미지(원본 프레임을 깔지 않고 프롬프트만으로 독립 생성)", "pure text-to-image (independent generation without source frame)"))
            refs_in = []
            prompt = base_p
        elif img_ref == "source":
            method = "i2i"
            method_zh = T("이미지 → 이미지(자막을 지운 원본 첫 프레임을 깔아 렌더링 매체, 명암 대비, 심도 흐림, 카메라 위치를 고정하고 캐릭터와 주체는 완전히 새로 그림)",
                          "image-to-image (from cleaned source first frame: lock rendering medium, lighting contrast, DOF bokeh and camera angle, redraw new subject)")
            clean_ref = f"remake/refs/shot{idx:03d}_clean.jpg"
            refs_in = [f"`{clean_ref}`" + T("(자막을 제거한 원본 첫 프레임)", " (cleaned source first frame)")]
            prefix = T("참조 이미지의 렌더링 질감, 명암 대비, 심도 흐림, 카메라 부감/앙각을 엄격히 계승하고 인물과 주체는 완전히 새 디자인으로 교체:",
                       "Strictly inherit the reference image's rendering medium, lighting contrast, depth-of-field bokeh and camera angle while replacing the character and subject with a fresh design: ")
            prompt = (prefix + base_p).strip()
        elif img_ref in ("depth", "edge"):
            method = "i2i"
            kind_lbl = T("깊이 맵", "depth map") if img_ref == "depth" else T("소프트 엣지 맵", "soft-edge map")
            method_zh = T("구조 참조 이미지 생성(원본 첫 프레임 {k}을(를) 깔아 3차원 구도 비율을 고정하고 원본 픽셀과 글자는 완전히 제거)",
                          "structure-guided I2I (from source {k}: lock 3D spatial layout, strip source pixels and text)", k=kind_lbl)
            ctrl_ref = f"remake/refs/shot{idx:03d}_{img_ref}.jpg"
            refs_in = [f"`{ctrl_ref}`" + T("(이 샷의 첫 프레임 {k})", " (shot first-frame {k})", k=kind_lbl)]
            prefix = T("참조 {k}의 공간 전후 층, 주체 비율, 카메라 구도에 따라 풀컬러 고정밀 렌더링(흑백 그레이스케일이나 와이어프레임 출력 금지):",
                       "Follow the reference {k} for 3D spatial layering, subject scale and camera framing while rendering full rich color and textures (never output grayscale or wireframe): ", k=kind_lbl)
            prompt = (prefix + base_p).strip()
        else:
            method = "t2i"
            method_zh = (T("텍스트 → 이미지(이후 샷의 캐릭터 기준 이미지 겸용)", "text-to-image (also serves as character anchor image)")
                         if idx in anchor_shots else
                         T("텍스트 → 이미지(또는 원본 첫 프레임을 깔아 구도 참조 이미지 생성)", "text-to-image (or low-denoise I2I from source frame)"))
            refs_in = ([f"`{first_ref}`" + T("(원본 첫 프레임: 구도와 화풍 대조)", " (source first frame: composition and style reference)")] if first_ref else [])
            prompt = base_p
        tasks.append({"shot": idx, "role": "first_frame", "role_zh": T("첫 프레임 이미지", "first frame"),
                      "method": method, "method_zh": method_zh, "image_ref": img_ref, "refs": refs_in, "prompt": prompt,
                      "source_frame": first_ref, "t": round(r["start"] + min(0.25, r["duration"] / 3), 3),
                      "target": f"remake/redrawn/shot{idx:03d}.png"})
        if u.get("strategy") == "frames" and wants_last_frame(u):
            last_ref = (r.get("assets") or {}).get("last_frame") or ""
            l_refs = [T("이 샷에서 생성한 첫 프레임 이미지", "this shot's generated first frame")]
            if last_ref:
                l_refs.append(f"`{last_ref}`" + T("(원본 끝 프레임 마무리 대조)", " (source last-frame framing reference)"))
            tasks.append({"shot": idx, "role": "last_frame", "role_zh": T("끝 프레임 이미지", "last frame"),
                          "method": "i2i", "method_zh": T("이미지 → 이미지(첫 프레임에서 끝 프레임 상태 추정)", "image-to-image (derive end state from first frame)"),
                          "refs": l_refs,
                          "prompt": T("이 샷의 첫 프레임 이미지를 바탕으로 동작 종료 상태에 맞춰 마지막 화면을 미세 조정: {m}",
                                      "From this shot's first frame, adjust to the ending pose and framing: {m}",
                                      m=_motion_text(r, en=lang() == "en")),
                          "source_frame": last_ref, "target": f"remake/redrawn/{u['id']}_last.png"})
    return tasks


def plan_generation(b: dict, model: dict | None, intent: dict, new_scene: set[int], style, skip: set[int],
                    notes: dict | None = None, hardcut_max_s: float = 10.0) -> dict:
    """Generation units and the facts they were planned on. `skip`: shots made another way (motion drive, a clip
    reused from another unit)."""
    spec = spec_of(model, intent=intent)
    mode = intent.get("mode") or ("ai" if intent.get("generate") == "all" else ("shoot" if intent.get("generate") == "none" else "match"))
    req_vref = intent.get("video_ref")
    if mode == "shoot" or intent.get("generate") == "none":
        st_empty = choose_strategy(spec, 0, intent.get("strategy"), video_ref=req_vref)
        return {"strategy": st_empty, "video_ref": "none", "spec": spec, "labels": [], "units": [], "own_refs": [], "image_tasks": [],
                "rules": {"max_s": spec["max"], "max_shots": spec["shots"], "mode": "shoot", "generate": "none", "video_ref": "none"}}
    labels = ALL_GEN_LABELS if (mode == "ai" or intent.get("generate") == "all") else GEN_LABELS
    own = []
    swaps = []
    for s in intent.get("swaps") or []:
        tag = None
        if s.get("image"):
            tag = f"@图片{len(own) + 1}"
            own.append({"tag": tag, "user": True, "path": s["image"],
                        "what": (s["to"] or T("사용자가 준 참조 이미지", "the user's reference image")) + (T("(원본의 {f} 대체)", " (replaces the source's {f})", f=s["from"]) if s["from"] else "")})
        if s["from"] or s["to"]:
            swaps.append({"from": s["from"], "to": s["to"], "tag": tag})
    gen_shot_ids = [r["index"] for r in b["shots"] if r["base"]["label"] in labels and r["index"] not in skip]
    discont = is_discontinuous_montage(b, gen_shot_ids, new_scene, own)
    strategy = choose_strategy(spec, len(own), intent.get("strategy"), video_ref=req_vref, discontinuous=discont)
    eff_vref = "none"
    if strategy == "edit":
        eff_vref = "source"
    elif strategy == "remix":
        eff_vref = req_vref if req_vref in ("depth", "edge") and spec.get("control_video") else "source"
    cap_hardcut = spec.get("max_hardcut_s") or hardcut_max_s
    if strategy in ("remix", "edit"):
        max_s, max_shots = min(spec["max"], spec["ref_total"]), (spec["shots"] if (spec["multi_shot"] or strategy == "edit") else 1)
    elif strategy == "keyframes":
        # a swapped-in subject with no image is held only by its description: every extra call is another chance for it
        # to come out different, so keep calls whole and let some shots go without a source frame; otherwise apply S06
        text_only = any(not s.get("image") for s in intent.get("swaps") or [])
        max_s = spec["max"] if text_only else min(spec["max"], cap_hardcut)
        max_shots = spec["shots"] if text_only else min(x for x in (spec["shots"], planned_images(spec) - len(own)) if x)
    elif strategy == "text" and spec["multi_shot"]:
        max_s, max_shots = min(spec["max"], cap_hardcut), spec["shots"]
    else:
        max_s, max_shots = spec["max"], 1
    units: list[dict] = []
    new_part = part_starts(b)
    for run in runs(b["shots"], labels, skip, joinable_inserts=strategy in ("edit", "remix", "keyframes", "text") and max_shots != 1):
        for seg in pack(run, max_s, max_shots, new_scene, new_part):
            units.append(build_unit(seg, len(units) + 1, strategy, spec, own, swaps, style, model,
                                    (notes or {}).get("draft"), b=b, lint_rules=(notes or {}).get("lint"), video_ref=eff_vref))
    img_tasks = build_image_tasks(b, units, intent)
    return {"strategy": strategy, "video_ref": eff_vref, "spec": spec, "labels": list(labels), "units": units, "own_refs": own,
            "image_tasks": img_tasks, "discontinuous_montage": discont,
            "rules": {"max_s": max_s, "max_shots": max_shots, "mode": mode, "generate": intent.get("generate", "ai"),
                      "video_ref": eff_vref, "image_ref": intent.get("image_ref", "auto")}}


# ---------------------------------------------------------------- checks
TAG_RES = (r"@图片(\d+)", r"@Image(\d+)", r"@Element(\d+)", r"@Subject(\d+)", r"<Picture (\d+)>",
           r"(?<![@<])(?:图片|이미지 ?)(\d+)", r"(?<![@<])图(\d+)", r"\[Image (\d+)\]", r"\b[Ii]mage (\d+)\b")
ZERO_TAG_RE = r"<IMAGE_(\d+)>"
VIDEO_TAG_RES = (r"@视频(\d+)", r"@Video(\d+)", r"<Video (\d+)>", r"(?<![@<])(?:视频|영상 ?)(\d+)", r"\b[Vv]ideo (\d+)\b")


def lint_prompt(text: str, n_images: int, n_videos: int, notes: dict | None) -> list[str]:
    """The errors of `lint`."""
    return [m for lv, m in lint(text, n_images, n_videos, notes) if lv == "error"]


def lint(text: str, n_images: int, n_videos: int, notes: dict | None) -> list[tuple[str, str]]:
    """What breaks the model's own format, as (level, message): image / video numbers past what is sent, length,
    required and forbidden parts (from the model's `lint` notes in the capability map). A forbid rule may carry
    `when: refs` (only when reference images or videos are sent) and `level: warn` (a risk, not a format error)."""
    rules = (notes or {}).get("lint") or {}
    errs: list = []
    imgs = [int(x) for p in TAG_RES for x in re.findall(p, text)] + [int(x) + 1 for x in re.findall(ZERO_TAG_RE, text)]
    vids = [int(x) for p in VIDEO_TAG_RES for x in re.findall(p, text)]
    if imgs and max(imgs) > n_images:
        errs.append(T("{k}번째 이미지를 언급했으나 {n}장만 전달", "refers to image {k} but only {n} are sent", k=max(imgs), n=n_images))
    if vids and max(vids) > n_videos:
        errs.append(T("{k}번째 영상을 언급했으나 {n}개만 전달", "refers to video {k} but only {n} are sent", k=max(vids), n=n_videos))
    if rules.get("max_cjk") and len(re.findall(r"[\u3400-\u9fff\uac00-\ud7a3]", text)) > int(rules["max_cjk"]):
        errs.append(T("한글·한자 {n}자, 이 모델의 {m}자 초과", "{n} Chinese characters, over this model's {m}",
                      n=len(re.findall(r"[\u3400-\u9fff\uac00-\ud7a3]", text)), m=rules["max_cjk"]))
    if rules.get("max_chars") and len(text) > int(rules["max_chars"]):
        errs.append(T("{n}자, 이 모델의 {m} 초과", "{n} characters, over this model's {m}", n=len(text), m=rules["max_chars"]))
    for need in rules.get("require") or []:
        if need not in text:
            errs.append(T("「{x}」 누락", "missing “{x}”", x=need))
    warns = []
    for f in rules.get("forbid") or []:
        if not isinstance(f, dict) or not f.get("re") or (f.get("when") == "refs" and not (n_images or n_videos)):
            continue
        hit = re.search(f["re"], text)
        if hit:
            msg = str(f.get("why") or f["re"]) + T("（「{w}」）", " (“{w}”)", w=hit.group(0))
            (warns if f.get("level") == "warn" else errs).append(msg)
    if rules.get("language") == "en":
        body = re.sub(r"<d>.*?</d>|\"[^\"]*\"", "", text, flags=re.S)  # dialogue and on-screen text keep their own language
        cjk = len(re.findall(r"[㐀-鿿가-힣]", body))
        if cjk > 0.05 * max(1, len(body)):
            errs.append(T("이 모델의 프롬프트는 영어로 작성해야 함(대사와 화면 글자 제외)", "this model's prompts should be in English (dialogue and on-screen text aside)"))
    return [("error", e) for e in errs] + [("warn", w) for w in warns]


SHOT_RES = (r"\[Shot (\d+)\]", r"镜头\s*(\d+)", r"第\s*(\d+)\s*个镜头", r"샷\s*(\d+)", r"(\d+)번(?:째)?\s*샷", r"\bShot (\d+)\b")
WORD_SHOT_RE = re.compile(r"\bSHOT\s+(" + "|".join(_WORD_NUMS) + r")\b")


def shots_written(text: str) -> int:
    """How many shots a prompt numbers (0 when it does not number them)."""
    nums = [int(x) for p in SHOT_RES for x in re.findall(p, text)]
    nums += [_WORD_NUMS.index(w) + 1 for w in WORD_SHOT_RE.findall(text)]
    return max(nums or [0])


def redrawn_frame(out: Path, name: str) -> Path | None:
    """A source frame the user redrew with the swapped-in subject: remake/redrawn/<name>.png|jpg|webp."""
    return next((f for ext in ("png", "jpg", "jpeg", "webp") if (f := Path(out) / REDRAWN_DIR / f"{name}.{ext}").is_file()), None)


def part_frame_name(u: dict, part: int, key: str) -> str:
    """The name of a frames unit's first / last frame; a unit generated in several calls has a pair per call."""
    return f"{u['id']}_{key}" if int(u.get("calls") or 1) <= 1 else f"{u['id']}_p{part}_{key}"


def unit_frame_aliases(u: dict, part: int, key: str) -> list[str]:
    """Accepted filenames under remake/redrawn/ for a frames-mode unit's first or last frame (bridges `G1_first` and `shot001`)."""
    primary = part_frame_name(u, part, key)
    out = [primary]
    shots = u.get("shots") or []
    if int(u.get("calls") or 1) <= 1 and len(shots) == 1:
        idx = int(shots[0])
        extra = [f"shot{idx:03d}", f"shot{idx:03d}_first"] if key == "first" else [f"shot{idx:03d}_last"]
        for nm in extra:
            if nm not in out:
                out.append(nm)
    return out


def resolve_redrawn_frame(out: Path, names: str | list[str]) -> Path | None:
    """First existing redrawn file among `names` (e.g. `G1_first` or `shot001`)."""
    cands = [names] if isinstance(names, str) else list(names)
    for nm in cands:
        hit = redrawn_frame(out, nm)
        if hit is not None:
            return hit
    return None


def wants_last_frame(u: dict) -> bool:
    return any(x["kind"] == "last_frame" and x["need"] != "no" for x in u.get("inputs") or [])


def source_frame_names(u: dict) -> list[str]:
    """The frames this unit takes from the source, by the name a redrawn version goes under."""
    names = [f"shot{int(r['keyframe']):03d}" for r in u.get("refs") or [] if r.get("keyframe")]
    if u.get("strategy") == "frames":
        keys = ("first", "last") if wants_last_frame(u) else ("first",)
        names += [part_frame_name(u, part, key) for part in range(1, int(u.get("calls") or 1) + 1) for key in keys]
    return names


def _unredrawn_frame_names(u: dict, root: Path | None) -> list[str]:
    """Names of unit source frames that have not yet been redrawn under remake/redrawn/ (respecting shotNNN aliases)."""
    out: list[str] = []
    for r in u.get("refs") or []:
        if r.get("keyframe"):
            nm = f"shot{int(r['keyframe']):03d}"
            if not (root and redrawn_frame(root, nm)):
                out.append(nm)
    if u.get("strategy") == "frames":
        keys = ("first", "last") if wants_last_frame(u) else ("first",)
        for part in range(1, int(u.get("calls") or 1) + 1):
            for key in keys:
                aliases = unit_frame_aliases(u, part, key)
                if not (root and resolve_redrawn_frame(root, aliases)):
                    out.append(aliases[0])
    return out


def unit_images(u: dict) -> list[dict]:
    """The images one unit sends, in prompt order."""
    return [r for r in u.get("refs") or [] if r["tag"].startswith("@图片")]


def checks(plan: dict, intent: dict, prompts: dict[str, str], notes: dict | None, gen_seconds: float, root: Path | None = None) -> list[dict]:
    """Problems to fix before paying for generation. level "error" blocks `remake-plan`; "warn" is shown."""
    spec, units = plan.get("spec") or {}, plan.get("units") or []
    out: list[dict] = []

    def add(level: str, msg: str, unit: str | None = None) -> None:
        out.append({"level": level, "msg": msg, **({"unit": unit} if unit else {})})

    if intent.get("error"):
        add("error", T("remake/intent.yaml을 읽을 수 없음: {e}", "remake/intent.yaml cannot be read: {e}", e=intent["error"]))
    if intent.get("generate") == "all" and not intent.get("swaps"):
        add("warn", T("전체를 다시 만들지만 의도에 바꿀 대상(swaps)이 없음", "the whole video is remade but the intent lists nothing to swap (swaps)"))
    for s in intent.get("swaps") or []:
        if s.get("image") and not Path(s["image"]).is_file():
            add("error", T("참조 이미지를 찾을 수 없음. 다시 제공하세요: {p}", "reference image missing, provide it again: {p}", p=Path(s["image"]).name))
    if spec.get("multi_ref") and not spec.get("images_stated"):
        add("warn", T("능력 지도에 이 모델의 참조 이미지 최대 수가 없어 {n}장으로 배치함; 실제 수를 확인하면 모델 자료에 추가", "the capability map has no image limit for this model; planned for {n}, add the real one", n=UNKNOWN_IMAGES))
    has_swap_img = any(s.get("image") for s in intent.get("swaps") or [])
    no_ref_img = not spec.get("multi_ref") and int(spec.get("images") or 0) <= 0
    if has_swap_img and (spec.get("exclusive") and plan.get("strategy") == "frames" or no_ref_img):
        add("warn", T("현재 모델은 첫·끝 프레임 모드에서 추가 참조 이미지를 받지 않음: 먼저 교체 주체를 각 구간의 참조 프레임에 그려 넣은 뒤(remake/redrawn/에 저장, 파일 이름은 각 단위의 안내 참조) 생성",
                      "in first/last-frame mode this model takes no extra reference images: redraw each part's reference frames with the swapped subject first (into remake/redrawn/, named in each unit's warning)")
            if plan.get("strategy") == "frames" else
            T("현재 모델은 참조 이미지를 받지 않음: 프롬프트에 글 설명만 남기며, 외형을 엄격히 고정하려면 참조 이미지나 첫 프레임을 지원하는 모델로 교체",
              "this model takes no reference images: only the text description is used; pick a model with reference images or first-frame input to lock appearance"))
    want_vref = str(intent.get("video_ref") or "")
    if want_vref in ("depth", "edge") and plan.get("video_ref") != want_vref:
        add("warn", T("{v} 영상을 참조로 요청했으나 이 모델은 제어 영상을 받지 않아(video.control_video) 이번에는 사용하지 않음; 쓰려면 video.control_video를 선언한 모델로 교체",
                      "a {v} control video was asked for, but this model takes no control video (video.control_video), so it was not used; pick a model that declares video.control_video",
                      v=T("깊이", "depth") if want_vref == "depth" else T("윤곽선", "edge")))
    for u in units:
        n_img, n_vid = len(unit_images(u)), len({r["tag"] for r in u["refs"] if r["tag"].startswith("@视频")})
        if u.get("strategy") == "keyframes" and len(u.get("shots") or []) > 1 and not spec.get("pinned_keyframes") and plan.get("discontinuous_montage"):
            m_name = u.get("model_name") or u.get("model") or "?"
            add("warn", T("{u}는 공유 캐릭터가 없는 여러 장면의 독립 샷을 {m}의 타임스탬프 없는 다중 이미지 묶음(video.multi_reference)에 합쳐 샷 간 캐릭터 혼선이나 첫 프레임 방향 손실이 생기기 쉬움: --strategy frames로 샷마다 첫·끝 프레임을 고정하거나 --strategy edit로 원본 동작 고정을 권장",
                          "{u} packs disjoint multi-character shots into {m}'s unpinned image pool (video.multi_reference), risking cross-shot identity bleed and unpinned poses: prefer --strategy frames or --strategy edit",
                          u=u["id"], m=m_name), u["id"])
        if spec.get("images") is not None and n_img > max(spec["images"], 0) and (n_img or spec.get("multi_ref")):
            add("error", T("{u}는 이미지 {n}장을 전달해야 하며 이 모델의 {m}장 초과", "{u} sends {n} images, over this model's {m}", u=u["id"], n=n_img, m=spec["images"]), u["id"])
        for part in sorted({r.get("part", 1) for r in u["refs"] if r["tag"].startswith("@视频")}):
            part_vids = [r for r in u["refs"] if r["tag"].startswith("@视频") and r.get("part", 1) == part]
            if len(part_vids) > max(1, int(spec.get("ref_videos") or 1)):
                add("error", T("{u}는 한 번에 참조 영상 {n}개를 전달해야 하며 이 모델의 {m}개 초과", "{u} sends {n} reference clips in one call, over this model's {m}",
                               u=u["id"], n=len(part_vids), m=spec.get("ref_videos", 1)), u["id"])
            secs = sum(z - a for r in part_vids for a, z in r["ranges"])
            if secs > spec.get("ref_total", 1e9) + 1e-3:
                add("error", T("{u}의 참조 영상은 총 {s:.1f}초로 이 모델의 {m:.0f}초 초과", "{u} has {s:.1f}s of reference video, over this model's {m:.0f}s",
                               u=u["id"], s=secs, m=spec["ref_total"]), u["id"])
        if u["generate_s"] < SHORT_UNIT_S:
            add("warn", T("{u}는 {d:.1f}초뿐: 단독 생성은 불안정하므로 모델 최소 길이로 생성해 잘라내거나 인접 샷과 합침",
                          "{u} is only {d:.1f}s: unstable on its own; generate the model's minimum and trim, or join it with a neighbour", u=u["id"], d=u["generate_s"]), u["id"])
        stale_frames = _unredrawn_frame_names(u, root) if intent.get("swaps") else []
        if stale_frames:
            add("warn", T("{u}의 참조 프레임에 교체 전 원본 주체가 남아 있어 모델이 샷 중간에 계속 바뀔 수 있음: 먼저 바꿀 주체로 다시 그려 remake/redrawn/{f}.png로 저장",
                          "{u}'s reference frames still show the subject being swapped, so the model may morph it mid-shot: redraw them with the new subject as remake/redrawn/{f}.png",
                          u=u["id"], f="|".join(stale_frames)), u["id"])
        if spec.get("no_real_faces"):
            framed_shots = {int(r["keyframe"]) for r in u.get("refs") or [] if r.get("keyframe") and not (root and redrawn_frame(root, f"shot{int(r['keyframe']):03d}"))}
            frames_unredrawn = u.get("strategy") == "frames" and bool(_unredrawn_frame_names(u, root))
            face_shots = [x["shot"] for x in u.get("brief") or []
                          if x.get("real_face") and (n_vid > 0 or frames_unredrawn or x["shot"] in framed_shots)]
            if face_shots:
                m_name = u.get("model_name") or u.get("model") or "?"
                add("warn", T("{u}: {m}은 실제 사람 얼굴이 있는 참조 이미지나 영상을 받지 않음(샷 {s}에 실사/실제 인물 화면 포함). 먼저 참조 프레임을 가상/허가된 캐릭터로 다시 그려 remake/redrawn/에 넣거나 다른 모델로 교체",
                              "{u}: {m} rejects reference images or videos with real human faces (shots {s} show filmed / real people); redraw frames into remake/redrawn/ or pick another model",
                              u=u["id"], m=m_name, s=shot_ids(face_shots)), u["id"])
        final = prompts.get(u["id"])
        if not final:
            m = u.get("model_name") or u.get("model") or "?"
            add("warn", T("{u}는 아직 도구 초안({m} 형식으로 배치됨): 모델 작성법과 대조해 고친 뒤 remake/prompts.json에 넣으세요",
                          "{u} still has the tool's draft (already in {m}'s layout): check it against the model's notes and put the final into remake/prompts.json", u=u["id"], m=m)
                if u.get("draft_format") else
                T("{u}는 아직 범용 초안: {m} 작성법으로 최종 프롬프트를 써서 remake/prompts.json에 넣으세요", "{u} still has the generic draft: write the final prompt in {m}'s format into remake/prompts.json", u=u["id"], m=m), u["id"])
        draft_or_final = final or u.get("draft") or ""
        for lv, e in lint(draft_or_final, n_img, n_vid, notes):
            if final or lv == "warn":  # a draft is the tool's own wording: only its risks are worth a line
                add(lv, f"{u['id']}: {e}", u["id"])
            elif not final and ((notes or {}).get("lint") or {}).get("language") == "en" and ("영어" in e or "English" in e):
                add("warn", T("{u}의 초안에 아직 영어가 아닌 글(교체 주체나 샷 설명 등)이 있는데 이 모델은 영어 프롬프트를 요구함: 번역해 remake/prompts.json에 쓰거나 rea-video plan --rewrite-prompts 실행",
                              "{u}'s draft still contains non-English text, while this model expects English prompts: translate it into remake/prompts.json or run rea-video plan --rewrite-prompts", u=u["id"]), u["id"])
        if final:
            n = shots_written(final)
            if n and len(u["shots"]) > 1 and n != len(u["shots"]):  # written for another split of the shots
                add("error", T("{u}의 최종 프롬프트에는 샷 {n}개가 있으나 단위에는 {m}개: 현재 단위에 맞춰 다시 작성", "{u}'s final prompt numbers {n} shots but the unit has {m}: rewrite it for the current unit",
                               u=u["id"], n=n, m=len(u["shots"])), u["id"])
    stale = sorted(set(prompts) - {u["id"] for u in units})
    if stale:
        add("warn", T("remake/prompts.json의 {s}은(는) 현재 방안에 없어 사용되지 않음", "{s} in remake/prompts.json are not in the plan", s=join(stale)))
    calls = sum(u["calls"] for u in units)
    if units and gen_seconds > 0 and calls / (gen_seconds / 60) > CALLS_PER_MIN:
        add("warn", T("{c}회 생성으로 {s:.0f}초 제작, 너무 잘게 나뉨", "{c} calls for {s:.0f}s: cut too finely", c=calls, s=gen_seconds))
    return out


DEFAULT_MODEL = "minimax-h3"  # used until the user names a model or sets a usual one (prefs engine)


REWRITE_TEMPLATE = """You are an expert video-generation prompt engineer.
Rewrite each generation unit's draft prompt into an idiomatic, production-ready final prompt strictly tailored to the target video model: {model_name} ({model_id}).

Target strategy: {strategy}
{strategy_rule}

Target model prompt-writing specification:
{guide}

Hard validation rules your output MUST satisfy:
- Output ONLY a valid JSON object: {{"prompts": {{"G1": "...", ...}}}} with one string per unit id.
- Keep the exact number of shots in each multi-shot unit (if a unit has N shots and the model numbers shots, number 1..N; if the model forbids shot numbering like LTX-2.5, write one continuous paragraph with explicit cut transitions).
- Address uploaded images and videos ONLY up to the exact count sent in each unit, using this model's exact reference syntax.
- If the model requires English prompts, translate all scene, subject, swap and action descriptions into natural English, while keeping spoken dialogue or on-screen text in its original language.
- Respect the model's negative-prompt rule: if the model forbids negative words (no / not / without / 하지 마 / 不要), rewrite constraints positively.
- Never describe emotions with abstract labels ("happy", "sad"); keep concrete visible facial expressions, body actions, camera movements and end states.

Generation units to rewrite:
{units_json}
"""


def _unit_rewrite_spec(u: dict, fmt: dict) -> dict:
    raw = fmt or {}
    img_tpl = raw.get("image_tag")
    vid_tpl = raw.get("video_tag")
    if isinstance(img_tpl, dict):
        img_tpl = img_tpl.get(raw.get("lang") or lang()) or next(iter(img_tpl.values()), None)
    if isinstance(vid_tpl, dict):
        vid_tpl = vid_tpl.get(raw.get("lang") or lang()) or next(iter(vid_tpl.values()), None)

    def _tag(tag: str) -> str:
        m = REF_TAG.fullmatch(tag)
        if not m:
            return tag
        tpl = img_tpl if m.group(1) == "图片" else vid_tpl
        return tpl.format(n=m.group(2), n0=max(0, int(m.group(2)) - 1)) if tpl else tag

    imgs = [{"index": i, "tag": _tag(r["tag"]), "what": r["what"]} for i, r in enumerate(unit_images(u), 1)]
    vids = [{"index": i, "tag": _tag(r["tag"]), "what": r["what"]}
            for i, r in enumerate([x for x in u.get("refs") or [] if x["tag"].startswith("@视频") and x.get("part", 1) == 1], 1)]
    return {"id": u["id"], "shots_count": len(u["shots"]), "duration_s": u["duration"], "strategy": u["strategy"],
            "uploaded_images": imgs, "uploaded_videos": vids, "shots": u["brief"], "draft": u["draft"]}


def rewrite_prompts(plan: dict, out: Path, client=None) -> dict[str, str]:
    """Use a configured LLM/VLM client to rewrite every generation unit's prompt into the target model's native style,
    validate against `lint` + shot counts (retrying once with error feedback if needed), and save `remake/prompts.json`."""
    units = plan.get("units") or []
    if not units:
        return {}
    if client is None:
        from .vlm import make_client

        client = make_client(Path(out) / "vlm_cache")
    if client is None:
        raise RuntimeError("no LLM/VLM configured (set GEMINI_API_KEY or REA_VLM_BASE_URL / REA_VLM_API_KEY / REA_VLM_MODEL)")
    notes = plan.get("prompting") or {}
    fmt = notes.get("draft") or {}
    st = plan.get("strategy") or "frames"
    st_rule = {
        "edit": "IMPORTANT (Motion-Preserving Video Edit mode): The uploaded base video ALREADY defines every shot cut, 3D camera trajectory, subject orientation, pose progression and timing. Keep the prompt concise and delta-only: state ONLY what visual attributes/subjects differ and explicitly lock all camera moves, poses, cuts and timing to the base video without writing a verbose re-staging screenplay.",
        "frames": "IMPORTANT (First/Last-Frame I2V mode): The input image ALREADY fixes subject appearance, clothing, background, lighting and framing. Write ONLY the motion progression, end state and camera movement; delete static scene/appearance descriptions.",
        "remix": "IMPORTANT (Reference-video Remix mode): The reference video carries shot cuts, camera movement and pacing. Assign roles to uploaded assets clearly and describe what happens in each shot with the swapped subjects/props.",
        "keyframes": "IMPORTANT (Multi-shot Keyframe Reference mode): Each framed shot gets a source composition image; swapped subjects have their own reference images. State each image's role clearly and write shots in order.",
        "text": "Text-to-video mode: Describe subject, action progression, end state, environment, camera movement and lighting clearly.",
    }.get(st, "")
    guide_keys = ("structure", "language", "length", "multi_shot", "references", "dialogue", "negatives", "camera", "frame_mode", "pitfalls", "lint")
    guide = yaml.safe_dump({k: notes[k] for k in guide_keys if notes.get(k)}, allow_unicode=True, sort_keys=False).strip() or "Follow standard concise video prompting."
    u_specs = [_unit_rewrite_spec(u, fmt) for u in units]
    base_prompt = REWRITE_TEMPLATE.format(
        model_name=plan.get("model_name") or plan.get("model") or "video model",
        model_id=plan.get("model") or "unknown",
        strategy=st, strategy_rule=st_rule, guide=guide,
        units_json=json.dumps(u_specs, ensure_ascii=False, indent=2),
    )
    got = dict(load_prompts(out))
    pending = list(units)
    feedback = ""
    for _attempt in range(2):
        if not pending:
            break
        ask = base_prompt if not feedback else (base_prompt + "\n\nFix these validation errors from your previous attempt:\n" + feedback)
        ans = client.ask_json(ask, media=[], max_tokens=4096)
        raw_map = ans.get("prompts") if isinstance(ans.get("prompts"), dict) else ans
        bad_lines = []
        still_pending = []
        for u in pending:
            uid = u["id"]
            cand = str((raw_map or {}).get(uid) or "").strip()
            if not cand:
                still_pending.append(u)
                bad_lines.append(f"- {uid}: missing from JSON output")
                continue
            n_img = len(unit_images(u))
            n_vid = len({r["tag"] for r in u["refs"] if r["tag"].startswith("@视频") and r.get("part", 1) == 1})
            errs = lint_prompt(cand, n_img, n_vid, notes)
            n_sh = shots_written(cand)
            if n_sh and len(u["shots"]) > 1 and n_sh != len(u["shots"]):
                errs.append(f"numbers {n_sh} shots, but unit {uid} has {len(u['shots'])} shots")
            if errs:
                still_pending.append(u)
                bad_lines.append(f"- {uid}: " + "; ".join(errs))
            else:
                got[uid] = cand
        pending = still_pending
        feedback = "\n".join(bad_lines)
    if pending:
        from .util import LOG

        LOG.warning("rewrite_prompts skipped %d unit(s) that still failed lint: %s", len(pending), feedback)
    if got:
        save_prompts(out, got)
    return got


def check_lines(cs: list[dict]) -> list[str]:
    icon = {"error": "❌", "warn": "⚠️"}
    return [f"- {icon.get(c['level'], '-')} {c['msg']}" for c in cs]


# ---------------------------------------------------------------- report
INPUT_ZH = {"text": ("텍스트 프롬프트", "text prompt"), "first_frame": ("첫 프레임 이미지", "first frame"), "last_frame": ("끝 프레임 이미지", "last frame"),
            "ref_image": ("참조 이미지", "reference images"), "ref_video": ("참조 영상", "reference video"),
            "ref_audio": ("참조 오디오", "reference audio")}
NEED_ZH = {"yes": ("필수", "yes"), "opt": ("권장", "worth it"), "no": ("불필요", "no")}


def _fed(u: dict) -> str:
    return " + ".join(dict.fromkeys(T(*INPUT_ZH[x["kind"]]) for x in u.get("inputs") or [] if x["need"] != "no" and x["kind"] != "text"))


def image_tasks_md(tasks: list[dict], strategy: str) -> list[str]:
    """Markdown block for the upstream still-image layer (Text-to-Image vs Image-to-Image + reverse-engineered prompts + refs)."""
    if not tasks:
        return []
    note = (T("아래 표대로 먼저 각 샷의 화면을 만든 뒤 이미지 → 영상 생성.", "Make each shot's frame below first, then run image-to-video from it.")
            if strategy == "frames" else
            T("인물·물건을 바꾸거나 샷별 이미지 → 영상으로 전환할 때는 아래 표대로 각 샷의 첫 프레임 이미지를 준비:",
              "When swapping people or products, or switching to shot-by-shot image-to-video, prepare each shot's first frame as below:"))
    L = ["", "<details><summary>" + T("먼저 만들 이미지({n}장)", "Frames to make first ({n})", n=len(tasks)) + "</summary>", "",
         note, "",
         T("| 샷 | 용도 | 만드는 법 | 참조 이미지 | 저장 이름 |", "| Shot | Role | How | Reference images | Save as |"),
         "|---|---|---|---|---|"]
    for t in tasks:
        refs_s = semi().join(t.get("refs") or []) or "—"
        L.append(f"| #{t['shot']} | {t['role_zh']} | {t['method_zh']} | {refs_s} | `{t['target']}` |")
    L.append("")
    for t in tasks:
        if t.get("prompt"):
            L.append(f"- **#{t['shot']} {t['role_zh']}（{t['method_zh']}）**" if lang() == "zh"
                     else f"- **#{t['shot']} {t['role_zh']} ({t['method_zh']})**")
            L.append(f"  - {T('이미지 프롬프트:', 'Image prompt: ')}{t['prompt']}")
    L += ["", "</details>"]
    return L


def report_md(plan: dict, prompts: dict[str, str]) -> list[str]:
    """The generation subsection of the remake part: video modality, grouping, per-unit prompts, and upstream image layer."""
    units = plan.get("units") or []
    if not units:
        return []
    rules, spec = plan.get("rules") or {}, plan.get("spec") or {}
    st = plan.get("strategy")
    vref = plan.get("video_ref") or rules.get("video_ref") or ("source" if st in ("remix", "edit") else "none")
    remix_how = {
        "depth": T("원본을 깊이 영상으로 바꿔 참조로 사용: 모델이 공간, 카메라 움직임, 컷 리듬을 따라 화면을 만들고 외형과 색은 참조 이미지와 프롬프트로 다시 그림",
                   "a depth video of the source is the reference: the model follows its space, camera and cut timing, and redraws look and colour from the images and prompt"),
        "edge": T("원본을 윤곽선 영상으로 바꿔 참조로 사용: 모델이 구도, 카메라 움직임, 리듬을 따라 화면을 만들고 외형과 빛은 참조 이미지와 프롬프트로 다시 그림",
                  "an edge video of the source is the reference: the model follows its framing, camera and pacing, and redraws look and lighting from the images and prompt"),
        "source": T("이 구간 원본의 자막을 지워 참조 영상으로 사용: 모델이 샷 분할, 카메라 움직임, 리듬을 따라 이 구간의 샷을 한 번에 생성",
                    "the source stretch, subtitles erased, is the reference video; the model follows its shots, camera and pacing in one go"),
    }.get(vref)
    how = {"edit": T("자막을 지운 원본을 바탕으로 쓰고 프롬프트에는 바꿀 부분만 기재; 컷, 카메라 움직임, 동작은 원본 그대로",
                     "the subtitle-erased source is the base video; the prompt states only what changes, cuts, camera and action stay as in the source"),
           "remix": remix_how,
           "keyframes": (T("이 모델도 참조 영상을 받지만 여기서는 여러 키프레임 이미지를 사용:", "the model also takes reference video, but key frames are used here: ")
                         if spec.get("ref_video") else T("이 모델은 참조 영상을 받지 않음:", "the model takes no reference video: "))
                        + T("샷마다 키프레임 이미지 한 장으로 구도와 외형을 고정하고, 바꿔 넣는 대상은 각각 참조 이미지 제공",
                            "one key frame per shot fixes composition and look, swapped-in things get their own images"),
           "frames": T("한 번에 샷 하나 생성: 먼저 첫 프레임(과 끝 프레임)을 만들고 프롬프트에는 동작과 카메라 움직임만 기재",
                       "one shot per call: make the first (and last) frame first, then a prompt with only motion and camera"),
           "text": T("텍스트 프롬프트만 사용", "prompt only")}[st]
    notes_md = [T("- 묶음: 이어지는 샷은 가급적 같은 생성에 넣고 1회 ≤{s:.0f}초", "- Grouping: consecutive shots share a call where they fit, ≤{s:.0f}s per call", s=rules.get("max_s") or 0)
                + (T(", ≤{n}개 샷", ", ≤{n} shots", n=rules["max_shots"]) if rules.get("max_shots") else "")
                + T("; 구간이 너무 길면 장면 전환 지점에서 우선 분할", "; a long stretch is cut at a scene change first"),
                T("- 입력: {h}", "- Inputs: {h}", h=how)]
    if plan.get("audio_note"):
        notes_md.append(T("- 소리: {a}", "- Audio: {a}", a=plan["audio_note"]))
    if plan.get("overlay_note"):
        notes_md.append(T("- 패키징 층: {a}", "- Packaging: {a}", a=plan["overlay_note"]))
    L = [T("- **생성 방식**: {m}", "- **How it is generated**: {m}", m=strategy_name(st)), "",
         T("| 구간 | 샷 | 시간 | 길이 | 준비물 |", "| Part | Shots | Time | Length | Prepare |"), "|---|---|---|---|---|"]
    for u in units:
        when = join(f"{a:.1f}–{z:.1f}s" for a, z in u["ranges"])
        call = u.get("call_s") or u["generate_s"]
        length = (T("{m:.0f}s 생성 후 {d:.1f}s로 자름", "generate {m:.0f}s, trim to {d:.1f}s", m=call, d=u["generate_s"])
                  if call - u["generate_s"] >= 0.5 else f"{u['duration']:.1f}s")
        L.append(f"| {u['id']} | {shot_ids(u['shots'])} | {when} | {length}"
                 f"{T('({c}회)', ' ({c} calls)', c=u['calls']) if u['calls'] > 1 else ''} | {_fed(u) or T('순수 텍스트 프롬프트', 'text prompt')} |")
    L += ["", '<details class="ref"><summary>' + T("이렇게 구간을 나눈 이유", "Why it is split this way") + "</summary>", ""] + notes_md + ["", "</details>"]
    L += image_tasks_md(plan.get("image_tasks") or [], st)
    for u in units:
        L += ["", "<details><summary>" + T("{id} · 샷 {sh} · {d:.1f}s", "{id} · shots {sh} · {d:.1f}s",
                                           id=u["id"], sh=shot_ids(u["shots"]), d=u["duration"]) + "</summary>", "",
              ]
        L += [f"- {T(*INPUT_ZH[x['kind']])}{T('：', ': ')}{x['source']}" for x in u["inputs"] if x["need"] != "no" and x["kind"] != "text"]
        for k in ("note",):
            if u.get(k):
                L += ["", f"- {u[k]}"]
        for a in u.get("acting") or []:
            L.append(T("- 연기 #{s}{k}: {l}({h}, 「연기와 감정」 참조)", "- Acting #{s}{k}: {l} ({h}, see “Acting and emotion”)",
                       s=a["shot"], k=T("(볼거리)", " (key)") if a["key"] else "", l=a["line"], h=a["how"]))
        final = prompts.get(u["id"])
        L += ["", T("프롬프트:", "Prompt:") if final
              else T("프롬프트 초안({m} 형식으로 배치됨, 생성 전 확인 후 remake/prompts.json에 작성):", "Draft prompt (in {m}'s layout; check it and put the final into remake/prompts.json before generating):",
                     m=u.get("model_name") or u.get("model")) if u.get("draft_format")
              else T("프롬프트 초안(범용 작성법, 생성 전 {m} 작성법으로 고쳐 remake/prompts.json에 작성):", "Draft prompt (generic; rewrite it in {m}'s format into remake/prompts.json before generating):",
                     m=u.get("model_name") or u.get("model")),
              "", "```text", final or u["draft"], "```", "", "</details>"]
    return L
