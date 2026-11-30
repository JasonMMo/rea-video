"""Turn a classified shot into a replication plan: which capability rule applies, which
models are candidates, and how capsule-cinema (or local ffmpeg) would execute it."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from .i18n import LangDict, T, join, model_name, semi
from .util import LOG

CAP = Path(__file__).resolve().parent / "capabilities"

# base label -> (routing rule, executor, capsule generation type)
LABEL_ROUTE = {
    "ai_video": ("R07-product-hero", "capsule_cinema", "first_last_frame"),
    "live_action": ("R07-product-hero", "capsule_cinema", "image_to_video"),
    "avatar": ("R03-talking-head", "capsule_cinema", "image_to_video"),
    "cg_3d": ("R08-product-multiview", "capsule_cinema", "first_last_frame"),
    "code_render": ("R01-code-graphics", "code_render_spec", None),
    "screen_capture": ("R02-screen-demo", "code_render_spec", None),
    "still_motion": ("R17-still-motion", "local_ffmpeg", None),
    "static_hold": ("R18-static-hold", "local_ffmpeg", None),
    "anim_2d": ("R19-2d-animation", "capsule_cinema", "first_last_frame"),
    "stop_motion": ("R20-stop-motion", "capsule_cinema", "image_to_video"),
    "film_footage": ("R21-film-footage", "source_footage", None),
}
NOTE = LangDict({
    "ai_video": "원본은 AI 생성: 영상 모델로 다시 만듭니다. 어떤 샷을 함께 생성하고 무엇을 넣을지(원본 참고, 키프레임, 첫·끝 프레임)는 선택한 모델에 따라 정해지며, 재현 계획의 생성 단위 참조",
    "live_action": "원본은 실사: 촬영 방안(샷 크기/카메라 위치/조명)대로 다시 찍습니다(AI 생성으로 바꾸려면 rea-video plan --mode ai 실행)",
    "avatar": "디지털 휴먼 내레이션: 먼저 음성을 복제/합성한 뒤, 디지털 휴먼 모델로 인물 사진 + 오디오 구동",
    "cg_3d": "3D 렌더링: 영상 모델로 근사할 수 있음(재현 계획의 생성 단위 참조). 정확한 다각도가 필요하면 3D 모델링 + Blender 렌더링",
    "code_render": "코드 렌더링: 코딩 능력이 좋은 모델(예: Claude Opus 5.5 이상, Gemini 4 시리즈)에게 리듬표, 키프레임, 레이아웃대로 코드를 써서 다시 만들게 하세요. HyperFrames, Remotion 같은 HTML 영상 프레임워크를 참고할 수 있습니다. 100% 제어 가능하며 영상 모델이 필요 없음",
    "screen_capture": "화면 녹화/캡처: 실제 화면 녹화나 웹페이지 캡처로 다시 구성",
    "still_motion": "정지 이미지 줌: 이미지 한 장 + 측정한 줌/이동 값으로 로컬 ffmpeg에서 정확히 재현",
    "static_hold": "정지 화면: 이미지 한 장을 고정하면 됨",
    "anim_2d": "2D 애니메이션: 캐릭터 설정 이미지로 그림체를 먼저 정한 뒤 영상 모델로 생성(재현 계획의 생성 단위 참조). 정확한 입 모양과 동작이 필요하면 AE / Live2D / Spine 프로젝트",
    "stop_motion": "스톱모션: 실제로 찍는 것이 가장 좋음(휴대폰 고정 + 스톱모션 앱, 초당 약 12장). AI 생성은 끊기는 느낌만 흉내 낼 수 있음",
    "film_footage": "영상물 클립: 화면이 기존 영화/드라마/숏드라마에서 잘라 온 것이므로, 재현하려면 원본의 해당 구간을 찾아 편집해야 합니다(저작권은 제작사에 있으며 상업 이용은 허가 필요). 원본을 쓰지 않을 때는 같은 샷 크기, 카메라 위치, 조명으로 직접 찍거나 AI로 비슷한 화면 제작",
}, en={
    "ai_video": "Source is AI-generated: remake it with a video model; which shots share a call and what it is fed (the source clip, keyframes or first / last frames) depend on the chosen model, see the generation units in the remake plan",
    "live_action": "Source is live action: reshoot per the shooting plan (shot size / camera setup / lighting); run rea-video plan --mode ai to remake with AI instead",
    "avatar": "Digital-avatar talking head: clone or synthesize the voice first, then drive an avatar model from a portrait + the audio",
    "cg_3d": "3D render: a video model gives an approximation (see the generation units); for precise multiple angles, model in 3D and render in Blender",
    "code_render": "Code render: have a strong coding model (such as Claude Opus 5.5 or later, or the Gemini 4 series) rebuild it in code from the rhythm, key frames and layout, optionally on an HTML video framework such as HyperFrames or Remotion; 100% controllable, no video model needed",
    "screen_capture": "Screen recording / screenshot: rebuild from a real screen recording or web screenshot",
    "still_motion": "Still-image move: one image + the measured zoom / pan parameters, reproduced exactly with local ffmpeg",
    "static_hold": "Static frame: one held image is enough",
    "anim_2d": "2D animation: make a character sheet to lock the style, then generate with a video model (see the generation units); for precise lip sync and motion, build an AE / Live2D / Spine project",
    "stop_motion": "Stop motion: shooting for real is the first choice (phone locked off + a stop-motion app, about 12 frames per second); AI generation only approximates the stepped feel",
    "film_footage": "Film / TV footage: the picture is cut from an existing film, series or short drama; a remake has to find the same clip in the source and cut it (rights belong to the studio, commercial use needs a licence); without the source, shoot it yourself with the same shot size, camera setup and lighting, or approximate it with AI",
})
# AI edits on filmed footage: what was done, which routing rule rebuilds it, how in one line
AI_EDITS = {
    "face_swap": ("얼굴 교체", "R12-owned-footage-edit", "촬영 후 영상 편집 모델로 인물을 바꾸고 동작은 유지"),
    "lip_sync": ("입 모양 맞추기/대사 변경", "R13-redub", "촬영 후 새 대사를 녹음하고 립싱크 모델로 입 모양 수정"),
    "restyle": ("전체 스타일 리드로잉", "R12-owned-footage-edit", "촬영 후 영상 편집 모델로 참고 스타일에 맞춰 다시 그리고 동작과 구도는 유지"),
    "outfit_swap": ("AI 의상 교체", "R05-garment", "먼저 착용 이미지를 뽑아 확인한 뒤 영상 모델이나 편집 모델로 의상 교체"),
    "bg_replace": ("누끼 배경 교체", "R12-owned-footage-edit", "그린 스크린 촬영 후 누끼 합성. 그린 스크린이 없으면 영상 편집 모델로 배경 교체"),
    "object_edit": ("물체 추가/삭제/교체", "R12-owned-footage-edit", "촬영 후 영상 편집 모델로 화면 속 물체 수정"),
    "beautify": ("뷰티/얼굴 보정", None, "CapCut, 뷰티 카메라 등의 보정 기능이면 충분하며 생성 모델은 필요 없음"),
}
AI_EDITS_EN = {  # (what was done, how) in English, same keys as AI_EDITS
    "face_swap": ("face swap", "after the shoot, swap the person with a video-editing model, keeping the motion"),
    "lip_sync": ("lip sync / new lines", "after the shoot, record the new lines, then redo the mouth with a lip-sync model"),
    "restyle": ("full stylized repaint", "after the shoot, repaint with a video-editing model in the reference style, keeping motion and composition"),
    "outfit_swap": ("AI outfit swap", "make a try-on still to approve first, then swap the outfit with a video or editing model"),
    "bg_replace": ("keyed background replacement", "shoot on green screen and key / composite; without a green screen, replace the background with a video-editing model"),
    "object_edit": ("object added / removed / replaced", "after the shoot, change the object in frame with a video-editing model"),
    "beautify": ("beauty filter / face slimming", "the beauty tools in CapCut, beauty camera apps etc. are enough, no generative model needed"),
}
def engine_range(engine: str | None, models: dict | None = None) -> tuple[int, int]:
    """Seconds one call of this model can make (min, max), from the capability map; (4, 15) for a name it lacks."""
    key = re.sub(r"[^a-z0-9]", "", str(engine or "").lower())
    for m in (models if models is not None else Planner().models).values():
        if re.sub(r"[^a-z0-9]", "", m["id"].lower()) == key:
            d = (m.get("limits") or {}).get("duration_s") or {}
            return int(d.get("min") or 1), int(d.get("max") or 15)
    return 4, 15


PROMPT_KEYS = ("image_prompt", "video_prompt", "video_prompt_en", "motion_prompt", "motion_prompt_en")


def shot_prompts(shot: dict) -> dict:
    """Reverse-engineered prompts for one shot: the agent's review wins over the VLM (it is the later, checked pass)."""
    out = {}
    for src in ((shot.get("vlm") or {}).get("replication") or {}, (shot.get("review") or {}).get("replication") or {}):
        out.update({k: v for k, v in src.items() if k in PROMPT_KEYS and v})
    return out


HAILUO_MOVES = {
    "推": "[Push in]", "push-in": "[Push in]",
    "拉": "[Pull out]", "pull-out": "[Pull out]",
    "摇": "[Pan right]", "pan": "[Pan right]",
    "移": "[Truck right]", "track": "[Tracking shot]",
    "摇/移": "[Pan right,Truck right]", "拉/摇/移": "[Pull out,Pan right]",
    "跟": "[Tracking shot]", "tracking": "[Tracking shot]",
    "环绕": "[Pan right,Truck left]", "orbit": "[Pan right,Truck left]",
    "手持": "[Shake]", "handheld": "[Shake]",
    "푸시 인": "[Push in]", "풀 아웃": "[Pull out]", "팬": "[Pan right]", "트랙": "[Tracking shot]", "팬/트랙": "[Pan right,Truck right]",
    "풀 아웃/팬/트랙": "[Pull out,Pan right]", "팔로우": "[Tracking shot]", "오빗": "[Pan right,Truck left]", "핸드헬드": "[Shake]",
}


def hailuo_bracket(shot: dict) -> str:
    """Hailuo 2.3's fixed bracket camera command for a shot, from its measured or seen camera movement."""
    from .aspects.vocab import canon

    cm = ((shot.get("aspects") or {}).get("camera") or {}).get("measured") or {}
    v = shot.get("review") or shot.get("vlm") or {}
    move = cm.get("move") or v.get("camera_move")
    c = canon(move) if move else None
    if c and c in HAILUO_MOVES:
        return HAILUO_MOVES[c]
    if move and str(move).lower() in HAILUO_MOVES:
        return HAILUO_MOVES[str(move).lower()]
    feat_d = shot.get("features") or {}
    traj = feat_d.get("camera_traj")
    if traj == "push_in":
        return "[Push in]"
    if traj == "pull_out":
        return "[Pull out]"
    if traj == "pan_left":
        return "[Pan left]"
    if traj == "pan_right":
        return "[Pan right]"
    if traj == "tilt_up":
        return "[Tilt up]"
    if traj == "tilt_down":
        return "[Tilt down]"
    feat = feat_d.get("camera")
    if feat == "handheld_like":
        return "[Shake]"
    if feat == "smooth_move":
        return "[Tracking shot]"
    if feat == "planar_zoom_pan":
        z = feat_d.get("zoom_per_s", 0.0)
        return "[Push in]" if z > 0.01 else "[Pull out]" if z < -0.01 else "[Pan right]"
    return "[Static shot]"


def camera_move_words(shot: dict) -> tuple[str, str]:
    """Only the camera move (report language, English), for first-frame mode where static framing is already in the image."""
    from .aspects.vocab import ZH2EN, canon, show

    cm = ((shot.get("aspects") or {}).get("camera") or {}).get("measured") or {}
    v = shot.get("review") or shot.get("vlm") or {}
    move = cm.get("move") or (v.get("camera_move") if v.get("camera_move") not in (None, "", "固定", "고정", "static") else None)
    if not move:
        feat_d = shot.get("features") or {}
        traj = feat_d.get("camera_traj")
        traj_map = {
            "push_in": (T("카메라 푸시 인", "camera push-in"), "camera push-in"),
            "pull_out": (T("카메라 풀 아웃", "camera pull-out"), "camera pull-out"),
            "pan_left": (T("카메라 왼쪽 팬/트럭", "camera pan/truck left"), "camera pan/truck left"),
            "pan_right": (T("카메라 오른쪽 팬/트럭", "camera pan/truck right"), "camera pan/truck right"),
            "tilt_up": (T("카메라 위 틸트/상승", "camera tilt/pedestal up"), "camera tilt/pedestal up"),
            "tilt_down": (T("카메라 아래 틸트/하강", "camera tilt/pedestal down"), "camera tilt/pedestal down"),
            "handheld": (T("핸드헬드 카메라", "handheld camera"), "handheld camera"),
        }
        if traj in traj_map:
            return traj_map[traj]
        feat = feat_d.get("camera")
        if feat == "handheld_like":
            return T("핸드헬드 카메라", "handheld camera"), "handheld camera"
        if feat == "smooth_move":
            return T("카메라 부드러운 이동", "smooth camera movement"), "smooth camera movement"
        return T("고정 카메라", "static camera"), "static camera"
    c = canon(move)
    en_m = ZH2EN.get(c) or (move if move.isascii() else "moves")
    return T("카메라 {m}", "camera {m}", m=show(move)), f"camera {en_m}"


def _where(cx: float | None, cy: float | None) -> tuple[str, str] | None:
    """Where the measured subject sits in the frame, (zh, en)."""
    if cx is None or cy is None:
        return None
    h = ("왼쪽", "left") if cx < 0.38 else ("오른쪽", "right") if cx > 0.62 else ("중앙", "centre")
    v = ("상단 ", "upper") if cy < 0.38 else ("하단 ", "lower") if cy > 0.62 else ("", "")
    if h[1] == "centre" and not v[1]:
        return "피사체가 화면 정중앙", "subject centred in frame"
    return f"피사체가 화면 {v[0]}{h[0]}".replace("상단 중앙", "상단 정중앙").replace("하단 중앙", "하단 정중앙"), \
        f"subject in the {(v[1] + ' ') if v[1] else ''}{h[1]} of the frame".replace("upper centre", "upper middle").replace("lower centre", "lower middle")


def with_acting(prompt: str, act: dict | None, image: bool = False, en: bool = False) -> str:
    """Add the visible acting (face, body, change over time, strength) to a shot prompt, unless the prompt already
    carries it. Readers' prompts tend to name the emotion or leave the face out, which gives a flat or mask-like remake.
    en=True: the English prompt, which only takes English acting words."""
    from .performance import image_line, prompt_line, prompt_line_en

    line = prompt_line_en(act) if en else image_line(act) if image else prompt_line(act)
    if not prompt or not line:
        return prompt
    cue = ((act or {}).get("en") or "") if en else ((act or {}).get("face") or "")
    if cue and cue in prompt:
        return prompt
    end = "" if prompt.rstrip().endswith(("。", ".", "；", ";")) else ". " if en else T("。", ". ")
    return prompt.rstrip() + end + line


def framing_words(shot: dict) -> tuple[str, str]:
    """Shot size, camera angle, subject position and camera move as a prompt prefix, (report language, English).
    The readers' free-text prompts tend to keep the style words and drop these, which flattens the camera in a remake."""
    from .aspects.base import seen
    from .i18n import lang

    asp = shot.get("aspects") or {}
    fr = (asp.get("framing") or {}).get("result") or {}
    fm = (asp.get("framing") or {}).get("measured") or {}
    cm = (asp.get("camera") or {}).get("measured") or {}
    v = shot.get("review") or shot.get("vlm") or {}
    size = fr.get("shot_size") or v.get("shot_size")
    angle = fr.get("camera_angle")
    comp = seen(shot, "framing", "composition")
    comp = comp.get("agent") or comp.get("vlm")
    where = _where(fm.get("center_x"), fm.get("center_y")) if fm.get("subject") in ("face", "focus") else None
    move = cm.get("move") or (v.get("camera_move") if v.get("camera_move") not in (None, "", "固定", "고정", "static") else None)
    from .aspects.vocab import ZH2EN, canon, show

    loc = [x for x in (show(size), show(angle), comp or (where and (where[1] if lang() == "en" else where[0])),
                       move and T("카메라 {m}", "camera {m}", m=show(move))) if x]

    def en_of(x):  # the English prompt always gets English words, whatever the report language
        c = canon(x) if x else None
        return ZH2EN.get(c) or (x if x and x.isascii() else None)

    en = [en_of(size), en_of(angle),
          comp if comp and comp.isascii() else (where[1] if where and not comp else None),
          move and ("camera " + (en_of(move) or "moves"))]
    return T("，", ", ").join(loc), ", ".join(x for x in en if x)


def _with_framing(prompt: str, words: str) -> str:
    """Prefix the framing words unless the prompt already states each of them."""
    if not prompt or not words:
        return prompt
    sep = "，" if "，" in words else ", "
    missing = [w for w in words.split(sep) if w and w not in prompt]
    if not missing:
        return prompt
    end = "。" if not words.isascii() else ". "
    return sep.join(missing) + end + prompt


def _move_words(f: dict) -> str:
    """Measured camera / whole-picture motion of a rendered shot in words (what the code camera should do)."""
    cam = f.get("camera")
    if cam in (None, "unknown", "static"):
        return T("고정", "static")
    if cam == "static_with_subject_motion":
        return T("고정 카메라, 화면 안 요소가 움직임", "static frame, elements move inside it")
    bits = []
    zoom = f.get("zoom_per_s", 0.0)
    if abs(zoom) > 0.01:
        bits.append(T("확대 {z:.0%}/s", "push in {z:.0%}/s", z=zoom) if zoom > 0 else T("축소 {z:.0%}/s", "pull out {z:.0%}/s", z=-zoom))
    if f.get("pan_px_per_s", 0.0) > 8:
        d = f.get("pan_dir_deg", 0.0) % 360
        where = T("오른쪽", "right") if d < 45 or d >= 315 else T("아래", "down") if d < 135 else T("왼쪽", "left") if d < 225 else T("위", "up")
        bits.append(T("화면이 {w} 방향으로 이동", "picture drifts {w}", w=where))
    if abs(f.get("rot_deg_per_s", 0.0)) > 1:
        bits.append(T("회전", "rotates"))
    return T("，", ", ").join(bits) or T("고정 카메라, 화면 안 요소가 움직임", "static frame, elements move inside it")


def code_scene(shot: dict) -> dict:
    """What a code-rendered shot draws, for rebuilding it: the picture (image readers' description), whether it is
    particle / point-cloud graphics on black, the measured camera move and the confident on-screen text."""
    facts = (shot.get("deterministic") or {}).get("facts") or {}
    desc = (shot.get("review") or {}).get("description") or (shot.get("vlm") or {}).get("description") or ""
    text = shot.get("text") or {}
    sure = {it.get("text") for it in text.get("items", []) if it.get("conf", 0) >= 0.85}
    words: list[str] = []
    for tr in text.get("tracks", []):
        if tr.get("kind") == "subtitle":
            continue
        for w in tr.get("texts", []):
            if w in sure and w not in words:
                words.append(w)
    motion = shot.get("motion") or {}
    pal = motion.get("palette") or {}
    return {"picture": str(desc), "particles": facts.get("fine_dark", 0.0) > 0.5, "style": code_style(shot),
            "move": _move_words(shot.get("features") or {}), "on_screen_text": words[:6],
            "background": pal.get("background"), "palette": [c["hex"] for c in pal.get("colours", [])[:5]], "drawn": motion.get("drawn") or [],
            "events": motion.get("events", []), "sequences": motion.get("sequences", []), "layer": motion.get("layer"),
            "static": motion.get("static", []), "elements_sheet": motion.get("elements_sheet"),
            "strip": (shot.get("assets") or {}).get("strip"), "transition_in": shot.get("transition_in"),
            "flash_s": shot.get("flash_s"), **({"transition": shot["transition"]} if shot.get("transition") else {})}


# how a code-rendered picture is built, from the measured look; keys of CODE_STYLES
def code_style(shot: dict) -> str:
    facts = (shot.get("deterministic") or {}).get("facts") or {}
    text = shot.get("text") or {}
    if facts.get("fine_dark", 0.0) > 0.5:
        return "particles"
    if facts.get("fine_light", 0.0) > 0.5:
        return "lineart"
    kind = facts.get("vector_kind")
    if kind in ("procedural", "neon"):
        return kind
    sure = {it.get("text") for it in text.get("items", []) if it.get("conf", 0) >= 0.85}
    numbers = {w for tr in text.get("tracks", []) for w in tr.get("texts", [])
               if w in sure and re.search(r"[1-9]", w)}  # "000" / "0" are usually OCR noise on shapes
    if len(numbers) >= 3:
        return "data"
    if facts.get("ui_text", 0.0) > 0.5 or facts.get("ui_gray", 0.0) > 0.5 or facts.get("text_like", 0.0) > 0.6:
        return "ui"
    if kind in ("gradient", "colour_fields"):
        return "gradient"
    if text.get("text_coverage", 0.0) > 0.04:
        return "type"
    return "shapes"


def CODE_STYLES() -> dict[str, tuple[str, str]]:
    """style -> (short name, how to build it in a Remotion / HTML project)."""
    return {
        "particles": (T("입자/점 구름", "particles / point cloud"),
                      T("Three.js 파티클 시스템(목표 형태에서 점을 샘플링하고 형태 간 보간 변형, 글로우 후처리 추가), @remotion/three로 프레임별 렌더링",
                        "Three.js particle system (points sampled on the target shape, morph between shapes, bloom), rendered frame by frame with @remotion/three")),
        "lineart": (T("선화/점 배열", "line art / dots"),
                    T("SVG 경로를 stroke-dashoffset으로 프레임별 선 긋기, 또는 Canvas에서 노이즈 장을 따라 유선 그리기 / 목표 형태대로 점 배치. 선 두께, 색, 밀도는 화면을 재서 정함",
                      "SVG paths drawn on with stroke-dashoffset, or Canvas flow lines from a noise field / dots placed on a target shape; "
                      "match stroke width, colour and density from the frame")),
        "procedural": (T("프로그램 생성 색장", "procedural colour field"),
                       T("GLSL 프래그먼트 셰이더(프랙털/노이즈/plasma), Three.js ShaderMaterial 또는 WebGL canvas, 시간을 uniform으로 프레임별 구동",
                         "GLSL fragment shader (fractal / noise / plasma) via Three.js ShaderMaterial or a WebGL canvas, time passed as a uniform each frame")),
        "neon": (T("어두운 바탕 발광", "glow on dark"),
                 T("어두운 바탕 + 그라데이션 채움 글자/선, CSS drop-shadow 또는 SVG feGaussianBlur를 두 겹 겹쳐 발광, 밝기는 프레임에 따라 살짝 호흡",
                   "Dark ground + gradient-filled text / lines, glow from two stacked CSS drop-shadows or an SVG feGaussianBlur, brightness breathing per frame")),
        "data": (T("데이터 차트", "data chart"),
                 T("SVG/D3 스케일로 좌표와 도형을 그리고, 숫자는 interpolate()로 프레임별 카운트, 막대/선은 spring()으로 성장",
                   "SVG / D3 scales for axes and marks, numbers counted up with interpolate(), bars / lines grown with spring()")),
        "ui": (T("UI/문서", "UI / document"),
               T("HTML/CSS로 캡처대로 카드와 레이아웃 복원(모서리 둥글기, 그림자, 글자 크기), 요소는 spring()으로 등장. 실제 UI는 바로 화면 녹화 가능",
                 "HTML / CSS cards and layout matched to the frame (radius, shadow, type sizes), elements enter with spring(); a real UI can be screen-recorded")),
        "gradient": (T("그라데이션/색 블록", "gradients / colour fields"),
                     T("CSS 선형/방사형 그라데이션, 또는 큰 원 몇 개에 filter: blur()를 걸어 천천히 흘림. 간유리 카드는 backdrop-filter",
                       "CSS linear / radial gradients, or a few large circles with filter: blur() drifting slowly; glass cards with backdrop-filter")),
        "type": (T("글자 모션", "kinetic type"),
                 T("단어별/글자별 spring() 등장(이동+크기+투명도), 강조어에는 색 블록 추가. 글꼴, 글자 크기, 줄 간격은 화면을 재서 정함",
                   "Word-by-word spring() entrances (offset + scale + opacity), highlight boxes on key words; match font, size and leading from the frame")),
        "shapes": (T("벡터 도형", "vector shapes"),
                   T("SVG 도형 + interpolate()/spring() 키프레임, 위치와 리듬은 화면을 재서 정함",
                     "SVG shapes + interpolate() / spring() keyframes, positions and timing measured from the frame")),
    }


def user_capabilities() -> Path:
    """Where a user's own capability entries live (models looked up after the shipped map was written)."""
    from .memory import home

    return home() / "capabilities"


def _load(name: str):
    with (CAP / name).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


class Planner:
    def __init__(self) -> None:
        self.routing = _load("routing.yaml")
        self.rules = {r["id"]: r for r in self.routing["rules"]}
        self.models = {}
        notes = _load("prompting.yaml") or {}
        self.prompting: dict[str, dict] = notes.get("models") or {}   # how to write prompts for each model
        for f in sorted((CAP / "models").glob("*.yaml")):
            for m in (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("models", []):
                self.models[m["id"]] = m
        # the user's own entries (~/.rea-video/capabilities/models/*.yaml, written after looking a model up) win over
        # the shipped map: same layout, plus an optional "prompting" block per model
        for f in sorted((user_capabilities() / "models").glob("*.yaml")):
            try:
                doc = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as exc:
                LOG.warning("skipping %s: %s", f, exc)
                continue
            for m in doc.get("models", []) if isinstance(doc, dict) else []:
                if isinstance(m, dict) and m.get("id") and m.get("primitives"):
                    self.models[m["id"]] = dict(m, local=str(f))
                    if isinstance(m.get("prompting"), dict):
                        self.prompting[m["id"]] = m["prompting"]
        self.keyframe_notes: list[str] = notes.get("keyframes") or []  # frame-picking practice shared by all models

    def edit_steps(self, edits: list | None) -> list[dict]:
        """Image readers' list of AI edits on a filmed shot -> post-production steps with candidate models."""
        out = []
        for e in edits or []:
            if not isinstance(e, dict) or e.get("kind") not in AI_EDITS or any(x["kind"] == e["kind"] for x in out):
                continue
            zh, rule_id, how = AI_EDITS[e["kind"]]
            zh_en, how_en = AI_EDITS_EN[e["kind"]]
            names = [model_name(self.models[m]["name"]) for m in (self.rules.get(rule_id) or {}).get("prefer", [])
                     if m in self.models and self.models[m]["status"] != "shutdown"][:3]
            out.append({"kind": e["kind"], "kind_zh": T(zh, zh_en), "evidence": str(e.get("evidence", ""))[:120], "rule": rule_id,
                        "how": T(how, how_en) + (T("（{n}）", " ({n})", n=" / ".join(names)) if names else "")})
        return out

    def plan_shot(self, label: str, shot: dict, video: dict, engine: str = "minimax-h3") -> dict:
        rule_id, executor, _ = LABEL_ROUTE.get(label, ("R14-ambient-broll", "capsule_cinema", "text_to_video"))
        from .dance import move_of

        moved = move_of({**shot, "base": {"label": label}})
        if moved:  # the moves are the point: driven from the source clip; capsule-cinema keeps the original until then
            rule_id, executor = "R04-precise-motion", "motion_drive"
        rule = self.rules.get(rule_id, {})
        candidates = [{"id": m, "name": model_name(self.models[m]["name"]), "status": self.models[m]["status"]}
                      for m in rule.get("prefer", []) if m in self.models and self.models[m]["status"] != "shutdown"]
        plan = {"label": label, "rule": rule_id, "route": rule.get("route", []), "candidates": candidates,
                "verify": rule.get("verify", []), "executor": executor,
                "note": T("동작이 핵심: 원본의 이 구간을 동작 구동 소재로 사용(`rea-video drive`로 구동 영상 제작, 재현 계획의 「동작 구동」 참조), 첫·끝 프레임 생성은 쓰지 않음",
                          "the moves are the point: drive them from this stretch of the source (`rea-video drive` writes the drive clips, see “Motion drive” "
                          "in the remake plan) instead of first / last frame generation") if moved else NOTE.get(label, "")}
        dur = float(shot["duration"])
        mat = shot.get("material") or {}
        user_assets = []
        for it in mat.get("items", []):
            if it.get("real_material"):
                where = T("화면 전체", "whole frame") if it.get("region") == "full" else (
                    T("화면 일부 x{:.0%} y{:.0%} 너비{:.0%} 높이{:.0%}", "part of the frame x{:.0%} y{:.0%} w{:.0%} h{:.0%}").format(*it["bbox"])
                    if it.get("bbox") else T("화면 일부", "part of the frame"))
                user_assets.append({"kind": it["kind"], "kind_zh": it.get("kind_zh", it["kind"]), "where": where,
                                    "description": it.get("description", ""), "reference": shot.get("assets", {}).get("first_frame")})
        if user_assets:
            plan["user_assets"] = user_assets
            plan["note"] += semi() + T("사용자가 제공해야 할 실제 소재: ", "real material the user must supply: ") \
                + join(T("{k}（{w}）", "{k} ({w})", k=a["kind_zh"], w=a["where"]) for a in user_assets)
        refs = mat.get("references") or []
        if refs:
            plan["references"] = refs
            plan["note"] += semi() + T("생성할 때 참고: ", "references for generation: ") + join(dict.fromkeys(r["kind_zh"] for r in refs))
        if executor == "local_ffmpeg":
            m = shot.get("features", {})
            plan["local"] = {"zoom_per_s": m.get("zoom_per_s", 0.0), "pan_px_per_s": m.get("pan_px_per_s", 0.0),
                             "pan_dir_deg": m.get("pan_dir_deg", 0.0), "analysis_width": 480, "duration": round(dur, 3)}
        elif executor == "code_render_spec":
            plan["spec"] = {"text_layers": [l for l in shot.get("layers", []) if l["kind"] in ("subtitle", "title", "label")],
                            "beats": shot.get("beats", []), "duration": round(dur, 3), "scene": code_scene(shot)}
        return plan
