"""Production-method classification: deterministic forensics + optional VLM, fused.

Base layer labels (what produced the moving picture of the shot):
  live_action    실사(카메라/휴대폰 촬영)
  ai_video       AI 생성 영상(텍스트/이미지/참고→영상)
  avatar         디지털 휴먼 내레이션(AI가 구동하는 화자)
  cg_3d          3D 렌더링(Blender/C4D/UE 등)
  code_render    코드/템플릿 렌더링(MG, 글자, UI, 차트, PPT식 카드)
  screen_capture 화면 녹화/웹페이지 캡처
  still_motion   정지 이미지 + 줌/팬(Ken Burns 이미지 모션)
  static_hold    정지 화면 유지(이미지나 카드 고정, 움직임 없음)
  anim_2d        2D 애니메이션(손그림 프레임, Live2D, AE/Spine 캐릭터 애니메이션, Flash풍)
  stop_motion    스톱모션(실물/점토/종이 인형을 한 컷씩 촬영)
  film_footage   영상물 클립(잘라 넣은 영화, 드라마, 숏드라마 화면: 영화 해설, 믹스, 명장면)
anim_2d / stop_motion have no pixel test yet (held frames "on twos" look like a frame-rate conversion); film_footage is
camera footage like any other, so pixels cannot tell who shot it (the tools only collect hints: letterbox, 24/25fps
source). Only an image reader (VLM or agent) can call these three, see UNMEASURED.
Overlays (composited on top): subtitle / title / label text, static graphics, layout template.

Deterministic evidence is decisive for *temporal* questions (is anything moving? is the
whole frame a rigid zoom of one still image? exact frozen pixels?) and for *rendered vs
photographic* texture. It is weak for live-action vs AI vs 3D, which the VLM decides;
fusion weights reflect that."""
from __future__ import annotations

import math
import re
from difflib import SequenceMatcher

from .i18n import LangDict, T, join

LABELS = ["live_action", "ai_video", "avatar", "cg_3d", "code_render", "screen_capture", "still_motion", "static_hold",
          "anim_2d", "stop_motion", "film_footage"]
# labels the deterministic layer cannot score: decided by image readers only (see pipeline._vlm_gate)
UNMEASURED = ("anim_2d", "stop_motion", "film_footage")
LABEL_ZH = LangDict({
    "live_action": "실사",
    "ai_video": "AI 생성 영상",
    "avatar": "디지털 휴먼 내레이션",
    "cg_3d": "3D 렌더링",
    "code_render": "코드/템플릿 렌더링",
    "screen_capture": "화면 녹화/캡처",
    "still_motion": "정지 이미지 + 줌 모션",
    "static_hold": "정지 화면 유지",
    "anim_2d": "2D 애니메이션",
    "stop_motion": "스톱모션",
    "film_footage": "영상물 클립",
}, en={
    "live_action": "live action",
    "ai_video": "AI-generated video",
    "avatar": "AI avatar (talking head)",
    "cg_3d": "3D render",
    "code_render": "code / template render",
    "screen_capture": "screen recording / screenshot",
    "still_motion": "still image + pan/zoom",
    "static_hold": "static hold",
    "anim_2d": "2D animation",
    "stop_motion": "stop motion",
    "film_footage": "film / TV footage",
})
IMAGE_SOURCE_ZH = LangDict({"ai_image": "AI 생성 이미지", "photo": "실제 사진", "graphic": "디자인/렌더 그래픽", "screenshot": "캡처", "unknown": "알 수 없음"},
                           en={"ai_image": "AI-generated image", "photo": "photo", "graphic": "designed / rendered graphic", "screenshot": "screenshot", "unknown": "unknown"})
# how much to trust the deterministic layer per label (VLM weight is 1.0)
DET_WEIGHT = {"static_hold": 1.6, "still_motion": 1.4, "code_render": 1.0, "screen_capture": 0.6,
              "cg_3d": 0.5, "live_action": 0.6, "ai_video": 0.6, "avatar": 0.4, "anim_2d": 0.3, "stop_motion": 0.3,
              "film_footage": 0.3}


# weight of the model's opinion (VLM or an agent's review) relative to the deterministic layer
# calibrated on the first real-Gemini run (eval/articles.yaml, 2026-10-30): 1.0 let a confident
# but wrong VLM override 24fps/transcode evidence on AI videos; 0.7 keeps its gains on 3D / UI shots
VLM_WEIGHT = 0.7


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def no_repeats(f: dict) -> bool:
    """No duplicate frames of a 24/25 fps source: under 2% of frame pairs, or a single repeated frame in a
    short shot (a 24 -> 30 fps pull-up repeats every fifth frame, one repeat alone says nothing)."""
    return f.get("dup_ratio", 1) < 0.02 or f.get("dup_count", 99) <= 1


def _norm(d: dict[str, float]) -> dict[str, float]:
    s = sum(max(v, 0.0) for v in d.values()) or 1.0
    return {k: max(v, 0.0) / s for k, v in d.items()}


# Photographic-picture guards: platform transcodes make real footage look "rendered" (flat blocks, small palette).
# Each guard needs evidence a render cannot fake easily. Thresholds were measured over every shot of eval/*.yaml
# (labels, holdout, holdout2, articles, koubo).
RULES = {
    # dim footage: near-black blocks that still carry grain (a rendered dark background is one exact colour,
    # block std 0), lit parts not flat, and a face on screen (dark UI / 3D on black have no face)
    "lowlight": {"dark_ratio": 0.15, "dark_std": 0.3, "dark_flat_max": 0.65, "flat_lit_max": 0.3, "faces": 0.5},
    # a face held through the shot: cartoon / plush / illustrated faces in eval cover < 6% of the frame
    "big_face": {"area": 0.06, "presence": 0.5, "graphic_factor": 0.4},
    # lines of small OCR text (glyph height < 2% of the frame): 3D shots carry <= 2, screenshots 5-14
    "ui_text": {"height": 0.02, "mid": 4.5, "width": 0.7},
    # an avatar is a fixed frame; a moving / shaking camera argues for someone filming
    "avatar_moving_camera": 0.3,
    # fine graphics on black (particles, point clouds, thin lines, small text): the lit part has almost no gently
    # shaded pixels and many small bright peaks. Eval photo / 3D / AI frames on dark ground keep lit_smooth >= 0.47
    # and lit_peaks <= 10; a particle explainer video sits at lit_smooth 0.01-0.22, lit_peaks 5-67
    "fine_dark": {"dark": 0.4, "smooth": 0.3, "peaks": 4.0, "lit_max": 0.4, "lit_min": 0.002},
    # measured twice with the same bounds: on the picture, and on its detail layer (the picture minus its smooth
    # background), so a soft glow or gradient behind the graphics does not hide them
    # thin dark lines / dots on a light ground: fine_dark on the inverted picture, with a looser smoothness bound
    # (anti-aliased dark strokes shade more than glowing dots)
    "fine_light": {"smooth": 0.35},
    # pictures made of vector fills, gradients and glows (no material texture). tex_fine = share of pixels with
    # fine detail left after a median filter and removing the smooth component (high-pass), so gradients and glows
    # count as zero and light film grain is mostly removed. Eval photo / AI shots >= 0.12 except one compressed
    # night street shot at 0.066; Blender plush >= 0.073 (plain walls, nearly colourless: sat_p90 <= 0.35); code
    # gradients 0.006-0.04, glass / neon / dashboards 0.03-0.13. The gradient test cuts at 0.06 and needs colour,
    # the colour-field and neon tests cut at 0.12 and need saturated colour. dark_guard: a rendered dark ground is
    # exactly flat (dark_flat >= 0.85 in the code sets); night footage keeps grain (dark_flat <= 0.77).
    # Procedural colour fields (fractals, shaders) are textured but almost all vivid (> 0.9) and either rainbow
    # (plasma: 8 hue bands) or very cleanly curving (fractal zoom 0.93). Vivid AI cartoons (capybara / lulukong in
    # holdout) reach vivid 0.97 but keep 2-3 hue bands and grad_clean <= 0.86
    "vector_fill": {"tex": 0.06, "grad": 0.12, "sat": 0.3, "vivid": 0.3, "vivid_tex": 0.12, "dark_flat": 0.8,
                    "neon_dark": 0.6, "neon_sat": 0.8, "neon_tex": 0.12, "rainbow": 0.85, "hues": 4.5, "clean": 0.9},
}


FILM_HINT_ZH = LangDict({"letterbox": "화면이 위아래 또는 좌우 검은 테두리 안에 들어 있음(영화 해설에서 흔한 레이아웃)",
                         "source_24": "소재가 24/25fps 원본(영화, 드라마의 프레임률; AI 영상도 자주 이 프레임률)"},
                        en={"letterbox": "the picture sits inside black bars (the usual film-recap layout)",
                            "source_24": "the source is 24/25fps (the frame rate of films and TV; AI video often uses it too)"})


def film_hints(f: dict, fps: float | None, pulldown: str | None) -> list[str]:
    """Hints that a photographic shot was cut from a film / series. letterbox: the picture inside fixed black bars,
    wider than tall (features.picture_box). source_24: a 24/25fps source, pulled up to 30 or native. source_24 alone is the AI-video signature too, so it only counts next to another hint."""
    out = []
    if f.get("picture_box") and f.get("picture_aspect", 0) >= 1.3:
        out.append("letterbox")
    native_film_rate = bool(fps and (23.5 <= fps <= 25.5) and f.get("dup_ratio", 1) < 0.05)
    if out and (pulldown in ("24→30", "24→60", "25→30?") or native_film_rate):
        out.append("source_24")
    return out


def lowlight_photo(f: dict, faces: float = 0.0) -> bool:
    """Dim footage with a person in it (see RULES["lowlight"]): crushed shadows shrink the palette and add flat
    blocks, so the "rendered texture" cues do not apply."""
    r = RULES["lowlight"]
    return (f.get("dark_ratio", 0.0) > r["dark_ratio"] and f.get("dark_std", 0.0) > r["dark_std"]
            and f.get("dark_flat", 1.0) < r["dark_flat_max"] and f.get("flat_lit", 1.0) < r["flat_lit_max"] and faces >= r["faces"])


PLATFORM_TRANSCODES = ("WeChat transcode", "WeChat Channels", "Douyin/TikTok", "Douyin", "Kuaishou", "Xiaohongshu", "YouTube")


def video_context(shots: list[dict], provenance: dict | None, fps: float | None) -> dict:
    """Whole-video facts the per-shot classifier needs.
    - transcoded: the file went through a platform re-encode (WeChat / Douyin / TikTok ...). Heavy
      compression wipes sensor noise, so "no noise" is no longer evidence for AI.
    - native30: in a 30 fps file, photographic shots carry no duplicated frames (no 24->30 pulldown).
      Phones record 30 fps natively; video generators mostly emit 24 fps."""
    plat = [h for h in ((provenance or {}).get("hints", {}).get("platform") or []) if h in PLATFORM_TRANSCODES]
    photo_dur = native_dur = 0.0
    for r in shots:
        f = r.get("features") or {}
        photo_like = (f.get("palette95", 0) >= 100 and f.get("flat_ratio", 1) <= 0.2) or lowlight_photo(f, r.get("faces", 0.0))
        if not photo_like or f.get("dup_ratio", 0) > 0.85:
            continue  # rendered graphics or frozen frames say nothing about camera cadence
        d = float(r.get("duration", 0))
        photo_dur += d
        if no_repeats(f) and f.get("sharp_period_ac", 0) < 0.45:
            native_dur += d
    native30 = bool(fps and 29 <= fps <= 31 and photo_dur >= 3 and native_dur / photo_dur >= 0.7)
    # photographic time carrying a film / TV hint (letterbox): a film recap or compilation looks like this
    film_dur = sum(float(r.get("duration", 0)) for r in shots
                   if (r.get("features") or {}).get("palette95", 0) >= 100 and film_hints(r.get("features") or {}, fps, None))
    total = sum(float(r.get("duration", 0)) for r in shots) or 1.0
    return {"transcoded": bool(plat), "platform": plat, "native30": native30, "fps": fps,
            "native30_share": round(native_dur / photo_dur, 3) if photo_dur else None,
            "film_hint_share": round(film_dur / total, 3)}


def deterministic(f: dict, overlay: dict | None = None, text: dict | None = None, faces: float = 0.0,
                  audio: dict | None = None, provenance: dict | None = None, fps: float | None = None,
                  ctx: dict | None = None) -> tuple[dict[str, float], list[str], dict]:
    """Return (probabilities, evidence lines in Chinese, derived facts)."""
    ctx = ctx or {}
    ev: list[str] = []
    facts: dict = {}
    noise, tnoise = f.get("noise_sigma", 0), f.get("temporal_noise", 0)
    flat, pal, axis = f.get("flat_ratio", 0), f.get("palette95", 999), f.get("axis_edge_ratio", 0)
    dup, per, reg = f.get("dup_ratio", 0), f.get("dup_period"), f.get("dup_regularity", 0)
    moving = f.get("moving_pair_ratio", 0)
    kb = f.get("kenburns_score", 0)
    zero = f.get("zero_pixel_ratio", 0)
    text_cov = (text or {}).get("text_coverage", 0.0)

    # ---- temporal family ---------------------------------------------------------
    frozen = dup > 0.85 and f.get("pair_mad_p90", 0) < 0.6
    sparse_anim = dup > 0.6 and moving > 0.01
    if frozen and not sparse_anim and f.get("start_end_mad", 0) < 1.0:
        family = "frozen"
        ev.append(T("화면이 거의 완전히 정지: 인접 프레임의 {dup:.0%}가 픽셀 단위로 반복, 첫·끝 프레임 차이 {mad:.2f}",
                    "Picture is almost entirely still: {dup:.0%} of adjacent frames are pixel-identical, first-to-last frame difference {mad:.2f}",
                    dup=dup, mad=f.get('start_end_mad', 0)))
    elif kb > 0.45:
        family = "planar"
        ev.append(T("프레임 전체가 하나의 강체 변환으로 움직임(적합 내점 {inl:.0%}, 잔차 {res:.2f}px, 국소 움직임 없음) → 정지 이미지 줌: 확대 {zoom:+.1f}%/s, 이동 {pan:.0f}px/s",
                    "Whole frame moves as one rigid transform ({inl:.0%} inliers, {res:.2f}px residual, no local motion) → pan/zoom on a still image: zoom {zoom:+.1f}%/s, pan {pan:.0f}px/s",
                    inl=f.get('rigid_inlier_ratio', 0), res=f.get('rigid_residual', 0), zoom=f.get('zoom_per_s', 0) * 100, pan=f.get('pan_px_per_s', 0)))
    elif dup > 0.5:
        family = "mostly_static"
        ev.append(T("인접 프레임의 {dup:.0%}가 완전히 반복되고 일부 요소만 움직임(전형적인 템플릿/MG 애니메이션 또는 정지 후 국소 모션)",
                    "{dup:.0%} of adjacent frames are exact duplicates, only local elements move (typical of template / motion-graphics animation, or a hold with local motion)", dup=dup))
    else:
        family = "dynamic"
    facts["temporal_family"] = family

    # ---- texture: rendered graphic vs photographic ------------------------------
    # flat colour blocks and a small palette are the most robust "rendered" cues; the
    # noise estimate is unreliable on text-heavy frames (glyph edges look like noise).
    graphic = (0.45 * _sig((flat - 0.20) / 0.05) + 0.35 * _sig((70 - pal) / 15) + 0.20 * _sig((axis - 0.33) / 0.03))
    lowlight = lowlight_photo(f, faces)
    facts["lowlight"] = lowlight
    if lowlight:
        # judge texture on the lit part only; the palette is small because the shadows are crushed
        lit_graphic = 0.75 * _sig((f.get("flat_lit", 0) - 0.20) / 0.05) + 0.25 * _sig((axis - 0.33) / 0.03)
        if lit_graphic < graphic:
            ev.append(T("저조도 화면: 영역의 {dark:.0%}가 거의 검정이지만 입자가 있음(단색 바탕이 아님), 밝은 부분의 평탄 블록은 {lit:.0%}뿐이고 얼굴 있음: 평탄 블록/적은 색은 어두운 부분이 압축된 결과이므로 렌더링 특징으로 치지 않음",
                        "Low-light shot: {dark:.0%} of the frame is near-black but grainy (not a solid fill), flat blocks cover only {lit:.0%} of the lit part, and there is a face: the flat blocks / small palette come from crushed shadows, not counted as rendered texture",
                        dark=f.get('dark_ratio', 0), lit=f.get('flat_lit', 0)))
            graphic = lit_graphic
    # a large face held through the shot is a photographic picture: plain walls and dark clothes make flat blocks
    # after a platform transcode (RULES["big_face"])
    bf = RULES["big_face"]
    big_face = faces >= bf["presence"] and f.get("face_area", 0.0) >= bf["area"] and family in ("dynamic", "mostly_static")
    facts["big_face"] = big_face
    facts["face_area"] = round(f.get("face_area", 0.0), 3) if faces >= 0.3 else 0.0
    if big_face and graphic > 0.25:
        ev.append(T("얼굴이 화면의 {area:.0%}를 차지하고 샘플 프레임의 {faces:.0%}에 나타남: 인물 클로즈업이며 평탄 색 블록은 대개 벽/옷에서 나오므로 렌더링 특징 비중을 낮춤",
                    "A face covers {area:.0%} of the frame and appears in {faces:.0%} of sampled frames: a close-up of a person, flat colour blocks mostly come from walls / clothing, rendered-texture cues down-weighted",
                    area=f.get('face_area', 0), faces=faces))
        graphic *= bf["graphic_factor"]
    fd = RULES["fine_dark"]

    def _fine(ratio: float, smooth: float, peaks: float) -> float:
        if ratio <= fd["lit_min"]:
            return 0.0
        return (_sig((f.get("dark_ratio", 0.0) - fd["dark"]) / 0.05) * _sig((fd["smooth"] - smooth) / 0.05)
                * _sig((peaks - fd["peaks"]) / 1.0) * _sig((fd["lit_max"] - ratio) / 0.04))

    plain = _fine(f.get("lit_ratio", 0.0), f.get("lit_smooth", 1.0), f.get("lit_peaks", 0.0))
    detail = _fine(f.get("detail_ratio", 0.0), f.get("detail_smooth", 1.0), f.get("detail_peaks", 0.0))
    by_detail = detail > plain
    fine_dark = max(plain, detail)
    facts["fine_dark"] = round(fine_dark, 3)
    if fine_dark > 0.5:
        sm, pk = (f.get("detail_smooth", 0.0), f.get("detail_peaks", 0.0)) if by_detail else (f.get("lit_smooth", 0.0), f.get("lit_peaks", 0.0))
        ev.append(T("어두운 바탕의 밝은 부분이 거의 모두 잘게 부서진 점/가는 선({halo}밝은 부분의 부드러운 전환은 {sm:.0%}뿐, 밝은 픽셀 100개당 밝기 봉우리 {pk:.0f}개): 파티클/포인트 클라우드/와이어프레임류 그래픽, "
                    "명암 전환이 있는 실사, 3D 표면, AI 화면이 아님",
                    "On a dark ground the lit part is almost all fine dots / thin lines ({halo}only {sm:.0%} of lit pixels shade gently, "
                    "{pk:.0f} bright peaks per 100 lit pixels): particle / point-cloud / wireframe graphics, not a shaded photo, 3D surface or AI picture",
                    sm=sm, pk=pk, halo=T("부드러운 배경을 제거하면, ", "with the smooth background taken out, ") if by_detail else ""))
        graphic = max(graphic, fine_dark)
    # the same on a light ground: thin dark lines / dots (line art, generative ink, dot matrices). Pages of small text
    # are left to the screenshot cues (RULES["ui_text"]), they are a document rather than line art
    ut = RULES["ui_text"]
    small_lines = sum(1 for tr in (text or {}).get("tracks", []) if tr.get("text_height", 1.0) < ut["height"])
    fl = RULES["fine_light"]
    fine_light = 0.0
    if fd["lit_min"] < f.get("ink_ratio", 0.0):
        fine_light = (_sig((f.get("light_ratio", 0.0) - fd["dark"]) / 0.05) * _sig((fl["smooth"] - f.get("ink_smooth", 1.0)) / 0.05)
                      * _sig((f.get("ink_peaks", 0.0) - fd["peaks"]) / 1.0) * _sig((fd["lit_max"] - f.get("ink_ratio", 0.0)) / 0.04)
                      * (1.0 - _sig((small_lines - ut["mid"]) / ut["width"])))
    facts["fine_light"] = round(fine_light, 3)
    if fine_light > 0.5:
        ev.append(T("밝은 바탕의 어두운 부분이 거의 모두 가는 선/작은 점(부드러운 전환은 {sm:.0%}뿐): 선화, 생성형 선 또는 점 배열 그래픽이며 명암이 있는 실사나 3D 표면이 아님",
                    "On a light ground the dark part is almost all thin lines / dots (only {sm:.0%} shade gently): line art, generative strokes "
                    "or dot graphics, not a shaded photo or 3D surface", sm=f.get("ink_smooth", 0.0)))
        graphic = max(graphic, fine_light)
    vf = RULES["vector_fill"]
    tex = f.get("tex_fine", 1.0)
    # a rendered dark ground is one exact colour; dark parts of night footage keep grain after transcoding
    dark_guard = 1.0 - min(1.0, f.get("dark_ratio", 0.0) / 0.3) * (1.0 - _sig((f.get("dark_flat", 0.0) - vf["dark_flat"]) / 0.03))
    vec_parts = {
        # smooth coloured gradients with no texture at all (mesh-gradient backgrounds, CSS cards, UI)
        "gradient": _sig((vf["tex"] - tex) / 0.01) * _sig((f.get("grad_share", 0.0) - vf["grad"]) / 0.04)
                    * _sig((f.get("sat_p90", 0.0) - vf["sat"]) / 0.06),
        # large saturated colour fields with little texture (flat illustration, glassmorphism, brand colour blocks)
        "colour_fields": _sig((f.get("vivid", 0.0) - vf["vivid"]) / 0.08) * _sig((vf["vivid_tex"] - tex) / 0.02),
        # saturated glow on a dark ground (neon text, glowing lines)
        "neon": _sig((f.get("dark_ratio", 0.0) - vf["neon_dark"]) / 0.08) * _sig((f.get("sat_p90", 0.0) - vf["neon_sat"]) / 0.05)
                * _sig((vf["neon_tex"] - tex) / 0.02),
        # procedural rainbow colour fields (fractal zooms, plasma / noise shaders)
        "procedural": _sig((f.get("vivid", 0.0) - vf["rainbow"]) / 0.02)
                      * max(_sig((f.get("hue_n", 0.0) - vf["hues"]) / 0.3), _sig((f.get("grad_clean", 0.0) - vf["clean"]) / 0.01)),
    }
    vector = max(vec_parts.values()) * dark_guard * (1.0 - (0.8 if big_face else 0.0))
    facts["vector_fill"] = round(vector, 3)
    kind = max(vec_parts, key=vec_parts.get)
    facts["vector_kind"] = kind if vector > 0.5 else None
    if vector > 0.5:
        what = {"gradient": T("부드러운 컬러 그라데이션", "smooth colour gradients"), "colour_fields": T("넓은 채도 높은 단색", "large saturated colour fields"),
                "neon": T("어두운 바탕의 채도 높은 발광", "saturated glow on a dark ground"), "procedural": T("프로그램 생성 무지개 색장(프랙털/셰이더)", "procedural rainbow colour fields (fractal / shader)")}[kind]
        ev.append(T("화면이 {what}(으)로 구성되고 재질 질감이 거의 없음(미세 질감 픽셀 {tex:.0%}; 실사, AI, 3D 렌더링의 천/피부/노이즈는 질감을 남김): 코드로 그린 벡터/그라데이션 그래픽",
                    "The picture is {what} with almost no material texture ({tex:.0%} fine-texture pixels; footage, AI and 3D renders keep fabric / skin / noise texture): vector / gradient graphics drawn by code",
                    what=what, tex=tex))
        graphic = max(graphic, vector)
    # (overlay text is a separate layer, so OCR coverage does not count toward the base)
    photo = 1.0 - graphic
    # fine high-frequency detail on flat ground = small text / UI (screenshots, docs, code cards)
    text_like = _sig((noise - 0.8) / 0.2) * _sig((flat - 0.4) / 0.08)
    # many lines of small OCR text = an interface / document screenshot; the noise cue above misses them on
    # platform transcodes, which smooth glyph edges (RULES["ui_text"])
    ut = RULES["ui_text"]
    small_lines = sum(1 for tr in (text or {}).get("tracks", []) if tr.get("text_height", 1.0) < ut["height"])
    ui_text = _sig((small_lines - ut["mid"]) / ut["width"])
    facts["ui_text"] = round(ui_text, 3)
    if ui_text > 0.5:
        ev.append(T("OCR이 작은 글씨 {n}줄을 읽음: 화면에 UI/문서 캡처가 있음", "OCR reads {n} lines of small text: the frame holds a UI / document screenshot", n=small_lines))
    # background pixels exactly unchanged while something moves = 2D compositing (code/MG)
    rsb = _sig((zero - 0.94) / 0.015) * _sig((0.1 - tnoise) / 0.03)
    facts["graphic_score"] = round(graphic, 3)
    facts["text_like"] = round(text_like, 3)
    facts["static_composite"] = round(rsb, 3)
    if graphic > 0.6:
        ev.append(T("질감이 렌더링 특징을 보임: 평탄 색 블록 {flat:.0%}, 픽셀의 95%가 {pal}가지 색만 사용, 가로세로 직선 모서리 {axis:.0%}",
                    "Rendered texture: {flat:.0%} flat colour blocks, 95% of pixels use only {pal} colours, {axis:.0%} axis-aligned edges", flat=flat, pal=pal, axis=axis))
    elif graphic < 0.35:
        ev.append(T("질감이 사진/영상 특징을 보임: 노이즈 σ={noise:.2f}, 사용 색 {pal}종, 평탄 블록 {flat:.0%}",
                    "Photographic texture: noise σ={noise:.2f}, {pal} colours, {flat:.0%} flat blocks", noise=noise, pal=pal, flat=flat))
    if text_like > 0.6:
        ev.append(T("평탄한 바탕에 작은 고주파 디테일이 많음(작은 글씨/UI): 캡처나 문서 화면처럼 보임",
                    "Dense fine high-frequency detail on a flat background (small text / UI), looks like a screenshot or document"))
    if rsb > 0.6 and family != "frozen":
        ev.append(T("배경 픽셀의 {zero:.0%}가 프레임마다 전혀 변하지 않고 일부 요소만 움직임: 2D 합성/코드 모션 특징",
                    "{zero:.0%} of background pixels never change frame to frame while local elements move: 2D compositing / code-driven motion graphics", zero=zero))

    # ---- frame-rate fingerprints -------------------------------------------------
    pulldown = None
    if 0.12 <= dup <= 0.30 and per in (4, 5, 6) and reg > 0.25:
        pulldown = "24→30"
    elif 0.50 <= dup <= 0.66 and per in (1, 2, 3) and not (fps and fps < 47):
        # 24 -> 60 needs a 60 fps file; in a 30 fps file every other frame repeating is a 15 fps source or a picture
        # that barely moves (a camera filming a still phone screen, eval daihuo #10), not a generator's frame rate
        pulldown = "24→60"
    elif 0.03 <= dup <= 0.10 and per in (5, 6, 7) and reg > 0.25:
        pulldown = "25→30?"
    # platform re-encodes alternate frame quality with their GOP (I/P/B) pattern, which mimics the
    # sharpness rhythm of frame interpolation: only trust this cue on first-generation files
    resampled = (f.get("sharp_alt", 0) > 0.025 or f.get("sharp_period_ac", 0) > 0.45) and not ctx.get("transcoded")
    if resampled and not pulldown and family == "dynamic":
        pulldown = "interpolated"
        ev.append(T("프레임별 선명도가 주기적으로 오르내리지만(주기 {p}프레임, 상관 {ac:.2f}) 반복 프레임은 없음: 프레임 보간/프레임률 변환일 수도, 재압축이 남긴 리듬일 수도 있음(플랫폼 표시를 제거한 재인코딩 파일도 그러함). 이 하나만으로 AI라고 단정할 수 없음",
                    "Per-frame sharpness oscillates periodically (period {p} frames, correlation {ac:.2f}) with no duplicate frames: frame interpolation / rate conversion, or just the rhythm of a re-encode (transcodes whose platform tags were stripped show it too); not enough on its own to call AI",
                    p=f.get('sharp_period'), ac=f.get('sharp_period_ac', 0)))
    facts["pulldown"] = pulldown
    # duplicate-frame pulldown is measured cadence; "interpolated" is only a sharpness rhythm, which any re-encode
    # can fake when the platform tags that would switch it off are gone (re-compressed files, downloads with stripped metadata)
    dup_pd = bool(pulldown) and pulldown != "interpolated"
    # this shot's own cadence: a 30 fps file whose frames never repeat was captured at 30 fps (phones) rather than
    # generated at 24 and pulled up. Per shot, unlike ctx["native30"], so a mixed edit (AI opener + phone footage)
    # keeps the signature on the filmed shots. Platform re-encodes add a GOP sharpness rhythm, so that cue is skipped there.
    facts["native_cadence"] = bool(fps and 29 <= fps <= 31 and no_repeats(f) and not pulldown
                                   and (ctx.get("transcoded") or f.get("sharp_period_ac", 0) < 0.45))
    if dup_pd:
        ev.append(T("반복 프레임이 {pd} 규칙을 보임({dup:.0%}, 주기 {per}): 원본 소재가 24/25fps 후 재인코딩된 것으로, AI 생성 영상, 3D/애니메이션 렌더링, 영화 소재에서 흔함",
                    "Duplicate frames follow a {pd} pattern ({dup:.0%}, period {per}): a 24/25fps source transcoded up, typical of AI-generated video, 3D / animation renders or cinema footage",
                    pd=pulldown, dup=dup, per=per))

    # ---- film / TV footage hints -------------------------------------------------
    # who shot the picture is not in the pixels (a film still is camera footage, an AI drama can look the same):
    # these only say "this may be a clip cut from a film or series", the call is left to an image reader
    hints = film_hints(f, fps, pulldown) if photo > 0.5 and family in ("dynamic", "mostly_static", "planar") else []
    facts["film_hints"] = hints
    if hints:
        ev.append(T("영상물 클립 단서: {h}. 이는 잘라 넣은 영화·드라마 화면일 수 있다는 뜻일 뿐이며, AI 영상이나 직접 찍은 실사와 픽셀로는 구분되지 않으므로 그림 확인이 필요함",
                    "Film / TV footage hints: {h}. They only suggest a clip cut from a film or series; pixels cannot tell it from AI video "
                    "or self-shot footage, an image reader has to confirm", h=join(FILM_HINT_ZH[k] for k in hints)))

    live_hint = 0.0
    live_hint += 1.2 * _sig((noise - 0.9) / 0.2)
    live_hint += 0.6 * _sig((tnoise - 0.8) / 0.15)
    live_hint += 0.3 * _sig((0.5 - zero) / 0.1)
    live_hint += 0.6 * (1.0 if f.get("camera") == "handheld_like" else 0.0)
    live_hint += 0.2 * (1.0 if dup < 0.03 else 0.0)
    live_hint -= (0.9 if dup_pd else 0.3 if pulldown else 0.0)
    # generators emit 24/25/30 fps; a native >=48 fps stream with no duplicated frames was
    # most likely captured by a phone/camera (or screen/game capture)
    native_hfr = bool(fps and fps >= 47 and dup < 0.05 and not pulldown)
    if native_hfr:
        live_hint += 1.0
        ev.append(T("네이티브 {fps:.0f}fps에 반복 프레임이 거의 없음: 생성 모델은 보통 24/30fps를 출력하며, 고프레임 네이티브 소재는 대개 휴대폰/카메라 촬영",
                    "Native {fps:.0f}fps with almost no duplicate frames: generators usually output 24/30fps, native high-frame-rate footage is mostly phone / camera captured", fps=fps))
    facts["native_hfr"] = native_hfr
    cam_tags = bool((provenance or {}).get("hints", {}).get("camera"))
    if cam_tags:
        live_hint += 1.0
        ev.append(T("컨테이너 메타데이터에 촬영 장비 정보(make/model/location)가 있음", "Container metadata carries capture-device tags (make/model/location)"))
    if ctx.get("native30") and no_repeats(f) and not pulldown:
        live_hint += 0.9
        ev.append(T("영상 전체가 네이티브 30fps이고 실사류 샷에 24fps 원본의 반복 프레임이 없음(길이의 {share:.0%}): 휴대폰 직출에서 흔하며 생성 모델은 주로 24fps 출력",
                    "The whole file is native 30fps and photographic shots carry no 24fps-source duplicate frames ({share:.0%} of the duration): typical of straight-from-phone footage, generators mostly output 24fps",
                    share=ctx.get('native30_share', 0)))
    live_hint = min(1.0, max(0.0, live_hint / 2.9))
    gen_tags0 = bool((provenance or {}).get("hints", {}).get("generator"))
    degraded = bool(ctx.get("transcoded") and noise < 0.9)
    facts["transcode_degraded"] = degraded
    if degraded and not pulldown and not gen_tags0 and ctx.get("native30") and facts["native_cadence"] and live_hint < 0.55:
        # the noise is gone but the camera cadence is not: native 30fps file, and this shot has it too
        live_hint = 0.55
        ev.append(T("플랫폼 재인코딩({plat})으로 센서 노이즈가 눌려 사라졌지만, 영상 전체와 이 샷 모두 네이티브 30fps에 24fps 원본의 반복 프레임이 없으므로 휴대폰 실사로 간주",
                    "Platform transcode ({plat}) has compressed the sensor noise away, but the file and this shot are native 30fps with no 24fps-source duplicate frames: counted as phone footage",
                    plat=join(ctx.get("platform", []))))
    elif degraded and not pulldown and not gen_tags0 and live_hint < 0.45:
        # compression erased the sensor noise: its absence no longer argues for AI
        live_hint = 0.45
        ev.append(T("플랫폼 재인코딩({plat})으로 센서 노이즈가 눌려 사라짐: 노이즈 계열 증거는 무효이며, 실사인지 AI인지는 주로 프레임률과 화면 내용으로 판단",
                    "Platform transcode ({plat}) has compressed the sensor noise away: noise cues no longer apply, live action vs AI rests on frame rate and picture content",
                    plat=join(ctx.get("platform", []))))
    if live_hint > 0.6:
        ev.append(T("시간축 노이즈 {tn:.2f}, 픽셀 불변 비율 {zero:.0%}: 센서 노이즈가 있어 실사에 부합",
                    "Temporal noise {tn:.2f}, {zero:.0%} of pixels unchanged frame to frame: sensor noise is present, consistent with live action", tn=tnoise, zero=zero))
    gen_tags = bool((provenance or {}).get("hints", {}).get("generator"))
    if gen_tags:
        ev.append(T("컨테이너 메타데이터에 생성 도구/AIGC 표시가 있음: ", "Container metadata carries a generative tool / AIGC label: ") + ", ".join(provenance["hints"]["generator"][:3]))

    speech = bool((audio or {}).get("speech_likely"))
    if faces > 0.6 and family in ("dynamic", "mostly_static") and f.get("camera") in ("static", "static_with_subject_motion"):
        ev.append(T("샘플 프레임의 {faces:.0%}에 정면 얼굴이 있고 카메라 위치 고정", "{faces:.0%} of sampled frames show a frontal face on a fixed camera", faces=faces)
                  + (T(", 오디오에 사람 목소리 있음", ", voice on the audio track") if speech else ""))

    # ---- assemble scores ---------------------------------------------------------
    s = {k: 0.02 for k in LABELS}
    s["film_footage"] = 0.0  # scored only from film hints below; a floor here would dilute every other label
    if family == "frozen":
        # a frozen *rendered* card is code/template output; a frozen photo/AI picture is a still hold
        screenshot_like = graphic > 0.45 and axis > 0.42 and text_cov > 0.05
        s["static_hold"] += 3.0 * (1 - graphic)
        s["code_render"] += 3.0 * graphic * (0.5 if screenshot_like else 1.0)
        s["screen_capture"] += 3.0 * graphic * (0.6 if screenshot_like else 0.1)
    elif family == "planar":
        s["still_motion"] += 3.0 * kb * (0.35 if pulldown else 1.0)
        if pulldown:
            ev.append(T("하지만 움직임에 24fps 원본의 프레임률 변환 흔적이 있음: 편집 프로그램으로 정지 이미지를 줌한 것이 아니라 생성 영상의 느린 푸시인에 가까움",
                        "But the motion carries 24fps-source frame-rate conversion marks: more likely a slow push-in inside a generated video than an editor's pan/zoom on a still"))
            s["ai_video"] += 1.2
        s["screen_capture"] += 0.5 * graphic * (1 if abs(f.get("zoom_per_s", 0)) < 0.003 else 0.2)  # pure scroll
        s["ai_video"] += 0.3
    elif family == "mostly_static":
        s["code_render"] += 1.6 * graphic * (1 + 0.5 * rsb) * (1 - 0.5 * text_like * _sig((0.12 - f.get("saturation", 0.3)) / 0.04))
        s["screen_capture"] += 1.5 * graphic * text_like * (0.3 + _sig((0.12 - f.get("saturation", 0.3)) / 0.04))
        s["static_hold"] += 0.5 * photo
        s["cg_3d"] += 0.4 * graphic * (1 - text_like) * (1 - 0.8 * max(fine_dark, fine_light, vector))
        s["code_render"] += 1.2 * graphic * max(fine_dark, fine_light, vector)
        s["ai_video"] += 0.8 * photo * (1.4 if dup_pd else 1.0)
        s["live_action"] += 0.3 * photo * live_hint
    else:
        axis_f = 1.2 if axis > 0.38 else 0.8
        # near-grayscale frames built from a handful of colours are UI / documents (white pages, grey
        # cards, dark editors), not shaded 3D renders: shading spreads colours, product 3D is coloured
        ui_gray = _sig((0.04 - f.get("saturation", 0.3)) / 0.01) * _sig((20 - pal) / 3)
        facts["ui_gray"] = round(ui_gray, 3)
        code_cue = max(fine_dark, fine_light, vector)
        s["code_render"] += 1.5 * graphic * (0.3 + 1.2 * rsb + 1.0 * text_like + 0.8 * ui_gray + 1.2 * code_cue) * axis_f
        s["cg_3d"] += 1.5 * graphic * max(0.0, 1.1 - rsb - 0.8 * text_like) * (1 - 0.8 * ui_gray) * (1 - 0.8 * ui_text) * (1 - 0.8 * code_cue)
        s["screen_capture"] += 1.2 * graphic * ui_text
        if ui_gray > 0.5 and graphic > 0.6:
            ev.append(T("화면이 거의 무채색(채도 {sat:.2f})이고 {pal}가지 색만 사용: UI/문서류 평면 화면이며 명암이 있는 3D 렌더링이 아님",
                        "Nearly colourless frame (saturation {sat:.2f}) with only {pal} colours: a flat UI / document picture, not a shaded 3D render",
                        sat=f.get('saturation', 0), pal=pal))
        s["screen_capture"] += 1.2 * graphic * text_like * (0.3 + _sig((0.12 - f.get("saturation", 0.3)) / 0.04))
        s["live_action"] += 1.5 * photo * live_hint
        s["ai_video"] += 1.5 * photo * (1 - live_hint) * (1.4 if dup_pd else 1.0)
        # a talking-head avatar is a fixed frame; a shaking handheld camera argues for a person filming
        moving_cam = RULES["avatar_moving_camera"] if f.get("camera") in ("handheld_like", "smooth_move") else 1.0
        s["avatar"] += 0.6 * photo * (1 if faces > 0.6 else 0.1) * (1.0 if speech else 0.4) * (1 - live_hint) * moving_cam
        if pulldown:
            s["cg_3d"] *= 1.2
    if hints:
        # a runner-up at most: enough to show up in the probabilities, never enough to win on hints alone
        s["film_footage"] += 0.25 * photo * len(hints)
    if gen_tags:
        s["ai_video"] += 1.0
        s["avatar"] += 0.3
    probs = _norm(s)
    facts["live_hint"] = round(live_hint, 3)
    return probs, ev, facts


def image_source_guess(f: dict, facts: dict) -> str:
    if facts.get("graphic_score", 0) > 0.6:
        return "graphic"
    if f.get("axis_edge_ratio", 0) > 0.45 and f.get("noise_sigma", 1) < 0.2:
        return "screenshot"
    return "unknown"  # photo vs AI image needs the VLM


# Labels that answer the same first question ("how was the picture made?") and differ only in subtype.
# Fusion decides the group first, then the subtype inside it: when the tools say "AI video" and an agent says
# "digital avatar", both are votes for "generated" and must not be outvoted by a third source's "live action".
GROUPS = {"ai_video": "generated", "avatar": "generated", "cg_3d": "rendered", "code_render": "rendered", "anim_2d": "rendered",
          "stop_motion": "live_action", "film_footage": "live_action"}


def group_of(label: str) -> str:
    return GROUPS.get(label, label)


def _group_sum(d: dict[str, float]) -> dict[str, float]:
    g: dict[str, float] = {}
    for k, v in d.items():
        g[group_of(k)] = g.get(group_of(k), 0.0) + v
    return g


def _log_pool(det_p: float, vlm_p: float, det_w: float) -> float:
    return math.exp(det_w * 0.6 * math.log(det_p + 1e-4) + VLM_WEIGHT * math.log(vlm_p + 1e-3))


def fuse(det: dict[str, float], vlm: dict[str, float] | None, family: str, majority: str | None = None) -> dict[str, float]:
    """Two stages: which group made the picture (generated / filmed / rendered / screen / still), then which subtype.
    majority: the tools' top label when one of the two image readers backs its group (see pipeline._majority)."""
    if not vlm:
        return det
    vlm = _norm({k: float(vlm.get(k, 0.0)) for k in LABELS})
    # hard temporal constraints: a frozen shot cannot be a generated *video*
    mult = {k: 1.0 for k in LABELS}
    if family == "frozen":
        for k in ("ai_video", "live_action", "avatar", "cg_3d", "still_motion", "anim_2d", "stop_motion", "film_footage"):
            mult[k] = 0.05
    if family == "planar":
        for k in ("live_action", "avatar", "film_footage"):
            mult[k] = 0.2
    # the tools cannot tell film / TV footage from self-shot footage (both are camera pictures), so inside the filmed
    # group their live-action score stands for both and the image reader picks the subtype
    pool_det = dict(det, film_footage=max(det.get("film_footage", 0.0), det.get("live_action", 0.0)))
    sub = {k: _log_pool(pool_det.get(k, 0.0), vlm.get(k, 0.0), DET_WEIGHT[k]) * mult[k] for k in LABELS}
    raw = {k: _log_pool(pool_det.get(k, 0.0), vlm.get(k, 0.0), DET_WEIGHT[k]) for k in LABELS}
    dg, vg = _group_sum(det), _group_sum(vlm)
    members: dict[str, list[str]] = {}
    for k in LABELS:
        members.setdefault(group_of(k), []).append(k)
    out: dict[str, float] = {}
    tools_group, reader_group = max(dg, key=dg.get), max(vg, key=vg.get)
    for g, ks in members.items():
        # the group trusts the tools as much as their favourite member; constraints scale it like its members
        w = DET_WEIGHT[max(ks, key=lambda k: det.get(k, 0.0))]
        cons = sum(sub[k] for k in ks) / (sum(raw[k] for k in ks) or 1e-12)
        gs = _log_pool(dg.get(g, 0.0), vg.get(g, 0.0), w) * cons
        # the tools favoured another group, so their spread inside this one says little: the image reader picks the subtype
        pick = {k: vlm[k] * mult[k] for k in ks} if g == reader_group != tools_group and any(vlm[k] * mult[k] for k in ks) else sub
        inner = sum(pick[k] for k in ks) or 1e-12
        for k in ks:
            out[k] = gs * pick[k] / inner
    # the answer must be one that some source actually backs (top-2 of the deterministic layer
    # or of the model, or a member of the group either one ranks first), not a compromise nobody voted for
    backed = {k for src in (det, vlm) for k, _ in sorted(src.items(), key=lambda kv: -kv[1])[:2]}
    backed |= {k for src in (dg, vg) for k in members[max(src, key=src.get)] if det.get(k, 0.0) + vlm.get(k, 0.0) > 0.05}
    best = max(out, key=out.get)
    if best not in backed:
        for k in out:
            if k not in backed:
                out[k] *= 0.1
    # two of three sources agree on the group: one overconfident model must not outvote them (hard constraints above still apply)
    if majority and out[majority] > 0:
        if max(out, key=out.get) != majority:
            for k in out:
                if k != majority:
                    out[k] = min(out[k], out[majority] * 0.8)
        # and as a group: "AI video" + "avatar" together must not outvote it either
        gm = group_of(majority)
        cap = 0.8 * sum(v for k, v in out.items() if group_of(k) == gm)
        for g, ks in members.items():
            tot = sum(out[k] for k in ks)
            if g != gm and tot > cap:
                for k in ks:
                    out[k] *= cap / tot
    return _norm(out)


def top(probs: dict[str, float]) -> tuple[str, float]:
    k = max(probs, key=probs.get)
    return k, probs[k]


def decide(probs: dict[str, float]) -> tuple[str, float]:
    """Final call, two stages: the group with the most probability (how the picture was made), then its best
    subtype. Confidence is the group's probability: "AI video 35% / avatar 26% / live 38%" is a 61% call
    that the picture was generated."""
    g: dict[str, float] = {}
    for k, p in probs.items():
        g[group_of(k)] = g.get(group_of(k), 0.0) + p
    best = max(g, key=g.get)
    k = max((x for x in probs if group_of(x) == best), key=probs.get)
    return k, g[best]


def overlay_layers(overlay: dict | None, text: dict | None, template: dict | None) -> list[dict]:
    layers: list[dict] = []
    for tr in (text or {}).get("tracks", []):
        if not tr.get("axis_aligned", True) and tr["kind"] != "subtitle":
            continue  # tilted text is probably part of the scene
        layers.append({"kind": tr["kind"], "source": "code_or_editor", "band": tr["band"], "texts": tr["texts"],
                       "changing": tr["changing"], "y_center": tr.get("y_center"), "drift": tr.get("drift")})
    for b in (overlay or {}).get("boxes", []):
        if any(l["band"] == b["band"] and l["kind"] in ("subtitle", "title", "label") for l in layers):
            continue
        layers.append({"kind": "static_graphic", "source": "code_or_editor", "band": b["band"], "bbox": b["bbox"]})
    if template and template.get("frozen_edge_ratio", 0) > 0.25 and template.get("boxes"):
        layers.append({"kind": "layout_template", "source": "code_or_editor", "band": "frame",
                       "coverage": round(template.get("frozen_ratio", 0), 3)})
    return layers


# bases whose picture can carry printed words (packaging, signs, screens in the scene) that OCR also reads
# (a still image is often a screenshot or a poster whose words are its content: left alone)
SCENE_TEXT_BASES = ("live_action", "ai_video", "avatar", "cg_3d", "stop_motion")
SCENE_TEXT_DRIFT = 0.04  # the same words moved more than 4% of the frame: they sit on an object


def _same_words(ocr: str, overlay: str) -> bool:
    a, b = (re.sub(r"\s+", "", x).lower() for x in (ocr, overlay))
    if len(a) < 2 or not b:
        return False
    if a in b or b in a:
        return True
    m = SequenceMatcher(None, a, b, autojunk=False)
    blocks = m.get_matching_blocks()
    # a contiguous run of the same characters, not letters scattered across the line ("Aon" in "GAME CHANGER")
    return max(blk.size for blk in blocks) >= max(2, len(a) // 2) and sum(blk.size for blk in blocks) / len(a) >= 0.6


def drop_scene_text(layers: list[dict], label: str, vlm_overlay: list | None) -> tuple[list[dict], list[str]]:
    """Remove OCR text that belongs to the scene (logos and labels on products, signs) from the overlay layers.
    vlm_overlay: the image reader's list of post-production text (None when it did not answer). It is asked to
    leave out words printed on objects, so OCR tracks it does not mention are scene text.
    Without it, only text that moves with the picture is dropped."""
    if label not in SCENE_TEXT_BASES:
        return layers, []
    keep, dropped = [], []
    for l in layers:
        if not l.get("texts"):
            keep.append(l)
            continue
        if isinstance(vlm_overlay, list):
            said = [t for t in l["texts"] if any(_same_words(t, str(o)) for o in vlm_overlay)]
            scene = not said
            if said and len(said) < len(l["texts"]):  # one track can mix a subtitle with keyboard letters filmed behind it
                dropped.append(dict(l, texts=[t for t in l["texts"] if t not in said]))
                l = dict(l, texts=said)
        else:
            scene = (l.get("drift") or 0.0) > SCENE_TEXT_DRIFT
        (dropped if scene else keep).append(l)
    return keep, list(dict.fromkeys(t for l in dropped for t in l["texts"][:3]))


OVERLAY_KIND_ZH = LangDict({"subtitle": "자막", "title": "제목", "label": "글자 라벨", "static_graphic": "그래픽 패치", "layout_template": "레이아웃 템플릿",
                            "huazi": "꾸밈 글자", "animated_sticker": "움직이는 스티커/GIF", "static_sticker": "정지 스티커", "pip": "화면 속 화면"},
                           en={"subtitle": "subtitles", "title": "title", "label": "text labels", "static_graphic": "static graphics", "layout_template": "layout template",
                               "huazi": "styled text", "animated_sticker": "animated sticker / GIF", "static_sticker": "static sticker", "pip": "picture-in-picture"})


def verdict_text(label: str, image_source: str | None, layers: list[dict]) -> str:
    base = LABEL_ZH[label]
    if label in ("static_hold", "still_motion") and image_source and image_source != "unknown":
        base += T("（{s}）", " ({s})", s=IMAGE_SOURCE_ZH.get(image_source, image_source))
    kinds = []
    for l in layers:
        name = OVERLAY_KIND_ZH.get(l["kind"], l["kind"])
        if name not in kinds:
            kinds.append(name)
    if kinds:
        return T("{base} + 코드/편집 오버레이({kinds})", "{base} + code / editor overlays ({kinds})", base=base, kinds=join(kinds))
    return base
