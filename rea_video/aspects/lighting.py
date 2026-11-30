"""Lighting: where the key light comes from, how strong against the shadow side, how soft, what colour, what else
is lit; then a named set-up with gear to rebuild it.

Measured on the frame's subject (aspects.subject): the face split at the nose, or the in-focus region split at its
centre. In linear light:
  ratio        brighter half / darker half (light ratio; 2:1 = one stop)
  key_side     which half of the picture is brighter
  top_bottom   upper / lower part of the subject (light from above vs from below: screens, desk bounce)
  transition   width of the lit -> shadow ramp across the subject (narrow = hard light); only when ratio >= 1.4
  subject_luma / bg_luma / dark_share / point_lights   exposure, separation, low light, visible lamps
  warmth / bg_warmth   Lab b* of subject and lit background (mixed colour temperatures)
  bg_blur      background sharpness / subject sharpness (shallow depth of field)
The set-up table (SETUPS) maps these to a named set-up; add rows there for new lighting styles. Rim light, catchlight
shape and the actual light source are the image readers' call. Platform transcodes crush shadows: hardness and
fill are the least reliable measurements."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..i18n import T, semi

from .base import (OWN_FILMED, Aspect, Field, ShotCtx, field_table, filmed_shots, mode_seen, register, seen, video_seen,
                   weighted_median, weighted_mode)

MEASURES = ("ratio", "top_bottom", "transition", "subject_luma", "bg_luma", "dark_share", "warmth", "bg_warmth", "bg_blur", "point_lights",
            "bg_std")
OUTDOOR_WORDS = ("야외", "실외", "거리", "길가", "공원", "해변", "모래사장", "산속", "들판", "운동장", "옥상", "户外", "室外", "街", "公园", "海边", "沙滩", "山", "田野", "操场", "天台", "阳台外", "outdoor", "outside", "exterior",
                 "street", "park", "beach", "seaside", "mountain", "field", "rooftop", "playground")
INDOOR_WORDS = ("室内", "실내", "indoor", "interior", "inside")
HARD_TRANSITION = 0.16   # lit -> shadow ramp narrower than this share of the subject = hard light
FROM_BELOW_TB = 0.85     # top / bottom luma below this = lit from below (screen, desk bounce)


def hard_light(m: dict) -> bool:
    return m.get("transition") is not None and m["transition"] <= HARD_TRANSITION


def from_below(m: dict) -> bool:
    return (m.get("top_bottom") or 1.0) < FROM_BELOW_TB


def is_outdoor(location: str | None) -> bool:
    """What an image reader said about the place (either language) names an outdoor spot and not an indoor one."""
    loc = (location or "").lower()
    return bool(loc) and any(k in loc for k in OUTDOOR_WORDS) and not any(k in loc for k in INDOOR_WORDS)


def _lin(gray: np.ndarray) -> np.ndarray:
    return (gray.astype(np.float32) / 255.0) ** 2.2


def _px(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> tuple[int, int, int, int]:
    return max(0, int(x0 * w)), max(0, int(y0 * h)), min(w, int(x1 * w)), min(h, int(y1 * h))


def frame_light(bgr: np.ndarray, subj: dict) -> dict | None:
    """Lighting measurements of one frame around its subject."""
    h, w = bgr.shape[:2]
    bx, by, bw, bh = subj["box"]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lm = subj.get("landmarks")
    if subj["kind"] == "face":  # skin band below the hairline, inside the cheeks; split at the nose
        x0, y0, x1, y1 = _px(bx + 0.12 * bw, by + 0.25 * bh, bx + 0.88 * bw, by + 0.92 * bh, w, h)
        mid = lm[2][0] if lm else bx + bw / 2
        bg_box = (bx - 0.6 * bw, by - 0.4 * bh, bx + 1.6 * bw, 1.0)  # head and shoulders
    else:
        x0, y0, x1, y1 = _px(bx, by, bx + bw, by + bh, w, h)
        mid = bx + bw / 2
        bg_box = (bx - 0.1 * bw, by - 0.1 * bh, bx + 1.1 * bw, by + 1.1 * bh)
    xm = int(mid * w)
    if x1 - x0 < 12 or y1 - y0 < 12 or not (x0 + 4 < xm < x1 - 4):
        return None
    region = gray[y0:y1, x0:x1]
    lmean = float(_lin(gray[y0:y1, x0:xm]).mean()) + 1e-4
    rmean = float(_lin(gray[y0:y1, xm:x1]).mean()) + 1e-4
    ratio = max(lmean, rmean) / min(lmean, rmean)
    key_side = "left" if lmean > rmean else "right"
    top = float(_lin(gray[y0:int(y0 + 0.35 * (y1 - y0)), x0:x1]).mean()) + 1e-4
    bottom = float(_lin(gray[int(y0 + 0.65 * (y1 - y0)):y1, x0:x1]).mean()) + 1e-4
    transition = None
    if ratio >= 1.4:
        prof = _lin(gray[y0 + (y1 - y0) // 4: y0 + 3 * (y1 - y0) // 4, x0:x1]).mean(axis=0)
        k = max(3, (len(prof) // 12) | 1)
        prof = np.convolve(prof, np.ones(k) / k, mode="valid")
        if len(prof) > 8:
            p = prof if key_side == "right" else prof[::-1]  # rise from shadow to lit
            lo, hi = float(np.percentile(p, 10)), float(np.percentile(p, 90))
            if hi - lo > 1e-3:
                transition = max(0, int(np.argmax(p >= lo + 0.8 * (hi - lo))) - int(np.argmax(p >= lo + 0.2 * (hi - lo)))) / len(p)
    mask = np.ones((h, w), bool)
    a0, b0, a1, b1 = _px(*bg_box, w, h)
    mask[b0:b1, a0:a1] = False
    has_bg = mask.mean() > 0.12
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    subj_sharp = float(lap[y0:y1, x0:x1].mean()) + 1e-3
    out = {"ratio": ratio, "key_side": key_side, "top_bottom": top / bottom, "transition": transition,
           "subject_luma": float(np.median(region)), "dark_share": float((gray < 28).mean()),
           "warmth": float(lab[y0:y1, x0:x1, 2].astype(np.float32).mean() - 128),
           "bg_luma": None, "bg_warmth": None, "bg_blur": None, "point_lights": 0, "bg_std": None}
    if has_bg:
        out["bg_luma"] = float(np.median(gray[mask]))
        out["bg_std"] = float(gray[mask].std())  # a seamless backdrop / plain wall is nearly one tone
        out["bg_blur"] = float(lap[mask].mean()) / subj_sharp
        lit_bg = mask & (gray > 50)
        if lit_bg.sum() > 200:
            out["bg_warmth"] = float(lab[..., 2][lit_bg].astype(np.float32).mean() - 128)
        hot = ((gray > 235) & mask).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
        out["point_lights"] = int(sum(1 for i in range(1, n) if 2 <= stats[i, cv2.CC_STAT_AREA] <= 0.004 * h * w))
    return out


def words(m: dict) -> dict:
    """Plain-language reading of measurements (one shot, or a video's medians)."""
    if not m or m.get("ratio") is None:
        return {}
    r, side = m["ratio"], {"left": T("화면 왼쪽", "frame left"), "right": T("화면 오른쪽", "frame right")}.get(m.get("key_side"), "?")
    key = (T("정면(빛이 카메라 방향에서 와서 피사체 양쪽 밝기가 비슷함)", "frontal (from the camera side; both sides of the subject about equally bright)") if r < 1.35
           else (T("{side} 앞쪽", "{side}, three-quarter front", side=side) if r < 2.5 else T("{side}(측면광)", "{side} (side light)", side=side)))
    tb = m.get("top_bottom") or 1.0
    vert = (T("아래에서 위로(화면/책상 반사광/낮은 위치 광원)", "from below (screen / desk bounce / low source)") if from_below(m)
            else (T("위에서 아래로(천장등/가로등/높은 위치 광원)", "from above (ceiling light / street lamp / high source)") if tb > 1.35 else T("피사체와 같은 높이", "at subject height")))
    tr = m.get("transition")
    quality = ((T("연질광(명암 경계가 거의 없음)", "soft light (almost no lit / shadow edge)") if r < 1.35 else T("판단 불가", "unclear")) if tr is None
               else T("연질광(명암 전환이 넓음)", "soft light (wide lit-to-shadow ramp)") if tr >= 0.32
               else T("경질광(명암 경계가 뚜렷)", "hard light (sharp shadow edge)") if hard_light(m) else T("중간 연질", "medium-soft"))
    warm = m.get("warmth") or 0.0
    ct = (T("따뜻한 편(약 3000–4000K)", "warm (about 3000–4000K)") if warm > 14
          else (T("차가운 편(주광/쿨화이트 LED)", "cool (daylight / cool-white LED)") if warm < 4 else T("중성(약 5000K)", "neutral (about 5000K)")))
    blur = m.get("bg_blur")
    depth = None if blur is None else (T("배경이 뚜렷하게 흐림(얕은 심도/인물 모드)", "background clearly blurred (shallow depth of field / portrait mode)") if blur < 0.45
                                       else T("배경이 약간 흐림", "background slightly soft") if blur < 0.8 else T("배경이 선명", "background sharp"))
    sep = None
    if m.get("bg_luma") is not None and m.get("subject_luma") is not None:
        d = m["subject_luma"] - m["bg_luma"]
        sep = (T("피사체가 배경보다 밝음", "subject brighter than background") if d > 25
               else (T("배경이 피사체보다 밝음(역광/배경 조명이 더 밝음)", "background brighter than subject (backlit / background lights brighter)") if d < -25
                     else T("피사체와 배경 밝기가 비슷", "subject and background about equally bright")))
    low = (m.get("subject_luma", 255) < 95 and (m.get("dark_share") or 0) > 0.25) or (m.get("bg_luma") is not None and m["bg_luma"] < 35)
    return {"key_direction": key, "vertical": vert,
            "ratio": T("약 {r:.1f}:1({st:.1f}스톱 차이)", "about {r:.1f}:1 ({st:.1f} stops)", r=r, st=math.log2(max(r, 1.0))),
            "quality": quality, "color_temp": ct, "depth": depth, "separation": sep, "low_light": bool(low),
            "mixed_color": m.get("bg_warmth") is not None and abs(m["bg_warmth"] - warm) > 10,
            "point_lights": int(m.get("point_lights") or 0)}


# Lighting set-ups, first match wins. `when(m, w)` gets the measurements and their reading.
# gear: per subject kind ("face" = people, "other" = desk / product / hands). name_en / detail_en / gear_en: English report.
SETUPS = [
    # ---- outdoor (needs an image reader to say "outdoor"; pixels cannot tell a window from the sky)
    {"key": "outdoor_backlit", "name": "야외 역광(태양이나 밝은 하늘이 피사체 뒤)", "name_en": "outdoor backlight (sun or bright sky behind the subject)",
     "when": lambda m, w: w.get("outdoor") and not w["low_light"] and m.get("bg_luma") is not None and m["bg_luma"] - m.get("subject_luma", 0) > 25,
     "detail": "태양이 피사체 뒤나 측후방에 있어 머리카락과 어깨에 밝은 테두리가 생기고 얼굴은 하늘과 지면 반사광으로 밝아짐; 흔히 일출·일몰 전후 촬영(골든 아워)",
     "detail_en": "sun behind or behind-and-beside the subject, rim on hair and shoulders, face lit by sky and ground bounce; usually shot around sunrise / sunset (golden hour)",
     "gear": {"face": ["해가 낮은 저녁에 태양을 등지고 촬영", "정면에서 반사판(금색이 더 따뜻함)이나 보조광으로 얼굴을 밝힘", "노출은 얼굴 기준, 하늘은 약간 날아가도 됨"],
              "other": ["물건을 역광에 두면 가장자리가 빛남", "정면은 흰 카드/반사판으로 보광"]},
     "gear_en": {"face": ["shoot when the sun is low, subject with their back to it", "bounce board (gold for warmth) or a fill light from the front to lift the face",
                          "expose for the face; let the sky clip a little"],
                 "other": ["place the object against the light so its edges get a rim", "white card / bounce board as fill from the front"]}},
    {"key": "outdoor_sun", "name": "야외 직사광(경질광)", "name_en": "outdoor direct sun (hard light)",
     "when": lambda m, w: w.get("outdoor") and not w["low_light"] and (m["ratio"] >= 2.0 or hard_light(m)),
     "detail": "맑은 날 햇빛이 피사체에 직접 닿아 그림자 경계가 뚜렷하고 대비가 큼",
     "detail_en": "direct sun on the subject: sharp shadow edges, high contrast",
     "gear": {"face": ["태양을 인물 앞쪽 측면 45°에 두고 정오의 머리 위 빛은 피함", "암부는 반사판으로 보광하거나 반사되는 밝은 벽 옆에 서서 촬영"],
              "other": ["햇빛이 비스듬할 때 촬영하면 그림자가 길고 질감이 살아남", "암부는 흰 카드로 보광"]},
     "gear_en": {"face": ["put the sun 45° to the front-side of the subject; avoid midday top light", "fill the shadow side with a bounce board, or stand next to a light-coloured wall"],
                 "other": ["shoot with the sun low and raking: longer shadows, more texture", "white card to fill the shadows"]}},
    {"key": "outdoor_soft", "name": "야외 흐린 날/그늘의 연질광", "name_en": "outdoor soft light (overcast / open shade)",
     "when": lambda m, w: w.get("outdoor") and not w["low_light"],
     "detail": "흐린 날이나 건물 그늘에 서면 하늘이 거대한 소프트 라이트가 되어 강한 그림자가 거의 없음",
     "detail_en": "overcast sky or the shade of a building: the sky is one huge soft source, almost no hard shadows",
     "gear": {"face": ["흐린 날이나 건물 그늘을 찾아 트인 하늘을 향함", "선택: 아래에서 반사판으로 캐치라이트 추가"],
              "other": ["그늘에 두고 트인 하늘을 향하게 함", "흰 스티로폼 반사판으로 암부를 밝힘"]},
     "gear_en": {"face": ["overcast day or open shade next to a building, subject facing the open sky", "optional: bounce board from below for a little catchlight"],
                 "other": ["place it in the shade facing the open sky", "white foam board to bounce light into the shadows"]}},
    # ---- studio looks
    {"key": "low_key", "name": "로우키(피사체만 조명하고 배경은 검게)", "name_en": "low key (subject lit on its own, background held black)",
     "when": lambda m, w: (m.get("bg_luma") is not None and m["bg_luma"] < 22 and not m.get("point_lights")
                           and m.get("subject_luma", 0) >= 100 and (m.get("dark_share") or 0) > 0.4),
     "detail": "좁게 제어한 주광 하나로 피사체만 비추고 배경은 조명 없이 완전한 검정, 극적인 느낌",
     "detail_en": "one tightly controlled key lights only the subject; the background gets no light and stays black; dramatic",
     "gear": {"face": ["LED + 허니콤/스누트를 단 소프트박스 하나를 앞쪽 측면에서 비춤", "배경은 검은 천을 쓰거나 벽에서 떨어지고, 보광하지 않음", "선택: 뒤에 약한 윤곽광 추가"],
              "other": ["검은 배경 천 + 스누트 단 조명 하나를 옆 위에서 물건에 비춤", "검은 카드로 배경에 새는 빛을 차단"]},
     "gear_en": {"face": ["one LED with a gridded softbox / snoot, from the front-side", "black backdrop or keep well away from the wall; no fill", "optional: a weak rim light from behind"],
                 "other": ["black backdrop + one snooted light on the object from high side", "black card to flag light spilling onto the background"]}},
    {"key": "high_key", "name": "하이키(전체가 밝고 암부가 거의 없음)", "name_en": "high key (bright overall, almost no shadows)",
     "when": lambda m, w: (w.get("g") or {}).get("mean_l", 0) > 68 and ((w.get("g") or {}).get("dark_share") or 0) < 0.02 and m["ratio"] < 1.6,
     "detail": "피사체와 배경 모두 밝게, 흰색이나 밝은 배경, 그림자는 보광으로 거의 지움; 뷰티, 상품, 산뜻한 스타일에 흔함",
     "detail_en": "subject and background both lit bright, white or pale background, shadows filled almost away; common in beauty, product and airy looks",
     "gear": {"face": ["큰 소프트박스 두 개를 인물 양쪽 45°에, 하나를 더해 흰 배경을 밝힘", "또는 낮에 큰 창 + 흰 벽, 노출을 약간 올림"],
              "other": ["흰 무봉 배경지 + 양쪽 소프트박스 + 배경용 조명 하나", "흰 스티로폼으로 물건을 둘러 보광"]},
     "gear_en": {"face": ["two large softboxes at 45° either side, plus one light on the white background", "or a big window by day + white wall, exposed a touch bright"],
                 "other": ["white seamless paper + softboxes both sides + one light on the background", "white foam boards around the object as fill"]}},
    {"key": "colored_ambient", "name": "컬러 분위기광(RGB 조명 / 네온)", "name_en": "coloured ambient light (RGB lights / neon)",
     "when": lambda m, w: ((w.get("g") or {}).get("bright_sat", 0) > 0.5 and ((w.get("g") or {}).get("hue_bins") or 0) >= 2
                           and not w["low_light"]),
     "detail": "화면의 빛에 뚜렷한 색(청보라, 분홍 등)이 있음: 보통 RGB 조명띠, 컬러 보조광, 네온 간판이며 피사체가 두 색을 양쪽에서 받기도 함",
     "detail_en": "the light carries strong colour (blue-purple, pink ...), usually RGB strips, coloured fill lights or neon signs; the subject may be cross-lit in two colours",
     "gear": {"face": ["주광은 여전히 백색 소프트박스로 얼굴을 비춰 피부색이 이상해지지 않게 함", "배경이나 측후방에 RGB 조명봉 / 조명띠를 두고 대비색 두 가지(파랑 + 분홍, 청록 + 주황) 선택"],
              "other": ["RGB 조명 두 개로 좌우에서 다른 색을 비춤", "배경 벽을 조명띠로 그라데이션 워시"]},
     "gear_en": {"face": ["keep a white softbox as the key on the face so skin stays natural", "RGB tubes / strips behind or to the back-side, two contrasting colours (blue + pink, teal + orange)"],
                 "other": ["two RGB lights from left and right in different colours", "LED strip to wash the back wall in a gradient"]}},
    {"key": "product_still", "name": "제품 정물 조명(무봉 배경)", "name_en": "product still-life lighting (seamless background)",
     "when": lambda m, w: (w.get("subject_kind") == "other" and m.get("bg_std") is not None and m["bg_std"] < 12
                           and not w["low_light"]),
     "detail": "물건을 깨끗한 단색 배경에 두며 배경에 무늬가 거의 없고, 빛이 위나 양쪽에서 부드럽게 감쌈",
     "detail_en": "object on a clean plain background with almost no texture; soft light wraps it from above or both sides",
     "gear": {"other": ["정물대나 무봉 배경지(흰색/회색/컬러)", "위에 큰 소프트박스 하나, 양쪽에 하나씩 또는 흰 카드", "광택 물건(유리, 금속, 휴대폰)은 확산천으로 둘러 조명과 사람이 비치지 않게 함"],
              "face": ["단색 배경지 + 양쪽 소프트박스", "사람은 배경에서 1m 이상 떨어져 그림자가 배경에 지지 않게 함"]},
     "gear_en": {"other": ["shooting table or seamless paper (white / grey / coloured)", "one large softbox overhead, one each side or white cards",
                           "tent glossy objects (glass, metal, phones) in diffusion so the lights and you do not reflect"],
                 "face": ["plain paper backdrop + softboxes both sides", "subject at least 1 m from the backdrop so no shadow lands on it"]}},
    # ---- the original set-ups
    {"key": "ambient_low_light", "name": "야경/약광 환경광, 전용 보광 없음", "name_en": "night / low-light ambient, no dedicated fill",
     "when": lambda m, w: w["low_light"],
     "detail": "주광이 환경에서 옴(가로등, 간판, 실내 천장등, 화면), 피사체가 어두운 편이며 대비는 환경이 결정",
     "detail_en": "the key is whatever is there (street lamps, signs, ceiling lights, screens); the subject sits dark and contrast is set by the surroundings",
     "gear": {"face": ["휴대폰 야간/인물 모드, 가로등이나 간판을 주광 삼아 조명 비스듬한 아래에 섬", "더 깔끔하게: 렌즈 옆에 저휘도 따뜻한 LED 소형등(3200K) 추가"],
              "other": ["스탠드/분위기 조명이 있는 곳을 찾아 물건을 조명 아래에 둠", "더 깔끔하게: 저휘도 LED 소형등으로 옆 위에서 물건을 비춤"]},
     "gear_en": {"face": ["phone night / portrait mode; use a street lamp or sign as the key, subject just off-axis below it",
                          "for a cleaner picture: a small dim warm LED (3200K) next to the lens"],
                 "other": ["find a spot with a desk lamp / mood light and put the object under it", "for a cleaner picture: a small dim LED from high side on the object"]}},
    {"key": "back_lit", "name": "역광/배경이 피사체보다 밝음", "name_en": "backlit / background brighter than subject",
     "when": lambda m, w: m.get("bg_luma") is not None and m["bg_luma"] - m.get("subject_luma", 0) > 40,
     "detail": "배경(창, 하늘, 밝은 벽)이 피사체보다 밝고 피사체는 반사광이나 노출 보정에 의존",
     "detail_en": "the background (window, sky, bright wall) is brighter than the subject, which relies on bounce or exposure compensation",
     "gear": {"face": ["창을 등지고 앉거나 렌즈 쪽에 반사판/보조광을 두어 얼굴을 밝힘"], "other": ["물건은 창을 등지게 두고 정면에 반사판이나 흰 카드로 보광"]},
     "gear_en": {"face": ["sit with your back to the window, with a bounce board / fill light at the camera to lift the face"],
                 "other": ["object with its back to the window, bounce board or white card as fill from the front"]}},
    {"key": "soft_front", "name": "정면 연질광(평면광)", "name_en": "soft frontal light (flat light)",
     "when": lambda m, w: m["ratio"] < 1.35,
     "detail": "넓은 면의 빛이 렌즈 방향에서 와 피사체에 그림자가 거의 없음: 창을 마주 보거나, 링 라이트, 또는 렌즈 뒤에 큰 소프트박스",
     "detail_en": "a large source from the camera side, almost no shadow on the subject: facing a window, a ring light, or a big softbox behind the camera",
     "gear": {"face": ["링 라이트(18인치)나 확산 커버가 있는 LED 패널을 휴대폰 바로 뒤 약간 높은 곳에", "또는 낮에 창을 마주 보고, 창이 렌즈 뒤에 오게 함"],
              "other": ["책상 바로 위/렌즈 뒤에 큰 소프트 라이트 하나(또는 좌우 대칭 45°로 두 개)", "흰 책상이나 흰 카드 반사로 그림자가 옅어짐"]},
     "gear_en": {"face": ["18-inch ring light or a diffused LED panel just behind and above the phone", "or face a window by day, window behind the camera"],
                 "other": ["one large soft light straight above the desk / behind the camera (or two, symmetrical at 45°)", "white desk or white cards to bounce; shadows go lighter"]}},
    {"key": "key_fill", "name": "앞쪽 측면 주광 + 보광(표준 조명)", "name_en": "three-quarter key + fill (standard set-up)",
     "when": lambda m, w: m["ratio"] < 2.5,
     "detail": "주광은 피사체 한쪽 비스듬한 앞, 다른 쪽에서 보광이나 반사판으로 그림자를 밝힘",
     "detail_en": "key from the front-side of the subject, fill light or bounce board on the other side lifting the shadows",
     "gear": {"face": ["주광: LED + 소프트박스/우산, 인물 45° 앞쪽 측면, 눈보다 약간 높게", "보광: 반대쪽 반사판이나 저휘도 소형등", "선택: 뒤에 윤곽광 추가"],
              "other": ["주광: LED + 소프트박스를 책상 한쪽 45° 비스듬한 위에서", "반대쪽 흰 카드/반사판 보광", "선택: 뒤에 윤곽광 하나로 테두리 표현"]},
     "gear_en": {"face": ["key: LED + softbox / umbrella, 45° to the front-side, a little above eye level", "fill: bounce board or a small dim light on the other side",
                          "optional: a rim light from behind"],
                 "other": ["key: LED + softbox from 45° high on one side of the desk", "white card / bounce board as fill on the other side", "optional: a rim light from behind for edge"]}},
    {"key": "hard_side", "name": "한쪽 주광, 보광이 아주 약함(명암 대비 강함)", "name_en": "single side key, very little fill (high contrast)",
     "when": lambda m, w: True,
     "detail": "주광이 한쪽에 있고 반대쪽은 뚜렷하게 어두움, 렘브란트 조명/측면광에 가까움",
     "detail_en": "key on one side, the other side falls off clearly; close to Rembrandt / side light",
     "gear": {"face": ["LED + 소프트박스 하나를 인물 측면 60–90°에", "보광하지 않거나 검은 깃발로 반대쪽을 어둡게"],
              "other": ["조명 하나를 옆 낮은 각도에서 비춰 긴 그림자를 만듦", "반대쪽은 보광하지 않거나 검은 카드로 빛 흡수"]},
     "gear_en": {"face": ["one LED + softbox at 60–90° to the side of the subject", "no fill, or a black flag to darken the other side"],
                 "other": ["one light from the side at a low angle for long shadows", "no fill on the other side, or black card to soak up bounce"]}},
]


def setup_for(m: dict, w: dict, subject_kind: str = "face", location: str | None = None, grade: dict | None = None) -> dict:
    """location: what an image reader said about the place ("야외 낮 길가"); grade: the grade aspect's measurements."""
    if not w:
        return {}
    ctx = {**w, "outdoor": is_outdoor(location), "g": grade or {}, "subject_kind": subject_kind}
    s = next(s for s in SETUPS if s["when"](m, ctx))
    notes = []
    g = grade or {}
    if s["key"] == "ambient_low_light" and g.get("bright_sat", 0) > 0.5 and (g.get("hue_bins") or 0) >= 2:
        notes.append(T("어두운 곳의 빛에 뚜렷한 색: 네온 간판이나 RGB 분위기 조명", "the light in the dark carries strong colour: neon signs or RGB mood lights"))
    if from_below(m):
        notes.append(T("피사체 아래쪽이 밝은 편: 아래에서 오는 빛(화면, 책상 반사)일 수 있음", "lower half of the subject is brighter: likely light from below (screen, desk bounce)"))
    if w["mixed_color"]:
        notes.append(T("피사체와 배경의 색온도가 다름: 혼합 광원(예: 따뜻한 조명 + 차가운 창빛/화면)",
                       "subject and background differ in colour temperature: mixed sources (e.g. warm lamp + cool window light / screen)"))
    if w.get("depth"):
        notes.append(w["depth"])
    kind = "face" if subject_kind == "face" else "other"
    gear_en = (s.get("gear_en") or {}).get(kind) or s["gear"][kind]
    return {"key": s["key"], "name": T(s["name"], s.get("name_en")), "detail": T(s["detail"], s.get("detail_en")), "notes": notes,
            "gear": [T(z, e) for z, e in zip(s["gear"][kind], gear_en)]}


class Lighting(Aspect):
    def __init__(self):
        super().__init__(key="lighting", title="조명", title_en="Lighting", shot_fields=[
            Field("location", "장면", "실내|야외; 낮|밤; 구체적 장면(침실/사무실/책상/길가/차 안…)", prefer="seen", en="location"),
            Field("key_light", "주광", "주광의 방향과 높이(예: 화면 왼쪽 앞 45° 약간 높게) 및 광원(창/링 라이트/소프트박스/스탠드/가로등/화면/천장등)", prefer="seen", en="key light"),
            Field("light_quality", "연질·경질", "연질광|경질광|혼합, 근거(그림자 경계, 투영)", en="soft / hard"),
            Field("fill_light", "보광", "보광/반사판 유무, 암부가 얼마나 어두운지", prefer="seen", en="fill"),
            Field("rim_light", "윤곽광", "윤곽광/배경 조명 유무(머리카락, 어깨, 물체 가장자리의 밝은 테두리)", prefer="seen", en="rim / backlight"),
            Field("catchlight", "캐치라이트", "캐치라이트 모양(사각 = 소프트박스/창, 고리 = 링 라이트, 점 = 소형등/가로등, 없음); 얼굴이 없으면 해당 없음", prefer="seen", en="catchlight"),
            Field("practicals", "보이는 광원", "화면에 보이는 광원(스탠드, 조명띠, 가로등, 간판, 화면)", prefer="seen", en="practicals"),
            Field("color_temp", "색온도", "따뜻함|중성|차가움|혼합(피사체와 배경 색온도가 다른지)", en="colour temperature"),
            Field("lighting_setup", "조명 방안", "한 문장 조명 방안(예: 링 라이트 정면 평면광 + 따뜻한 배경 조명; 소프트박스 두 개로 45°에서 책상 협공)", prefer="seen", en="lighting set-up"),
        ], video_fields=[
            Field("lighting_overall", "전체 조명", "영상 전체의 조명 방안: 주광, 보광, 윤곽광, 환경광, 색온도; 장면이 다르면 따로 작성", prefer="seen", en="overall lighting"),
        ])

    def measure(self, ctx: ShotCtx) -> dict:
        per, kinds = [], []
        for f, s in zip(ctx.frames, ctx.subjects):
            if s and s["kind"] != "frame":
                m = frame_light(f, s)
                if m:
                    per.append(m)
                    kinds.append(s["kind"])
        if not per:
            return {}
        out = {"subject": max(dict.fromkeys(kinds), key=kinds.count), "frames": len(per)}
        for k in MEASURES:
            vals = [m[k] for m in per if m.get(k) is not None]
            if vals:
                out[k] = round(float(np.median(vals)), 3)
        sides = [m["key_side"] for m in per]
        out["key_side"] = max(dict.fromkeys(sides), key=sides.count)
        return out

    def interpret(self, shot: dict) -> dict:
        m = ((shot.get("aspects") or {}).get(self.key) or {}).get("measured") or {}
        w = words(m)
        if not w:
            return {}
        loc = seen(shot, self.key, "location")
        g = ((shot.get("aspects") or {}).get("grade") or {}).get("measured")
        st = setup_for(m, w, m.get("subject", "face"), loc.get("agent") or loc.get("vlm"), g)
        return {**w, "setup": st.get("key"), "setup_name": st.get("name")}

    def summarize(self, shots: list[dict], b: dict) -> dict:
        own = [r for r in shots if r["base"]["label"] in OWN_FILMED]
        pool = filmed_shots(shots, b)
        main = [r for r in pool if ((r.get("aspects") or {}).get(self.key) or {}).get("measured", {}).get("ratio") is not None]
        if not main:
            return {}
        ms = [(r["aspects"][self.key]["measured"], r["duration"]) for r in main]
        med = {k: weighted_median([(m.get(k), w) for m, w in ms]) for k in MEASURES}
        med["key_side"], _ = weighted_mode([(m.get("key_side"), w) for m, w in ms])
        kind, _ = weighted_mode([(m.get("subject"), w) for m, w in ms])
        w = words(med)
        loc = {**mode_seen(main, self.key, "location"), **video_seen(b, self.key, "location")}
        gm = [(((r.get("aspects") or {}).get("grade") or {}).get("measured") or {}, r["duration"]) for r in main]
        g = {k: weighted_median([(x.get(k), d) for x, d in gm]) for k in ("mean_l", "dark_share", "bright_sat", "hue_bins")}
        st = setup_for(med, w, kind or "face", loc.get("agent") or loc.get("vlm"), {k: v for k, v in g.items() if v is not None})
        lines = [T("조명: {n}. 주광 {k}, {v}; 광비 {r}; {q}; 색온도 {c}", "Lighting: {n}. Key light {k}, {v}; lighting ratio {r}; {q}; colour temperature {c}",
                   n=st["name"], k=w["key_direction"], v=w["vertical"], r=w["ratio"], q=w["quality"], c=w["color_temp"])
                 + (semi() + semi().join(st["notes"]) if st.get("notes") else "")]
        if not own:
            lines.append(T("(원본이 실사가 아님: 위 내용은 화면의 빛에서 실기 촬영 조명 방안을 역추정한 것)",
                           "(source is not live footage: lighting setup translated from the picture for a live shoot)"))
        return {"result": {"setup": st["key"]}, "measured": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in med.items()},
                "words": w, "setup": st, "filmed": True, "lines": lines,
                "fields": field_table(self, main, b, {"light_quality": w["quality"], "color_temp": w["color_temp"]})}


register(Lighting())
