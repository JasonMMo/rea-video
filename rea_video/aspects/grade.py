"""Colour grade: saturation, contrast, black / white level, warm-cool split; then a named look.

Measured on the whole frame (a grade is applied to the whole picture, not the subject):
  sat          mean saturation of pixels that are not near-black (0-1)
  contrast     standard deviation of L* / 100
  black/white  2nd / 98th percentile of L* (0-100): a lifted black is the "film / faded" look
  shadow_b / highlight_b   Lab b* of the near-neutral pixels in the darkest / brightest 20%: blue shadows + warm
                           highlights = teal-orange (coloured objects are left out so they cannot fake it)
  mean_l, bright_share, dark_share   exposure of the whole frame (high-key / low-key, used by lighting)
  bright_sat, hue_bins     saturation of the bright pixels and how many distinct hues they spread over
                           (several saturated hues in the light = RGB / neon practicals, used by lighting)
Platform transcodes flatten saturation a little and crush blacks; lifted blacks survive them."""
from __future__ import annotations

import cv2
import numpy as np

from ..i18n import T, join, semi

from .base import Aspect, Field, ShotCtx, field_table, filmed_shots, register, weighted_median

MEASURES = ("sat", "contrast", "black", "white", "shadow_b", "highlight_b", "mean_b", "mean_l", "bright_share", "dark_share",
            "bright_sat", "hue_bins")


def _tint(b: np.ndarray, mask: np.ndarray) -> float:
    return float(b[mask].mean()) if mask.sum() > 0.02 * mask.size else 0.0


def frame_grade(bgr: np.ndarray) -> dict:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    L = lab[..., 0] * (100.0 / 255.0)
    b = lab[..., 2] - 128.0
    v, s, h = hsv[..., 2], hsv[..., 1].astype(np.float32) / 255.0, hsv[..., 0]
    lit = v > 40
    lo, hi = np.percentile(L, 20), np.percentile(L, 80)
    # a grade tints the near-neutral pixels; coloured objects (a blue cup in the shadows) would fake a teal-orange split
    # (Lab chroma, not HSV saturation: HSV calls any slightly tinted dark pixel "saturated")
    neutral = np.hypot(lab[..., 1] - 128.0, b) < 20
    out = {"sat": float(s[lit].mean()) if lit.any() else 0.0, "contrast": float(L.std() / 100.0),
           "black": float(np.percentile(L, 2)), "white": float(np.percentile(L, 98)),
           "shadow_b": _tint(b, (L <= lo) & (L > 3) & neutral), "highlight_b": _tint(b, (L >= hi) & neutral), "mean_b": float(b.mean()),
           "mean_l": float(L.mean()), "bright_share": float((L > 80).mean()), "dark_share": float((L < 11).mean()),
           "bright_sat": float(s[v > 150].mean()) if (v > 150).any() else 0.0, "hue_bins": 0}
    vivid = (v > 120) & (s > 0.5)
    if vivid.sum() > 0.01 * vivid.size:
        hist = np.bincount((h[vivid] // 15).ravel(), minlength=12).astype(np.float32)
        out["hue_bins"] = int((hist / hist.sum() > 0.12).sum())
    return out


def measure_frames(frames: list) -> dict:
    per = [frame_grade(f) for f in frames if f is not None]
    if not per:
        return {}
    return {k: round(float(np.median([m[k] for m in per])), 3) for k in MEASURES}


def words(m: dict) -> dict:
    if not m:
        return {}
    sat, con, black = m["sat"], m["contrast"], m["black"]
    sat_w = (T("거의 흑백", "near monochrome") if sat < 0.06 else T("저채도", "low saturation") if sat < 0.2
             else T("고채도", "high saturation") if sat > 0.45 else T("채도 정상", "normal saturation"))
    con_w = T("저대비", "low contrast") if con < 0.16 else T("고대비", "high contrast") if con > 0.28 else T("대비 정상", "normal contrast")
    lifted = black > 12
    split = m["shadow_b"] < -5 and m["highlight_b"] > 8  # strict: dark blue / green objects tint shadows a little too
    warm = m["mean_b"] > 12
    tone = T("따뜻한 편", "warm") if warm else T("차가운 편", "cool") if m["mean_b"] < 2 else T("중성", "neutral")
    if sat < 0.06:
        look = T("흑백", "black and white")
    elif split:
        look = T("틸&오렌지 영화 느낌(암부는 청록, 명부는 따뜻함)", "teal-orange cinematic (teal shadows, warm highlights)")
    elif lifted and m["mean_l"] > 55 and sat < 0.3:
        look = T("일본풍 산뜻함(밝고 저채도, 블랙 리프트)", "airy Japanese-style (bright, low saturation, lifted blacks)")
    elif lifted and warm:
        look = T("빈티지 필름(블랙 리프트, 따뜻한 편)", "vintage film (lifted blacks, warm)")
    elif m["mean_l"] < 35 and sat < 0.3:
        look = T("어두운 저채도(영화 느낌)", "dark and desaturated (cinematic)")
    elif sat > 0.45 and con > 0.2:
        look = T("고채도 선명", "vivid, high saturation")
    else:
        look = T("자연스러움(원색에 가까움)", "natural (close to the original colours)")
    return {"look": look, "saturation": sat_w, "contrast": con_w,
            "black": T("블랙 리프트(뿌연 암부)", "lifted blacks (greyish shadows)") if lifted else T("블랙 레벨 정상", "normal blacks"), "tone": tone}


class Grade(Aspect):
    def __init__(self):
        super().__init__(key="grade", title="색보정", title_en="Grade", shot_fields=[
            Field("color_grade", "색보정 스타일", "색보정 스타일: 자연스러움 / 틸&오렌지 / 일본풍 산뜻함 / 빈티지 필름 / 흑백 / 고채도 / 어두운 톤…, 근거 기재(암부 색, 블랙 레벨, 채도)",
                  prefer="measured", en="colour grade"),
        ], video_fields=[
            Field("grade_overall", "전체 색보정", "영상 전체의 색보정 스타일, LUT / 필터(CapCut 필터, 필름 시뮬레이션) 사용 여부, 구간별 차이", prefer="seen", en="overall grade"),
        ])

    def measure(self, ctx: ShotCtx) -> dict:
        return measure_frames(ctx.frames)

    def interpret(self, shot: dict) -> dict:
        m = ((shot.get("aspects") or {}).get(self.key) or {}).get("measured") or {}
        return words(m)

    def summarize(self, shots: list[dict], b: dict) -> dict:
        main = [r for r in filmed_shots(shots, b)
                if ((r.get("aspects") or {}).get(self.key) or {}).get("measured")]
        if not main:
            return {}
        ms = [(r["aspects"][self.key]["measured"], r["duration"]) for r in main]
        med = {k: weighted_median([(m.get(k), w) for m, w in ms]) for k in MEASURES}
        w = words(med)
        lines = [T("색보정: {l}", "Grade: {l}", l=w["look"]) + semi() + join((w["saturation"], w["contrast"], w["black"], T("전체 {t}", "overall {t}", t=w["tone"])))]
        return {"result": {"look": w["look"].split("（")[0].split(" (")[0]}, "measured": {k: round(v, 3) for k, v in med.items() if v is not None},
                "words": w, "lines": lines, "fields": field_table(self, main, b, {"color_grade": w["look"]})}


register(Grade())
