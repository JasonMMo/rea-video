"""대사 한 줄 한 줄이 어떻게 말해졌는지 측정합니다: 말 속도, 음높이 변화, 다른 대사 대비 크기, 직전 멈춤, 음성 인식기가 들은 감정.

읽는 사람이 「급하게」「웃으며」라고 적는 것은 추측이며, TTS 음성에는 따를 수 있는 숫자(속도, 멈출 곳, 어느 대사가 더 크고 높은지)가 필요합니다. 음높이와 크기는 분리한 보컬 트랙에서만 측정합니다: 목소리 밑에 음악이 있으면 음높이와 레벨이 틀립니다. 속도와 멈춤은 대사 타이밍에서 나오므로 믹스에서도 유효합니다.
"""
from __future__ import annotations

import re

import numpy as np

from .i18n import LangDict, T

FRAME_S, HOP_S = 0.04, 0.02
SLOW, FAST = {"zh": 3.5, "en": 2.0}, {"zh": 6.5, "en": 3.3}  # characters / words per second
FLAT_ST, WIDE_ST = 2.5, 10.0  # pitch spread inside a line (10th to 90th percentile, semitones); voiced cartoons sit at 8-11
SPREAD_ST = 3.0  # spread against the median line: what sets one line apart in an already lively voice
LOUD_DB, HIGH_ST, PAUSE_S = 4.0, 2.0, 0.6  # against the median line (same speaker for pitch)
EMOTION = LangDict({"happy": "기쁨", "sad": "슬픔", "angry": "화남", "fearful": "두려움", "surprised": "놀람", "disgusted": "혐오"},
                   en={"happy": "happy", "sad": "sad", "angry": "angry", "fearful": "fearful", "surprised": "surprised",
                       "disgusted": "disgusted"})
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def emotion_tag(raw) -> str:
    """SenseVoice's emotion token ("<|HAPPY|>") to a key of EMOTION; neutral and unknown give ""."""
    s = str(raw or "").strip("<|>").lower()
    return s if s in EMOTION else ""


EVENTS = {"laughter": "laughter", "applause": "applause", "cry": "cry"}


def event_tag(raw) -> str:
    """SenseVoice's sound-event token ("<|Laughter|>") to laughter / applause / cry; speech, BGM and unknown give ""."""
    return EVENTS.get(str(raw or "").strip("<|>").lower(), "")


def units(text: str) -> tuple[int, str]:
    """Spoken units in a line: characters for CJK text, words otherwise."""
    n = len(_CJK.findall(text or ""))
    if n:
        return n, "zh"
    return len(re.findall(r"[A-Za-z0-9']+", text or "")), "en"


def _frames(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Per frame (pitch in Hz or 0, level in dB)."""
    n, h = int(FRAME_S * sr), int(HOP_S * sr)
    lo, hi = int(sr / 400), int(sr / 70)
    f0, db = [], []
    for s in range(0, max(0, len(x) - n), h):
        seg = x[s:s + n] - x[s:s + n].mean()
        rms = float(np.sqrt(np.mean(seg ** 2)))
        db.append(20 * np.log10(rms + 1e-9))
        ac = np.correlate(seg, seg, "full")[n - 1:]
        if rms < 0.01 or ac[0] <= 0 or hi >= len(ac):
            f0.append(0.0)
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        f0.append(sr / lag if ac[lag] / ac[0] > 0.45 else 0.0)
    return np.array(f0), np.array(db)


def measure(x: np.ndarray | None, sr: int, lines: list[dict], pitch: bool = True) -> list[dict]:
    """One dict per line: rate (+unit), pause before, and with pitch=True (a clean vocal track) the pitch, its
    spread and the level, each also relative to the other lines. Lines without times give {}."""
    out: list[dict] = []
    prev_end = None
    for ln in lines:
        a, z = ln.get("start"), ln.get("end")
        if not isinstance(a, (int, float)) or not isinstance(z, (int, float)) or z - a < 0.3:
            out.append({})
            continue
        n, unit = units(ln.get("text") or "")
        m: dict = {"unit": unit}
        if n:
            m["rate"] = round(n / (z - a), 1)
        if prev_end is not None and a - prev_end >= PAUSE_S:
            m["pause_before"] = round(a - prev_end, 1)
        prev_end = z
        if pitch and x is not None:
            f0, db = _frames(x[int(a * sr):int(z * sr)], sr)
            voiced = f0[f0 > 0]
            if len(voiced) >= 8:
                p10, p50, p90 = np.percentile(voiced, [10, 50, 90])
                m.update(f0_hz=round(float(p50), 1), range_st=round(float(12 * np.log2(p90 / p10)), 1))
            if len(db):
                m["level_db"] = round(float(np.percentile(db, 75)), 1)
        out.append(m)
    _relative(out, lines)
    return out


def _relative(ms: list[dict], lines: list[dict]) -> None:
    """Level against the median line, pitch against the median line of the same speaker (three lines or more)."""
    lv = [m["level_db"] for m in ms if "level_db" in m]
    if len(lv) >= 3:
        med = float(np.median(lv))
        for m in ms:
            if "level_db" in m:
                m["level_rel"] = round(m["level_db"] - med, 1)
    sp = [m["range_st"] for m in ms if "range_st" in m]
    if len(sp) >= 3:
        med = float(np.median(sp))
        for m in ms:
            if "range_st" in m:
                m["range_rel_st"] = round(m["range_st"] - med, 1)
    by: dict[str, list[float]] = {}
    for m, ln in zip(ms, lines):
        if "f0_hz" in m:
            by.setdefault(str(ln.get("speaker") or ""), []).append(m["f0_hz"])
    for m, ln in zip(ms, lines):
        hz = by.get(str(ln.get("speaker") or ""), [])
        if "f0_hz" in m and len(hz) >= 3:
            m["pitch_rel_st"] = round(float(12 * np.log2(m["f0_hz"] / np.median(hz))), 1)


def describe(m: dict | None, emotion: str = "", pause: bool = True) -> str:
    """전달 방식을 몇 마디로 정리: "실측: 말 빠름(6.8 글자/초), 음높이 변화 큼, 직전 0.8초 멈춤; 음성 모델에는 기쁨 쪽으로 들림".
    음성에 항상 필요한 속도를 빼면 두드러지는 것만 적습니다."""
    m = m or {}
    bits = []
    if m.get("rate"):
        u = m.get("unit", "zh")
        speed = (T("빠름", "fast") if m["rate"] > FAST[u] else T("느림", "slow") if m["rate"] < SLOW[u] else T("보통", "normal"))
        bits.append(T("말 속도 {s}({r} 글자/초)", "rate {s} ({r} words/s)", s=speed, r=m["rate"]) if u == "zh"
                    else T("말 속도 {s}({r} 단어/초)", "rate {s} ({r} words/s)", s=speed, r=m["rate"]))
    if "range_st" in m:
        if m["range_st"] >= WIDE_ST:
            bits.append(T("음높이 변화 큼", "wide pitch movement"))
        elif m["range_st"] <= FLAT_ST:
            bits.append(T("음높이 평탄", "flat pitch"))
        elif m.get("range_rel_st", 0) >= SPREAD_ST:
            bits.append(T("다른 대사보다 변화 큼", "more pitch movement than the other lines"))
        elif m.get("range_rel_st", 0) <= -SPREAD_ST:
            bits.append(T("다른 대사보다 평탄", "flatter than the other lines"))
    if m.get("pitch_rel_st", 0) >= HIGH_ST:
        bits.append(T("이 화자의 다른 대사보다 높음", "higher than this speaker's other lines"))
    elif m.get("pitch_rel_st", 0) <= -HIGH_ST:
        bits.append(T("이 화자의 다른 대사보다 낮음", "lower than this speaker's other lines"))
    if m.get("level_rel", 0) >= LOUD_DB:
        bits.append(T("다른 대사보다 큼", "louder than the other lines"))
    elif m.get("level_rel", 0) <= -LOUD_DB:
        bits.append(T("다른 대사보다 작음", "quieter than the other lines"))
    if pause and m.get("pause_before"):
        bits.append(T("직전 {p}초 멈춤", "{p}s pause before", p=m["pause_before"]))
    text = T(", ", ", ").join(bits)
    if emotion in EMOTION:
        text += (T("；", "; ") if text else "") + T("음성 모델에는 {e} 쪽으로 들림", "speech model hears {e}", e=EMOTION[emotion])
    return T("실측: ", "measured: ") + text if text else ""
