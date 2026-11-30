"""Shot size, camera angle and camera move words in both report languages.

Measurements are stored as words in the language of the run that took them, and image readers answer with the
option words they were shown. A report in the other language shows them through show(); code that compares them
(ordering, grouping) goes through canon() so "중경" and "medium shot" are the same thing.
"""
from __future__ import annotations

import re

from ..i18n import lang

PAIRS = [
    # shot size
    ("익스트림 클로즈업", "extreme close-up"), ("클로즈업", "close-up"), ("근경", "medium close-up"), ("중경", "medium shot"),
    ("전경", "full shot"), ("원경", "wide shot"),
    # camera angle
    ("눈높이", "eye level"), ("약간 부감", "slightly high angle"), ("부감", "high angle"), ("탑뷰", "top-down"),
    ("약간 앙각", "slightly low angle"), ("앙각", "low angle"),
    # camera move
    ("푸시 인", "push-in"), ("풀 아웃", "pull-out"), ("팬/트랙", "pan / track"), ("팬", "pan"), ("트랙", "track"), ("팔로우", "follow"),
    ("오빗", "orbit"), ("핸드헬드", "handheld"), ("고정", "static"),
]
# Chinese words an image reader may still answer with
ALIASES = {"大特写": "익스트림 클로즈업", "特写": "클로즈업", "近景": "근경", "中景": "중경", "全景": "전경", "远景": "원경",
           "平视": "눈높이", "略俯拍": "약간 부감", "俯拍": "부감", "顶拍": "탑뷰", "略仰拍": "약간 앙각", "仰拍": "앙각",
           "推": "푸시 인", "拉": "풀 아웃", "摇/移": "팬/트랙", "摇": "팬", "移": "트랙", "跟": "팔로우",
           "环绕": "오빗", "手持": "핸드헬드", "固定": "고정"}
ZH2EN = dict(PAIRS)
EN2ZH = {en: zh for zh, en in PAIRS}


def _head(x: str) -> str:
    """"탑뷰(책상 바로 위에서)" -> "탑뷰"; "Close-up" -> "close-up"."""
    return re.split(r"[（(，,]", x)[0].strip()


def canon(x: str | None) -> str | None:
    """The Korean word for a known value in either language, else the value unchanged."""
    if not x:
        return x
    h = _head(str(x))
    return h if h in ZH2EN else ALIASES.get(h) or EN2ZH.get(h.lower(), x)


def show(x: str | None) -> str | None:
    """A known value in the report's language. Moves joined with "/" ("풀 아웃/팬/트랙") are shown part by part."""
    if not x:
        return x
    s = str(x)
    if "/" in s and _head(s) not in ZH2EN and _head(s) not in ALIASES and _head(s).lower() not in EN2ZH:
        parts = [show(p.strip()) or p for p in s.split("/")]
        return " / ".join(parts) if lang() == "en" else "/".join(parts)
    c = canon(s)
    if c not in ZH2EN:
        return s
    if lang() == "en":
        return ZH2EN[c]
    return s if _head(s) == c else c  # Korean: keep the reader's fuller wording ("탑뷰(책상 바로 위에서)")
