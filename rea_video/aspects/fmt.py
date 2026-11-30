"""Format: what kind of filmed video this is, so the shooting plan speaks the right language.

  talking_head  a face is the subject of most filmed time and someone speaks (내레이션 / 인터뷰 / vlog 셀카)
  desk          no face as the subject, in-focus hands / objects, fixed camera, often shot from above (탁상 촬영 / 튜토리얼)
  product       no face as the subject, objects / hands, handheld camera (언박싱 / 판매 / 1인칭 POV)
  vlog          people or places, handheld, several places
  other
The image readers' answer to `format` wins when present."""
from __future__ import annotations

from ..i18n import LangDict, T, semi

from .base import Aspect, Field, field_table, filmed_shots, register, video_seen

FORMAT_ZH = LangDict({"talking_head": "인물 토크", "desk": "책상/물건 촬영(탁상 촬영)", "product": "손에 들고 물건 촬영(언박싱/판매/1인칭)",
                      "vlog": "vlog 일상 촬영", "other": "기타 실사"},
                     en={"talking_head": "talking head", "desk": "tabletop / object shoot", "product": "handheld product shots (unboxing / selling / POV)",
                         "vlog": "vlog", "other": "other live footage"})
# camera-angle answers (either language) that mean the camera looks down at a desk
ABOVE_WORDS = ("탑뷰", "부감", "顶拍", "俯拍", "top-down", "top down", "overhead", "high angle", "high-angle", "bird")


class Format(Aspect):
    def __init__(self):
        super().__init__(key="format", title="형식", title_en="Format", video_fields=[
            Field("format", "영상 형식", "1인 토크|인터뷰|탁상 탑뷰/언박싱/튜토리얼|vlog 따라 찍기|상품 소개|스토리|실사 없음", prefer="seen", en="video format"),
        ])

    def summarize(self, shots: list[dict], b: dict) -> dict:
        filmed = filmed_shots(shots, b)
        f_dur = sum(r["duration"] for r in filmed)
        if not filmed or f_dur < 0.2 * (sum(r["duration"] for r in shots) or 1):
            return {}

        def share(pred) -> float:
            return sum(r["duration"] for r in filmed if pred(r)) / f_dur

        def asp(r, k):
            return ((r.get("aspects") or {}).get(k) or {}).get("result") or {}

        face = share(lambda r: asp(r, "framing").get("subject") == "face")
        focus = share(lambda r: asp(r, "framing").get("subject") == "focus")
        from_above = share(lambda r: any(w in (asp(r, "framing").get("camera_angle") or "").lower() for w in ABOVE_WORDS))
        fixed = share(lambda r: asp(r, "camera").get("support") == "fixed")
        handheld = share(lambda r: asp(r, "camera").get("support") in ("handheld", "moving"))
        speech = bool(((b.get("audio") or {}).get("voice") or {}).get("present"))
        positions = ((b.get("aspects") or {}).get("editing") or {}).get("positions") or 1
        if face >= 0.5 and speech:
            kind = "talking_head"
        elif focus >= 0.5 and (from_above >= 0.3 or fixed >= 0.5):
            kind = "desk"
        elif focus >= 0.5 and handheld >= 0.5:
            kind = "product"
        elif handheld >= 0.5 and positions >= 2:
            kind = "vlog"
        else:
            kind = "other"
        seen = video_seen(b, self.key, "format")
        lines = [T("형식: {f}(얼굴이 주 피사체 {a:.0%}, 물건/손이 주 피사체 {b:.0%}, 핸드헬드 {c:.0%})", "Format: {f} (face as subject {a:.0%}, objects / hands as subject {b:.0%}, handheld {c:.0%})",
                   f=FORMAT_ZH[kind], a=face, b=focus, c=handheld)
                 + (semi() + T("그림 확인 판단: {s}", "image readers: {s}", s=seen.get("agent") or seen.get("vlm")) if seen else "")]
        return {"result": {"format": kind}, "shares": {"face": round(face, 3), "focus": round(focus, 3), "from_above": round(from_above, 3),
                                                        "fixed": round(fixed, 3), "handheld": round(handheld, 3)},
                "lines": lines, "fields": field_table(self, filmed, b, {"format": FORMAT_ZH[kind]})}


register(Format())
