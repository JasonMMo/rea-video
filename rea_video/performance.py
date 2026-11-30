"""How the people in a shot act: the main emotion, how strong it is, what the face and body do, how the voice sounds,
and how it changes inside the shot.

A remake that keeps the picture and the words but not the acting comes out flat. Video models handle emotion words
poorly: "sad" or "very angry" tends to give a mask face, a forced smile or glowing eyes. What works is the visible
part: eyes, brows, mouth, head and hands, at a modest strength, written as a change over time. So the emotion
word is kept for the reader, and the prompt gets the visible cues.

Nothing here is measured. It comes from a reader looking at the frames: the agent's review (`review_answers.json`,
per shot `performance`) or the per-shot VLM pass. The agent's answer wins where both exist.
"""
from __future__ import annotations

from .i18n import LangDict, T, semi

INTENSITY = ("low", "mid", "high")
INTENSITY_ZH = LangDict({"low": "약", "mid": "중", "high": "강"}, en={"low": "light", "mid": "medium", "high": "strong"})
_INTENSITY_ALIASES = {"약": "low", "중": "mid", "강": "high", "약함": "low", "보통": "mid", "강함": "high", "轻": "low", "弱": "low", "小": "low", "1": "low", "2": "low", "中": "mid", "适中": "mid", "medium": "mid", "3": "mid",
                      "强": "high", "大": "high", "strong": "high", "4": "high", "5": "high"}

# labels whose picture can hold a performance; screens, code graphics and stills cannot
ACTING_LABELS = ("live_action", "ai_video", "avatar", "cg_3d", "anim_2d", "stop_motion", "film_footage")

# shared by the VLM prompt and the review instructions so both readers answer the same question
GUIDE = """화면에서 인물, 동물, 캐릭터, 디지털 휴먼이 연기하면(얼굴이나 몸에 감정/표정 변화가 있으면) performance를 채우고, 아니면 null을 씁니다(빈 화면, 상품 클로즈업, 손만 나옴, 원경이라 얼굴이 안 보임, 또는 바람에 날리는 머리카락이나 카메라 푸시/풀만으로 분위기를 내고 표정 변화가 없는 정지 포즈의 시각 전시 샷도 null. 정적인 눈빛에 low를 채워 화면의 물리적 움직임을 억누르지 않도록 합니다):
- who: 누가 연기하는지(캐릭터 표의 번호나 호칭과 일치)
- emotion: 주 감정 단어 하나(평온 / 기쁨 / 기대 / 호기심 / 놀람 / 서운함 / 화남 / 긴장 / 의기양양 / 어쩔 수 없음 …). 샷 하나에 주 감정은 하나만
- intensity: low|mid|high, 보이는 폭에 따라 기재. 대부분의 토크, 판매 영상은 low 또는 mid
- face: 보이는 얼굴 동작(감정 단어는 쓰지 않음): 눈(크게 뜸, 가늘게 뜸, 카메라를 봄, 시선 피함, 깜빡임), 눈썹(올림, 찌푸림, 미간 좁힘), 입(입꼬리 올림/내림, 입을 다묾, 입을 벌림), 볼과 턱
- body: 머리, 어깨, 손, 자세, 호흡(끄덕임, 고개 갸웃, 어깨 으쓱, 손으로 입 가림, 몸을 앞으로 숙임, 크게 숨 들이쉼)
- arc: 샷 안에서 감정이 바뀌면 초 단위로 기재. t는 샷 시작 기준 초: [{"t": 0.0, "state": "이 순간 보이는 표정과 동작"}]. 변화가 없으면 []
- voice: 화면 속 캐릭터가 이 샷에서 소리를 내면(말, 웃음, 한숨) 들리는 대로 어조, 속도, 음량, 멈춤을 기재("목소리를 낮추고 천천히, 말끝에 웃음"). 소리를 들을 수 없으면 입 모양으로 알 수 있는 것만 쓰고(크게 웃음, 외침) 어조와 속도는 추측하지 않습니다. 화면 밖 내레이션이거나 아무도 말하지 않으면 비움
- key: true = 연기가 이 샷의 볼거리(리액션 샷, 감정 폭발, 반전 때의 표정)이며 재현할 때 반드시 살려야 함
- move: 큰 전신 동작 자체가 볼거리일 때만 채움(dance 춤 / fight 격투 / sport 운동). 재현 시 원본을 동작 구동으로 사용하게 됩니다. 다음은 모두 비움: 판매, 토크, 설명 중의 손짓과 상품 보여주기, 착용 후 돌아보기, 변장, 걷기, 물건 집기. 내내 노래하거나 말하며 몸은 작게 움직이는 것(끄덕임, 손 흔들기, 가볍게 흔들기)도 비움(립싱크 / 디지털 휴먼으로 가능)
- movers: move가 비어 있지 않을 때, 화면에서 동시에 이 동작을 하는 인원 수(정수)
- full_body: move가 비어 있지 않을 때, 동작하는 사람이 머리부터 발까지 모두 화면 안에 있는지(true / false). 손이나 발이 자주 화면 밖으로 나가면 false
- backdrop: move가 비어 있지 않을 때, 사람 뒤 배경: clean(단색, 단순한 실내, 깨끗한 벽이나 하늘) 또는 busy(거리, 인파, 잡동사니가 많음, 다른 사람이 움직임)
- en: face, body, arc를 영어 한 문장으로 합침. 보이는 동작만 쓰고 감정 단어는 쓰지 않음("eyes slightly red, corners of the mouth pressed down; at 1.5s she looks up"). 영어 프롬프트용. 위 항목이 이미 영어면 비움"""


def intensity_code(v) -> str:
    s = str(v or "").strip().lower()
    if s in INTENSITY:
        return s
    return _INTENSITY_ALIASES.get(s, "")


def _txt(v, n: int = 160) -> str:
    return " ".join(str(v or "").split())[:n] if isinstance(v, (str, int, float)) else ""


MOVES = ("dance", "fight", "sport")
_MOVE_ALIASES = {"춤": "dance", "댄스": "dance", "격투": "fight", "싸움": "fight", "무술": "fight", "운동": "sport", "스포츠": "sport", "舞蹈": "dance", "跳舞": "dance", "舞": "dance", "打斗": "fight", "武打": "fight", "格斗": "fight", "功夫": "fight",
                 "健身": "sport", "运动": "sport", "体育": "sport"}


def _move(v: dict) -> dict:
    """move / movers / full_body / backdrop: only kept when the motion itself is the point of the shot."""
    m = str(v.get("move") or "").strip().lower()
    m = m if m in MOVES else _MOVE_ALIASES.get(m, "")
    if not m:
        return {}
    out: dict = {"move": m}
    try:
        n = int(v.get("movers") or 0)
        if n > 0:
            out["movers"] = min(n, 50)
    except (TypeError, ValueError):
        pass
    fb = v.get("full_body")
    if isinstance(fb, bool) or str(fb).lower() in ("true", "false"):
        out["full_body"] = fb is True or str(fb).lower() == "true"
    bd = str(v.get("backdrop") or "").strip().lower()
    bd = {"깨끗": "clean", "단순": "clean", "복잡": "busy", "어수선": "busy", "干净": "clean", "简单": "clean", "杂乱": "busy", "复杂": "busy"}.get(bd, bd)
    if bd in ("clean", "busy"):
        out["backdrop"] = bd
    return out


def clean(v) -> dict | None:
    """One answer to stored form; None when it says nothing about acting."""
    if not isinstance(v, dict):
        return None
    arc = []
    for a in v.get("arc") or [] if isinstance(v.get("arc"), list) else []:
        if isinstance(a, dict) and _txt(a.get("state")):
            try:
                t = round(max(0.0, float(a.get("t", 0) or 0)), 2)
            except (TypeError, ValueError):
                t = 0.0
            arc.append({"t": t, "state": _txt(a.get("state"), 80)})
    out = {"who": _txt(v.get("who"), 30), "emotion": _txt(v.get("emotion"), 20), "intensity": intensity_code(v.get("intensity")),
           "face": _txt(v.get("face")), "body": _txt(v.get("body")), "arc": sorted(arc, key=lambda a: a["t"])[:6],
           "voice": _txt(v.get("voice"), 100), "key": v.get("key") is True or str(v.get("key")).lower() == "true",
           **_move(v),
           "en": _txt(v.get("en"), 240) if _txt(v.get("en"), 240).isascii() else ""}
    if not any(out.get(k) for k in ("emotion", "face", "body", "arc", "voice", "move")):
        return None
    return out


def of(rec: dict) -> dict | None:
    """The shot's performance: the agent's review wins over the VLM (it is the later, checked pass)."""
    for src in ("review", "vlm"):
        got = clean((rec.get(src) or {}).get("performance"))
        if got:
            return got
    return None


def _strength() -> dict[str, str]:
    # "open it to about a third": full-strength words give mask faces and forced smiles
    return {"low": T("움직임이 아주 작아 거의 보이지 않음", "very subtle, barely visible"),
            "mid": T("적당한 폭, 과장하지 않음", "moderate, not exaggerated"),
            "high": T("감정을 드러내되 이목구비는 변형되지 않음", "openly expressed, features stay natural")}


STRENGTH_EN = {"low": "very subtle, barely visible", "mid": "moderate, not exaggerated", "high": "openly expressed, features stay natural"}


def prompt_line_en(p: dict | None) -> str:
    """The acting for the English prompt: the reader's English sentence, or the fields themselves when they are
    already English. Chinese cues are never mixed into an English prompt."""
    if not p:
        return ""
    body = p.get("en") or ""
    if not body:
        bits = [x for x in (p.get("face"), p.get("body")) if x]
        bits += [f"at the start {a['state']}" if a["t"] < 0.05 else f"at {a['t']:.1f}s {a['state']}" for a in p.get("arc") or []]
        body = "; ".join(bits)
        if not body.isascii():
            return ""
    if not body:
        return ""
    return "Acting" + (f" ({STRENGTH_EN[p['intensity']]})" if p.get("intensity") else "") + ": " + body


def prompt_line(p: dict | None) -> str:
    """The acting as prompt words: visible cues, strength and the change over time; no bare emotion word."""
    if not p:
        return ""
    bits = [x for x in (p.get("face"), p.get("body")) if x]
    if p.get("arc"):
        bits.append(T("，", ", ").join(T("처음에 {s}", "at the start {s}", s=a["state"]) if a["t"] < 0.05 else
                                         T("{t:.1f}초에 {s}", "at {t:.1f}s {s}", t=a["t"], s=a["state"]) for a in p["arc"]))
    if not bits:
        return ""
    head = T("연기", "Acting") + (T("（{s}）", " ({s})", s=_strength()[p["intensity"]]) if p.get("intensity") else "")
    return head + T("：", ": ") + T("；", "; ").join(bits)


def image_line(p: dict | None) -> str:
    """The expression for a first-frame image: the face at the start of the shot."""
    if not p:
        return ""
    face = p["arc"][0]["state"] if p.get("arc") and p["arc"][0]["t"] < 0.3 else p.get("face")
    return T("표정: {f}", "Expression: {f}", f=face) if face else ""


FILMED = ("live_action", "stop_motion", "film_footage")  # acted in front of a camera: the cues direct the actor
ROUTE_ZH = LangDict({"drive": "원본을 동작 구동으로 사용", "voice": "먼저 더빙한 뒤 구동", "transfer": "첫 프레임 + 연기 전이", "first_frame": "첫 프레임에서 표정 확정", "shoot": "배우가 보고 따라 연기"},
                    en={"drive": "source clip drives the motion", "voice": "voice first, then drive", "transfer": "first frame + performance transfer",
                        "first_frame": "expression in the first frame", "shoot": "actor plays it"})


def route_kind(p: dict | None, label: str = "") -> str:
    """How this acting is best reproduced: by a real actor, from the voice, from the first frame, or by transferring
    a real performance when the emotion itself is the point."""
    if not p:
        return ""
    if label in FILMED:
        return "shoot"
    if p.get("voice"):
        return "voice"
    if p.get("key") and p.get("intensity") == "high":
        return "transfer"
    return "first_frame"


def route_text(kind: str) -> str:
    return {
        "drive": T("동작이 이 샷의 볼거리라 글로는 표현할 수 없음: 원본의 이 구간을 동작 구동으로 사용(자막을 제거한 구동 영상 + 캐릭터 이미지), 절차는 「동작 구동」 참조. 표정은 캐릭터 이미지와 프롬프트에 기재",
                   "The motion is the point of the shot and words cannot carry it: drive it from this stretch of the source (the drive clip with "
                   "captions removed + a character image), steps under “Motion drive”; the expression goes in the character image and the prompt"),
        "voice": T("대사가 있음: 먼저 어조에 맞춰 더빙(TTS는 감정 전환점에만 어조 태그 추가, 또는 실제 사람 녹음)한 뒤, 오디오 구동 모델로 입 모양과 표정 생성"
                   "(Kling Avatar, OmniHuman). 소리를 바로 내는 영상 모델을 쓰면 대사와 어조를 함께 프롬프트에 기재",
                   "Speaking: make the voice with its delivery first (TTS with tone tags only where the emotion turns, or a real recording), "
                   "then drive mouth and face from that audio (Kling Avatar, OmniHuman); with a video model that makes sound itself, "
                   "put the line and its delivery in the prompt together"),
        "transfer": T("감정이 이 샷의 볼거리: 첫 프레임 이미지에서 표정을 먼저 완성. 부족하면 실제 사람이 카메라 앞에서 연기하고 연기 전이로 캐릭터에 옮김(Runway Act-Two, Kling 동작 제어, Wan Animate)",
                      "The emotion is the point of the shot: get the expression right in the first frame; if that is not enough, act it once "
                      "on camera and transfer the performance to the character (Runway Act-Two, Kling Motion Control, Wan Animate)"),
        "first_frame": T("첫 프레임 이미지에서 표정을 먼저 완성하고, 프롬프트에는 동작과 변화만 기재", "Get the expression right in the first frame; the prompt only describes the motion and the change"),
        "shoot": T("실사: 표정, 동작, 어조를 연기 지시로 배우에게 전달하고, 원본을 보며 멈춤과 어조를 먼저 한 번 연습",
                   "Filmed: hand the face, movement and delivery to the actor as direction, and rehearse the pauses and tone against the original once"),
    }.get(kind, "")


def summary(p: dict) -> str:
    """One short reader line: "기쁨(약)· 눈을 가늘게 뜸, 입꼬리 올림"."""
    head = p.get("emotion") or ""
    if p.get("intensity"):
        head += T("（{i}）", " ({i})", i=INTENSITY_ZH[p["intensity"]])
    return " · ".join(x for x in (head, p.get("face") or p.get("body")) if x)


def delivery_at(b: dict, start, end) -> str:
    """The voice of the shot under a line, for the script's delivery column when no reader gave one per line."""
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return ""
    mid = (start + end) / 2
    for r in b.get("shots", []):
        if r["start"] <= mid < r["end"]:
            return (of(r) or {}).get("voice") or ""
    return ""


def table(b: dict) -> tuple[list[list], list[str]]:
    """Report rows (shot, who, emotion, face, movement, delivery, how) and the routes used, in first-seen order."""
    rows, kinds = [], []
    for r in b.get("shots", []):
        p = of(r)
        if not p:
            continue
        emo = (p.get("emotion") or "—") + (T("（{i}）", " ({i})", i=INTENSITY_ZH[p["intensity"]]) if p.get("intensity") else "")
        if p.get("key"):
            emo += T(" ★볼거리", " ★key")
        moves = semi().join(x for x in [p.get("body") or ""] + [f"{a['t']:.1f}s {a['state']}" for a in p.get("arc") or []] if x)
        from .dance import move_of

        kind = "drive" if move_of(r) else route_kind(p, (r.get("base") or {}).get("label", ""))
        if kind not in kinds:
            kinds.append(kind)
        rows.append([f"#{r['index']}", p.get("who") or "—", emo, p.get("face") or "—", moves or "—", p.get("voice") or "—", ROUTE_ZH[kind]])
    return rows, kinds
