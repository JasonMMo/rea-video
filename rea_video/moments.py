"""Special moments: the few seconds a viewer remembers. A magic trick's reveal, a drama's twist or goof, a climax.

What a moment *is* is content, so a reader finds them (the VLM, or an agent that can look at images), coarse to fine:

1. find: the transcript, an overview sheet of the whole video and the tool's hints -> the stretches where something
   special happens, each with its kind and one line on what happens;
2. pin: each stretch as a dense sheet -> the setup, the method window (the move that does it), the change itself and
   the reaction; a change that falls between two tiles gets one more look at every frame in between;
3. explain: each moment from setup to change, close -> 3-6 numbered steps (the key one marked, a point to ring where
   sure), the region to zoom on, what the frames show, what is only a guess, why viewers miss it. These become a frame
   diagram with the change frame by frame, a slow cut of the change and a reveal clip, see reveal.py.

The hints come from sound and picture, measured on what the breakdown already decoded: someone reacting (an
interjection, a surprised / happy voice, laughter, a line louder or higher than that speaker's usual), a short burst
in the vocal stem, a fast move that stops dead (the pose held to show the result). Most candidates are not moments:
they point a reader where to look and are never reported themselves.

Cost: the hints are free (no decode); a reader takes one look at the overview (one sheet per ~4 minutes) and one per
two or three stretches, then one to explain them, so with a VLM about 3-5 calls per video, next to the breakdown's up to 60.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .i18n import LangDict, T
from .util import LOG, fmt_time, read_json, write_json

VERSION = 3
STEP = 0.25            # seconds per hint sample
TOP_HINTS = 24
MAX_MOMENTS = 10
PIN_TILES = (24, 48)   # frames shown for one stretch: up to PIN_LONG s, then longer stretches
PIN_LONG = 8.0
PIN_SPAN = (2.0, 45.0)  # shortest / longest stretch looked at closely (s)
FRAME_TILES = 16       # frames shown when a change falls between two tiles
FIND_EVERY = (0.5, 4.0)  # overview spacing bounds (s)
FIND_TILES = 240
FIND_FINE = 0.25       # candidate spacing for the overview (s); picked from by how much the picture changes
FIND_TIME_SHARE = 0.35  # share of the overview spread evenly in time, so a still stretch keeps a few tiles
FIND_AREA_MAX = 320 * 180
EXPLAIN_TILES = 24
EXPLAIN_LONG = 10.0    # longest stretch shown to explain one moment (s)
MAX_STEPS = 6
WINDOW_MAX = 3.0       # longest frame-by-frame stretch (s)
# a part of the picture that was at rest and changes for good in one frame, with no cut (something appears / is swapped)
SUDDEN_GRID, SUDDEN_PRE, SUDDEN_POST = (16, 25), 3, 3  # blocks across, down (portrait); frames looked at before / after
SUDDEN_STILL, SUDDEN_JUMP, SUDDEN_KEEP = 9.0, 12.0, 0.8  # grey levels: at rest before; the jump; share of it that stays
SUDDEN_AREA = (0.015, 0.30)  # share of the picture
SUDDEN_MAX_ASPECT = 4.0      # wider than this is a line of text popping in
SUDDEN_TOP = 6
SURE = ("seen", "likely", "unknown")
TILE_AREA = {"find": 160 * 90, "pin": 256 * 144, "explain": 320 * 180}

KIND = LangDict({"reveal": "공개 / 변화 순간", "twist": "반전 순간", "climax": "클라이맥스 순간", "goof": "들통 순간"},
                en={"reveal": "reveal / change", "twist": "twist", "climax": "climax", "goof": "goof"})
KIND_CRITERIA = {
    "reveal": "공개 / 변화: 물건이 나타나거나 사라지거나 다른 것으로 바뀜(마술의 변화 순간, 언박싱, 전후 비교)",
    "twist": "반전: 이야기나 주장이 갑자기 뒤집혀 관객의 예상과 다른 결과가 나옴",
    "climax": "클라이맥스: 감정이나 리듬이 가장 높은 곳(폭소, 비명, 음악이 터짐, 승부 결정, 가장 격한 동작)",
    "goof": "들통: 보이면 안 되는 것이 보임(마술의 허점, 소품 / 스태프 / 녹음 장비가 화면에 들어옴, 앞뒤 샷의 불연속, 대사 실수)",
}
ROLE = LangDict({"setup": "초기 상태", "method": "수법 / 핵심 동작", "reveal": "변화 순간", "reaction": "반응"},
                en={"setup": "setup", "method": "method / key move", "reveal": "the change", "reaction": "reaction"})
ROLES = ("setup", "method", "reveal", "reaction")
ROLE_CRITERIA = {
    "setup": '초기 상태: 관객이 안내받거나 본 "정상" 모습(빈 그릇, 빈손, 골라 둔 카드), 핵심 동작이 시작되기 전 마지막으로 선명한 프레임',
    "method": '수법 / 핵심 동작: 변화가 실제로 일어나는 동작(가림, 손 바꿈, 손 털기, 카메라로 달려듦, 렌즈 가림, 편집점). 한 칸 또는 \"07-09\" 같은 구간으로 기재',
    "reveal": '변화 순간: 물건이 처음 나타남 / 사라짐 / 바뀜이 선명히 보이는 칸(가장 중요. 모션 블러 덩어리는 제외). 카메라가 보여 주거나 사람이 놀라 외치는 것보다 빠른 경우가 많으니 앞쪽을 찾습니다. 결과가 두 칸 사이에 나타나면 \"10-11\"로 쓰면 프레임 단위로 다시 확인합니다',
    "reaction": "반응: 사람의 반응이 가장 강한 칸(놀란 외침, 폭소, 다가가 봄). 없으면 쓰지 않음",
}

REACT = re.compile(r"^[\s，。,.!！?？]*(诶|欸|哎|哇|啊|噢|哦|呀|我[靠操去天]|卧槽|握草|天[哪呐啊]|妈呀|什么)|"
                   r"卧槽|我靠|我操|我去|天哪|天呐|怎么(变|做|弄|回事|可能|来的|过去)|哪来的|不可能|牛逼|牛啊|太牛|绝了|厉害|神了|离谱|"
                   r"^[\s,.!?]*(어\?|엥|와+\b|우와|헐|뭐야|뭐지)|대박|세상에|말도 안|어떻게 (한|된|했)|어디서 (나|난|났)|미쳤|신기|소름|"
                   r"\b(wow|whoa|what|no way|oh my|holy|how did)\b", re.I)
MAGIC = re.compile(r"魔术|变魔术|魔术师|扑克|纸牌|硬币|三仙归洞|近景魔术|障眼法|마술|트럼프 카드|눈속임|\bmagic(ian)?\b|card trick", re.I)
LOUD_DB, HIGH_ST = 4.0, 2.0

FIND_INSTRUCTIONS = """당신은 숏폼 편집자이며, 이 영상에서 따로 잘라낼 가치가 있는 "특별한 순간"을 찾습니다: <FOCUS>
자료: state.lines는 음성 인식 대사(시간 화자 텍스트 [어조], 교정 전이라 동음 오류가 흔함), state.screen_text는 화면에서 읽은 자막 / 꾸밈 글자(시간 글자, 자막이 있으면 대사보다 믿을 만함). 이미지는 영상 전체를 시간순으로 펼친 작은 칸 모음이며, 칸 왼쪽 위가 초입니다.
칸이 작아 안 보이면 state.zoom_cmd로 구간을 큰 이미지로 뽑아 보세요({start} {end} {every}를 초로, {name}을 파일 이름으로 바꿉니다. 구간이 길면 every를 크게, 물건이 작으면 --focus를 붙여 그 부분만 확대합니다. 출력이 _1, _2…로 나뉠 수 있으니 명령이 출력한 tiles 목록을 따릅니다. look/zoom/에 써도 됩니다).
영상을 직접 볼 수 있으면(예: Gemini) state.video(소리 포함)를 바로 보세요. 작은 칸보다 정확하며 시간은 전체 영상의 초로 씁니다.
state.hints는 도구가 소리와 화면에서 측정한 후보(놀란 외침, 목소리가 갑자기 커짐, 빠른 동작 뒤 갑자기 멈춤)이며 대략 1할만 맞으므로 어디를 볼지 알려 주는 용도입니다.
state.measured는 프레임 단위로 측정한 값입니다: cuts는 편집점, sudden은 "직전 프레임에 없던 것이 이번 프레임에서 갑자기 바뀌었고 앞뒤에 컷이 없는" 위치(물건이 갑자기 나타나는 곳이 흔하지만 손이 빠르게 지나가도 측정되므로 이미지로 확인해야 함).
먼저 대사를 통독해 이 영상이 무엇을 보여 주는지(누가 무엇을 바꾸려는지, 이야기가 어디까지 갔는지) 파악한 뒤, 모음 이미지에서 화면에 변화가 생기는 곳을 찾습니다.

JEV 형식으로 JSON만 답합니다: {"moments": ["시작초-끝초 종류 확률 한 문장: 무슨 일이 일어났는지", ...]}
- 종류는 kinds에서 고릅니다. 예: "62.0-70.0 reveal .9 빈손에서 호두가 나와 왼쪽 그릇에 담김".
- 한 구간은 변화 전 준비(초기 상태)부터 사람의 반응이 끝날 때까지이며 보통 3-15초입니다. 한 구간에는 변화 하나만 담습니다. 같은 마술이 두 번 바뀌면(카드가 나오고 다시 꽃으로) 두 구간으로 나눠 시간순으로 씁니다.
- 화면 속에 재생되는 다른 영상(리플레이, 녹화된 프로그램)은 이 영상이 그것을 다루는 경우가 아니면 제외합니다.
- 칸이 너무 성겨 안 보이면 구간을 넉넉히 잡으세요. 다음 단계에서 프레임 단위로 봅니다. 특별한 순간이 없으면 {"moments": []}로 답합니다. 최대 <MAX>구간, 가장 볼 만한 것을 고릅니다."""
PIN_INSTRUCTIONS = """당신은 숏폼 편집자이며 각 특별한 순간의 핵심 프레임을 정합니다. 이미지의 각 블록이 한 구간이고(제목에 구간 번호, 종류, 시간), 칸 왼쪽 위가 칸 번호입니다(시간은 state에 있음).
state.what은 이전 단계의 구간 설명, state.lines는 이 구간의 대사, state.screen_text는 이 구간 화면의 글자입니다.

JEV 형식으로 JSON만 답합니다: {"<구간 번호>": {"keep": "yes .9", "kind": "reveal", "setup": "02", "method": "05-07", "reveal": "09", "reaction": "14",
"what": "한 문장: 무슨 일이 일어났는지", "how": "수법 추정 / 들통 세부, 추정으로 쓰고 확신 정도 표기"}, ...}
- keep: 이 구간이 정말 특별한 순간인지(yes / no + 확률). no면 keep만 씁니다.
- 핵심 프레임은 roles에서 고르고 칸 번호를 씁니다. 변화가 두 칸 사이에서 일어나면(앞 칸에는 없고 뒤 칸에는 있음) reveal을 "10-11"로 씁니다.
- 변화가 이 구간에 없으면(시작 전에 끝났거나 마지막 칸 뒤) reveal에 "before" 또는 "after"를 쓰면 옮겨서 다시 봅니다.
- what / how에서 화면을 언급할 때는 칸 번호가 아니라 초를 씁니다(보고서에서는 칸이 보이지 않음). how는 보이는 근거만 쓰고("9.4s 왼손이 계속 그릇을 덮고 있음"), 마술 수법과 들통은 모두 "추정"이라고 표시합니다.
- 칸 라벨은 "번호 초"입니다. 안 보이면 state.zoom_cmd로 더 촘촘한 큰 이미지를 뽑으세요({start} {end} {every}를 초로, {name}을 파일 이름으로 바꾸고, 출력 파일은 명령이 출력한 tiles 목록을 따름)."""
FRAME_INSTRUCTIONS = """당신은 숏폼 편집자이며 이번에는 프레임 단위로 자세히 봅니다. 각 블록(제목에 구간 번호와 시간)에는 변화 전후의 짧은 구간만 있고, 칸 라벨은 "번호 초"입니다.
JSON만 답합니다: {"<구간 번호>": {"reveal": "05"}, ...}. reveal은 결과가 처음 선명히 보이는 칸입니다(모션 블러 덩어리는 제외).
결과가 첫 칸에 이미 있으면 "00"(첫 칸에 기록), 마지막 칸까지 없으면 "after"(마지막 칸에 기록. 다음 해설 단계에서 *로 실제 프레임으로 고칠 수 있음). 이전 단계의 what / how가 틀렸다면 같은 구간에 what / how를 다시 써서 고칩니다(초로 표기)."""
EXPLAIN_INSTRUCTIONS = """당신은 마술 해법 / 하이라이트 해설을 만드는 편집자이며, 각 특별한 순간을 이해하지 못한 관객에게 설명해야 합니다. 도구가 답변에 따라 번호 붙은 연속 프레임 도해를 그리고 "원속 → 슬로 확대 → 정지" 순서의 해설 숏폼을 만듭니다.
이미지의 각 블록이 한 구간이며(제목에 구간 번호와 시간) 초기 상태부터 변화 뒤까지입니다. 칸 라벨은 "번호 초"입니다. state에는 구간마다 이전 단계의 what / how와 핵심 프레임 frames(초)가 있습니다.

JEV 형식으로 JSON만 답합니다: {"<구간 번호>": {"steps": ["4.0 빈 그릇 두 개가 바닥에 엎어져 있음", "5.0 오른손으로 왼쪽 그릇을 덮음 @.36,.72", "*5.1 손가락 틈 아래에 호두가 나타남 @.36,.73", "7.6 손을 떼고 카메라 이쪽에서 그제야 보임"],
"frames": "4.83-5.37", "focus": ".15,.50,.55,.90", "what": "한 문장(생략 가능)", "seen": "한 문장", "before": "앞 프레임의 같은 위치에 무엇이 있는지", "guess": "추정: 한 문장", "sure": "seen|likely|unknown", "why": "한 문장"}, ...}
- steps: 3-6단계, 시간순, 각 단계는 "초 한 문장"(핵심 동작 단계는 가급적 frames 안에 둡니다. 예: "손끝에 호두를 쥐고 그릇에 접근", "손이 그릇을 덮음", "그릇에서 호두 확인"). 문장은 화면에서 보이는 것만 40자 이내로 씁니다. 필요하면(변화가 더 이르거나 늦으면) 이미지의 시간 범위를 벗어나도 됩니다.
- 핵심 단계 앞에 *를 붙입니다: 물건이 처음 선명하게 나타남 / 사라짐 / 바뀜이 보이는 프레임입니다(숏폼이 이 프레임에서 정지합니다. 모션 블러 덩어리는 안 되며 처음 선명한 프레임까지 뒤로 옮깁니다). 변화는 카메라가 보여 주거나 사람이 외치는 것보다 빠른 경우가 많으니 앞쪽을 찾으세요(손이 덮거나 가릴 때, 손을 바꿀 때, 카메라가 흔들려 벗어날 때). 더 이른 흐릿한 프레임은 앞 단계로 쓸 수 있습니다. 칸이 안 보이면 state.zoom_cmd로 촘촘한 큰 이미지를 뽑아 프레임 단위로 보고, 초는 0.1 이하 단위로 씁니다.
- 먼저 이전 단계의 what / 핵심 프레임을 검증합니다. 확대해 보니 틀렸다면(예: 물건이 사실 아직 손에 있음) 이번에 본 것을 기준으로 what과 steps를 새로 씁니다.
- 물건이 작으면(수십 픽셀) zoom_cmd에 --focus x0,y0,x1,y1을 붙여 그 부분만 확대해 봅니다(--grid와 --focus를 함께 쓰면 격자는 그 부분 안의 좌표이므로 @x,y는 전체 화면 좌표로 환산해야 함).
- 영상을 직접 볼 수 있으면(예: Gemini) 먼저 state.video의 해당 구간(소리 포함)에서 변화를 찾고 프레임 이미지로 프레임을 확정합니다.
- frames: 변화의 연속 과정 "시작초-끝초". 핵심 동작 시작(물건을 쥔 손이 접근, 덮음, 가림)부터 물건이 완전히 보일 때까지이며 보통 0.2-1.5초입니다. 반드시 프레임 단위로 찾으세요. state.zoom_cmd의 every를 0.033(모든 프레임)으로 해서 이 구간을 보고 0.01초 단위로 씁니다. 도해는 이 구간의 모든 프레임을 확대해 한 줄로 배치하고 숏폼의 슬로 구간도 이 부분입니다. 관객은 물건이 갑자기 튀어나오는 것이 아니라 어떻게 조금씩 옮겨 가는지 봐야 합니다.
- @x,y: 이 단계에서 봐야 할 것의 전체 화면 내 위치(0-1, 왼쪽 위 0,0. 전체 화면에는 위아래 템플릿, 배너 포함). 먼저 state.grid_cmd로 해당 프레임의 격자 큰 이미지를 뽑고({t}를 이 단계의 초로, {t_end}를 초 +0.01로 바꿈) 이미지에서 측정해, 여러 물건 사이의 빈틈이 아니라 그 물건 자체에 원을 칩니다. 선명히 보이고 확실할 때만 쓰며, 틀리게 그리느니 생략합니다(잘못 친 원은 없느니만 못함). 원은 해당 단계 프레임 근처에서만 나타납니다. 원은 focus 상자 안에 있어야 하며 밖의 원은 그리지 않습니다.
- 각 단계는 기본으로 focus만큼 확대합니다. 전체 화면을 봐야 하는 단계(예: 다른 사람의 반응)는 문장 끝에 "@전체"를 씁니다.
- focus: 확대 영역 "x0,y0,x1,y1"(0-1, 전체 화면 좌표). 도해와 숏폼이 이 영역으로 확대하며 상자가 작을수록 크게 확대됩니다. 손과 소품을 담고 템플릿과 배너는 제외합니다. 전체를 봐야 하면 쓰지 않습니다. 상자의 가로세로 비율은 0.6-1.8로 제한되며(너무 납작하거나 좁으면 넓힘) 숏폼의 확대 화면은 원래 비율에 검은 여백을 넣습니다.
- what: 이 구간에서 일어난 일을 한 문장으로 다시 씁니다(필수. 도해 제목으로 사용. 문장 속 초는 핵심 단계와 일치해야 하며 아니면 초를 쓰지 않음).
- seen: 화면에서 보이는 증거(초 표기). guess: 화면에 보이지 않아 추정에 의존한 부분(수법, 소품의 출처)이며 "추정:"으로 시작합니다. 없으면 쓰지 않습니다. why: 관객이 왜 못 알아챘는지(주의가 어디로 쏠렸는지). 마술이 아니면 생략 가능합니다.
- before: 필수. 핵심 단계의 **직전 프레임**을 확대해 같은 위치에 무엇이 있는지 씁니다("0.17s 그릇에는 면만 있고 감자탑은 안 보임"). guess를 쓰기 전에 이것과 대조합니다. 수법상 물건이 미리 있어야 하는데 직전 프레임에 보이지 않으면 그 수법은 성립하지 않으니 다른 것을 쓰거나 모른다고 씁니다.
- sure: 수법의 확실성, 셋 중 하나: seen(수법 자체가 화면에 보임), likely(증거는 있으나 직접 보이지 않음), unknown(어떻게 했는지 설명 불가). 설명할 수 없으면 unknown으로 쓰고 그럴듯한 설명을 지어내지 마세요.
- state의 각 구간 measured는 그 구간의 편집점과 국부 돌변을 프레임 단위로 측정한 값입니다. "여기서 컷했다"고 하려면 cuts와 맞아야 하고, 핵심 단계가 cuts에 걸리는데 설명에 편집이 없으면 그것도 밝혀야 합니다. 맞지 않으면 보고서에 "확인 필요"로 표시됩니다."""
FOCUS = {"magic": "이 영상은 마술 영상: 각 마술의 변화 순간(물건이 나타남, 사라짐, 바뀜)과 허점 / 들통 지점.",
         "drama": "이 영상은 드라마 영상: 반전, 감정 클라이맥스, 들통(소품, 스태프, 앞뒤 불연속).",
         "": "볼 만한 하이라이트: 변화 / 공개, 반전, 클라이맥스, 들통."}


# ------------------------------------------------------------------ hints (sound + picture) --------------------------

def reactions(lines: list[dict]) -> list[dict]:
    """Lines that sound like a reaction, with a 0-1 strength and why."""
    out = []
    for ln in lines or []:
        text = str(ln.get("text") or "")
        why, s = [], 0.0
        if REACT.search(text):
            s += 0.5
            why.append(T("대사 「{x}」", "line “{x}”", x=text[:16]))
        emo = ln.get("emotion")
        if emo == "surprised":
            s += 0.4
            why.append(T("놀란 어조", "surprised voice"))
        elif emo == "happy":
            s += 0.15
            why.append(T("즐거운 어조", "happy voice"))
        ev = ln.get("event")
        if ev in ("laughter", "applause", "cry"):
            s += 0.4
            why.append({"laughter": T("웃음소리", "laughter"), "applause": T("박수", "applause"), "cry": T("울음소리", "crying")}[ev])
        pr = ln.get("prosody") or {}
        if (pr.get("level_rel") or 0) >= LOUD_DB or (pr.get("pitch_rel_st") or 0) >= HIGH_ST:
            s += 0.25
            why.append(T("평소보다 큰 목소리 / 높은 톤", "louder / higher than usual"))
        if s > 0:
            out.append({"t": float(ln["start"]), "score": min(1.0, s), "why": why})
    return out


def vocal_bursts(vocals: Path | None, dur: float) -> list[dict]:
    """Short bursts in the vocal stem, 6 dB and more over its last ten seconds: a shout or a laugh the recognizer
    often drops."""
    if not vocals or not Path(vocals).is_file():
        return []
    from .media import extract_audio

    x = extract_audio(vocals, 16000)
    if x is None or not len(x):
        return []
    hop = int(16000 * STEP)
    k = len(x) // hop
    db = 20 * np.log10(np.sqrt((x[:k * hop].reshape(k, hop) ** 2).mean(1) + 1e-10))
    w = int(10 / STEP)
    out = []
    for i in range(k):
        ref = float(np.median(db[max(0, i - w):i + 1]))
        jump = db[i] - ref - 6
        if jump > 0 and db[i] > -45 and (i == 0 or db[i] >= db[i - 1]) and (i + 1 >= k or db[i] >= db[i + 1]):
            out.append({"t": i * STEP, "score": min(1.0, jump / 20), "why": [T("목소리가 갑자기 커짐", "voice jumps up")]})
    return out


def holds(track) -> list[dict]:
    """A fast move that stops dead: the picture's busiest part moves hard, then holds (a pose held to show a result)."""
    if track is None or not track.n:
        return []
    import cv2

    B = np.stack([cv2.resize(t, (12, 8), interpolation=cv2.INTER_AREA) for t in track.thumbs]).astype(np.float32)
    d = np.zeros(len(B))
    d[1:] = np.abs(B[1:] - B[:-1]).max(axis=(1, 2))
    ts = np.asarray(track.times, dtype=float) if track.times is not None and len(track.times) else np.arange(track.n) / track.fps
    idx = np.clip((ts / STEP).astype(int), 0, None)
    n = int(idx.max()) + 1
    cnt = np.bincount(idx, minlength=n)
    m = np.bincount(idx, weights=d, minlength=n) / np.maximum(cnt, 1)
    r = np.argsort(np.argsort(m)) / max(1, n - 1)  # rank: a busy video and a calm one alike
    out = []
    for i in range(1, n - 4):
        s = float(r[max(0, i - 4):i + 1].max() * (1 - r[i + 1:i + 5].mean()))
        if s >= 0.7:
            out.append({"t": (i + 1) * STEP, "score": s - 0.5, "why": [T("빠른 동작 뒤 정지", "a fast move stops dead")]})
    return out


def hints(lines: list[dict], vocals: Path | None, track, dur: float, top: int | None = None) -> list[dict]:
    """The tool's candidate times (where something may happen; for the reader to check), in time order; about one
    per 20 s of video, TOP_HINTS at least."""
    top = top or max(TOP_HINTS, int(dur / 20))
    pts: list[dict] = []
    for r in reactions(lines):  # a reaction comes after its cause: point a little before it
        pts.append({"t": max(0.0, r["t"] - 1.0), "score": r["score"], "why": r["why"]})
    for v in vocal_bursts(vocals, dur):
        pts.append({"t": max(0.0, v["t"] - 1.0), "score": 0.5 * v["score"], "why": v["why"]})
    for h in holds(track):
        pts.append({"t": h["t"], "score": 0.5 * h["score"], "why": h["why"]})
    pts.sort(key=lambda p: p["t"])
    merged: list[dict] = []
    for p in pts:  # within 1.5 s: one hint, the signals add up
        if merged and p["t"] - merged[-1]["t"] <= 1.5:
            m = merged[-1]
            m["score"] = min(1.0, m["score"] + p["score"])
            m["why"] += [w for w in p["why"] if w not in m["why"]]
        else:
            merged.append({**p, "why": list(p["why"])})
    best = sorted(merged, key=lambda p: -p["score"])[:top]
    return [{"t": round(float(p["t"]), 2), "score": round(float(p["score"]), 2), "why": p["why"][:3]} for p in sorted(best, key=lambda p: p["t"])]


def sudden_changes(track, bounds: list[int], top: int | None = None,
                   skip: list[tuple[int, int]] | None = None) -> list[dict]:
    """Parts of the picture that were at rest and change for good in a single frame, inside one shot: where something
    appears out of nothing or is swapped. A fast hand can look the same, so these are candidates for a reader."""
    if track is None or not track.thumbs or track.n < SUDDEN_PRE + SUDDEN_POST + 2:
        return []
    import cv2

    h, w = track.thumbs[0].shape[:2]
    grid = SUDDEN_GRID if h >= w else SUDDEN_GRID[::-1]
    B = np.stack([cv2.resize(t, grid, interpolation=cv2.INTER_AREA) for t in track.thumbs]).astype(np.float32)
    ts = np.asarray(track.times, dtype=float) if track.times is not None and len(track.times) else np.arange(track.n) / track.fps
    edges = sorted(int(x) for x in bounds if 0 < int(x) < track.n)
    spans = [(int(a), int(z)) for a, z in (skip or [])]
    found: list[dict] = []
    for a, z in zip([0] + edges, edges + [track.n]):
        for i in range(a + SUDDEN_PRE, z - SUDDEN_POST):
            if any(sa - 1 <= i <= sz + 1 for sa, sz in spans):
                continue
            before = B[i - SUDDEN_PRE:i]
            ref = np.median(before, axis=0)
            mask = ((before.max(axis=0) - before.min(axis=0)) < SUDDEN_STILL) & (np.abs(B[i] - B[i - 1]) > SUDDEN_JUMP) \
                & (np.abs(B[i:i + SUDDEN_POST + 1] - ref).min(axis=0) > SUDDEN_JUMP * SUDDEN_KEEP)
            if not mask.any():
                continue
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
            k, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for x, y, bw, bh, cells in stats[1:k]:
                area = cells / mask.size
                box = [x / grid[0], y / grid[1], (x + bw) / grid[0], (y + bh) / grid[1]]
                pw, ph = (box[2] - box[0]) * w, (box[3] - box[1]) * h
                if not SUDDEN_AREA[0] <= area <= SUDDEN_AREA[1] or pw / max(ph, 1e-6) > SUDDEN_MAX_ASPECT:
                    continue
                if x == 0 or y == 0 or x + bw >= grid[0] or y + bh >= grid[1]:
                    continue  # reaches the edge of the picture: an arm or a body coming in, not something appearing
                found.append({"t": round(float(ts[i]), 3), "frame": i, "area": round(float(area), 4), "box": [round(float(v), 3) for v in box]})
    keep = sorted(found, key=lambda f: -f["area"])[:top or max(SUDDEN_TOP, int(float(ts[-1]) / 10))]
    return sorted(keep, key=lambda f: f["t"])


def measured(track, bounds: list[int], skip: list[tuple[int, int]] | None = None) -> dict:
    """What the frames say, for the reader to check an explanation against: the cuts and the sudden local changes."""
    if track is None or track.n == 0:
        return {"cuts": [], "sudden": [], "frame_s": 0.04}
    ts = np.asarray(track.times, dtype=float) if track.times is not None and len(track.times) else np.arange(track.n) / track.fps
    return {"cuts": [round(float(ts[int(b)]), 3) for b in bounds if 0 < int(b) < track.n], "sudden": sudden_changes(track, bounds, skip=skip),
            "frame_s": round(float(np.median(np.diff(ts))), 4) if len(ts) > 1 else 0.04}


def _measured_lines(m: dict | None, t0: float = 0.0, t1: float = 1e9) -> dict:
    m = m or {}
    return {"cuts": [f"{c:.2f} 편집점" for c in m.get("cuts") or [] if t0 <= c <= t1],
            "sudden": [f"{x['t']:.2f} 국부 돌변, 영역{','.join(f'{v:.2f}' for v in x['box'])}, 화면 점유{x['area']:.1%}, 앞뒤에 컷 없음"
                       for x in m.get("sudden") or [] if t0 <= x["t"] <= t1]}


def shown_guess(ex: dict) -> str:
    """The guess as a viewer reads it: an unsettled one says so on the diagram and in the clip."""
    g = ex.get("guess") or ""
    return T("확인 필요 |", "To confirm | ") + g if g and ex.get("doubts") else g


_NEG_CUT = re.compile(
    r"(?:没有?|无|未|并非|不是|不靠|零)\s*(?:剪辑|切镜|跳切|跳剪|转场|剪断|剪了?一刀|切了?一刀|拼接)|一镜到底|원 ?테이크"
    r"|(?:편집점?|컷|점프 ?컷|하드 ?컷|전환|이어 ?붙[인임]|자르[지진])[^.。,，;；]{0,8}?(?:없|않|아니|아닌)"
    r"|\b(?:no|without(?:\s+a)?|not\s+a)\s+(?:cut|jump[\s-]?cut|edit)\b", re.I,
)
CUT_WORDS = re.compile(
    r"剪辑|跳切|跳剪|切镜|硬切|暗切|藏剪|剪断|转场|剪了?一刀|切了?一刀|剪掉|剪去|拼接"
    r"|편집|점프 ?컷|하드 ?컷|숨긴 컷|컷 ?(?:했|됐|전환|편집)|잘라|잘랐|잘렸|장면 전환|이어 ?붙"
    r"|\bjump[\s-]?cut\b|\bhard\s+cut\b|\bhidden\s+cut\b|\bcut\s+(?:away|to|here|at|between|out)\b|\bedit(?:ed|ing)?\b", re.I,
)


def _claims_cut(text: str) -> bool:
    return bool(CUT_WORDS.search(_NEG_CUT.sub(" ", text or "")))


def check_explain(ex: dict, m: dict | None) -> list[str]:
    """Why an explanation is not settled: nobody checked the frame before the change, the reader is not sure, or it
    disagrees with the measured cuts. The answer stays, marked as to be confirmed."""
    doubts = []
    claim = " ".join(str(ex.get(k) or "") for k in ("guess", "why"))
    if not ex.get("before"):
        doubts.append(T("변화 직전 프레임을 확인하지 않음", "the frame before the change was not checked"))
    if ex.get("sure") != "seen":
        doubts.append({"likely": T("수법이 직접 보이지 않음", "the method is not directly visible"),
                       "unknown": T("어떻게 했는지 설명 불가", "how it is done is unclear")}.get(ex.get("sure"), T("확신 정도를 밝히지 않음", "no confidence given")))
    key = next((s["t"] for s in ex.get("steps") or [] if s.get("key")), None)
    if m and key is not None and m.get("cuts") is not None:
        near = 1.5 * float(m.get("frame_s") or 0.04)
        at_cut = any(abs(c - key) <= near for c in m["cuts"])
        says_cut = _claims_cut(claim)
        if says_cut and not any(abs(c - key) <= max(near, 0.25) for c in m["cuts"]):
            doubts.append(T("설명에는 편집이 있다고 하나 프레임 단위로 편집점이 측정되지 않음", "the explanation says there is a cut here, but none was measured"))
        elif at_cut and not says_cut:
            doubts.append(T("이 프레임에서 편집점이 측정됐는데 설명에 언급이 없음", "a cut was measured at this frame and the explanation does not mention it"))
    return doubts


def genre(b: dict) -> str:
    """"magic" when the title, the words or the VLM say so; "drama" for a story; else ""."""
    src = b.get("source") or {}
    meta = b.get("platform_meta") or {}
    w = b.get("whole_video_vlm") or {}
    title = " ".join(str(x) for x in (src.get("filename"), meta.get("title"), meta.get("desc")) if x)
    said = " ".join(str(ln.get("text") or "") for ln in (b.get("speech") or {}).get("lines") or [])
    seen = " ".join(str(w.get(k) or "") for k in ("summary", "format"))
    if MAGIC.search(title) or MAGIC.search(seen) or len(MAGIC.findall(said)) >= 2:
        return "magic"
    if re.search(r"剧情|스토리", str(w.get("format") or "")) or re.search(r"短剧|剧情|숏드라마|단막극|스토리|drama", title, re.I):
        return "drama"
    return ""


# ------------------------------------------------------------------ answers ----------------------------------------

_P = re.compile(r"^(?:0?\.\d+|1(?:\.0+)?)$")


def _secs(s: str) -> float | None:
    from .vlm import _sec

    return _sec(s)


def parse_found(ans: dict, dur: float) -> list[dict]:
    """{"moments": ["62.0-70.0 reveal .9 what", {...}]} -> [{"t0", "t1", "kind", "p", "what"}]."""
    out = []
    for m in (ans or {}).get("moments") or []:
        if isinstance(m, dict):
            t0, t1 = _secs(m.get("t0", m.get("start"))), _secs(m.get("t1", m.get("end")))
            kind, p, what = str(m.get("kind") or ""), m.get("p", 0.8), str(m.get("what") or "")
        elif isinstance(m, str):
            parts = m.strip().split(None, 3)
            if not parts or "-" not in parts[0].lstrip("-"):
                continue
            a, _, z = parts[0].partition("-")
            t0, t1 = _secs(a), _secs(z)
            kind = parts[1] if len(parts) > 1 else ""
            rest = parts[2:]
            p = 0.8
            if rest and _P.match(rest[0]):
                p = float(rest[0])
                rest = rest[1:]
            what = " ".join(rest)
        else:
            continue
        if t0 is None or t1 is None or kind not in KIND_CRITERIA:
            continue
        t0, t1 = max(0.0, min(t0, t1)), min(dur, max(t0, t1))
        try:
            p = float(p)
        except (TypeError, ValueError):
            p = 0.8
        if t1 - t0 >= 0.3:
            out.append({"t0": round(t0, 2), "t1": round(t1, 2), "kind": kind, "p": round(p, 2), "what": what.strip()[:120]})
    return sorted(out, key=lambda m: m["t0"])[:MAX_MOMENTS]


def _tile(v, n: int) -> tuple[int, int] | str | None:
    """"07" -> (7, 7); "07-09" -> (7, 9); "before" / "after"; anything else None."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = str(int(v))
    if not isinstance(v, str):
        return None
    v = v.strip().split()[0] if v.strip() else ""
    if v in ("before", "after"):
        return v
    a, _, z = v.partition("-")
    try:
        i, j = int(a), int(z) if z else int(a)
    except ValueError:
        return None
    if not (0 <= i < n and 0 <= j < n):
        return None
    return (min(i, j), max(i, j))


def _yes(v) -> tuple[bool, float]:
    if isinstance(v, bool):
        return v, 1.0
    s = str(v or "yes").strip().split()
    p = float(s[1]) if len(s) > 1 and _P.match(s[1]) else 0.9
    return s[0].lower() not in ("no", "false", "否", "아니", "아니오", "아니요"), p


# ------------------------------------------------------------------ sheets -----------------------------------------

def _tile_w(info, look: str, area: float | None = None) -> int:
    import math

    dw, dh = info.display_size if hasattr(info, "display_size") else (info.width, info.height)
    aspect = dw / dh if dw and dh else 16 / 9
    return max(40, int(round(math.sqrt((area or TILE_AREA[look]) * aspect))))


def _thumbs(video: str, step: float) -> np.ndarray | None:
    """16x16 RGB thumbnails every `step` s, one decode pass; None when ffmpeg fails."""
    import subprocess

    r = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-an", "-vf", f"fps=1/{step:.4f},scale=16:16:flags=area",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return None
    a = np.frombuffer(r.stdout, dtype=np.uint8)
    n = a.size // (16 * 16 * 3)
    return a[: n * 768].reshape(n, 768).astype(np.float32) if n else None


def overview_times(video: str, dur: float, n: int) -> list[float]:
    """n overview times picked by picture change: dense where things move, sparse where nothing does (near-duplicate
    frames merge), with FIND_TIME_SHARE spread by time; uniform when the thumbnails can't be read."""
    uniform = [round(float(t), 2) for t in np.linspace(0.0, max(dur - 0.05, 0.0), n)]
    step = max(FIND_FINE, dur / (n * 8))
    th = _thumbs(video, step)
    if th is None or len(th) < 3 or len(th) <= n:
        return uniform if th is None or len(th) < 3 else [round(i * step, 2) for i in range(len(th)) if i * step < dur]
    diff = np.r_[0.0, np.abs(np.diff(th, axis=0)).mean(axis=1)]
    total = float(diff.sum())
    if total <= 1e-6:
        return uniform
    c = np.cumsum(diff * (1 - FIND_TIME_SHARE) / total + FIND_TIME_SHARE / len(diff))
    idx = np.unique(np.searchsorted(c, np.linspace(c[0], c[-1], n)).clip(0, len(th) - 1))
    return [round(float(i * step), 2) for i in idx if i * step < dur]


def _blocks_sheets(video: str, info, blocks: list[tuple[str, list[float], list[str]]], look: str, out: Path, stem: str,
                   area: float | None = None) -> list[str]:
    """Titled rows of tiles packed onto as few sheets as the reader takes in unshrunk; -> sheet paths (relative)."""
    from .survey import _cols, _grab, _grid, _pack, _sheet

    tw = _tile_w(info, look, area)
    ims = []
    for title, times, labels in blocks:
        grid = _grid(_grab(video, info, times, width=tw), labels, [0.0] * len(times), [False] * len(times),
                     cols=_cols(tw, len(times)), tile_w=tw)
        ims.append((title, grid))
    paths = []
    for p, rows in enumerate(_pack([im for _, im in ims]), start=1):
        rel = f"moments/look/{stem}_{p:02d}.jpg"
        _sheet([[ims[k] for k in r] for r in rows], out / rel)
        paths.append(rel)
    return paths


def _lines_text(lines: list[dict], t0: float = 0.0, t1: float = 1e9) -> list[str]:
    from .prosody import EMOTION

    out = []
    for ln in lines or []:
        if t0 <= float(ln.get("start", 0)) <= t1:
            tag = EMOTION.get(ln.get("emotion") or "", "") or ""
            ev = ln.get("event") or ""
            extra = " [" + "/".join(x for x in (tag, ev) if x) + "]" if (tag or ev) else ""
            out.append(f"{float(ln['start']):.1f} {ln.get('speaker') or ''} {str(ln.get('text') or '')[:60]}{extra}".replace("  ", " "))
    return out


def _screen_text(b: dict, t0: float = 0.0, t1: float = 1e9, cap: int = 300) -> list[str]:
    """Text read off the frames (subtitles, styled text, labels), once each: often says what happens ("갑자기 나타남!")."""
    out, seen = [], set()
    for c in (b.get("packaging") or {}).get("text_cues") or []:
        t, x = c.get("t0"), str(c.get("text") or "").strip()
        if t is None or not x or x in seen or not (t0 <= float(t) <= t1) or c.get("kind") == "scene":
            continue
        seen.add(x)
        out.append(f"{float(t):.1f} {x[:40]}")
    if len(out) > cap:  # spread over the whole video, not its first minutes
        out = [out[int(i)] for i in np.linspace(0, len(out) - 1, cap).round()]
    return out


def _zoom_cmd(video: str, out: Path) -> str:
    # run from the package directory: `tiles .` finds the video, so the task files carry no local path
    return ("rea-video tiles . --start {start} --end {end} --every {every} --cell 320 [--focus x0,y0,x1,y1 --cell 480] "
            "-o 'moments/look/zoom/{name}.jpg'")


def _grid_cmd(video: str, out: Path) -> str:
    return "rea-video tiles . --start {t} --end {t_end} --every 1 --cols 1 --cell 960 --grid -o 'moments/look/zoom/grid_{t}.jpg'"


def find_task(b: dict, out: Path, info) -> dict:
    video, dur = b["source"]["path"], float(b["source"]["duration"])
    every = min(FIND_EVERY[1], max(FIND_EVERY[0], dur / FIND_TILES))
    n = min(FIND_TILES, max(12, int(dur / every)))
    times = overview_times(video, dur, n)
    area = min(FIND_AREA_MAX, TILE_AREA["find"] * FIND_TILES / max(1, len(times)) * 0.5) if len(times) < FIND_TILES else None
    area = max(area, TILE_AREA["find"]) if area else None
    from .survey import _cols

    tw = _tile_w(info, "find", area)
    per_row = _cols(tw, len(times))
    blocks = []
    for k in range(0, len(times), per_row):
        row = times[k:k + per_row]
        blocks.append((f"{fmt_time(row[0])} – {fmt_time(row[-1])}", row, [f"{t:.1f}" for t in row]))
    images = _blocks_sheets(video, info, blocks, "find", out, "find", area=area)
    g = (b.get("moments") or {}).get("genre", "")
    w = b.get("whole_video_vlm") or {}
    state = {"video": video, "zoom_cmd": _zoom_cmd(video, out), "duration": round(dur, 2), "genre": g or None, "lines": _lines_text((b.get("speech") or {}).get("lines")),
             "screen_text": _screen_text(b),
             "hints": [f"{h['t']:.1f} {'、'.join(h['why'])}" for h in (b.get("moments") or {}).get("hints") or []],
             "measured": _measured_lines((b.get("moments") or {}).get("measured")),
             **({"summary": w["summary"]} if w.get("summary") else {}),
             "overview": "칸은 화면 변화에 따라 추출: 움직임이 많은 곳은 촘촘하고 정지한 곳은 성김(거의 같은 프레임은 합침), 왼쪽 위가 초"}
    instr = FIND_INSTRUCTIONS.replace("<FOCUS>", FOCUS.get(g, FOCUS[""])).replace("<MAX>", str(MAX_MOMENTS))
    return {"id": "find", "images": images, "instructions": instr, "state": state,
            "questions": {"moments": {"type": "list", "kinds": KIND_CRITERIA}}, "answer_template": {"filled": True, "moments": []}}


def _pin_times(t0: float, t1: float, fps: float, n: int) -> list[float]:
    step = max(1.0 / max(fps, 1.0), (t1 - t0) / max(1, n - 1))
    return [round(float(t), 3) for t in np.arange(t0, t1 + 1e-6, step)][:n]


def pin_task(b: dict, out: Path, info, found: list[dict], rnd: int, spans: dict[str, tuple[float, float]] | None = None,
             dense: bool = False) -> dict:
    """One look at several stretches; spans overrides a stretch's range (a moved or a frame-by-frame look)."""
    video, dur = b["source"]["path"], float(b["source"]["duration"])
    fps = float(b["source"].get("fps") or 30)
    lines = (b.get("speech") or {}).get("lines")
    blocks, state = [], {}
    for m in found:
        t0, t1 = (spans or {}).get(m["id"], (m["t0"], m["t1"]))
        if not dense:  # the reader's range as given; a very short one widened, a very long one kept to its middle
            mid, half = (t0 + t1) / 2, max(PIN_SPAN[0], min(PIN_SPAN[1], t1 - t0)) / 2
            t0, t1 = max(0.0, mid - half), min(dur, mid + half)
        times = _pin_times(t0, t1, fps, FRAME_TILES if dense else PIN_TILES[0] if t1 - t0 <= PIN_LONG else PIN_TILES[1])
        blocks.append((f"{m['id']} {m['kind']}  {fmt_time(t0)} – {fmt_time(t1)}", times, [f"{j:02d} {t:.2f}" for j, t in enumerate(times)]))
        state[m["id"]] = {"kind": m["kind"], "what": m.get("what", ""), "times": times,
                          "lines": _lines_text(lines, t0 - 1.0, t1 + 1.0), "screen_text": _screen_text(b, t0 - 1.0, t1 + 1.0, cap=20)}
    images = _blocks_sheets(video, info, blocks, "pin", out, f"pin_r{rnd}")
    if dense:
        return {"id": f"pin_r{rnd}", "images": images, "instructions": FRAME_INSTRUCTIONS, "state": state,
                "questions": {"per": "stretch", "reveal": ROLE_CRITERIA["reveal"]},
                "answer_template": {"filled": True, **{m["id"]: {"reveal": ""} for m in found}}}
    return {"id": f"pin_r{rnd}", "images": images, "instructions": PIN_INSTRUCTIONS,
            "state": {"video": video, "zoom_cmd": _zoom_cmd(video, out), **state},
            "questions": {"per": "stretch", "roles": ROLE_CRITERIA, "kinds": KIND_CRITERIA},
            "answer_template": {"filled": True, **{m["id"]: {} for m in found}}}


def explain_task(b: dict, out: Path, info, items: list[dict]) -> dict:
    """Each moment from setup to just after the change, closer than the pin look, for the steps."""
    video, dur = b["source"]["path"], float(b["source"]["duration"])
    fps = float(b["source"].get("fps") or 30)
    lines = (b.get("speech") or {}).get("lines")
    blocks, state = [], {}
    for it in items:
        fr = it["frames"]
        t1 = min(dur, max(it["t"] + 0.8, fr.get("reaction", 0.0)))
        t0 = max(0.0, min(fr.values()) - 0.5, t1 - EXPLAIN_LONG)
        times = _pin_times(t0, t1, fps, EXPLAIN_TILES)
        blocks.append((f"{it['id']} {it['kind']}  {fmt_time(t0)} – {fmt_time(t1)}", times, [f"{j:02d} {t:.2f}" for j, t in enumerate(times)]))
        state[it["id"]] = {"kind": it["kind"], "what": it.get("what", ""), "how": it.get("how", ""),
                           "frames": {r: fr[r] for r in ROLES if r in fr}, "times": times,
                           "measured": _measured_lines((b.get("moments") or {}).get("measured"), t0, t1),
                           "lines": _lines_text(lines, t0 - 1.0, t1 + 1.0), "screen_text": _screen_text(b, t0 - 1.0, t1 + 1.0, cap=20)}
    images = _blocks_sheets(video, info, blocks, "explain", out, "explain")
    return {"id": "explain", "images": images, "instructions": EXPLAIN_INSTRUCTIONS,
            "state": {"video": video, "zoom_cmd": _zoom_cmd(video, out), "grid_cmd": _grid_cmd(video, out), **state},
            "questions": {"per": "moment", "fields": ["steps", "frames", "focus", "what", "seen", "before", "guess", "sure", "why"]},
            "answer_template": {"filled": True, **{it["id"]: {"steps": [], "frames": "", "focus": "", "what": "", "seen": "", "before": "", "guess": "", "sure": "", "why": ""}
                                                for it in items}}}


_STEP = re.compile(r"^\s*(\*)?\s*(\d+(?::\d+)?(?:\.\d+)?)\s*s?\s+(.+?)\s*(?:@\s*([01]?\.\d+|[01])\s*[,，]\s*([01]?\.\d+|[01]))?\s*$")


def _frac(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if 0.0 <= x <= 1.0 else None


def parse_steps(v, dur: float) -> list[dict]:
    """["*5.1 손가락 틈 아래에 호두가 나타남 @.36,.73", ...] or dicts -> [{t, text, key?, at?}] in time order; one key step at most."""
    out = []
    for s in v if isinstance(v, list) else []:
        if isinstance(s, dict):
            t = _secs(str(s.get("t", "")))
            text, key = str(s.get("text") or "").strip(), bool(s.get("key"))
            at = s.get("at") if isinstance(s.get("at"), (list, tuple)) and len(s.get("at")) == 2 else None
            at = (_frac(at[0]), _frac(at[1])) if at else None
        else:
            raw = str(s)
            whole = bool(re.search(r"\s*@\s*(全|전체|full)\s*$", raw, re.I))
            m = _STEP.match(re.sub(r"\s*@\s*(全|전체|full)\s*$", "", raw, flags=re.I))
            if not m:
                continue
            t, text, key = _secs(m.group(2)), m.group(3).strip(), bool(m.group(1))
            at = (_frac(m.group(4)), _frac(m.group(5))) if m.group(4) else None
        if t is None or not text or not (0.0 <= t <= dur):
            continue
        st = {"t": round(float(t), 2), "text": text[:40]}
        if (s.get("whole") if isinstance(s, dict) else whole):
            st["whole"] = True
        if key:
            st["key"] = True
        if at and None not in at:
            st["at"] = [round(at[0], 3), round(at[1], 3)]
        out.append(st)
    out.sort(key=lambda x: x["t"])
    keys = [s for s in out if s.get("key")]
    for s in keys[1:]:
        s.pop("key")
    if len(out) > MAX_STEPS:
        rest = [s for s in out if not s.get("key")][:MAX_STEPS - len(keys[:1])]
        out = sorted(rest + keys[:1], key=lambda x: x["t"])
    return out


def _box(v) -> list[float] | None:
    xs = [_frac(x) for x in re.split(r"[\s,，]+", str(v).strip())] if v else []
    if len(xs) != 4 or None in xs or xs[2] - xs[0] < 0.05 or xs[3] - xs[1] < 0.05:
        return None
    return [round(x, 3) for x in xs]


def _window(v, dur: float) -> list[float] | None:
    """"4.83-5.37" -> [4.83, 5.37]: the change frame by frame, at most WINDOW_MAX s."""
    m = re.match(r"^\s*([\d:.]+)\s*[-–~]\s*([\d:.]+)\s*s?\s*$", str(v or ""))
    if not m:
        return None
    a, z = _secs(m.group(1)), _secs(m.group(2))
    if a is None or z is None or not (0.0 <= a < z <= dur) or z - a > WINDOW_MAX:
        return None
    return [round(a, 3), round(z, 3)]


def apply_explain(it: dict, a: dict, dur: float, m: dict | None = None) -> None:
    """The reader's steps onto a moment; a key step moves the change to it (a closer look than the pin rounds)."""
    steps = parse_steps((a or {}).get("steps"), dur)
    if not steps:
        return
    ex = {"steps": steps}
    if _box(a.get("focus")):
        ex["focus"] = _box(a.get("focus"))
    win = _window(a.get("frames"), dur)
    if win:
        ex["frames"] = win
    for k in ("seen", "before", "guess", "why"):
        if str(a.get(k) or "").strip():
            ex[k] = str(a[k]).strip()[:120]
    sure = str(a.get("sure") or "").strip().lower()
    if sure in SURE:
        ex["sure"] = sure
    if it.get("kind") in (None, "reveal", "goof") or any(ex.get(k) for k in ("guess", "before", "sure")):
        doubts = check_explain(ex, m)
        if doubts:
            ex["doubts"] = doubts
    if str(a.get("what") or "").strip():
        it["what"] = str(a["what"]).strip()[:200]
    it["explain"] = ex
    key = next((s for s in steps if s.get("key")), None)
    if key:
        fr = it["frames"]
        it["t"] = fr["reveal"] = key["t"]
        before = [s["t"] for s in steps if s["t"] < key["t"]]
        if fr.get("method", 0) >= key["t"]:
            fr.pop("method")
            if len(before) >= 2:
                fr["method"] = before[-1]
        if fr.get("setup", 0) >= fr.get("method", key["t"]):
            fr["setup"] = before[0] if before else round(max(0.0, key["t"] - 2.0), 3)
        if fr.get("reaction", 1e9) <= key["t"]:
            fr.pop("reaction")
        if it.get("method_span") and it["method_span"][0] >= key["t"]:
            it.pop("method_span")
    ts = [s["t"] for s in steps]
    it["span"] = [round(max(0.0, min(it["span"][0], min(ts) - 1.0)), 2), round(min(dur, max(it["span"][1], max(ts) + 1.5)), 2)]


# ------------------------------------------------------------------ the loop ---------------------------------------

def _paths(out: Path, tid: str) -> tuple[Path, Path]:
    d = out / "moments" / "look"
    return d / f"{tid}.task.json", d / f"{tid}.answer.json"


def _answer(out: Path, tid: str) -> dict | None:
    _, ap = _paths(out, tid)
    if not ap.is_file():
        return None
    try:
        a = read_json(ap)
    except (ValueError, OSError):
        return None
    return a if isinstance(a, dict) and a.get("filled") else None


def _put(out: Path, task: dict) -> None:
    tp, ap = _paths(out, task["id"])
    st = task.get("state") or {}
    write_json(tp, {**task, "state": {**st, "video": Path(st["video"]).name}} if st.get("video") else task)  # no local path on disk
    if not ap.is_file():
        write_json(ap, {**task["answer_template"], "filled": False})


VIDEO_NOTE = ("영상(소리 포함)을 따로 첨부함, 순서: {list}. 변화는 영상을 기준으로 판단하고(연속 동작을 보고 소리를 들음),"
              "이미지의 칸은 시간 대조와 칸 번호 기재용입니다. 영상 속 시간은 클립 시작 기준이므로 전체 영상의 초로 환산해야 합니다(클립 시작 초를 더함).")
CLIP_PAD = 0.5


def _wants_video(client) -> bool:
    """Gemini takes video; an OpenAI-compatible VLM does unless REA_VLM_MEDIA=frames."""
    if getattr(client, "video_ok", False):
        return True
    cfg = getattr(client, "cfg", None)
    return bool(cfg) and getattr(cfg, "media", "both") != "frames"


def _task_clips(task: dict, clip_dir: Path) -> list[tuple[Path, str]]:
    """Clips with sound for a task: the whole video (low res) for the overview, each stretch for a closer look."""
    from .media import cut_clip, video_info

    st = task.get("state") or {}
    video = st.get("video")
    if video and not Path(video).is_file():  # task files name the video only: the package knows where it is
        pkg = next((d for d in Path(clip_dir).resolve().parents if (d / "breakdown.json").is_file()), None)
        video = read_json(pkg / "breakdown.json")["source"]["path"] if pkg else None
    if not video or not Path(video).is_file():
        return []
    clip_dir.mkdir(parents=True, exist_ok=True)
    if task["id"] == "find":
        p = clip_dir / "whole_480p.mp4"
        if not p.is_file():
            cut_clip(video, 0.0, video_info(video).duration, p, width=480, audio=True, crf=30)
        return [(p, "전체 영상 0초부터")]
    out = []
    for mid, s in st.items():
        if isinstance(s, dict) and s.get("times"):
            a, z = max(0.0, s["times"][0] - CLIP_PAD), s["times"][-1] + CLIP_PAD
            p = clip_dir / f"{task['id']}_{mid}_{a:.2f}-{z:.2f}.mp4"
            if not p.is_file():
                cut_clip(video, a, z - a, p, width=640, audio=True, crf=24)
            out.append((p, f"{mid} :{a:.2f}초부터"))
    return out


def vlm_asker(client, lang_note: str = ""):
    def ask(task: dict, images: list[Path]) -> dict:
        q = {k: task[k] for k in ("state", "questions")}
        prompt = (f"{task['instructions']}\n\n{lang_note}\n요청:\n{json.dumps(q, ensure_ascii=False)}\n\n"
                  f"JSON만 출력, 형식:{json.dumps(task['answer_template'], ensure_ascii=False)}。")
        media = [(p, "image/jpeg") for p in images]
        clips = []
        if _wants_video(client) and images:
            try:
                clips = _task_clips(task, Path(images[0]).parent / "clips")
            except Exception as exc:  # noqa: BLE001  the images alone still answer
                LOG.warning("special moments: no clip for %s (%s)", task["id"], str(exc)[:80])
        if clips:
            note = VIDEO_NOTE.format(list="；".join(f"영상{k} = {lbl}" for k, (_, lbl) in enumerate(clips, start=1)))
            try:
                got = client.ask_json(prompt + "\n\n" + note, [(p, "video/mp4") for p, _ in clips] + media, max_tokens=3000)
                if isinstance(got, dict) and got:
                    return got
            except Exception as exc:  # noqa: BLE001  a reader that refuses video: ask again with the images
                LOG.warning("special moments: the reader refused the clips (%s); images only", str(exc)[:80])
        got = client.ask_json(prompt, media, max_tokens=3000)
        return got if isinstance(got, dict) else {}
    return ask


def run(b: dict, out: Path, asker=None) -> dict:
    """Advance the look as far as the answers allow. With `asker` (a VLM) each task is answered at once; without it
    the waiting answer files are returned for an agent to fill, then this runs again.
    -> {"status": "done" | "waiting", ...}; when done, b["moments"]["items"] holds the moments."""
    from .media import video_info
    import shutil

    out = Path(out)
    video = b["source"]["path"]
    info = video_info(video)
    dur = float(b["source"]["duration"])
    mo = b.setdefault("moments", {})
    meta_p = out / "moments" / "look" / "look.json"
    meta = read_json(meta_p) if meta_p.is_file() else {}
    src = {"sha256_head": b["source"].get("sha256_head"), "version": VERSION}
    if meta.get("source") != src:
        for p in (out / "moments" / "look").glob("*") if (out / "moments" / "look").is_dir() else []:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        mo.pop("items", None)
        mo["status"] = "pending"
        meta = {"source": src, "rounds": []}

    def step(task: dict) -> dict | None:
        if not _paths(out, task["id"])[0].is_file():
            _put(out, task)
        got = _answer(out, task["id"])
        if got is None and asker is not None:
            got = {"filled": True, "by": "vlm", **(asker(task, [out / im for im in task["images"]]) or {})}
            write_json(_paths(out, task["id"])[1], got)
        return got

    def waiting(task: dict) -> dict:
        mo.pop("items", None)
        mo["status"] = "pending"
        tp, ap = _paths(out, task["id"])
        return {"status": "waiting", "stage": task["id"], "tasks": [str(tp)], "waiting": [str(ap)],
                "images": [str(out / im) for im in task["images"]]}

    # ---- find
    tp, _ = _paths(out, "find")
    task = read_json(tp) if tp.is_file() else find_task(b, out, info)
    ans = step(task)
    if ans is None:
        write_json(meta_p, meta)
        return waiting(task)
    found = parse_found(ans, dur)
    for k, m in enumerate(found, start=1):
        m["id"] = f"M{k}"
    by = ans.get("by") or "agent"
    if not found:
        mo.update(items=[], looked_by=by, status="done")
        write_json(meta_p, meta)
        return {"status": "done", "moments": 0}

    # ---- pin: a round for every stretch, then one closer look where the change fell between tiles or outside
    state: dict[str, dict] = {m["id"]: {"m": m} for m in found}
    spans: dict[str, tuple[float, float]] = {}
    todo = [m for m in found]
    rnd = 0
    dense = False
    while todo and rnd < 3:
        rnd += 1
        tid = f"pin_r{rnd}"
        tp, _ = _paths(out, tid)
        task = read_json(tp) if tp.is_file() else pin_task(b, out, info, todo, rnd, spans, dense=dense)
        ans = step(task)
        if ans is None:
            write_json(meta_p, meta)
            return waiting(task)
        nxt, nspans, ndense = [], {}, False
        for m in todo:
            st = task["state"].get(m["id"]) or {}
            times = st.get("times") or []
            a = ans.get(m["id"]) if isinstance(ans.get(m["id"]), dict) else {}
            s = state[m["id"]]
            if not dense:
                keep, p = _yes(a.get("keep"))
                s.update(keep=keep, p=p)
                if not keep:
                    continue
                kind = str(a.get("kind") or "").split()[0] if str(a.get("kind") or "").strip() else ""
                if kind in KIND_CRITERIA:
                    s["kind"] = m["kind"] = kind
                for k in ("what", "how"):
                    if a.get(k):
                        s[k] = str(a[k]).strip()[:200]
                if s.get("what"):
                    m["what"] = s["what"]  # the next look shows the reader's latest words
                for r in ROLES:
                    v = _tile(a.get(r), len(times))
                    if isinstance(v, tuple):
                        s.setdefault("frames", {})[r] = round((times[v[0]] + times[v[1]]) / 2, 3) if r != "reveal" else times[v[1]]
                        if r == "method" and v[1] > v[0]:
                            s["method_span"] = [times[v[0]], times[v[1]]]
                    if r == "reveal":
                        if v in ("before", "after") and not s.get("moved"):  # outside the stretch: move it once
                            s["moved"] = True
                            w = times[-1] - times[0] if times else 6.0
                            c = (times[0] - w / 2) if v == "before" else (times[-1] + w / 2)
                            nspans[m["id"]] = (max(0.0, c - w / 2), min(dur, c + w / 2))
                            nxt.append(m)
                        elif isinstance(v, tuple) and v[1] > v[0] and v[1] - v[0] <= 2:
                            s["between"] = (times[v[0]], times[v[1]])
            else:
                v = _tile(a.get("reveal"), len(times))
                if isinstance(v, tuple):
                    s.setdefault("frames", {})["reveal"] = times[v[1]] if v[1] > v[0] else times[v[0]]
                elif v in ("before", "after") and times:  # every frame between two tiles: the change is at one end
                    s.setdefault("frames", {})["reveal"] = times[0] if v == "before" else times[-1]
                for k in ("what", "how"):  # a closer look may correct the last one
                    if a.get(k):
                        s[k] = str(a[k]).strip()[:200]
                s.pop("between", None)
        if not nxt and not dense:
            fine = [state[i]["m"] for i in state if state[i].get("between")]
            if fine:
                nxt, ndense = fine, True
                nspans = {m["id"]: state[m["id"]]["between"] for m in fine}
        todo, spans, dense = nxt, nspans, ndense

    items = []
    for s in state.values():
        if not s.get("keep", False) or "reveal" not in (s.get("frames") or {}):
            continue
        m, fr = s["m"], s["frames"]
        rv = fr["reveal"]
        if fr.get("method", 0) > rv:  # a range read the wrong way round: the move comes before the change
            fr.pop("method")
            s.pop("method_span", None)
        if fr.get("setup", 0) > rv:
            fr.pop("setup")
        fr.setdefault("setup", round(max(m["t0"], rv - 2.0), 3))
        fr.setdefault("method", round(max(fr["setup"], rv - 0.5), 3))
        items.append({"kind": s.get("kind") or m["kind"], "t": rv, "frames": {r: fr[r] for r in ROLES if r in fr},
                      **({"method_span": s["method_span"]} if s.get("method_span") else {}),
                      "span": [round(max(0.0, min(m["t0"], min(fr.values()) - 1.0)), 2), round(min(dur, max(m["t1"], max(fr.values()) + 1.5)), 2)],
                      "what": s.get("what") or m.get("what", ""), "how": s.get("how", ""), "p": s.get("p", m.get("p")), "by": by})
    items.sort(key=lambda x: x["t"])
    for k, it in enumerate(items, start=1):
        it["id"] = f"M{k}"

    # ---- explain: the steps, for the diagram and the reveal clip
    if items:
        tp, _ = _paths(out, "explain")
        task = read_json(tp) if tp.is_file() else explain_task(b, out, info, items)
        ans = step(task)
        if ans is None:
            write_json(meta_p, meta)
            return waiting(task)
        for it in items:
            a = ans.get(it["id"])
            if isinstance(a, dict):
                apply_explain(it, a, dur, mo.get("measured"))
    mo.update(items=items, looked_by=by, status="done")
    write_json(meta_p, meta)
    return {"status": "done", "moments": len(items)}


# ------------------------------------------------------------------ export -----------------------------------------

def export(b: dict, out: Path) -> None:
    """Per moment: a clip with sound, the key frames full size and one picture (moments/M1.jpg): the numbered step
    diagram when the moment was explained, else a strip of the key frames; plus the reveal clip (moments/M1_reveal.mp4)."""
    import hashlib

    from .i18n import lang
    from .media import cut_clip, extract_frame
    from . import reveal

    items = (b.get("moments") or {}).get("items") or []
    if not items:
        return
    out = Path(out)
    video = b["source"]["path"]
    if not Path(video).is_file():
        return
    d = out / "moments"
    d.mkdir(parents=True, exist_ok=True)
    rot = b["source"].get("rotation") in (90, 270)
    sw0, sh0 = int(b["source"].get("width") or 0), int(b["source"].get("height") or 0)
    sw, sh = (sh0, sw0) if rot else (sw0, sh0)
    w = min(1080, sw or 1080)
    sig_p = d / ".export.json"
    sigs = read_json(sig_p) if sig_p.is_file() else {}
    for it in items:
        files = {}
        for r, t in it["frames"].items():
            p = d / f"{it['id']}_{r}_{t:.2f}s.jpg"
            if not p.is_file():
                extract_frame(video, t, p, width=w)
            files[r] = p.name
        a, z = it["span"]
        clip = d / f"{it['id']}_{a:.1f}-{z:.1f}s.mp4"
        if not clip.is_file():
            try:
                cut_clip(video, a, min(30.0, z - a), clip, width=720, audio=bool(b["source"].get("has_audio")), crf=23)
            except Exception:  # noqa: BLE001  the frames still stand without the clip
                clip = None
        strip = d / f"{it['id']}.jpg"
        ex = it.get("explain") or {}
        rv = None
        sl = None
        strip.unlink(missing_ok=True)
        if ex.get("steps"):
            box = reveal.zoom_box(ex.get("focus"), [tuple(s["at"]) for s in ex["steps"] if s.get("at") and not s.get("whole")], sw, sh) if sw and sh else None
            steps = [dict(s) for s in ex["steps"]]
            if box:  # a ring outside the zoom would be drawn off the picture: drop it on the copy only
                bx = (box[0] / sw, box[1] / sh, (box[0] + box[2]) / sw, (box[1] + box[3]) / sh)
                for s in steps:
                    if s.get("at") and not s.get("whole") and not (bx[0] <= s["at"][0] <= bx[2] and bx[1] <= s["at"][1] <= bx[3]):
                        s.pop("at")
            notes = [(k, T(lbl, en) + (shown_guess(ex) if k == "guess" else ex[k])) for k, lbl, en in (("seen", "보이는 것:", "Seen: "), ("guess", "보이지 않는 것:", "Not on screen: "),
                                                                 ("why", "못 알아챈 이유:", "Why it's missed: ")) if ex.get(k)]
            title = f"{it['id']} · {KIND.get(it['kind'], it['kind'])}" + (f" · {it['what'][:60]}" if it.get("what") else "")
            sub = T("{a}–{b}, {z}빨간 원 = 봐야 할 곳", "{a}–{b}, {z}red ring = where to look", a=fmt_time(steps[0]["t"])[:-2],
                    b=fmt_time(steps[-1]["t"])[:-2], z=T("부분 확대;", "zoomed; ") if box else "")
            kt = next((s["t"] for s in steps if s.get("key")), None)
            fps = float(b["source"].get("fps") or 30)
            win = ex.get("frames") or ([max(0.0, kt - reveal.SEQ_DEFAULT[0]), kt + reveal.SEQ_DEFAULT[1]] if kt is not None else None)
            seq = reveal.seq_times(win[0], win[1], fps, kt) if win else []
            step_ms = round((seq[1] - seq[0]) * 1000) if len(seq) > 1 else 0
            seq_title = T("프레임별 과정 {a:.2f}–{z:.2f}s(칸 간격 약 {ms}밀리초{k}; 앞뒤 회색 칸은 변화 전후 모습)", "Frame by frame {a:.2f}–{z:.2f}s (about {ms} ms apart{k}; grey tiles: before and after)",
                          a=win[0], z=win[1], ms=step_ms, k=T(", 빨간 테두리가 핵심 프레임", ", key frame in red") if kt is not None else "") if seq else ""
            reveal.diagram(video, steps, box, title, sub, notes, strip, seq=seq, seq_title=seq_title, key=kt,
                           seq_labels=(T("전", "before "), T("후", "after ")))
            kt = kt if kt is not None else it["t"]
            sig = hashlib.sha1(json.dumps([lang(), sw, sh, box, steps, shown_guess(ex), win], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]
            fresh = sigs.get(it["id"]) == sig
            rp = d / (f"{it['id']}_reveal_{kt:.2f}s" + (f"_{win[0]:.2f}-{win[1]:.2f}" if ex.get("frames") else "") + ".mp4")
            if not fresh:
                rp.unlink(missing_ok=True)
            try:
                rv = rp if rp.is_file() else reveal.reveal_clip(
                    video, bool(b["source"].get("has_audio")), (sw, sh), float(b["source"]["duration"]), tuple(it["span"]), steps,
                    box, shown_guess(ex), rp, {"speed": T("원속", "Speed"), "slow": T("슬로 1/{n}", "Slow 1/{n}"),
                                                   "hold": T("정지 {t:.2f}s", "Hold {t:.2f}s"), "react": T("반응", "Reaction")},
                    window=tuple(ex["frames"]) if ex.get("frames") else None)
            except Exception:  # noqa: BLE001  the diagram and the plain clip still stand
                rv = None
            if sw and sh:
                win_s = ex.get("frames") or ([max(0.0, kt - reveal.SEQ_DEFAULT[0]), kt + reveal.SEQ_DEFAULT[1]] if kt is not None else None)
                if win_s:
                    sp = d / f"{it['id']}_slow_{win_s[0]:.2f}-{win_s[1]:.2f}.mp4"
                    if not fresh:
                        sp.unlink(missing_ok=True)
                    key_step = next((s for s in steps if s.get("key")), None)
                    try:
                        sl = sp if sp.is_file() else reveal.slow_clip(
                            video, (sw, sh), float(b["source"]["duration"]), fps, tuple(win_s), kt, box,
                            tuple(key_step["at"]) if key_step and key_step.get("at") else None, sp,
                            {"slow": T("프레임별 슬로 {i}/{n}", "Frame by frame {i}/{n}"), "pre": T("슬로 · 전", "Slow · before"),
                             "post": T("슬로 · 후", "Slow · after"),
                             "key": key_step["text"] if key_step else ""})
                    except Exception:  # noqa: BLE001
                        sl = None
            sigs[it["id"]] = sig
        if not strip.is_file():
            _strip([(d / files[r], ROLE[r], it["frames"][r]) for r in ROLES if r in files], strip)
        it["files"] = {"frames": files, "strip": f"moments/{strip.name}", **({"clip": f"moments/{clip.name}"} if clip else {}),
                       **({"reveal": f"moments/{rv.name}"} if rv else {}), **({"slow": f"moments/{sl.name}"} if sl else {})}
        keep = set(files.values()) | {Path(x).name for x in (clip, rv, sl) if x}
        for p in d.glob(f"{it['id']}_*"):  # files of an earlier answer (other times) go
            if p.name not in keep:
                p.unlink()
    write_json(sig_p, sigs)


def _strip(cells: list[tuple[Path, str, float]], out: Path, h: int = 360) -> None:
    from PIL import Image, ImageDraw

    from .visual import _font

    ims = []
    font = _font(20)
    for p, label, t in cells:
        try:
            im = Image.open(p).convert("RGB")
        except OSError:
            continue
        im = im.resize((max(1, int(im.width * h / im.height)), h))
        dr = ImageDraw.Draw(im)
        text = f"{label} {t:.1f}s"
        dr.rectangle([0, 0, int(dr.textlength(text, font=font)) + 10, 28], fill=(0, 0, 0))
        dr.text((5, 3), text, fill=(255, 255, 255), font=font)
        ims.append(im)
    if not ims:
        return
    sheet = Image.new("RGB", (sum(i.width for i in ims) + 6 * (len(ims) - 1), h), (255, 255, 255))
    x = 0
    for im in ims:
        sheet.paste(im, (x, 0))
        x += im.width + 6
    sheet.save(out, quality=88)


# ------------------------------------------------------------------ text -------------------------------------------

def report_md(b: dict) -> list[str]:
    """The report's own block: every moment with its strip, what happens, how, and the clip."""
    mo = b.get("moments") or {}
    items = mo.get("items") or []
    if not items:
        return []
    L = ["", T("## 특별한 순간", "## Special moments"), ""]
    for it in items:
        L += [T("### {id} · {k} · {t}", "### {id} · {k} · {t}", id=it["id"], k=KIND.get(it["kind"], it["kind"]), t=fmt_time(it["t"])[:-2]), ""]
        f = it.get("files") or {}
        if f.get("strip"):
            L += [f"![{it['id']}]({f['strip']})", ""]
        ex = it.get("explain") or {}
        if f.get("slow"):
            L.append(T("- **공개 순간 슬로**: [{c}]({c})(앞 1초와 뒤 1초는 1/3 속도, 변화 구간은 프레임마다 0.2초 정지, 모두 시간 표시; 핵심 프레임에 원을 치고 정지)",
                       "- **The change, slowed**: [{c}]({c}) (a second before and after at 1/3 speed, the change itself held 0.2 s a frame, all timed; the key frame ringed and held)", c=f["slow"]))
        if f.get("reveal"):
            L += [T("- **공개 숏폼**: [{c}]({c})(원속 → 변화 과정 슬로 확대 → 정지 → 반응)", "- **Reveal clip**: [{c}]({c}) (at speed → the change slowed and zoomed → held → reaction)",
                    c=f["reveal"]), ""]
        if it.get("what"):
            L.append(T("- **무슨 일이 일어났나**: {x}", "- **What happens**: {x}", x=it["what"]))
        for j, st in enumerate(ex.get("steps") or [], start=1):
            L.append(f"  {j}. {st['t']:g}s {'**' + st['text'] + '**' if st.get('key') else st['text']}")
        for k, zh, en in (("seen", "보이는 것", "Seen"), ("before", "변화 직전 프레임", "The frame before"), ("guess", "보이지 않는 것", "Not on screen"),
                          ("why", "못 알아챈 이유", "Why it's missed")):
            if ex.get(k):
                L.append(f"- **{T(zh, en)}**{T('：', ': ')}{shown_guess(ex) if k == 'guess' else ex[k]}")
        if ex.get("doubts"):
            L.append(T("- **⚠ 수법 확인 필요**:", "- **⚠ Method to confirm**: ") + T("；", "; ").join(ex["doubts"]))
        if it.get("how") and not ex.get("guess"):
            L.append(T("- **어떻게 했나 / 세부**: {x}", "- **How / detail**: {x}", x=it["how"]))
        L.append(T("- **핵심 프레임**:", "- **Key frames**: ") + T("，", ", ").join(f"{ROLE[r]} {it['frames'][r]:.1f}s" for r in ROLES if r in it["frames"])
                 + (T("(수법 구간 {a:.1f}–{z:.1f}s)", " (method window {a:.1f}–{z:.1f}s)", a=it["method_span"][0], z=it["method_span"][1]) if it.get("method_span") else ""))
        if f.get("clip"):
            L.append(T("- **클립**: [{c}]({c})({a:.1f}–{z:.1f}s, 소리 포함)", "- **Clip**: [{c}]({c}) ({a:.1f}–{z:.1f}s, with sound)",
                       c=f["clip"], a=it["span"][0], z=it["span"][1]))
        L.append("")
    L.append(T("_특별한 순간은 {by}이(가) 이미지를 보고 찾음; 수법과 들통은 추정._", "_Special moments found by {by} looking at the frames; methods and goofs are guesses._",
               by=_by(mo.get("looked_by"))))
    return L


def _by(by: str | None) -> str:
    return {"vlm": "VLM", "agent": "agent"}.get(by or "", by or "agent")


def videomd(b: dict) -> list[str]:
    """For the model pack: the moments, one line each, or how to find them."""
    mo = b.get("moments") or {}
    items = mo.get("items") or []
    if items:
        L = ["## " + T("특별한 순간", "Special moments"), ""]
        for it in items:
            fr = " ".join(f"{r} {it['frames'][r]:.2f}" for r in ROLES if r in it["frames"])
            fs = it.get("files") or {}
            L.append(f"- {it['id']} {it['kind']} {it['t']:.2f}s | {fr} | {it.get('what', '')}"
                     + (f" | how~ {it['how']}" if it.get("how") else "") + (f" | {fs['clip']}" if fs.get("clip") else "")
                     + (f" | {fs['reveal']}" if fs.get("reveal") else ""))
            ex = it.get("explain") or {}
            if ex.get("steps"):
                L.append("  - steps: " + (f"frames {ex['frames'][0]:.2f}-{ex['frames'][1]:.2f} | " if ex.get("frames") else "") + "; ".join(("*" if s.get("key") else "") + f"{s['t']:.1f} {s['text']}" for s in ex["steps"])
                         + "".join(f" | {k}~ {ex[k]}" if k == "guess" else f" | {k}: {ex[k]}" for k in ("seen", "before", "guess", "why") if ex.get(k))
                         + (" | to_confirm: " + "; ".join(ex["doubts"]) if ex.get("doubts") else ""))
        return L
    if mo.get("status") == "done":
        return ["## " + T("특별한 순간", "Special moments"), "", T("- 확인했으나 특별한 순간을 찾지 못함", "- Looked: no special moments found")] if mo.get("genre") == "magic" else []
    if mo.get("genre") != "magic":
        return []
    L = ["## " + T("특별한 순간", "Special moments"), "",
         T("- 아직 이미지를 보고 찾지 않음: `rea-video moments <이 디렉터리>`를 실행하고 출력을 보고 답하기(VLM을 켜면 decompose가 자동 실행)",
           "- Not looked for yet: run `rea-video moments <this dir>` and answer from the images (decompose does it itself with a VLM)"),
         T("- 마술 영상: 각 마술의 변화 순간을 찾는 것을 권장", "- This is a magic video: find each trick's reveal")]
    hs = mo.get("hints") or []
    if hs:
        L.append(T("- 도구 후보(참고용, 약 1할만 맞음):", "- Tool hints (for reference, about one in ten is real): ")
                 + "; ".join(f"{h['t']:.1f}s {'/'.join(h['why'])}" for h in hs[:10]))
    return L


def summary_line(b: dict) -> str | None:
    items = (b.get("moments") or {}).get("items") or []
    if not items:
        return None
    return T("특별한 순간", "Special moments") + ": " + "; ".join(
        f"{it['id']} {fmt_time(it['t'])[:-2]} {KIND.get(it['kind'], it['kind'])}" + (f" {it['what'][:60]}" if it.get("what") else "") for it in items)
