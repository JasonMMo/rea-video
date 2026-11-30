"""Agent-as-VLM: a multimodal agent looks at the shot images and answers the same questions
the VLM would. `build_tasks` writes what to look at; `apply_answers` folds the answers back
into the breakdown so the summary, reports and replication plan reflect what the agent saw.
"""
from __future__ import annotations

import re
import shlex
import time
from pathlib import Path

from .i18n import T
from .classify import LABEL_ZH, LABELS, top
from . import aspects, narrative, performance
from .narrative import ROLE_GUIDE
from .vlm import SHOT_PROMPT, shot_hints

PERF_TEMPLATE = {"who": "", "emotion": "", "intensity": "", "face": "", "body": "", "arc": [], "voice": "", "key": False, "move": "", "movers": 0, "full_body": None, "backdrop": "", "en": ""}
SHOOT_LIKE = ("live_action", "stop_motion")  # shots where "how was it shot / lit" applies
AGENT_WEIGHT = 0.85  # agent answers are softened toward uniform before fusion
IMAGE_SOURCES = ("ai_image", "photo", "graphic", "screenshot", "unknown")
EDIT_KINDS = ("face_swap", "lip_sync", "restyle", "outfit_swap", "bg_replace", "object_edit", "beautify")
ASSET_KINDS = ("real_footage", "photo", "screenshot", "screen_recording", "product_photo", "logo", "ai_image")

# category definitions, taken from the VLM prompt so both paths ask the same question
LABEL_GUIDE = re.search(r"기본 화면 분류.*?\n\n", SHOT_PROMPT, re.S).group(0).strip()
CONFUSIONS = re.search(r"구분에 주의:.*?\n\n", SHOT_PROMPT, re.S).group(0).strip()
ASPECT_GUIDE = aspects.review_guide()

PERF_GUIDE = performance.GUIDE
INSTRUCTIONS = f"""당신이 이번 실행의 VLM입니다: 샷을 하나씩 그림으로 보고 「기본 화면」의 제작 방식을 판단해 답을 review_answers.json에 쓴 뒤\n  rea-video apply-review <출력 디렉터리> --by <당신의 이름>\n을 실행해 판단을 결론에 반영하세요(breakdown.json, report.md, report.html을 다시 씁니다).\n\n보는 방법:\n1. 먼저 storyboard.jpg로 전체 인상을 잡고, 각 샷은 images의 sheet를 보세요(이 샷의 키프레임: 동작 시작·끝, 전환, 요소의 등장·퇴장이 모두 있어 이 한 장이면 되며 첫·끝 프레임을 따로 열 필요 없음).\n   자세히 보려면 최상위의 zoom_cmd를 실행하되 {{start}} {{end}} {{id}} 자리를 해당 샷의 값으로 바꾸세요.\n2. priority=high인 샷(낮은 신뢰도, 차순위가 근접, 트랜스코딩 후 실사/AI 확인 필요)은 반드시 보고, 나머지 샷도 가능한 한 모두 답하세요.\n3. common_evidence는 영상 전체에 공통인 도구 증거(프레임레이트, 트랜스코딩)이며 각 샷의 tool.evidence에는 반복하지 않습니다. 화면 증거에만 근거해 독립적으로 판단하세요(여기에는 VLM의 답을 주지 않으며, 병합할 때 따로 반영됩니다). tool 항목은 결정적 분석 결과로 틀릴 수 있지만, 프레임레이트 증거(24→30 중복 프레임)와 AIGC 표식은 신뢰할 수 있으므로\n   화면 인상과 충돌해도 쉽게 뒤집지 마세요(SKILL.md의 「플랫폼 트랜스코딩 영상」 참조).\n4. 알 수 없으면 확률을 분산하세요. 예: ai_video 0.55 / live_action 0.45, 그리고 evidence에 어떤 증거가 부족한지 쓰세요.\n5. 보지 않은 샷은 채우지 마세요(label_probs를 {{}}로 두면 apply-review가 건너뜁니다).\n\n{LABEL_GUIDE}

{CONFUSIONS}\n\n각 샷에 채울 것: label_probs({len(LABELS)}개 분류, 합은 1), image_source({"|".join(IMAGE_SOURCES)}), evidence(직접 본 구체적 증거),\ndescription(피사체, 동작, 장면, 카메라 움직임; 코드 렌더링 화면은 그래픽 요소가 무엇인지(입자/그라데이션/차트/카드/글자/벡터 도형), 어떤 형태인지, 색, 움직임, 글자와 숫자 컴포넌트 위치를 명확히 작성. 보고서 「코드 합성」의 샷별 표가 이를 그대로 사용하며, 코드 샷에는 images.strip 키프레임 띠(약 0.5초마다 1장)가 추가로 있고 보고서 「샷별 모션 타임라인」에 각 요소의 위치, 등장 시간, 방향, 속도, 색상값이 이미 측정되어 있으므로 번호별로 「그것이 무엇인지」만 보충하면 됩니다. 예: "1–12: 둥근 모서리 아이콘 카드, 차례로 팝업"), embedded_assets(화면 속 실제 소재: 캡처, 사진, 실사 클립, 로고,\nkind는 {"|".join(ASSET_KINDS)} 중에서, is_real_material은 true/false).\n어떤 샷이 실제로는 여러 컷이 합쳐진 것이면(어두운 바탕 그래픽 카드와 어두운 바탕 내레이션이 번갈아 나올 때 컷 점수가 낮아 긴 샷 하나로 합쳐지기 쉬움) split_suggestion을 추가하세요:\n{{"cuts": [컷 초], "labels": [구간별 분류, cuts보다 하나 많음], "note": "본 교차 구조"}}, 보고서가 해당 샷에 분할 제안을 표시합니다. 합쳐진 구간이 아니면 채우지 마세요.\n화면에 글자가 있는 물건(휴대폰 화면, 포장, 간판)이 찍혔으면 overlay_text를 채우세요: 이 샷에서 후반에 얹은 자막, 꾸밈 글자, 주석 원문 목록(화면 자체의 글자는 쓰지 않음). 보고서는 나머지 OCR 글자를 화면 내용으로 처리합니다. 이런 경우가 없으면 비워 두세요.\n같은 완성 영상 구간이 영상에 두 번 이상 나오면(처음에 완성본 일부를 예고로 보여 주고 끝에 전체 재생, 또는 중간에 다시 재생), 짧은 쪽에 same_clip_as: 다른 쪽의 샷 번호(정수)를 채우세요. 재현할 때 한 번만 생성합니다. 아니면 비워 두세요.\n실사나 스톱모션 샷이 AI로 2차 가공되었으면 ai_edits를 채우세요: [{{"kind": "{"|".join(EDIT_KINDS)}", "evidence": "눈에 보이는 허점"}}](얼굴 교체, 립싱크, 스타일 변환, 의상 교체, 배경 교체, 물체 추가·삭제, 뷰티). 없으면 비워 두세요.\nAI 생성 / 3D / 실사 샷은 replication도 채우세요: image_prompt(첫 프레임 재현용 <PROMPT_LANG> 이미지 프롬프트: 샷 크기, 카메라 높이와 앵글, 피사체의 화면 속 위치와 방향, 피사체, 그리고 4차원 질감 ①렌더 매체[외곽선 없는 3D CG 레이트레이싱 하드 서피스/서브서피스 렌더, 실기 실사 광학, 2.5D 두껍게 칠한 일러스트, 2D 선화 평면 채색을 엄격히 구분하고, 외곽선 없는 3D CG를 2차원/일러스트로 뭉뚱그리지 말 것] ②재질 미세 질감[피부 질감, 직물 씨실날실, 금속 마모, 유체·식생 디테일] ③빛 대비[고대비 로우키 역광, 부드러운 확산광, 윤곽 하이라이트] ④렌즈 광학 특징[전경 가림 흐림, 대구경 보케 Bokeh, 가장자리 번짐 Bloom]; 인물이 있으면 첫 프레임의 자연스러운 표정),\nvideo_prompt(이 샷 재현용 <PROMPT_LANG> 영상 프롬프트: 먼저 sheet 키프레임의 처음과 끝 변화를 보고, 샷별 실측 `motion` 필드의 `camera_traj`, `net_zoom_pct`, `motion_regime`을 참고하세요(camera_traj는 단서일 뿐: 인물의 전후 이동, 손떨림, 놓친 컷 때문에 오탐할 수 있으니 화면과 맞지 않으면 화면이 우선). 샷 크기, 카메라 앵글, 피사체 위치, 동작 과정, 환경의 2차 물리 움직임, 끝 상태, 카메라 움직임의 방향과 크기를 명확히 쓰고, 푸시 인과 풀 아웃을 거꾸로 쓰지 마세요. `motion_regime=anchored_pose`면 피사체의 핵심 자세와 방향이 고정되고 움직임은 3D 시차 카메라와 바람에 날리는 머리카락·옷자락/입자 유체/빛의 미세 변화에서 온다고 설명하고 실제 2차 물리 긴장감을 충분히 쓰되, 일어나지 않은 돌아서기, 걷기, 손 들기 같은 큰 동작은 절대 지어내지 마세요. `motion_regime=articulated_action`이면 시작·끝 프레임 사이의 자세 변화 궤적과 마무리를 사실대로 쓰세요. 얼굴 표정은 절제되고 자연스럽게, 원하는 내용만 쓰고 부정문은 쓰지 않음), video_prompt_en(영어판),\nmotion_prompt(첫 프레임/첫·끝 프레임 모드용 순수 움직임 프롬프트: 실측되고 눈에 보이는 움직임 과정, 2차 물리 움직임, 끝 상태, 카메라 움직임의 방향과 크기만 쓰고, 첫 프레임 이미지에 이미 있는 외모, 장면, 빛은 반복하지 않음), motion_prompt_en(영어 순수 움직임판).\n이 프롬프트들은 「생성 단위」의 다중 샷 프롬프트에 병합되므로 샷마다 그 샷의 내용만 쓰고, 공통 스타일과 장면 설명은 description에 쓰면 됩니다.\n\n실사/사실적 샷은 aspects(어떻게 찍고 어떻게 조명했는지)도 채우세요(순수 그래픽/UI 화면은 비움). 픽셀로 측정할 수 없는 부분은 직접 보고 판단합니다:\n{ASPECT_GUIDE}\n답 템플릿에는 실사일 수 있는 샷에만 aspects가 준비되어 있습니다. 다른 샷을 실사로 판단하면 최상위 shot_aspects_template의 구조대로 추가하세요.\n도구가 샷 크기, 피사체 광비, 주광의 좌우/상하, 연질·경질, 색온도, 배경 흐림은 이미 측정했으므로(샷별 aspects 참조) 주로 다음을 보충하세요: 카메라 앵글,\n촬영 방식(셀카/거치대), 주광이 어떤 광원인지, 캐치라이트, 윤곽광/배경 조명, 화면에 보이는 광원. 측정값과 충돌하면 근거를 쓰세요.\n마지막으로 답 최상위의 aspects에 영상 전체를 쓰세요: 카메라 위치/장면, 추정 장비, 전체 조명, 편집 기법, 영상 형식.\n\n누군가 연기하는 샷은 performance(연기와 감정; 보고서 「연기와 감정」 절과 생성 단위 프롬프트가 모두 사용하며, 재현할 때 표정, 동작, 말투를 이것으로 복원)를 채우세요.\nsheet의 키프레임(표정 정점과 동작 전환점이 모두 있음)을 보고, 표정 변화가 빠른 샷은 zoom_cmd로 프레임을 뽑아 자세히 보세요. said가 있는 샷은 대사를 함께 고려해 voice를 쓰세요:\n{PERF_GUIDE}\n\n각 샷에 narrative(이 샷이 무엇을 말하는지)도 채우세요: role에서 서사상 역할을 고르고, point에는 그 샷이 말하는 요점을 한 문장으로 쓰세요(구체적인 사람과 상품을 빼도 성립하게,\n예: "카피바라는 매일 12시간 잔다고 말함"이 아니라 "상식을 뒤집는 숫자로 시작"). storyboard.jpg와 샷별 said(이 샷의 자막; 자막이 없으면 음성 인식으로 들은 말이며 동음 오류가 있을 수 있음)를 먼저 훑은 뒤 채우고, 역할은 영상 전체를 기준으로 판단합니다:\n{ROLE_GUIDE}\n보고서는 이를 이어 「서사 흐름」을 만듭니다: 재현할 때 이 흐름은 유지하고 사례와 소재만 자신의 것으로 바꿉니다.\n\n답 최상위의 story에는 영상 전체의 볼거리를 쓰세요(보고서 첫머리의 「핵심 볼거리」에 그대로 쓰이며, 이 영상을 배우려는 사람을 위한 것): summary는 이 영상이 무엇이고 무엇으로 시선을 끄는지 한 문장;\nhook은 처음 몇 초가 어떻게 시선을 잡는지(몇 초에 화면과 자막이 무엇을 했는지); highlights는 이 영상이 뜨거나 팔리게 하는 핵심 기법 2–4개, 각각 기법 + 몇 초 + 효과가 있는 이유,\n예: "0–6초에 AI 완성본 예고를 먼저 보여 줌: 시청자가 결과를 먼저 봐야 튜토리얼을 끝까지 볼 동기가 생김". 빈말("리듬이 빠름", "화면이 예쁨")은 쓰지 마세요.\n답 최상위의 cast에는 영상 전체의 캐릭터, 장면, 소품을 쓰세요(storyboard.jpg와 샷별 캡처 참조): characters는 주요 캐릭터마다 하나(id 번호, name 호칭, kind person|animal|cartoon|avatar|product|other,\nlook은 같은 캐릭터를 다시 그릴 수 있을 정도의 외모, role 역할, voice 음색, shots 등장 샷 번호); 같은 캐릭터는 샷이 달라도 같은 것으로 인식해야 합니다. scenes는 장소마다 하나(id, where, when, look, shots);\nprops는 소품 / 상품 / 로고(name, note, shots); style은 전체 시각 스타일과 색보정(네 요소를 반드시 명시: 렌더 매체[외곽선 없는 3D CG 레이트레이싱 하드 서피스 vs 2.5D 일러스트 vs 2D 평면 채색 vs 실사], 핵심 재질 질감, 빛 대비비, 심도 보케 Bokeh/번짐 Bloom 등 광학 특징).\n\n편집 패키징(tasks.packaging, 있을 때만):\n- stickers: 도구가 찾은 스티커 / GIF / 화면 속 화면. image(스티커 캡처)와 frame_cmd로 뽑은 프레임을 보고, 답의 packaging.stickers에\n  is_overlay(true = 후반에 붙인 것; false = 화면 자체의 것, 예: 3D 장면에 갑자기 나타난 물체)와 what(이모티콘 / GIF / emoji / 화살표 / 작은 창에 담긴 것)을 채우세요.\n- text: 도구가 분류한 꾸밈 글자 / 제목 / 글자 주석이 잘못 분류되었으면 packaging.text에 kind(subtitle / huazi / title / label / counter / scene; counter는 움직이는 숫자)를 채우세요.\n- 도구가 놓친 스티커, GIF는 packaging.missed에 쓰세요: {{"t0": 초, "t1": 초, "what": "...", "where": "화면 속 위치"}}。"""



def _tiles_cmd(video, t0: float, t1: float, every: float, out: str) -> str:
    """Shell-ready `rea-video tiles` command (paths quoted: file names often have spaces)."""
    return (f"rea-video tiles {shlex.quote(str(video))} --start {t0:.2f} --end {t1:.2f} --every {every:g} "
            f"-o {shlex.quote(out)}")

def _strip_glosses(d):
    """Measured aspect values carry a reader's gloss in brackets ("정면(빛이 카메라 방향에서 옴…)"); the agent has the
    field guide in the instructions, so keep the value only."""
    if isinstance(d, dict):  # also drop empty values and the code twin of a readable field (support / support_zh)
        return {k: _strip_glosses(v) for k, v in d.items()
                if v is not None and f"{k}_zh" not in d and f"{k}_name" not in d}
    if isinstance(d, str):
        return re.sub(r"（[^（）]*）|\s\([^()]*\)", "", d).strip() or d
    return d


def _priority(rec: dict, ctx: dict) -> tuple[str, list[str]]:
    det = (rec.get("deterministic") or {}).get("probs") or {}
    probs = sorted(det.items(), key=lambda kv: -kv[1])
    label, conf = probs[0] if probs else ("", 1.0)
    why = []
    if conf < 0.65:
        why.append(T(f"신뢰도 낮음({conf:.0%}）", f"low confidence ({conf:.0%})"))
    if len(probs) > 1 and probs[0][1] - probs[1][1] < 0.25:
        why.append(T(f"차순위 {LABEL_ZH.get(probs[1][0], probs[1][0])} 근접({probs[1][1]:.0%}）", f"runner-up {LABEL_ZH.get(probs[1][0], probs[1][0])} is close ({probs[1][1]:.0%})"))
    if (rec.get("base") or {}).get("disputed"):
        why.append(rec["base"]["disputed"])
    facts = (rec.get("deterministic") or {}).get("facts", {})
    if label == "ai_video" and facts.get("pulldown") in ("24→30", "24→60", "25→30?"):
        why.append(T("24fps 원본의 프레임레이트 증거뿐: AI도 24p 카메라 실사도 이렇게 나오므로 화면을 보고 결정", "the only frame-rate evidence is a 24 fps source, which fits both AI and a 24p camera: decide from the picture"))
    if facts.get("transcode_degraded") and label in ("ai_video", "live_action"):
        why.append(T("플랫폼 트랜스코딩, 실사/AI 확인 필요", "platform transcode: live action vs AI to confirm"))
    return ("high" if why else "normal"), why


def build_tasks(breakdown: dict, out_dir: str) -> tuple[dict, dict]:
    """-> (tasks, empty answer template)."""
    video = breakdown["source"]["path"]
    ctx = breakdown.get("video_context") or {}
    from .memory import hint_for, patterns

    pats = patterns()
    shots = []
    said: dict[int, str] = {}  # subtitles inside each shot: what the shot says, for its place in the story
    subs = [c for c in (breakdown.get("packaging") or {}).get("text_cues", []) if c.get("kind") == "subtitle" and c.get("text")]
    for rec in breakdown["shots"]:
        said[rec["index"]] = " ".join(c["text"] for c in subs if rec["start"] <= (c["t0"] + c["t1"]) / 2 < rec["end"])[:160]
        if not said[rec["index"]]:  # no burned-in subtitles here: what the recognizer heard, when it ran
            said[rec["index"]] = " ".join(ln["text"] for ln in (breakdown.get("speech") or {}).get("lines") or []
                                          if rec["start"] <= (ln["start"] + ln["end"]) / 2 < rec["end"])[:160]
    for rec in breakdown["shots"]:
        # only the deterministic layer is shown: the agent should judge independently of any VLM answer
        ranked = sorted(rec["deterministic"]["probs"].items(), key=lambda kv: -kv[1])
        alt = ranked[1:2]
        prio, why = _priority(rec, ctx)
        dl, dp = top(rec["deterministic"]["probs"])
        past = hint_for(dl, pats)
        if past:
            prio, why = "high", why + [past]
        from .dance import maybe_motion, move_of

        if maybe_motion(rec, breakdown) and not move_of(rec):
            why = why + [T("긴 샷, 동작이 크고 배경음악이 있으며 대사가 적음: 큰 전신 동작 자체가 볼거리(춤, 격투, 헬스)라면 performance.move / movers / full_body / backdrop을 채우세요", "long shot with big motion, music and few lines: if large full-body movement is the point (dance, fight, fitness), fill in performance.move / movers / full_body / backdrop")]
        shoot_like = dl in SHOOT_LIKE or (bool(alt) and alt[0][0] in SHOOT_LIKE and alt[0][1] >= 0.35 and bool(ctx.get("native30")))
        feats = rec.get("features") or {}
        motion_facts = {k: feats[k] for k in ("camera_traj", "net_zoom_pct", "parallax_score", "motion_regime", "pose_change")
                        if feats.get(k) is not None}
        shots.append({
            "id": rec["id"], "index": rec["index"], "start": rec["start"], "end": rec["end"], "duration": rec["duration"],
            "priority": prio, "why": why,
            "tool": {"label": dl, "label_zh": LABEL_ZH[dl], "confidence": round(dp, 3),
                     "second": [alt[0][0], round(alt[0][1], 3)] if alt else None,
                     "evidence": rec["deterministic"]["evidence"][:6]},
            # the tool's top label is already in "tool"; drop it from the raw hints
            "hints": shot_hints(feats, rec["deterministic"]["facts"], dl, dp).split("; 결정적 1차 판단=")[0],
            **({"motion": motion_facts} if motion_facts else {}),
            **({"aspects": {k: v["result"] for k, v in (rec.get("aspects") or {}).items() if v.get("result")}} if shoot_like else {}),
            # the sheet already holds the key frames; separate first / last frames would triple the image tokens
            **({"keyframes": [[k["t"], k.get("role", "")] for k in rec["keyframes"]]} if rec.get("keyframes") else {}),
            **({"said": said[rec["index"]]} if said.get(rec["index"]) else {}),
            "images": {"sheet": rec["assets"]["sheet"], **({"strip": rec["assets"]["strip"]} if rec["assets"].get("strip") else {})},
            "_shoot_like": shoot_like,
            "_acting": any(l in performance.ACTING_LABELS for l, _ in ranked[:2]),
        })
    pack = breakdown.get("packaging") or {}
    pk_tasks, pk_answers = None, None
    if pack:
        sts = [st for st in pack.get("stickers", []) if st.get("bbox")]
        txt = [c for c in pack.get("text_cues", []) if c["kind"] not in ("subtitle",)]
        pk_tasks = {"stickers": [{"id": st["id"], "t0": st["t0"], "t1": st["t1"], "kind_zh": st["kind_zh"], "confidence": st.get("confidence"),
                                  "in_picture": bool(st.get("in_picture")), "image": st.get("image"), "bbox": st["bbox"],
                                  "frame_cmd": _tiles_cmd(video, st["t0"], st["t1"], 0.25, f"{out_dir}/check_{st['id']}.jpg")}
                                 for st in sts],
                    "text": [{"id": c["id"], "t0": c["t0"], "t1": c["t1"], "text": c["text"], "kind": c["kind"], "style": c.get("style_zh", "")}
                             for c in txt[:80]]}
        pk_answers = {"stickers": [{"id": st["id"], "is_overlay": None, "what": ""} for st in sts],
                      "text": [{"id": c["id"], "kind": ""} for c in txt[:80]], "missed": []}
    shoot = {s["id"]: s.pop("_shoot_like") for s in shots}
    acting = {s["id"]: s.pop("_acting") for s in shots}
    # whole-video evidence (frame rate, transcode) repeats on most shots: state it once at the top
    from collections import Counter

    seen_in = Counter(e for s in shots for e in set(s["tool"]["evidence"]))
    common = [e for e, n in seen_in.items() if len(shots) >= 4 and n > len(shots) / 2]
    for s in shots:
        s["tool"]["evidence"] = [e for e in s["tool"]["evidence"] if e not in common]
        if "aspects" in s:
            s["aspects"] = _strip_glosses(s["aspects"])
    instructions = INSTRUCTIONS.replace("<PROMPT_LANG>", "영어" if breakdown.get("lang") == "en" else "한국어")
    if breakdown.get("lang") == "en":
        instructions += "\n\n보고서 언어가 영어입니다: evidence, description, image_prompt, video_prompt와 그 밖의 자유 텍스트는 모두 영어로 쓰세요(video_prompt_en은 video_prompt와 같아도 됩니다)."
    # run from the package directory: `tiles .` finds the video, so this file carries no local path
    tasks = {"instructions": instructions, "video": Path(str(video)).name, "storyboard": "storyboard.jpg",
             "zoom_cmd_cwd": "package root",
             "zoom_cmd": _tiles_cmd(".", 0, 0, 0.2, "check_ID.jpg")
             .replace("--start 0.00 --end 0.00", "--start {start} --end {end}").replace("check_ID.jpg", "check_{id}.jpg"),
             "shot_aspects_template": aspects.review_template(),
             "video_context": {k: ctx.get(k) for k in ("transcoded", "platform", "native30", "film_hint_share") if k in ctx},
             "aigc": (breakdown.get("provenance") or {}).get("aigc"),
             **({"common_evidence": common} if common else {}),
             "shots": shots}
    if pk_tasks:
        tasks["packaging"] = pk_tasks
    rec_by_id = {r["id"]: r for r in breakdown["shots"]}
    answers = {"by": "", "shots": [{"id": s["id"], "time": f"{s['start']:.2f}-{s['end']:.2f}",
                                     "label_probs": {}, "image_source": "unknown",
                                     "evidence": [], "description": "", "narrative": {"role": "", "point": ""}, "embedded_assets": [],
                                     "ai_edits": list(((rec_by_id.get(s["id"], {}).get("vlm") or {}).get("ai_edits")) or []),
                                     "same_clip_as": None,
                                     "replication": {"image_prompt": "", "video_prompt": "", "video_prompt_en": "", "motion_prompt": "", "motion_prompt_en": ""},
                                     **({"aspects": aspects.review_template()} if shoot[s["id"]] else {}),
                                     **({"performance": dict(PERF_TEMPLATE)} if acting[s["id"]] else {})} for s in shots],
               "aspects": aspects.review_template(video=True),
               "story": {"summary": "", "hook": "", "highlights": [""]},
               "cast": {"style": "", "characters": [{"id": "A", "name": "", "kind": "", "look": "", "role": "", "voice": "", "shots": []}],
                        "scenes": [{"id": "S1", "where": "", "when": "", "look": "", "shots": []}], "props": [{"name": "", "note": "", "shots": []}]}}
    if pk_answers:
        answers["packaging"] = pk_answers
    return tasks, answers


def _clean_split(sp) -> tuple[dict | None, str | None]:
    """Optional reviewer note that a shot is really several cuts: {cuts: [초], labels: [분류], note}. Malformed
    input is reported, not raised: the answers file is written by an agent and one bad field must not stop apply-review."""
    if not isinstance(sp, dict) or not sp.get("cuts"):
        return None, None
    cuts_in, labels_in = sp.get("cuts"), sp.get("labels") or []
    if not isinstance(cuts_in, list) or not isinstance(labels_in, list):
        return None, "split_suggestion의 cuts / labels는 리스트여야 함"
    try:
        cuts = [float(c) for c in cuts_in]
    except (TypeError, ValueError):
        return None, "split_suggestion.cuts에 숫자가 아닌 초 값이 있음"
    bad = [x for x in labels_in if x not in LABELS]
    if bad:
        return None, f"split_suggestion.labels에 알 수 없는 분류 {bad}(선택 가능: {', '.join(LABELS)}）"
    return {"cuts": sorted(cuts)[:12], "labels": list(labels_in)[:12], "note": str(sp.get("note", ""))[:300]}, None


def _clean(ans: dict) -> tuple[dict | None, str | None]:
    probs = ans.get("label_probs") or {}
    if not isinstance(probs, dict):
        return None, "label_probs가 객체가 아님"
    bad = [k for k in probs if k not in LABELS]
    if bad:
        return None, f"알 수 없는 분류 {bad}(선택 가능: {', '.join(LABELS)}）"
    vals = {}
    for k in LABELS:
        try:
            vals[k] = max(0.0, float(probs.get(k, 0) or 0))
        except (TypeError, ValueError):
            return None, f"{k}의 확률이 숫자가 아님"
    total = sum(vals.values())
    if total <= 0:
        return None, "label_probs가 모두 0(답하지 않음), 건너뜀"
    u = 1.0 / len(LABELS)
    soft = {k: AGENT_WEIGHT * v / total + (1 - AGENT_WEIGHT) * u for k, v in vals.items()}
    src = ans.get("image_source") if ans.get("image_source") in IMAGE_SOURCES else "unknown"
    rep_in = ans.get("replication") if isinstance(ans.get("replication"), dict) else {}
    rep = {k: str(rep_in.get(k) or "").strip() for k in ("image_prompt", "video_prompt", "video_prompt_en", "motion_prompt", "motion_prompt_en") if str(rep_in.get(k) or "").strip()}
    assets = []
    for e in ans.get("embedded_assets") or []:
        if isinstance(e, dict) and e.get("kind") in ASSET_KINDS:
            assets.append({"kind": e["kind"], "description": str(e.get("description", "")),
                           "is_real_material": bool(e.get("is_real_material", e["kind"] != "ai_image"))})
    split, err = _clean_split(ans.get("split_suggestion"))
    if err:
        return None, err
    ev = ans.get("evidence")
    if isinstance(ev, str):  # a bare string would otherwise be listed one character per line (same as normalize_shot_result)
        ev = [ev] if ev.strip() else []
    elif not isinstance(ev, list):
        ev = []
    raw_same = str(ans.get("same_clip_as") or "").strip()
    m_same = re.fullmatch(r"(?:shot_)?0*(\d+)", raw_same, re.I)
    same_clip = int(m_same.group(1)) if m_same and int(m_same.group(1)) > 0 else None
    return {"label_probs": soft, "raw_probs": {k: round(v / total, 3) for k, v in vals.items()}, "image_source": src,
            "evidence": [str(x) for x in ev][:8], "description": str(ans.get("description", "")),
            "embedded_assets": assets, "replication": rep, "aspects": aspects.clean_answers(ans.get("aspects")),
            "split_suggestion": split, "narrative": narrative.clean(ans.get("narrative")),
            "performance": performance.clean(ans.get("performance")),
            "same_clip_as": same_clip,
            # the words added in post (subtitles, styled text, labels), like the VLM's overlay_text: OCR text in the
            # shot that matches none of them is part of the picture (a filmed phone screen, a gift box)
            "overlay_text": [str(x) for x in ans["overlay_text"] if str(x).strip()] if isinstance(ans.get("overlay_text"), list) else None,
            "ai_edits": [{"kind": e["kind"], "evidence": str(e.get("evidence", ""))} for e in (ans.get("ai_edits") or [])
                         if isinstance(e, dict) and e.get("kind") in EDIT_KINDS]}, None


def apply_answers(breakdown: dict, answers: dict, by: str | None = None) -> dict:
    """Store answers on the shots (rec["review"]) and return a change log. Call finalize() afterwards."""
    applied, problems, changes, unanswered = [], [], [], []
    if not isinstance(answers, dict):  # the answers file is written by an agent: a wrong shape is reported, not raised
        problems.append("답 파일이 객체가 아님")
        answers = {}
    by = by or answers.get("by") or "agent"
    recs = {r["id"]: r for r in breakdown["shots"]}
    shots_in = answers.get("shots") or []
    if not isinstance(shots_in, list):
        problems.append("shots가 리스트가 아님, 건너뜀")
        shots_in = []
    for ans in shots_in:
        if not isinstance(ans, dict):
            problems.append("객체가 아닌 답이 하나 있음, 건너뜀")
            continue
        sid = ans.get("id")
        try:
            known = sid in recs
        except TypeError:  # an id that is a list / dict cannot be looked up
            problems.append(f"{sid!r}: 샷 id가 문자열이 아님")
            continue
        probs = ans.get("label_probs") or {}
        if not isinstance(probs, dict):
            problems.append(f"{sid}: label_probs가 객체가 아님")
            continue
        if known and not any(probs.values()):
            unanswered.append(sid)  # left blank on purpose: listed once, not as a problem per shot
            continue
        if not known:
            problems.append(f"{sid}: 해당 샷이 없음")
            continue
        clean, err = _clean(ans)
        if err:
            problems.append(f"{sid}: {err}")
            continue
        clean["_by"] = by
        rec = recs[sid]
        before = rec["base"]["label"]
        rec["review"] = clean
        applied.append(sid)
        changes.append((sid, before))
    pk_applied: dict = {}
    pk = answers.get("packaging")
    if isinstance(pk, dict) and breakdown.get("packaging"):
        kinds = ("subtitle", "huazi", "title", "label", "counter", "scene")
        clean_pk = {"stickers": {str(a["id"]): {"is_overlay": bool(a["is_overlay"]), "what": str(a.get("what", ""))[:80]}
                                 for a in pk.get("stickers") or [] if isinstance(a, dict) and isinstance(a.get("is_overlay"), bool)},
                    "text": {str(a["id"]): a["kind"] for a in pk.get("text") or [] if isinstance(a, dict) and a.get("kind") in kinds},
                    "missed": [m for m in pk.get("missed") or [] if isinstance(m, dict) and "t0" in m], "by": by}
        if clean_pk["stickers"] or clean_pk["text"] or clean_pk["missed"]:
            breakdown["packaging"]["review"] = clean_pk
            pk_applied = {k: len(clean_pk[k]) for k in ("stickers", "text", "missed") if clean_pk[k]}
    st = answers.get("story") if isinstance(answers.get("story"), dict) else {}
    story = {"summary": str(st.get("summary") or "").strip()[:200], "hook": str(st.get("hook") or "").strip()[:200],
             "highlights": [str(x).strip()[:200] for x in (st.get("highlights") or []) if str(x).strip()][:5]}
    if any(story.values()):
        story["by"] = by
        breakdown["review_story"] = story
    whole = aspects.clean_answers(answers.get("aspects"), video=True)
    if whole:
        breakdown["review_aspects"] = whole
    from .entities import clean_cast

    cast = clean_cast(answers.get("cast"))
    if cast:
        cast["by"] = by
        breakdown["review_cast"] = cast
    breakdown.setdefault("analysis", {})["review"] = {"by": by, "shots": len(applied), "of": len(breakdown["shots"]),
                                                       "time": time.strftime("%Y-%m-%d %H:%M"), "problems": problems}
    return {"applied": applied, "problems": problems, "unanswered": unanswered, "before": dict(changes), "packaging": pk_applied}
