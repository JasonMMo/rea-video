"""Motion-led shots (dance, fights, workouts): the moves are the point, and words cannot carry them.

First / last frame generation pins two moments and leaves the choreography in between to the model, so a dance
remade that way keeps the look and loses the dance. What works is driving the new picture from the source motion:

  ref    the source clip itself as the motion reference (Kling Motion Control, Seedance 2.5 reference video, Wan Animate)
  depth  the source turned into a grey depth video: moves, blocking, space and camera stay, the original person's
         face, clothes and set go (Video Depth Anything, then a reference-video model or Wan VACE)
  pose   a skeleton video: only the joints travel, so a very different body (chibi, animal, cartoon) keeps its shape
  clay   monocular mocap to FBX / BVH, a clay figure in Blender with a new camera, then a clay-render reference
  shoot  for a filmed original: dance it yourself in the same framing, then swap or restyle if wanted

Which shots are motion-led comes from the image readers (performance.move: the agent's review or the VLM);
nothing in the pixels separates a dance from someone walking about. The drive clips themselves (captions
removed, cut at calm moments near beats) are written by `rea-video drive` (drive.py).
"""
from __future__ import annotations

from . import performance
from .i18n import LangDict, T, join, semi, shot_ids

MOTION_LABELS = ("live_action", "ai_video", "cg_3d", "anim_2d")
GENERATED = ("ai_video", "cg_3d", "anim_2d")
MOVE_ZH = LangDict({"dance": "춤", "fight": "격투", "sport": "헬스 / 운동"}, en={"dance": "dance", "fight": "fight", "sport": "workout / sport"})
PRODUCT_KINDS = ("product_photo", "logo")
TALK = 0.5  # share of a shot under speech or singing past which small movements are lip-sync / avatar work
_MOVING = ("smooth_move", "handheld_like")
SEGMENT = {"prefer": 10.0, "max": 15.0, "min": 3.0}


def segment_limits() -> dict:
    from .plan import _load

    try:
        got = ((_load("routing.yaml").get("segmentation") or {}).get("defaults") or {}).get("motion_segment_s") or {}
    except (OSError, ValueError):
        got = {}
    return {k: float(got.get(k, v)) for k, v in SEGMENT.items()}


def _product(rec: dict) -> bool:
    m = rec.get("material") or {}
    return any(it.get("kind") in PRODUCT_KINDS for it in (m.get("items") or []) + (m.get("references") or []))


def _talking(rec: dict, p: dict | None) -> bool:
    """Most of the shot is under a voice that belongs to the person on screen. Sung vocals are usually the song the
    dance is set to, so they count only when a reader heard the person in the shot sing (performance.voice). In a
    music video the people are mostly singing the song, and its vocals are found only in part, so every shot counts;
    a full-body dance passes either way."""
    if rec.get("song_video"):  # the whole video is a song, and vocal detection misses much of a sung track
        return True
    if float(rec.get("talk_share") or 0) < TALK:
        return False
    return not rec.get("sung") or bool((p or {}).get("voice"))


def guard(rec: dict) -> str:
    """Why a shot is not driven from the source motion even if a reader marked it, "" when nothing stops it.
    Product shots are selling, not choreography; a shot mostly under speech or singing without the whole body in
    frame is a talking / singing performance that a lip-sync or avatar model already reproduces."""
    if _product(rec) or rec.get("product_video"):
        return T("판매 / 상품 샷", "product / selling shot")
    p = performance.of(rec) or {}
    if _talking(rec, p) and p.get("full_body") is not True:
        return T("말하거나 노래할 뿐 전신의 큰 동작이 아님: 립싱크나 디지털 휴먼이면 충분", "talking or singing without full-body moves: lip sync or an avatar does it")
    return ""


def mark(b: dict) -> None:
    """Stamp what the guard needs from the whole video: how much of each shot is under a voice, whether that voice
    is sung, and whether the video is a product / desk video."""
    segs = ((b.get("audio") or {}).get("voice") or {}).get("segments") or [] if ((b.get("audio") or {}).get("voice") or {}).get("present") else []
    from .aspects.base import video_seen
    from .entities import cast

    # only what a reader said: the measured format calls a small, masked, full-body dancer "handheld product"
    seen = " ".join(video_seen(b, "format", "format").values())

    ctx = (b.get("sound_sources") or {}).get("format_context") or {}
    sung = ctx.get("vocal_style") == "singing"
    song = ctx.get("video_type") == "music_mv"  # the whole video is a song: the people in it are mostly singing it
    shop = any(w in seen for w in ("带货", "开箱", "商品", "桌面", "판매", "언박싱", "상품", "책상", "unboxing", "product", "tabletop")) \
        or any(c.get("kind") == "product" for c in cast(b).get("characters") or [])
    for r in b.get("shots", []):
        d = r.get("duration") or 0
        over = sum(max(0.0, min(r["end"], z) - max(r["start"], a)) for a, z in segs)
        r["talk_share"] = round(over / d, 3) if d else 0.0
        r["product_video"] = shop
        r["sung"] = sung
        r["song_video"] = song


def segment_count(dur: float, lim: dict) -> int:
    """How many drive segments a stretch is cut into: as few as the maximum allows, about the preferred length each."""
    import math

    return max(math.ceil(dur / lim["max"] - 1e-6), round(dur / lim["prefer"]), 1)


def move_of(rec: dict) -> dict | None:
    """The shot's performance when its motion is the point (a reader set performance.move and no guard stops it), else None."""
    if (rec.get("base") or {}).get("label") not in MOTION_LABELS:
        return None
    p = performance.of(rec)
    return p if p and p.get("move") and not guard(rec) else None


def motion_indices(b: dict) -> set[int]:
    return {r["index"] for r in b.get("shots", []) if move_of(r)}


def share(b: dict) -> float:
    total = sum(r["duration"] for r in b.get("shots", [])) or 1.0
    return sum(r["duration"] for r in b.get("shots", []) if move_of(r)) / total


def is_motion_video(b: dict) -> bool:
    return share(b) >= 0.5


def maybe_motion(rec: dict, b: dict) -> bool:
    """A hint for the image reader, not a verdict: a long shot with a lot of local motion over music, not a product
    shot and not mostly speech (sung vocals are the song). Fights, crowds and handheld walks look the same in these
    numbers, so it only asks the reader to look."""
    if (rec.get("base") or {}).get("label") not in MOTION_LABELS or rec.get("duration", 0) < 3 or _product(rec) or rec.get("product_video"):
        return False
    if float(rec.get("talk_share") or 0) >= TALK and not rec.get("sung"):  # mostly speech: a talk, not a dance
        return False
    f = rec.get("features") or {}
    return (float(f.get("local_motion_ratio") or 0) >= 0.2 and f.get("camera") != "planar_zoom_pan"
            and bool(((b.get("audio") or {}).get("music") or {}).get("present")))


def _runs(b: dict) -> list[list[dict]]:
    """Consecutive motion-led shots: one dance cut into several takes is still one piece of choreography."""
    runs, cur = [], []
    for r in b.get("shots", []):
        if move_of(r) and (not cur or abs(cur[-1]["end"] - r["start"]) < 0.05):
            cur.append(r)
            continue
        if cur:
            runs.append(cur)
        cur = [r] if move_of(r) else []
    if cur:
        runs.append(cur)
    return runs


def _beats(b: dict, a: float, z: float) -> list[float]:
    return [t for t in ((b.get("audio") or {}).get("music") or {}).get("beats") or [] if a <= t <= z]


def _bpm(b: dict) -> float | None:
    audio = b.get("audio") or {}
    v = audio.get("tempo_bpm") or (audio.get("music") or {}).get("tempo_bpm")
    return float(v) if v else None


def _cast_bits(b: dict, shots: set[int]) -> tuple[list[dict], str]:
    """(characters seen in these shots, the scene's look) from the readers' cast."""
    from .entities import cast

    c = cast(b)
    who = [x for x in c.get("characters") or [] if set(x.get("shots") or []) & shots and x.get("kind") in ("person", "animal", "cartoon", "avatar", "")]
    scene = next((s.get("look") or s.get("where") or "" for s in c.get("scenes") or [] if set(s.get("shots") or []) & shots), "")
    return who, scene


def _routes(u: dict) -> list[dict]:
    """The ways to drive this run, best fit first, each with when it fits, the tools and what to feed."""
    multi, takes, moving, full = u["movers"] >= 2, len(u["shots"]), u["camera_moves"], u["full_body"]
    cartoon = any(c.get("kind") in ("cartoon", "animal") for c in u["who"])
    kling_off = [w for w, bad in ((T("원본은 여러 명이 동시에 추는데, 화면에서 가장 큰 사람만 가져감", "several people move at once; it only takes the largest person"), multi),
                                  (T("원본 중간에 편집이 있음, 원테이크 구간이 필요", "the source has cuts; it needs single-take segments"), takes > 1),
                                  (T("원본에서 손발이나 머리가 자주 화면 밖으로 나감, 머리부터 발끝까지 화면 안에 있어야 함", "head, hands or feet leave the frame; it needs the whole body in view"), full is False),
                                  (T("원본에 카메라 움직임이 있음, 이 방식의 참고 영상은 고정 카메라가 가장 좋음", "the source camera moves; its reference works best locked off"), moving)) if bad]
    ref = {"key": "ref", "name": T("원본을 참고 영상으로(모션 전이)", "Source clip as the motion reference (motion transfer)"),
           "when": T("원본 배경이 깔끔하고 새 장면이 원본과 비슷하거나 표정까지 재현해야 할 때: 동작, 박자, 동선, 표정을 한 번에 가져가 가장 수월",
                     "when the source background is clean and the new setting is close to it, or the expression must come across too: moves, timing, "
                     "blocking and face in one go, the least work"),
           "tools": [T("Kling 모션 컨트롤: 1인, 전신, 원테이크에서 가장 안정적. 3.0은 얼굴 고정 가능", "Kling Motion Control: steadiest with one person, full body, single take; 3.0 can bind a face")
                     + (T("(이 방식은 잘 맞지 않음: {w})", " (a poor fit here: {w})", w=semi().join(kling_off)) if kling_off else ""),
                     T("Seedance 2.5 만능 참조: 여러 명, 카메라 움직임, 중간 편집이 있어도 입력 가능. 참고 영상 합계 30초 이하, 첫 프레임과 참고를 동시에 넣을 수 없음",
                       "Seedance 2.5 omni-reference: takes several dancers, camera moves and cuts; reference videos ≤30 s in total, and no first frame alongside references"),
                     T("Wan 2.2 Animate / Wan-Animate-2: 오픈소스, 로컬 그래픽카드에서 실행, 원본 속 인물을 바로 바꿀 수도 있음",
                       "Wan 2.2 Animate / Wan-Animate-2: open weights on your own GPU; can also replace the person inside the source")],
           "feed": T("구동 영상 `drive/seg_XX.mp4` + 캐릭터 이미지", "drive clip `drive/seg_XX.mp4` + character image")}
    depth = {"key": "depth", "name": T("깊이 영상으로 구동", "Depth video as the driver"),
             "when": T("원본 배경이 어수선하거나(거리, 인파, 잡동사니) 새 장면이 원본과 많이 다를 때: 동작, 공간, 카메라 움직임만 남기고 원래 배경과 사람은 전혀 가져가지 않음. 표정은 사라짐",
                       "when the source background is busy (street, crowd, clutter) or the new setting is far from it: only moves, space and camera are kept, "
                       "nothing of the old background or person; the expression is lost"),
             "tools": [T("Video Depth Anything으로 흑백 깊이 영상 생성(Small 버전은 상업 이용 가능), 또는 `rea-video drive --depth`",
                         "Video Depth Anything makes the grey depth video (the Small model allows commercial use), or `rea-video drive --depth`"),
                       T("그다음 깊이 영상을 참고 영상으로 Seedance 2.5에 넣거나 컨트롤 영상으로 Wan VACE에 입력",
                         "then feed it to Seedance 2.5 as the reference video, or to Wan VACE as the control video")],
             "feed": T("깊이 영상 `drive/seg_XX_depth.mp4` + 캐릭터 설정 이미지", "depth video `drive/seg_XX_depth.mp4` + character sheet")}
    pose = {"key": "pose", "name": T("골격 영상으로 구동", "Skeleton video as the driver"),
            "when": T("새 캐릭터와 원래 댄서의 체형 차이가 클 때(SD 캐릭터, 동물, 카툰): 깊이는 원래 몸매를 그대로 가져가지만 골격은 관절만 가져감",
                      "when the new character's build is far from the dancer's (chibi, animal, cartoon): depth carries the old silhouette, a skeleton only the joints"),
            "tools": [T("DWPose로 골격 영상 생성(ComfyUI controlnet_aux 노드), Wan VACE + 캐릭터 참고 이미지에 연결",
                        "DWPose makes the skeleton video (ComfyUI controlnet_aux node), into Wan VACE with the character reference")],
            "feed": T("골격 영상 + 캐릭터 이미지", "skeleton video + character image")}
    clay = {"key": "clay", "name": T("모션 캡처 후 화이트 모델로 재생성", "Mocap to a clay figure, then generate"),
            "when": T("새 장면에서 공간과 카메라 위치까지 바꾸거나, 이 동작을 반복 사용하고 3D에서 수정할 때: 화면에는 움직이는 화이트 모델 하나뿐. 가장 번거롭고 표정은 사라짐",
                      "when even the space and camera change, or the moves will be reused or edited in 3D: nothing but a moving clay figure; the most work, and the expression is lost"),
            "tools": [T("Rokoko Vision 등 단안 모션 캡처로 FBX / BVH 생성 → Blender에서 화이트 모델에 연결, 카메라를 다시 잡아 화이트 모델 영상 렌더링",
                        "monocular mocap such as Rokoko Vision to FBX / BVH → a clay figure in Blender, re-camera and render the clay video"),
                      T("화이트 모델 영상을 참고 영상으로 Seedance 2.5에 입력(화이트 모델 참조), 프롬프트에는 「화이트 모델의 위치, 동작, 카메라 움직임을 참고」라고 작성",
                        "feed the clay video to Seedance 2.5 as the reference (clay render reference), prompting “follow the clay figure's blocking, moves and camera”")],
            "feed": T("화이트 모델 렌더 영상 + 캐릭터 이미지", "clay render video + character image")}
    order = [ref, pose, depth, clay] if cartoon else [ref, depth, clay, pose]
    first = next(r for r in order if r["key"] == u["pick"]["key"])
    order = [first] + [r for r in order if r is not first]
    if u["live"]:
        order.append({"key": "shoot", "name": T("직접 추기 / 출 사람 구하기", "Dance it yourself / cast a dancer"),
                      "when": T("원본이 실사: 「촬영」의 카메라 위치와 조명대로 찍고, 원곡에 맞춰 박자가 맞을 때까지 연습한 뒤 촬영",
                                "the original is filmed; shoot with the setup under “Shoot”, rehearse to the original track until the hits land"),
                      "tools": [T("다른 사람이나 그림체로 바꾸려면: 촬영 후 영상 편집 모델로 인물 교체 / 스타일 변환, 동작은 유지", "to change the person or look: swap or restyle the take with a video-editing model, keeping the moves")],
                      "feed": T("직접 찍은 소재", "your own footage")})
    return order


_NO_FACE = ("안 보", "보이지 않", "가려", "마스크", "등지", "흐림", "흐릿", "看不清", "看不到", "看不见", "遮", "口罩", "背对", "模糊", "not visible", "hidden", "covered", "mask", "blurred", "from behind")


def _face_seen(p: dict) -> bool:
    """The reader describes a face that can actually be seen (not "masked", "from behind", "too blurred")."""
    f = str(p.get("face") or "").lower()
    return bool(f) and not any(w in f for w in _NO_FACE)


def pick(u: dict) -> dict:
    """The route to start from, decided by what this video shows: does the face carry the shot (only the source clip
    brings it across; depth, skeletons and clay keep the body alone) and is the background behind the dancer busy
    (a raw reference drags it, and passers-by, into the new picture). How far the new setting is from the old one
    is the user's call, so the report asks it next to this pick."""
    if u["face_matters"]:
        return {"key": "ref", "why": T("표정이 핵심: 원본을 바로 참고해야 표정까지 따라오며, 깊이·골격·화이트 모델은 몸만 남김",
                                       "the expression matters: only the source clip itself carries the face across; depth, skeletons and clay keep the body alone")
                + (T(". 원본 배경이 어수선한 경우: 프롬프트에 배경은 참고하지 말라고 명시하고 장면은 참고 이미지로 제공. 그래도 원래 배경이 나오면 깊이 구동 + 얼굴 클로즈업 참고 이미지(Kling 3.0은 얼굴 고정 가능)로 바꾸고 표정을 프롬프트에 작성",
                     ". The background is busy: say in the prompt not to follow the background and give the setting as a reference image; if it still leaks, "
                     "switch to a depth drive + a face close-up reference (Kling 3.0 can bind a face) and write the expression into the prompt")
                   if u["backdrop"] == "busy" else "")}
    if u["backdrop"] == "busy":
        return {"key": "depth", "why": T("원본 배경이 어수선하고 표정이 핵심이 아님: 바로 참고하면 원래 배경과 행인까지 따라오기 쉬우며, 깊이 영상은 동작·공간·카메라 움직임만 남김",
                                         "busy background and the face is not the point: a raw reference tends to bring the old background and passers-by along; "
                                         "a depth video keeps only moves, space and camera")}
    return {"key": "ref", "why": T("원본 배경이 깔끔하고 표정이 핵심이 아님: 원본을 참고 영상으로 바로 쓰면 충분, 깊이 변환이나 화이트 모델 불필요",
                                   "clean background and the face is not the point: the source clip as the reference is enough, no depth or clay needed")
            if u["backdrop"] == "clean" else
            T("먼저 원본을 참고 영상으로 바로 사용. 배경이 어수선한지는 아직 그림으로 확인하지 않았으며, 어수선하면 깊이 영상으로 변경",
              "start with the source clip as the reference; whether the background is busy is not confirmed yet, and if it is, switch to a depth video")}


def _prompts(u: dict) -> dict[str, str]:
    """Prompt templates per route, filled with this run's measured and seen facts; <> marks what the user decides."""
    move = MOVE_ZH[u["move"]]
    who = u["who"][0].get("name") if u["who"] else ""
    look = u["who"][0].get("look") if u["who"] else ""
    outfit = T("<내 캐릭터의 의상을 구체적으로>", "<what your character wears, specifically>")
    scene = u["scene"] or T("<장면>", "<setting>")
    frame = u["framing"]
    beat = T(", {b:.0f} BPM 박자에 맞춰", " on the {b:.0f} BPM beat", b=u["bpm"]) if u.get("bpm") else ""
    many = T(". 여러 명: 센터는 @图片1, 나머지는 왼쪽부터 @图片2, @图片3…, 대형은 원본과 동일",
             ". Several dancers: the centre one is @图片1, the rest left to right @图片2, @图片3…, in the same formation as the source") if u["movers"] >= 2 else ""
    return {
        "seedance": T("@视频1은 {m} 동작, 동선, 카메라 움직임, 박자만 참고하고 인물 외모, 의상, 장면은 참고하지 않음. @图片1의 캐릭터가 @视频1 속 {w}의 모든 동작을 일대일로 수행{beat}, "
                      "동작 크기, 방향, 화면 속 위치를 똑같이 유지{many}. {f}. 캐릭터 의상은 {o}. 장면: {s}.",
                      "Use @视频1 only for the {m} moves, blocking, camera and timing, not for the person's look, clothes or setting. The character in @图片1 "
                      "performs every move of {w} in @视频1 one to one{beat}, with the same size of movement, facing and place in frame{many}. {f}. "
                      "The character wears {o}. Setting: {s}.",
                      m=move, w=who or T("원래 댄서", "the dancer"), beat=beat, many=many, f=frame, o=outfit, s=scene),
        "kling": T("(Kling은 화면만 쓰고 동작은 쓰지 않음){look}, 의상 {o}, {s}", "(Kling takes the picture only, not the moves) {look}, wearing {o}, {s}",
                   look=look or T("<캐릭터 외모>", "<character look>"), o=outfit, s=scene),
        "depth": T("@视频1은 깊이 영상이며 동작, 리듬, 공간, 카메라 움직임의 최우선 참고: 동작을 바꾸지 말고 새 카메라 움직임을 추가하지 않음. 캐릭터는 @图片1 기준, 의상 {o}. 장면: {s}. {f}.",
                   "@视频1 is a depth video and the top reference for moves, timing, space and camera: do not redesign the moves, do not add camera "
                   "movement. The character follows @图片1, wearing {o}. Setting: {s}. {f}.", o=outfit, s=scene, f=frame),
    }


def units(b: dict) -> list[dict]:
    """One drive unit per run of motion-led shots."""
    from .plan import framing_words

    lim = segment_limits()
    out = []
    for run in _runs(b):
        ids = {r["index"] for r in run}
        perfs = [move_of(r) or {} for r in run]
        kinds: dict[str, float] = {}
        for r, p in zip(run, perfs):
            kinds[p["move"]] = kinds.get(p["move"], 0.0) + r["duration"]
        fulls = [p.get("full_body") for p in perfs if p.get("full_body") is not None]
        who, scene = _cast_bits(b, ids)
        a, z = run[0]["start"], run[-1]["end"]
        dur = round(z - a, 3)
        u = {"id": f"M{len(out) + 1}", "kind": "drive", "shots": [r["index"] for r in run], "start": round(a, 3), "end": round(z, 3),
             "duration": dur, "move": max(kinds.items(), key=lambda kv: kv[1])[0],
             "movers": max([p.get("movers") or 1 for p in perfs] or [1]),
             "full_body": (all(fulls) if fulls else None),
             "backdrop": ("busy" if any(p.get("backdrop") == "busy" for p in perfs) else
                          "clean" if any(p.get("backdrop") == "clean" for p in perfs) else None),
             "face_matters": any(_face_seen(p) and (p.get("key") or p.get("arc") or p.get("intensity") in ("mid", "high")) for p in perfs),
             "camera_moves": any((r.get("features") or {}).get("camera") in _MOVING for r in run),
             "live": any(r["base"]["label"] == "live_action" for r in run),
             "labels": list(dict.fromkeys(r["base"]["label"] for r in run)),
             "bpm": _bpm(b), "beats": len(_beats(b, a, z)),
             "segments_est": segment_count(dur, lim),
             "framing": framing_words(run[0])[0], "who": [{k: c.get(k) for k in ("id", "name", "kind", "look")} for c in who],
             "scene": scene, "body": semi().join(dict.fromkeys(p.get("body") for p in perfs if p.get("body")))}
        u["pick"] = pick(u)
        u["routes"] = _routes(u)
        u["prompts"] = _prompts(u)
        out.append(u)
    return out


def summary_bit(drive: list[dict]) -> str:
    n = sum(len(u["shots"]) for u in drive)
    s = sum(u["duration"] for u in drive)
    return T("{k} {n}샷({s:.0f}초) → {u}개 동작 구동 구간", "{k} {n} shot{p} ({s:.0f} s) → {u} motion-drive unit{q}",
             k=join(dict.fromkeys(MOVE_ZH[u["move"]] for u in drive)), n=n, p="" if n == 1 else "s", s=s, u=len(drive), q="" if len(drive) == 1 else "s")


def report_md(drive: list[dict], lim: dict | None = None) -> list[str]:
    """The "Motion drive" part of the remake plan."""
    if not drive:
        return []
    lim = lim or segment_limits()
    L = ["", T("### 동작 구동", "### Motion drive"), "",
         T("이 샷들은 동작 자체가 핵심입니다. 첫·끝 프레임만 주면 중간 동작을 모델이 추측해야 해서 안무와 박자가 사라지므로, 원본의 이 동작으로 새 화면을 구동해야 합니다.",
           "The moves are the point of these shots. First and last frames pin only two moments and leave the choreography to the model, "
           "so the dance and the hits get lost; drive the new picture from the source motion instead."), "",
         T("1. **구동 영상 만들기**: `rea-video drive <보고서 디렉터리>`: 자막과 스티커를 지우고(안 지우면 화면의 일부로 학습됨), 동작이 멈추고 박자에 가까운 지점에서 {p:.0f}–{mx:.0f}초의 짧은 구간으로 자름"
           "(짧을수록 손발과 회전이 안정적), 구간마다 `drive/seg_XX.mp4` 하나. 깊이 방식을 쓰려면 `--depth` 추가",
           "1. **Make the drive clips**: `rea-video drive <report folder>` erases subtitles and stickers (left in, they are learned as part of the picture) and cuts "
           "the motion into {p:.0f}–{mx:.0f} s segments at calm moments near a beat (hands, feet and turns hold up better in short segments), one "
           "`drive/seg_XX.mp4` each; add `--depth` when going the depth route", p=lim["prefer"], mx=lim["max"]),
         T("2. **캐릭터 이미지**: 같은 의상으로 캐릭터 설정 이미지 한 장(정면, 정측면, 후면 전신 + 얼굴 클로즈업)을 만들어 모든 구간에 사용. Kling은 정면 전신 이미지를 쓰고 샷 크기와 방향을 `drive/seg_XX_first.jpg`에 맞춤",
           "2. **Character image**: one character sheet in one outfit (front, strict side and back full body + a face close-up), the same one for every "
           "segment; for Kling use the front full-body image, matched to the framing and facing of `drive/seg_XX_first.jpg`"),
         T("3. **구간별 생성**: 대부분은 구동 영상을 참고로 바로 쓰면 됨. 원본 배경이 어수선하거나 새 장면이 많이 다를 때만 깊이 변환이나 화이트 모델을 쓰고, 표정을 재현해야 하면 직접 참고를 유지. 아래 각 단위에 이 기준에 따른 제안과 프롬프트가 있음. 의상은 프롬프트에 명시해야 하며, 쓰지 않으면 원래 댄서의 옷으로 돌아감",
           "3. **Generate segment by segment**: usually the drive clip as the reference is all it takes; go to depth or clay only when the background is busy or the new "
           "setting is far off, and stay with the direct reference when the expression must come across. Each unit below gives the pick and the prompts; name the "
           "outfit in the prompt, or it drifts back to the dancer's clothes"),
         T('4. **다시 잇기**: 생성 결과를 `drive/results.json`에 쓰고(`{\\"seg_01\\": \\"절대 경로\\"}`) `rea-video drive <보고서 디렉터리> --join`을 실행하면 구간대로 이어 붙이고 샷 단위로 잘라 '
           "`remake/mine.json`에 기록. 이어서 `rea-video remake <보고서 디렉터리>`로 원본과 나란히 놓은 비교 영상을 만들어 원곡에 맞춰 박자 확인",
           "4. **Put it back**: list the results in `drive/results.json` (`{\"seg_01\": \"absolute path\"}`), run `rea-video drive <report folder> --join` to join "
           "the segments, cut them per shot and write `remake/mine.json`, then `rea-video remake <report folder>` for the side-by-side, and check the hits against the original track"),
         T("5. **점검**: 손가락과 발(빠른 동작, 회전에서 가장 잘 깨짐), 얼굴이 변했는지, 의상이 되돌아갔는지, 구간 이음새. 깨진 구간은 더 짧게 잘라 다시 만들고 한 번에 하나만 바꿈",
           "5. **Check**: fingers and feet (they break first on fast moves and turns), whether the face drifts, whether the clothes revert, the seams between "
           "segments; redo a bad segment shorter, changing one thing at a time"), "",
         T("| 단위 | 샷 | 시간 | 동작 | 인원 | 전신 노출 | 카메라 | 구간 수 |", "| Unit | Shots | Time | Moves | People | Full body | Camera | Segments |"),
         "|---|---|---|---|---|---|---|---|"]
    yes_no = {True: T("예", "yes"), False: T("아니오", "no"), None: "—"}
    for u in drive:
        L.append(f"| {u['id']} | {shot_ids(u['shots'])} | {u['start']:.1f}–{u['end']:.1f}s | {MOVE_ZH[u['move']]} | {u['movers']} | "
                 f"{yes_no[u['full_body']]} | {T('카메라 움직임 있음', 'moving') if u['camera_moves'] else T('고정', 'fixed')}"
                 f"{T(', 편집 {n}곳', ', {n} cuts', n=len(u['shots']) - 1) if len(u['shots']) > 1 else ''} | {u['segments_est']} |")
    for u in drive:
        facts = [T("{d:.1f}초", "{d:.1f} s", d=u["duration"])]
        if u.get("bpm"):
            facts.append(T("{b:.0f} BPM, 구간 내 {n}박", "{b:.0f} BPM, {n} beats", b=u["bpm"], n=u["beats"]))
        if u.get("framing"):
            facts.append(u["framing"])
        L += ["", "<details><summary>" + T("{id} · 샷 {sh} · {m} · {d:.1f}s", "{id} · shots {sh} · {m} · {d:.1f}s",
                                           id=u["id"], sh=shot_ids(u["shots"]), m=MOVE_ZH[u["move"]], d=u["duration"]) + "</summary>", "",
              T("- 원본: ", "- Source: ") + semi().join(facts)]
        if u.get("body"):
            L.append(T("- 동작: {b}", "- Moves: {b}", b=u["body"]))
        bd = {"clean": T("깔끔", "clean"), "busy": T("어수선", "busy"), None: T("그림 확인 대기", "to check")}[u["backdrop"]]
        L += ["", T("구동 방식 고르는 법(먼저 이 세 가지를 확인):", "Choosing the drive (three questions first):"), "",
              T("| 확인 항목 | 이 원본 | 선택 기준 |", "| Question | This video | Choice |"), "|---|---|---|",
              T("| 원본 배경이 어수선한가 | {b} | 깔끔: 원본을 참고 영상으로 바로 사용. 어수선: 깊이 영상으로 변환 |", "| Is the background busy | {b} | clean: the source clip as reference; busy: a depth video |", b=bd),
              T("| 표정을 재현해야 하는가 | {f} | 예: 원본 직접 참고(깊이, 골격, 화이트 모델은 표정을 잃음) |", "| Must the expression come across | {f} | yes: the source clip itself (depth, skeleton and clay lose the face) |",
                f=T("예, 표정이 핵심", "yes, it is part of the point") if u["face_matters"] else T("핵심 아님", "not the point")),
              T("| 새 장면이 원본과 얼마나 다른가 | 직접 결정 | 비슷함: 직접 참고. 많이 다름: 깊이 영상. 공간과 카메라까지 변경: 화이트 모델 |",
                "| How far is the new setting | your call | close: the source clip; far: a depth video; new space and camera too: clay |"),
              T("| 새 캐릭터 체형 | 직접 결정 | 원래 댄서와 많이 다름(SD 캐릭터, 동물): 골격 영상 |", "| The new character's build | your call | far from the dancer (chibi, animal): a skeleton video |"),
              "", T("**이번에는 이 방식부터: {n}**. {w}", "**Start with: {n}**. {w}", n=u["routes"][0]["name"], w=u["pick"]["why"]),
              "", T("| 방식 | 사용 시점 | 도구 | 입력물 |", "| Route | When | Tools | Feed |"), "|---|---|---|---|"]
        for r in u["routes"]:
            L.append(f"| {r['name']} | {r['when']} | {'<br>'.join(r['tools'])} | {r['feed']} |")
        L += ["", T("Seedance 2.5 참고 영상 프롬프트:", "Seedance 2.5 reference-video prompt:"), "", "```text", u["prompts"]["seedance"], "```",
              "", T("Kling 모션 컨트롤(인물 방향은 「영상 따라가기」 선택):", "Kling Motion Control (character orientation: match the video):"), "", "```text", u["prompts"]["kling"], "```",
              "", T("깊이 영상 구동:", "Depth-video drive:"), "", "```text", u["prompts"]["depth"], "```", "", "</details>"]
    return L
