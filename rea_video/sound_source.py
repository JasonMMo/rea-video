"""Where did each sound come from?  AI-generated vs existing material.

music : ai_generated (Suno/Udio/MiniMax Music...) | existing_library (stock/editor library BGM)
        | popular_song (a known commercial track) | unknown
sfx   : library_editor (added in the edit from a sound library) | ai_native (generated together
        with an AI video clip, e.g. Seedance/Veo/Kling native audio) | live_sync (camera sound)
voice : tts | ai_video_native (generated with the clip, lip-synced) | human_recording

The audio alone rarely proves AI vs existing, so the decision combines a *format prior*
(an AI music-MV almost always carries an AI song; an ordinary video's BGM is usually a
library track), content evidence (lyrics written about this very video => custom song),
how the music was fitted (hard cut at the end => trimmed library track), platform music
metadata when supplied, per-clip audio resets at cuts (native audio of generated clips), and
the VLM's listening judgement. Every verdict carries probabilities, evidence and the cheapest
way to confirm it."""
from __future__ import annotations

from .i18n import LangDict, T, semi

import numpy as np

from .audio import SR, N_FFT, T_HOP, _stft
from .media import extract_audio

MUSIC_ZH = LangDict({"ai_generated": "AI 생성 음악", "existing_library": "기존 라이브러리 배경음악", "popular_song": "기존 유명 곡", "unknown": "확인 필요"},
                    en={"ai_generated": "AI-generated music", "existing_library": "stock library music", "popular_song": "well-known song", "unknown": "to confirm"})
SFX_ZH = LangDict({"library_editor": "효과음 라이브러리/편집 프로그램에서 후반 추가", "ai_native": "AI 영상 모델이 화면과 함께 생성(네이티브 오디오)", "live_sync": "실사 현장음", "unknown": "확인 필요"},
                  en={"library_editor": "added in post from an SFX library / editor", "ai_native": "generated with the picture by the video model (native audio)",
                      "live_sync": "location sound", "unknown": "to confirm"})
VOICE_ZH = LangDict({"tts": "TTS 더빙", "ai_video_native": "AI 영상 네이티브 대사(화면과 함께 생성)", "human_recording": "사람 녹음", "unknown": "확인 필요"},
                    en={"tts": "TTS voice-over", "ai_video_native": "native dialogue from the AI video model", "human_recording": "human recording", "unknown": "to confirm"})


def _norm(d: dict) -> dict:
    s = sum(max(0.0, v) for v in d.values()) or 1.0
    return {k: round(max(0.0, v) / s, 3) for k, v in d.items()}


def per_clip_audio(path: str, cuts: list[float], duration: float) -> dict:
    """Does the background sound (noise floor spectrum) jump at picture cuts?  Clips that carry
    their own audio (AI video native sound, camera sound) reset at cuts; a voice-over + BGM
    laid over the whole edit does not."""
    if len(cuts) < 2:
        return {"ratio": None}
    x = extract_audio(path, SR)
    if x is None:
        return {"ratio": None}
    S = _stft(x)
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    edges = np.geomspace(60, 10000, 25)
    B = np.stack([10 * np.log10((S[:, (f >= a) & (f < b)] ** 2).sum(1) + 1e-12) for a, b in zip(edges[:-1], edges[1:])], 1)
    w = int(0.6 / T_HOP)

    def floor(a, b):
        a, b = max(0, a), min(len(B), b)
        return np.percentile(B[a:b], 15, axis=0) if b - a > 10 else None

    def jump(t):
        c = int(t / T_HOP)
        p, q = floor(c - w, c - 2), floor(c + 2, c + w)
        return None if p is None or q is None else float(np.mean(np.abs(p - q)))

    at = [v for v in (jump(t) for t in cuts) if v is not None]
    bounds = [0.0] + list(cuts) + [duration]
    mids = [(a + b) / 2 for a, b in zip(bounds[:-1], bounds[1:]) if b - a > 1.4]
    within = [v for v in (jump(t) for t in mids) if v is not None]
    if not at or not within:
        return {"ratio": None}
    r = float(np.median(at) / (np.median(within) + 1e-6))
    return {"ratio": round(r, 2), "at_cuts_db": round(float(np.median(at)), 1), "within_shots_db": round(float(np.median(within)), 1),
            "resets_at_cuts": r > 1.6}


def mt_title(meta: dict) -> str:
    """Title of the platform music tag (Douyin / Xiaohongshu post metadata), or ''."""
    mt = meta.get("music") if isinstance(meta.get("music"), dict) else {}
    return str(mt.get("title") or "")


def music_ending(audio: dict, duration: float) -> str:
    m = audio.get("music") or {}
    ec = audio.get("energy_curve") or []
    if not m.get("present") or len(ec) < 8:
        return "unknown"
    end = m.get("end") or 0
    body = np.median(ec[: max(1, len(ec) - 6)])
    tail = ec[-2:]
    if duration - end < 1.0 and min(tail) > body - 6:
        return "hard_cut"         # music still at full level when the video stops
    if duration - end < 3.0 and min(ec[-4:]) < body - 15:
        return "ends_with_video"  # faded / resolved right at the end of the video
    return "ends_early"


def classify_sound_sources(b: dict, meta: dict | None = None) -> dict:
    audio = b.get("audio") or {}
    if not audio.get("has_audio"):
        return {}
    whole = b.get("whole_video_vlm") or {}
    wm = whole.get("music") or {}
    nar = whole.get("narration") or {}
    meta = meta or b.get("platform_meta") or {}
    shots = b["shots"]
    dur = b["source"]["duration"]
    labels = [s["base"]["label"] for s in shots]
    ai_share = sum(s["duration"] for s in shots if s["base"]["label"] in ("ai_video", "avatar")) / max(dur, 1e-6)
    live_share = sum(s["duration"] for s in shots if s["base"]["label"] == "live_action") / max(dur, 1e-6)
    music = audio.get("music") or {}
    voice = audio.get("voice") or {}
    clip = b.get("per_clip_audio") or {}
    out: dict = {}

    # ---------------- format context --------------------------------------------------
    fmt = str(whole.get("format", ""))
    has_vocals = wm.get("has_vocals")
    vlm_mv = fmt.upper() == "MV" or "MV" in fmt.upper()
    # without the VLM: wall-to-wall music that also carries a voice, and no separate narration
    # sung vocals sit inside the mix, so HPSS finds only part of them (ratio 0.15+ is enough)
    # the voice must actually be sung/rapped (held pitches or beat-locked syllables), not TTS narration over BGM
    style = voice.get("style")
    sung = bool(voice.get("sung")) or style in ("singing", "rap_or_rhythmic")
    det_mv = bool(sung and music.get("ratio", 0) > 0.85 and voice.get("ratio", 0) > 0.15 and nar.get("type") in (None, "", "none"))
    is_mv = bool(vlm_mv or (has_vocals and music.get("ratio", 0) > 0.8 and nar.get("type") in (None, "", "none")))
    ctx = {"format": fmt or None, "music_mv": is_mv, "vocal_style": style, "music_mv_maybe": (not is_mv) and det_mv and not whole,
           "ai_picture_share": round(ai_share, 3), "live_picture_share": round(live_share, 3)}
    out["format_context"] = ctx

    # ---------------- music -------------------------------------------------------------
    if music.get("present") or wm.get("present"):
        ev: list[str] = []
        p = {"ai_generated": 0.2, "existing_library": 0.6, "popular_song": 0.2}
        if is_mv:
            p = {"ai_generated": 0.6, "existing_library": 0.1, "popular_song": 0.3}
            ev.append(T("영상 형식이 뮤직비디오(전체가 보컬 있는 노래 한 곡): 이런 콘텐츠의 노래는 AI 생성일 가능성이 높음(사전 확률)",
                        "The piece is a music video (one sung track over the whole thing): songs in this format are most likely AI-generated (prior)"))
        elif ctx["music_mv_maybe"]:
            p = {"ai_generated": 0.45, "existing_library": 0.25, "popular_song": 0.3}
            ev.append(T("음악이 처음부터 끝까지 끊기지 않고 목소리가 노래임(지속 음높이 비율 {r:.2f}): 보컬 있는 노래/뮤직비디오로 보이며 AI 노래일 확률이 높음(VLM 미사용, MV 사전 확률을 쓰되 가중치 낮춤)",
                        "Music runs wall-to-wall and the voice is sung (sustained-pitch ratio {r:.2f}): looks like a song with vocals / music video, so an AI song is likely (no VLM; music-video prior, down-weighted)",
                        r=voice.get('sustained_note_ratio', 0)))
        else:
            ev.append(T("음악은 화면을 받쳐 주는 배경음악: 일반 영상의 배경음악은 대개 기존 라이브러리에서 가져옴(사전 확률)",
                        "The music is a bed under the picture: in a regular video the bed usually comes from a stock library (prior)"))
            if voice.get("present") and style == "speech":
                ev.append(T("목소리가 노래가 아니라 말/내레이션임(지속 음높이 비율 {r:.2f}): 「내레이션 + BGM」의 일반 영상 형식",
                            "The voice is speech / narration, not singing (sustained-pitch ratio {r:.2f}): a regular \"voice-over + music bed\" video",
                            r=voice.get('sustained_note_ratio', 0)))
        # something about this very track: a sung music video, what the VLM heard, or the platform's music tag.
        # The bed-under-a-video prior, the ending shape and a whole-file AIGC marker are not enough on their own
        heard = bool(is_mv or ctx["music_mv_maybe"] or wm.get("lyrics_match_content") is True or wm.get("song_guess")
                     or wm.get("source_guess") in ("ai_generated", "popular_song", "stock_library") or mt_title(meta))
        if wm.get("lyrics_match_content") is True:
            p["ai_generated"] += 1.2
            ev.append(T("가사가 이 영상의 구체적인 내용/캐릭터/상품을 노래함: 이 영상에 맞춰 만든 곡이므로 AI 생성이거나 전용 창작일 수밖에 없음",
                        "The lyrics are about this very video's content / characters / product: a song written for this piece, almost certainly AI-generated or commissioned"))
        if wm.get("song_guess"):
            p["popular_song"] += 1.2
            ev.append(T("VLM이 알아본 노래: {s}", "The VLM recognised the song: {s}", s=wm['song_guess']))
        sg = wm.get("source_guess")
        if sg in ("ai_generated", "popular_song", "stock_library"):
            key = {"stock_library": "existing_library"}.get(sg, sg)
            p[key] += 0.8  # what was heard outweighs the format prior plus the ending shape
            ev.append(T("VLM 청취 판단: {s}", "VLM listening judgement: {s}",
                        s={'ai_generated': T('AI 생성', 'AI-generated'), 'popular_song': T('유명 곡', 'well-known song'), 'stock_library': T('라이브러리 배경음악', 'stock library music')}[sg]))
        mt = (meta.get("music") or {}) if isinstance(meta.get("music"), dict) else {}
        if mt_title(meta):
            original = bool(mt.get("is_original")) or any(k in str(mt.get("title")) for k in ("原声", "원본음", "original sound"))
            if original:
                p["ai_generated"] += 0.3 if (is_mv or ctx["music_mv_maybe"]) else 0.0
                ev.append(T("플랫폼 음악 정보가 작성자 원본음 「{t}」: 플랫폼 라이브러리의 기존 곡이 아님", "Platform music tag is the creator's original sound \"{t}\": not a track from the platform library", t=mt.get('title')))
                p["popular_song"] *= 0.4
            else:
                p["popular_song" if mt.get("popular") else "existing_library"] += 1.5
                ev.append(T("플랫폼 음악 정보: 「{t}」{a}(기존 곡)", "Platform music tag: \"{t}\"{a} (existing track)",
                            t=mt.get('title'), a=('— ' + str(mt.get('author'))) if mt.get('author') else ''))
        ending = music_ending(audio, dur)
        if ending == "hard_cut":
            if is_mv or ctx["music_mv_maybe"]:  # a sung song cut mid-phrase: a clip of a released song, or just a trimmed AI song
                p["existing_library"] += 0.1
                p["popular_song"] += 0.1
            else:
                p["existing_library"] += 0.35
                p["popular_song"] += 0.15
            ev.append(T("끝부분 음악이 뚝 끊김(아직 최대 음량인데 영상이 끝남): 기존 곡을 잘라 쓴 경우에 흔함",
                        "The music is hard-cut at the end (still at full level when the video stops): typical of a trimmed existing track"))
        elif ending == "ends_with_video":
            p["ai_generated"] += 0.15
            ev.append(T("음악과 영상이 함께 마무리됨: 영상 길이에 맞춰 편집하거나 맞춤 제작(두 출처 모두 가능, 약한 근거)",
                        "Music and video end together: edited to length or custom-made (either source possible, weak evidence)"))
        prov = (b.get("provenance") or {}).get("aigc") or {}
        if prov.get("label") == "1":
            p["ai_generated"] += 0.15
            ev.append(T("파일에 AIGC 암시 표식이 있음(전체에 AI 생성 콘텐츠 포함이라고 선언, 음악도 포함될 수 있음, 약한 근거)",
                        "The file carries an implicit AIGC marker (the whole piece declares AI-generated content, which may include the music; weak evidence)"))
        probs = _norm(p)
        lab = max(probs, key=probs.get)
        conf = probs[lab]
        decided = conf >= 0.45 and heard
        if not heard:
            ev.append(T("영상 형식의 사전 확률과 끝부분 모양 같은 약한 근거 외에는 이 음악 자체에 대한 근거가 없음(출처를 알아듣지 못했고 플랫폼 음악 정보도 없음): 출처 확인 필요, 여기서는 AI 생성 배경음악과 라이브러리 배경음악을 구분할 수 없음",
                        "Nothing about this track beyond the format prior and weak cues like the ending (no source heard, no platform music tag): source to confirm; an AI-generated bed cannot be told from a library bed here"))
        out["music"] = {
            "source": lab if decided else "unknown", "source_zh": MUSIC_ZH[lab if decided else "unknown"],
            "leaning": lab, "probs": probs, "ending": ending, "evidence": ev,
            "how_to_confirm": [
                T("더우인/샤오홍슈 원본 영상 페이지의 음악 태그를 확인: 곡명이 보이면 기존 곡, 「@작성자의 원본음(创作的原声)」이 보이면 작성자가 직접 올린 것(MV 류는 대개 AI 노래)",
                  "Check the music tag on the original Douyin / Xiaohongshu / TikTok post: a song title → existing track; \"original sound - @creator\" → uploaded by the creator (for music videos, usually an AI song)"),
                T("Soda Music(汽水音乐)/QQ Music(QQ音乐)의 「노래 검색」 또는 ACRCloud로 식별: 식별되면 기존 곡",
                  "Run it through Shazam / ACRCloud or another song-ID service: a hit means an existing song"),
                T("듣기: AI 노래는 흔히 발음이 뭉개지고 고음이 흐리며 금속성이 있고 가사가 화면 내용에 딱 붙음. 라이브러리 배경음악은 대개 보컬이 없고 구성이 표준적이며 끝이 잘리거나 페이드 아웃",
                  "Listen: AI songs tend to have mushy diction, a thin metallic top end and lyrics that track the picture; library beds are mostly instrumental, standard in structure, and truncated or faded at the end"),
            ],
        }

    # ---------------- voice -------------------------------------------------------------
    if voice.get("present") or nar.get("type") not in (None, "", "none"):
        ev = []
        p = {"tts": 0.3, "ai_video_native": 0.1, "human_recording": 0.3}
        nt = nar.get("type")
        if nt == "tts":
            p["tts"] += 1.0
            ev.append(T("VLM 판단: TTS 합성음", "The VLM hears a TTS voice"))
        elif nt == "human":
            p["human_recording"] += 0.8
            ev.append(T("VLM 판단: 사람 목소리", "The VLM hears a human voice"))
        if live_share > 0.5:
            p["human_recording"] += 0.8
            ev.append(T("화면의 {s:.0%}가 실사: 목소리는 대개 현장 녹음이거나 사람 더빙", "{s:.0%} of the picture is live footage: the voice is most likely location sound or a human voice-over", s=live_share))
        if ai_share > 0.4 and clip.get("resets_at_cuts"):
            p["ai_video_native"] += 1.0
            ev.append(T("배경 소리가 컷마다 바뀌고 화면은 AI 영상: 목소리는 영상 모델이 화면과 함께 생성했을 가능성이 높음(Seedance/Veo/H3 네이티브 오디오 등)",
                        "The background sound jumps at every cut and the picture is AI video: the voice was most likely generated with the picture by the video model (e.g. Seedance / Veo / H3 native audio)"))
        elif clip.get("ratio") is not None and not clip.get("resets_at_cuts") and live_share < 0.3:
            p["tts"] += 0.4
            ev.append(T("목소리와 배경 소리가 컷을 넘어 이어짐: 내레이션 전체를 후반에 따로 입힌 것(TTS 또는 사람 더빙)",
                        "Voice and background sound run across cuts: the voice-over was laid on separately in post (TTS or a human voice-over)"))
        if voice.get("f0_cv") is not None and voice["f0_cv"] < 0.12:
            p["tts"] += 0.2
            ev.append(T("음높이 변화가 평평한 편(변동 계수 {cv}), TTS 쪽(약한 근거)", "Pitch contour is flat (coefficient of variation {cv}), leaning TTS (weak evidence)", cv=voice['f0_cv']))
        probs = _norm(p)
        lab = max(probs, key=probs.get)
        out["voice"] = {"source": lab if probs[lab] >= 0.45 else "unknown", "source_zh": VOICE_ZH[lab if probs[lab] >= 0.45 else "unknown"],
                        "leaning": lab, "probs": probs, "evidence": ev}

    # ---------------- sfx ---------------------------------------------------------------
    sfx = (b.get("audio_plan") or {}).get("sfx_merged", [])
    if sfx or clip.get("resets_at_cuts"):
        ev = []
        p = {"library_editor": 0.4, "ai_native": 0.2, "live_sync": 0.1}
        synced = [e for e in sfx if e.get("sync_with") in ("cut", "text_pop", "transition") or e.get("sync_with_visual")]
        if sfx and len(synced) / len(sfx) >= 0.4:
            p["library_editor"] += 0.8
            ev.append(T("효과음 {a}/{b}개가 컷 전환/글자 팝업/전환 효과에 맞음: 편집할 때 효과음 라이브러리에서 추가", "{a}/{b} sound effects land on cuts / text pops / transitions: added from an SFX library in the edit", a=len(synced), b=len(sfx)))
        if clip.get("resets_at_cuts") and ai_share > 0.4:
            p["ai_native"] += 1.0
            ev.append(T("배경 소리/환경음이 컷에서 바뀌고(컷 {a}dB vs 샷 내부 {w}dB) 화면이 AI 영상: 각 구간의 효과음/환경음은 영상 모델이 네이티브로 생성",
                        "Background / ambience jumps at cuts ({a}dB at cuts vs {w}dB within shots) and the picture is AI video: each clip's own SFX / ambience was generated natively by the video model",
                        a=clip.get('at_cuts_db'), w=clip.get('within_shots_db')))
        if live_share > 0.5:
            p["live_sync"] += 1.0
            ev.append(T("화면이 주로 실사: 환경음은 대개 현장음", "The picture is mostly live footage: the ambience is most likely location sound"))
        if b["source"]["path"] and any(l == "cg_3d" for l in labels) and sfx and not clip.get("resets_at_cuts"):
            ev.append(T("3D/애니메이션 영상의 카툰 효과음도 흔히 프로그램 합성이나 효과음 라이브러리로 추가함(예: capsule-cinema plush 레시피는 프로그램 합성)",
                        "Cartoon SFX in 3D / animated videos are also often procedurally synthesised or added from a library (e.g. the capsule-cinema plush recipe synthesises them)"))
        probs = _norm(p)
        lab = max(probs, key=probs.get)
        out["sfx"] = {"source": lab if probs[lab] >= 0.45 else "unknown", "source_zh": SFX_ZH[lab if probs[lab] >= 0.45 else "unknown"],
                      "leaning": lab, "probs": probs, "evidence": ev}

    # ---------------- one-line answer: video type -> where each sound comes from ---------------
    vt = video_type(ctx, voice, music, clip, ai_share, live_share)
    ctx["video_type"], ctx["video_type_zh"] = vt, VIDEO_TYPE_ZH[vt]
    parts = []
    for k, name in (("voice", T("목소리", "voice")), ("music", T("음악", "music")), ("sfx", T("효과음", "SFX"))):
        v = out.get(k)
        if v:
            z = {"voice": VOICE_ZH, "music": MUSIC_ZH, "sfx": SFX_ZH}[k][v["leaning"]]
            parts.append(T("{n}{z}", "{n}: {z}", n=name, z=z) + ("" if v["source"] != "unknown" and v["probs"][v["leaning"]] >= 0.6 else T("(경향, 확인 필요)", " (leaning, to confirm)")))
    out["summary_zh"] = T("영상 유형: {t} → ", "Video type: {t} → ", t=VIDEO_TYPE_ZH[vt]) + semi().join(parts)
    return out


VIDEO_TYPE_ZH = LangDict({"music_mv": "뮤직비디오 / 노래류(전체가 노래로 부른 한 곡)", "ai_native_audio": "AI 영상 네이티브 오디오(구간마다 자체 소리)",
                          "live": "실사(현장음 + 후반 배경음악)", "narrated": "내레이션 + 배경음악", "music_bed": "배경음악만(목소리 없음)", "other": "기타"},
                         en={"music_mv": "music video / song (one sung track over the whole piece)", "ai_native_audio": "AI video with native audio (each clip carries its own sound)",
                             "live": "live footage (location sound + music added in post)", "narrated": "voice-over / talking head + music",
                             "music_bed": "music bed only (no voice)", "other": "other"})


def video_type(ctx: dict, voice: dict, music: dict, clip: dict, ai_share: float, live_share: float) -> str:
    if ctx.get("music_mv") or ctx.get("music_mv_maybe"):
        return "music_mv"
    if clip.get("resets_at_cuts") and ai_share > 0.4:
        return "ai_native_audio"
    if live_share > 0.5:
        return "live"
    if voice.get("present"):
        return "narrated"
    if music.get("present"):
        return "music_bed"
    return "other"
