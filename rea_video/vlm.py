"""Image / video readers: Gemini through its own API (gemini.py), or a multimodal model's OpenAI-compatible endpoint.

Config:
  GEMINI_API_KEY (or GOOGLE_API_KEY), model REA_GEMINI_MODEL
  REA_VLM_BASE_URL / REA_VLM_API_KEY / REA_VLM_MODEL   (a model's own endpoint; used when set)
REA_VLM_MODEL may be a comma-separated fallback list.
REA_VLM_MEDIA = both | video | frames  (default both: a short clip as data:video/mp4 plus keyframes)
REA_VLM_VIDEO_PART = image_url | video_url  (how a clip is attached; unset: image_url, switching to video_url by
                     itself when the endpoint refuses the first form, as DashScope does)
REA_VLM_REASONING_EFFORT = low | medium | high  (passed through when set; thinking models answer these prompts
                     several times faster and cheaper on low)
"""
from __future__ import annotations

import base64
import copy
import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .classify import LABELS
from .util import LOG


@dataclass
class VLMConfig:
    base_url: str
    api_key: str
    models: list[str]
    timeout: float = 180.0
    media: str = "both"
    video_part: str = ""  # "" = find out: image_url first, video_url if that is refused
    reasoning_effort: str = ""

    @classmethod
    def from_env(cls) -> "VLMConfig | None":
        """The REA_VLM_* endpoint, or None. A malformed value raises ValueError naming the variable: a typo must fail
        fast here, not silently run the VLM with no media (bad REA_VLM_MEDIA) or crash mid-run (bad timeout)."""
        base, key = os.getenv("REA_VLM_BASE_URL", "").rstrip("/"), os.getenv("REA_VLM_API_KEY", "")
        models = [m.strip() for m in os.getenv("REA_VLM_MODEL", "").split(",") if m.strip()]
        if not (base and key and models):
            return None
        return cls(base_url=base, api_key=key, models=models, timeout=_timeout_from_env(), media=_media_from_env(),
                   video_part=_video_part_from_env(), reasoning_effort=_effort_from_env())

    def describe(self) -> str:
        host = re.sub(r"^https?://", "", self.base_url).split("/")[0].rsplit("@", 1)[-1]  # user:pass@ 제거
        return f"{','.join(self.models)} @ {host}"


def _timeout_from_env() -> float:
    var = "REA_VLM_TIMEOUT"
    raw = os.getenv(var, "180")
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{var} must be seconds (a number), got {raw!r}") from None
    if not timeout > 0:
        raise ValueError(f"{var} must be more than 0 seconds, got {raw!r}")
    return timeout


def _media_from_env() -> str:
    media = os.getenv("REA_VLM_MEDIA", "both")
    if media not in ("both", "video", "frames"):
        raise ValueError(f"REA_VLM_MEDIA must be both, video or frames, got {media!r}")
    return media


def _video_part_from_env() -> str:
    part = os.getenv("REA_VLM_VIDEO_PART", "").strip().lower()
    if part and part not in ("image_url", "video_url"):
        raise ValueError(f"REA_VLM_VIDEO_PART must be image_url or video_url, got {part!r}")
    return part


def _effort_from_env() -> str:
    effort = os.getenv("REA_VLM_REASONING_EFFORT", "").strip().lower()
    if effort and effort not in ("low", "medium", "high"):
        raise ValueError(f"REA_VLM_REASONING_EFFORT must be low, medium or high, got {effort!r}")
    return effort


SETUP_HINT = ("VLM 설정 권장: GEMINI_API_KEY를 설정하면 Gemini를 바로 사용하고, 다른 멀티모달 모델(GPT-4o, Doubao, Qwen-VL 등)을 쓸 때는 "
              "REA_VLM_BASE_URL, REA_VLM_API_KEY, REA_VLM_MODEL을 설정하세요. 설정한 뒤 --vlm을 붙여 다시 실행")
SETUP_HINT_EN = ("configure a VLM: set GEMINI_API_KEY to use Gemini directly; for another multimodal model (GPT-4o, Doubao, Qwen-VL...), "
                 "set REA_VLM_BASE_URL, REA_VLM_API_KEY and REA_VLM_MODEL. Then rerun with --vlm")


def vlm_note(info: dict, review: dict | None = None) -> str:
    """One line for reports / summaries: did the VLM (or an agent's review) actually contribute, and what to do if not."""
    from .i18n import T, semi

    base = _vlm_note(info)
    if review and review.get("shots"):
        seen = T("{by}이(가) 그림을 보고 {n}/{of}개 샷을 재확인했으며 결론에 반영됨", "{by} reviewed {n}/{of} shots by eye; merged into the verdict",
                 by=review.get("by", "agent"), n=review["shots"], of=review.get("of", "?"))
        return seen if (info.get("status") or "off") == "off" else f"{base.split(semi())[0]}{semi()}{seen}"
    return base


def _vlm_note(info: dict) -> str:
    from .i18n import T

    status = info.get("status") or ("ok" if info.get("used") else "off")
    asked, total = info.get("asked_shots", 0), info.get("total_shots", 0)
    # more shots than the call cap: the rest never went to the VLM, which "active" alone would hide
    capped = T("; 샷 {a}/{n}개만 전송했고 나머지는 결정적 분석에만 의존함(--max-vlm-shots로 조정 가능)",
               "; only {a}/{n} shots were sent, the rest rely on deterministic forensics (raise --max-vlm-shots)", a=asked, n=total) if 0 < asked < total else ""
    if status == "ok":
        return T("VLM 적용됨({m})", "VLM active ({m})", m=info.get("model", "")) + capped
    if status == "partial":
        return T("VLM 일부 적용({m}: {ok}/{asked}개 샷에 결과 있음, 전체 분석 {w}); 실패한 샷은 결정적 분석에만 의존",
                 "VLM partly active ({m}: {ok}/{asked} shots answered, whole-video pass {w}); failed shots rely on deterministic forensics only",
                 m=info.get("model", ""), ok=info.get("ok_shots", 0), asked=info.get("asked_shots", 0),
                 w=(T("있음", "succeeded") if info.get("whole_ok") else T("실패", "failed"))) + capped
    limited = T("실사/AI/3D 구분이 픽셀 통계에만 의존하므로 신뢰도에 한계가 있음", "live action / AI / 3D are told apart from pixel statistics only, so confidence is limited")
    if status == "failed":
        err = (info.get("errors") or [""])[0]
        return T("VLM을 요청했지만 호출이 모두 실패({m}: {e}), 이번에는 VLM을 켜지 않은 것과 같음; {l}. 나중에 다시 시도하거나 모델 변경",
                 "VLM requested but every call failed ({m}: {e}), so this run is the same as no VLM; {l}. Retry later or switch models",
                 m=info.get("model", ""), e=err[:80], l=limited)
    if status == "not_configured":
        return T("VLM을 요청했지만 설정을 찾지 못해 이번에는 VLM 미사용; {l}. {h}", "VLM requested but no configuration found, so this run had no VLM; {l}. {h}", l=limited, h=T(SETUP_HINT, SETUP_HINT_EN))
    return T("VLM 미사용; {l}. 그림을 볼 수 있는 agent: rea-video review로 샷별로 그림을 보고 apply-review로 반영; 그렇지 않으면 {h}",
             "No VLM; {l}. An agent that can see images: run rea-video review, look at each shot and merge with apply-review; otherwise {h}", l=limited, h=T(SETUP_HINT, SETUP_HINT_EN))


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def parse_json(text: str) -> dict:
    """The answer object in a model's reply: the last complete top-level one, after any reasoning or example.
    A reply cut off inside an object is an error, so the call is retried instead of keeping a fragment of it."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.I).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    dec = json.JSONDecoder()
    found = None
    pos = text.find("{")
    while pos != -1:
        try:
            found, end = dec.raw_decode(text, pos)
            pos = text.find("{", end)
        except ValueError:
            if re.match(r"\{\s*\"", text[pos:]):
                raise ValueError("incomplete JSON object in VLM response") from None
            pos = text.find("{", pos + 1)  # a stray brace in the prose
    if found is None:
        raise ValueError("no JSON object in VLM response")
    return found


class VLMClient:
    # after this many requests in a row fail on every model, stop calling the service for this run
    MAX_DEAD_REQUESTS = 2
    REQUEST_ERRORS = (400, 413, 415, 422)  # the endpoint rejects this request's content, not the service being down

    def __init__(self, cfg: VLMConfig, cache_dir: Path | None = None):
        self.cfg = cfg
        self.media = cfg.media
        self.cache_dir = cache_dir
        self.dead_requests = 0
        self.dead_reason = ""  # what the last of those requests failed with: a skipped call reports it
        self.models = list(cfg.models)  # reordered: the last model that answered goes first
        self.video_part = cfg.video_part if cfg.video_part in ("image_url", "video_url") else "image_url"
        self._part_settled = cfg.video_part in ("image_url", "video_url")  # set by the user, or learned from an answer / a second refusal
        self._lock = threading.Lock()
        host = re.sub(r"^https?://", "", cfg.base_url).split("/")[0].rsplit("@", 1)[-1].split(":")[0]
        if cfg.base_url.lower().startswith("http://") and host not in ("localhost", "127.0.0.1", "::1", "[::1]"):
            LOG.warning("REA_VLM_BASE_URL이 https가 아니어서 API key가 %s에 평문으로 전송됩니다", host)
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def gave_up(self) -> bool:
        return self.dead_requests >= self.MAX_DEAD_REQUESTS

    def describe(self) -> str:
        return self.cfg.describe()

    def _post(self, model: str, content: list[dict], max_tokens: int) -> str:
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}],
                           "max_tokens": max_tokens, "temperature": 0.2,
                           **({"reasoning_effort": self.cfg.reasoning_effort} if self.cfg.reasoning_effort else {})}).encode()
        # urllib's default "Python-urllib/x.y" gets a 403 from some gateways, which looks like a bad key
        req = urllib.request.Request(self.cfg.base_url + "/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg.api_key}",
                                              "User-Agent": f"rea-video/{__version__}"})
        with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
            data = json.loads(resp.read().decode())
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:  # e.g. "choices": [] after a safety block -> try the next model
            raise ValueError(f"no answer in VLM response: {str(data)[:160]}") from exc
        if isinstance(content, list):  # some gateways return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty VLM answer")
        return content

    def ask_json(self, prompt: str, media: list[tuple[Path, str]], max_tokens: int = 4096) -> dict:
        # Use the configured order, not self.models: successful fallbacks reorder
        # the latter during a run. Never include the API key in the cache identity.
        request = {"prompt": prompt, "base_url": self.cfg.base_url.rstrip("/"),
                   "models": self.cfg.models, "max_tokens": max_tokens,
                   **({"reasoning_effort": self.cfg.reasoning_effort} if self.cfg.reasoning_effort else {})}
        h = hashlib.sha1(json.dumps(request, sort_keys=True, ensure_ascii=False).encode())
        for p, mime in media:
            h.update(mime.encode())
            h.update(hashlib.sha1(p.read_bytes()).digest())
        key = h.hexdigest()
        cached = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if cached and cached.is_file():
            try:
                got = json.loads(cached.read_text(encoding="utf-8"))
                if isinstance(got, dict):
                    return got
            except (OSError, ValueError):
                pass  # a half-written file from an interrupted run: ask again
        if self.gave_up:
            # the reason goes first: callers keep the head of the message, and "skipped" alone hides a bad key or a 500
            raise RuntimeError(f"{self.dead_reason} (VLM skipped: earlier requests failed on every model)")
        has_video = any(mime.startswith("video/") for _, mime in media)
        part = self.video_part
        swapped = False

        def build(video_part: str) -> list[dict]:
            parts = [{"type": video_part, video_part: {"url": _data_uri(p, mime)}} if mime.startswith("video/")
                     else {"type": "image_url", "image_url": {"url": _data_uri(p, mime)}} for p, mime in media]
            return parts + [{"type": "text", "text": prompt}]

        content = build(part)
        last: Exception | None = None
        refused = False
        with self._lock:
            models_snapshot = list(self.models)
        for model in models_snapshot:
            for attempt in range(2):
                try:
                    t = time.time()
                    text = self._post(model, content, max_tokens)
                    out = parse_json(text)
                    out["_model"] = model
                    out["_seconds"] = round(time.time() - t, 1)
                    if cached:
                        tmp = cached.with_name(f"{cached.name}.{os.getpid()}.{threading.get_ident()}.part")
                        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                        tmp.replace(cached)
                    with self._lock:  # shots run in a thread pool
                        self.dead_requests = 0
                        if has_video:
                            self.video_part, self._part_settled = part, True
                        if model in self.models and self.models[0] != model:
                            self.models.remove(model)
                            self.models.insert(0, model)
                    return out
                except urllib.error.HTTPError as exc:
                    try:
                        why = exc.read()[:300].decode(errors="ignore").strip()
                    except Exception:
                        why = ""
                    last = RuntimeError(f"HTTP {exc.code} {exc.reason}: {why}" if why else f"HTTP {exc.code} {exc.reason}")
                    LOG.warning("VLM %s attempt %d failed: %s", model, attempt + 1, str(last)[:200])
                    if exc.code in self.REQUEST_ERRORS:
                        if has_video and not self._part_settled and not swapped:
                            # some endpoints take a clip only as a video_url part: try that form once
                            part, swapped = "video_url", True
                            content = build(part)
                            continue
                        if swapped:  # refused both ways: this endpoint does not take clips, stop trying the other form
                            with self._lock:
                                self._part_settled = True
                        # this request is what the endpoint refuses (too large, video not accepted): the same
                        # bytes will not pass a second time, and other shots are not affected
                        refused = True
                        break
                    if exc.code == 429:
                        try:
                            wait = float(exc.headers.get("Retry-After") or 5)
                        except (TypeError, ValueError):
                            wait = 5.0
                        time.sleep(min(max(wait, 1.0), 30.0))
                    elif 400 <= exc.code < 500 and exc.code != 408:
                        break  # bad key, unknown model: retrying this model changes nothing, the next one may answer
                    else:
                        time.sleep(1.5)
                except (OSError, http.client.HTTPException, ValueError, KeyError) as exc:
                    last = exc
                    LOG.warning("VLM %s attempt %d failed: %s", model, attempt + 1, str(exc)[:200])
                    time.sleep(1.5)
        if not refused and not isinstance(last, (ValueError, KeyError)):  # transport/server errors, not a bad answer
            with self._lock:
                self.dead_reason = str(last)
                self.dead_requests += 1
        raise RuntimeError(f"all VLM models failed: {last}")


SHOT_PROMPT = """당신은 영상 제작 역설계 전문가입니다. 이 샷의 「기본 화면」이 어떤 방식으로 제작되었는지 판단하고, 재현할 수 있는 설명을 제공하세요.
화면에서 직접 본 증거에만 근거하고, 확실하지 않으면 확률 분포를 솔직하게 제시하세요.

기본 화면 분류(label_probs의 key, 확률 합은 1):
- live_action: 실제 카메라/휴대폰 실사(실제 인물과 환경, 실제 빛과 물리, 센서 노이즈, 손떨림, 초점 호흡, 자연스러운 모션 블러)
- ai_video: AI 생성 영상(텍스트/이미지/참조 기반 생성). 흔한 허점: 물체나 손가락 변형, 텍스처가 "끓는" 깜빡임, 물리적 부자연스러움, 깨진 글자, 배경 인물 기형, 지나치게 완벽한 조명과 피부, 느리게 떠다니는 동작, 샷 끝에서 멈춤
- avatar: 디지털 휴먼 내레이션(인물 사진 한 장이 오디오로 구동되어 말함, 입 모양 구동, 머리가 살짝 흔들리고 몸은 거의 안 움직임)
- cg_3d: 전통적 3D 렌더링(Blender/C4D/UE), 깔끔한 지오메트리, 규칙적인 재질, 일관된 빛과 그림자, 변형 없는 정확한 움직임
- code_render: 코드/템플릿으로 렌더링한 화면(MG 모션, 글자 조판, UI, 차트, PPT식 카드, 그라데이션/간유리/네온 글로우 배경, 프랙털과 셰이더로 만든 색장, 어두운 바탕의 입자/점 구름/와이어프레임 데이터 시각화: Remotion/HTML/Canvas, Three.js, Manim, AE Plexus/Trapcode처럼 매개변수로 생성한 그래픽)
- screen_capture: 화면 녹화나 웹/앱 캡처(실제 UI 요소, 커서, 스크롤)
- still_motion: 정지 이미지 한 장을 줌/팬(Ken Burns)한 것, 화면 내부에 독립적인 움직임 없음
- static_hold: 정지 화면 고정(이미지나 카드가 움직이지 않음)
- anim_2d: 2D 애니메이션(손그림 프레임, Live2D, AE/Spine 캐릭터 애니메이션, 플랫 일러스트풍): 선과 평면 색, 캐릭터가 본이나 프레임 단위로 움직임, 흔히 "2프레임에 한 번" 변화
- stop_motion: 스톱모션(점토, 펠트, 종이 인형, 레고 등 실물을 한 프레임씩 촬영): 실제 재질과 조명, 끊기는 동작, 프레임 간 미세한 깜빡임, 지문과 질감 디테일
- film_footage: 잘라 넣은 기존 영상 작품 화면(영화, 드라마, 웹드라마, 세로형 숏드라마 클립, 영상 해설·믹스·명장면 모음에 흔함): 알아볼 수 있는 배우나 작품, 전문 제작진의 조명과 다중 카메라, 많은 엑스트라와 세트, 오프닝·엔딩 자막, 방송국 로고나 플랫폼 워터마크, 검은 띠 안의 와이드 화면

화면이 실사나 사실적인 화면이면 「어떻게 찍고 어떻게 조명했는지」(aspects의 각 항목)도 분석하고, 순수 그래픽/글자/UI 화면은 해당 필드에 "해당 없음"이라고 쓰세요.

또한 화면에 「가져다 넣은 실제 소재」가 있는지 판단하세요: 실사 클립, 실제 사진, 상품 실사 사진, 브랜드 로고, 웹/앱 캡처나 화면 녹화.
embedded_assets에 하나씩 나열하세요. 두 경우는 다릅니다: 화면 자체가 AI 생성 / 3D 모델링 / 실사일 때 그 안에 보이는 상품, 로고, 인물은
재현에 준비할 참고일 뿐이고(그래도 나열하면 시스템이 「참고 소재」로 분류), 레이아웃에 붙여 넣은 화면 녹화, 캡처, 사진, 영상 클립만 실제 픽셀입니다.

구분에 주의: 카툰/3D풍 AI 영상(변형, 깜빡임, 부정확)과 진짜 3D 렌더링(지오메트리 안정, 정확);
AI가 생성한 사실적 영상과 실사(손, 글자, 배경 디테일, 물리를 확인); AI 애니메이션풍 영상(변형, 선이 흔들림)과 진짜 2D 애니메이션(선이 안정적, 프레임 단위로 정확);
AI 가짜 스톱모션(재질이 프레임 사이에서 변함)과 진짜 스톱모션(같은 실물, 조명 불변, 프레임 단위 위치 이동만);
영상물 클립(기존 영화/드라마/숏드라마에서 잘라 옴: live_action은 영상 제작자나 고객이 직접 찍은 화면에만 사용)과 AI 숏드라마(얼굴이 지나치게 완벽하고 비슷비슷함, 손과 글자 오류, 엑스트라와 배경이 적음, 물체 변형); "영상 효과", "극 전개상 필요" 같은 면책 문구는 AI 숏드라마 해설에도 흔하므로 그것만으로 영상물 클립의 증거가 되지 않음;
어두운 바탕에서 빛나는 입자로 만든 장기, 인체, 지구, 분자 등의 과학 화면은 코드 렌더링(입자 시스템)이며 3D 실체 모델도 AI 영상이나 실사도 아님: 밝은 부분이 수만 개의 점이나 가는 선으로 이루어지고 연속적인 명암 표면이 없으며, 흔히 HUD식 챕터 패널과 지시선 주석이 붙음.
코드로 그린 화면에는 재질 텍스처가 없음: 넓은 매끄러운 그라데이션, 단색 블록, 글로우, 간유리 카드, CSS 3D 뒤집기 카드는 모두 코드 렌더링이며 3D 렌더링이 아님(3D 렌더링에는 천/나뭇결/금속 같은 재질, 그림자와 물체 간 빛 관계가 있음); 프랙털 줌, plasma 같은 무지갯빛 색장은 셰이더 생성이며 실사나 AI 영상이 아님.

실사(또는 스톱모션) 화면이 AI로 2차 가공되었다면 ai_edits에 하나씩 나열하세요: 얼굴 교체, 입 모양 맞추기/대사 변경, 전체 스타일 리드로잉, AI 의상 교체, 누끼 배경 교체/그린 스크린,
물체 추가·삭제·교체, 뷰티·얼굴 보정. 근거로 눈에 보이는 허점(얼굴 가장자리, 입 모양과 턱이 따로 놂, 머리카락과 배경 경계, 빛 불일치)을 쓰세요. 없으면 []로 쓰세요.

<<PERFORMANCE>>

결정적 분석이 제공하는 참고 신호(틀릴 수 있으며 화면이 우선):
{hints}

JSON만 반환하고 다른 글은 쓰지 마세요:
{{
  "label_probs": {{"live_action": 0, "ai_video": 0, "avatar": 0, "cg_3d": 0, "code_render": 0, "screen_capture": 0, "still_motion": 0, "static_hold": 0, "anim_2d": 0, "stop_motion": 0, "film_footage": 0}},
  "image_source": "ai_image|photo|graphic|screenshot|unknown",
  "evidence": ["눈에 보이는 구체적 증거, 가능하면 위치/시간 명시"],
  "generator_guess": "추정 생성 모델이나 도구(Seedance/Kling/Veo/Hailuo/Blender/Remotion/CapCut 템플릿 등), 판단 불가면 unknown",
  "description": "샷 내용: 피사체, 동작, 장면, 샷 크기, 카메라 움직임, 빛; 코드 렌더링 화면은 그래픽 요소가 무엇인지(입자/그라데이션/차트/카드/글자/벡터 도형), 어떤 형태를 이루는지, 색, 움직임(등장 방식, 흐름 방향, 변형, 카메라 푸시/오빗), 글자와 숫자 컴포넌트 위치를 명확히 작성",
  "shot_size": "클로즈업|근경|중경|전경|원경",
  "camera_move": "고정|푸시 인|풀 아웃|팬|트랙|팔로우|오빗|핸드헬드(hints의 실측 camera_traj와 net_zoom_pct 참고; camera_traj는 단서일 뿐: 인물의 전후 이동, 손떨림, 놓친 컷 때문에 오탐할 수 있으니 화면과 맞지 않으면 화면이 우선)",
  "style": "4차원 화풍·질감 키워드: ①렌더 매체(엄격히 구분: 외곽선 없는 3D CG 레이트레이싱 하드 서피스/서브서피스 렌더, 실기 실사 광학, 2.5D 두껍게 칠한 일러스트, 2D 선화 평면 채색. 외곽선 없는 3D CG를 2차원 일러스트로 뭉뚱그리면 안 됨) ②재질의 미세 질감(피부 모공, 직물 씨실날실, 헤어라인/마모 금속, 수면·식생 입자 등) ③빛 대비(고대비 로우키 역광, 부드러운 확산광, 날카로운 윤곽광 등) ④렌즈 광학 특징(전경 흐림 가림, 대구경 보케 Bokeh, 하이라이트 번짐 Bloom)",
  "overlay_text": ["후반에 화면에 얹은 글자(자막/제목), 장면 속 실물 글자는 제외"],
  "aspects": <<SHOT_ASPECTS>>,
  "material_origin": "real|ai_generated|rendered|mixed(화면이 주로 실제 소재 / AI 생성 / 제작자 렌더 / 혼합)",
  "embedded_assets": [{{"kind": "real_footage|photo|screenshot|screen_recording|product_photo|logo|ai_image", "description": "무엇이며 화면 어디에 있는지", "is_real_material": true}}],
  "ai_edits": [{{"kind": "face_swap|lip_sync|restyle|outfit_swap|bg_replace|object_edit|beautify", "evidence": "눈에 보이는 허점"}}],
  "performance": {{"who": "", "emotion": "", "intensity": "low|mid|high", "face": "", "body": "", "arc": [], "voice": "", "key": false, "move": "", "movers": 0, "full_body": null, "backdrop": "", "en": ""}},
  "replication": {{
    "image_prompt": "첫 프레임 재현용 한국어 이미지 프롬프트: 샷 크기, 카메라 앵글, 피사체의 화면 속 위치와 방향, 4차원 질감(렌더 매체, 재질 미세 질감, 빛 대비, 전경 흐림/보케 Bokeh/번짐 Bloom; 외곽선 없는 3D CG는 검은 외곽선이 없다고 명시)을 구체적이고 실행 가능하게 작성; 인물이 있으면 첫 프레임의 자연스러운 표정 작성",
    "video_prompt": "이 샷 재현용 한국어 영상 프롬프트: 실측 움직임 신호(camera_traj와 motion_regime; camera_traj는 단서일 뿐: 인물의 전후 이동, 손떨림, 놓친 컷 때문에 오탐할 수 있으니 화면과 맞지 않으면 화면이 우선)를 참고해 동작 과정, 환경의 2차 물리 움직임, 끝 상태, 카메라 움직임의 방향과 크기를 작성; motion_regime=anchored_pose면 피사체의 핵심 자세와 방향이 고정되고 움직임은 주로 카메라 시차와 바람에 날리는 머리카락·옷자락/물 흐름/빛 입자/미세 표정에서 온다고 설명하고 이런 2차 움직임을 충분히 쓰되, 일어나지 않은 돌아서기, 걷기, 손 들기 같은 큰 동작은 절대 지어내지 말 것; motion_regime=articulated_action이면 시작·끝 프레임의 실제 변화에 따라 팔다리 동작 궤적과 마무리를 작성; 얼굴 표정은 절제된 눈에 보이는 근육 변화로 쓰고, 긍정문으로만 쓰며 부정문 금지",
    "video_prompt_en": "same video prompt in English (use measured camera_traj and motion_regime as hints, the frames win when they disagree; preserve full secondary physics and 3D parallax without inventing unmeasured limb/torso actions)",
    "motion_prompt": "이미지→영상(첫 프레임/첫·끝 프레임 모드)용 순수 움직임 프롬프트: 피사체의 앞으로의 실제 움직임 변화, 환경의 물리 움직임(바람/유체/입자/빛 변화), 끝 상태, 카메라 움직임의 방향과 크기만 쓰고, 첫 프레임 이미지에 이미 있는 정적인 외모, 의상, 배경은 반복하지 않음",
    "motion_prompt_en": "same motion-only prompt in English (verified action progression, secondary physics, end state and camera trajectory only, without repeating static look/scene)"
  }}
}}"""


# appended to SHOT_PROMPT when one clip covers several jump-cut pieces of the same take
# which clip the shot pass gets: with its sound when someone speaks in it, so the delivery is heard, not read off lips
SOUND_NOTE = "\n이 클립에는 원본음이 있습니다: performance.voice는 들리는 대로 쓰고(말투, 속도, 음량, 멈춤, 문장 끝이 올라가는지 내려가는지), 입 모양만 보고 추측하지 마세요.\n"
SILENT_NOTE = "\n이 구간에서는 사람 목소리가 감지되지 않아 클립에 소리를 넣지 않았습니다: performance.voice는 비워 두세요.\n"

TAKE_NOTE = """
이 영상은 같은 카메라 위치의 같은 소재를 {n}개 구간(점프 컷)으로 자른 것이며, 뒤의 구간들은 클립 시작 {cuts}초 후에 시작합니다.
제작 방식, 촬영법, 소재(label_probs, aspects, embedded_assets 등)는 전체에 대해 한 번만 답하면 됩니다.
추가로 segments 배열에 각 구간의 내용을 순서대로 총 {n}개 항목으로 쓰세요:
"segments": [{{"description": "이 구간의 피사체, 동작, 끝 상태", "replication": {{"video_prompt": "이 구간 재현용 한국어 영상 프롬프트", "video_prompt_en": "same in English", "motion_prompt": "첫 프레임 모드용 순수 움직임 한국어 프롬프트", "motion_prompt_en": "motion-only in English"}}}}]
"""


def take_results(raw: dict, n: int) -> list[dict]:
    """Split one answer about a jump-cut take into per-piece answers: the shared verdict, with each piece's own
    description and video prompt when the model gave one per piece."""
    segs = raw.pop("segments", None)
    segs = segs if isinstance(segs, list) and len(segs) == n else [None] * n
    out = []
    for seg in segs:
        r = copy.deepcopy(raw)
        if isinstance(seg, dict):
            if isinstance(seg.get("description"), str) and seg["description"].strip():
                r["description"] = seg["description"]
            rep = seg.get("replication")
            if isinstance(rep, dict):
                r["replication"] = {**(r.get("replication") or {}), **{k: v for k, v in rep.items() if isinstance(v, str) and v.strip()}}
        out.append(r)
    return out


WHOLE_PROMPT = """당신은 숏폼 영상 분석 전문가입니다. 이 영상을 끝까지 보고 **주의 깊게 들은 뒤**, 구성, 카피, 소리, 전체 제작 방식을 분석하세요.
소리는 재현할 수 있을 만큼 분석: 내레이션이 사람인지 TTS인지와 음색; 배경음악의 스타일/분위기/리듬/AI 생성 또는 유명 곡 여부;
음악 출처를 판단할 때 영상 형식을 함께 고려: AI 뮤직비디오(전체가 노래 한 곡, 가사가 화면 내용 그대로)는 AI 생성 노래일 가능성이 높고, 일반 영상의 배경음악은 기존 라이브러리일 가능성이 높음;
곡명을 알아들을 수 있으면 쓰고, lyrics_match_content는 가사가 이 영상의 구체적인 내용/캐릭터/상품을 노래하는지를 나타냄.
모든 효과음의 발생 시점, 종류, 화면의 어떤 사건에 대응하는지.
편집 패키징은 빠짐없이: 자막 외의 꾸밈 글자, 제목, 챕터 패널, 태그(물체를 따라다니는 주석 포함)를 하나씩 시간, 스타일, 애니메이션과 함께 나열;
후반에 붙인 이모티콘, GIF, emoji, 스티커, 화면 속 화면 창, 화살표·동그라미 주석은 등장/사라짐 시간과 위치를 하나씩 나열(화면 자체의 내용은 제외).
캐릭터는 샷이 달라도 같은 인물로 인식: 주요 캐릭터(사람, 동물, 카툰 캐릭터, 디지털 휴먼, 주인공인 상품)마다 번호를 붙이고, 같은 캐릭터를 다시 그릴 수 있을 정도로 외모를 작성; 장면도 마찬가지(같은 장소의 다른 카메라 위치는 한 장면); 소품 / 상품 / 로고는 따로 나열.
구성은 서사 흐름을 분석: segments의 각 구간에는 beat(이 구간이 무엇을 말하는지 한 문장) 외에, role에서 서사상의 역할을 선택:
<<NARRATIVE_ROLES>>
감지된 샷 분할(초, 순서대로 샷 #1, #2…): {shots}

JSON만 반환하세요:
{{
  "summary": "한 문장 요약",
  "format": "내레이션|스토리|상품 소개|지식 해설|MV|믹스|영상 해설|기타",
  "hook": "처음 3초가 어떻게 시선을 잡는지",
  "highlights": ["이 영상이 뜨거나 팔리게 하는 핵심 기법 2–4개, 각각 기법 + 몇 초 + 효과가 있는 이유, 빈말 금지"],
  "segments": [{{"start": 0.0, "end": 3.0, "role": "<<NARRATIVE_ENUM>>", "beat": "이 구간이 말하는 것(한 문장, 주제를 바꿔도 따라 쓸 수 있게)", "copy": "이 구간의 내레이션/자막 카피", "audio": "목소리/음악/효과음"}}],
  "narration": {{"type": "tts|human|none|mixed", "voice": "성별/연령대/음색", "style": "속도, 감정, 말버릇", "language": "ko|zh|en|...",
                 "lines": [{{"start": 0.0, "end": 2.0, "speaker": "캐릭터 번호 또는 내레이션", "text": "대사/내레이션 원문",
                            "delivery": "이 문장의 말투, 속도, 음량, 멈춤(낮춘 목소리 / 웃으며 / 다급하게 / 한숨); 앞 문장과 같으면 비움"}}]}},
  "music": {{"present": true, "segments": [{{"start": 0.0, "end": 10.0}}], "style": "스타일", "genre": "장르", "mood": "분위기",
            "instruments": ["주요 악기"], "bpm_estimate": 0, "has_vocals": false,
            "source_guess": "ai_generated|stock_library|popular_song|original|unknown", "song_guess": "유명 곡이면 곡명, 아니면 비움",
            "lyrics_excerpt": "사람이 노래하면 가사 몇 줄", "lyrics_match_content": false,
            "ending": "natural_end|fade_out|hard_cut",
            "beat_synced_cuts": false}},
  "sfx": [{{"t": 0.0, "type": "whoosh|pop|ding|click|typing|impact|laugh|applause|notification|cash|other", "description": "들리는 소리",
           "sync_with": "cut|text_pop|action|transition|none"}}],
  "ambience": "환경음(거리, 실내, 없음)",
  "mix": "목소리/BGM/효과음의 음량 관계, 목소리가 나올 때 음악을 낮추는지(ducking)",
  "subtitles": {{"present": true, "style": "글꼴/외곽선/색/위치/글자별 하이라이트 등"}},
  "text_effects": [{{"t": 0.0, "text": "꾸밈 글자/제목/태그의 글자", "kind": "꾸밈 글자|제목|챕터 패널|태그|흐르는 댓글", "style": "글꼴, 색, 외곽선, 바탕 상자, 크기",
                    "animation": "팝업/확대/흔들림/타자기/글자별 하이라이트/슬라이드 인/없음"}}],
  "stickers": [{{"t0": 0.0, "t1": 1.0, "what": "이모티콘/GIF/emoji/정지 스티커/화면 속 화면/화살표·동그라미 주석", "where": "화면 속 위치",
                "description": "무엇을 붙였는지", "animated": true}}],
  "style": "전체 시각 스타일과 색보정: 화풍, 질감, 색조, 참고할 만한 스타일(픽사 / 필름 느낌 / 인스타 감성 등)",
  "characters": [{{"id": "A", "name": "호칭(캐릭터명 / 상품명 / 진행자 / 내레이터)", "kind": "person|animal|cartoon|avatar|product|other",
                  "look": "외모: 체형, 머리 모양이나 털색, 의상, 액세서리, 특징", "role": "영상에서의 역할(주인공 / 조연 / 소개되는 상품 / 내레이션)",
                  "voice": "대사가 있으면 음색, 없으면 비움", "shots": [1, 2]}}],
  "scenes": [{{"id": "S1", "where": "장소 / 환경", "when": "낮|밤|실내|불명", "look": "세트, 색조, 빛", "shots": [1, 2]}}],
  "props": [{{"name": "소품 / 상품 / 로고 / 문서", "note": "어디에 나오고 어떤 역할인지", "shots": [1]}}],
  "aspects": <<VIDEO_ASPECTS>>,
  "overall_production": "전체 제작 방식 판단(실사/AI 생성/코드 렌더링/혼합)과 이유",
  "warnings": []
}}"""


from .aspects import prompt_block as _aspect_block  # noqa: E402
from .narrative import ROLE_GUIDE as _ROLE_GUIDE, ROLES as _ROLES  # noqa: E402

WHOLE_PROMPT = WHOLE_PROMPT.replace("<<NARRATIVE_ROLES>>", _ROLE_GUIDE).replace("<<NARRATIVE_ENUM>>", "|".join(_ROLES))

from .performance import GUIDE as _PERF_GUIDE  # noqa: E402

SHOT_PROMPT = SHOT_PROMPT.replace("<<SHOT_ASPECTS>>", _aspect_block(video=False)).replace("<<PERFORMANCE>>", _PERF_GUIDE.replace("{", "{{").replace("}", "}}"))
WHOLE_PROMPT = WHOLE_PROMPT.replace("<<VIDEO_ASPECTS>>", _aspect_block(video=True))


def shot_hints(features: dict, facts: dict, det_top: str, det_prob: float) -> str:
    keys = ["noise_sigma", "temporal_noise", "flat_ratio", "palette95", "dup_ratio", "camera", "camera_traj",
            "net_zoom_pct", "parallax_score", "kenburns_score", "local_motion_ratio", "pose_change", "motion_regime"]
    parts = [f"{k}={features.get(k):.3g}" if isinstance(features.get(k), float) else f"{k}={features.get(k)}"
             for k in keys if features.get(k) is not None or k in ("noise_sigma", "camera", "dup_ratio")]
    parts.append(f"temporal_family={facts.get('temporal_family')}, pulldown={facts.get('pulldown')}, graphic_score={facts.get('graphic_score')}, fine_dark={facts.get('fine_dark')}, vector_fill={facts.get('vector_fill')}")
    parts.append(f"결정적 1차 판단={det_top} ({det_prob:.0%})")
    return "; ".join(parts)


def _sec(v) -> float | None:
    """0.5 / "0.5" / "00:03" / "1:02.5" -> seconds; anything else -> None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if v == v else None
    if isinstance(v, str):
        try:
            parts = [float(x) for x in v.strip().rstrip("s").split(":")]
        except ValueError:
            return None
        if 1 <= len(parts) <= 3:
            return sum(x * 60 ** i for i, x in enumerate(reversed(parts)))
    return None


_TIME_KEYS = ("t", "t0", "t1", "start", "end")


def _items(v) -> list[dict]:
    """A list of dicts with clean time fields (bad times dropped, not crashing consumers)."""
    out = []
    for e in v if isinstance(v, list) else []:
        if not isinstance(e, dict):
            continue
        e = dict(e)
        for k in _TIME_KEYS:
            if k in e:
                sec = _sec(e[k])
                if sec is None:
                    del e[k]
                else:
                    e[k] = sec
        out.append(e)
    return out


def normalize_whole(raw) -> dict | None:
    """Coerce the whole-video answer to the shape WHOLE_PROMPT asks for, so one malformed field (a model answering
    "narration": "none", or "t": "00:03") cannot crash finalize -- and keep crashing, since the answer is cached."""
    if not isinstance(raw, dict):
        return None
    w = dict(raw)
    for k in ("narration", "music", "subtitles", "aspects"):
        if k in w and not isinstance(w[k], dict):
            del w[k]
    for k in ("segments", "sfx", "text_effects", "stickers", "characters", "scenes", "props"):
        if k in w:
            w[k] = _items(w[k])
    for k, sub in (("narration", "lines"), ("music", "segments")):
        if k in w and sub in w[k]:
            w[k] = dict(w[k], **{sub: _items(w[k][sub])})
    for k in ("summary", "format", "hook", "ambience", "mix", "style", "overall_production"):
        if k in w and w[k] is not None and not isinstance(w[k], str):
            w[k] = str(w[k])
    if "highlights" in w:
        h = w["highlights"] if isinstance(w["highlights"], list) else [w["highlights"]]
        w["highlights"] = [str(x) for x in h if isinstance(x, (str, int, float)) and str(x).strip()][:5]
    if "warnings" in w and not isinstance(w["warnings"], list):
        w["warnings"] = [str(w["warnings"])] if w["warnings"] else []
    return w


def normalize_shot_result(raw: dict) -> dict:
    probs = raw.get("label_probs")
    probs = probs if isinstance(probs, dict) else {}
    ev = raw.get("evidence")
    if isinstance(ev, str):  # a bare string would otherwise be listed one character per line
        raw["evidence"] = [ev] if ev.strip() else []
    elif not isinstance(ev, list):
        raw["evidence"] = []
    clean = {}
    for k in LABELS:
        try:
            clean[k] = max(0.0, float(probs.get(k, 0.0)))
        except (TypeError, ValueError):
            clean[k] = 0.0
    total = sum(clean.values()) or 1.0
    raw["label_probs"] = {k: v / total for k, v in clean.items()}
    # the answer is cached, so a wrong type here would break the report on every later run, not only this one
    for k in _SHOT_TEXT:
        if k in raw and not isinstance(raw[k], str):
            raw[k] = _text(raw[k])
    for k in ("embedded_assets", "ai_edits", "segments"):
        if k in raw:
            raw[k] = [e for e in raw[k] if isinstance(e, dict)] if isinstance(raw[k], list) else []
    if "overlay_text" in raw:
        v = raw["overlay_text"]
        raw["overlay_text"] = [_text(e) for e in (v if isinstance(v, list) else [v]) if e not in (None, "", [], {})]
    for k in ("aspects", "replication"):
        if k in raw and not isinstance(raw[k], dict):
            del raw[k]
    if "performance" in raw:
        from .performance import clean as _perf

        raw["performance"] = _perf(raw["performance"])
    if "replication" in raw:
        raw["replication"] = {k: v if isinstance(v, str) else _text(v) for k, v in raw["replication"].items()}
    return raw


_SHOT_TEXT = ("description", "style", "generator_guess", "image_source", "shot_size", "camera_move", "material_origin")


def _text(v) -> str:
    """A model's stray list / number / null where a sentence was asked for, as one string."""
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return "；".join(_text(e) for e in v if e not in (None, ""))
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def prompt_lang_note() -> str:
    """Appended to SHOT_PROMPT / WHOLE_PROMPT: free-text answers follow the report language (enum values stay as given)."""
    from .i18n import lang

    if lang() == "en":
        return ("\n\nWrite every free-text value (evidence, description, style, summary, copy, prompts, aspects answers) in English. "
                "Keep enum values exactly as listed. `image_prompt` and `video_prompt` in English; `video_prompt_en` may repeat it.")
    return ("\n\n모든 자유 텍스트 값(evidence, description, style, summary, copy, prompts, aspects 답변)은 한국어로 작성하세요. "
            "열거형 값은 목록 그대로 두세요.")


def make_client(cache_dir: Path | None = None):
    """The configured image / video reader: the REA_VLM_* endpoint when set, else Gemini's own API, else None."""
    from . import gemini

    cfg = VLMConfig.from_env()
    if cfg is not None:
        return VLMClient(cfg, cache_dir)
    return gemini.GeminiClient() if gemini.configured() else None
