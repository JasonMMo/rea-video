#!/usr/bin/env python3
"""rea-video 능력 지도를 검증하고, 능력 매트릭스를 생성할 수 있다.

사용법:
  python3 scripts/validate_capabilities.py            # 검증만 수행
  python3 scripts/validate_capabilities.py --matrix   # 검증 후 rea_video/capabilities/MATRIX.md 작성

검사 항목:
  1. 각 모델 항목이 rea_video/capabilities/schema.json을 따르는지
  2. 모델 id가 전역적으로 유일하고, primitives 참조가 모두 존재하는지
  3. 각 원시 기능에 사용 가능한(shutdown이 아닌) 모델이 하나 이상 있는지. 분석/렌더링류를 제외한 공백은 warning으로 보고한다
  4. routing.yaml의 signals/route/prefer/verify 참조가 모두 존재하는지
  5. prefer의 각 모델이 route 체인의 원시 기능 중 하나 이상을 지원하는지
  6. verified.date가 90일을 넘으면 warning을 준다(재검토 필요 안내)
  7. prompting.yaml(모델별 프롬프트 작성법)의 모델 id, 필드, 출처
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import yaml
try:
    from jsonschema import Draft202012Validator as SchemaValidator
except ImportError:  # 구버전 jsonschema
    from jsonschema import Draft7Validator as SchemaValidator

ROOT = Path(__file__).resolve().parent.parent
CAP = ROOT / "rea_video" / "capabilities"
STALE_DAYS = 90


def _normalize(x):
    """YAML은 2026-10-29를 date로 파싱하므로, 여기서 문자열로 다시 바꾼다."""
    if isinstance(x, (dt.date, dt.datetime)):
        return x.isoformat()
    if isinstance(x, dict):
        return {k: _normalize(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_normalize(v) for v in x]
    return x


def load_yaml(p: Path):
    with p.open(encoding="utf-8") as f:
        return _normalize(yaml.safe_load(f))


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    schema = json.loads((CAP / "schema.json").read_text(encoding="utf-8"))
    validator = SchemaValidator(schema)

    prim_doc = load_yaml(CAP / "primitives.yaml")
    metrics = set(prim_doc["metrics"].keys())
    primitives = {p["id"]: p for p in prim_doc["primitives"]}
    if len(primitives) != len(prim_doc["primitives"]):
        errors.append("primitives.yaml에 중복된 원시 기능 id가 있습니다")
    for p in prim_doc["primitives"]:
        for m in p.get("metrics", []):
            if m not in metrics:
                errors.append(f"원시 기능 {p['id']}이(가) 정의되지 않은 지표 {m}을(를) 참조합니다")

    models: dict[str, dict] = {}
    model_file: dict[str, str] = {}
    for f in sorted((CAP / "models").glob("*.yaml")):
        doc = load_yaml(f) or {}
        for m in doc.get("models", []):
            mid = m.get("id", "<missing id>")
            for e in validator.iter_errors(m):
                loc = "/".join(str(x) for x in e.absolute_path)
                errors.append(f"{f.name}:{mid}: schema 오류 {loc}: {e.message}")
            if mid in models:
                errors.append(f"모델 id 중복: {mid}({model_file[mid]} 와 {f.name})")
            models[mid] = m
            model_file[mid] = f.name
            for pid in m.get("primitives", []):
                if pid not in primitives:
                    errors.append(f"{f.name}:{mid}: 알 수 없는 원시 기능 {pid}")
            d = m.get("verified", {}).get("date")
            if d:
                age = (dt.date.today() - dt.date.fromisoformat(d)).days
                if age > STALE_DAYS:
                    warnings.append(f"{mid}: 검증 날짜 {d}가 {STALE_DAYS}일을 넘었으니 재검토가 필요합니다")

    live = {k: v for k, v in models.items() if v.get("status") != "shutdown"}
    by_prim: dict[str, list[str]] = {p: [] for p in primitives}
    for mid, m in live.items():
        for pid in m.get("primitives", []):
            if pid in by_prim:
                by_prim[pid].append(mid)
    for pid, ms in by_prim.items():
        if not ms:
            warnings.append(f"원시 기능 {pid}에 현재 사용 가능한 모델이 없습니다")

    routing = load_yaml(CAP / "routing.yaml")
    signals = set(routing.get("signals", {}).keys())
    for sname, s in routing.get("signals", {}).items():
        for pid in s.get("detected_by", []):
            if pid not in primitives:
                errors.append(f"signal {sname}: 알 수 없는 원시 기능 {pid}")

    def check_rule(r: dict, kind: str) -> None:
        rid = r.get("id", "<no id>")
        for s in (r.get("when") if isinstance(r.get("when"), list) else []):
            if s not in signals:
                errors.append(f"{kind} {rid}: 알 수 없는 signal {s}")
        route = r.get("route", [])
        for pid in route:
            if pid not in primitives:
                errors.append(f"{kind} {rid}: 알 수 없는 원시 기능 {pid}")
        for mid in r.get("prefer", []):
            if mid not in models:
                errors.append(f"{kind} {rid}: 알 수 없는 모델 {mid}")
                continue
            if models[mid].get("status") == "shutdown":
                errors.append(f"{kind} {rid}: 서비스 종료된 모델 {mid}을(를) 참조합니다")
            if not set(models[mid]["primitives"]) & set(route):
                errors.append(f"{kind} {rid}: 모델 {mid}이(가) route의 어떤 원시 기능 {route}도 지원하지 않습니다")
        for met in r.get("verify", []):
            if met not in metrics:
                errors.append(f"{kind} {rid}: 알 수 없는 지표 {met}")
        for pid in route:
            if pid in by_prim and not by_prim[pid]:
                errors.append(f"{kind} {rid}: 원시 기능 {pid}에 사용 가능한 모델이 없습니다")

    for key in ("rules", "audio_rules", "post_rules"):
        ids = [r.get("id") for r in routing.get(key, [])]
        if len(ids) != len(set(ids)):
            errors.append(f"routing.{key}에 중복된 id가 있습니다")
        for r in routing.get(key, []):
            check_rule(r, key)

    # ---------- 프롬프트 작성법 ----------
    notes = load_yaml(CAP / "prompting.yaml") or {}
    text_keys = {"structure", "language", "length", "multi_shot", "references", "dialogue", "negatives", "camera", "frame_mode", "frames", "rewriter"}
    list_keys = {"pitfalls", "unverified", "sources"}
    if not all(isinstance(x, str) for x in notes.get("keyframes", [])):
        errors.append("prompting.yaml: keyframes의 각 항목은 문자열이어야 합니다")
    for mid, n in (notes.get("models") or {}).items():
        if mid not in models:
            errors.append(f"prompting.yaml: 알 수 없는 모델 {mid}")
        if n.get("basis") not in ("probe", "user", "vendor", "third-party", "knowledge"):
            errors.append(f"prompting.yaml:{mid}: basis가 없거나 값이 잘못되었습니다")
        if not n.get("sources") or not all(str(u).startswith("http") for u in n["sources"]):
            errors.append(f"prompting.yaml:{mid}: sources에는 http(s) 링크가 하나 이상 있어야 합니다")
        for k, x in n.items():
            if k == "basis":
                continue
            if k == "lint":  # machine-checked format rules for final prompts (rea_video/generation.py lint_prompt)
                ok = isinstance(x, dict) and set(x) <= {"language", "max_chars", "max_cjk", "require", "forbid"} and all(
                    isinstance(f, dict) and f.get("re") and f.get("why") and set(f) <= {"re", "why", "when", "level"}
                    and f.get("when") in (None, "refs") and f.get("level") in (None, "error", "warn") for f in x.get("forbid") or [])
                if not ok:
                    errors.append(f"prompting.yaml:{mid}: lint 형식이 잘못되었습니다")
                continue
            if k == "draft":  # the layout of the tool's prompt draft for this model (rea_video/generation.py _draft)
                keys = {"lang", "head", "shot", "first_shot", "remix_shot", "join", "image_tag", "video_tag",
                        "negatives_line", "camera_brackets", "dialogue_fmt", "sfx_fmt", "tail"}
                ok = isinstance(x, dict) and set(x) <= keys and x.get("lang") in (None, "zh", "en")
                for f in ("shot", "first_shot", "remix_shot"):
                    for v in ((x or {}).get(f).values() if isinstance((x or {}).get(f), dict) else [(x or {}).get(f)]):
                        try:
                            v and v.format(i=1, I_WORD="ONE", text="", a="", z="", at="", s0=0, s1=1, d=1)
                        except (KeyError, IndexError, ValueError):
                            ok = False
                for f in ("dialogue_fmt", "sfx_fmt"):
                    for v in ((x or {}).get(f).values() if isinstance((x or {}).get(f), dict) else [(x or {}).get(f)]):
                        try:
                            v and v.format(speaker="S1", lang="English", text="", emotion="")
                        except (KeyError, IndexError, ValueError):
                            ok = False
                if not ok:
                    errors.append(f"prompting.yaml:{mid}: draft 형식이 잘못되었습니다")
                continue
            if k in text_keys and not isinstance(x, str) or k in list_keys and not (isinstance(x, list) and all(isinstance(i, str) for i in x)):
                errors.append(f"prompting.yaml:{mid}: 필드 {k}의 타입이 잘못되었습니다")
            elif k not in text_keys | list_keys:
                errors.append(f"prompting.yaml:{mid}: 알 수 없는 필드 {k}")
        if mid in models:
            m_aud = (models[mid].get("audio") or {}).get("native")
            dlg = str(n.get("dialogue") or "")
            if m_aud is True and ("没有音频" in dlg or "没有原生音频" in dlg or "오디오 없음" in dlg):
                errors.append(f"{mid}: models에는 audio.native=true로 표시됐지만 prompting.yaml에는 원생 오디오 없음으로 적혀 있습니다")
            if m_aud is False and "video.native_audio" in (models[mid].get("primitives") or []):
                errors.append(f"{mid}: audio.native=false인데 primitives에 video.native_audio가 포함되어 있습니다")
    for mid, m in live.items():
        if m.get("category") == "video" and mid not in (notes.get("models") or {}):
            warnings.append(f"{mid}: 아직 프롬프트 작성법(prompting.yaml)이 없습니다")

    # ---------- 출력 ----------
    print(f"원시 기능 {len(primitives)}개, 지표 {len(metrics)}개, 모델 {len(models)}개(사용 가능 {len(live)}개), "
          f"화면 규칙 {len(routing.get('rules', []))}개, 오디오 규칙 {len(routing.get('audio_rules', []))}개")
    for w in warnings:
        print(f"WARN  {w}")
    for e in errors:
        print(f"ERROR {e}")

    if "--matrix" in sys.argv and not errors:
        write_matrix(primitives, models, by_prim)
        print("rea_video/capabilities/MATRIX.md를 작성했습니다")

    if errors:
        print(f"\n검증 실패: 오류 {len(errors)}개")
        return 1
    print("\n검증 통과")
    return 0


def write_matrix(primitives: dict, models: dict, by_prim: dict) -> None:
    conf = {"high": "●", "medium": "◐", "low": "○"}
    lines = [
        "# 능력 매트릭스(자동 생성, 직접 수정 금지)",
        "",
        "`python3 scripts/validate_capabilities.py --matrix`가 `rea_video/capabilities/`를 바탕으로 생성합니다.",
        "신뢰도: ● high ◐ medium ○ low. 종료된 모델은 표시하지 않습니다.",
        "",
        "| 원시 요소 | 이름 | 사용 가능 모델 |",
        "|---|---|---|",
    ]
    for pid, p in primitives.items():
        ms = sorted(by_prim[pid])
        cell = ", ".join(f"{conf[models[m]['confidence']]} `{m}`" for m in ms) or "—(공백)"
        lines.append(f"| `{pid}` | {p['name']} | {cell} |")
    lines += ["", "## 모델 일람", "", "| 모델 | 업체 | 분류 | 상태 | 길이 상한(s) | 네이티브 오디오 | 상업 이용 | 검증 근거 |", "|---|---|---|---|---|---|---|---|"]
    for mid, m in sorted(models.items(), key=lambda kv: (kv[1]["category"], kv[0])):
        dur = (m.get("limits", {}).get("duration_s") or {}).get("max", "")
        aud = {True: "예", False: "아니오"}.get((m.get("audio") or {}).get("native"), "")
        com = {True: "예", False: "아니오", "conditional": "조건부"}[m["license"]["commercial"]]
        lines.append(f"| {m['name']} | {m['vendor']} | {m['category']} | {m['status']} | {dur} | {aud} | {com} | {m['verified']['basis']} {m['verified']['date']} |")
    (CAP / "MATRIX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
