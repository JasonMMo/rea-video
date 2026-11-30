"""rea-video command line."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from .util import ASR_LANGS, LOG, OCR_LANGS, load_env_files, read_json, setup_logging, read_image, write_json
from .i18n import LANGS, T, U, set_lang, set_ui_lang
from .classify import LABELS
from .vlm import vlm_note



def _env(args) -> None:
    from .memory import pref

    # 현재 디렉터리의 .env는 읽지 않음: 남의 저장소에서 실행할 때 VLM 주소나 CAPSULE_CINEMA_PYTHON을 바꿀 수 있기 때문
    files = [Path(__file__).resolve().parent.parent / ".env"]
    explicit = getattr(args, "env_file", None)
    env_file = explicit or pref("env_file")
    if env_file:
        if not Path(env_file).expanduser().is_file():
            # silently skipping it made people think the VLM was configured
            msg = U("설정 파일을 찾을 수 없습니다: {p}", "env file not found: {p}", p=env_file)
            if explicit:
                raise SystemExit(f"rea-video: {msg}")
            LOG.warning("%s%s", msg, U("(prefs env_file에서 지정)", " (from prefs env_file)"))
        files.insert(0, Path(env_file).expanduser())
    loaded = load_env_files(files)
    if loaded:
        LOG.debug("env loaded from %s", loaded)


def _ocr_lang(args) -> None:
    """--ocr-lang (or prefs ocr_lang) -> $REA_OCR_LANG, which overlay.get_ocr reads."""
    from .memory import pref

    lang = getattr(args, "ocr_lang", None) or pref("ocr_lang")
    if lang:
        if lang not in OCR_LANGS:
            raise SystemExit(U(f"오류: 지원하지 않는 OCR 언어{lang}(선택 가능:{', '.join(OCR_LANGS)}）", f"error: unsupported OCR language {lang} (choose from: {', '.join(OCR_LANGS)})"))
        os.environ["REA_OCR_LANG"] = lang


def _asr_lang(args) -> None:
    """--asr-lang (or prefs asr_lang) -> $REA_ASR_LANG, which speech.transcribe reads."""
    from .memory import pref

    lang = getattr(args, "asr_lang", None) or pref("asr_lang")
    if lang:
        if lang not in ASR_LANGS:
            raise SystemExit(U(f"오류: 지원하지 않는 음성 인식 언어{lang}(선택 가능:{', '.join(ASR_LANGS)}）", f"error: unsupported speech language {lang} (choose from: {', '.join(ASR_LANGS)})"))
        os.environ["REA_ASR_LANG"] = lang


def _check_vlm_config() -> None:
    """Fail fast on a misconfigured VLM: a typo in REA_VLM_MEDIA must not silently run text-only."""
    from .vlm import VLMConfig

    try:
        VLMConfig.from_env()
    except ValueError as exc:
        raise SystemExit(f"rea-video: {exc}")


def _vlm_client(out: Path):
    from .vlm import make_client

    client = make_client(out / "vlm_cache")
    if client is None:
        raise SystemExit(U("rea-video: --vlm에는 GEMINI_API_KEY 또는 REA_VLM_BASE_URL / REA_VLM_API_KEY / REA_VLM_MODEL이 필요합니다",
                           "rea-video: --vlm needs GEMINI_API_KEY, or REA_VLM_BASE_URL / REA_VLM_API_KEY / REA_VLM_MODEL"))
    return client


def cmd_decompose(args) -> int:
    from .pipeline import decompose

    _ocr_lang(args)
    _asr_lang(args)

    out = Path(args.out) if args.out else Path("out") / Path(args.video).stem
    from .memory import pref

    meta = None
    if args.meta:
        s_meta = args.meta.strip()
        try:
            meta = json.loads(s_meta) if s_meta.startswith("{") else read_json(Path(s_meta))
        except (ValueError, OSError) as exc:
            raise SystemExit(U(f"rea-video: --meta 파싱 실패:{exc}", f"rea-video: invalid --meta: {exc}"))
    use_vlm = args.vlm or (pref("vlm") == "on" and not args.no_vlm)
    if use_vlm:
        _check_vlm_config()
    stems = not args.no_stems and pref("stems", "on") == "on"
    lang = args.lang or pref("lang", "zh")
    if lang not in LANGS:
        raise SystemExit(U(f"오류: 지원하지 않는 보고서 언어{lang}(선택 가능:{', '.join(LANGS)}）", f"error: unsupported report language {lang} (choose from: {', '.join(LANGS)})"))
    b = decompose(args.video, out, use_vlm=use_vlm, whole_vlm=not args.no_whole, ocr=not args.no_ocr,
                  workers=args.workers, engine=args.engine or pref("engine"), platform_meta=meta, stems=stems,
                  packaging=not args.no_packaging, lang=lang, asr=not args.no_asr, max_shots_vlm=max(1, args.max_vlm_shots),
                  speakers=not args.no_speakers, survey=not args.no_survey, moments=not args.no_moments)
    print(json.dumps({"out": str(out), "verdict": b["summary"]["verdict"], "shots": b["summary"]["shots"],
                      "confidence": b["summary"]["confidence"], "vlm": b["summary"]["vlm"],
                      "report": str(out / "report.html")}, ensure_ascii=False, indent=2))
    return 0


def cmd_survey(args) -> int:
    from .media import video_info
    from .memory import pref
    from .shots import build_track, detect_shots
    from .survey import run, vlm_asker

    out = Path(args.out) if args.out else Path("out") / Path(args.video).stem
    info = video_info(args.video)
    track = build_track(str(args.video), info)
    asker = None
    if args.vlm or (pref("vlm") == "on" and not args.no_vlm):
        _check_vlm_config()
        from .vlm import prompt_lang_note

        asker = vlm_asker(_vlm_client(out), prompt_lang_note())
    res = run(Path(args.video).expanduser().resolve(), out.expanduser().resolve(), track, detect_shots(track), info,
              asker=asker, workers=args.workers, detail=not args.no_detail)
    if res["status"] == "waiting":
        res["next"] = U("images의 그림을 보고 tasks의 질문에 대한 답을 waiting에 있는 파일에 작성한 뒤(파일끼리는 독립적이라 병렬 가능) 같은 명령을 다시 실행하세요",
                        "look at the images, answer the questions in tasks into the waiting files (independent: can run in parallel), then run the same command again")
    else:
        res["next"] = U("rea-video decompose를 실행하세요(같은 -o). 이번 컷 지점으로 샷을 나누고 키프레임과 리듬을 보고서에 기록합니다",
                        "run rea-video decompose (same -o): shots follow these cuts, key frames and rhythm go into the report")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


def cmd_moments(args) -> int:
    """Special moments, coarse to fine: the stretches from the words and an overview, then the key frames of each."""
    import shutil

    from . import moments as mo
    from .memory import pref
    from .pipeline import finalize

    out = Path(args.out_dir)
    b = read_json(out / "breakdown.json")
    set_lang(b.get("lang", "zh"))
    if args.redo and (out / "moments").is_dir():
        shutil.rmtree(out / "moments")
        b.get("moments", {}).pop("items", None)
        if "moments" in b:
            b["moments"]["status"] = "pending"
    m = b.setdefault("moments", {})
    track = None
    if ("hints" not in m or "measured" not in m) and Path(b["source"]["path"]).is_file():
        from .media import video_info
        from .shots import build_track

        track = build_track(b["source"]["path"], video_info(b["source"]["path"]))
    if "hints" not in m:
        voc = out / "stems" / "vocals.wav"
        m.update(genre=mo.genre(b), status="pending",
                 hints=mo.hints((b.get("speech") or {}).get("lines") or [], voc if voc.is_file() else None, track, b["source"]["duration"]))
    if "measured" not in m and track is not None:  # a breakdown from before the frame measurements
        fps = float(b["source"].get("fps") or track.fps or 30.0)
        skips = [(int(round(s["transition"]["start"] * fps)), int(round(s["transition"]["end"] * fps)))
                 for s in (b.get("shots") or [])[1:] if s.get("transition")]
        m["measured"] = mo.measured(track, [s["start_frame"] for s in (b.get("shots") or [])[1:]], skip=skips)
    asker = None
    if args.vlm or (pref("vlm") == "on" and not args.no_vlm):
        _check_vlm_config()
        from .vlm import prompt_lang_note

        asker = mo.vlm_asker(_vlm_client(out), prompt_lang_note())
    res = mo.run(b, out, asker=asker)
    if res["status"] == "waiting":
        res["next"] = T("images의 그림을 보고 tasks의 설명대로 답을 waiting에 있는 파일에 작성한 뒤(filled를 true로 변경) 같은 명령을 다시 실행하세요",
                        "look at the images, answer as the task says into the waiting file (set filled to true), then run the same command again")
        write_json(out / "breakdown.json", b, compact=True)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0
    finalize(b, out)
    from .moments import summary_line

    print(summary_line(b) or T("특별한 순간을 찾지 못했습니다", "No special moments found"))
    for it in b["moments"].get("items") or []:
        f = it.get("files") or {}
        print(f"  {it['id']}: " + " ".join(f[k] for k in ("strip", "slow", "reveal", "clip") if f.get(k)))
    print(T("보고서의 「특별한 순간」 절과 video/moments.md를 갱신했습니다", "The report's “Special moments” section and video/moments.md are updated"))
    return 0


def cmd_review(args) -> int:
    """Write review_tasks.json + review_answers.json so a multimodal agent can act as the VLM."""
    from .review import build_tasks

    out = Path(args.out_dir)
    b = read_json(out / "breakdown.json")
    set_lang(b.get("lang", "zh"))
    tasks, answers = build_tasks(b, str(out))
    from .util import dumps_rows

    (out / "review_tasks.json").write_text(dumps_rows(tasks), encoding="utf-8")
    ans_path = out / "review_answers.json"
    if args.force or not ans_path.is_file():
        ans_path.write_text(dumps_rows(answers), encoding="utf-8")
    high = [s for s in tasks["shots"] if s["priority"] == "high"]
    print(U(f"{len(tasks['shots'])}개 샷이 그림 검토 대기 중이며, 그중{len(high)}개는 우선 대상:", f"{len(tasks['shots'])} shots to review by eye, {len(high)} first: ") + ", ".join(f"{s['id']}({'; '.join(s['why'])})" for s in high))
    print(U("설명과 이미지 경로:", "Instructions and image paths: ") + str(out / 'review_tasks.json'))
    print(U("답을 작성할 곳:", "Write answers to: ") + str(ans_path))
    print(U(f"그다음 실행: rea-video apply-review{out} --by <이름>", f"Then run: rea-video apply-review {out} --by <your name>"))
    return 0


def cmd_apply_review(args) -> int:
    from .pipeline import finalize
    from .review import apply_answers

    out = Path(args.out_dir)
    b = read_json(out / "breakdown.json")
    if args.lang:
        b["lang"] = args.lang
    set_lang(b.get("lang", "zh"))
    answers = read_json(Path(args.answers) if args.answers else out / "review_answers.json")
    from .memory import pref

    log = apply_answers(b, answers, by=args.by or pref("reviewer"))
    b = finalize(b, out)
    for p in log["problems"]:
        print(U(f"건너뜀{p}", f"skipped {p}"))
    if log.get("unanswered"):
        print(U(f"답이 없어 건너뜀{len(log['unanswered'])}개 샷", f"skipped {len(log['unanswered'])} unanswered shots"))
    changed = [(r["id"], log["before"][r["id"]], r["base"]["label"]) for r in b["shots"]
               if r["id"] in log["before"] and log["before"][r["id"]] != r["base"]["label"]]
    print(U(f"반영함{len(log['applied'])}/{len(b['shots'])}개 샷; 판정 변경{len(changed)}개", f"merged {len(log['applied'])}/{len(b['shots'])} shots, {len(changed)} changed") +
          (U("：", ": ") + ", ".join(f"{i} {a}→{c}" for i, a, c in changed) if changed else ""))
    print(U("결론:", "Verdict: ") + b['summary']['verdict'])
    print(f"VLM: {b['summary']['vlm']}")
    if log.get("packaging"):
        print(U("패키징 검토를 반영함:", "Merged packaging review: ") + ", ".join(f"{k} {n}" for k, n in log["packaging"].items()))
    if not log["applied"] and not log.get("packaging") and not log["problems"]:
        print(U("답안 파일에 반영할 수 있는 샷이 없습니다(먼저 review_tasks.json에 따라 review_answers.json을 작성하세요)", "no shots to merge in the answers file (fill review_answers.json following review_tasks.json first)"))
    return 0 if log["applied"] or log.get("packaging") else 1


def cmd_stems(args) -> int:
    from .stems import extract_stems

    out = Path(args.out) if args.out else Path("out") / Path(args.video).stem
    print(json.dumps(extract_stems(args.video, out), ensure_ascii=False, indent=2))
    return 0


def cmd_probe(args) -> int:
    from .media import require_tools, video_info
    from .probe import provenance

    require_tools(("ffprobe",))
    info = video_info(args.video)
    p = provenance(info)
    p.pop("tags", None) if not args.tags else None
    print(json.dumps({"width": info.width, "height": info.height, "fps": info.fps, "duration": info.duration,
                      "vcodec": info.vcodec, "aspect_ratio": info.aspect_ratio, "provenance": p}, ensure_ascii=False, indent=2))
    return 0


def cmd_eval(args) -> int:
    from .evaluate import evaluate

    _ocr_lang(args)

    if args.vlm:
        _check_vlm_config()
    res = evaluate(Path(args.labels), Path(args.out), use_vlm=args.vlm, ocr=not args.no_ocr, reuse=not args.fresh,
                   only=set(args.only.split(",")) if args.only else None, stems=args.stems)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    gone = res["summary"].get("missing")
    if gone:
        print("rea-video: " + U("샘플 {m}개 중 {n}개만 평가했습니다. 나머지는 파일을 찾을 수 없습니다: {ids}", "scored {n} of {m} videos, files missing for: {ids}",
                                  n=res["summary"]["videos"], m=res["summary"]["videos_listed"], ids=", ".join(gone)), file=sys.stderr)
    return 0


def cmd_videomd(args) -> int:
    from .videomd import write

    root = Path(args.out_dir)
    if args.check:
        from .videomd import check

        errs = check(root)
        print("\n".join(errs) if errs else T("VIDEO.md 규격에 맞습니다", "conforms to the VIDEO.md spec"))
        return 1 if errs else 0
    b = read_json(root / "breakdown.json")
    set_lang(b.get("lang", "zh"))
    print(write(b, root))
    return 0


def cmd_clean_paths(args) -> int:
    from .clean_paths import clean_paths

    rows = clean_paths(Path(args.dir), apply=args.apply)
    changed = [r for r in rows if r["cleaned"]]
    kept = [r for r in rows if r["kept"]]
    for r in changed:
        print(f"{'cleaned' if args.apply else 'would clean'} {r['package']}: {', '.join(r['cleaned'])}")
    for r in kept:
        print(f"still has local paths {r['package']}: {', '.join(r['kept'])}")
    for r in rows:
        if r["error"]:
            print(f"failed {r['package']}: {r['error']}", file=sys.stderr)
    print(T("패키지 {n}개, {v} {c}개, 그중 {k}개에는 실행 시 필요한 로컬 경로가 남아 있습니다(공유 전에 해당 파일은 빼세요)",
            "{n} packages, {c} {v}, {k} still hold local paths a later step needs (leave those files out when sharing)",
            n=len(rows), c=len(changed), v=T("정리 완료", "cleaned") if args.apply else T("정리 대기(--apply를 붙여 실행)", "to clean (add --apply)"), k=len(kept)))
    return 1 if any(r["error"] for r in rows) else 0


def cmd_pdf(args) -> int:
    from .pdf import write_pdf

    try:
        print(write_pdf(Path(args.out_dir)))
    except RuntimeError as e:
        print(f"rea-video: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_capsule(args) -> int:
    from .integrations.capsule_cinema import export_capsule_analysis

    b = read_json(Path(args.breakdown))
    out = export_capsule_analysis(b, Path(args.out) if args.out else Path(args.breakdown).with_name("capsule_analysis.json"))
    print(out)
    return 0


def _capsule_root(args, check: bool = True) -> Path:
    from .memory import capsule_root

    root = capsule_root(args.capsule_root)
    if check and not root.is_dir():
        raise SystemExit(U(f"capsule-cinema 저장소를 찾을 수 없습니다:{root}. --capsule-root로 지정하거나 rea-video prefs capsule_root <경로>로 기본값을 설정하세요",
                           f"capsule-cinema repo not found: {root}. Pass --capsule-root, or set it once with: rea-video prefs capsule_root <path>"))
    return root


def cmd_remake_plan(args) -> int:
    from .integrations.capsule_cinema import build_remake_jobs

    bdir = Path(args.breakdown).parent
    root = _capsule_root(args)
    try:  # the jobs are the remake plan's units as they stand: change the model or the swaps with `rea-video plan`
        jobs = build_remake_jobs(read_json(Path(args.breakdown)), bdir, capsule_root=root)
    except ValueError as exc:
        print(f"rea-video: {exc}", file=sys.stderr)
        return 2
    print(jobs)
    return 0


def _capsule_python(explicit: str | None, capsule_root: Path) -> str:
    """capsule-cinema 인터프리터: --python > $CAPSULE_CINEMA_PYTHON > <capsule-root>/.venv/bin/python > 현재 인터프리터."""
    if explicit or os.getenv("CAPSULE_CINEMA_PYTHON"):
        return explicit or os.environ["CAPSULE_CINEMA_PYTHON"]
    venv = capsule_root.expanduser() / ".venv/bin/python"
    return str(venv) if venv.is_file() else sys.executable


def _run_integration(script: str, python: str, argv: list[str]) -> int:
    import subprocess

    path = Path(__file__).resolve().parent / "integrations" / script
    return subprocess.call([python, str(path), *argv])


def _capsule_command(args, argv: list[str]) -> int:
    """Generation, assembly and checks belong to Capsule Cinema: run its command in its own environment."""
    import subprocess

    from .memory import capsule_root

    # capsule-root는 명령줄과 사용자 설정만 인정(jobs.json은 남이 준 것일 수 있어, 어떤 인터프리터를 실행하고 어디의 코드를 import할지 맡기면 안 됨)
    root = capsule_root(getattr(args, "capsule_root", None))
    script = root / "scripts" / "remake_reference.py"
    if not script.is_file():
        raise SystemExit(U("생성·이어붙이기·검수는 Capsule Cinema가 담당하지만 찾지 못했습니다: {r}. https://github.com/JuneYaooo/capsule-cinema 를 설치한 뒤"
                           "--capsule-root로 지정하거나 rea-video prefs capsule_root <경로>를 실행하세요",
                           "Capsule Cinema does the generation, assembly and checks, but it was not found at {r}. Install "
                           "https://github.com/JuneYaooo/capsule-cinema , then pass --capsule-root or run: rea-video prefs capsule_root <path>", r=root))
    return subprocess.call([_capsule_python(getattr(args, "python", None), root), str(script), *argv], cwd=root)


def cmd_remake_run(args) -> int:
    jobs = Path(args.jobs).expanduser().resolve()
    try:
        eng = str((json.loads(jobs.read_text(encoding="utf-8")) or {}).get("engine") or "")
    except (OSError, ValueError):
        eng = ""
    if eng in ("gemini-omni-flash", "veo-3.1"):
        root = _capsule_root(args)
        argv = ["--jobs", str(jobs), "--capsule-root", str(root)]
        argv += (["--only", args.only] if args.only else []) + (["--dry-run"] if args.dry_run else [])
        return _run_integration("run_remake.py", _capsule_python(args.python, root), argv)
    return _capsule_command(args, ["run", str(jobs)] + (["--only", args.only] if args.only else []) + (["--dry-run"] if args.dry_run else []))


def cmd_capsule_draft(args) -> int:
    root = _capsule_root(args)
    argv = ["--breakdown", str(Path(args.breakdown).expanduser().resolve()), "--capsule-root", str(root)]
    argv += ["--capsule-name", args.capsule_name] if args.capsule_name else []
    argv += ["--capsule-display-name", args.capsule_display_name] if args.capsule_display_name else []
    argv += ["--write-capsule"] if args.write_capsule else []
    argv += ["--overwrite-capsule"] if args.overwrite_capsule else []
    argv += ["--keep-source-text"] if args.keep_source_text else []
    return _run_integration("to_capsule.py", _capsule_python(args.python, root), argv)


def cmd_assemble(args) -> int:
    bpath = Path(args.breakdown).expanduser().resolve()
    pkg = bpath.parent
    rpath = Path(args.results).expanduser().resolve()
    retime = getattr(args, "retime", "smooth") or "smooth"
    if retime == "smooth":
        from .memory import capsule_root
        from .remake import assemble as local_assemble

        out_dir = Path(args.out).expanduser().resolve() if args.out else rpath.parent
        mine = out_dir / "mine.json"
        extra = read_json(mine).get("results", {}) if mine.is_file() else {}
        code_v = pkg / "code" / "remake.mp4"
        log_txt = local_assemble(bpath, rpath, out_dir=out_dir, overlays=bool(args.overlays),
                                 code_video=code_v if code_v.is_file() else None, extra=extra, retime="smooth")
        print(log_txt)
        log = json.loads(log_txt)
        root = capsule_root(getattr(args, "capsule_root", None))
        if (root / "scripts" / "remake_reference.py").is_file() and Path(log["remake"]).is_file():
            return _capsule_command(args, ["compare", str(pkg), str(log["remake"]), "--remake-video", str(log["remake"]),
                                           "-o", str(Path(log["remake"]).parent / "qa")])
        return 0
    argv = ["assemble", str(pkg), "--results", str(rpath)]
    argv += ["-o", str(Path(args.out).expanduser().resolve())] if args.out else []
    return _capsule_command(args, argv + ([] if args.overlays else ["--no-overlays"]))


def cmd_tiles(args) -> int:
    """Time-labelled frame grid for close inspection of a passage."""
    import cv2
    import numpy as np

    from .media import extract_frame, video_info
    from .visual import shot_sheet

    # bad numbers used to die deep inside numpy / PIL with a traceback, or silently print an empty result
    if args.every <= 0:
        raise SystemExit(U("rea-video: --every는 0보다 커야 합니다(프레임 추출 간격, 초)", "rea-video: --every must be greater than 0 (seconds between frames)"))
    if Path(args.video).is_dir() and (Path(args.video) / "breakdown.json").is_file():
        pkg_dir = Path(args.video)
        sp = Path(read_json(pkg_dir / "breakdown.json")["source"]["path"])
        args.video = str(pkg_dir / sp if not sp.is_absolute() and (pkg_dir / sp).is_file() else sp)  # a package: its source video
    if args.start < 0:
        raise SystemExit(U("rea-video: --start는 0보다 작을 수 없습니다", "rea-video: --start cannot be negative"))
    if args.cols < 1:
        raise SystemExit(U("rea-video: --cols는 1 이상이어야 합니다", "rea-video: --cols must be at least 1"))
    if args.max < 1:
        raise SystemExit(U("rea-video: --max는 1 이상이어야 합니다", "rea-video: --max must be at least 1"))
    if args.cell < 1:
        raise SystemExit(U("rea-video: --cell은 1 이상이어야 합니다", "rea-video: --cell must be at least 1"))
    info = video_info(args.video)
    end = args.end if args.end is not None else info.duration
    if args.start >= end:
        raise SystemExit(U(f"rea-video: --end는 --start보다 커야 합니다(영상 길이{info.duration:.2f}초)", f"rea-video: --end must be after --start (video is {info.duration:.2f} s)"))
    times = list(np.arange(args.start, end, args.every))[: args.max]
    import tempfile

    focus_box = None
    if getattr(args, "focus", None):
        try:
            vals = [float(v) for v in str(args.focus).replace("，", ",").split(",")]
        except ValueError:
            vals = []
        if len(vals) != 4 or not (0.0 <= vals[0] < vals[2] <= 1.0 and 0.0 <= vals[1] < vals[3] <= 1.0):
            raise SystemExit(U("rea-video: --focus는 0–1 범위의 x0,y0,x1,y1이어야 합니다(x0<x1, y0<y1)",
                               "rea-video: --focus must be x0,y0,x1,y1 in 0..1 with x0<x1 and y0<y1"))
        focus_box = vals
    frames, kept_times = [], []
    with tempfile.TemporaryDirectory() as tmpd:
        for i, t in enumerate(times):
            if focus_box:  # a region of the frame, enlarged to the cell width (x0,y0,x1,y1 in 0-1)
                x0, y0, x1, y1 = focus_box
                p = extract_frame(args.video, float(t), Path(tmpd) / f"tile_{i:03d}.jpg")
                img = read_image(p)
                if img is not None:
                    h, w = img.shape[:2]
                    img = img[int(y0 * h):max(int(y0 * h) + 2, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 2, int(x1 * w))]
                    img = cv2.resize(img, (args.cell, max(2, int(args.cell * img.shape[0] / max(1, img.shape[1])))), interpolation=cv2.INTER_CUBIC)
            else:
                p = extract_frame(args.video, float(t), Path(tmpd) / f"tile_{i:03d}.jpg", width=args.cell)
                img = read_image(p)
            if img is not None:
                if getattr(args, "grid", False):  # tenths of the whole frame, for placing a point (x, y in 0-1, top left 0,0)
                    h, w = img.shape[:2]
                    for k in range(1, 10):
                        x, y = int(w * k / 10), int(h * k / 10)
                        cv2.line(img, (x, 0), (x, h), (0, 255, 255), 1)
                        cv2.line(img, (0, y), (w, y), (0, 255, 255), 1)
                        cv2.putText(img, f".{k}", (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
                        cv2.putText(img, f".{k}", (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
                frames.append(img)
                kept_times.append(float(t))
    rows = [frames[i:i + args.cols] for i in range(0, len(frames), args.cols)]
    paths = []
    for r, row in enumerate(rows):
        out = Path(args.out) if len(rows) == 1 else Path(args.out).with_name(f"{Path(args.out).stem}_{r + 1}{Path(args.out).suffix}")
        shot_sheet(row, kept_times[r * args.cols:(r + 1) * args.cols], out, n=len(row), cell_w=args.cell)
        paths.append(str(out))
    print(json.dumps({"tiles": paths, "times": [round(float(t), 3) for t in kept_times]}, ensure_ascii=False))
    return 0


def cmd_frames(args) -> int:
    from .layers import scene_frames

    if args.every <= 0:
        raise SystemExit(U("rea-video: --every는 0보다 커야 합니다", "rea-video: --every must be greater than 0"))
    out = Path(args.out_dir)
    if not (out / "breakdown.json").is_file():
        raise SystemExit(U(f"rea-video: {out} 아래에 breakdown.json이 없습니다. 먼저 decompose를 실행하세요", f"rea-video: no breakdown.json in {out}, run decompose first"))
    res = scene_frames(out, every=args.every, n_points=args.points, all_shots=args.all)
    if not res["scenes"]:
        print(T("코드 렌더링 샷이 없습니다(--all을 붙이면 모든 샷에서 프레임을 추출)", "no code-rendered shots (add --all to cover every shot)"))
        return 0
    print(json.dumps({"scenes": len(res["scenes"]), "file": str(out / "frames" / "scenes.json"),
                      "cuts": [s["start"] for s in res["scenes"]]}, ensure_ascii=False))
    return 0


def cmd_compare(args) -> int:
    for p in (args.ref, args.remake):
        if not Path(p).is_file():
            raise SystemExit(U(f"rea-video: 찾을 수 없습니다:{p}", f"rea-video: not found: {p}"))
    from .layers import compare

    if args.every <= 0:
        raise SystemExit(U("rea-video: --every는 0보다 커야 합니다", "rea-video: --every must be greater than 0"))
    res = compare(args.ref, args.remake, every=args.every, out=Path(args.out) if args.out else None,
                  scenes=Path(args.scenes) if args.scenes else None, worst=args.worst)
    brief = {k: res[k] for k in ("score", "place", "shape", "offset", "advice", "worst") if k in res}
    if res.get("scenes"):
        brief["lowest_scenes"] = res["scenes"][:5]
    if res.get("sheet"):
        brief["sheet"] = res["sheet"]
    print(json.dumps(brief, ensure_ascii=False, indent=1))
    return 0


def cmd_remake(args) -> int:
    """The plan is rea-video's; Capsule Cinema takes it from there (stills, clips in, assembly, status, check)."""
    out = Path(args.out_dir).expanduser().resolve()
    if not (out / "breakdown.json").is_file():
        raise SystemExit(U(f"rea-video: {out} 아래에 breakdown.json이 없습니다. 먼저 decompose를 실행하세요", f"rea-video: no breakdown.json in {out}, run decompose first"))
    if args.code:
        from .code_remake import code_remake

        b = read_json(out / "breakdown.json")
        if any(sh["base"]["label"] == "code_render" for sh in b["shots"]) and not (out / "code" / "remake.mp4").is_file():
            try:
                code_remake(out)
            except (ValueError, OSError, RuntimeError) as exc:
                print(f"rea-video: code-remake: {exc}", file=sys.stderr)
    args.breakdown = str(out / "breakdown.json")
    args.capsule_root = getattr(args, "capsule_root", None)
    root = _capsule_root(args)
    args.capsule_root = str(root)
    rc = cmd_remake_plan(args)
    if rc:
        return rc
    return _capsule_command(args, ["assemble", str(out)] + (["--no-overlays"] if args.no_overlays else []))


def cmd_code_remake(args) -> int:
    from .code_remake import code_remake

    out = Path(args.out_dir)
    if not (out / "breakdown.json").is_file():
        raise SystemExit(U(f"rea-video: {out} 아래에 breakdown.json이 없습니다. 먼저 decompose를 실행하세요", f"rea-video: no breakdown.json in {out}, run decompose first"))
    try:
        res = code_remake(out, reset=args.reset, render=not args.no_render, score=not args.no_compare)
    except ValueError as e:
        raise SystemExit(f"rea-video: {e}")
    res.pop("matched", None)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


def cmd_drive(args) -> int:
    from .drive import drive, join

    out = Path(args.out_dir)
    if not (out / "breakdown.json").is_file():
        raise SystemExit(U(f"rea-video: {out} 아래에 breakdown.json이 없습니다. 먼저 decompose를 실행하세요", f"rea-video: no breakdown.json in {out}, run decompose first"))
    try:
        if args.join is not None:
            res = join(out, Path(args.join) if args.join else None)
        else:
            shots = None
            if args.shots:
                shots = []
                for part in args.shots.split(","):
                    a, _, z = part.strip().partition("-")
                    shots += list(range(int(a), int(z or a) + 1))
            res = drive(out, shots=shots, depth=args.depth, clean=not args.no_clean, prefer=args.prefer, max_s=args.max)
            res = {k: v for k, v in res.items() if k != "segments"} | {"segments": [
                {k: s[k] for k in ("id", "start", "end", "duration", "cut_in", "cuts_inside")} for s in res["segments"]],
                "readme": str(out / "drive" / "README.md")}
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"rea-video: {e}")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


def cmd_summary(args) -> int:
    """Compact, agent-friendly view of a breakdown (instead of reading the whole JSON)."""
    from .i18n import T, join

    b = read_json(Path(args.breakdown))
    set_lang(b.get("lang", "zh"))
    s = b["summary"]
    lines = [f"{b['source']['filename']} | {b['source']['duration']}s {b['source']['width']}x{b['source']['height']} {b['source']['fps']}fps",
             f"{T('결론', 'Verdict')}: {s['verdict']}", f"{T('신뢰도', 'Confidence')}: {s['confidence']}", f"VLM: {s.get('vlm') or vlm_note(b['analysis']['vlm'])}", ""]
    from . import narrative

    steps = narrative.beats(b)
    if steps:
        lines[-1:-1] = [T("서사 흐름", "Narrative") + ": " + " → ".join(
            f"#{s['shots'][0]}" + (f"-{s['shots'][-1]}" if len(s['shots']) > 1 else "") + f" {s['role_zh'] or (s['points'] or ['?'])[0][:16]}" for s in steps)]
    vc = b.get("video_context") or {}
    if vc.get("transcoded"):
        lines.append(T("플랫폼 재인코딩: {p}(노이즈 계열 증거 무효; 원본 30fps 중복 프레임 없음: {n})", "Platform transcode: {p} (noise evidence unusable; native 30fps without duplicate frames: {n})",
                       p=join(vc.get("platform", [])), n=vc.get("native30")))
    prov = b.get("provenance", {})
    if prov.get("aigc") or prov.get("hints"):
        lines.append(f"{T('메타데이터', 'Metadata')}: aigc={prov.get('aigc')} hints={prov.get('hints')}")
    from .aspects import shot_text
    from .memory import hint_for, patterns

    pats = patterns()
    low_n = sum(r["base"]["confidence"] < 0.6 for r in b["shots"])
    mark_low = low_n <= len(b["shots"]) / 2  # when most shots are low, one line says so instead of a tag on every row
    if not mark_low:
        sure = [str(r["index"]) for r in b["shots"] if r["base"]["confidence"] >= 0.6]
        lines.append(T("낮은 신뢰도: {m}개 샷 중 {n}개가 신뢰도 <0.6, 모두 검토 필요", "Low confidence: {n}/{m} shots below 0.6, review them all", n=low_n, m=len(b["shots"]))
                     + (T("(#{s}만 사용 안 함)", " (all but #{s})", s=",".join(sure)) if sure else ""))
    notes: list[str] = []  # the same "확인 필요" sentence repeats across shots: number it, print each once below the table

    def note_ref(text: str) -> str:
        if text not in notes:
            notes.append(text)
        return T("확인 필요{i}", "open question {i}", i="①②③④⑤⑥⑦⑧⑨⑩"[notes.index(text)] if notes.index(text) < 10 else f"({notes.index(text) + 1})")

    for r in b["shots"]:
        base = r["base"]
        alt = next((kv for kv in sorted(base["probs"].items(), key=lambda kv: -kv[1]) if kv[0] != base["label"]), ("-", 0.0))
        det = r["deterministic"]["probs"]
        past = None if base["decided_by"] == "user" or r.get("review") else hint_for(max(det, key=det.get), pats)  # looked at: settled
        mat = (r.get("material") or {}).get("origin_zh", "")
        second = T("(사용자 정정)", "(user correction)") if base["decided_by"] == "user" else T("(차선 {l} {p:.2f})", "(runner-up {l} {p:.2f})", l=alt[0], p=alt[1])
        lines.append(f"#{r['index']:>2} {r['start']:7.2f}-{r['end']:7.2f} {base['label']:<14} {base['confidence']:.2f} {second} "
                     f"| {T('소재', 'material')}:{mat} | {T('오버레이', 'overlays')}:{','.join(sorted({l['kind'] for l in r.get('layers', [])})) or '-'} | {r['features'].get('camera')}"
                     + (T("  ← 신뢰도 낮음, 검토 필요", "  ← low confidence, review it") if mark_low and base["confidence"] < 0.6 else "")
                     + (f"  ← {note_ref(base['uncertain'])}" if base.get("uncertain") else "")
                     + (T("  ← 이견 있음: {d}", "  ← disputed: {d}", d=base["disputed"]) if base.get("disputed") else "")
                     + (T("  ← 사용자가 소재 출처를 정정함", "  ← material origin corrected by the user") if (r.get("material") or {}).get("user_corrected") else "")
                     + (f"  ← {past}" if past else "")
                     + (f" | {shot_text(r, brief=True)}" if r["base"]["label"] in ("live_action", "avatar") and shot_text(r, brief=True) else "")
                     + (T(" | 모션 {n}개, 요소 캡처 {f}", " | {n} motion events, element crops {f}", n=len(r["motion"].get("events", [])),
                          f=r["motion"]["elements_sheet"]) if r["base"]["label"] in ("code_render", "screen_capture")
                        and (r.get("motion") or {}).get("elements_sheet") else ""))
    if notes:
        lines += [f"{note_ref(n)}: {n}" for n in notes]
    if s.get("aspects"):
        lines += [""] + s["aspects"]
    from .entities import cast

    c = cast(b)
    if c["characters"] or c["scenes"]:
        lines.append("")
        for ch in c["characters"]:
            lines.append(f"{T('배역', 'Character')} {ch['id']} {ch['name']} | {ch['look']} | {T('샷', 'shots')} {','.join(str(i) for i in ch['shots']) or '-'}")
        for sc in c["scenes"]:
            lines.append(f"{T('장면', 'Scene')} {sc['id']} {sc['where']} {sc['when']} | {sc['look']} | {T('샷', 'shots')} {','.join(str(i) for i in sc['shots']) or '-'}")
    a = b.get("audio", {})
    if a.get("has_audio"):
        mu = a.get("music", {})
        lines += ["", f"{T('사람 목소리', 'Voice')}: {a.get('voice', {}).get('present')} ({a.get('voice', {}).get('ratio')}) | {T('음악', 'Music')}: {mu.get('present')} "
                      f"{(T('뚜렷한 비트 없음', 'no beat') if mu.get('no_beat') else (str(mu['tempo_bpm']) + 'BPM' if mu.get('tempo_bpm') is not None else ''))} {(mu.get('key') or {}).get('tonic', '')}{(mu.get('key') or {}).get('mode', '')} | "
                      f"{T('효과음', 'SFX')}: {_sfx_count(b)} | {T('비트 맞춤', 'beat-synced')}: {a.get('beat_synced_edit')}"]
        if (b.get("sound_sources") or {}).get("summary_zh"):
            lines.append(f"{T('소리 출처', 'Sound sources')}: " + b["sound_sources"]["summary_zh"])
        if (b.get("stems") or {}).get("ok"):
            lines.append(T("오디오 트랙: stems/original.wav(원음) stems/vocals.wav(보컬) stems/music.wav(배경음악)",
                           "Stems: stems/original.wav (original) stems/vocals.wav (voice) stems/music.wav (music)"))
    pk = b.get("packaging")
    if pk:
        tag = T("패키징", "Packaging")
        lines += [""] + [f"{tag}: {x}" for x in (pk.get("summary_zh") or [T("후편집으로 얹은 글자나 스티커를 찾지 못했습니다", "no overlaid text or stickers detected")])]
        low = [st for st in pk.get("stickers", []) if not st.get("in_picture") and st.get("confidence") in ("low", "vlm")]
        if low:
            lines.append(f"{tag}: " + T("그림으로 확인이 필요한 스티커", "stickers to confirm by eye ") + join(f"{st['id']} {st['t0']:.1f}-{st['t1']:.1f}s" for st in low)
                         + T("(캡처는 packaging/)", " (crops under packaging/)"))
        if pk.get("files"):
            lines.append(f"{T('패키징 파일', 'Packaging files')}: " + " ".join(pk["files"].values()))
    from .moments import summary_line

    ml = summary_line(b)
    if ml:
        lines += ["", ml, T("(키프레임과 클립은 moments/, 설명은 video/moments.md)", "(key frames and clips under moments/, see video/moments.md)")]
    elif (b.get("moments") or {}).get("status") == "pending" and b["moments"].get("genre") in ("magic", "drama"):
        lines += ["", T("특별한 순간: 아직 찾지 않음(`rea-video moments <디렉터리>`)", "Special moments: not looked for yet (`rea-video moments <dir>`)")
                  + (T("; 마술 영상이므로 찾기를 권장", "; a magic video: worth doing") if b["moments"].get("genre") == "magic" else "")]
    print("\n".join(lines))
    return 0


def _sfx_count(b: dict) -> str:
    sfx = (b.get("audio_plan") or {}).get("sfx_merged", [])
    maybe = sum(1 for e in sfx if e.get("confidence") == "low")
    sure = len(sfx) - maybe
    return f"{sure}" + (T(" + 가능성 {m}(확인 필요)", " + {m} possible (unconfirmed)", m=maybe) if maybe else "")


def cmd_correct(args) -> int:
    """The user says a shot is wrong: fix this breakdown and remember the correction."""
    from .memory import correct
    from .pipeline import finalize

    out = Path(args.out_dir)
    b = read_json(out / "breakdown.json")
    set_lang(b.get("lang", "zh"))
    real = None if args.real is None else args.real == "yes"
    try:
        logged = correct(b, label=args.label, real=real, shots=args.shots, start=args.start, end=args.end, note=args.note or "")
    except ValueError as e:
        print(U(f"오류:{e}", f"error: {e}"), file=sys.stderr)
        return 2
    b = finalize(b, out)
    changed = [f"{c['shot']} {c['before']}→{c['label']}" for c in logged if c.get("label") and c["before"] != c["label"]]
    print(U(f"정정 완료{len(logged)}개 샷", f"corrected {len(logged)} shots") + ((U("：", ": ") + ", ".join(changed)) if changed else "") + U(", 메모리에도 기록함", " and saved to memory"))
    print(U("결론:", "Verdict: ") + b['summary']['verdict'])
    return 0


def cmd_plan(args) -> int:
    """The remake part of the report, from the remake intent (remake/intent.yaml: model, generate all or only the AI
    shots, what is swapped for what). The breakdown itself is not touched."""
    from .generation import load_intent, save_intent
    from .integrations.capsule_cinema import ref_clips
    from .pipeline import finalize
    from .plan import CAP, Planner, user_capabilities
    from .production import _norm

    out = Path(args.out_dir)
    intent = load_intent(out)
    if args.model:
        intent["model"] = args.model
    if getattr(args, "mode", None):
        intent["mode"] = args.mode
        intent["generate"] = "all" if args.mode == "ai" else ("none" if args.mode == "shoot" else "ai")
    elif args.generate:
        intent["generate"] = args.generate
        intent["mode"] = "ai" if args.generate == "all" else "match"
    if getattr(args, "strategy", None):
        if args.strategy == "auto":
            intent.pop("strategy", None)
        else:
            intent["strategy"] = args.strategy
    if getattr(args, "video_ref", None):
        if args.video_ref == "auto":
            intent.pop("video_ref", None)
        else:
            intent["video_ref"] = args.video_ref
    if getattr(args, "image_ref", None):
        if args.image_ref == "auto":
            intent.pop("image_ref", None)
        else:
            intent["image_ref"] = args.image_ref
    if getattr(args, "max_images", None) is not None:
        if args.max_images <= 0:
            intent.pop("max_images", None)
        else:
            intent["max_images"] = int(args.max_images)
    if getattr(args, "max_ref_video_s", None) is not None:
        if args.max_ref_video_s <= 0:
            intent.pop("max_ref_video_s", None)
        else:
            intent["max_ref_video_s"] = float(args.max_ref_video_s)
    if not intent.get("model"):
        from .generation import DEFAULT_MODEL
        from .memory import pref

        intent["model"] = pref("engine") or DEFAULT_MODEL
    pl = Planner()
    live = {k: x for k, x in pl.models.items() if x.get("status") not in ("shutdown", "deprecated")}
    m = next((x for x in live.values() if _norm(x["id"]) == _norm(intent["model"]) or _norm(x.get("name", "")) == _norm(intent["model"])), None)
    if m and not (m.get("category") == "video" and {"video.t2v", "video.i2v_first_frame"} & set(m.get("primitives", []))):
        print(U(f"rea-video: {m['id']} 은(는) 영상 생성 모델이 아닙니다(텍스트→영상 또는 첫 프레임 영상 생성을 지원해야 함). 선택 가능한 영상 생성 모델: rea-video models",
                f"rea-video: {m['id']} is not a video generation model (needs text-to-video or first-frame image-to-video). Available models: rea-video models"), file=sys.stderr)
        return 2
    if not m:
        target = user_capabilities() / 'models' / (re.sub(r'[^a-z0-9.-]+', '-', intent['model'].lower()) + '.yaml')
        print(U(f"rea-video: 능력 지도에 없는 모델입니다:{intent['model']}. 먼저 이 모델의 공식 문서를 조사하고(1회 길이, 참고 영상 / 참고 이미지 입력 가능 여부와 개수,"
                f"한 번에 멀티 샷 생성 가능 여부, 첫/끝 프레임, 네이티브 오디오, 프롬프트 작성법),{CAP / 'models' / 'video.yaml'} 형식에 맞춰{target}에 작성한 뒤다시 실행하세요."
                "이미 있는 모델: rea-video models",
                f"rea-video: {intent['model']} is not in the capability map. Check its official docs (clip length, reference videos / images and how many, "
                f"multi-shot, first and last frame, native audio, prompt style), add it to {target} in the format of {CAP / 'models' / 'video.yaml'}, "
                "and run again. Known models: rea-video models"), file=sys.stderr)
        return 2
    intent["model"] = m["id"]
    save_intent(out, intent)
    b = read_json(out / "breakdown.json")
    set_lang(b.get("lang", "zh"))
    b = finalize(b, out, engine=m["id"])
    plan = b.get("production_plan") or {}
    if getattr(args, "rewrite_prompts", False) and plan.get("units"):
        from .generation import rewrite_prompts

        _check_vlm_config()
        rewritten = rewrite_prompts(plan, out, client=_vlm_client(out))
        b = finalize(b, out, engine=m["id"])
        plan = b.get("production_plan") or {}
        print(T("{m} 작성법에 맞춰 프롬프트 {n}개를 자동으로 다시 작성했습니다 → {f}", "Rewrote {n} unit prompt(s) for {m} → {f}",
                m=m["id"], n=len(rewritten), f=out / "remake" / "prompts.json"))
    from .integrations.capsule_cinema import image_ref_frames

    n = sum(len(ref_clips(b, out, u)) for u in plan.get("units") or []) + len(image_ref_frames(b, out, plan))
    v = m.get("verified") or {}
    print(T("{m} 기준으로 재현 계획을 다시 만들었습니다(보고서 2부): {p}", "Remake plan redone for {m} (part two of the report): {p}",
            m=m["id"], p=b["summary"].get("production", "")))
    if n:
        print(T("원본 참고 {n}개(자막 제거됨): {d}", "{n} source references (subtitles erased): {d}", n=n, d=out / "remake" / "refs"))
    print(T("모델 자료: {src}, 확인일 {d}", "Model facts: {src}, checked {d}", src=T("로컬 보충", "local addition") if m.get("local") else T("능력 지도", "capability map"), d=v.get("date") or "?"))
    from .generation import check_lines

    cs = plan.get("checks") or []
    if cs:
        print(T("계획 점검:", "Plan checks:"))
        print("\n".join(check_lines(cs)))
    return 1 if any(c["level"] == "error" for c in cs) else 0


def cmd_models(args) -> int:
    """List the generation models the capability map knows, or print how to write prompts for one of them."""
    from .plan import Planner
    from .production import _norm, prompting_md

    pl = Planner()
    live = {k: m for k, m in pl.models.items() if m.get("status") not in ("shutdown", "deprecated")}
    if not args.model:
        for cat, title in (("video", U("영상", "Video")), ("image", U("이미지(첫 프레임 / 키프레임 생성)", "Image (first / key frames)")), ("character", U("인물 구동", "Character driving"))):
            print(f"{title}:")
            for mid, m in live.items():
                if m["category"] == cat:
                    lim = (m.get("limits") or {}).get("duration_s") or {}
                    extra = [f"≤{lim['max']:g}s" if lim.get("max") else "", U("한 번에 멀티 샷", "multi-shot") if "video.multi_shot" in m["primitives"] else "",
                             U("프롬프트 작성법 있음", "prompt guide") if mid in pl.prompting else ""]
                    print(f"  {mid:22s} {m['name']}" + ("  · " + " · ".join(x for x in extra if x) if any(extra) else ""))
        print(U("\n특정 모델의 프롬프트 작성법: rea-video models <id>; 키프레임 공통 방법: rea-video models keyframes", "\nPrompt guide for a model: rea-video models <id>; general key-frame guide: rea-video models keyframes"))
        return 0
    if args.model == "keyframes":
        print(U("키프레임 공통 방법:\n", "General key-frame guide:\n") + "\n".join(f"- {x}" for x in pl.keyframe_notes))
        return 0
    m = next((x for x in live.values() if _norm(x["id"]) == _norm(args.model)), None)
    if not m:
        print(U(f"rea-video: 능력 지도에 없는 모델입니다:{args.model}; rea-video models로 전체 목록 확인", f"rea-video: {args.model} is not in the capability map; rea-video models lists all"), file=sys.stderr)
        return 2
    lim = m.get("limits") or {}
    d = lim.get("duration_s") or {}
    facts = [U(f"1회{d.get('min', 0):g}–{d['max']:g}s", f"{d.get('min', 0):g}–{d['max']:g}s per clip") if d.get("max") else "", U("한 번에 멀티 샷 가능", "multi-shot") if "video.multi_shot" in m["primitives"] else "",
             U("첫 프레임", "first frame") if "video.i2v_first_frame" in m["primitives"] else "", U("첫/끝 프레임", "first + last frame") if "video.i2v_first_last" in m["primitives"] else "",
             U("다중 참고", "multi-reference") if "video.multi_reference" in m["primitives"] else "", U("참고 영상", "reference video") if "video.reference_video" in m["primitives"] else "",
             U("네이티브 오디오", "native audio") if (m.get("audio") or {}).get("native") else ""]
    print(f"{m['id']} · {m['name']}" + (" · " + " · ".join(x for x in facts if x) if any(facts) else ""))
    notes = pl.prompting.get(m["id"])
    if not notes:
        print(U("이 모델은 아직 프롬프트 작성법이 기록되지 않아 공통 규칙으로 작성합니다.", "No prompt guide recorded for this model yet; follow the general rules."))
        return 0
    print("\n".join(prompting_md(notes, full=True)))
    if m["category"] == "video":
        print(U("\n키프레임 공통 방법: rea-video models keyframes", "\nGeneral key-frame guide: rea-video models keyframes"))
    return 0


def cmd_prefs(args) -> int:
    from .i18n import ui_lang
    from .memory import PREF_KEYS, PREF_KEYS_EN, add_note, load_prefs, remove_note, set_pref

    if args.key and args.value is None and "=" in args.key:  # also accept `prefs key=value`
        args.key, args.value = args.key.split("=", 1)
    if args.key and args.key not in PREF_KEYS:
        print(U(f"오류: 알 수 없는 설정{args.key}(선택 가능:{', '.join(PREF_KEYS)}; 사용법 rea-video prefs <key> <value>)",
                f"error: unknown preference {args.key} (choose from: {', '.join(PREF_KEYS)}; usage: rea-video prefs <key> <value>)"), file=sys.stderr)
        return 2
    try:
        if args.note:
            add_note(args.note)
        elif args.remove_note:
            remove_note(args.remove_note)
        elif args.key and args.unset:
            set_pref(args.key, None)
        elif args.key and args.value is not None:
            set_pref(args.key, args.value)
        elif args.key:
            print(load_prefs().get(args.key, ""))
            return 0
    except ValueError as e:
        print(U(f"오류:{e}", f"error: {e}"), file=sys.stderr)
        return 2
    prefs = load_prefs()
    set_ui_lang(prefs.get("lang") if args.key == "lang" else ui_lang())  # `prefs lang en` answers in English right away
    for k, desc in (PREF_KEYS_EN if ui_lang() == "en" else PREF_KEYS).items():
        print(f"{k:<9} = {prefs.get(k, U('(미설정)', '(not set)'))}    # {desc}")
    for i, n in enumerate(prefs.get("notes", []), 1):
        print(U(f"설명{i}: {n}", f"Note {i}: {n}"))
    return 0


def cmd_memory(args) -> int:
    from .memory import export_labels, summary_lines

    if args.export_labels:
        n = export_labels(Path(args.export_labels))
        print(U(f"내보냄{n}개 영상의 정정 내용 →{args.export_labels}(먼저 path를 채운 뒤 rea-video eval로 평가하세요)", f"exported corrections for {n} videos to {args.export_labels} (fill in path, then score with rea-video eval)"))
        return 0
    print("\n".join(summary_lines()))
    return 0


def _cli_lang(argv: list[str] | None) -> str | None:
    """CLI language: an explicit --lang, then $REA_VIDEO_LANG, then prefs lang."""
    from .memory import pref

    argv = sys.argv[1:] if argv is None else argv
    for i, a in enumerate(argv):
        if a == "--lang" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--lang="):
            return a.split("=", 1)[1]
    return os.environ.get("REA_VIDEO_LANG") or pref("lang")


def main(argv: list[str] | None = None) -> int:
    # Windows 비 UTF-8 콘솔(cp949/cp936 등)에서 비 ASCII 도움말 출력 시 UnicodeEncodeError 발생
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="replace")
    set_ui_lang(_cli_lang(argv))
    ap = argparse.ArgumentParser(prog="rea-video", description="영상 역분석: 샷별로 실사 / AI 생성 / 코드 렌더링 / 혼합을 판정하고 재현 계획을 생성")
    ap.add_argument("-v", "--verbose", action="store_true", help="디버그 로그와 전체 예외 스택 출력")
    ap.add_argument("--env-file", help="추가 .env(예: capsule-cinema/.env, VLM 설정용)")
    ap.add_argument("--lang", dest="root_lang", choices=LANGS, default=argparse.SUPPRESS,
                    help="명령줄 도움말과 안내 언어: zh(기본) / en; decompose, apply-review에서는 보고서 언어도 결정")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("decompose", help="영상 한 편 분석")
    d.add_argument("video")
    d.add_argument("-o", "--out")
    d.add_argument("--vlm", action="store_true", help="멀티모달 대형 모델(VLM)로 화면을 보고 샷별 판정; 켜는 것을 권장하며, 꺼도 동작하지만 실사/AI/3D 구분이 약해짐")
    d.add_argument("--no-vlm", action="store_true", help="이번에는 VLM 끄기(prefs의 vlm=on보다 우선)")
    d.add_argument("--no-whole", action="store_true", help="영상 전체 구조/카피 VLM 분석 건너뛰기")
    d.add_argument("--no-ocr", action="store_true", help="OCR 안 함(자막/꾸밈 글자 타임라인도 건너뛰고 스티커 검출만 수행)")
    d.add_argument("--ocr-lang", choices=OCR_LANGS, help="자막/꾸밈 글자 언어: zh 중영(기본), en 영어, ja 일본어, ko 한국어(뒤의 세 가지는 첫 사용 시 인식 모델 자동 다운로드); prefs ocr_lang으로 기본값 설정 가능")
    d.add_argument("--no-packaging", action="store_true", help="편집 패키징 층(전체 자막 타임라인, 꾸밈 글자, 스티커/움짤, 효과음 비트 맞춤) 건너뛰기; 영상 1분당 약 30–50초 절약")
    d.add_argument("--lang", choices=LANGS, help="보고서·결론·VLM 설명의 언어: zh(기본) / en; 사용자가 질문한 언어에 맞춰 선택하며 prefs lang으로 기본값 설정 가능")
    d.add_argument("--workers", type=int, default=3)
    d.add_argument("--max-vlm-shots", type=int, default=60, help="VLM에 보내는 최대 호출 수(기본 60; 샷이 더 많으면 가장 불확실한 것부터 보고 나머지는 결정적 포렌식만 사용)")
    d.add_argument("--engine", help="재현 계획에 사용할 영상 모델(rea-video models에 나오는 id; 기본은 prefs의 engine, 없으면 minimax-h3)")
    d.add_argument("--meta", help='플랫폼 메타데이터 JSON, 예: {"music": {"title": "xx", "author": "yy", "is_original": false, "popular": true}}')
    d.add_argument("--no-asr", action="store_true", help="로컬 음성 인식 안 함(rea-video[asr] 설치 시에만 동작: 보컬 트랙에서 대사와 시간을 인식, 첫 사용 시 약 160 MB 모델 다운로드)")
    d.add_argument("--asr-lang", choices=ASR_LANGS, help="대사 언어: auto(기본, SenseVoice가 중/영/일/한/광둥어 자동 인식), bn 벵골어(벵골어 인식 모델 사용, 첫 사용 시 약 90 MB 자동 다운로드); prefs asr_lang으로 기본값 설정 가능")
    d.add_argument("--no-speakers", action="store_true", help="화자 구분 안 함(rea-video[asr] 설치 시에만 동작: 보컬 트랙에서 누가 언제 말했는지 구분하고 여러 명이면 stems/voice_S1.wav처럼 한 명당 하나 출력; 첫 사용 시 약 35 MB 모델 다운로드)")
    d.add_argument("--no-survey", action="store_true", help="VLM을 켜도 전체 훑기 + 부분 정밀 확인은 하지 않음(컷 검출기의 컷 지점만 사용)")
    d.add_argument("--no-stems", action="store_true", help="보컬/배경음악 분리 안 함(기본은 stems/original.wav, vocals.wav, music.wav 출력)")
    d.add_argument("--no-moments", action="store_true", help="특별한 순간(마술 비밀, 반전, 클라이맥스, 옥에 티) 찾지 않음; VLM을 켜면 기본으로 찾으며 약 3–5회 더 호출")
    d.set_defaults(func=cmd_decompose)

    st = sub.add_parser("stems", help="소리를 원음 / 보컬 / 배경음악 세 트랙으로 분리만 하기")
    st.add_argument("video")
    st.add_argument("-o", "--out")
    st.set_defaults(func=cmd_stems)

    p = sub.add_parser("probe", help="컨테이너 메타데이터/출처 단서만 보기")
    p.add_argument("video")
    p.add_argument("--tags", action="store_true")
    p.set_defaults(func=cmd_probe)

    e = sub.add_parser("eval", help="정답 표시가 있는 샘플 세트에서 분석 정확도 평가")
    e.add_argument("labels", help="labels.yaml")
    e.add_argument("-o", "--out", default="out/eval")
    e.add_argument("--vlm", action="store_true")
    e.add_argument("--no-ocr", action="store_true")
    e.add_argument("--ocr-lang", choices=OCR_LANGS, help="decompose --ocr-lang과 동일")
    e.add_argument("--fresh", action="store_true", help="기존 분석 결과를 재사용하지 않음")
    e.add_argument("--only", default="", help="이 id들만 다시 분석(쉼표 구분), 나머지는 캐시를 재사용해 재분류")
    e.add_argument("--stems", action="store_true", help="오디오 정답이 있는 샘플은 보컬 분리 후 분리된 트랙에서 노래/말 재측정")
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("capsule", help="capsule-cinema 영상 분석 JSON 내보내기(캡슐 초안 생성용)")
    c.add_argument("breakdown")
    c.add_argument("-o", "--out")
    c.set_defaults(func=cmd_capsule)

    r = sub.add_parser("remake-plan", help="재현 계획의 생성 단위를 capsule-cinema 작업으로 작성(모델과 바꿀 대상은 rea-video plan에서 결정)")
    r.add_argument("breakdown")
    r.add_argument("--capsule-root", help="capsule-cinema 저장소; 기본값은 $CAPSULE_CINEMA_ROOT, prefs capsule_root, 그다음 ~/code/github/capsule-cinema")
    r.set_defaults(func=cmd_remake_plan)

    rr = sub.add_parser("remake-run", help="remake-plan이 만든 작업을 Capsule Cinema에 넘겨 실행(과금되므로 먼저 --dry-run)")
    rr.add_argument("jobs", help="remake-plan이 출력한 jobs.json")
    rr.add_argument("--capsule-root", help="remake-plan 때와 같아야 함; 기본값은 remake-plan과 동일")
    rr.add_argument("--dry-run", action="store_true", help="작업과 파라미터만 나열하고 모델은 호출하지 않음")
    rr.add_argument("--only", default="", help="이 샷만 실행(쉼표 구분)")
    rr.add_argument("--python", help="capsule-cinema의 Python; 기본 $CAPSULE_CINEMA_PYTHON 또는 <capsule-root>/.venv/bin/python")
    rr.set_defaults(func=cmd_remake_run)

    cd = sub.add_parser("capsule-draft", help="분석 결과로 capsule-cinema 캡슐 초안 생성")
    cd.add_argument("breakdown")
    cd.add_argument("--capsule-root", help="capsule-cinema 저장소; 기본값은 $CAPSULE_CINEMA_ROOT, prefs capsule_root, 그다음 ~/code/github/capsule-cinema")
    cd.add_argument("--capsule-name", default="")
    cd.add_argument("--capsule-display-name", default="")
    cd.add_argument("--write-capsule", action="store_true", help="capsule-cinema의 capsules/에 저장")
    cd.add_argument("--overwrite-capsule", action="store_true")
    cd.add_argument("--python", help="capsule-cinema의 Python; 기본값은 remake-run과 동일")
    cd.add_argument("--keep-source-text", action="store_true", help="원본의 대사, 화면 글자, 샷 설명을 유지(사용 권리가 있는 영상에만 사용)")
    cd.set_defaults(func=cmd_capsule_draft)

    a = sub.add_parser("assemble", help="Capsule Cinema에 넘김: 재현 결과를 원래 타임라인대로 이어붙이고 비교 영상을 출력")
    a.add_argument("breakdown")
    a.add_argument("results", help="remake-run이 출력한 results.json(또는 같은 형식으로 직접 작성한 파일)")
    a.add_argument("-o", "--out")
    a.add_argument("--capsule-root", help="capsule-cinema 저장소; 기본값은 $CAPSULE_CINEMA_ROOT, prefs capsule_root, 그다음 ~/code/github/capsule-cinema")
    a.add_argument("--overlays", action="store_true",
                   help="측정한 자막 / 꾸밈 글자 / 제목을 원래 스타일로 교체한 샷에 다시 얹기(원본을 유지한 샷에는 이미 있음); 스티커는 목록만 제시하며 소재는 직접 구해야 함")
    a.add_argument("--retime", choices=["smooth", "warp"], default="smooth",
                   help="생성 클립을 원본 샷 길이에 맞추는 방법: smooth 균일 변속 + 프레임 보간 혼합(기본) / warp 동작 정점을 원본에 맞춤")
    a.set_defaults(func=cmd_assemble)

    t = sub.add_parser("tiles", help="시간 간격으로 프레임을 뽑아 타일 이미지를 만들고 특정 구간을 자세히 확인(agent 검토용)")
    t.add_argument("video")
    t.add_argument("--start", type=float, default=0.0)
    t.add_argument("--end", type=float)
    t.add_argument("--every", type=float, default=0.5)
    t.add_argument("--cols", type=int, default=6)
    t.add_argument("--cell", type=int, default=320)
    t.add_argument("--max", type=int, default=48)
    t.add_argument("--focus", help="화면 일부만 보고 --cell 너비로 확대: x0,y0,x1,y1(0-1, 전체 화면 좌표); --grid와 함께 쓰면 격자는 이 부분 내부 좌표")
    t.add_argument("--grid", action="store_true", help="칸마다 0.1 간격 격자 그리기(전체 화면 좌표, 왼쪽 위가 0,0), 위치 지정용")
    t.add_argument("-o", "--out", default="out/tiles.jpg")
    t.set_defaults(func=cmd_tiles)

    fr = sub.add_parser("frames", help="코드 렌더링 샷을 장면별로 나눠 원본 크기 프레임, 그려진 레이어(오려내기 + 샘플 점), 바탕색 / 배경광 / 전경색 추출(decompose가 자동 실행)")
    fr.add_argument("out_dir", help="decompose의 출력 디렉터리")
    fr.add_argument("--every", type=float, default=0.25, help="샘플링 간격(초, 기본 0.25)")
    fr.add_argument("--points", type=int, default=4000, help="장면당 샘플 점 개수(기본 4000)")
    fr.add_argument("--all", action="store_true", help="코드 렌더링 샷뿐 아니라 모든 샷 처리")
    fr.set_defaults(func=cmd_frames)

    cp = sub.add_parser("compare", help="재현본과 원본의 그려진 레이어를 프레임별로 비교(위치, 형태 겹침 정도)해 가장 나쁜 순간을 나열하고 비교 이미지를 생성")
    cp.add_argument("ref", help="원본")
    cp.add_argument("remake", help="재현 완성본")
    cp.add_argument("--every", type=float, default=0.5, help="샘플링 간격(초, 기본 0.5)")
    cp.add_argument("--scenes", help="frames/scenes.json: 장면별 점수 집계")
    cp.add_argument("--worst", type=int, default=8, help="비교 이미지에 넣을 최악의 순간 개수(기본 8)")
    cp.add_argument("-o", "--out", help="출력 디렉터리: compare.json과 compare_worst.jpg")
    cp.set_defaults(func=cmd_compare)

    rm = sub.add_parser("remake", help="Capsule Cinema에 넘겨 재현본 만들기: 정지 이미지는 움직임대로 재구성(코드 렌더링 샷은 기본적으로 원본으로 대체, --code를 붙이면 빠른 초안), 생성했거나 직접 준 샷은 끼워 넣고 나머지는 원본으로 대체; 완성본, 비교 영상, 샷별 진행 상황(remake/status.md) 출력")
    rm.add_argument("out_dir", help="decompose의 출력 디렉터리")
    rm.add_argument("--code", action="store_true", help="code-remake로 코드 렌더링 샷의 빠른 초안 만들기(파티클 / 데이터 시각화류는 원본에 가깝고, 일러스트 애니메이션은 코딩 능력이 좋은 모델에게 코드를 다시 짜게 하는 것을 권장. HyperFrames, Remotion 참고)")
    rm.add_argument("--no-overlays", action="store_true", help="교체한 샷에 자막 / 꾸밈 글자를 다시 얹지 않음")
    rm.add_argument("--capsule-root", help="capsule-cinema 저장소; 기본값은 $CAPSULE_CINEMA_ROOT, prefs capsule_root, 그다음 ~/code/github/capsule-cinema")
    rm.set_defaults(func=cmd_remake)

    cr = sub.add_parser("code-remake", help="코드 렌더링 샷의 첫 재현 버전: 장면의 샘플 점 / 오려내기, 움직임, 배경광으로 수정 가능한 프로젝트(code/spec.json + render.py)를 작성하고 원본에 맞춘 뒤 렌더링·채점")
    cr.add_argument("out_dir", help="decompose의 출력 디렉터리")
    cr.add_argument("--reset", action="store_true", help="spec.json 다시 생성(기본은 수정한 것을 유지)")
    cr.add_argument("--no-render", action="store_true", help="프로젝트만 작성하고 렌더링하지 않음")
    cr.add_argument("--no-compare", action="store_true", help="렌더링 후 채점하지 않음")
    cr.set_defaults(func=cmd_code_remake)

    dv = sub.add_parser("drive", help="춤 / 동작 샷의 구동 영상: 자막·스티커를 지우고 동작이 멈추는 지점에서 분할(drive/seg_XX.mp4)해 모션 트랜스퍼나 참고 영상 모델에 입력; --join은 생성한 구간을 원래 타임라인으로 다시 이어붙임")
    dv.add_argument("out_dir", help="decompose의 출력 디렉터리")
    dv.add_argument("--shots", help="이 샷만 처리, 예: 3-7,9(기본은 재현 계획의 동작 구동 단위)")
    dv.add_argument("--depth", action="store_true", help="깊이 영상도 함께 출력(transformers + torch 필요; 없으면 README에 Video Depth Anything 명령 안내)")
    dv.add_argument("--no-clean", action="store_true", help="자막과 스티커를 지우지 않음")
    dv.add_argument("--prefer", type=float, help="구간의 이상적인 길이(초), 기본 10")
    dv.add_argument("--max", type=float, help="구간 최대 길이(초), 기본 15; Kling은 최대 30")
    dv.add_argument("--join", nargs="?", const="", default=None, metavar="RESULTS", help="생성한 구간(기본 drive/results.json)을 다시 이어붙여 remake/mine.json에 기록")
    dv.set_defaults(func=cmd_drive)

    sm = sub.add_parser("summary", help="분석 결과를 압축해 출력(낮은 신뢰도 샷은 표시됨)")
    sm.add_argument("breakdown")
    sm.set_defaults(func=cmd_summary)

    rl = sub.add_parser("videomd", help="breakdown.json에서 모델용 분석 패키지(VIDEO.md + video/)를 다시 생성; decompose와 apply-review는 자동 생성")
    rl.add_argument("out_dir")
    rl.add_argument("--check", action="store_true", help="디렉터리가 VIDEO.md 규격(https://github.com/videomd/videomd)에 맞는지 검사만 하고 다시 쓰지 않음")
    rl.set_defaults(func=cmd_videomd)

    cl = sub.add_parser("clean-paths", help="공유하기 쉽게 이전 분석 패키지의 로컬 경로 제거; 기본은 보고만 하고 --apply를 붙여야 수정")
    cl.add_argument("dir", help="분석 패키지 디렉터리 또는 여러 패키지를 담은 상위 디렉터리")
    cl.add_argument("--apply", action="store_true", help="파일을 실제로 다시 쓰기")
    cl.set_defaults(func=cmd_clean_paths)

    pd = sub.add_parser("pdf", help="report.html을 report.pdf로 인쇄(로컬 Chrome / Chromium / Edge 사용, 접힌 내용은 모두 펼침)")
    pd.add_argument("out_dir")
    pd.set_defaults(func=cmd_pdf)

    sv = sub.add_parser("survey", help="전체 영상을 먼저 훑고 부분을 정밀 확인: 컷 지점, 전환, 샷별 키프레임 결정(JEV 형식 문답); decompose가 결과에 따라 샷 분할")
    sv.add_argument("video")
    sv.add_argument("-o", "--out")
    sv.add_argument("--vlm", action="store_true", help="설정한 VLM으로 각 라운드를 자동 응답(같은 라운드 작업은 병렬)")
    sv.add_argument("--no-vlm", action="store_true", help="이번에는 VLM 사용 안 함(prefs의 vlm=on보다 우선): 작업을 출력하면 그림을 볼 수 있는 agent가 답함")
    sv.add_argument("--no-detail", action="store_true", help="컷 지점만 정하고 샷별 키프레임은 고르지 않음")
    sv.add_argument("--workers", type=int, default=4, help="VLM 동시 실행 수")
    sv.set_defaults(func=cmd_survey)

    mm = sub.add_parser("moments", help="특별한 순간(마술 비밀, 반전, 클라이맥스, 옥에 티) 찾기: 대사와 전체 훑기로 구간을 정한 뒤 구간별로 확대해 키프레임을 정하고 클립과 키프레임을 내보냄")
    mm.add_argument("out_dir", help="decompose의 출력 디렉터리")
    mm.add_argument("--vlm", action="store_true", help="설정한 VLM으로 자동 응답(약 3–5회 호출)")
    mm.add_argument("--no-vlm", action="store_true", help="이번에는 VLM 사용 안 함(prefs의 vlm=on보다 우선): 작업을 출력하면 그림을 볼 수 있는 agent가 답함")
    mm.add_argument("--redo", action="store_true", help="이전 답을 버리고 다시 찾기")
    mm.set_defaults(func=cmd_moments)

    rv = sub.add_parser("review", help="그림을 볼 수 있는 agent를 VLM으로 사용: 샷별 그림 확인 작업과 답안 템플릿 생성")
    rv.add_argument("out_dir", help="decompose의 출력 디렉터리")
    rv.add_argument("--force", action="store_true", help="기존 review_answers.json 덮어쓰기")
    rv.set_defaults(func=cmd_review)

    ar = sub.add_parser("apply-review", help="agent의 그림 확인 답을 결론에 반영하고 breakdown.json과 보고서를 다시 작성")
    ar.add_argument("out_dir")
    ar.add_argument("answers", nargs="?", help="답안 파일(기본 <out_dir>/review_answers.json)")
    ar.add_argument("--by", help="검토자 이름(보고서에 기록)")
    ar.add_argument("--lang", choices=LANGS, help="이 단계에서 보고서 언어 변경: 결론·증거·보고서 문구는 다시 생성하고 VLM이 이미 쓴 설명과 프롬프트는 원래 언어 유지")
    ar.set_defaults(func=cmd_apply_review)

    co = sub.add_parser("correct", help="사용자가 오판을 지적: 이 영상의 결론을 바로잡고 메모리에 기록(이후 비슷한 샷은 검토하도록 안내)")
    co.add_argument("out_dir", help="decompose의 출력 디렉터리")
    co.add_argument("--shots", help="샷 번호, 쉼표 구분(예: 3,5 또는 shot_003), all은 전체; --start/--end로 시간 구간 지정도 가능")
    co.add_argument("--start", type=float)
    co.add_argument("--end", type=float)
    co.add_argument("--label", help="올바른 기본 분류:" + "、".join(LABELS))
    co.add_argument("--real", choices=["yes", "no"], help="사용자의 실제 소재를 사용했는지 여부")
    co.add_argument("--note", help="사용자의 말이나 이유, 예: 「이건 AI가 아니라 스톱모션이야」")
    co.set_defaults(func=cmd_correct)

    pl_ = sub.add_parser("plan", help="사용자가 쓸 영상 모델 기준으로 재현 계획 생성(보고서 2부); 분석 결과는 그대로")
    pl_.add_argument("out_dir", help="분석 디렉터리")
    pl_.add_argument("--model", help="모델 id 또는 이름, remake/intent.yaml에 기록(rea-video models 목록 기준; 없으면 먼저 자료를 조사해 ~/.rea-video/capabilities/models/에 추가)")
    pl_.add_argument("--mode", choices=["match", "ai", "shoot"], help="재현 방식: match 원본 방식 그대로(기본) / ai 전체를 AI 생성으로 / shoot 전체를 실제 촬영으로 계획")
    pl_.add_argument("--strategy", choices=["auto", "edit", "remix", "keyframes", "frames", "text"], help="AI 영상 생성 모드: auto 모델 능력에 따라 자동(기본) / edit 원본 동작 고정 증분 편집 / remix 참고 영상 멀티모달 / keyframes 다중 키프레임 / frames 첫/끝 프레임 이미지→영상 / text 순수 텍스트→영상")
    pl_.add_argument("--video-ref", choices=["auto", "none", "source", "depth", "edge"], help="원본 영상 참고 형식: auto 자동(기본) / none 원본 전달 안 함 / source 원본 직접 참고 / depth 흑백 깊이 영상 참고 / edge 구조 윤곽선 영상 참고")
    pl_.add_argument("--image-ref", choices=["auto", "none", "source", "depth", "edge"], help="이미지 선생성 참고 형식: auto 자동(기본) / none 순수 텍스트→이미지 / source 원본 첫 프레임 참고 / depth 깊이 이미지 참고 / edge 윤곽선 이미지 참고")
    pl_.add_argument("--max-images", type=int, help="실제 실행 채널의 1회 참고 이미지 상한 덮어쓰기(통합 채널이 14장을 지원하면 14; 0은 능력 지도 기본값 복원)")
    pl_.add_argument("--max-ref-video-s", type=float, help="실제 실행 채널의 1회 참고 영상 총 초수 상한 덮어쓰기(통합 채널이 15초를 지원하면 15; 0은 기본값 복원)")
    pl_.add_argument("--generate", choices=["ai", "all"], help="ai: 원본에서 AI로 만든 샷만 생성하고 실사는 촬영 계획 출력; all: 전체를 모델로 생성(인물·사물 교체 후 전체 재현)")
    pl_.add_argument("--rewrite-prompts", action="store_true", help="설정된 대형 모델(GEMINI_API_KEY 또는 REA_VLM_*)로 선택 모델의 프롬프트 가이드에 따라 각 프롬프트를 자동으로 다시 쓰고, 검증 후 remake/prompts.json에 기록")
    pl_.set_defaults(func=cmd_plan)

    mo = sub.add_parser("models", help="능력 지도의 생성 모델 나열; 모델 id를 주면 그 모델의 프롬프트 작성법과 키프레임 요건 출력")
    mo.add_argument("model", nargs="?", help="모델 id(예: seedance-2.5, kling-3.0); keyframes는 키프레임 공통 방법 출력")
    mo.set_defaults(func=cmd_models)

    pf = sub.add_parser("prefs", help="사용자 설정 조회 / 변경(기본 엔진, VLM 사용 여부, VLM 설정 파일, 검토자, 자유 서술)")
    pf.add_argument("key", nargs="?")
    pf.add_argument("value", nargs="?")
    pf.add_argument("--unset", action="store_true")
    pf.add_argument("--note", help="agent가 참고할 선호 설명 추가, 예: 「보고서는 가능한 짧게」")
    pf.add_argument("--remove-note", type=int, metavar="N")
    pf.set_defaults(func=cmd_prefs)

    me = sub.add_parser("memory", help="기억한 내용 보기: 설정, 자주 있는 정정 유형; 평가 샘플로 내보내기 가능")
    me.add_argument("--export-labels", metavar="YAML")
    me.set_defaults(func=cmd_memory)

    for sp in sub.choices.values():  # also accept `rea-video decompose x.mp4 --env-file ...` and `<cmd> --lang en`
        sp.add_argument("--env-file", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        if not any("--lang" in a.option_strings for a in sp._actions):
            sp.add_argument("--lang", choices=LANGS, default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    from .cli_en import localize

    localize(ap, ", ".join(LABELS))
    args = ap.parse_args(argv)
    if getattr(args, "lang", None) is None and getattr(args, "root_lang", None):
        args.lang = args.root_lang  # `rea-video --lang en decompose ...`: the subcommand's own default would drop it
    setup_logging(args.verbose)
    _env(args)
    from .media import MediaError

    try:
        return args.func(args)
    except MediaError as exc:  # missing ffmpeg / unreadable video: one line, not a traceback
        hint = ""
        if "not found on PATH" in str(exc):
            hint = U("\nffmpeg 설치: macOS `brew install ffmpeg`, Ubuntu/Debian `sudo apt install ffmpeg`, Windows `winget install Gyan.FFmpeg`",
                     "\ninstall ffmpeg: macOS `brew install ffmpeg`, Ubuntu/Debian `sudo apt install ffmpeg`, Windows `winget install Gyan.FFmpeg`")
        print(f"rea-video: {exc}{hint}", file=sys.stderr)
        if args.verbose:
            raise
        return 2
    except FileNotFoundError as exc:  # wrong path to a video / breakdown.json / answers file
        if args.verbose:
            raise
        print("rea-video: " + U(f"파일을 찾을 수 없습니다: {exc.filename}", f"file not found: {exc.filename}"), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
