# 평가 세트 확장

먼저 개발 의존성을 설치: `pip install -e ".[ocr,dev]"`.

1. `eval/labels.yaml`(또는 새 yaml 파일)에 항목을 추가:
   - `label`: 리스트일 수 있으며, 허용되는 여러 라벨을 뜻함
   - `segments`: 구간별 정답
   - `real_material`: 실제 소재를 사용했는지 여부
   - `cuts` / `cut_tolerance`: 컷 포인트 정답
   - `audio`：`{voice, music, sfx, bpm, key}`
2. 정답에는 출처가 있어야 하며 `source` 필드에 씀: 제작 기록(timeline.json, manifest, cues.py) > 플랫폼 AIGC 표지 > 사람이 눈으로 확인(눈으로 확인한 것은 "의문 있음"으로 적는다).
3. `rea-video eval eval/xxx.yaml -o out/eval_xxx`를 실행. 분류 규칙만 바꾼 경우에는 다시 디코딩할 필요 없음: 평가는 캐시된 특징으로 다시 분류하며, 영상을 측정하는 코드(디코딩, 샷 전환, 특징, 소리, 패키징)를 바꾸면 자동으로 다시 디코딩하고, 오래된 특징으로 새 코드를 채점하지 않음(`--fresh`는 전부 다시, `--only id`는 지정한 영상만 다시 디코딩). 목록의 경로를 찾을 수 없으면 `eval/media/<id>.<확장자>`의 백업을 사용하며, 그래도 없으면 요약의 `missing`에 나열. 요약의 `by_resolution` / `by_camera`는 해상도 등급과 카메라 움직임별로 정확도와 오판 방향을 나눠 보여 주므로, 규칙 변경 전후를 비교해 오류가 특정 화면 유형에 몰려 있는지 확인.
4. 규칙을 조정할 때는 과적합을 막아야 함: 최소한 **규칙을 바꾼 뒤에야 처음 실행하는** 홀드아웃 세트를 하나 남겨 두고, 결과는 `eval/RESULTS.md`에 기록.

## 전환과 화자의 벤치마크

이 두 항목에는 라벨이 달린 기성 영상이 없으므로, 정답을 아는 합성 샘플로 측정:

```bash
# 전환: 주어진 영상에서 화면이 안정적인 샷을 골라 둘씩 이어 붙이고 47종 전환(ffmpeg xfade + 직접 합성한 휩 팬 / 회전 / 줌 / 글리치 / 지터 / 블러)을 적용,
# 각각 0.3 / 0.6 / 1.0초. 찾음 = 경계 한 곳만 보고하고 그것이 전환 구간 안에 있음; 유형 일치 = 보고한 유형이 그 전환이 속한 계열에 해당
python3 scripts/bench_transitions.py a.mp4 b.mp4 c.mp4 --out out/bench_transitions --pairs 5

# 화자: 입력은 각각 한 사람이 말하는 영상이며, 드라이 음성을 2–7초 클립으로 잘라 번갈아 이어 붙여 대화를 만들고, 배경음악(--music)과 말 겹침(--overlap)을 더할 수 있음
python3 scripts/bench_speakers.py a.mp4 b.mp4 c.mp4 --out out/bench_speakers --music bgm.mp4
```

`shots.py` / `transitions.py`를 고친 뒤에는 양쪽 모두 확인: 합성 벤치마크는 유형을 보고, `eval/film.yaml`, `koubo.yaml`, `daihuo.yaml`의 컷 포인트 정답은 실제 영상에서 과다 또는 과소 보고가 있는지 확인.
컷 포인트를 평가할 때, 표시된 컷 포인트가 어떤 전환의 시작~끝 구간 안에 있으면 찾은 것으로 봄(라벨러와 검출기가 0.5초짜리 와이프에서 서로 다른 프레임을 잡았을 수 있음).

