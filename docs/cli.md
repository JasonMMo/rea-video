# 명령줄 참조

평소에는 이 명령을 직접 입력할 필요가 없다. 저장소와 영상을 agent에게 맡기면 [SKILL.md](../skills/rea-video/SKILL.md)에 따라 호출한다. 여기에는 직접 실행하고 싶거나 agent가 무엇을 하는지 보고 싶은 사람을 위한 내용을 담았다.

## 설치

Python 3.10 이상과 ffmpeg이 필요하다(macOS: `brew install ffmpeg`, Ubuntu: `apt install ffmpeg`).

```bash
git clone <이 저장소> && cd rea-video
pip install -e ".[ocr]"          # numpy / opencv / pillow / pyyaml / onnxruntime + 선택적 OCR
rea-video --help
bash scripts/install_skill.sh    # 선택 사항: CLI를 설치하고 skill을 ~/.claude/skills, ~/.codex/skills, ~/.agents/skills에 링크
```

수동으로 `[ocr]`을 설치하면 OCR 의존성이 `opencv-python`을 한 번 더 설치하여, rea-video가 쓰는 `opencv-python-headless`와 같은 `cv2` 디렉터리를 두고 충돌한다. 설치 후 한 번 실행한다:
`pip uninstall -y opencv-python && pip install --force-reinstall --no-deps "opencv-python-headless>=4.8,<5"` (`install_skill.sh`가 자동으로 수행한다).

Claude Code에서는 플러그인으로도 skill을 설치할 수 있다(CLI는 여전히 `pip install`이 필요하며, skill의 첫 단계에서 이를 확인한다):

```text
/plugin marketplace add JuneYaooo/rea-video
/plugin install rea-video@rea-video
```

처음 분해할 때 약 67 MB의 보컬 분리 모델을 자동으로 내려받는다(`~/.cache/rea-video/models`). VLM을 켜지 않으면 30초짜리 영상 하나의 결과가 약 1분 만에 나온다.

skill을 설치한 뒤 Claude Code / Codex / zcode에서 "이 영상 xxx.mp4를 분해해서 AI가 만든 건지 봐줘"라고 말하면 된다. agent가 [SKILL.md](../skills/rea-video/SKILL.md)의 절차에 따라 실행한다. 먼저 메모리를 확인하고 → 분해 → 이미지 검토 → 템플릿에 맞춰 전달한다.

## 빠른 시작

```bash

# 1. 결정론적 증거 수집만 수행(오프라인, 무료)
rea-video decompose ref.mp4 -o out/ref

# 2. VLM 추가(권장, 필수 아님): 멀티모달 대형 모델이 화면을 보게 하여 실사/AI/3D 판단을 더 정확하게 함
#    Gemini를 직접 사용(모델은 REA_GEMINI_MODEL로 변경), 소리까지 함께 클립을 분석
export GEMINI_API_KEY=...
rea-video decompose ref.mp4 -o out/ref --vlm
#    다른 멀티모달 모델을 쓰려면: export REA_VLM_BASE_URL=https://.../v1 REA_VLM_API_KEY=... REA_VLM_MODEL=gpt-4o
#    설정은 파일에 둘 수도 있다: rea-video --env-file <path> decompose ref.mp4 -o out/ref --vlm
#    VLM 호출이 모두 실패해도 중단되지 않으며, 보고서와 `rea-video summary`의 "VLM:" 줄에 "모든 호출 실패, VLM을 끈 것과 같음"이라고 표시된다.

open out/ref/report.html

# 3. VLM이 없지만 agent가 직접 이미지를 볼 수 있는 경우(zcode, Claude Code 등 멀티모달 agent): agent가 VLM 역할을 하게 함
rea-video survey ref.mp4 -o out/ref  # 먼저 전체 개요를 보고 부분을 자세히 본다: 컷 지점, 전환, 샷별 키프레임 확정 (답변을 마치면 같은 명령을 done이 될 때까지 다시 실행)
rea-video decompose ref.mp4 -o out/ref   # 샷은 survey의 컷 지점에 따라 나눈다
rea-video review out/ref             # 샷별 이미지 검토 작업과 답변 템플릿 생성
rea-video apply-review out/ref --by zcode   # agent가 답변을 채운 뒤 결론과 보고서에 반영

# 4. 사용자의 수정과 선호는 기억된다(~/.rea-video에 저장되며, REA_VIDEO_HOME으로 위치 변경 가능)
rea-video correct out/ref --shots 3 --label still_motion --note "이것은 스톱모션 애니메이션"
rea-video prefs vlm on && rea-video prefs --note "보고서는 가능한 짧게"
rea-video memory

# 소리만 분리: stems/original.wav(원음), vocals.wav(보컬 드라이), music.wav(배경음악), effects.wav(효과음)
rea-video stems ref.mp4 -o out/ref
```

트랙 분리에는 모델 두 개를 쓰며, 모두 로컬 CPU에서 실행된다. 처음 사용할 때 `$REA_VIDEO_MODELS`(기본값 `~/.cache/rea-video/models`)에 자동으로 내려받는다:

- 보컬과 배경음악: UVR MDX-Net Inst HQ 3(약 67 MB).
- 화자(`rea-video[asr]`를 설치해야 수행): pyannote segmentation 3.0 + 3D-Speaker CAM++(합계 약 35 MB). 두 명 이상이 말하면 사람마다 `stems/voice_S1.wav`… 한 개씩 생성하고, 대사에 누가 말했는지 표시한다.
- 효과음: BandIt v2 다국어판(약 149 MB; Watcharasupat, Wu, Orife, [arXiv 2407.07275](https://arxiv.org/abs/2407.07275), 가중치는 CC BY-SA 4.0). 소리를 대사, 음악, 효과음 세 트랙으로 나누고 효과음 트랙을 가져온다. 보고서의 효과음은 이 트랙에서 찾고, 미리듣기 클립도 이 트랙에서 자르므로 보컬과 배경음악은 들리지 않는다. 처리 속도는 오디오 길이의 약 1.5배다. 모델을 내려받을 수 없으면 믹스에서 효과음을 찾는 방식으로 대체한다.

트랙 분리와 텍스트 인식 모델이 쓰는 스레드 수는 기기에 따라 자동으로 정해진다. Apple 칩은 성능 코어 수를, 그 밖의 기기는 물리 코어 수를 쓰며, 이 프로세스가 쓸 수 있는 코어 수(컨테이너 코어 제한 포함)를 넘지 않고 최대 8개다. 직접 지정하려면 `REA_VIDEO_THREADS`를 설정한다. 스레드 수가 결과에 미치는 영향은 16비트 오디오의 정밀도 이하이므로 무시해도 된다.

출력 예시(혼합 영상):

```
결론: 혼합 제작: 코드/템플릿 렌더링 59% + AI 생성 영상 41%; 오버레이: 자막, 제목(코드/편집 소프트웨어 합성)
#1 00:00.000 1.38s 코드/템플릿 렌더링 → R01 Remotion 재구성
#2 00:01.375 2.50s AI 생성 영상(24fps 원본, 센서 노이즈 없음…) → R07 첫·끝 프레임 생성(capsule-cinema)
...
```

## capsule-cinema와 함께 재현하기

```bash
CC=~/code/github/capsule-cinema   # capsule-cinema 저장소. CAPSULE_CINEMA_ROOT를 설정하거나 rea-video prefs capsule_root $CC로 한 번 설정하면, 이후에는 --capsule-root를 붙이지 않아도 됨
rea-video plan out/ref --model seedance-2.5                                      # remake/intent.yaml과 모델에 따라 재현 방안(보고서 2부)을 작성하고 검사
rea-video remake-plan out/ref/breakdown.json --capsule-root $CC                  # 방안의 생성 단위 → 생성 작업과 인계 파일(검사에 오류가 있으면 생성하지 않음)
rea-video remake-run out/ref/remake/jobs.json                                    # capsule-cinema에 넘겨 생성(과금됨, --dry-run으로 먼저 확인 가능)
rea-video assemble out/ref/breakdown.json out/ref/remake/results.json            # capsule-cinema에 넘겨 이어 붙이고 검수. --overlays를 추가하면 교체한 샷에 자막과 화려한 글자 효과를 다시 얹음
rea-video capsule-draft out/ref/breakdown.json --capsule-root $CC --capsule-name my_remake
```

- 정지 이미지 줌·팬과 정지 프레임: 모델을 호출하지 않고, 측정된 확대·이동 파라미터로 로컬에서 정확히 재구성.
- 코드 렌더링과 화면 녹화: 보고서가 텍스트 트랙과 레이아웃을 제공하며, Remotion으로 재구성.
- 자막, 화려한 글자 효과, 스티커: 생성 프롬프트에 넣지 않는다. 원본에서 가져온 참조(참조 영상, 키프레임, 첫·끝 프레임)는 모두 글자를 지운 상태이며, 생성 후 `assemble --overlays`로 다시 얹는다.
- `capsule-draft`: capsule-cinema에 내장된 `tool_factory`를 통해 분해 결과를 주입하여 재사용 가능한 레시피 초안을 생성한다. capsule-cinema 코드를 수정할 필요는 없다.

자세한 내용은 [capsule-cinema.md](capsule-cinema.md)를 참조.

## 명령

| 명령 | 역할 |
|---|---|
| `decompose VIDEO [--vlm] [--no-ocr] [--ocr-lang zh\|en\|ja\|ko] [--lang zh\|en] [--no-packaging] [--max-vlm-shots N] [--no-asr] [--asr-lang auto\|bn] [--no-speakers] [--no-moments]` | 분해. breakdown.json, report.html/md, 분해 패키지(`VIDEO.md` + `video/`), storyboard.jpg, 샷별 첫·끝 프레임, `packaging/`(자막 SRT, 스타일이 적용된 ASS, 패키징 타임라인, 스티커 스크린샷), 그리고 `sfx/`(효과음마다 원본에서 잘라낸 짧은 구간, 보고서의 효과음 표에서 바로 들을 수 있음)를 출력한다. `--lang en`은 결론, 보고서, `summary` 출력, VLM 설명을 모두 영어로 만든다(기본값은 한국어. agent는 사용자가 질문한 언어에 맞춰 고르며, `rea-video prefs lang en`으로 기본값 설정 가능. breakdown.json의 `*_zh` 필드명은 유지되며 내용은 보고서 언어를 따른다). `--no-packaging`은 패키징 계층을 건너뛴다(분당 약 30–50초 절약). `--ocr-lang en`은 영문 인식 모델로 순수 영문 자막을 읽으며 단어 사이 띄어쓰기가 더 정확하다(약 8 MB, 중국어는 인식하지 않음. 한·영 혼합은 기본값 유지). `--ocr-lang ja`는 일본어 인식 모델로 자막과 화려한 글자 효과를 읽는다(처음 사용 시 약 10 MB를 `$REA_VIDEO_MODELS`에 자동 다운로드. 오프라인이면 `$REA_OCR_REC_MODEL`로 로컬 모델을 지정). `rea-video prefs ocr_lang ja`로 기본값 설정 가능. `--ocr-lang ko`도 같은 방식으로 한국어 인식 모델(PP-OCRv5, 약 14 MB)을 쓰며, 텍스트 방향 분류는 끈다(한국어 줄을 뒤집힌 것으로 오인해 깨진 글자로 읽기 때문). `--max-vlm-shots N`은 VLM에 보내는 최대 호출 수(기본값 60)이다. 샷이 더 많으면 가장 불확실한 것부터 보고 나머지는 결정론적 증거에만 의존하며, `VLM:` 줄에 몇 개를 보냈는지 표시된다. 선택 설치 `rea-video[asr]`가 있으면 보컬 드라이에 로컬 음성 인식을 수행하고, 시간이 있는 대사는 `speech.lines`와 보고서의 대본 표에 쓴다(기계 받아쓰기이며 교정되지 않음). `--no-asr`로 건너뛴다. 대사가 벵골어이면 `--asr-lang bn`을 추가해 벵골어 인식 모델로 바꾼다(SenseVoice는 벵골어를 인식하지 못해 영어/일본어/한국어로 잘못 듣는다. 처음 사용 시 약 90 MB를 `$REA_VIDEO_MODELS`에 자동 다운로드). `rea-video prefs asr_lang bn`으로 기본값 설정 가능 |
| `survey VIDEO [-o OUT_DIR] [--vlm] [--no-detail] [--workers N]` | 먼저 보고 나중에 분해. 1라운드는 전체 영상을 작은 칸의 개요 이미지 한 장으로 배열한다(컷 지점을 찾기 위한 용도이며, 칸이 작아 토큰을 아낀다. 장수는 편집 속도에 따라 정하며, 절반은 등간격, 절반은 화면 변화가 많은 곳에 둔다). 그리고 인접한 두 칸이 같은 화면인지, 화면 변화가 많은지, 하드 컷인지, 전환인지, 또는 식별이 안 되는지 묻는다. 전환과 식별이 안 되는 구간은 다음 라운드에서 확대해 프레임별로 다시 본다(개요에서 이미 충분히 촘촘한 전환, 인접 프레임 사이의 식별 불가 구간은 확대하지 않으며, 화면 변화 곡선으로 정한다). 전환은 변화가 가장 큰 프레임에서 추출하며, 같은 라운드의 작업은 동시에 실행할 수 있고 최대 3라운드다. 컷 지점이 정해지면 샷마다 키프레임 이미지를 붙이고(동작이 많은 샷은 후보 프레임을 내고, 짧은 샷은 몇 칸만 사용), AI가 키프레임을 고르고 어떤 종류인지 표시하며, 화면이 어떻게 만들어졌는지 판단한다. 각 이미지는 모델이 축소하지 않는 크기(약 1568 px / 1.15 MP)에 맞춰 채우며, 한 장에 들어가는 만큼 칸을 넣는다. 질의응답은 JEV 형식을 따른다. `state`에 자료를 넣고, 질문에는 `criteria`를 붙이며, 답변에는 선택지와 확률만 적는다. 결과는 `survey/timeline.json`에 저장된다(컷 지점, 전환 길이, 샷별 키프레임, 샷 길이, 화면 변화 곡선, 구간별 기초 화면 판단). decompose는 이를 기준으로 샷을 나누며, 보고서와 분해 패키지의 「리듬과 키프레임」도 여기서 나온다. VLM이 없으면 agent가 답한다. 명령은 agent가 볼 이미지와 작성할 답변 파일을 출력하며, 답변을 마친 뒤 같은 명령을 다시 실행한다. `--vlm`은 설정된 모델로 자동 답변한다. decompose에서 VLM을 켜면 자동으로 먼저 실행된다(`--no-survey`로 건너뜀) |
| `review OUT_DIR` | 이미지를 볼 수 있는 agent를 위해 샷별 이미지 검토 작업(review_tasks.json)과 답변 템플릿(review_answers.json)을 생성 |
| `moments OUT_DIR [--vlm] [--no-vlm] [--redo]` | 특수한 순간을 찾는다: 마술의 변화 순간, 줄거리 반전, 클라이맥스, 연출 실수. 먼저 대사, 화면 속 글자, 영상 전체의 작은 칸 개요, 도구 후보(누군가 탄성을 지름, 보컬이 갑자기 커짐, 빠른 동작 뒤 정지 등, 참고용일 뿐)를 제공해 특수한 순간이 있는 구간과 유형을 정한다. 그다음 각 구간을 큰 칸의 프레임별 이미지로 배열하고, 초기 상태, 기법/핵심 동작, 변화 순간, 반응을 고른다. 변화가 두 칸 사이에 떨어지면 프레임별로 한 번 더 본다. 마지막으로 각 순간을 3–6단계로 설명한다(핵심 한 걸음, 변화의 프레임 구간, 확정 시 빨간 원의 위치, 확대 영역, 보이는 것/추측한 것/발견하지 못한 이유). 개요는 화면 변화에 따라 프레임을 추출한다(움직임이 많은 곳은 촘촘하고, 거의 같은 프레임은 합친다). 결과는 보고서의 「특수한 순간」 절과 `video/moments.md`에 들어간다. 각 순간마다 다음을 내보낸다: 번호가 붙은 해설 이미지와 프레임별 과정(`M1.jpg`), 공개 순간 슬로모션(`M1_slow_*.mp4`: 변화 구간만 재생하며 프레임마다 0.2초 멈추고 시간을 표시, 핵심 한 프레임에 원을 그려 정지), 공개 짧은 영상(`M1_reveal_*.mp4`: 원속도 → 변화 슬로모션 확대 → 정지 → 반응), 소리가 있는 원본 클립과 키프레임 원본 이미지(`moments/`). VLM이 없으면 agent가 답하며, 답변을 마친 뒤 같은 명령을 다시 실행한다. VLM이 영상을 받을 수 있으면 소리와 함께 클립을 첨부한다. `GEMINI_API_KEY`만 있으면 Gemini 자체 인터페이스를 사용한다. decompose에서 VLM을 켜면 자동으로 실행된다(호출 약 3–5회 추가, `--no-moments`로 건너뜀) |
| `apply-review OUT_DIR [ANSWERS] [--by NAME] [--lang zh\|en]` | agent의 이미지 검토 답변과 결정론적 결과를 합쳐 breakdown.json과 보고서를 다시 쓴다. `--lang`으로 이 단계에서 보고서 언어를 바꿀 수 있다(결론, 증거, 보고서 문장은 다시 생성되며, VLM이 이미 작성한 설명과 프롬프트는 원래 언어를 유지) |
| `correct OUT_DIR --shots N --label L [--real yes/no] [--note]` | 사용자가 잘못된 판정을 지적한 경우: 결론과 보고서를 고치고 메모리에 기록(이후 같은 파일에 자동 적용되며, 같은 유형의 샷을 검토할 때 알림) |
| `prefs [KEY VALUE] [--note TEXT]` | 사용자 설정: 기본 엔진, VLM 기본 사용 여부, VLM 설정 파일, 검토자 이름, 보고서 언어(`lang zh\|en`), agent에게 전달하는 자유 형식 메모 |
| `memory [--export-labels YAML]` | 기억하고 있는 내용 보기(설정, 자주 있었던 수정 유형); 수정 내용을 평가 샘플로 내보내기 |
| `probe VIDEO` | 메타데이터 단서만 확인(촬영 기기, AIGC 암묵 표지, C2PA, 편집기 서명) |
| `summary breakdown.json` | 결론을 간결하게 출력하고, 확인이 필요한 신뢰도 낮은 샷 표시 |
| `videomd OUT_DIR` | breakdown.json에서 분해 패키지(`VIDEO.md` + `video/`)를 다시 생성(모델과 후속 프로그램이 읽는 용도, 형식은 [videomd.md](videomd.md) 참고); decompose와 apply-review는 자동으로 생성함 |
| `videomd OUT_DIR --check` | 디렉터리가 분해 패키지 규격에 맞는지 검증하고, 부적합하면 문제를 항목별로 나열 |
| `pdf OUT_DIR` | report.html을 report.pdf로 인쇄(로컬의 Chrome / Chromium / Edge 사용, `REA_CHROME`으로 경로 지정 가능; 본문의 접힌 내용은 펼치고, 타임라인과 샷별 근거처럼 열람용 데이터는 접힌 상태 유지) |
| `tiles VIDEO --start --end --every [--grid]` | 시간 기준으로 프레임을 추출해 타일로 이어 붙임, 근거리 재검토용. `--grid`는 칸마다 0.1 간격 격자(전체 화면 좌표)를 그려 특별한 순간의 빨간 원 위치 지정에 사용 |
| `frames OUT_DIR [--every 0.25] [--points 4000] [--all]` | 코드 렌더 샷을 장면 단위로 나눔(그려 넣은 요소가 통째로 위치나 형태가 바뀌면 새 장면으로 봄). `frames/`를 출력: 장면마다 처음 / 중간 / 끝 원본 크기 프레임, `scene_XX_layer.png`(그려 넣은 레이어만 오려낸 것, 배경과 글자는 제거됨), `points/scene_XX.json`(해당 레이어의 샘플 점), `scenes.json`(바탕색, 배경 조명, 전경색, 블록 수, 범위, 무게중심의 시간에 따른 궤적). 어두운 바탕과 밝은 바탕 모두 적용됨. decompose가 코드 렌더 샷을 만나면 자동으로 실행함 |
| `compare REF REMAKE [--scenes frames/scenes.json] [-o DIR]` | 재현본과 원본에서 그려 넣은 레이어를 프레임별로 비교: 위치, 형태 겹침 정도, 양. 양쪽을 각자의 바탕색 기준으로 전경을 추출하므로 바탕색이 달라도 바로 비교 가능. 무엇을 고쳐야 하는지도 제시(전체가 몇 초 빠르거나 늦은지, 좌우 치우침, 퍼지는 범위, 양, 전경색과 바탕색 차이). 전체 구간, 장면별, 가장 차이 나는 몇 프레임을 각각 제공. `-o`는 `compare.json`과 가장 차이 나는 시점의 좌우 비교 이미지 `compare_worst.jpg`를 출력 |
| `drive OUT_DIR [--shots 3-7] [--depth] [--no-clean] [--prefer 10] [--max 15]` | 춤 / 동작 샷의 구동 영상: 후반 자막과 스티커를 지우고, 동작 멈춤과 비트 지점에서 잘라 `drive/seg_XX.mp4`(무음), `seg_XX_first.jpg`(캐릭터 이미지를 이 프레임에 맞춰 샷 사이즈와 방향 정렬), `seg_XX_music.wav`, `segments.jpg`, 경로별 프롬프트가 담긴 `README.md`를 출력. 기본값은 재현 방안의 「동작 구동」 단위(이미지 재검토 시 `performance.move`로 표시된 샷)를 사용. `--depth`는 깊이 영상도 함께 출력(transformers + torch 필요) |
| `drive OUT_DIR --join [RESULTS]` | 생성된 세그먼트(기본값 `drive/results.json`: `{"seg_01": 경로}`)를 세그먼트 길이에 맞춰 이어 붙이고 샷 단위로 나눠 `remake/mine.json`에 기록한 뒤, `remake`를 실행해 비교 영상을 출력 |
| `eval labels.yaml` | 라벨이 달린 샘플에서 정확도와 컷 포인트 F1을 평가 |
| `capsule breakdown.json` | capsule-cinema용 영상 분석 JSON을 내보냄 |
| `models [ID]` | 역량 지도에 있는 생성 모델 목록 출력. ID를 주면 해당 모델의 프롬프트 작성법과 키프레임 요구사항을 출력(`models keyframes`는 키프레임 공통 방식). `~/.rea-video/capabilities/models/*.yaml`에 추가한 모델도 함께 나열됨 |
| `plan OUT_DIR [--model ID] [--generate ai\|all]` | 재현 의도 `remake/intent.yaml`(모델, 샷 전체를 다시 만들지 아니면 AI 샷만 만들지, 무엇으로 바꿀지)에 따라 보고서의 두 번째 부분을 출력: 생성 단위, 단위마다 입력하는 자료, 프롬프트 초안과 방안 점검. `remake/prompts.json`에 모델별로 작성된 최종 프롬프트는 형식 검사를 거침. 분해 결과는 변하지 않음 |
| `remake-plan` | 방안의 생성 단위를 작업과 인수인계 파일로 작성 |
| `remake` / `assemble` | capsule-cinema에 넘겨 영상을 다시 이어 붙이고 검수 |
| `remake-run JOBS [--dry-run] [--only G2\|2,5\|shot_002] [--capsule-root]` | capsule-cinema에 넘겨 재현 작업을 실행(비용 발생). 생성되지 않은 작업이 있으면 종료 코드가 0이 아님 |
| `capsule-draft breakdown.json` | capsule-cinema 캡슐 초안을 생성 |

## 워크플로(설계 목표, 현재 분해와 AI 샷 재현까지 완료)

```
Ingest ─► Decompose ─► Video IR ─► Plan ─► Reconstruct ─► Verify ─► Remix
 가져오기      분해/분석     소스        라우팅     재구성           차이 검증   일괄 재작성
```

| 단계 | 상태 |
|---|---|
| Ingest、Decompose、Video IR（`breakdown.json`） | 사용 가능, 즉 이 저장소의 핵심 |
| Plan | 사용 가능: 샷마다 재현 경로 제시. AI 유형 샷은 capsule-cinema 작업을 생성 |
| Reconstruct | 일부 사용 가능: AI 샷은 capsule-cinema에 맡기고, 정지 이미지의 푸시·풀은 로컬에서 재구성. 코드 레이어는 텍스트 트랙과 레이아웃만 제시하며, 아직 Remotion 프로젝트는 생성하지 않음 |
| Verify | 일부 사용 가능: `assemble`로 영상을 이어 붙이고 비교 영상을 출력. 자동 채점은 아직 구현되지 않음 |
| Remix | 시작 전 |

1. **Ingest（가져오기）**：probe, 프레임 추출, 오디오 트랙 분리.
2. **Decompose（분해）**：결정론적 CV와 VLM이 역할을 나눔. CV는 정확한 시간과 위치를 담당: 샷 전환, OCR 궤적, 분할, 카메라 움직임, 비트, 글자 단위 정렬. VLM은 의미를 담당: 샷 의도, 연기, 스타일.
3. **Video IR（소스）**：타임라인 → 트랙 → 클립. 각 클립에 렌더링 방식(`code` / `gen` / `footage` / `audio`)을 표시하고 매개변수, 근거, unknowns를 함께 기록.
4. **Plan（라우팅）**：[역량 지도](../rea_video/capabilities/README.md)를 읽고, 각 생성 단위를 프리미티브와 모델에 연결해 Shot Recipe를 출력. 비용 추정과 사용자 확인이 필요한 노드를 포함.
5. **Reconstruct（재구성）**：코드 레이어는 Remotion 등으로 렌더링, 생성 레이어는 모델을 호출, 오디오 레이어는 TTS, 음악, 효과음을 사용하고, 마지막으로 합성.
6. **Verify（검증）**：컷 포인트 정렬, OCR 텍스트 일치, 레이아웃 IoU, 지각 유사도, 피사체 일관성, 움직임 궤적, 비트와 입 모양을 점검하고 scorecard를 출력. agent가 점수가 가장 낮은 샷을 반복 수정.
7. **Remix（재작성）**：인물, 상품, 문구, 언어, 화면 비율을 바꿀 때는 영향받는 레이어만 다시 렌더링.

## 두 가지 모드

- **fidelity（고충실도 재현）**：구조, 리듬, 카메라 움직임, 텍스트, 모션을 항목별로 맞추는 것이 목표이며, 점수로 평가.
- **adapt（창의적 각색）**：원본이 "왜 효과적인지"의 관계(훅, 공개, 리듬 등)는 유지하고, 내용은 새 주제에 맞게 다시 씀.

두 모드는 레이어별로 섞어 쓸 수 있음. 예: 리듬과 카메라 움직임은 fidelity, 인물과 문구는 adapt.

`rea-video clean-paths <dir> [--apply]`: 오래된 분해 패키지의 로컬 경로를 지워 공유하기 쉽게 함. 기본은 보고만 함. 생성 작업 등 실행 시에도 필요한 경로는 유지하고 목록으로 표시.
