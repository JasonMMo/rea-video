# 설치와 VLM 설정

## 설치(한 번만)

```bash
pip install "rea-video[ocr] @ git+https://github.com/JuneYaooo/rea-video"   # ffmpeg 필요, Python ≥ 3.10
# 또는 저장소에서: bash scripts/install_skill.sh(CLI 설치 후 skill을 각 agent 디렉터리에 링크)
rea-video --help
```

**Windows**(`install_skill.sh`는 bash 스크립트이므로 Git Bash가 없으면 아래 단계를 수동으로):

```powershell
winget install Gyan.FFmpeg     # 또는 choco install ffmpeg. 설치 후 새 터미널 열기
git clone https://github.com/JuneYaooo/rea-video; cd rea-video
pip install ".[ocr]"
New-Item -ItemType Directory -Force "$HOME\.claude\skills" | Out-Null
New-Item -ItemType Junction -Path "$HOME\.claude\skills\rea-video" -Target "$PWD\skills\rea-video"
```

Windows의 `pip`는 PATH에서 첫 번째 Python을 쓴다. 3.8과 3.12를 함께 설치한 컴퓨터에서 기본 인터프리터가 3.10 미만이면 이 단계에서 `requires a different Python: 3.8.10 not in '>=3.10'` 오류가 난다. 먼저 `py -0p`로 어떤 버전이 있는지 보고 `py -3.12 -m pip install ".[ocr]"`를 쓴다. 설치 후 `rea-video` 명령을 찾을 수 없으면 `py -3.12 -m rea_video`로 실행한다.

`Junction`은 관리자 권한이 필요 없다(`SymbolicLink`는 필요). 저장소 경로에 비영문자나 공백이 있어도 특별한 처리는 필요 없다. `rea-video pdf`는 `Program Files`나 `%LOCALAPPDATA%` 아래의 Chrome / Edge를 쓰며, 다른 곳에 설치했으면 `REA_CHROME`을 설정한다.

pip가 `externally-managed-environment`(Homebrew / 최신 Ubuntu의 시스템 Python)를 내면 `--break-system-packages`를 붙이지 말고
`pipx install "rea-video[ocr] @ git+https://github.com/JuneYaooo/rea-video"`를 쓰거나 `install_skill.sh`를 바로 실행한다(자동으로 pipx나 저장소 내 `.venv`를 쓴다).

`onnxruntime`의 맞는 설치 패키지를 찾을 수 없다는 오류(예: `no wheels with a matching Python ABI tag`)는 기본 Python이 너무 새 버전이라 의존성이 아직 해당 버전을 내지 않은 것이다. 3.10–3.14 인터프리터로 바꾼다: `pipx install --python python3.12 "rea-video[ocr] @ git+https://github.com/JuneYaooo/rea-video"` 또는 `PYTHON_BIN=python3.12 bash scripts/install_skill.sh`. `install_skill.sh`는 인터프리터를 자동 선택할 때 이미 3.10–3.14를 우선한다. 3.10–3.14 모두 `[ocr]`을 전부 설치할 수 있다. 3.12 이하는 `rapidocr-onnxruntime`을 쓰고 3.13부터는 `rapidocr` 3으로 자동 교체된다.

Python 3.12 이하에서 `[ocr]`을 수동 설치하면 OCR 의존성이 `opencv-python`을 하나 더 설치해 rea-video가 쓰는 `opencv-python-headless`와 같은 `cv2` 디렉터리를 두고 충돌한다. 설치 후 한 번 실행한다:
`pip uninstall -y opencv-python && pip install --force-reinstall --no-deps "opencv-python-headless>=4.8,<5"`(`install_skill.sh`는 자동으로 한다).

## 로컬 음성 인식(선택)

번인 자막이 없고 소리를 들을 수 있는 VLM도 켜지 않았다면 대사는 어디서 얻나? 선택 음성 인식을 설치한다:

```bash
pip install "rea-video[ocr,asr] @ git+https://github.com/JuneYaooo/rea-video"   # 이미 설치했으면 pip install sherpa-onnx
```

설치하면 `decompose`가 분리한 보컬 트랙에서 자동으로 인식한다(SenseVoice, 중 / 영 / 일 / 한 / 광둥어. 첫 사용 때 약 160 MB 모델을 `$REA_VIDEO_MODELS`에 내려받으며 기본은 `~/.cache/rea-video/models`).
1분짜리 영상은 몇 초면 된다. 결과는 `breakdown.json`의 `speech.lines`(문장마다 시작·끝 시각)에 있고 보고서의 「대본」 표와 `review_tasks.json`의 샷별 `said`가 이를 쓴다. `--no-asr`로 건너뛸 수 있다.
대사가 벵골어면 `--asr-lang bn`을 붙인다(또는 `rea-video prefs asr_lang bn`으로 기본 설정). SenseVoice는 벵골어를 알아듣지 못해 영 / 일 / 한국어 깨진 문장으로 듣는다.
`bn`은 벵골어 스트리밍 인식 모델로 바꾸며(약 90 MB 추가 다운로드) `speech.language`가 `bn`이 되고 인식 문장에 문장 부호가 없다.
같은 선택 패키지로 화자도 나눈다(약 35 MB 모델 추가 다운로드). 여러 사람의 대화에서 대사에 누가 말했는지 붙고 사람별 오디오 트랙을 출력한다. `audio.md` 참조.

이것은 기계 받아쓰기이므로 동음 오자와 고유명사 오인이 있다. 화면에 자막이 있으면 자막을 기준으로 하고, VLM이 대사를 줬으면 보고서는 VLM 것을 쓴다. 대사를 사용자에게 인용할 때는 "음성 인식, 미교정"이라고 밝힌다.
긴 문장 안의 문장별 시각은 글자 수로 추정한 것이며(`timing: estimated`) 전체 구간의 시작·끝은 측정값이다. 설치하지 않았으면 `speech.reason`이 `not_installed`이고 나머지는 그대로다.

## VLM 설정(권장, 필수 아님)

**VLM(설정 권장, 필수 아님)**: VLM은 이미지/영상을 볼 수 있는 멀티모달 대형 모델이다(Gemini, GPT-4o, Doubao, Qwen-VL 등). VLM을 켜지 않으면 도구는 픽셀 통계, 프레임률, OCR, 메타데이터만으로 판단하며 그래도 끝까지 실행되고 보고서가 나온다. 다만 **실사 / AI / 3D 구분이 뚜렷이 약해지고** 효과음 목록도 신호 계층의 낮은 신뢰도 후보뿐이다. VLM을 켜면 도구가 샷별 짧은 클립과 키프레임을 보내고 결정적 결과와 융합한다.

두 가지 설정:

- Gemini: `GEMINI_API_KEY` 설정(모델은 `REA_GEMINI_MODEL`로 변경). Gemini 공식 API로 소리까지 포함해 영상 클립을 본다. 영상은 Google에 업로드되며 사용 후 삭제
- 기타 멀티모달 모델: `REA_VLM_BASE_URL` / `REA_VLM_API_KEY` / `REA_VLM_MODEL` 설정(모델을 쉼표로 여러 개 쓸 수 있고 앞이 실패하면 다음으로 자동 전환). 이 묶음을 설정하면 우선 사용

`--env-file <어떤 .env>`로 설정을 읽는다. **키를 대화, 저장소, 보고서에 쓰지 말고 .env를 열어 내용을 보지도 않는다.**

사용자가 VLM을 설정하지 않았으면: 평소대로 `--vlm` 없이 실행하고 이 때문에 작업을 중단하지 않는다.

- **당신이 직접 그림을 볼 수 있으면(멀티모달 agent)**: 이번 실행의 "VLM"은 당신이며, 사용자에게 따로 설정하라고 권할 필요가 없다. SKILL.md 1절의 「그림 재확인 반영」대로 한다: `rea-video review` → 샷별로 그림을 보고 답 작성 → `rea-video apply-review`. 당신의 판단이 도구 결론과 보고서에 반영된다. 결론에 "VLM 미사용, agent가 그림을 보고 재확인"이라고 쓴다.
- **그림을 볼 수 없으면**: `review.md`의 「그림을 볼 수 없을 때의 규칙」을 따르고, 답변 끝에 VLM 설정을 한 문장으로 권한다(실사/AI/3D 구분과 효과음 인식이 나아진다고 설명).
- 실측(저장소 eval/RESULTS.md): agent의 그림 재확인 반영이 Gemini VLM만 켠 것보다 정확하다. Gemini는 카툰 3D 스타일의 AI 영상을 3D 렌더링으로, 화면에 그려 넣은 게임 UI를 화면 녹화로 판단하기 쉽다. 따라서 그림을 볼 수 있으면 **반드시 그림 재확인을 하고**, VLM을 켰어도 하며, VLM을 베끼지 않고 독립적으로 판단한다.
- 외부 VLM에는 당신이 대신할 수 없는 부분이 있다: 영상 클립의 움직임을 직접 보고 오디오를 듣는다. 당신이 정지 프레임만 보고 소리를 못 들으면 효과음과 목소리 출처는 그대로 "확인 필요"로 표시한다.

**VLM이 실제로 적용됐는지는 `rea-video summary`의 `VLM:` 줄 기준이다**(`breakdown.json`의 `analysis.vlm.status`에도 있음): `ok` 적용됨, `partial` 일부 샷만 결과 있음, `failed` 요청했으나 전부 호출 실패(예: 서버 503), `not_configured` 요청했으나 설정 없음, `off` 요청 안 함. `failed` / `not_configured`는 VLM을 켜지 않은 것과 같으며 보고서에 사실대로 써야 하고 "VLM 사용"이라고 쓰면 안 된다. 샷이 많으면 이 줄에 "샷 a/n개만 전송"이라고 나온다. 기본은 최대 60회 호출이고 보내지 않은 샷은 결정적 분석에만 의존한다. 전부 보게 하려면 `--max-vlm-shots N`을 붙여 다시 실행하거나 해당 샷을 그림 재확인한다.
