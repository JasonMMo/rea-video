# capsule-cinema

오픈소스 로컬 생성 파이프라인: https://github.com/JuneYaooo/capsule-cinema

## 할 수 있는 것

rea-video는 분해와 재현 계획을 맡고, capsule-cinema는 생성, 이어 붙이기, 검수를 맡는다. `rea-video remake` / `remake-run` / `assemble`이 capsule-cinema에 넘겨준다.

## 비용

- capsule-cinema 자체는 무료 오픈소스이며 로컬에 배포한다.
- 모델과 키는 사용자가 직접 설정하고, 모델 호출량에 따라 과금되며 비용은 모델 플랫폼에 지불한다.
- 생성 전에 먼저 `--dry-run`으로 호출 횟수와 비용을 사용자에게 보여 주고, 동의하면 실행한다.

## 사용자가 쓰려 할 때: 설치하고 연결해 주기

당신이 설치와 연결을 해 주어 사용자가 바로 시작할 수 있게 한다. 설치 전에 무엇을 어디서 설치하는지 분명히 말한다. 돈이 드는 일은 사용자가 결정한다. 이미 아는 것(참고 영상, 보고서, 무엇을 바꿀지)은 다시 묻지 않는다.

1. 설치되어 있지 않으면(`rea-video remake-plan`이 저장소를 찾을 수 없다고 알림): https://raw.githubusercontent.com/JuneYaooo/capsule-cinema/main/docs/install.md 를 읽고 그대로 설치한다. 설치 후 `rea-video prefs capsule_root <설치 디렉터리>`로 기록하고, `remake-run`에는 그 의존성을 설치한 Python을 쓴다(`--python`).
2. 키는 사용자가 설치 디렉터리의 `.env`에 직접 넣게 한다. 어떤 변수 이름을 채워야 하는지만 알려 주고, 키를 대화에 붙여 넣게 하지 않는다.
3. SKILL.md 「재현」에 따라 모델과 바꿀 것을 묻고 `rea-video plan`으로 계획을 낸 뒤, 아래대로 작업 생성, dry-run, 실행, 원래 타임라인에 이어 붙이기를 한다.

## 실행 방법

`prepare`는 `rea-video remake-plan`을 호출해 보고서 2부의 계획에 따라 작업과 인계 파일 `remake/handoff.json`을 만든다(한 단위의 호출마다 작업 하나, `remake/prompts.json`의 최종 프롬프트 사용). 계획 점검에 ❌가 있으면 작업을 만들지 않는다. `run`은 생성하고, `assemble`은 원본 컷 지점에 따라 각 샷으로 다시 나눠 이어 붙이고 구조를 검수한다. 계획은 실행기에 맞춰 타협하지 않는다. capsule-cinema가 아직 연결하지 않은 모델은 `remake-run`에서 오류가 나므로, 그때는 프롬프트와 `remake/refs/`의 참고 자료를 사용자에게 넘겨 해당 모델의 플랫폼에서 생성하게 한다.

생성에는 capsule-cinema의 Python 환경을 써야 한다. `rea-video remake-run` / `capsule-draft`는 `$CAPSULE_CINEMA_PYTHON` 또는 `<capsule-root>/.venv/bin/python`을 자동으로 찾으며, `--python`으로 지정할 수도 있다.

```bash
CC=$CAPSULE_CINEMA_ROOT   # capsule-cinema 저장소 경로
cd $CC
python3.12 scripts/remake_reference.py recipes /abs/out/ref                 # 먼저 맞는 레시피가 있는지 확인. 있으면 레시피대로, 없으면 아래의 일반 절차
python3.12 scripts/remake_reference.py prepare /abs/out/ref                 # 작업과 인계 파일 생성, 과금 없음
python3.12 scripts/remake_reference.py run /abs/out/ref/remake/jobs.json --dry-run   # 먼저 사용자에게 작업을 보여 줌. --only G2는 한 단위만 실행
python3.12 scripts/remake_reference.py run /abs/out/ref/remake/jobs.json    # 사용자 확인 후 실행(과금)
python3.12 scripts/remake_reference.py assemble /abs/out/ref                # 원래 타임라인에 이어 붙임 + compare.mp4 + 구조 검수
rea-video capsule-draft out/ref/breakdown.json --capsule-root $CC --capsule-name xxx [--write-capsule]
```

- jobs.json 각 작업의 `executor` 값:
  - `capsule_cinema`: 모델을 호출해 생성
  - `local_ffmpeg`: 정지 이미지를 로컬에서 재구성
  - `keep_original`: 원본 유지(코드 렌더링, 화면 녹화, 실제 소재 등)
- `user_assets`: 이 샷은 사용자가 실제 소재를 제공해야 한다. 생성 결과는 근사치일 뿐이므로 사용자에게 알린다.
- `capsule-draft`: capsule-cinema에 내장된 `tool_factory`로 분해 결과를 주입하며 capsule-cinema 코드는 바꾸지 않는다. 생성된 레시피 초안은 기본적으로 `review_required`다.
