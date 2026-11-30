# 변경이력

## 2026-11-30: 중국어 출력의 한국어화, Windows 인코딩 수정

### 바뀐 점

- **중국어를 한국어로 교체** (`rea_video/`): CLI·보고서·요약·VLM 지시문·재현 프롬프트 초안의 중국어 문구를 한국어로 바꿨습니다. `--lang zh`는 이제 한국어를 출력합니다. 영어(`--lang en`) 문구는 그대로입니다.
- **능력 지도 번역** (`rea_video/capabilities/`): 모델 YAML, `prompting.yaml`, `routing.yaml`, `primitives.yaml`, `README.md`, `MATRIX.md`.
- **입력 인식 규칙**: 중국어를 인식하는 규칙은 남기고 한국어 표현을 추가했습니다.
- **Windows(cp949) 수정**: CLI 출력에서 나던 `UnicodeEncodeError`를 막기 위해 표준 출력/오류를 재설정합니다.
- **skill 문서 번역** (`skills/rea-video/`): `SKILL.md`와 `references/` 13개 파일을 한국어로 바꿨습니다. 항목 이름은 도구가 출력하는 한국어 표기에 맞췄고, 답변 기본 언어는 한국어입니다. 플랫폼 참조 태그(`@图片`, `@视频`)만 중국어로 남겼습니다.
- **문서·설정 번역** (haiku로 번역): `docs/`의 중국어 문서, `eval/RESULTS.md`, `AGENTS.md`, `pyproject.toml`, 플러그인 설정, GitHub 이슈 양식, `scripts/install_skill.sh`, `scripts/validate_capabilities.py`. 기존 링크가 끊기지 않도록 `docs/cases.md`에는 옛 제목 ID를 앵커로 남겼습니다.
- **한글 글꼴**: 글꼴 후보에 맑은 고딕 등 한글 글꼴을 추가했습니다.
- **스크립트**: `scripts/validate_capabilities.py`가 만드는 `MATRIX.md`의 표 머리글을 한국어로 바꿨습니다. `scripts/render_flow_svg.py`도 소폭 수정했습니다.

### 의도적으로 중국어를 남긴 곳

플랫폼 참조 태그(예: `@图片1`), 중국어 입력 인식 규칙, 모델 공식 부정 프롬프트 단어 목록, 일부 카메라 용어 예시와 URL.

### 바꾸지 않은 곳

`i18n/`, 다국어판 예시 보고서와 흐름도(`*_en`, `*_ja` 등), 중국어 예시 보고서(`docs/cases/*/report.md`), 중국어 흐름도(`docs/flow/rea-flow.svg`)와 생성 스크립트(`scripts/render_flow_svg.py`).

### 알려진 문제

- 프롬프트 초안이 한국어이므로, 실제 영상 생성에는 `--lang en`을 권장합니다.
- 한국어는 글자 수가 길어 프롬프트 길이 경고가 더 자주 나올 수 있습니다.
- 소리 출처 줄에 "효과음효과음 라이브러리…"처럼 단어가 겹쳐 표시됩니다.
- 모든 샷이 영상물 원본 클립으로 판정되어도 결론 줄이 "실사인지 AI인지 확인 필요"로 나오는 사례가 있습니다(원인 미확인).

### 확인한 것

Python 파일 컴파일, `scripts/validate_capabilities.py` 통과, 오프라인(`--no-vlm`) 분해 실행. 테스트·평가 세트, VLM·음성 인식 경로는 실행하지 않았습니다.
