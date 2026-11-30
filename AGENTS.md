# rea-video: Agent 안내

- 처음 사용할 때: `bash scripts/install_skill.sh`를 실행한다(CLI를 설치하고 skill을 흔한 agent 디렉터리에 링크한다. ffmpeg과 Python ≥ 3.10이 필요하다). 그다음 `rea-video --help`로 확인한다.
- 사용자가 영상을 분해하거나, 제작 방식을 판단하거나, 실사 소재에 표시하거나, 음악·음향을 분해하거나, 재현하려 할 때는 **먼저 `skills/rea-video/SKILL.md`를 읽고**, 거기 적힌 절차대로 진행하며 신뢰도가 낮은 샷은 복검한다.
- 저장소 역할 분담:
  - `skills/rea-video/`: agent가 쓰는 skill(절차 + references). 사용법만 적고 개발 문서는 넣지 않는다
  - `rea_video/`: CLI와 분해 로직. 모델 능력 지도는 `rea_video/capabilities/`에, capsule-cinema 연동 스크립트는 `rea_video/integrations/`에 있다
  - `docs/`: 사람이 읽는 문서. `docs/dev/`는 개발 문서다(평가 세트 확장, 촬영 기법 차원 추가)
  - `eval/`: 로컬 평가 세트(`eval/RESULTS.md`만 저장소에 들어간다). `tests/`: 로컬 테스트. 둘 다 .gitignore에 있어 저장소에 들어가지 않는다
- 개발 규칙:
  - 개발 환경: `pip install -e ".[ocr,dev]"` (dev에는 pytest와 jsonschema가 포함되며, 테스트와 능력 지도 검증에 필요하다)
  - 규칙을 바꾼 뒤에는 `python3 -m pytest -q`와 `rea-video eval eval/labels.yaml` / `eval/holdout*.yaml`을 실행하고, 결과를 `eval/RESULTS.md`에 반영한다
  - 능력 지도를 고친 뒤에는 `python3 scripts/validate_capabilities.py --matrix`를 실행한다
- 키는 절대 커밋하지 않는다. VLM 설정은 `--env-file`로 읽는다.
