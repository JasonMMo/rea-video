# capsule-cinema 연동

`remake`, `remake-run`, `assemble`은 `<capsule-root>/scripts/remake_reference.py`를 호출하고, `capsule-draft`는 **capsule-cinema 자체 Python 환경**에서 `rea_video/integrations/to_capsule.py`를 실행한다(해당 `.env`를 읽는다). 인터프리터는 `--python` > `$CAPSULE_CINEMA_PYTHON` > `<capsule-root>/.venv/bin/python` 순서로 찾는다. rea-video 자체는 numpy/opencv/pillow/pyyaml만 의존한다.

```bash
CC=~/code/github/capsule-cinema          # capsule-cinema 저장소

# 1) 분해(VLM 사용을 권장하며, capsule-cinema의 Gemini 설정을 재사용)
rea-video --env-file $CC/.env decompose ref.mp4 -o out/ref --vlm

# 2a) 캡슐 초안 생성(capsule-cinema 코드는 수정하지 않음. tool_factory를 통해 rea-video의 분해 결과를 주입)
rea-video capsule-draft out/ref/breakdown.json \
    --capsule-root $CC --capsule-name my_ref_remake            # --write-capsule을 추가해야 capsules/에 저장됨

# 2b) 재현: 의도와 모델에 따라 방안 작성 → 생성 작업 → capsule-cinema로 생성 → 원래 타임라인대로 이어 붙여 비교 영상 출력
rea-video plan out/ref --model seedance-2.5               # out/ref/remake/intent.yaml을 읽음. 최종 프롬프트는 remake/prompts.json에 저장
rea-video remake-plan out/ref/breakdown.json --capsule-root $CC
rea-video remake-run out/ref/remake/jobs.json --dry-run   # 먼저 작업 확인
rea-video remake-run out/ref/remake/jobs.json             # 실제 호출(비용 발생)
rea-video assemble out/ref/breakdown.json out/ref/remake/results.json
```

- 생성된 샷: 생성 단위의 호출마다 작업 하나를 만들며, 입력 방식은 방안을 따른다(원본 영상 참조 / 샷마다 원본 키프레임 한 장 / 첫·끝 프레임 / 텍스트만). 프롬프트는 `remake/prompts.json`의 최종본을 사용한다. 방안 검사에 오류가 있으면 작업을 만들지 않는다.
- 정지 이미지 줌·팬, 정지 프레임: 모델을 호출하지 않으며, `assemble`이 측정된 확대/이동 파라미터로 로컬에서 재구성한다.
- 코드 렌더링, 화면 녹화 샷: 기본적으로 원본을 유지(`keep_original`)한다. 재구성하려면 보고서의 텍스트 트랙·레이아웃에 따라 Remotion으로 구현한다.
- 일부만 실행: `remake-run ... --only G2`(생성 단위), 또는 `--only 2,5` / `--only shot_002`(해당 샷이 포함된 단위). 영상이 생성되지 않은 샷이 있으면 명령은 0이 아닌 코드로 종료되며, 실패 상세는 results.json에 있다.
- capsule-cinema가 기본 경로(`~/code/github/capsule-cinema`)에 없으면 `rea-video prefs capsule_root <경로>`로 한 번 설정하거나, 매번 `--capsule-root`를 붙인다. `remake-run`은 `remake-plan`과 같은 경로를 써야 하며, jobs.json에 기록된 경로와 맞지 않으면 실행을 거부한다.
