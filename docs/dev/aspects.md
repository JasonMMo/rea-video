# 촬영법 분석 차원(aspects): 확장 방법

각 차원은 `rea_video/aspects/` 아래의 모듈 하나이며, 문제 하나의 전체 과정을 담당. 새 차원을 추가해도 파이프라인, 프롬프트, 검토 템플릿, 보고서, 평가를 고칠 필요 없음:

| 단계 | 방법 | 산출물 |
|---|---|---|
| 샷별 측정 | `measure(ctx)`: `ctx.frames`로 프레임 샘플링, `ctx.subjects`로 프레임마다 피사체(얼굴 / 선명한 영역 / 화면 중앙), `ctx.features`로 움직임과 질감 특징 | `shot.aspects.<key>.measured` |
| 이미지 질문 | `shot_fields` / `video_fields`: `Field(key, 표시 이름, 질문, prefer)` | VLM 프롬프트와 `review_answers.json`에 자동 반영 |
| 샷별 해석 | `interpret(shot)` | `shot.aspects.<key>.result` |
| 전체 요약 | `summarize(shots, b)`: `result`(평가 가능한 값), `lines`(요약 행), `fields`(측정 / VLM / 이미지 / 결론 대조표)를 반환 | `breakdown.aspects.<key>` |
| 평가 | `check(gt, summary)`, 기본적으로 `result`의 필드를 비교 | `eval/*.yaml`에 `aspects: {<key>: {<필드>: 허용 값}}` 형식으로 작성 |

`prefer="seen"`인 필드는 이미지 결론을 따른다(agent가 VLM보다 우선), `prefer="measured"`는 측정값을 따르고 이미지 결론은 나란히 표시.

현재 차원: `framing` 구도(샷 사이즈, 카메라 앵글, 구성), `camera` 카메라 위치(핸드헬드/고정, 카메라 움직임, 렌즈, 기기), `lighting` 조명(주광 방향, 조명비, 소프트/하드, 색온도, 조명 방식 + 장비, 규칙표 `SETUPS`에 행 추가 가능), `editing` 편집(리듬, 카메라 수, 점프 컷, 푸시인 컷, 호흡 구간 자르기, 삽입 비율), `format` 형식(구연 / 테이블 촬영 / 손에 들고 물건 촬영 / vlog).

새 차원: `Aspect` 하위 클래스를 작성하고, 모듈 끝에 `register(...)`를 호출하며, `aspects/__init__.py`에서 의존 순서대로 import. 다른 차원의 결과를 쓰는 차원(예: `format`이 `editing`을 사용)은 그 차원 뒤에 둘 것.
