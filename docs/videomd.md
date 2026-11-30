# VIDEO.md 분해 패키지

영상 한 편을 분해하면 두 가지 결과물을 얻는다:

- **사람이 보는 보고서**(`report.html` / `report.pdf`): 이 영상이 무엇을 다루는지, 왜 인기를 끌었는지, 어떻게 만들었는지, 그리고 어떻게 재현할지를 담는다.
- **모델과 프로그램이 읽는 분해 패키지**(`VIDEO.md` + `video/`): 같은 결론을 고정된 형식으로 한 디렉터리에 담는다. agent가 질문에 답하거나 하위 프로젝트가 재현 작업을 생성할 때 이 패키지를 읽는다.

각 스킬에는 `SKILL.md`가 있고, 각 영상에는 `VIDEO.md`가 있다. VIDEO.md는 공개 형식으로, 규격, 설계 방향, 연동 및 생성 가이드, 검증기는 모두 [videomd/videomd](https://github.com/videomd/videomd)([중국어판](https://videomd.github.io/videomd/zh/))에 있으며 그 내용이 기준이다. 이 페이지는 rea-video가 생성한 분해 패키지에 무엇이 들어 있는지만 설명한다.

## 단계별 읽기

1. **카드**(`VIDEO.md` 머리말, 수백 토큰): 이 영상이 무엇을 다루는지, 어떻게 만들었는지, 얼마나 확실한지.
2. **개요와 지도**(`VIDEO.md` 본문, 약 1–2k 토큰): 결론, 서사 흐름, 재현 개요, 불확실한 지점. 지도는 파일당 한 줄이며 형식은 `경로 | 약 토큰 | 내용 · 읽는 시점`이다.
3. **타임라인**(`video/timeline.md`): 한 줄에 샷 하나씩 기록한다. 키 이름에 `~`가 붙은 것은 추론이고, 붙지 않은 것은 화면에서 보이거나 측정된 값이다.
4. **샷 파일**(`video/shots/<번호>.md`)과 스크린샷: 특정 샷을 검증할 때만 연다.

같은 3분짜리 내레이션 영상의 경우, 개요까지 읽으면 약 2k 토큰, 타임라인까지 더하면 약 4k 토큰이며, 전체 데이터인 `breakdown.json`은 약 19만 토큰이다.

## rea-video가 패키지에 담는 내용

| 파일 | 내용 |
|---|---|
| `VIDEO.md` | 카드에는 `made_mix`(길이 기준 제작 방식 비율), `confidence`, `readers`(도구 / 이미지 분석 모델 / agent / 사람), `source.sha256`이 들어간다. 본문은 결론, 다루는 내용, 서사 흐름, 재현 개요, 확보해야 할 실제 소재, 불확실한 지점, 지도다 |
| `video/timeline.md` | `story` 서사 역할 · `seen` 화면 · `act` 연기 · `camera` 카메라 움직임 · `overlay` 오버레이 · `made~` 제작 방식 · `material~` 소재 출처 · `remake` 재현 경로 · `flag` 재검토 필요 |
| `video/content.md` | 내용과 구조, 서사 흐름, 대사 |
| `video/cast.md` | 배역, 장면, 소품 |
| `video/sound.md` | 목소리, BGM, 효과음, 박자와 출처 |
| `video/rhythm.md` | 리듬과 키프레임: 분당 컷 수, 샷 길이, 화면 변화 곡선(0.5초마다 한 자리 숫자), 컷 지점과 전환의 시간 및 길이(각 시간대에 원본 프레임 번호 @N 표기, survey에서 확인한 경우 뒤에 어디로 전환되었는지 적는다), 샷별 키프레임(시간 + 종류: 첫 프레임, 동작 시작 / 도달, 전환점, 요소 등장·퇴장, 구도 변화, 표정 정점, 전환 중간……) |
| `video/moments.md` | 특별한 순간(마술 폭로, 반전, 클라이맥스, 실수 노출): 한 줄에 하나씩, 유형, 변화가 일어난 순간의 시간, 초기 상태 / 수법 / 변화 / 반응 네 개의 키프레임, 무슨 일이 일어났는지, 클립과 폭로 영상 경로를 적고, 다음 줄에는 해설 단계(* 는 핵심 단계)와 보이는 것 / 추측한 것 / 왜 눈치채지 못했는지를 적는다. 아직 찾지 못했다면 찾는 방법을 적는다 |
| `video/look.md` | 실사 샷의 프레이밍, 카메라 위치, 조명, 편집 및 장비(실사 샷이 있을 때) |
| `video/packaging.md` | 자막, 화려한 글자, 스티커, PIP(화면 속 화면)의 시간과 스타일 |
| `video/remake.md` | 재현 방안: 생성 단위, 촬영 세션, 코드 합성, 준비할 실제 소재, 연기와 감정 |
| `video/shots/<번호>.md` | 샷별 `inferred`(제작 방식, 확률, 차선책, 판정자, 실제 소재 유무), `flags`, `keyframes`(시간과 종류), `frames`. 본문은 보이는 것, 추론과 근거, 프롬프트다 |
| `breakdown.json`, `shots/`, `stems/`, `sfx/`, `packaging/`, `frames/`(코드 렌더링 샷이 있을 때만 생성), `storyboard.jpg`, `audio.png` | 전체 데이터와 미디어 파일. 모두 지도에 나열되어 있다 |

내용이 없는 주제 파일은 생성하지 않는다.

## 명령

```bash
rea-video decompose ref.mp4 -o out/ref      # 분해할 때 분해 패키지도 함께 생성
rea-video videomd out/ref                   # breakdown.json에서 분해 패키지를 다시 생성
rea-video videomd out/ref --check           # VIDEO.md 규격에 따라 검증(videomd 패키지 사용)
```

```python
import videomd
pkg = videomd.read("out/ref")   # {"card", "map", "timeline", "shots"}
```
