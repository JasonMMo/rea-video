# 능력 지도(Capability Map)

> 모델은 rea-video의 "명령어 집합"입니다. 영상 하나를 역설계한다는 것은 각 샷을 "현재 모델 능력에서 가장 통제하기 쉬운 생성 호출이나 코드 렌더 묶음"으로 되돌려 추론하는 일입니다.
> 여기는 그 명령어 집합의 설명서입니다: 데이터화되어 있고, 검증할 수 있으며, 검증 날짜가 있고, 유효 기간이 지납니다.

사람이 읽는 전체 표는 [MATRIX.md](MATRIX.md)이며 스크립트가 자동 생성합니다.

## 3계층 구조

```
signals(샷 특징, 분해 시 감지)
   │  routing.yaml
   ▼
primitives(업체에 의존하지 않는 능력 원시 요소)  ◄── primitives.yaml
   │  models/*.yaml의 primitives 필드
   ▼
models(구체적 모델 / 도구, 한계·가격·라이선스·출처 포함)
```

- **primitives.yaml**: 원시 요소 43개로 분석, 이미지, 영상, 인물 구동, 3D, 오디오, 코드 렌더, 후반을 다루며 검증 지표 16개가 더 있습니다. 라우팅은 원시 요소만 인식하므로 업체를 바꿔도 규칙을 고칠 필요가 없습니다.
- **models/*.yaml**: 모델마다 항목 하나, 종류별 파일:
  - `video`: 영상 생성과 편집
  - `character`: 동작 전이, 디지털 휴먼, 립 재더빙, 가상 피팅
  - `image`: 이미지
  - `audio`: 오디오
  - `threed`: 3D 생성
  - `analysis`: 분해에 쓰는 VLM과 결정적 도구
  - `render-post`: 코드 렌더, 합성, 업스케일, 프레임 보간
- **prompting.yaml**: 모델별 프롬프트 작성법과 키프레임 요구 사항, 모델 id로 색인:
  - 구조, 언어, 길이, 멀티 샷과 시간 쓰는 법, 참조 소재 지칭법, 대사와 소리, 원하지 않는 내용 쓰는 법, 카메라 움직임, 첫 프레임 / 첫·끝 프레임 모드에서 쓸 것, 프레임 이미지 요구 사항, 자동 재작성 스위치, 알려진 문제
  - `basis`는 주요 출처를, `unverified`는 확인하지 못했거나 출처끼리 모순되는 부분을 나열합니다; 앞부분의 `keyframes`는 모든 모델에 공통인 키프레임 방법
  - 보기: `rea-video models <id>`; 재현 계획이 어느 모델 기준이면 그 모델의 작성법을 함께 담습니다
- **routing.yaml**: 다음 부분으로 구성
  - 신호 정의
  - 2단계 분할 규칙(편집 샷 → 생성 단위 → 레이어)
  - 화면 라우팅 R01–R16, 오디오 라우팅 A01–A05, 후반 라우팅
  - 비용 전략, 확인 지점, 프롬프트 규율

## 모델 항목 필드

| 필드 | 설명 |
|---|---|
| `id` | 전역 고유, 소문자와 하이픈 |
| `status` | `ga` / `preview` / `limited` / `deprecated` / `shutdown`; 라우터는 shutdown을 건너뜀 |
| `access` | `app` / `api` / `api-aggregator` / `open-weights` |
| `primitives` | 지원하는 원시 요소 |
| `limits` | 길이, 해상도, 참조 수, 키프레임 수 등의 한계; `exclusive_inputs`는 한 요청에 함께 넣을 수 없는 입력 묶음(예: 첫·끝 프레임과 참조 이미지)을 나열하며 재현 계획은 이에 따라 생성 단위마다 모드 하나를 고름 |
| `cost.usd_per_s` | 상대 비용, 라우팅 정렬과 예산 추정에 사용 |
| `license` | `commercial: true / false / conditional`과 설명; `regions_excluded`는 지역 제한 |
| `verified.basis` | 신뢰도 높은 순: `probe`(자체 실측) > `user`(사용자 실측) > `vendor`(공식) > `third-party`(제3자) > `knowledge`(상식 또는 학습 지식) |
| `confidence` | `high` / `medium` / `low` |
| `probe_scores` | 프로브 테스트 점수, 예약 필드이며 프로브가 자동 기록 |

## 유지 절차

1. **모델 추가·갱신**: 해당 `models/*.yaml`을 편집하고 출처 링크와 `verified.date`를 적습니다; 영상 모델은 `prompting.yaml`에도 프롬프트 작성법을 추가합니다.
2. **검증**: `python3 scripts/validate_capabilities.py --matrix`를 실행합니다. 스크립트가 schema, 참조 무결성, "선호 모델이 그 원시 요소를 실제로 지원하는지", 원시 요소 공백, 만료 항목(90일 초과)을 검사합니다.
3. **사용자 실측 결론**(예: "GPT Image 2.5의 중국어 글자가 가장 좋다"): `strengths`에 쓰고 `basis`를 `user`로 표시합니다.
4. **모델 종료**: `status`를 `shutdown`으로 바꾸고 항목은 남기되 라우팅 규칙에서는 제거합니다.
5. **프로브(P1)**: 원시 요소마다 작은 테스트 묶음(`primitives.yaml`의 `probe` 필드)을 두고 새 모델이 나오면 자동 실행해 점수를 `probe_scores`에 기록하며, 라우팅 정렬이 이를 우선 참고합니다.

## 알려진 보완 과제

- 많은 항목의 출시 월과 세부 사양은 제3자 정리 자료에서 온 것이라 `medium`이나 `low`로 표시했으며 프로브나 공식 문서로 재확인해야 합니다.
- 몇몇 모델은 MiniMax H3를 재학습한 버전(Pika H3 Flex, HeyGen Video 1, Utopai X, P-Video-2-Pro)이라 라이선스를 H3 라이선스와 함께 확인해야 합니다.
- 다음 모델은 공식 프롬프트 작성법이 공개되지 않아 `prompting.yaml`에 아직 없습니다: HappyHorse 1.0, SkyReels V4, Grok Imagine Video 1.5 Lite, Utopai X, P-Video-2-Pro, Higgsfield Genjutsu.
- 소문만 있고 공식 페이지가 없는 것은 수록하지 않았습니다: Veo 3.2 / 4, Gemini Omni Pro, Runway Gen-5, Luma Ray 4, Hunyuan Video 2.0, Midjourney Video V2.
- 아직 수록하지 않음: Jimeng 이미지, Kolors, Jianying / CapCut의 디지털 휴먼과 내보내기 기능, Chanjing·Shanjian 같은 중국 내수 디지털 휴먼 도구(모델 수준의 출시 정보를 찾지 못함).
