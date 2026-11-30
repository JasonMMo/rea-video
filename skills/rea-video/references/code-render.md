# 코드로 다시 만들기

코드 렌더링, MG 모션, 일러스트 애니메이션 같은 샷은 원래 코드로 만든 것이므로 재현도 그렇게 한다. 코딩 능력이 강한 모델(Claude Opus 5.5 이상, Gemini 4 계열 등)이 분해 결과에 따라 애니메이션 코드를 직접 작성해 MP4로 렌더링하면, 수정 가능한 프로젝트가 생기고 rea-video에 내장된 `code-remake` 초안보다 원본에 가깝다.

HTML / CSS / Canvas 애니메이션을 직접 써도 되고, 기존 오픈소스 프레임워크를 참고해도 된다. 무엇을 쓸지는 사용자가 정한다.

| 프레임워크 | 무엇인가 | 비용과 조건 |
|---|---|---|
| [HyperFrames](https://github.com/heygen-com/hyperframes) | HTML 영상 프레임워크. HTML / CSS 애니메이션을 작성해 MP4로 렌더링 | 무료(Apache-2.0), 로컬 렌더링, Node.js 22 이상 필요. Studio 앱에는 별도 유료 요금제가 있으나 코드 샷만 다시 만들 때는 필요 없다 |
| [Remotion](https://www.remotion.dev) | React 컴포넌트로 영상을 작성하고 프레임별로 MP4 렌더링 | 개인과 소규모 팀은 무료, 회사에서 쓰려면 라이선스 구매 필요. Node.js 필요 |

## 설치 방법

HyperFrames, Claude Code에서:

```bash
claude plugin marketplace add heygen-com/hyperframes
claude plugin install hyperframes@hyperframes
```

다른 코딩 도우미(Codex, Cursor 등)는 `npx hyperframes skills update`를 한 번 실행한다. 설치한 뒤에는 그 skill에 따라 도우미에게 영상을 작성하게 한다.

Remotion: `npx create-video@latest`로 프로젝트를 만들고 그 안에서 도우미에게 작성하게 한다.

## 무엇을 넘겨줄까

다음을 코드를 작성하는 모델에게 넘기고 "이 리듬과 화면대로 다시 만들되 원본 픽셀은 쓰지 말 것"이라고 설명한다.

1. `video/rhythm.md`: 모든 컷 지점과 전환의 시각, 전환 유형과 길이, 샷별 키프레임(시각 + 종류: 동작 시작 / 도착, 변곡점, 요소 등장·퇴장, 구도 변화……). 각 시각 뒤의 @숫자는 원본 프레임 번호이므로 프레임 번호로 배치한다(프로젝트도 같은 프레임률을 쓴다). 반올림한 초로 배치하지 않는다. 애니메이션 키프레임은 여기에 맞춰 두고 중간은 이징에 맡긴다.
2. 샷별 키프레임 이미지 `shots/shot_XXX.jpg`와 보고서의 「코드 합성」 절: 레이아웃, 배색(색상값), 어떤 요소가 어떻게 등장하는지.
3. 소리: `stems/music.wav`를 배경음악으로 쓰거나 `video/sound.md`의 BPM과 분위기에 맞춰 다른 곡을 쓴다. 효과음 시점은 `video/sound.md`에 있다.
4. 자막과 꾸밈 글자: `packaging/timeline.json`(시각, 위치, 스타일).

일부 샷만 다시 만들 때는 샷 번호와 시간 범위를 분명히 말한다. 나머지 샷은 원본으로 자리를 채울 수 있고, 만든 클립을 `remake/mine.json`에 쓴 뒤 `rea-video remake out/ref`로 원래 타임라인에 이어 붙인다(`diy.md` 참조).
