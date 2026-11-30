# 사용자의 정정과 선호 기억하기

- 사용자가 어떤 샷의 판정이 틀렸다고 지적하면("이건 AI가 아니라 스톱모션이야", "이 부분은 내가 직접 찍은 소재야"): 다음을 실행한다.
  `rea-video correct out/ref --shots 3,5 --label stop_motion --note "<사용자의 원래 말>"` (`--label`에는 사용자가 말한 유형을 넣는다. 유형 이름은 `taxonomy.md` 참조: 스톱모션은 `stop_motion`, 정지 이미지 + 푸시/풀은 `still_motion`. 시간 구간은 `--start/--end`로 지정할 수 있고, `--shots all`은 전체를 뜻한다. 실제 소재 여부는 `--real yes|no`).
  결론과 보고서가 바로 바뀌고 `~/.rea-video/corrections.jsonl`에 기록된다. 이후 같은 파일을 분해하면 자동으로 적용되고, 같은 유형의 샷은 재확인 작업에서 알려 준다.
- 사용자가 장기 선호를 말하면: 매개변수에 해당하는 것은 `rea-video prefs engine kling2.1`, `prefs vlm on`, `prefs env_file <경로>`, `prefs reviewer <이름>`, `prefs capsule_root <capsule-cinema 경로>`를 쓴다. 나머지는 `rea-video prefs --note "보고서는 되도록 짧게, 재현 계획 위주로"`로 적어 둔다. 다음에 `rea-video memory`가 보여 주므로 그에 맞춰 답변을 조정한다.
- 사용자가 분명히 말한 것만 기록하고, 자신의 추측을 정정으로 쓰지 않는다. 정정은 분류 가중치를 자동으로 바꾸지 않는다. 몇 건 쌓이면 `rea-video memory --export-labels eval/user_labels.yaml`로 평가 샘플로 내보낸 뒤, 개발 규약에 따라 평가하고 규칙을 고친다(저장소 `docs/dev/evaluation.md`).
