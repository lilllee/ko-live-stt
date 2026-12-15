# 인계 메모 (2026-12-10, Claude → Codex)

## 끝난 것
- 새 후보 3종 추가, 전체 벤치 완료: `cohere`(8115), `qwen_ko`(8116, `scripts/convert_qwen_orig_to_hf.py`로 변환), `nemotron_nemo`(8117, NeMo 3.0.0 cache-aware, 스트림 간 배치).
- 결과는 `results/{cohere,qwen_ko,nemotron_nemo}/`에 있고 `results/REPORT.md`도 재생성함(`envs/gateway/bin/python bench/make_report.py`).
- `README.md` 추가 후보 절과 `results/CONCLUSION.md` 갱신함(이전본은 `results/CONCLUSION_v1_5models.md`).

- Codex가 `qwen_ko` 전체 재디코딩 벤치를 완료했다. 정확도 226문장, 지연은 동시 1·2·4·8·16·32스트림에서 각각 32문장, 모두 오류 0건. 원시 전사에서 다시 계산한 공백 제외 CER은 3.65%, 1스트림 final p50/p95는 1093/1622 ms, 스트림당 RTF는 0.312. 결과는 `results/qwen_ko/stream_full_*`에 있다.
- `results/REPORT.md`와 `results/summary.json`을 재생성하고 `results/CONCLUSION.md` 요약표·추천 및 `README.md`에 실측값을 반영했다.
- 워커 8개를 재기동했다. 게이트웨이(8003)의 모델 목록과 WebSocket을 통해 각 워커에서 동일한 FLEURS 음성의 최종 전사가 돌아오는 것을 확인했다. 현재 Qwen과 qwen_ko의 final 모드는 서비스 기본값인 `prefix`다.

## 남은 것

사용자의 “가나다라” 재녹음을 받으면 같은 음성에 대해 모델별 용어 힌트 유무를 비교한다. 재녹음은 아직 전달되지 않았다.

## 주의
- `pkill -f`, 또는 grep으로 찾은 pid를 kill하는 방식은 금지. 패턴이 자기 셸과 일치하면 셸까지 죽는다(exit 144). 프로세스는 `scripts/svc.sh`의 pid 파일로 다룬다.
- NeMo 엔진은 3.0.0의 언어 프롬프트 누락 버그를 `engines/nemotron_nemo.py`의 `_patch_prompt`로 우회 중.
- 수치는 측정값만 쓴다. 모델 카드 주장치와 섞지 말 것.
