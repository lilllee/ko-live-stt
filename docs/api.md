# API와 WebSocket 프로토콜

게이트웨이 기본 주소는 `http://127.0.0.1:8003`이다. 인증은 없다.

## HTTP

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/` | 회의 받아쓰기 페이지 |
| GET | `/bench` | 모델 비교 페이지 |
| GET | `/api/models` | 모델 목록과 실행 여부 |
| GET | `/api/stats` | 워커별 상태 |
| POST | `/api/transcribe?model=<이름>` | 한 번에 인식. 본문은 16 kHz mono PCM Int16 원시 데이터 |
| GET / POST | `/api/llm` | LLM 후처리 상태 / 실행 |
| GET | `/api/sessions` | 회의 목록 |
| GET | `/api/sessions/{id}` | 회의 전사 |
| GET | `/api/sessions/{id}/export?fmt=txt\|md\|json` | 내보내기 |
| GET | `/api/sessions/{id}/audio/{source}.wav` | 녹음 |
| PUT | `/api/sessions/{id}/speakers` | 화자 이름 변경. 예: `{"S1":"진행자"}` |
| PUT | `/api/sessions/{id}/utterances/{utt_id}/speaker` | 한 줄의 화자를 직접 지정. 예: `{"speaker":"S3"}`, 취소는 `null` |
| POST | `/api/sessions/{id}/relabel` | 직접 지정한 줄을 예시로 나머지 줄의 화자를 다시 붙임. 사람마다 1초 이상인 줄 2개 필요 |
| DELETE | `/api/sessions/{id}/relabel` | 자동으로 붙인 화자 되돌리기 |
| POST | `/api/sessions/{id}/summary` | 요약 생성. LLM이 설정되지 않으면 503 |
| GET | `/api/mvp/status` | 회의 서비스 상태 |

## WebSocket (`/ws?model=<이름>&vad=1|0`)

- 클라이언트 → 서버: 바이너리 프레임 = 16 kHz mono PCM Int16. 텍스트 `{"type":"end"}` = 발화 종료(남은 버퍼 처리 후 final).
- 서버 → 클라이언트: `partial`(진행 중 텍스트), `final`(확정 텍스트 + `rtf`, `compute_ms`, `end_to_final_ms`),
  `speech_start` / `speech_end`(VAD), `error`.
- `vad=1`이면 게이트웨이가 Silero VAD로 발화 구간만 모델에 보내고, 무음이 `end_silence_ms`(기본 700) 이어지면
  자동으로 발화를 닫는다. `vad=0`이면 모든 오디오를 보내고 `end`를 받을 때만 닫는다.
- 가중치는 워커 시작 때 한 번만 올리고, 연결·발화마다 독립된 세션(오디오 버퍼, 디코더 캐시)을 만든다.

## 세션 프로토콜 (`/ws?...&session=<uuid>`)

기존 파라미터(`model`, `vad`, `fuse`, `terms`, `save` …)에 다음을 더한다. `session`이 없으면 예전과 똑같이 동작한다.

| 파라미터 | 뜻 |
|---|---|
| `session` | 회의 id(uuid). 같은 id로 다시 붙으면 같은 회의로 이어진다 |
| `source` | 소리 출처(`mic`, `sys`, `phone` …). 회의 하나에 여러 출처를 따로 연결한다 |
| `offset_ms` | 이 연결의 첫 샘플이 출처 스트림의 몇 ms인지(재접속 때 다시 보내는 위치) |
| `t0_unix_ms` | 스트림 0 ms의 벽시계 시각(표시용 시각 계산) |
| `diar=1` | 화자 라벨 켜기(diar 워커로 같은 오디오를 보낸다) |

- 서버 → 클라이언트 추가 메시지: `final`에 `utt_id`, `start_ms`/`end_ms`, `start_unix_ms`, `speech_end_to_final_ms`, `catchup`,
  `words`(cohere만: 띄어쓰기 단위 단어마다 `[단어, 시작ms, 끝ms]`, 발화 시작 기준);
  `commit {stream_ms}`(이 지점 앞은 저장 완료, 다시 보낼 필요 없음); `speaker {utt_id, speaker, delay_ms, split, asr_calls}`;
  `revise {utt_id, parts:[...], delay_ms, split, asr_calls}`(화자 경계에서 나눈 발화로 교체. 글자는 원래 final 그대로 —
  조각 텍스트를 따로 재인식해 쓰면 오류율이 3~5%p 나빠졌다, 2026-12-13). 자르는 방법(`split`)은 게이트웨이 환경 변수
  `STT_SPEAKER_SPLIT`: `words`(기본, final의 단어 타임스탬프와 화자 확률로 단어마다 화자를 정함, ASR 추가 호출 0) 또는
  `retx`(조각마다 재인식해 자를 위치만 찾음). 단어 시간이 없는 모델(qwen_ko 등)은 `retx`로 처리. `delay_ms`는 final이
  게이트웨이에 도착한 때부터 라벨까지; `asr_calls`는 라벨을 위해 ASR에 다시 보낸 조각 수. 재접속 시 이미 확정된 final을
  `replayed: true`로 다시 보냄.
- 클라이언트 → 서버 추가: `{"type":"gap","from_ms","to_ms"}`(120초를 넘게 끊겨 버린 구간 기록).
