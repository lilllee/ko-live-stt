# Granola식 실시간 받아쓰기 MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 회의 테이블 위 노트북 한 대로 여러 명의 말을 실시간 받아 적고(화자 라벨 포함), 끊김에 강하게 서버에 저장하며, 회의 후 LLM 요약을 만드는 웹 MVP.

**Architecture:** 기존 FastAPI 게이트웨이(`server/gateway.py`)에 세션 저장·재접속·지연 측정·화자 라벨을 더한다. 새 로직은 `server/mvp/` 패키지의 작은 모듈로 분리하고 게이트웨이는 연결만 한다. 화자 분리는 NeMo 환경의 새 워커 `server/diar_worker.py`(Streaming Sortformer, 8118)가 맡는다. 화면은 새 `server/static/mvp.html` + ES 모듈이며, 기존 벤치 UI는 `/bench`로 옮기고 내용은 건드리지 않는다.

**Tech Stack:** Python 3 (FastAPI 0.166, websockets 17, numpy, soundfile, onnxruntime), NeMo 3.0.0 (`SortformerEncLabelModel`), 브라우저 ES 모듈(AudioWorklet), node 24 `node:test`, pytest + pytest-asyncio, PyAV(`av`, 미디어 디코드·리샘플), Playwright(UI 점검).

**Spec:** `docs/superpowers/specs/2026-12-11-granola-mvp-design.md` (실행자는 반드시 함께 읽는다)

## Global Constraints

- 모든 명령은 `cd <project-root>/stt-bench`에서. 게이트웨이 파이썬은 `envs/gateway/bin/python`, 화자 워커는 `envs/nemo/bin/python`. 패키지 설치는 `uv pip install --python <venv python> ...` (venv에 pip 없음).
- 프로세스는 `scripts/svc.sh`의 pid 파일로만 시작·종료한다. **`pkill -f`/`pgrep -f` 금지**(셸이 죽는다).
- 서버는 127.0.0.1에만 바인딩한다. 인증 없음, tailnet으로만 노출.
- qwen_ko 워커(8116)는 다른 작업과 공유 중이다. 개발 중에도 끄거나 재시작하지 않는다. 게이트웨이 재시작은 `scripts/svc.sh stop gateway && scripts/svc.sh start gateway`로만 한다.
- 화자 워커 포트 **8118**, 모델 `nvidia/diar_streaming_sortformer_4spk-v2`를 `models/diar-sortformer-4spk-v2/`에. 최대 4명, 프레임 80 ms, 활동 임계값 0.5.
- 스트리밍 설정 시작값(저지연 1.04 s): `chunk_len=6, chunk_right_context=7, fifo_len=188, spkcache_update_period=144, spkcache_len=188` — 모델 카드와 설치된 NeMo 소스로 이름·값을 확인하고 다르면 카드 값을 따른다.
- 기존 `/ws`·`/api/transcribe`·`/api/llm` 동작은 **`session` 파라미터가 없으면 지금과 바이트 단위로 같은 메시지 필드 집합**을 유지한다(벤치 스크립트 호환).
- 화면 문구(정확히): `이 페이지의 회의 기록은 사내 tailnet 구성원 모두가 볼 수 있습니다` / `혼잡: 텍스트가 늦게 나올 수 있습니다` / `재연결 중… (N초 분량 보관 중)` / `화면이 꺼진 동안은 받아 적지 못했습니다` / `자동 생성, 전사 오류가 반영될 수 있음` / `녹음 중`.
- 값: 재전송 버퍼 120 s, 백오프 `500 ms × 1.3^(n−1)` 최대 10 s·5 s 유지 시 초기화, 중복 판정 겹침 ≥ 50 %, 화자 경계 분할 기준 다른 화자 연속 ≥ 400 ms, 분할 재전사 제한 2.0 s, 라벨 대기 한도 3.0 s, 혼잡 기준 워커당 동시 연결 > 6, 녹음 보관 14일(오디오만 삭제), 요약 청크 12000자.
- 장비 시간대가 UTC−9다. 저장 시각은 Unix ms, 폴더 이름의 시각만 장비 로컬 시각.

## Review Focus

1. **게이트웨이가 재시작된 뒤의 재접속**: 메모리 상태가 없어도 디스크의 transcript로 중복을 막아야 한다 → Task 2 `test_dedup_survives_new_store_instance`.
2. **한 세션에 마이크와 시스템 오디오 두 출처**: 중복 판정·재전송은 출처별이어야 하고 서로를 지우면 안 된다 → Task 2 `test_dedup_is_per_source`, Task 5 `test_two_sources_one_session`.
3. **화자 워커가 꺼져 있거나 도중에 죽음**: 텍스트는 계속 나오고 `speaker`는 `null`/메시지 없음 → Task 7 `test_text_flows_without_diar_worker`.
4. **iOS 화면 잠금 등으로 120초 넘게 끊김**: 버퍼가 넘치면 누락 구간을 기록하고 계속 동작 → Task 9 `ResendBuffer overflow reports gap`, Task 5 `test_gap_event_is_stored`.
5. **1시간 회의 요약**: 전사가 12000자를 넘으면 나눠 요약 후 합쳐야 한다 → Task 8 `test_summarize_chunks_long_transcript`.
(덤) 세션 ID로 경로 탈출(`../`) 시도 → Task 2 `test_rejects_bad_session_id`.

---

### Task 1: 저장소 기준선과 테스트 기반

이 폴더는 git 저장소가 아니다. 리뷰·되돌리기를 위해 로컬 git을 만든다(원격 없음).

**Files:**
- Create: `.gitignore`, `tests/__init__.py`, `tests/conftest.py`, `tests/fakes.py`, `pytest.ini`

**Interfaces:**
- Produces (`tests/fakes.py`):
  - `start_fake_asr(port: int) -> FakeServer` — FastAPI 앱을 uvicorn으로 별도 스레드에서 띄움(실제 워커처럼 **한 포트에 WS와 HTTP**). WS `/ws`: `ready` 전송, 바이너리 누적, `{"type":"end"}`마다 `{"type":"final","utt":k,"text":f"u{k} {n}ms","audio_ms":n,"finalize_ms":1,"compute_ms":1,"rtf":0.01}`(n = 받은 오디오 ms). HTTP `POST /transcribe`: `{"text": f"part {ms}ms"}`, `GET /info`: `{"title":"fake"}`. `FakeServer.stop()`.
  - `start_fake_diar(port: int, schedule: Callable[[int], int|None]) -> FakeServer` — 같은 방식. 받은 오디오 80 ms마다 `schedule(frame_start_ms)`의 화자 인덱스로 one-hot 확률(나머지 0.0, None이면 전부 0)을 만들어 `{"type":"spk","from_ms","to_ms","probs"}`를 320 ms 분량마다 보냄. 받은 총 샘플 수를 `received_samples`로 노출.
  - fixture `gateway_app(monkeypatch, tmp_path)` — 빈 포트에 가짜 ASR을 띄우고 `common.registry.MODELS["fake_asr"]`를 추가, `STT_SESSIONS_DIR=tmp_path`로 `server.gateway`를 다시 import해 `app` 반환. (diar 포트 주입은 Task 7 테스트가 `common.registry.DIAR["port"]`를 patch.)

- [ ] **Step 1:** `.gitignore`에 `envs/ models/ results/ logs/ run/ backups/ data/ third_party/ __pycache__/ *.pyc node_modules/` 작성. `git init && git add -A && git commit -m "chore: baseline before MVP"` (attribution 줄 포함).
- [ ] **Step 2:** `uv pip install --python envs/gateway/bin/python pytest pytest-asyncio av playwright` 실행. 확인: `envs/gateway/bin/python -c "import pytest, av, playwright"` 출력 없음.
- [ ] **Step 3:** `pytest.ini`(`asyncio_mode = auto`, `testpaths = tests`), `tests/fakes.py`, `tests/conftest.py` 작성. 가짜 서버 자체 테스트 `tests/test_fakes.py::test_fake_asr_final`(연결→PCM 1초→end→final text `"u0 1000ms"`).
- [ ] **Step 4:** `envs/gateway/bin/python -m pytest -q` → 1 passed.
- [ ] **Step 5:** Commit `test: add pytest harness and fake workers`.

### Task 2: 세션 저장소 `server/mvp/store.py`

**Files:**
- Create: `server/mvp/__init__.py`, `server/mvp/store.py`, `tests/test_store.py`

**Interfaces:**
- Produces:
  - `SESSION_ID_RE = r"^[0-9a-fA-F-]{8,64}$"`; 맞지 않으면 `ValueError`.
  - `class SessionStore(root: str, now: Callable[[], float] = time.time)`. 생성 시 `root/*/meta.json`을 읽어 id→폴더 색인.
  - `open(session_id: str, meta: dict) -> str` — 없으면 `root/<YYYYMMDD_HHMMSS>_<id[:8]>/` 생성, `meta.json`(id, `created_unix_ms`, 전달된 meta 병합). 있으면 meta 병합만(`created_unix_ms` 유지). 폴더 이름 반환.
  - `append_final(session_id, rec: dict) -> bool` — rec 필수 키 `utt_id, source, start_ms, end_ms, text`(+선택 `start_unix_ms, end_unix_ms, raw_text, dropped, guard, fusion, speech_end_to_final_ms, end_to_final_ms, voiced_db, speaker`). 같은 source의 유지된 final과 겹침이 짧은 쪽 길이의 50 % 이상이면 `False`(기록 안 함). 아니면 `transcript.jsonl`에 `{"type":"final",...}` append+flush 후 `True`.
  - `append_event(session_id, ev: dict) -> None` — `{"type":"gap"|"reconnect"|"speaker"|"revise", ...}` append.
  - `finals_since(session_id, source, from_ms: int) -> list[dict]` — 해당 source에서 `end_ms > from_ms`인 현재 final(revise 반영).
  - `utterances(session_id) -> list[dict]` — final에 revise(원본을 parts로 교체, 원본은 `revised_from`)와 speaker 이벤트 반영, 빈 text 제외, `start_unix_ms`(없으면 `start_ms`) 순.
  - `list() -> list[dict]` — `{id, dir, created_unix_ms, duration_ms, n_utts, preview}` 최신순. preview = 첫 발화 40자.
  - `meta(session_id) -> dict`, `update_meta(session_id, patch: dict) -> dict`.
  - `write_audio(session_id, source, offset_samples: int, pcm: np.ndarray) -> None` — `<source>.raw`(s16le 16 kHz)에 `os.pwrite`로 `offset_samples*2` 위치에 기록(구멍은 0).
  - `audio_wav(session_id, source) -> bytes` — WAV 헤더 + raw.
  - `purge_audio(max_age_days: float = 14) -> int` — `created_unix_ms`가 기준보다 오래된 세션의 `*.raw` 삭제, 삭제 수 반환. transcript·meta는 남김.
  - `save_summary(session_id, md: str, info: dict)` / `summary(session_id) -> str|None` — `summary.md` + meta `summary` 필드.

- [ ] **Step 1: 실패하는 테스트 작성** (`tests/test_store.py`):
  - `test_open_creates_dir_and_meta` — 폴더 이름이 `_<id[:8]>`로 끝나고 meta의 id 일치.
  - `test_rejects_bad_session_id` — `"../etc"`, `"a/b"`, `""`에 `ValueError`.
  - `test_append_and_dedup` — `(0,2000)` 저장 True, `(800,2600)` False(겹침 1200/1800 ≥ 50 %), `(1900,4000)` True(겹침 100).
  - `test_dedup_is_per_source` — mic `(0,2000)` 후 sys `(0,2000)` True.
  - `test_dedup_survives_new_store_instance` — 같은 root로 새 `SessionStore` 만든 뒤 같은 구간 False.
  - `test_revise_and_speaker_resolution` — final u1 후 `append_event(revise, utt_id=u1, parts=[p1,p2])`, `append_event(speaker, utt_id=p2, speaker="S2")` → `utterances()`가 p1,p2 순, p2.speaker=="S2", u1 없음.
  - `test_finals_since` — end 1000/3000/5000 중 `from_ms=2500` → 3000, 5000.
  - `test_write_audio_with_gap` — offset 0에 1600샘플, offset 3200에 1600샘플 → raw 길이 4800샘플, 1600~3199는 0.
  - `test_purge_audio_keeps_transcript` — `now`를 15일 뒤로 바꾼 store에서 purge → 1, `.raw` 없음, `transcript.jsonl` 있음.
- [ ] **Step 2:** `envs/gateway/bin/python -m pytest tests/test_store.py -q` → FAIL(import error).
- [ ] **Step 3:** `server/mvp/store.py` 구현. 동시성: 게이트웨이는 단일 이벤트 루프라 락 불필요, 파일은 매 기록 후 flush. 메모리 색인(세션별 source→[(start,end)])은 첫 접근 때 transcript에서 재구성.
- [ ] **Step 4:** 같은 명령 → all passed.
- [ ] **Step 5:** Commit `feat(mvp): session store with dedup, revisions, audio and retention`.

### Task 3: 화자 타임라인 `server/mvp/speakers.py`

**Files:**
- Create: `server/mvp/speakers.py`, `tests/test_speakers.py`

**Interfaces:**
- Produces: `class SpeakerTimeline(frame_ms: int = 80, threshold: float = 0.5)`
  - `add(from_ms: int, probs: list[list[float]]) -> None` — 프레임 i는 `from_ms + i*frame_ms`.
  - `covered_ms: int` — 받은 마지막 프레임의 끝.
  - `speaker_at(ms: int) -> int|None` — 그 프레임에서 확률 ≥ threshold 중 최댓값의 인덱스.
  - `label(start_ms: int, end_ms: int) -> str|None` — 구간에서 가장 많이 말한 화자 `"S{i+1}"`, 없으면 None.
  - `change_points(start_ms: int, end_ms: int, min_run_ms: int = 400) -> list[int]` — 구간 안에서 직전 확정 화자와 다른 화자가 `min_run_ms` 이상 연속(None 프레임은 건너뜀)하면 그 run의 시작 ms를 경계로. 첫 화자 run이 `min_run_ms` 미만이면 경계로 치지 않는다.

- [ ] **Step 1: 테스트** — `test_label_majority`(S1 10프레임, S2 3프레임 → "S1"), `test_label_none_when_silent`, `test_change_point_detected`(0–1600 S1, 1600–2400 S2 → `[1600]`), `test_short_interjection_ignored`(S1 중 S2 240 ms → `[]`), `test_three_turns`(S1 800, S2 800, S1 800 → `[800, 1600]`), `test_covered_ms`.
- [ ] **Step 2:** pytest → FAIL. **Step 3:** 구현. **Step 4:** PASS.
- [ ] **Step 5:** Commit `feat(mvp): speaker timeline with majority label and change points`.

### Task 4: 엔드포인터 확장(오프셋, 말 끝 시각, commit 위치)

**Files:**
- Modify: `server/gateway.py` (`Endpointer`, 122–179행 부근)
- Test: `tests/test_endpointer.py`

**Interfaces:**
- Produces:
  - `Endpointer(..., start_pos: int = 0)` — `self.pos`를 `start_pos`에서 시작.
  - `push(pcm, t_arrival: float | None = None)` — 유성 프레임마다 `self.last_voiced_t = t_arrival`(None이면 `time.perf_counter()`), `self.last_voiced_pos = 프레임 끝 위치`.
  - `commit_pos() -> int` — 발화 중이면 현재 발화 시작 위치(프리롤 포함), 아니면 `self.pos - len(self.pre)*FRAME`(프리롤로 쓰일 수 있는 오디오 보존). 0 미만이면 `start_pos`.
  - `utt_start_pos: int` — `start` 이벤트 시 기록.

- [ ] **Step 1: 테스트** — 합성 신호(무음 1 s + 1 kHz 사인 −20 dBFS 1.5 s + 무음 1.5 s; Silero가 사인을 말로 안 볼 수 있으므로 `common/warmup_ko.npy` 실제 음성을 사용):
  - `test_start_pos_offsets_positions` — `start_pos=16000*5`이면 첫 `start` 이벤트 pos ≥ 80000.
  - `test_last_voiced_tracks_arrival` — 청크마다 `t_arrival=i`를 주고 `end` 후 `last_voiced_t`가 마지막 유성 청크 번호.
  - `test_commit_pos_inside_and_outside_utterance` — 발화 중 `commit_pos()==utt_start_pos`, 종료 후 `commit_pos() >= utt_start_pos`.
- [ ] **Step 2:** FAIL. **Step 3:** 구현(기존 기본값 동작 불변). **Step 4:** PASS + `envs/gateway/bin/python -m pytest -q` 전체 PASS.
- [ ] **Step 5:** Commit `feat(gateway): endpointer offset, voiced arrival time, commit position`.

### Task 5: 게이트웨이 세션 프로토콜(저장, commit, 재접속, 지연)

**Files:**
- Create: `server/mvp/live.py`
- Modify: `server/gateway.py` (`ws_proxy`, 모듈 상단 docstring에 파라미터·메시지 추가)
- Test: `tests/test_ws_session.py`

**Interfaces:**
- Consumes: `SessionStore`(Task 2), `Endpointer` 확장(Task 4).
- Produces:
  - 전역 `STORE = SessionStore(os.environ.get("STT_SESSIONS_DIR", ROOT/results/sessions))`.
  - `server/mvp/live.py`: `class LiveStream`(session, source, `timeline: SpeakerTimeline`, `diar_ws`, `diar_sent_samples: int`, `last_seen: float`), `LIVE: dict[tuple[str,str], LiveStream]`, `get_live(session, source) -> LiveStream`, `async def reap_live(ttl_s=120)`(끊긴 지 120 s 지난 것 정리). Task 7이 diar 부분을 채운다.
  - 전역 `UPSTREAM_OPEN: collections.Counter` — 모델별 열린 워커 연결 수(+1 연결, −1 종료).
  - `/ws` 추가 파라미터 `session, source(기본 "mic"), t0_unix_ms, offset_ms(기본 0)`. `session`이 있을 때만:
    - `STORE.open(session, {model, fuse, terms, sources+=[source], client})`, 재접속(offset_ms>0)이면 `append_event({"type":"reconnect","source","offset_ms","t":now_ms})`.
    - 연결 직후 `STORE.finals_since(session, source, offset_ms)`를 `{"type":"final", ..., "replayed": true}`로 먼저 전송.
    - final에 `utt_id=f"{source}-{start_ms}"`, `source`, `start_ms`, `end_ms`(스트림 ms, offset 포함), `start_unix_ms/end_unix_ms`(t0 있으면), `speech_end_to_final_ms`(= 전송 직전 `perf_counter` − 그 발화의 `last_voiced_t`, ms, 소수 1자리; catchup이면 None), `catchup: bool`을 붙인다.
    - `STORE.append_final` False면 클라이언트로 보내지 않는다. 버린 발화(`dropped`)도 저장(표시는 안 함).
    - `{"type":"commit","stream_ms": ep.commit_pos()*1000//SR}` — final 전송 직후, 그리고 발화 밖에서 마지막 commit 후 1 s 이상 지났을 때.
    - 클라이언트 텍스트 `{"type":"live"}` 수신 시 그 시점 `recv` 위치를 `live_pos`로; 끝 위치 < live_pos인 발화는 `catchup=True`.
    - 클라이언트 텍스트 `{"type":"gap","from_ms","to_ms"}` → `append_event`.
    - `save=1`이면 원본 PCM을 `STORE.write_audio(session, source, recv_pos, pcm)`로(기존 `results/recordings` 저장은 하지 않음).
  - `session`이 없으면 기존 경로 그대로.

- [ ] **Step 1: 테스트**(Task 1 fixture, 실제 음성 `common/warmup_ko.npy`를 2회 이어 붙이고 사이 1.5 s 무음):
  - `test_no_session_unchanged` — session 없이 연결 시 final 키 집합이 변경 전과 같음(변경 전 키 목록을 테스트에 상수로 고정: `type, utt, text, audio_ms, finalize_ms, compute_ms, rtf, stream_ms, end_to_final_ms, voiced_ms, voiced_db`).
  - `test_session_final_fields_and_store` — final에 `utt_id, start_ms, end_ms, speech_end_to_final_ms`가 있고 `speech_end_to_final_ms ≥ 600`(무음 대기 포함), store에 2개 기록.
  - `test_commit_messages_monotonic` — commit stream_ms가 줄지 않음.
  - `test_resume_replays_and_dedups` — 첫 연결에서 final 1개 받은 직후 끊고, `offset_ms=0`으로 재접속해 전체를 다시 보냄 → 첫 메시지들 중 `replayed:true` final 1개, 이후 새 final 중 같은 구간은 오지 않음, store 총 2개.
  - `test_two_sources_one_session` — mic, sys 동시 연결 → store에 source별 각각 기록.
  - `test_gap_event_is_stored` — `{"type":"gap","from_ms":0,"to_ms":5000}` 전송 → transcript에 gap 이벤트.
- [ ] **Step 2:** FAIL. **Step 3:** 구현. `ws_proxy`가 길어지므로 세션 처리 헬퍼(`session_hooks(...)` 등)는 `server/mvp/live.py`에 두고 gateway는 호출만. **Step 4:** 전체 pytest PASS.
- [ ] **Step 5: 회귀(실제 워커)** — 게이트웨이 재시작 후 `envs/gateway/bin/python scripts/fuse_ws_test.py results/recordings/20261210_221029_qwen_ko_stream.wav qwen_ko cohere`가 변경 전과 같은 형식으로 끝까지 돈다.
- [ ] **Step 6:** Commit `feat(gateway): session persistence, commit/resume protocol, speech-end latency`.

### Task 6: 화자 분리 워커 `server/diar_worker.py`

**Files:**
- Create: `server/diar_worker.py`, `tests/test_diar_worker_live.py`(실제 모델, `-m live` 마커)
- Modify: `common/registry.py`(`DIAR = {"name":"diar","port":8118,"env":"nemo","dir":"models/diar-sortformer-4spk-v2","hf":"nvidia/diar_streaming_sortformer_4spk-v2"}` — ASR `MODELS`에는 넣지 않는다: 모델 목록 UI에 뜨면 안 됨), `scripts/svc.sh`(`diar` 이름: 포트 8118, 실행 `envs/nemo/bin/python server/diar_worker.py`; `ALL`에 추가), `pytest.ini`(`markers = live`)

**Interfaces:**
- Produces: WebSocket `ws://127.0.0.1:8118/ws`
  - client → 바이너리 PCM16 mono 16 kHz 연속 스트림(무음 포함), `{"type":"end"}`(남은 것 flush).
  - worker → `{"type":"ready","frame_ms":80,"max_speakers":4,"latency_ms":<설정 계산값>}`, `{"type":"spk","from_ms":int,"to_ms":int,"probs":[[p1,p2,p3,p4],...]}`(연결 기준 스트림 ms, 연속·겹침 없음).
  - HTTP `GET /info`(svc.sh 기동 확인용).
- 연결마다 스트리밍 상태(spkcache, fifo) 독립. 추론은 `forward_streaming_step`을 청크(`chunk_len` 프레임 + 오른쪽 문맥) 단위로 호출. 여러 연결은 한 스레드에서 순서대로 처리해도 됨(MVP 1~3명).

- [ ] **Step 1:** `hf download nvidia/diar_streaming_sortformer_4spk-v2 --local-dir models/diar-sortformer-4spk-v2` (회선 4.8 MB/s; 진행 없으면 중단 후 재시도). 모델 카드의 스트리밍 설정 표와 `envs/nemo` NeMo 소스의 `forward_streaming_step` 시그니처를 읽고 Global Constraints 값과 대조해 docstring에 적는다.
- [ ] **Step 2: live 테스트** — `test_two_speaker_file`: 두 화자 음성(FLEURS 다른 화자 클립 2개를 `nemotron-asr` 데이터에서 읽기 전용으로 가져와 A 4 s + B 4 s + A 4 s로 이어 붙임)을 실시간보다 빠르게 보내고, 결과 프레임에서 0–4 s 다수 화자 ≠ 4–8 s 다수 화자, 8–12 s 다수 화자 == 0–4 s 다수 화자. 마지막 spk의 `to_ms`가 오디오 길이 ±200 ms.
- [ ] **Step 3:** 구현. **Step 4:** `scripts/svc.sh start diar` → "diar up on 127.0.0.1:8118", `envs/gateway/bin/python -m pytest -m live tests/test_diar_worker_live.py -q` PASS. 실시간 입력 시 청크 도착→spk 전송 지연을 로그로 남겨 1.04 s 근처인지 기록.
- [ ] **Step 5:** Commit `feat(diar): streaming Sortformer worker on 8118`.

### Task 7: 게이트웨이 화자 라벨과 화자 경계 분할

**Files:**
- Modify: `server/mvp/live.py`, `server/gateway.py`
- Test: `tests/test_ws_speakers.py`

**Interfaces:**
- Consumes: `SpeakerTimeline`(Task 3), `LiveStream`(Task 5), diar 프로토콜(Task 6), 워커 `POST /transcribe`.
- Produces:
  - `/ws` 파라미터 `diar=1`(session 필요). `LiveStream`이 diar 연결을 소유하고 클라이언트 재접속 사이에도 유지. 클라이언트 오디오 중 `diar_sent_samples` 이후 부분만 diar로 보냄(재전송분 중복 방지). diar로는 **게인 후** 연속 스트림(VAD로 자르지 않음).
  - diar 연결 실패·종료 시 경고 로그 1회, 이후 라벨 없이 진행(텍스트 경로 영향 없음).
  - 게이트웨이는 발화별 게인 후 오디오를 `utt_id`로 메모리에 보관(최근 20개).
  - final 전송 후 비동기 `resolve_speaker(utt)`: `timeline.covered_ms ≥ end_ms`까지 최대 3.0 s 대기 →
    - `change_points`가 있으면 오디오를 경계에서 나눠 ASR 워커 `/transcribe`로 동시에 보내고(`asyncio.wait_for(..., 2.0)`), 각 조각에 `guard_text` 적용, 빈 조각 제외 →
      `{"type":"revise","utt_id","parts":[{"utt_id":f"{source}-{start_ms}","text","speaker","start_ms","end_ms","start_unix_ms","end_unix_ms"}]}` 전송 + `STORE.append_event(revise)`.
    - 아니면(또는 분할 실패·시간 초과) `{"type":"speaker","utt_id","speaker": label|None,"delay_ms"}` 전송 + `append_event(speaker)`(delay_ms = final 전송→이 메시지 전송).
  - revise 이벤트에도 `delay_ms`를 기록.

- [ ] **Step 1: 테스트**(Task 1의 가짜 ASR, `DIAR["port"]`를 patch한 가짜 diar):
  - `test_speaker_label_after_final` — schedule이 항상 0 → final 후 `speaker` 메시지 `"S1"`, `delay_ms` < 3000.
  - `test_revise_on_speaker_change` — 발화 중간(시작+1200 ms)부터 화자 1 → `revise` 1개, parts 2개, speakers `["S1","S2"]`, parts[1].start_ms == 경계 ± 80.
  - `test_text_flows_without_diar_worker` — diar 포트에 아무도 없음 → final 정상, `speaker` 메시지는 `null` 라벨로 3 s 안에 도착.
  - `test_diar_not_resent_on_reconnect` — 재접속 후 가짜 diar가 받은 총 샘플 수 == 오디오 길이(중복 없음).
- [ ] **Step 2:** FAIL. **Step 3:** 구현. **Step 4:** 전체 pytest PASS.
- [ ] **Step 5:** Commit `feat(gateway): live speaker labels and speaker-change split via diar worker`.

### Task 8: 세션 HTTP API, 요약, 보관 정리, 혼잡 상태

**Files:**
- Create: `server/mvp/summary.py`, `server/mvp/api.py`(APIRouter), `tests/test_api.py`, `tests/test_summary.py`
- Modify: `server/gateway.py`(라우터 포함, `llm_chat` 헬퍼 추출, startup 태스크)

**Interfaces:**
- Produces:
  - `gateway.llm_chat(system: str, user: str, max_tokens: int = 2048, timeout: float = 180) -> str` — 기존 `llm_run`의 호출부를 추출(동작 동일, `llm_run`이 이를 사용).
  - `summary.transcript_for_llm(utts: list[dict], names: dict[str,str]) -> str` — 줄 형식 `[HH:MM:SS] 이름: 텍스트`(시각은 `start_unix_ms`를 `Asia/Seoul`로; 이름은 names[speaker] → `화자 n` → source가 sys면 `원격`).
  - `summary.SUMMARY_PROMPT` — 섹션 `## 요약`, `## 결정 사항`, `## 할 일`(담당자·기한이 언급됐으면 표시), "음성 인식 결과라 오류가 섞여 있을 수 있음", "녹취에 없는 내용은 쓰지 말 것, 없으면 '없음'".
  - `async summary.summarize(chat: Callable[[str,str], Awaitable[str]], transcript: str, max_chars: int = 12000) -> str` — 넘으면 줄 경계로 나눠 부분 요약 후 `SUMMARY_PROMPT`로 다시 합침.
  - 라우트:
    - `GET /api/sessions` → `STORE.list()`
    - `GET /api/sessions/{id}` → `{meta, utterances, summary}`
    - `GET /api/sessions/{id}/export?fmt=txt|md|json` → 다운로드(`Content-Disposition`), txt/md 줄 형식은 `transcript_for_llm`과 같고 md는 요약을 앞에.
    - `PUT /api/sessions/{id}/speakers` body `{"S1":"김대리"}` → meta `speakers` 병합(빈 문자열이면 삭제).
    - `GET /api/sessions/{id}/audio/{source}.wav` → `STORE.audio_wav`(없으면 404).
    - `POST /api/sessions/{id}/summary` → 요약 생성·저장 `{text, model, ms}`; `STT_LLM_URL`이 비면 503.
    - `GET /api/mvp/status` → `{"conns": dict(UPSTREAM_OPEN), "busy": any(v > 6), "llm": bool(LLM_URL)}`.
  - startup: `STORE.purge_audio(14)` 즉시 + 24 h마다; `reap_live` 루프.

- [ ] **Step 1: 테스트**
  - `test_summarize_chunks_long_transcript` — 가짜 chat이 호출 수를 세고 `"부분"`을 반환; 30000자 전사 → 호출 ≥ 4(부분 3 + 합치기 1), 12000자 미만 → 1.
  - `test_transcript_for_llm_names` — names `{"S1":"김대리"}` → `김대리:`, S2 → `화자 2:`, sys → `원격:`.
  - `test_list_get_export`(TestClient, store에 직접 기록) — txt에 `김대리:` 포함, md는 `## 요약`으로 시작(요약 저장 시).
  - `test_put_speakers` / `test_audio_wav_404` / `test_status_busy`(Counter에 qwen_ko 7 → busy True) / `test_summary_503_without_llm`.
- [ ] **Step 2:** FAIL. **Step 3:** 구현. **Step 4:** PASS.
- [ ] **Step 5:** Commit `feat(mvp): sessions API, export, summary, retention, busy status`.

### Task 9: MVP 웹 화면

**Files:**
- Create: `server/static/mvp.html`, `server/static/mvp/capture.js`, `server/static/mvp/stream.js`, `server/static/mvp/app.js`, `tests/js/stream.test.mjs`, `scripts/mvp_ui_test.py`
- Modify: `server/gateway.py`(라우트: `GET /` → `mvp.html`, `GET /bench` → 기존 `index.html`, `app.mount("/static", StaticFiles(server/static))`)

**Interfaces:**
- Consumes: Task 5·7·8의 메시지와 API.
- Produces (`stream.js`, ES 모듈, node에서 import 가능 — DOM 접근 금지):
  - `class ResendBuffer(maxMs = 120000, sr = 16000)`: `push(int16Array)`, `commit(ms)`, `get startMs`, `get endMs`, `slice(fromMs) -> Int16Array`, `takeGaps() -> [{from_ms,to_ms}]`(넘쳐서 버린 구간).
  - `class Backoff(minMs = 500, factor = 1.3, maxMs = 10000, stableMs = 5000)`: `next() -> ms`, `opened(tMs)`, `closed(tMs)`(열린 시간이 stableMs 이상이면 카운터 0).
  - `class SourceStream({url, source, session, t0UnixMs, onMessage, onState})`: `start()`, `pushAudio(int16)`, `stop()`(→ `{"type":"end"}`, 재접속 안 함). 예상치 못한 close → Backoff로 재접속, `offset_ms = buffer.startMs`, onopen에서 `buffer.slice(startMs)`를 1 s 단위로 동기 전송 후 `{"type":"live"}`, 이후 실시간. `commit` 메시지마다 `buffer.commit`. gap이 생기면 `{"type":"gap",...}` 전송.
- `capture.js`: `index.html`의 `Resampler`, `toInt16`, `makeCtx`, `micConstraints`를 옮긴 사본(벤치 UI는 수정하지 않으므로 의도적 중복).
- `app.js`(화면, 스펙 6.5 스케치대로): 세션 ID `crypto.randomUUID()`; 마이크 스트림은 `source=mic&diar=1&save=1&model=qwen_ko`; "원격 참석자 소리도" 체크 시 `getDisplayMedia` → `source=sys&diar=0`. 발화 Map(`utt_id` 키) — `replayed` final은 이미 있으면 무시, `revise`는 원 요소를 parts로 교체, `speaker`는 점·이름 갱신. 화자 이름 클릭 → `prompt` → `PUT speakers`. 정지 → 마지막 final 후 `POST summary` → 요약 패널. 해시 라우트 `#/sessions`, `#/s/<id>`(목록·전사·요약·내보내기). 상단 공개 안내, `녹음 중`, 연결 상태·`말끝→텍스트` p50, 10 s마다 `/api/mvp/status`로 혼잡 문구. `visibilitychange`로 숨김→표시 전환 시 `화면이 꺼진 동안은 받아 적지 못했습니다` 회색 줄.
- 고급 설정(접힘): 모델 선택(`/api/models`의 up인 것), 융합 체크(`fuse=cohere`), 용어 힌트, 녹음 저장 체크(기본 켬). 마이크 처리는 기본(AEC+NS+AGC 켬) 고정.

- [ ] **Step 1: JS 테스트**(`node --test tests/js/`):
  - `ResendBuffer keeps since commit` — 3 s push, commit(1000) → startMs 1000, slice(1000) 길이 32000.
  - `ResendBuffer overflow reports gap` — maxMs 1000에 1500 ms push → startMs 500, takeGaps `[{from_ms:0,to_ms:500}]`.
  - `Backoff sequence and reset` — next 500, 650, 845 …, 최대 10000; opened(0)/closed(6000) 후 next 500.
- [ ] **Step 2:** FAIL → **Step 3:** `stream.js` 구현 → **Step 4:** PASS.
- [ ] **Step 5:** `mvp.html`/`app.js`/`capture.js`와 라우트 구현. `curl -s 127.0.0.1:8003/bench | grep -c "<title>"` = 1, `curl -s 127.0.0.1:8003/ | grep -c "회의 시작"` ≥ 1 (게이트웨이 재시작 후).
- [ ] **Step 6: UI 점검** — `scripts/mvp_ui_test.py --wav <두 화자 wav>`: `ui_test.py`와 같은 방식(Chromium 가짜 마이크)으로 `/` 열기 → 회의 시작 → 15 s → final ≥ 2개, 화자 점 표시 ≥ 1개 → 페이지에서 `ws.close()`를 강제로 1회 호출해 재접속 문구가 뜨고 사라짐 → 정지 → 요약 패널에 `## 요약` 또는 LLM 없으면 버튼 숨김 → `#/sessions`에 방금 세션. 스크린샷 `results/mvp_ui_test/*.png`. 실행: `envs/gateway/bin/python scripts/mvp_ui_test.py --wav ...` PASS 출력.
- [ ] **Step 7:** Commit `feat(mvp): meeting page with reconnect buffer, speakers, summary, history`.

### Task 10: CLI 클라이언트와 평가 도구, 문서

**Files:**
- Create: `scripts/stream_client.py`, `scripts/to_wav16k.py`, `scripts/diar_offline_ref.py`(nemo env), `scripts/diar_eval.py`, `tests/test_stream_client.py`, `작업문서/05_MVP_사용법과_평가.md`(경로: `<project-root>/작업문서/`)
- Modify: `README.md`(MVP 절), `<project-root>/작업문서/README.md`(목록에 05 추가)

**Interfaces:**
- `scripts/stream_client.py <media> [--url ws://127.0.0.1:8003/ws] [--model qwen_ko] [--source phone] [--session ID] [--diar] [--drop-at SEC] [--speed 1.0]` — `av`로 아무 미디어나 16 kHz mono로 디코드, 100 ms 청크를 실시간×speed로 전송, Python판 ResendBuffer/Backoff(JS와 같은 상수)로 재접속, 끝에 `{"type":"end"}`. 종료 시 JSON 요약 출력: `{"session","n_finals","n_revise","speech_end_to_final_ms":{"p50","p95"},"label_delay_ms":{"p50","p95"},"reconnects"}`.
- `scripts/to_wav16k.py <in> <out.wav>` — `av` 디코드 → 16 kHz mono PCM16.
- `scripts/diar_offline_ref.py <wav> <out.json>` — `SortformerEncLabelModel.diarize`(비스트리밍)로 `[{start_ms,end_ms,speaker}]`.
- `scripts/diar_eval.py <session_id> <ref.json> [--out results/mvp_eval/<name>.json]` — 지표: (a) 발화 라벨 일치율(발화 구간에서 기준의 다수 화자와 비교, 라벨 대응은 최대 4!의 순열 중 최적), (b) 섞인 채 남은 발화 수(기준에서 2명 이상이 각각 ≥ 400 ms), (c) 라벨 지연 p50/p95(speaker/revise 이벤트의 delay_ms), (d) speech_end_to_final_ms p50/p95(catchup 제외).

- [ ] **Step 1: 테스트** — `test_drop_and_resume_no_duplicates`(가짜 워커로 게이트웨이 실행, `common/warmup_ko.npy` 3회+무음 오디오를 `--drop-at 2.5 --speed 4`로 → 끊지 않은 실행과 final 개수 같음, store에 중복 구간 없음), `test_label_accuracy_mapping`(diar_eval의 매핑 함수: 기준 A,B,A / 예측 S2,S1,S2 → 1.0).
- [ ] **Step 2:** FAIL → **Step 3:** 구현 → **Step 4:** PASS.
- [ ] **Step 5: 실제 워커 측정** — 실제 녹음 `results/recordings/20261210_221139_qwen_ko_stream.wav`로 (기본, `--drop-at 10`, `fuse=cohere`) 3회 실행해 `speech_end_to_final_ms` p50/p95와 중복·누락을 `results/mvp_eval/latency.json`에 기록. 끊긴 실행의 전체 텍스트 CER 차이 ≤ 2 %p 확인(`common/textnorm.py` 사용).
- [ ] **Step 6: 유튜브 평가(사용자가 파일 제공)** — 사용자가 `data/youtube/`에 3~4명 대화 영상 3~5개를 넣으면: `to_wav16k` → `diar_offline_ref` → `stream_client --diar` → `diar_eval`. 결과표를 `results/mvp_eval/REPORT.md`에. 파일이 아직 없으면 이 단계는 "사용자 대기"로 보고한다(합성 2화자 FLEURS 이어붙이기로 같은 파이프라인이 도는지만 먼저 확인).
- [ ] **Step 7: 문서** — README MVP 절(주소, 파라미터, 메시지, `svc.sh start diar`, 운영 규칙: 시범 기간 qwen_ko·diar·gateway 끄지 않기, 녹음 14일, 공개 범위), `작업문서/05_...md`(사용법, 평가 방법·결과, 남은 일), 작업문서 README 목록 갱신.
- [ ] **Step 8:** Commit `feat(mvp): stream client, diarization eval tools, docs`.

---

## 실행 순서와 의존

1 → 2, 3, 4(서로 독립) → 5 → 6(5와 병렬 가능) → 7 → 8 → 9 → 10. 실기기 확인(아이폰 Safari, 데스크톱 Chrome 화면 공유, Wi-Fi 끄고 켜기)과 유튜브 파일 제공은 사용자 몫으로 마지막에 요청한다.
