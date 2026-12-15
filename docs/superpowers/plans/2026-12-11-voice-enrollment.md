# 목소리 등록 기반 화자 이름 붙이기 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 사람별로 목소리를 한 번 등록해 두고, 회의 중 발화(분할 조각)마다 등록된 목소리와 대조해 실명을 붙인다.

**Architecture:** 화자 임베딩(TitaNet-Large)은 기존 diar 워커(8118, `envs/nemo`)에 `POST /embed`로 올린다. 게이트웨이는 새 모듈 `server/mvp/people.py`(등록 저장·대조 규칙)와 `server/mvp/people_api.py`(등록 HTTP API)를 갖고, 기존 `resolve_speaker`가 `speaker`/`revise`를 보내기 직전에 `person`을 붙인다. 화면은 `#/people`(등록·관리)과 회의 시작 줄의 참석자 체크를 더한다.

**Tech Stack:** NeMo 3.0.0 `EncDecSpeakerLabelModel.infer_segment`, FastAPI, httpx, numpy, 브라우저 ES 모듈(`capture.js` 재사용), pytest(+asyncio auto), Playwright.

**Spec:** `docs/superpowers/specs/2026-12-11-voice-enrollment-design.md` (실행자는 반드시 함께 읽는다)

## Global Constraints

- 모든 명령은 `cd <project-root>/stt-bench`에서. 게이트웨이 파이썬 `envs/gateway/bin/python`, diar 워커 `envs/nemo/bin/python`. 패키지 설치는 `uv pip install --python <venv python>`.
- 프로세스는 `scripts/svc.sh`의 pid 파일로만 시작·종료. **`pkill -f`/`pgrep -f` 금지.** qwen_ko(8116)는 끄거나 재시작하지 않는다. diar 워커·게이트웨이 재시작은 허용(`scripts/svc.sh stop X && scripts/svc.sh start X`).
- 게이트웨이 127.0.0.1 바인딩, 인증 없음. 등록 음성·회의 녹음은 외부로 보내지 않는다.
- 임베딩 모델: `nvidia/speakerverification_en_titanet_large` → `models/spk-titanet-large/`, 192차원.
- **등록 음성 원본은 디스크에 쓰지 않는다**(임시 파일 포함). 저장은 `results/people/people.json`의 임베딩만. 삭제하면 그 사람 항목 전체가 파일에서 사라진다.
- 저장 형식: `{id, name, voices:[{set_id, clips:[[192]..], emb:[192], created_unix_ms}], created_unix_ms, updated_unix_ms}`. 대조 점수 = 그 사람 voice들의 `emb`와의 코사인 최댓값.
- 판정: 최고 ≥ `MATCH_MIN` 그리고 (최고 − 둘째) ≥ `MATCH_MARGIN` → 그 사람. 후보가 1명이면 margin 조건 없음. 오디오 < `EMBED_MIN_MS=1000` → 대조 안 함. `/embed` 한도 `EMBED_TIMEOUT_S=1.0` 넘거나 실패 → person 없음.
- 등록 품질: 클립들의 목소리 구간 합(20 ms 프레임 RMS ≥ −40 dBFS) < 6000 ms → 422로 거절. 다른 사람 voice와 유사도 ≥ `SIMILAR_WARN` → 경고(저장은 함).
- 이름 우선순위(실시간·지난 회의·내보내기·요약 공통): `person.name` > 세션 이름표 `names[S]` > `화자 n` > `미확인`; `sys` 소스는 항상 `원격`. person 이름은 이벤트에 스냅샷.
- 메시지: `{"type":"speaker", utt_id, speaker, person:{id,name,score}|null, delay_ms}`; `revise`의 각 part에 `person`. 세션 meta에 `attendees: [id..]`.
- 화면 문구(정확히): 메뉴 `사람`, 등록 버튼 `목소리 등록`, `다시 녹음`, `목소리 추가`, `삭제`, 경고 `{이름}와 목소리가 비슷해 구분이 어려울 수 있습니다`, 거절 `목소리가 충분히 녹음되지 않았습니다. 조용한 곳에서 다시 읽어 주세요`.
- 커밋 메시지 끝: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. push·merge 금지.

## Review Focus

1. **diar 워커가 임베딩 계산 중일 때 스트리밍 화자 분리가 밀림**: 둘이 같은 GPU 잠금을 쓰므로 `/embed`는 짧아야 하고 스트리밍 응답이 끊기면 안 된다 → Task 1 `test_embed_while_streaming`(live).
2. **등록 0명 / 참석자로 고른 사람이 그 사이 삭제됨**: 오류 없이 person 없음(지금 동작 그대로) → Task 4 `test_attendee_deleted_mid_meeting`, `test_no_people_no_person`.
3. **`/embed`가 느리거나 죽음**: 라벨은 제때(LABEL_WAIT 이후 +1.0 s 이내) person 없이 간다 → Task 4 `test_slow_embed_does_not_delay_label`.
4. **이름 바꾸기·삭제 후 지난 회의**: 스냅샷 이름 유지 → Task 4 `test_rename_keeps_old_snapshots`, Task 5 UI(삭제 후 지난 회의).
5. **동시에 두 탭에서 등록·삭제**: people.json이 깨지지 않음(원자적 교체) → Task 2 `test_save_is_atomic_and_reloadable`.

---

### Task 1: 화자 임베딩 모델과 `/embed`

**Files:**
- Modify: `common/registry.py` (항목 `SPK = {"name":"spk","title":"TitaNet-Large","hf":"nvidia/speakerverification_en_titanet_large","dir":"models/spk-titanet-large"}`)
- Modify: `server/diar_worker.py` (모델 로드 + `POST /embed`, docstring에 추가)
- Modify: `tests/fakes.py` (`start_fake_diar`에 `/embed`: `srv.embed_for: Callable[[int], list|None]`(입력 샘플 수 → 벡터, None이면 500), `srv.embed_delay` 초)
- Test: `tests/test_diar_worker_live.py` (live 마크)

**Interfaces:**
- Produces: `POST http://127.0.0.1:8118/embed` 본문 PCM16 mono 16 kHz → `{"emb":[192 floats, L2 정규화], "ms": float}`; 0.3 s 미만 입력은 400. `/info`에 `"spk_loaded": true`.
- Produces: fake diar `srv.embed_for`, `srv.embed_delay`, `srv.stats["embeds"]`.

- [ ] **Step 1:** 모델 받기: `envs/nemo/bin/python -c "from huggingface_hub import snapshot_download as s; s('nvidia/speakerverification_en_titanet_large', local_dir='models/spk-titanet-large')"` → `ls models/spk-titanet-large/*.nemo` 1개.
- [ ] **Step 2: live 테스트 작성** — `test_embed_same_speaker_closer`: FLEURS `MALE` 파일의 두 구간(0.5–4.5 s, 5–9 s 또는 파일 길이 안에서 겹치지 않는 두 구간)과 `FEMALE` 한 구간의 임베딩: `cos(male_a, male_b) > cos(male_a, female) + 0.15`, 길이 192. `test_embed_while_streaming`: `/ws` 스트리밍(기존 `clip` 헬퍼로 8 s)을 보내는 동안 `/embed` 5회 → 모든 `/embed` < 500 ms, 스트리밍 `spk` 프레임이 끝까지 연속(`to_ms` 이어짐). `test_embed_rejects_short`: 0.2 s → 400.
- [ ] **Step 3:** 실행 `envs/nemo/bin/python -m pytest -m live tests/test_diar_worker_live.py -k embed -v` (워커는 아직 옛 코드) → FAIL(404).
- [ ] **Step 4: 구현** — `load_spk(dir)`: `EncDecSpeakerLabelModel.restore_from(.nemo)`, eval, cuda. `/embed`: body → float32/32768 → `await asyncio.to_thread(_embed, x)`; `_embed`는 기존 `LOCK` 아래서 `MODEL_SPK.infer_segment(x)`의 emb를 numpy로, L2 정규화. 입력이 20 s를 넘으면 가운데 20 s만. `__main__`에서 Sortformer 다음에 로드.
- [ ] **Step 5:** `scripts/svc.sh stop diar && scripts/svc.sh start diar` 후 Step 3 명령 → PASS. 측정한 `ms`를 기록.
- [ ] **Step 6:** fake `/embed` 추가 + `tests/test_fakes.py`에 `test_fake_embed` (embed_for가 길이별 벡터를 돌려줌, None이면 500). `envs/gateway/bin/python -m pytest -q tests/test_fakes.py` → PASS.
- [ ] **Step 7: Commit** `feat(diar): speaker embedding endpoint (TitaNet-Large) on the diarization worker`

### Task 2: 사람 저장·대조 규칙과 등록 API

**Files:**
- Create: `server/mvp/people.py`, `server/mvp/people_api.py`
- Modify: `server/gateway.py` (`PEOPLE = PeopleStore(os.environ.get("STT_PEOPLE_DIR") or results/people)`, `async def embed(pcm) -> np.ndarray|None`, 라우터 포함)
- Modify: `tests/conftest.py` (`STT_PEOPLE_DIR`을 tmp_path로)
- Test: `tests/test_people.py`, `tests/test_people_api.py`

**Interfaces:**
- Produces (`server/mvp/people.py`):
  - 상수 `MATCH_MIN = 0.45`, `MATCH_MARGIN = 0.10`, `SIMILAR_WARN = 0.70`, `EMBED_MIN_MS = 1000`, `VOICED_MIN_MS = 6000` (앞 셋은 Task 3 측정으로 갱신)
  - `voiced_ms(pcm: np.ndarray) -> int` (20 ms 프레임, RMS ≥ −40 dBFS)
  - `unit(v) -> np.ndarray`, `make_voice(clip_embs: list[np.ndarray]) -> dict` (`set_id`, `clips`, `emb`=정규화 평균, `created_unix_ms`)
  - `class PeopleStore(root, now=time.time)`: `list() -> list[dict]`(공개용: `id,name,n_voices,created_unix_ms,updated_unix_ms`, 임베딩 없음), `get(pid) -> dict|None`, `create(name, voice) -> dict`, `replace_voices(pid, voice)`, `add_voice(pid, voice)`, `rename(pid, name)`, `delete(pid) -> bool`, `candidates(ids: list|None) -> list[dict]`(없는 id는 조용히 무시, None/빈 목록 = 전원). 저장은 임시 파일 + `os.replace`.
  - `score(emb, person) -> float` (voices 중 최댓값), `match(emb, candidates) -> dict|None` → `{"id","name","score"}`
  - `similar_to(voice_emb, people, exclude_id=None) -> list[{"name","score"}]` (≥ SIMILAR_WARN)
- Produces (`server/mvp/people_api.py`): `make_people_router(people: PeopleStore, embed: Callable[[np.ndarray], Awaitable[np.ndarray|None]]) -> APIRouter`
  - `GET /api/people` → `people.list()`
  - `POST /api/people` JSON `{"name": str(1–40자), "clips": [base64 PCM16 16 kHz, 2–5개]}` → `{"person": 공개항목, "warnings":[...]}`; 이름 빈값 400, 목소리 부족 422(`{"error": 거절 문구}`), embed 불가 503
  - `PUT /api/people/{pid}/voice?mode=replace|add` 같은 본문(이름 없음) → 같은 응답, 없는 pid 404
  - `PUT /api/people/{pid}` `{"name"}` → 공개항목; `DELETE /api/people/{pid}` → `{"deleted": true}`, 없으면 404
  - warnings 항목: `{"kind":"similar","name","score"}`, 클립끼리 최소 유사도 < 0.5면 `{"kind":"inconsistent"}`
- Produces (`server/gateway.py`): `async def embed(pcm: np.ndarray) -> np.ndarray | None` — httpx POST `/embed`, timeout `EMBED_TIMEOUT_S=1.0`, 실패·400·500이면 None. `PEOPLE` 전역.

- [ ] **Step 1: 테스트 작성** (`tests/test_people.py`): `test_match_needs_min_and_margin`(두 사람 단위벡터, 점수 0.9/0.85 → None, 0.9/0.5 → 첫째), `test_single_candidate_no_margin`, `test_score_is_max_over_voices`, `test_candidates_ignore_unknown_ids`, `test_delete_removes_embeddings_from_file`(삭제 후 파일 텍스트에 그 id·이름 없음), `test_save_is_atomic_and_reloadable`(새 인스턴스로 다시 읽어 동일), `test_public_list_has_no_embeddings`, `test_voiced_ms_counts_loud_frames`(1 s −20 dBFS 사인 + 1 s 무음 → 1000±40).
- [ ] **Step 2: API 테스트** (`tests/test_people_api.py`, `make_people_router`를 단독 FastAPI 앱 + TestClient로, embed는 테스트가 주는 async 함수): `test_create_and_list`, `test_create_rejects_too_little_voice`(무음 클립 → 422, 파일에 아무것도 안 생김), `test_similar_warning`(같은 벡터 반환 → 두 번째 등록 시 similar 경고에 첫 사람 이름), `test_replace_vs_add_voice`(replace 후 n_voices=1, add 후 2), `test_delete_404_and_ok`, `test_embed_down_503`(embed가 None), `test_no_audio_written`(요청 처리 전후로 people 디렉터리에 people.json 외 파일 없음).
- [ ] **Step 3:** `envs/gateway/bin/python -m pytest -q tests/test_people.py tests/test_people_api.py` → FAIL(import).
- [ ] **Step 4:** `people.py`, `people_api.py` 구현. 클립 base64 디코드 → int16 → `voiced_ms` 합 검사 → 클립마다 `await embed(clip)` → `make_voice`.
- [ ] **Step 5:** 같은 명령 → PASS. 게이트웨이 연결: `embed`, `PEOPLE`, `app.include_router(make_people_router(PEOPLE, embed))`; `tests/test_routes.py`에 `test_people_route_exists`(GET /api/people → 200, `[]`) 추가 후 전체 `-q` → PASS.
- [ ] **Step 6: Commit** `feat(mvp): people store, matching rule and enrollment API`

### Task 3: 등록 화면 + 첫 관문 측정 (체크포인트 — 사용자 녹음 필요)

**Files:**
- Modify: `server/static/mvp.html` (상단 메뉴에 `사람` 링크 `#/people`, `<section id="viewPeople">`), `server/static/mvp/app.js` (`#/people` 라우트)
- Create: `server/static/mvp/people.js` (등록 화면 로직)
- Create: `scripts/voice_check.py`
- Modify: `scripts/mvp_ui_test.py` (`--enroll` 단계: 가짜 마이크로 `시험자` 등록 → 목록에 표시 → 삭제)

**Interfaces:**
- Consumes: Task 2 API. `capture.js`의 `makeCtx`, `micConstraints`, `capture`.
- Produces: `people.js` export `async function enroll(name, {mode, pid}) -> {person, warnings}` (window.__people 테스트 훅), 안내 문장 3개(각 5초 분량 이상), 문장마다 "다음" 버튼으로 클립 구분.
- Produces: `scripts/voice_check.py --people results/people/people.json --solo <이름>=<세션id> [--solo ...] [--pair <세션id> ...] [--url http://127.0.0.1:8118]` → 표준출력 표 + `results/voice_check/REPORT.md`.

- [ ] **Step 1:** `mvp_ui_test.py --enroll`(가짜 마이크 `eval_media/ui_two_speakers.wav`): 이름 `시험자` 등록 → `#/people` 목록에 `시험자` → `삭제` → 목록에서 사라짐; `GET /api/people`에 없음. 실행 → FAIL(화면 없음).
- [ ] **Step 2:** 화면 구현. 녹음은 회의와 같은 `capture()` 경로, 클립을 메모리에만 두고 POST 후 버림. 결과 경고·거절 문구는 Global Constraints 그대로 표시. 목록: 이름, 등록일, voice 수, `다시 녹음`·`목소리 추가`·이름 바꾸기·`삭제`(확인창).
- [ ] **Step 3:** 게이트웨이 재시작 후 Step 1 → PASS.
- [ ] **Step 4:** `voice_check.py` 작성: people.json의 클립 임베딩으로 같은 사람/다른 사람 유사도 표; `--solo` 세션의 `mic.raw`를 저장된 final의 `start_ms..end_ms`로 잘라(1 s 이상) `/embed` → 사람별 점수; `MATCH_MIN` 0.30–0.70(0.05 간격) × `MATCH_MARGIN` 0.00–0.20(0.05 간격) 격자에서 맞음/틀림/없음 비율; "틀림 0 중 커버리지 최대" 조합과 통과 여부(커버리지 ≥ 80 %, 같은사람 최소 − 다른사람 최대 ≥ 0.15)를 출력; `--pair` 세션은 판정 결과만 줄별로 출력. 합성 데이터로 자체 점검: FLEURS 남/여 클립을 각각 "등록"(임시 people.json)·"혼자 세션"(임시 세션 폴더)으로 만들어 돌려 통과가 나오는지 확인(`tests/test_voice_check.py`, live 마크).
- [ ] **Step 5: Commit** `feat(mvp): people page (voice enrollment) and voice separability check`
- [ ] **Step 6: 체크포인트(멈춤).** 사용자에게 요청: 첫 테스트의 두 분이 회의용 노트북에서 `사람` 화면으로 각자 등록, 그리고 각자 **혼자** 30초 이상 회의 1개씩 녹음. 받은 뒤 `voice_check.py` 실행, 결과를 사용자에게 보고.
  - 통과: 고른 `MATCH_MIN`/`MATCH_MARGIN`과 측정한 다른 사람 간 최대 유사도 + 0.05를 `SIMILAR_WARN`으로 `people.py`에 반영, 커밋 `tune(mvp): matching thresholds from the first two enrolled voices`, Task 4로.
  - 불통과: Task 4 이후 진행하지 않고 보고(스펙 7절 4).

### Task 4: 회의 중 이름 붙이기 (게이트웨이)

**Files:**
- Modify: `server/gateway.py` (`people` 쿼리 → `attendees`; `resolve_speaker`에 person), `server/mvp/store.py` (`_current`가 speaker 이벤트의 `person` 적용)
- Test: `tests/test_ws_people.py`, `tests/test_store.py`

**Interfaces:**
- Consumes: `PEOPLE.candidates(ids)`, `match`, `embed`, fake diar `embed_for`/`embed_delay`.
- Produces: `speaker`/`revise` 메시지와 저장 이벤트의 `person`(Global Constraints 형태). meta `attendees`. `async def person_for(audio: np.ndarray|None, cands) -> dict|None` (gateway 내부: 길이 < EMBED_MIN_MS·후보 없음·embed None → None).

- [ ] **Step 1: 테스트 작성** (`tests/test_ws_people.py`, 기존 `diar_factory` 방식 + `PEOPLE`에 단위벡터 두 사람 직접 생성): `test_person_on_speaker_message`(embed_for → A 벡터 → `speaker` 메시지 person.name == A, 저장된 이벤트에도), `test_person_per_revise_part`(스케줄로 분할 유도, embed_for가 조각 길이별로 A/B → 조각별 이름), `test_attendees_limit_candidates`(`people=<A id>`만 → B 벡터여도 B 이름 안 나옴; meta.attendees == [A id]), `test_short_audio_no_person`(< 1 s 발화 → person null, embed 호출 0회), `test_slow_embed_does_not_delay_label`(embed_delay 3 s → speaker 메시지가 final 후 LABEL_WAIT_S + 1.5 s 이내, person null), `test_attendee_deleted_mid_meeting`(회의 중 A 삭제 → 다음 발화 person null, 오류 없음), `test_no_people_no_person`. `tests/test_store.py`: `test_speaker_event_person_applied`, `test_rename_keeps_old_snapshots`(person 스냅샷이 든 speaker 이벤트 기록 후 `PeopleStore.rename` → `SessionStore.utterances`의 person.name은 옛 이름).
- [ ] **Step 2:** `envs/gateway/bin/python -m pytest -q tests/test_ws_people.py tests/test_store.py` → FAIL.
- [ ] **Step 3:** 구현. `resolve_speaker`에서 메시지 만들기 직전: 분할이면 조각 오디오마다, 아니면 발화 전체로 `person_for`를 `asyncio.gather`로; 후보는 매 발화마다 `PEOPLE.candidates(attendees)`로 새로 읽음(삭제 반영). `sys` 소스는 대조하지 않음.
- [ ] **Step 4:** 같은 명령 → PASS, 전체 `envs/gateway/bin/python -m pytest -q` → PASS.
- [ ] **Step 5: Commit** `feat(mvp): name speakers from enrolled voices during meetings`

### Task 5: 화면·요약·내보내기에 이름

**Files:**
- Modify: `server/mvp/summary.py` (`_name`: person 우선), `server/mvp/api.py` (변경 없을 것으로 예상: `transcript_lines`가 `_name` 경유인지 확인)
- Modify: `server/static/mvp.html`, `server/static/mvp/app.js` (참석자 체크박스 줄, `people` 쿼리, `whoLabel` person 우선·사람별 고정 색, `speaker`/`revise`의 person 반영, 지난 회의 상세도 동일)
- Modify: `scripts/mvp_ui_test.py`
- Test: `tests/test_summary.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: Task 4 메시지·저장 형태, Task 2 `GET /api/people`.

- [ ] **Step 1: 테스트**: `test_summary.py::test_person_name_first`(person 있음 > names[S] > 화자 n > 미확인, sys는 원격), `test_api.py::test_export_uses_person_name`(txt 내보내기 줄에 person 이름). UI: `mvp_ui_test.py`에 단계 추가 — `ui_two_speakers.wav` 앞 화자 구간 클립으로 `시험자A` 등록(API 직접 호출, 클립은 wav에서 잘라 base64) → 참석자 체크 → 회의 → 줄에 `시험자A` 표시 → 지난 회의 상세에도 표시 → 사람 삭제 후에도 지난 회의 이름 유지.
- [ ] **Step 2:** 실행 → FAIL.
- [ ] **Step 3:** 구현. 참석자 줄: 등록 0명이면 `사람 등록` 링크만. 선택은 localStorage에 기억(다음 회의 기본값).
- [ ] **Step 4:** pytest 전체 + `node --test tests/js/stream.test.mjs` + 게이트웨이 재시작 후 `mvp_ui_test.py --wav eval_media/ui_two_speakers.wav` → 모두 PASS.
- [ ] **Step 5: Commit** `feat(mvp): show enrolled names in live view, history, export and summary`

### Task 6: 실측·문서

**Files:**
- Modify: `scripts/diar_eval.py` (`--by person`: speaker 대신 person.name으로 정확도), `scripts/mvp_eval_media.sh` (선택 인자 없음, 변경 없으면 생략)
- Modify: `results/mvp_eval/REPORT.md`, `README.md`(MVP 절에 사람 등록), `<project-root>/작업문서/05_MVP_사용법과_평가.md`

- [ ] **Step 1:** 합성 4인(`eval_media/synth/fleurs_4spk_turns.wav`, 정답 `results/mvp_eval/fleurs_4spk_turns.truth.json`): 각 화자의 다른 FLEURS 클립 3개로 등록 → `stream_client.py --diar --session ...`(참석자 4명) → `diar_eval.py --by person` 정확도·혼합 발화·라벨 지연. 기준: 이름 정확도 ≥ Sortformer 라벨 정확도(82 %), T2/T3가 서로 다른 이름으로 갈림, 라벨 지연 p50 증가 ≤ 300 ms.
- [ ] **Step 2:** 결과를 REPORT.md에 추가, 문서 갱신(등록 방법, 등록 정보 보관·삭제, 한계).
- [ ] **Step 3: Commit** `docs(mvp): voice enrollment evaluation and usage`
- [ ] **Step 4:** 사용자에게 두 분 실제 회의 1회 요청(스펙 8절 최종).
