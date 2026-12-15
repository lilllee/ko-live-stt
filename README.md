# stt-bench — 한국어 Realtime STT 비교 환경 (DGX Spark / GB10)

오픈 웨이트 STT 모델 5종을 같은 장비, 같은 음성, 같은 채점 규칙으로 비교하고, 아이폰 Safari에서
마이크로 바로 써볼 수 있게 한 테스트 환경이다. 외부 유료 API는 쓰지 않는다(전부 로컬 추론).

기존 Nemotron 테스트 폴더(`<project-root>/nemotron-asr`)는 읽기만 한다. 가중치와 평가 음성은
심볼릭 링크(`models/nemotron-3.5-asr-streaming-0.6b`, `data`)로 참조한다.

## 구성

```
common/    textnorm.py  채점 규칙(정규화 N1~N6, CER 4종)      data.py  FLEURS 로더      registry.py  모델 목록·포트
engines/   base.py      공통 엔진/세션 인터페이스            nemotron / qwen / whisper / voxtral / vibevoice / cohere / nemotron_nemo
server/    worker.py    모델 1개 = 프로세스 1개 (FastAPI + WebSocket, 127.0.0.1:8110~8117)
           gateway.py   단일 진입점: 웹 UI, 모델 선택, VAD 발화 종료 감지, 워커 프록시 (127.0.0.1:8003)
           static/index.html   아이폰용 반응형 UI
bench/     offline_bench.py  stream_bench.py  make_report.py
scripts/   setup_envs.sh  svc.sh  run_bench.sh
envs/      모델별 venv (nemotron, qwen, whisper, voxtral, vibevoice, cohere, nemo) + gateway
models/    가중치          results/  측정 결과 원본(JSONL)과 요약         logs/
```

| 모델 | Hugging Face | venv | 포트 | 스트리밍 |
|---|---|---|---|---|
| Nemotron 3.5 ASR Streaming 0.6B | nvidia/nemotron-3.5-asr-streaming-0.6b | nemotron (transformers 5.27) | 8110 | 네이티브 |
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B-hf | qwen (transformers 5.27) | 8111 | 유사(재인식 + prefix 고정) |
| Whisper Large V3 | openai/whisper-large-v3 | whisper (transformers 5.27) | 8112 | 유사(재인식) |
| Voxtral Mini 4B Realtime 2602 | mistralai/Voxtral-Mini-4B-Realtime-2602 | voxtral (transformers 5.27 + mistral-common) | 8113 | 네이티브 |
| VibeVoice-ASR-Streaming-7B | microsoft/VibeVoice-ASR-Streaming-7B | vibevoice (공식 repo, transformers 4.x) | 8114 | 네이티브 |
| Cohere Transcribe 2.0 (2B) | CohereLabs/cohere-transcribe-2.0 | cohere (transformers 5.27) | 8115 | 유사(재인식) |
| Qwen3-ASR-1.7B-ko (TeamUNIVA 한국어 파인튜닝) | TeamUNIVA/qwen3_asr_1.7b_ko → `scripts/convert_qwen_orig_to_hf.py` | qwen (공유) | 8116 | 유사(재인식 + prefix 고정) |
| Nemotron 3.5 ASR Streaming 0.6B (NeMo 런타임) | nvidia/nemotron-3.5-asr-streaming-0.6b 의 `.nemo` | nemo (nemo-toolkit 3.0) | 8117 | 네이티브 (전 스트림 공유 배치) |

"네이티브"는 모델 자체가 청크 단위로 상태를 이어가며 디코딩한다는 뜻이고, "유사"는 오프라인 모델을
일정 주기로 발화 전체에 다시 돌리는 방식이다. 결과표에서 둘을 항상 구분해 적는다.

## 설치

```bash
scripts/setup_envs.sh                    # 모델별 venv 생성 (torch 2.13.0+cu130, aarch64)
hf download Qwen/Qwen3-ASR-1.7B-hf --local-dir models/qwen3-asr-1.7b-hf
hf download openai/whisper-large-v3 --local-dir models/whisper-large-v3 --include "*.json" --include "model.safetensors" --include "*.txt"
hf download mistralai/Voxtral-Mini-4B-Realtime-2602 --local-dir models/voxtral-mini-4b-realtime --exclude "consolidated.safetensors"
hf download microsoft/VibeVoice-ASR-Streaming-7B --local-dir models/vibevoice-asr-streaming-7b
# 2026-12-10 추가 후보
hf download CohereLabs/cohere-transcribe-2.0 --local-dir models/cohere-transcribe-2.0
hf download TeamUNIVA/qwen3_asr_1.7b_ko --local-dir models/qwen3-asr-1.7b-ko-orig
envs/qwen/bin/python scripts/convert_qwen_orig_to_hf.py models/qwen3-asr-1.7b-ko-orig models/qwen3-asr-1.7b-ko-hf --base models/qwen3-asr-1.7b-hf
hf download nvidia/nemotron-3.5-asr-streaming-0.6b nemotron-3.5-asr-streaming-0.6b.nemo --local-dir models/nemotron-nemo
```

## 서버 실행

```bash
scripts/svc.sh start all        # 워커 5개 + 게이트웨이. 일부만: scripts/svc.sh start nemotron qwen gateway
scripts/svc.sh status
scripts/svc.sh stop all
```

워커와 게이트웨이는 모두 `127.0.0.1`에만 바인딩한다. 서버에 인증이 없으므로 공용 인터넷에 열지 않는다.
아이폰에서는 Tailscale로 연다(HTTPS/WSS, tailnet 구성원만 접근):

```bash
sudo tailscale serve --bg --https=8003 http://127.0.0.1:8003     # 이 장비에는 이미 등록돼 있음
# 접속: https://<tailnet-host>:8003/
```

### WebSocket 프로토콜 (`/ws?model=<이름>&vad=1|0`)

- 클라이언트 → 서버: 바이너리 프레임 = 16 kHz mono PCM Int16. 텍스트 `{"type":"end"}` = 발화 종료(남은 버퍼 처리 후 final).
- 서버 → 클라이언트: `partial`(진행 중 텍스트), `final`(확정 텍스트 + `rtf`, `compute_ms`, `end_to_final_ms`),
  `speech_start` / `speech_end`(VAD), `error`.
- `vad=1`이면 게이트웨이가 Silero VAD로 발화 구간만 모델에 보내고, 무음이 `end_silence_ms`(기본 700) 이어지면
  자동으로 발화를 닫는다. `vad=0`이면 모든 오디오를 보내고 `end`를 받을 때만 닫는다.
- 가중치는 워커 시작 때 한 번만 올리고, 연결·발화마다 독립된 세션(오디오 버퍼, 디코더 캐시)을 만든다.

## 벤치마크

```bash
scripts/run_bench.sh nemotron qwen whisper voxtral vibevoice     # 모델을 하나씩만 GPU에 올려 순서대로 측정
envs/gateway/bin/python bench/make_report.py                    # results/REPORT.md, results/summary.json 생성
```

측정 방법

- **오프라인** (`bench/offline_bench.py`): 발화 전체를 한 번에 입력. 워밍업 3회 후 226문장, 배치 1.
  매 추론 앞뒤로 `torch.cuda.synchronize()`를 호출해 GPU 비동기 실행 때문에 시간이 짧게 찍히지 않게 한다.
- **스트리밍 정확도** (`stream_bench.py --mode accuracy`): 실제 WebSocket 워커에 226문장을 보낸다.
  빠르게 전송하되 `det=1`로 실시간 스트림과 같은 횟수·같은 경계에서 디코딩하게 한다.
- **실시간 지연** (`--mode latency --conc N`): 100 ms 프레임을 실시간 속도로 전송, 동시 스트림 N개(연결 N개), 32문장.
  - 첫 partial = 첫 오디오 프레임 전송 → 첫 partial 수신
  - 발화 종료→final = `end` 전송 → final 수신
  - 텍스트 지연 = partial 수신 시점에 (이미 보낸 오디오 위치 − 그 partial이 반영한 오디오 위치).
    서버 처리 지연만 잡는다. 모델 고유 지연(lookahead, 재인식 주기)은 여기에 더해진다.
- **메모리**: torch 최대 할당/예약, 프로세스 RSS, nvidia-smi 프로세스 사용량, 시스템 사용량 증가분.
  GB10은 CPU·GPU 통합 메모리라 GPU 할당도 시스템 메모리에서 나간다.

채점 규칙은 `common/textnorm.py` 맨 위 주석에 전부 적혀 있다. CER 4종:

| 이름 | 내용 |
|---|---|
| raw | 정규화 없음(공백·문장부호·숫자 표기 차이 모두 오류) |
| nopunct | NFKC + 소문자 + 문장부호 제거 + 공백 제거, 숫자는 그대로 |
| norm | 정규화 N1~N6(숫자를 한자어 읽기로 변환 등), 공백 유지 |
| norm_nospace | norm에서 공백 제거 |

숫자 정규화(N4)는 아라비아 숫자를 한자어 읽기로 바꾼다(1767 → 천칠백육십칠, 3.5 → 삼점오).
고유어 읽기(한 시, 두 개)는 만들지 않는다. 기준문이 "1시"이고 모델이 "한 시"라고 쓰면 오류로 남는다.

원본 결과는 `results/<모델>/offline.jsonl`, `stream_*.jsonl`에 문장별 가설 원문과 함께 그대로 남는다.

## 추가 사항 (2026-12-10)

- 결과: `results/REPORT.md`(자동 생성 표), `results/CONCLUSION.md`(요약·장단점·추천·한계).
- Qwen final 방식: `QWEN_FINAL=prefix`(기본, 빠른 final) / `QWEN_FINAL=full`(전체 재디코딩). 두 방식 측정은 `scripts/run_qwen_variants.sh`.
  방어 로직 이전/느슨한 상한 결과는 `results/qwen/v1_no_length_guard`, `v2_loose_guard`에 보존.
- UI 자동 점검: playwright가 있는 파이썬으로 `scripts/ui_test.py --wav <16k wav>` (가짜 마이크, 결과는 `results/ui_test/`).
- Voxtral venv에는 `mistral-common[audio]>=1.13`과 `pillow`가 필요하다(setup_envs.sh 반영).
- VibeVoice는 한국어를 띄어쓰기 없이 출력하고 "Speaker N:" / "[Silence]" 표식을 붙인다(`engines/vibevoice.py`의 `clean`에서 제거).

## Granola 데스크톱 앱 분석에서 가져온 것 (2026-12-11)

`<project-root>/granola_stt_analysis_report.md`(Granola for Windows 7.934.1 정적 분석)와 비교해 반영한 항목:

| 항목 | Granola | 이 저장소 |
|---|---|---|
| 마이크 제약 | AEC 켬(`ideal:"all"`), NS 기본(켬), **AGC 항상 끔** | UI 기본값을 AEC·NS 켬, AGC 끔으로 변경. "캡처 설정"에서 끄기/AGC 포함 선택 가능, 실제 적용값(`getSettings`)을 세션 JSON에 기록 |
| 16 kHz 변환 | `AudioContext({sampleRate:16000})` — 브라우저가 리샘플링 | 동일(기본). Safari는 JS 박스필터로 자동 폴백, 3초 완전 무음이면 폴백 안내 |
| 입력 구조 | 마이크·시스템 오디오를 섞지 않고 **소스마다 별도 세션** | "시스템 오디오도 캡처" 옵션: `getDisplayMedia` 오디오 트랙으로 두 번째 WebSocket 세션(데스크톱 Chrome/Edge). 결과에 🎤/🔊 표시, 복사 시 `[나]`/`[상대]` |
| 유사 스트리밍 partial | 연속 재디코드의 공통 접두사만 확정(LocalAgreement) | `RedecodeSession`이 partial마다 `stable`(확정 글자 수)을 보냄. UI는 확정 부분을 진하게, 나머지를 흐리게 표시. Whisper·Qwen 모두 적용 |
| 환각 방지 | 프롬프트 유/무 디코드 길이 비율 0.6×~1.8×+80자 검사 | Qwen 이어쓰기 final: 토큰 상한에 더해 직전 가설 대비 `1.8×+80자` 초과 시 prefix 없이 재디코드 (`n_guard`로 횟수 기록) |
| 발화 종료 판정 | 클라우드 경로는 클라이언트 VAD 없음(프로바이더 endpointing) | 자체 호스팅이라 게이트웨이의 Silero VAD가 그 역할. Granola 로컬 경로의 RMS VAD(0.01)보다 낫다고 판단해 유지 |

반영하지 않은 것: 릴레이 프레임의 8바이트 캡처 타임스탬프(클라이언트·서버 시계가 달라 지연 측정에 못 씀), 120초 재전송 버퍼·`committedThrough`(벤치마크 범위 밖, 서비스화 때 필요), Opus 24 kbps(로컬 네트워크에서 불필요), AEC `"all"` 모드(Chromium 전용, 회의 재생 상황에서만 의미).

검증: 헤드리스 Chromium(가짜 마이크)으로 `scripts/ui_test.py` 실행 → 48 kHz 장치 입력이 브라우저에서 16 kHz로 변환되고 AGC off가 적용된 것(`applied`)과 `stable` partial 표시를 확인(`results/ui_test_whisper`, `results/ui_test_qwen`). 시스템 오디오 캡처와 iPhone Safari는 실기기에서 확인해야 한다.

## LLM 후처리 층 (2026-12-11)

ASR 다음 단계(AssemblyAI가 "speech understanding"이라 부르는 층)를 게이트웨이에 옵션으로 붙였다. STT 측정과는 무관하다.

- 대상: LAN의 OpenAI 호환 텍스트 LLM. 기본 `STT_LLM_URL=http://<lan-llm-host>:8000/v1`(vLLM, `qwen3.5-122b`), `STT_LLM_MODEL`을 비우면 서버가 나열하는 첫 모델.
  주의: 이 기능을 쓰면 전사 텍스트가 그 서버로 전송된다. 끄려면 게이트웨이를 `STT_LLM_URL=` 빈 값으로 띄우면 UI에 "연결 불가"로 표시되고 버튼이 비활성화된다.
- API: `GET /api/llm`(상태·모델·작업 목록), `POST /api/llm {"task": cleanup|summary|notes|pii, "text": ...}` → `{text, model, latency_ms, usage}`. 프롬프트는 `server/gateway.py`의 `LLM_TASKS`.
- UI: "LLM 후처리" 패널에서 전체 인식 결과에 실행(결과·LLM 지연·토큰 수 표시, JSON 저장의 `llm`에 기록). "final마다 자동 교정"을 켜면 각 final 아래에 교정문과 LLM 지연이 붙는다(원문은 그대로 유지).
- 측정 예(2026-12-11, 짧은 문장): 교정 619 ms, PII 마스킹 831 ms. 이 지연은 ASR 지연에 더해지는 별도 값이다.

## 용어 힌트와 녹음 저장 (2026-12-11)

"가나다라"처럼 단어가 아닌 음절열이나 낯선 고유명사는 모든 모델이 발음이 비슷한 실제 단어("캐나다")로 끌어당긴다(언어모델 편향). 대응으로 Granola의 keyterms에 해당하는 기능을 넣었다.

- **용어 힌트** (`캡처 설정 → 용어 힌트`, WS `terms=a,b`, `/api/transcribe?terms=`, `/api/llm {"terms":[...]}`)
  - Qwen3-ASR: 시스템 메시지로 컨텍스트 주입(`engines/qwen.py` `_gen`). FLEURS 오인식 3건 중 2건 교정("사증 기사"→"사진 기사", "바다하고는"→"바다악어"), 1건은 효과 없음("백비트 더비").
  - Whisper: `prompt_ids` 초기 프롬프트. 2건 중 1건 교정("시민제"→"식민지").
  - Nemotron·Voxtral·VibeVoice: 지원 안 함(UI가 안내). 
  - LLM 교정: 용어 목록을 프롬프트에 넣어 비슷한 오기를 용어 표기로 바꾸도록 함. 정확히 비슷한 표기("캐나다라"→"가나다라")는 고치지만 멀어진 표기("캐나다라마봐서")는 못 고치며, 더 공격적인 프롬프트는 진짜 "캐나다"까지 바꿔서 채택하지 않았다.
- **녹음 서버 저장** (`캡처 설정 → 녹음을 서버에 저장`, 기본 켬, WS `save=1`): 발화마다 `results/recordings/<시각>_<모델>_u<n>.wav`, 연결 전체를 `_stream.wav`로 저장(16 kHz mono). final 메시지에 `saved` 경로가 실린다. 아이폰에서 녹음한 실제 음성을 다섯 모델에 다시 넣어 비교하는 용도. 이 폴더는 음성 원본이므로 공유 전에 지울 것.
- 주의: FLEURS WAV는 float 포맷이라 `soundfile.read(dtype="int16")`로 읽으면 전부 0이 된다. 테스트 클라이언트는 float32로 읽어 ×32767 해야 한다.

## 추가 후보 3종 (2026-12-10)

| 이름 | 무엇인가 | 런타임 | 비고 |
|---|---|---|---|
| `cohere` | Cohere Transcribe 2.0, 2B FastConformer 인코더 + Transformer 디코더, 14개 언어(ko 포함), Apache-2.0 | transformers 5.27 `CohereAsrV2ForConditionalGeneration`, `apply_transcription_request(audio, language="ko", transcript_mode="verbatim")` | 네이티브 스트리밍 없음 → Whisper처럼 1초마다 발화 전체 재인식. 자유 프롬프트/용어 힌트 미지원(모델 카드 명시). 35초 초과 오디오는 프로세서가 자동 분할 |
| `qwen_ko` | TeamUNIVA가 Qwen3-ASR-1.7B를 한국어 데이터로 전체 파라미터 SFT+GSPO 파인튜닝한 모델 | `engines/qwen.py` 그대로(동일 아키텍처). 체크포인트가 원본 qwen-asr 레이아웃(`thinker.*`)이라 `scripts/convert_qwen_orig_to_hf.py`로 키 이름만 바꿔 `-hf` 레이아웃으로 저장 | 변환 시 lm_head가 embed_tokens와 같은지 확인해 tie 여부를 config에 반영(실측: 동일 → tied, 707 텐서 전부 일치). 토크나이저는 vocab·merges·added_tokens가 base와 동일해 base(-hf)의 것을 그대로 사용(pre_tokenizer 정규식만 Latin 대소문자 처리 차이, 한글 무관). `QWEN_FINAL=prefix|full` 변형 그대로 적용 가능 |
| `nemotron_nemo` | 기존 `nemotron`과 **같은 가중치**(.nemo 원본). 차이는 런타임 | nemo-toolkit 3.0.0 `CacheAwareRNNTPipeline` (`engines/nemo_cache_aware_rnnt.yaml`, att_context [56,3] = 320 ms 청크). **주의**: 3.0.0의 `CacheAwareRNNTInferenceWrapper.execute_step`은 Nemotron 3.5의 언어 프롬프트 투영(`prompt_kernel`)을 적용하지 않아 NeMo 자체 `pipeline.run()`도 빈 문자열만 낸다(ko-KR·en-US 모두 확인). 엔진이 공식 예제 방식(`set_inference_prompt` + `_apply_prompt_to_encoded`)으로 인코더 출력을 감싸서 우회하고, 문장 끝의 `<ko-KR>` 태그를 제거한다 | 워커 안에 스테퍼 스레드 1개: 매 청크마다 **모든 활성 스트림의 프레임을 한 배치**로 인코더에 넣는다(continuous batching, 스트림별 캐시 슬롯). transformers 런타임은 스트림마다 generate 스레드를 따로 돌려 교차 배치가 없다. 즉 정확도는 같아야 하고 동시 스트림 곡선이 비교 대상 |

`qwen_ko` 스트리밍 주의: 기본(prefix 이어쓰기) 모드에서는 오프라인보다 CER이 크게 나빠진다(226문장 중 스트리밍이 오프라인보다 5 pp 이상 나쁜 발화 60개, base Qwen은 16개; 20 pp 이상은 25개 vs 0개). 접두어 뒤를 언어모델처럼 창작·반복하는 사례("되직하거나 묽게 될 수 있다" → "돼지 카레, 소고기 카레, 돼지고기 카레 등으로 나눌 수 있다", "가능성을 높일 수 있습니다" → "가능성을 50% 60% 70% 80% 90% 100% 높일 수 있습니다")가 파인튜닝 모델에서 훨씬 잦다. 길이 비율 가드(1.8배+80자)로는 이런 중간 길이 확장을 잡지 못한다. `QWEN_FINAL=full`로 최종 전사를 전체 재디코딩하면 같은 226문장에서 공백 제외 CER이 9.88%에서 3.65%로 낮아졌다. 동시 스트림별 final 지연은 [실측 보고서](results/REPORT.md) 4절에 있다. 재현 명령은 `scripts/run_qwen_variants.sh qwen_ko full`이다.

NeMo Speech 저장소의 Canary/Parakeet 계열은 유럽어 25개 언어만 지원해 한국어 후보가 아니며, 한국어가 되는 NeMo 모델은 Nemotron 3.5 ASR이라 그 공식 런타임을 추가한 것이다.
측정값은 `results/REPORT.md`에만 적는다. 이 절에는 모델 카드가 주장하는 수치를 넣지 않았다.

## 입력 게이트와 환각 방어 (2026-12-11)

아이폰 Safari 실사용에서 결과가 엉망이었던 원인은 모델이 아니라 입력이었다. 같은 모델들이 FLEURS 문장은 정상으로 받아 적는다.
- 브라우저 AGC를 끈 상태(Granola식)의 실제 녹음은 발화 구간 대부분이 −43 ~ −55 dBFS였다. 4 kHz 이상 에너지가 30–58%, 300 Hz 이하는 거의 0이라 사실상 잡음이었다.
- 서버 자동 게인(최대 30배)이 그 잡음을 키워 VAD가 말소리로 판정했다. 그 결과 Whisper "방탄 방탄…", Cohere 반복 문장, Voxtral·Nemotron 빈 문자열이 나왔다.
- Safari용 JS 박스필터(48 kHz 샘플 3개 평균)는 12 kHz 성분을 약 −9.5 dB만 줄여 4 kHz로 접어 넣는다.

변경 내용 (`server/gateway.py`, `server/static/index.html`; 수정 전 파일은 `backups/20261210_211007/`):
- **입력 게이트**: 프레임을 말소리로 치려면 Silero ≥ 0.5에 더해, 게인 전 원본 레벨이 `floor_db` 이상이어야 한다(기본 −58 dBFS).
  - 유효 말소리가 `min_voiced_ms`(200 ms) 미만인 발화는 버린다. final은 `text:""`, `dropped:<이유>`로 간다.
  - 기준값은 FLEURS 226문장 전부로 보정했다. −50 dBFS는 6문장을 버리고 유효 프레임의 19%(중앙값)를 잃었다. −58 dBFS는 0문장을 버린다.
  - 발화 평균 레벨 기준(`min_utt_db`, −60 dBFS)은 거의 무음일 때만 걸리는 안전장치다. 잡음 구간(약 −40 dBFS)이 조용한 깨끗한 음성보다 오히려 커서 레벨로는 둘을 가를 수 없다.
- **서버 게인 상한**: 30배에서 8배로 낮췄다(`max_gain`).
- **녹음 저장**: 이제 게인 전 원본을 저장한다. 다시 넣어도 게인이 두 번 걸리지 않는다. 20:50–20:56 녹음은 게인 후 값이다.
- **텍스트 방어** (`guard=0`으로 끔, 원문은 `raw_text`에 보존):
  - 같은 1~8단어 단위가 연속 반복되면 2회로 접는다. 한 단어 단위는 4회 이상일 때만 접는다("네 네 네"는 정상 발화).
  - 같은 단어쌍이 3회 이상 나오고 그 뒤의 절반 이상이 이미 나온 단어쌍이면 꼬리를 자른다.
  - 같은 문장부호가 연속되면 하나로 줄인다. 반복 단위만 남거나 알려진 환각 문구("시청해 주셔서 감사합니다" 등)뿐인 final은 비운다.
- **UI 리샘플러**: Blackman 창 sinc 저역통과(7.2 kHz)에 소수배 데시메이션을 붙였다. 1 kHz는 그대로 통과하고, 12 kHz 앨리어스는 측정상 0으로 줄었다. UI는 버린 발화와 환각 방어 사유를 상태줄에 표시한다.
- **확인 방법**: `envs/gateway/bin/python scripts/replay_compare.py <모델> <원본 stream.wav> [대기초]`로 예전 설정과 새 설정을 비교한다.
  - 89초 실제 세션(Cohere): 28초 최대 길이 강제 절단이 자연스러운 발화 3개로 나뉘었고, 잡음 구간 환각이 빠졌다.
  - Whisper는 짧은 구간에서 "네, 감사합니다." 같은 환각이 남는다.

권장: 실사용은 마이크 처리 "기본(AGC 켬)"에 Cohere 또는 Qwen3-ASR(-ko, 전체 재디코딩)을 쓰고, 휴대폰은 입 가까이 둔다.

## 실제 녹음 평가와 두 모델 융합 (2026-12-11)

- 아이폰 낭독 20항목(`data/real/`)으로 측정한 공백 제외 CER(대체 표기 인정): 융합 qwen_ko+cohere 6.00%, qwen_ko 8.75%, cohere 13.30%, whisper 18.75%, nemotron_nemo 36.99%. 결과는 `results/real_v1/`, 스크립트는 `scripts/build_real_eval.py`, `eval_real.py`, `rescore_real.py`, `real_table.py`.
- 게이트웨이 `fuse=<model>`(UI "두 모델 융합"): 같은 오디오를 두 번째 워커에도 보내고, final마다 LAN LLM이 두 결과를 합친다(`fusion` 필드). 실시간 검증에서 LLM 360~405 ms, 종료→final 약 1.0초.
- `scripts/svc.sh`의 `QWEN_FINAL` 기본값이 full로 바뀌었다(이전 prefix). Voxtral·VibeVoice는 한국어 짧은 발화 부적합으로 껐다.
- 작업 기록과 사용법: `<project-root>/작업문서/`

## 회의 받아쓰기 MVP (2026-12-11)

Granola식 회의 받아쓰기 웹 페이지. 노트북을 회의 테이블에 두고 브라우저로 연다. 설계: `docs/superpowers/specs/2026-12-11-granola-mvp-design.md`,
평가: `results/mvp_eval/REPORT.md`, 사용 안내: `<project-root>/작업문서/05_MVP_사용법과_평가.md`.

- 주소: `https://<tailnet-host>:8003/` = 회의 페이지. 기존 모델 비교 페이지는 `/bench`로 옮겼다(내용은 그대로).
- 필요한 서비스: `scripts/svc.sh start qwen_ko diar gateway` (diar = Nemotron 3 Diarization, 최대 8명, 지연 1.04초, 포트 8118, envs/diar, GPU 약 1 GB; 2026-12-13 Streaming Sortformer 4spk v2에서 교체).
  diar가 꺼져 있어도 받아쓰기는 되고 화자 라벨만 "미확인"이 된다.
- 하는 일: 실시간 전사(말끝→텍스트 약 1.1 s) + 화자 라벨(화자 1~8, 이름 바꾸기) + 화자가 바뀐 곳에서 발화 나누기 +
  끊기면 최근 120초를 다시 보내 이어 받기 + 회의 끝나면 LAN LLM 요약(요약/결정 사항/할 일) + TXT/MD/JSON 내보내기 + 지난 회의 목록.
- 저장: `results/sessions/<날짜_시각>_<id8>/` (meta.json, transcript.jsonl, `<source>.raw` 녹음, summary.md).
  **녹음은 14일 뒤 자동 삭제**(게이트웨이 시작 때와 24시간마다), 전사·요약은 남는다. 저장 위치는 `STT_SESSIONS_DIR`로 바꿀 수 있다.
- 공개 범위: **인증이 없다. tailnet 구성원 누구나 모든 회의를 볼 수 있다**(페이지 상단에 표시). 공용 인터넷에 열지 말 것.
- 시범 기간 운영 규칙: qwen_ko, diar, gateway는 끄지 않는다. 동시 사용 1~3명(qwen_ko 워커 공유). 워커 연결이 모델당 6개를 넘으면
  페이지에 "혼잡" 표시가 뜬다.

### 세션 프로토콜 (`/ws?...&session=<uuid>`)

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
- HTTP: `GET /api/sessions`, `GET /api/sessions/{id}`, `GET /api/sessions/{id}/export?fmt=txt|md|json`,
  `PUT /api/sessions/{id}/speakers` (`{"S1":"김대리"}`), `GET /api/sessions/{id}/audio/{source}.wav`,
  `POST /api/sessions/{id}/summary`(LLM 없으면 503), `GET /api/mvp/status`.

### 도구

```bash
envs/gateway/bin/python scripts/stream_client.py <미디어> [--diar] [--drop-at 10] [--fuse cohere] [--speed 1]  # 파일을 회의처럼 보내기
scripts/mvp_eval_media.sh [eval_media/youtube]          # 다자 대화 영상 → 오프라인 기준 라벨 → 실시간 라벨 비교표
envs/gateway/bin/python scripts/mvp_ui_test.py --wav eval_media/ui_two_speakers.wav   # 헤드리스 브라우저 점검
envs/gateway/bin/python -m pytest -q && node --test tests/js/*.mjs                     # 단위·통합 테스트 (가짜 워커)
```

## 포함된 제3자 파일

- `common/warmup_ko.npy`: FLEURS ko_kr(Conneau et al., 2022, arXiv:2205.12446)의 음성 1개를 잘라 배열로 저장한 것. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- `server/silero_vad.onnx`: [Silero VAD](https://github.com/snakers4/silero-vad), MIT License, Copyright (c) 2020-present Silero Team.

모델 가중치, 평가 음성, 측정 원자료(`results/`), 녹음은 이 저장소에 없다.
