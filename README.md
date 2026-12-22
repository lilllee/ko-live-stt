**한국어** | [English](README.en.md)

# ko-live-stt

한국어 실시간 음성 인식(STT) 서버와 회의 받아쓰기 웹 앱입니다. 공개 가중치 모델을 내 장비에서 직접 실행하고, 같은 조건에서 비교할 수 있습니다.

## 주요 기능

- **실시간 받아쓰기**: 브라우저 마이크로 듣고 말하는 동안 텍스트를 보여 줍니다.
- **화자 구분**: 최대 8명까지 나누고, 화자 이름을 바꿀 수 있습니다.
- **화자 정리**: 회의가 끝난 뒤 사람마다 두 줄 이상 골라 주면 나머지 줄의 화자를 다시 붙입니다. (선택 설치)
- **파일 전사**: WAV, MP3 등을 올리면 화자와 시작·끝 시각을 함께 표시합니다.
- **끊김 복구**: 연결이 끊기면 최근 120초를 보관했다가 다시 보냅니다.
- **요약과 내보내기**: 로컬 LLM으로 요약하고 TXT, MD, JSON으로 저장합니다.
- **모델 비교**: 같은 음성을 여러 모델에 보내 결과와 속도를 비교합니다.

## 구조

```text
브라우저 ── WebSocket ──> 게이트웨이 :8003 ──┬──> STT 워커  :8110~8117
                          음성 구간 감지     ├──> 화자 구분 :8118
                          세션 저장          └──> LLM 요약 (선택)
```

모델마다 프로세스와 가상환경을 분리했습니다. 필요한 모델만 골라 실행할 수 있습니다.

## 시작하기

### 준비물

- Linux와 CUDA를 지원하는 NVIDIA GPU
- [uv](https://docs.astral.sh/uv/), Git, [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

NVIDIA DGX Spark(GB10, aarch64)에서만 검증했습니다.

### 1. 설치

```bash
git clone https://github.com/lilllee/ko-live-stt.git
cd ko-live-stt
scripts/setup_envs.sh
```

비교용 모델까지 모든 가상환경을 만들기 때문에 디스크를 많이 씁니다.

### 2. 모델 내려받기

회의 받아쓰기에는 두 모델이 필요합니다.

```bash
hf download CohereLabs/cohere-transcribe-2.0 --local-dir models/cohere-transcribe-2.0
hf download nvidia/Nemotron-3-Diarization --local-dir models/nemotron3-diarization
```

회의 후 **화자 정리**를 쓰려면 [ReDimNet2](https://github.com/PalabraAI/redimnet2)도 받습니다. 없어도 나머지 기능은 그대로 동작합니다.

```bash
git clone https://github.com/PalabraAI/redimnet2 third_party/redimnet2
git -C third_party/redimnet2 checkout c5bbe0b76e37df698c403f8844e41304ceab6307
mkdir -p models/redimnet2
curl -L -o "models/redimnet2/b3-vb2+vox2+cnc2_v0-lm.pt" \
  "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b3-vb2%2Bvox2%2Bcnc2_v0-lm.pt"
```

ReDimNet2 코드는 MIT 라이선스지만 가중치는 연구용으로 수집된 음성(VoxBlink2, VoxCeleb2, CN-Celeb2)으로 학습됐습니다. 상업적으로 쓰기 전에 사용 조건을 확인하세요.

### 3. 실행

```bash
scripts/svc.sh start cohere diar gateway
```

브라우저에서 <http://127.0.0.1:8003> 을 엽니다. 모델 비교 페이지는 `/bench`입니다.

```bash
scripts/svc.sh status                      # 상태 확인
scripts/svc.sh stop gateway diar cohere    # 종료
```

> [!WARNING]
> 이 서버에는 **인증이 없습니다.** 접속한 사람은 모든 회의 기록을 볼 수 있으니 인터넷에 직접 공개하지 마세요. 다른 기기에서 마이크를 쓰려면 VPN 안에서 HTTPS로 연결해야 합니다.

## 모델 비교

FLEURS 한국어 226문장을 DGX Spark에서 스트리밍으로 측정했습니다. CER(글자 오류율)과 지연은 낮을수록 좋습니다.

| 이름 | 모델 | CER | 확정 지연 |
|---|---|---:|---:|
| **`cohere`** (기본) | Cohere Transcribe 2.0 | **3.37%** | 251 ms |
| `qwen_ko` | Qwen3-ASR-1.7B-ko | 3.65% | 1093 ms |
| `qwen` | Qwen3-ASR-1.7B | 3.89% | 1066 ms |
| `whisper` | Whisper Large V3 | 4.09% | 806 ms |
| `voxtral` | Voxtral Mini 4B Realtime | 4.37% | 1028 ms |
| `nemotron_nemo` | Nemotron 3.5 ASR 0.6B (NeMo) | 6.71% | **49 ms** |
| `nemotron` | Nemotron 3.5 ASR 0.6B | 6.71% | 101 ms |
| `vibevoice` | VibeVoice ASR 7B | 11.78% | 447 ms |

- 확정 지연은 발화가 끝난 뒤 최종 텍스트가 나오기까지 걸린 시간의 중앙값입니다(동시 1명).
- 또박또박 읽은 문장이라 실제 대화보다 쉽습니다. 대화 영상 3편(30분)에서 `cohere`의 CER은 17.49%였습니다.
- 실제 회의 녹음으로는 아직 검증하지 않았습니다.

다른 모델의 설치 방법은 [개발 기록](docs/development-notes.md#설치)에 있습니다.

## 설정

환경변수를 지정하고 해당 서비스를 다시 시작하면 적용됩니다.

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `GATEWAY_PORT` | `8003` | 게이트웨이 포트 |
| `STT_LLM_URL` | `http://127.0.0.1:8000/v1` | 요약에 쓸 OpenAI 호환 서버. 빈 값이면 끔 |
| `STT_LLM_MODEL` | 서버의 첫 모델 | 요약에 쓸 모델 |
| `STT_SESSIONS_DIR` | `results/sessions` | 회의 기록 저장 위치 |

나머지 설정은 [시스템 현황](docs/2026-12-14-system-status.md#5-운영-설정)에 있습니다.

## 개인정보

- 기본 설정에서는 음성을 외부로 보내지 않습니다.
- 요약, 교정, 모델 융합을 쓰면 전사 텍스트가 `STT_LLM_URL` 서버로 전송됩니다.
- 회의 녹음은 14일 뒤 자동으로 삭제되고, 전사와 요약은 남습니다.
- 화자 정리는 장비 안에서 처리합니다. 목소리 특징값은 계산할 때만 쓰고 저장하지 않습니다.
- 비교 페이지(`/bench`)의 녹음은 `results/recordings`에 저장되며 자동으로 삭제되지 않습니다. 저장은 화면에서 끌 수 있습니다.
- Deepgram·AssemblyAI 시험 기능은 기본으로 꺼져 있습니다. 켜고 해당 모델을 고르면 음성이 그 회사로 전송됩니다.

## 개발

```bash
VIRTUAL_ENV=envs/gateway uv pip install pytest pytest-asyncio
envs/gateway/bin/python -m pytest -q
node --test tests/js/*.mjs
```

`tests/test_cloud_ref.py`의 테스트 1개는 저장소에 없는 평가 데이터가 필요해 실패합니다.

| 폴더 | 내용 |
|---|---|
| `server/` | 게이트웨이, 워커, 웹 화면 |
| `engines/` | 모델별 추론 코드 |
| `common/` | 모델 목록, 채점 규칙 |
| `bench/`, `scripts/` | 성능 측정, 설치, 실행 도구 |
| `tests/` | Python·JavaScript 테스트 |

## 문서

- [API와 WebSocket 프로토콜](docs/api.md)
- [시스템 현황과 운영 설정](docs/2026-12-14-system-status.md)
- [클라우드 STT 비교](docs/phase4/2026-12-14-cloud-reference.md)
- [화자 구분 보정 실험](docs/phase4/2026-12-15-redimnet2-speaker-report.md)
- [화자 누락 원인 추적](docs/phase4/2026-12-15-followup-trace-report.md)
- [개발 기록](docs/development-notes.md)

## 라이선스

코드는 [MIT License](LICENSE)를 따릅니다. 포함된 제3자 파일의 라이선스는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있습니다. 모델 가중치는 포함하지 않으며, 각 모델의 라이선스를 따릅니다.
