**English** | [한국어](README.ko.md)

# ko-live-stt

A real-time Korean speech-to-text (STT) server and a meeting transcription web app. It runs open-weight models on your own machine and lets you compare them under the same conditions.

## Features

- **Live transcription**: listens through the browser microphone and shows text while people are speaking.
- **Speaker labels**: separates up to 8 speakers, and you can rename them.
- **Speaker cleanup**: after a meeting, pick two or more lines per person and the remaining lines are relabeled. (Optional install)
- **File transcription**: upload WAV, MP3 and similar files to get text with speakers and start/end times.
- **Reconnect recovery**: if the connection drops, the last 120 seconds are kept and sent again.
- **Summary and export**: summarizes with a local LLM and saves as TXT, MD or JSON.
- **Model comparison**: sends the same audio to several models and compares output and speed.

## Architecture

```text
Browser ── WebSocket ──> Gateway :8003 ──┬──> STT workers  :8110-8117
                         voice activity  ├──> diarization  :8118
                         session storage └──> LLM summary (optional)
```

Each model runs in its own process and virtual environment, so you can start only the models you need.

## Getting started

### Requirements

- Linux and an NVIDIA GPU with CUDA
- [uv](https://docs.astral.sh/uv/), Git, [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

Tested only on an NVIDIA DGX Spark (GB10, aarch64).

### 1. Install

```bash
git clone https://github.com/lilllee/ko-live-stt.git
cd ko-live-stt
scripts/setup_envs.sh
```

This creates every virtual environment, including the ones for comparison models, so it uses a lot of disk space.

### 2. Download models

Meeting transcription needs two models.

```bash
hf download CohereLabs/cohere-transcribe-2.0 --local-dir models/cohere-transcribe-2.0
hf download nvidia/Nemotron-3-Diarization --local-dir models/nemotron3-diarization
```

To use **speaker cleanup** after a meeting, also get [ReDimNet2](https://github.com/PalabraAI/redimnet2). Everything else works without it.

```bash
git clone https://github.com/PalabraAI/redimnet2 third_party/redimnet2
git -C third_party/redimnet2 checkout c5bbe0b76e37df698c403f8844e41304ceab6307
mkdir -p models/redimnet2
curl -L -o "models/redimnet2/b3-vb2+vox2+cnc2_v0-lm.pt" \
  "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b3-vb2%2Bvox2%2Bcnc2_v0-lm.pt"
```

The ReDimNet2 code is MIT licensed, but the weights were trained on speech collected for research (VoxBlink2, VoxCeleb2, CN-Celeb2). Check the terms of use before using them commercially.

### 3. Run

```bash
scripts/svc.sh start cohere diar gateway
```

Open <http://127.0.0.1:8003> in a browser. The model comparison page is at `/bench`.

```bash
scripts/svc.sh status                      # check status
scripts/svc.sh stop gateway diar cohere    # stop
```

> [!WARNING]
> This server has **no authentication.** Anyone who can reach it can read every meeting record, so do not expose it directly to the internet. To use the microphone from another device, connect over HTTPS inside a VPN.

## Model comparison

Measured in streaming mode on a DGX Spark with the 226 Korean sentences of FLEURS. Lower is better for both CER (character error rate) and latency.

| Name | Model | CER | Final latency |
|---|---|---:|---:|
| **`cohere`** (default) | Cohere Transcribe 2.0 | **3.37%** | 251 ms |
| `qwen_ko` | Qwen3-ASR-1.7B-ko | 3.65% | 1093 ms |
| `qwen` | Qwen3-ASR-1.7B | 3.89% | 1066 ms |
| `whisper` | Whisper Large V3 | 4.09% | 806 ms |
| `voxtral` | Voxtral Mini 4B Realtime | 4.37% | 1028 ms |
| `nemotron_nemo` | Nemotron 3.5 ASR 0.6B (NeMo) | 6.71% | **49 ms** |
| `nemotron` | Nemotron 3.5 ASR 0.6B | 6.71% | 101 ms |
| `vibevoice` | VibeVoice ASR 7B | 11.78% | 447 ms |

- Final latency is the median time from the end of an utterance to its final text (one concurrent stream).
- These are carefully read sentences, which are easier than real conversation. On three conversation videos (30 minutes), the CER of `cohere` was 17.49%.
- Not yet validated on real meeting recordings.

Install steps for the other models are in the [development notes](docs/development-notes.md#설치).

## Configuration

Set an environment variable and restart the affected service to apply it.

| Variable | Default | Description |
|---|---|---|
| `GATEWAY_PORT` | `8003` | Gateway port |
| `STT_LLM_URL` | `http://127.0.0.1:8000/v1` | OpenAI-compatible server used for summaries. Empty turns it off |
| `STT_LLM_MODEL` | first model on the server | Model used for summaries |
| `STT_SESSIONS_DIR` | `results/sessions` | Where meeting records are stored |

The remaining settings are in the [system status](docs/2026-12-14-system-status.md#5-운영-설정) document.

## Privacy

- With the default settings, audio is not sent off the machine.
- Summary, correction and model fusion send the transcript text to the `STT_LLM_URL` server.
- Meeting recordings are deleted automatically after 14 days. Transcripts and summaries are kept.
- Speaker cleanup runs on the machine. Voice features are used only during the calculation and are not stored.
- Recordings from the comparison page (`/bench`) are saved in `results/recordings` and are not deleted automatically. Saving can be turned off on the page.
- The Deepgram and AssemblyAI test feature is off by default. If you turn it on and pick one of those models, audio is sent to that company.

## Development

```bash
VIRTUAL_ENV=envs/gateway uv pip install pytest pytest-asyncio
envs/gateway/bin/python -m pytest -q
node --test tests/js/*.mjs
```

One test in `tests/test_cloud_ref.py` fails because it needs evaluation data that is not in the repository.

| Folder | Contents |
|---|---|
| `server/` | Gateway, workers, web pages |
| `engines/` | Inference code for each model |
| `common/` | Model list, scoring rules |
| `bench/`, `scripts/` | Benchmarking, install and run tools |
| `tests/` | Python and JavaScript tests |

## Documentation

The documents below are written in Korean.

- [API and WebSocket protocol](docs/api.md)
- [System status and operating settings](docs/2026-12-14-system-status.md)
- [Cloud STT comparison](docs/phase4/2026-12-14-cloud-reference.md)
- [Speaker correction experiment](docs/phase4/2026-12-15-redimnet2-speaker-report.md)
- [Tracing missed speech in diarization](docs/phase4/2026-12-15-followup-trace-report.md)
- [Development notes](docs/development-notes.md)

## License

The code is released under the [MIT License](LICENSE). Licenses of bundled third-party files are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights are not included and follow each model's own license.
