# 제3자 파일 고지

이 저장소의 코드는 [MIT License](LICENSE)를 따른다. 아래 파일은 예외이며 각 원저작자의 라이선스를 따른다.

| 파일 | 출처 | 라이선스 | 변경 |
|---|---|---|---|
| `server/silero_vad.onnx` | [Silero VAD](https://github.com/snakers4/silero-vad), Copyright (c) 2020-present Silero Team | [MIT](LICENSES/silero-vad-MIT.txt) | 없음 |
| `engines/nemo_cache_aware_rnnt.yaml` | [NVIDIA NeMo Speech](https://github.com/NVIDIA/NeMo) `examples/asr/conf/asr_streaming_inference/cache_aware_rnnt.yaml` | [Apache-2.0](LICENSES/Apache-2.0.txt) | 모델 경로, 청크 크기, 배치 설정 등 (파일 첫머리에 기재) |
| `common/warmup_ko.npy` | FLEURS ko_kr, Conneau et al., 2022, [arXiv:2205.12446](https://arxiv.org/abs/2205.12446) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 음성 1개를 잘라 배열로 저장 |

모델 가중치는 포함하지 않는다. 내려받아 쓰는 모델과 파이썬 패키지는 각자의 라이선스를 따르므로 사용 전에 확인해야 한다.
