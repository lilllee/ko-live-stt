# 셀프 호스팅용 오픈소스·오픈웨이트 화자 분리(speaker diarization) 모델 비교: 원거리 대면 회의(노트북 마이크 1개, 2–5명, 한국어)

조사 기준일: 2026-12-13. 표기 규칙은 다음과 같다.
- 신뢰도: [높음]은 1차 출처(모델 카드, README, 논문 표)에서 직접 확인한 경우다. [중간]은 1차 출처이지만 일부만 읽었거나, 2차 출처이거나, 해석이 들어간 경우다. [낮음]은 스니펫이나 2차 요약만 있거나 서로 모순되는 경우다.
- DER 조건 약어: "collar 0"은 경계 허용 구간이 없음을, "ovl 포함"은 겹침(overlap) 구간도 채점했음을 뜻한다. 조건이 다른 수치는 서로 직접 비교할 수 없으며, 그런 경우 본문에 따로 표시했다.
- "(계산)"은 출처 수치로 내가 직접 산술한 값이고, "(추정)"은 출처 없는 추측이다.

---

## Q1. 주요 오픈 모델 비교: 정확도, 최대 화자 수, 오프라인/스트리밍, 화자 수 지정, 라이선스, 비용

### Takeaway
상업적 셀프 호스팅이 가능하고 2026년 12월 기준으로 가장 유력한 후보는 두 가지다. 하나는 NVIDIA Nemotron-3-Diarization(2026-09-23 공개, OpenMDW 1.1, 최대 8명, 스트리밍과 오프라인형 모두 지원)이고, 다른 하나는 pyannote speaker-diarization-community-1(CC-BY-4.0, num_speakers 지정 가능)이다. 공개된 동일 조건 벤치마크에서 원거리 회의 DER이 가장 낮은 것은 DiariZen이지만, 가중치가 CC BY-NC 4.0이라 상업적으로 쓸 수 없다.

### Cited Findings

#### 비교 요약표 (출처별 세부 근거는 아래 항목 참조)

| 모델 | 공개/갱신 | 방식 | 최대 화자 | 모드 | 화자 수 지정 | 가중치 라이선스 | 상업 이용 |
|---|---|---|---|---|---|---|---|
| pyannote speaker-diarization-3.1 | 2023 | 세그멘테이션 + 임베딩 + AHC 클러스터링 | 제한 없음(클러스터링) | 오프라인 | num/min/max_speakers | MIT (gated) | 가능 |
| pyannote community-1 | 2025-09 (pyannote.audio 4.x) | 3.1 세그멘테이션 + VBx 계열 클러스터링 | 제한 없음 | 오프라인 | num/min/max_speakers | CC-BY-4.0 (gated) | 가능 (출처 표기 필요) |
| pyannoteAI precision-2 | 2025 | 비공개 | ? | API 전용 | ? | 상용 API | 외부 전송이 필요해 사용 불가, 참고용 |
| DiariZen (BUT) Large-s80-v2 | 2025-12-09 | WavLM + Conformer EEND(로컬) + VBx (EEND-VC) | 청크당 4명, 동시 2명, 전체는 클러스터링 | 오프라인 | README에 명시 없음 | CC BY-NC 4.0 (코드는 MIT) | **불가** |
| NeMo Sortformer diar_sortformer_4spk-v1 | 2024–25 | E2E Transformer | 4명 | 오프라인 | 없음 | CC-BY-NC-4.0 | **불가** |
| NeMo Streaming Sortformer 4spk-v2 / v2.1 | 2025 | E2E + 화자 캐시(AOSC) | 4명 | 스트리밍 | 없음 | CC-BY-4.0 | 가능 |
| **NVIDIA Nemotron-3-Diarization** | **2026-09-23** | Streaming Sortformer 계열, 약 100M | **8명** | 스트리밍 + 오프라인형(30.4초 버퍼) | 카드에 언급 없음 | **OpenMDW 1.1** | **가능** |
| NeMo clustering diarizer (MarbleNet + TitaNet + spectral (+MSDD)) | 구형 | 캐스케이드 | 설정값(max_num_speakers) | 오프라인 | oracle_num_speakers | NGC 모델별로 다름 | 모델별로 다름 |
| 3D-Speaker (Alibaba) | 2024–25 | VAD + 임베딩 + 클러스터링 (+pyannote seg-3.0 겹침 검출) | 클러스터링 | 오프라인 | speaker_num 인자 | 코드 Apache-2.0 | 코드는 가능, 사용하는 pyannote 모델은 gated |

#### pyannote
- speaker-diarization-3.1은 MIT 라이선스이고, Hugging Face에서 조건에 동의해야 받을 수 있는 gated 모델이다. pyannote/segmentation-3.0 조건에도 동의해야 한다. onnxruntime 의존성이 없어지고 세그멘테이션과 임베딩이 순수 PyTorch로 동작한다. [높음] — [HF 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- 3.1의 화자 수 지정 방식은 `num_speakers=2`, `min_speakers=2, max_speakers=5`이다. 벤치마크 수치는 "완전 자동" 조건이다. 수동 VAD, 화자 수 지정, 데이터셋별 튜닝을 모두 쓰지 않았고, collar 0에 ovl 포함이다. [높음] — [HF 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- 3.1 DER은 다음과 같다(collar 0, ovl 포함). AMI array1 ch1(SDM, only_words) 22.4%이고 FA 3.8, Miss 11.2, Conf 7.5로 나뉜다. AliMeeting ch1 24.4%(FA 4.4, Miss 10.0, Conf 10.0), AISHELL-4 12.2%, DIHARD3 full 21.7%, MSDWild 25.3%, VoxConverse v0.3 11.3%, AMI headset mix 18.8%이다. [높음] — [HF 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- community-1은 CC-BY-4.0이며 gated이고, pyannote.audio 4.x용이다. 표는 2025-09에 갱신되었다(3.1 / community-1 / precision-2 순, collar 0, ovl 포함, 완전 자동). [높음] — [HF community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
  - AMI SDM 22.7 / **19.9** / 15.6
  - AliMeeting ch1 24.5 / **20.3** / 15.2
  - AISHELL-4 12.2 / 11.7 / 11.4
  - DIHARD3 full 21.4 / 20.2 / 14.7
  - MSDWild 25.4 / 22.8 / 17.3
  - VoxConverse 11.2 / 11.2 / 8.5
  - CALLHOME p2 28.5 / 26.7 / 16.6
  - NOTSOFAR는 표에 없다.
  - 주의: 같은 3.1인데 3.1 카드(22.4/24.4/21.7)와 community-1 카드(22.7/24.5/21.4)의 수치가 조금 다르다. 재측정 때문으로 보인다.
- community-1은 `output.exclusive_speaker_diarization`(한 시점에 한 화자만 남기는 출력)을 제공하고, 입력을 모노 16kHz로 다운믹스하고 리샘플링한다. 기본 실행 장치는 CPU이므로 `pipeline.to(torch.device("cuda"))`를 호출해야 GPU를 쓴다. [높음] — [HF community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
- pyannote 블로그에 따르면 community-1은 3.1보다 화자 혼동(confusion)이 "marked reductions"만큼 줄었고 세그멘테이션(VAD, 겹침 검출) 성능은 3.1과 같다. exclusive 모드는 precision-2용으로 먼저 개발되었다. 정량 수치는 블로그에 없다. [중간] — [pyannote blog](https://pyannote.ai/blog/community-1)
- community-1이 클러스터링을 AHC에서 VBx로 바꿨다는 서술은 2차 출처에 있다. [중간] — [alphasignal](https://alphasignal.ai/model/pyannote-ships-community-1-to-fix-broken-speaker-counting-for-140k-users)
  - 근거: BUT의 VBx 논문에 나온 "pyannote v3.1 + cVBx" 수치(AISHELL-4 11.7, MSDWild 22.8, DIHARD3 20.2, RAMC 20.8, VoxConverse 11.2)가 community-1 카드 수치와 정확히 같다. 다만 AMI와 AliMeeting 값(20.3 / 19.9)은 카드와 서로 뒤바뀌어 있다. — [arXiv 2510.19572](https://arxiv.org/pdf/2510.19572)
- pyannote.audio 릴리스: 최신은 4.2.0(12월 3일, 연도 미표기)이다. 4.1.0부터 Python 3.11 이상이 필요하다. 4.0.2에서 `Pipeline.cuda()`와 preload 옵션이 추가되었다. [중간, 연도 표기가 모호함] — [GitHub releases](https://github.com/pyannote/pyannote-audio/releases)
- pyannote.audio 코드 라이선스는 MIT이다. [높음] — [GitHub](https://github.com/pyannote/pyannote-audio)
- precision-2는 pyannoteAI API로만 쓸 수 있고, 로컬 community-1과 한 줄 차이로 전환된다. 셀프 호스팅 언급은 없다. [중간] — [pyannote blog](https://pyannote.ai/blog/community-1)

#### DiariZen (BUT Speech@FIT)
- README 표는 collar 0이고, 모든 데이터셋에 같은 클러스터링 하이퍼파라미터를 썼으며 도메인 적응이 없다. NOTSOFAR-1은 단일 채널만 썼다. 수치는 pyannote 3.1 / Base-s80 / Large-s80 / **Large-s80-v2** 순이다. [높음] — [GitHub DiariZen](https://github.com/BUTSpeechFIT/DiariZen)
  - AMI-SDM 22.4 / 15.8 / 14.0 / **13.9**
  - AliMeeting far 24.4 / 14.1 / 12.5 / **10.8**
  - NOTSOFAR-1 SC – / 20.3 / 17.9 / **16.7**
  - MSDWild 25.3 / 17.4 / 15.6 / 15.8
  - DIHARD3 21.7 / 15.9 / 14.5 / 14.5
  - VoxConverse 11.3 / 9.7 / 9.2 / 9.1
  - AISHELL-4 12.2 / 10.7 / 9.8 / 10.1
  - RAMC 22.2 / 11.4 / 11.0 / 11.0
- 라이선스는 코드가 MIT이고 가중치가 CC BY-NC 4.0이다. README에는 "research and academic purposes only"라고 되어 있고, 상업 라이선스를 부여하지 않는다고 명시되어 있다. [높음] — [GitHub DiariZen](https://github.com/BUTSpeechFIT/DiariZen)
- 변경 이력: 2025-06-03에 pruning 레시피와 신모델, 2025-12-09에 Large-s80-v2 벤치마크, 2026-01-31에 multi-channel WavLM 지원이 추가되었다. [높음] — [GitHub DiariZen](https://github.com/BUTSpeechFIT/DiariZen)
- 구조: 로컬 EEND는 WavLM과 Conformer로 되어 있고 powerset loss로 학습한다. 청크당 최대 4명, 동시 최대 2명이다. 임베딩은 WeSpeaker ResNet34-LM이고, VBx의 PLDA는 VoxCeleb2로 학습했다. Large 모델은 WavLM Large 파라미터의 80%를 structured pruning으로 제거했다. [높음] — [arXiv 2510.19572](https://arxiv.org/pdf/2510.19572)
- 모델 크기는 diarizen-wavlm-large-s80-md 278MB, 임베딩 27MB이다. 튜토리얼 예제는 H200 GPU, Python 3.9, PyTorch 2.1.2 환경을 썼다. [높음] — [arXiv 2604.21507 DiariZen 튜토리얼](https://arxiv.org/pdf/2604.21507)

#### NVIDIA NeMo 계열
- **diar_sortformer_4spk-v1(오프라인)**: CC-BY-NC-4.0, 최대 4명, 오프라인 전용이다. 녹음 길이 상한은 RTX A6000 48GB 기준 약 12분이고 GPU 메모리에 따라 달라진다. 주로 영어로 학습했다. [높음] — [HF v1](https://huggingface.co/nvidia/diar_sortformer_4spk-v1)
  - DIHARD3-Eval ≤4명: 16.28%(후처리 시 14.76), collar 0
  - CALLHOME-part2: 2명 6.49%, 3명 10.01%, 4명 14.14%, collar 0.25
  - 모든 평가가 ovl 포함이다.
  - 학습 데이터에 AMI, AISHELL-4, ICSI, VoxConverse가 들어 있어 AMI 평가 수치는 없다.
- **diar_streaming_sortformer_4spk-v2**: CC-BY-4.0, 최대 4명이며 5명 이상에서는 성능이 떨어진다. [높음] — [HF streaming v2](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2)
  - DIHARD3 full: 19.68%(30.4초 지연, 후처리 없음)
  - DIHARD3 ≥5명: 40.74%
  - 0.32초 지연에서는 20.19%
  - collar 0, ovl 포함
- **4spk-v2.1**은 v2보다 정확도가 개선되었고 voice-agent 예제의 이전 기본값이었다. [중간] — [NVIDIA voice-agent docs](https://docs.nvidia.com/nemo/labs-voice-agent/about/core-concepts/speech-pipeline/speaker-diarization)
- **Nemotron-3-Diarization**(신규, 2026-09-23 공개)
  - 라이선스는 OpenMDW License v1.1이며 "ready for commercial or non-commercial use"로 명시되어 있다. 파라미터 약 100M(99.2M), 출력 8채널(최대 8명)이다. [높음] — [HF Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
  - 스트리밍과 오프라인형(30.4초 입력 버퍼)을 모두 지원하고, 청크 추론이라 오디오 길이 상한이 없다. [높음] — [HF Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
  - DER(collar 0, ovl 포함; CALLHOME만 collar 0.25). Nemotron 30.4초 / Nemotron 0.32초 / 베이스라인 4spk-v2.1(30.4초) 순이다. [높음, 단 참조 레이블 주의] — [HF Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
    - DIHARD3 12.73 / 13.55 / 19.09
    - AMI SDM **11.14** / 12.95 / 21.42
    - AliMeeting Far **10.47** / 11.60 / 13.69
    - NOTSOFAR1 SC **11.00** / 14.53 / 30.49
    - CALLHOME-P2 9.10 / 11.32 / 10.32
    - **주의**: AMI, AliMeeting, NOTSOFAR1은 NVIDIA가 만든 forced-alignment 참조 레이블로 채점했다. 카드도 다른 참조로 낸 결과와는 비교할 수 없다고 경고한다.
  - 공개된 별도 리포 Nemotron-3-Diarization-preview는 "evaluation-only"라는 보도가 있다. 쓰려는 리포의 라이선스를 반드시 확인해야 한다. [낮음–중간] — [runtimewire](https://runtimewire.com/article/nvidia-nemotron-diarization-eight-speakers-open-weights), [HF preview](https://huggingface.co/nvidia/Nemotron-3-Diarization-preview)
  - 화자 수 지정 기능은 카드에 언급이 없다. [중간, 부재 확인] — [HF Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
- **NeMo clustering diarizer**: 구성은 MarbleNet VAD, TitaNet 임베딩, spectral clustering이다. 공식 문서 모델 페이지는 Sortformer(오프라인과 온라인)와 Streaming Sortformer를 함께 소개한다. [높음] — [NeMo docs models](https://docs.nvidia.com/nemo/speech/latest/asr/speaker_diarization/models.html)
  - 설정 `oracle_num_speakers=True`이면 manifest의 화자 수를 쓰고, 그때는 `max_num_speakers`가 무시된다. [중간, 2차 요약] — [NeMo configs](https://docs.nvidia.com/nemo/speech/latest/asr/speaker_diarization/configs.html)
  - diar_msdd_telephonic은 Fisher 전화 음성으로만 학습해 다른 음향 조건에서는 성능 저하가 예상된다. [중간] — [NGC diar_msdd_telephonic](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/diar_msdd_telephonic)
  - MSDD 논문의 CH109 DER은 약 0.7%(DER_A 조건)이고, 화자 수를 1–8명 범위에서 추정한다. 다만 조건이 다르므로 회의 데이터와 비교할 수 없다. [중간] — [arXiv 2203.15974](https://arxiv.org/pdf/2203.15974)

#### 3D-Speaker (Alibaba/ModelScope)
- 코드 라이선스는 Apache-2.0이다. [높음] — [GitHub API로 확인한 3D-Speaker 리포](https://github.com/modelscope/3D-Speaker)
- 화자 분리 레시피 표는 겹침 검출 사용 시 AliMeeting 19.73%, AMI_SDM 21.76%, AISHELL-4 10.30%, VoxConverse 11.75%이다. 겹침 검출을 쓰지 않으면 AliMeeting 32.79%, AMI_SDM 35.76%이다. 채점 조건(collar)은 명시되어 있지 않다. 겹침 검출은 pyannote/segmentation-3.0(gated)을 쓴다. [높음, 조건 미상] — [3D-Speaker diarization](https://github.com/modelscope/3D-Speaker/tree/main/egs/3dspeaker/speaker-diarization)
- 같은 표에서 비교 대상인 DiariZen_WavLM의 VoxConverse 값이 28.39%로 나온다. DiariZen 자체 README의 9.1–9.7%와 크게 모순되므로, 비교 열을 그대로 믿으면 안 된다. [중간] — [3D-Speaker](https://github.com/modelscope/3D-Speaker/tree/main/egs/3dspeaker/speaker-diarization) vs [DiariZen](https://github.com/BUTSpeechFIT/DiariZen)
- API에는 `speaker_num` 인자가 있다. 30초 미만의 짧은 오디오와 화자가 많은 경우 성능이 약하다고 스스로 밝힌다. [높음] — [3D-Speaker diarization](https://github.com/modelscope/3D-Speaker/tree/main/egs/3dspeaker/speaker-diarization)

#### WeSpeaker, EEND, VBx
- WeSpeaker 코드는 Apache-2.0이다. [높음] — [GitHub wespeaker](https://github.com/wenet-e2e/wespeaker)
- 탁상 롤플레잉(TTRPG) 연구에서 WeSpeaker 1.2.0의 AMI 평균 DER은 0.19, pyannote 3.1은 0.12였다. TTRPG 데이터에서 WeSpeaker는 화자 수를 크게 과소 추정했다. [높음] — [arXiv 2502.12714](https://arxiv.org/pdf/2502.12714)
- Hitachi EEND(EEND-EDA 원 구현) 코드는 MIT이다. [높음] — [GitHub hitachi-speech/EEND](https://github.com/hitachi-speech/EEND)
- EEND 계열은 화자 수를 과소 추정하는 경향이 있다(학위논문의 관련연구 서술). [중간] — [Radboud 학위논문](https://cs.ru.nl/bachelors-theses/2024/Mohamad_Naseb_Aljalab___1071472___Oracle_Component_Analysis_on_Pyannote_speaker-diarization-3.1_Pipeline.pdf)
- 현재 오픈 SOTA는 DiariZen과 community-1 모두 "EEND 로컬 세그멘테이션 + 임베딩 클러스터링(VBx)" 구조, 즉 EEND-VC 계열이다. [높음] — [arXiv 2510.19572](https://arxiv.org/pdf/2510.19572)

#### 챌린지 동향
- **NOTSOFAR-1 (CHiME-8)**: 순위 지표가 DER이 아니라 tcpWER였다. 단일 채널(SC) 트랙 1위인 USTC는 Conformer 겹침 검출, 겹침 구간 CSS 분리, 클러스터링(CSD), NSD-MS2S를 썼다. [높음] — [NOTSOFAR-1 summary](https://arxiv.org/html/2501.17304v2)
  - 자체 보고 DER은 USTC 14.19%(dev-set-2), BUT/JHU SC 10.9%이며 조건이 서로 달라 비교할 수 없다.
  - 논문은 "DER는 최종 ASR 정확도를 덜 신뢰성 있게 예측한다"고 결론짓는다.
- **DISPLACE**: 2025년판은 찾지 못했다. 2026년의 DISPLACE-M(의료 대화)에서 TCG CREST는 DiariZen + AHC 조합으로 SpeechBrain 베이스라인보다 DER을 약 39% 상대 감소시켰다(자체 보고). [중간] — [arXiv 2603.02030](https://arxiv.org/pdf/2603.02030v3)
- **SLT 2026 논문 "Speaker-Activity-Conditioned WavLM Speaker Embeddings"**(BUT와 NTT 공저, 2026-10): 실제 회의 데이터로 미세조정해 EEND-VC의 화자 혼동을 줄였다고 보고한다. 초록 페이지에는 수치와 코드 공개 정보가 없다. [중간] — [arXiv 2610.25183](https://arxiv.org/abs/2610.25183)

### Inferences
- 상업 이용 가능, 화자 5명 이상 지원, 셀프 호스팅이라는 세 조건을 모두 만족하는 최신 후보는 Nemotron-3-Diarization과 pyannote community-1 두 가지로 압축된다. Streaming Sortformer v2/v2.1(CC-BY-4.0)은 상업 이용은 가능하지만 4명 제한이 있다. 2–4명 회의라면 쓸 수 있으나, 5명이 되면 4명 초과로 성능이 급격히 떨어진다(DIHARD3 ≥5명 40.74%).
- DiariZen은 코드가 MIT라서, 이론적으로는 자체 데이터로 재학습해 상업 이용 가능한 가중치를 만들 수 있다(추정). 다만 WavLM 사전학습 가중치 자체의 라이선스는 이번 조사에서 확인하지 못했다.
- community-1과 3D-Speaker 겹침 검출은 모두 pyannote/segmentation-3.0에 의존한다. 사실상 pyannote 세그멘테이션이 오픈 진영의 공통 부품이다.

### Gaps
- EEND-EDA, EEND-VC, 원조 VBx, WeSpeaker 레시피를 AMI SDM, AliMeeting far, NOTSOFAR SC에서 동일 조건으로 비교한 최신 수치는 이번 조사에서 확보하지 못했다.
- NeMo clustering diarizer(TitaNet + MSDD)의 AMI, AliMeeting 원거리 DER 공식 수치도 찾지 못했다. NGC 카드는 전화 음성(CH109) 수치만 있다.
- Nemotron-3-Diarization에 화자 수를 강제로 지정하거나 상한을 거는 방법이 있는지는 카드에 없다. 후처리로 화자를 병합하는 방식이 가능한지는 직접 검증해야 한다.
- DISPLACE 2024의 최종 순위와 시스템별 DER은 찾지 못했다.

---

## Q2. 단일 채널 원거리 회의 오디오에서 현재 가장 낮은 DER은 어느 모델인가 (채점 조건 포함)

### Takeaway
같은 조건(collar 0, ovl 포함, 표준 참조 레이블)에서 공개 오픈웨이트 최저는 **DiariZen Large-s80-v2**로, AMI-SDM 13.9%, AliMeeting far 10.8%, NOTSOFAR-1 SC 16.7%다. 상업 이용 가능한 모델 중 이 조건으로 비교 가능한 것은 **pyannote community-1**(AMI SDM 19.9%, AliMeeting 20.3%)이다. **Nemotron-3-Diarization**은 AMI SDM 11.14%, AliMeeting far 10.47%, NOTSOFAR SC 11.00%로 수치상 가장 낮지만, NVIDIA 자체 forced-alignment 참조로 채점한 값이라 앞의 두 모델과 직접 비교할 수 없다.

### Cited Findings
- AMI-SDM, AliMeeting far, NOTSOFAR-1 SC의 DiariZen Large-s80-v2 수치는 13.9 / 10.8 / 16.7%(collar 0, 도메인 적응 없음)이다. 같은 표에서 pyannote 3.1은 AMI-SDM 22.4, AliMeeting 24.4다. [높음] — [DiariZen README](https://github.com/BUTSpeechFIT/DiariZen)
- DiariZen Large + cVBx의 수치는 AMI 13.9, AliMeeting 12.4, NOTSOFAR 17.9, MSDWild 15.6, DIHARD3 14.6, VoxConverse 8.8, 8개 데이터셋 평균 13.0이다(collar 0). 논문은 이를 "2025-06 기준 SOTA(평균 13.8)를 넘었다"고 표현하며, 비교 대상 SOTA는 데이터셋별 미세조정 결과라 낙관적일 수 있다고 주석을 단다. [높음] — [arXiv 2510.19572 Table 2](https://arxiv.org/pdf/2510.19572)
- community-1의 AMI SDM은 19.9, AliMeeting ch1은 20.3이고, precision-2(API)는 각각 15.6, 15.2이다(collar 0, ovl 포함, 완전 자동). [높음] — [HF community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
- Nemotron-3-Diarization(30.4초 버퍼)의 수치는 AMI SDM 11.14, AliMeeting Far 10.47, NOTSOFAR1 SC 11.00이다(collar 0, ovl 포함, forced-alignment 참조). 카드에는 "다른 참조로 낸 결과와 비교 불가"라는 경고가 있다. [높음] — [HF Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
- NVIDIA가 발표한 VoiceArena Diarization-Bench 결과에서 Nemotron-3는 DER 14.72%로 12개 시스템 중 1위였고, 2위는 19.3%(시스템명 미공개)였다. [중간] — [mixed-news](https://mixed-news.com/en/nvidia-nemotron-3-diarization-eight-speakers-100m-parameters/)
  - 벤치는 영어 139개 대화(약 22시간)로 구성되며, collar 0, ovl 포함, 시스템 VAD 조건이다.
  - 순위는 NVIDIA 게시물에서 나온 것이라 독립 검증이 아니다.
- ETH의 2025-09 벤치마크(**collar 0.25**, ovl 포함)에서는 pyannoteAI가 전체 DER 11.2%로 1위였고 DiariZen이 13.3%였다. Sortformer v2-streaming은 AliMeeting에서 7.0%였다. collar 0.25 조건이라 위의 collar 0 수치보다 낮게 나온다. [높음] — [arXiv 2509.26177](https://arxiv.org/html/2509.26177v1)
- 3D-Speaker(겹침 검출 사용)는 AMI_SDM 21.76%, AliMeeting 19.73%이며 채점 조건이 명시되어 있지 않다. [높음, 조건 미상] — [3D-Speaker](https://github.com/modelscope/3D-Speaker/tree/main/egs/3dspeaker/speaker-diarization)
- 3.1 기준으로 원거리(AMI SDM) 오류는 Miss 11.2 > Conf 7.5 > FA 3.8 순이다. 원거리 조건에서는 놓친 발화(주로 겹침과 작은 목소리)가 가장 큰 오류 성분이다. [높음] — [HF 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- ETH 벤치마크에서도 대부분 모델의 주된 오류는 missed speech였고, Sortformer는 상대적으로 confusion 비중이 컸다. [높음] — [arXiv 2509.26177](https://arxiv.org/html/2509.26177v1)
- 원거리 회의는 AMI SDM이 회의당 3–4명(평균 34.1분), AliMeeting이 2–4명(32.4분), NOTSOFAR가 3–7명(6.3분)이다. [높음] — [arXiv 2510.19572 Table 2 헤더](https://arxiv.org/pdf/2510.19572)

### Inferences
- 같은 조건에서 비교하면, 상업 가능 모델 중 community-1(AMI SDM 19.9)과 상업 불가 최고인 DiariZen(13.9)의 차이는 약 6%p다. Nemotron-3의 실제 위치는 같은 참조 레이블로 재채점하기 전까지 알 수 없다. 우리 녹음 데이터로 직접 측정하는 것이 유일하게 확실한 비교 방법이다.
- Nemotron 표 안에서는 같은 참조 레이블로 베이스라인 v2.1(AMI SDM 21.42, NOTSOFAR SC 30.49)과 비교했으므로, 4spk 계열 대비 큰 개선이라는 점은 신뢰할 만하다.
- 노트북 마이크 1개 조건은 AMI SDM, AliMeeting far, NOTSOFAR SC와 가장 비슷하다. 그중 NOTSOFAR SC가 상용 노트북이나 회의 장비 녹음에 가장 가깝다(추정).

### Gaps
- Nemotron-3-Diarization을 DiariZen, pyannote와 같은 표준 참조 RTTM으로 채점한 제3자 수치는 아직 찾지 못했다.
- 2026년 하반기의 독립 리더보드(예: VoiceArena v1 최종 결과)가 나왔는지 확인하지 못했다.

---

## Q3. 실제 화자 수를 알려주면 자동 추정 대비 DER이 얼마나 좋아지는가

### Takeaway
일관된 개선 근거는 없다. 클러스터링 기반 pyannote 3.1에서는 화자 수를 강제로 지정했더니 오히려 confusion이 늘었다는 보고가 2건 있다. 반면 화자 수 추정 오류(특히 2명을 1명으로 합치는 경우)는 DER을 크게 악화시킨다. 따라서 하드 지정(`num_speakers`)보다 범위 지정(`min/max_speakers`)이 안전하고, 우리 데이터로 직접 A/B 비교해야 한다. 공식 벤치마크 수치는 모두 "완전 자동(화자 수 미지정)" 조건이다.

### Cited Findings
- pyannote 3.1과 community-1의 공식 DER은 화자 수를 주지 않은 완전 자동 조건이다. 화자 수를 지정한 경우의 공식 수치는 카드에 없다. [높음] — [HF 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1), [HF community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
- TTRPG 연구는 pyannote 3.1에 실제 화자 수를 줬을 때 confusion이 오히려 늘었다고 보고한다. AMI 0.034→0.19(+459%), ICSI 0.022→0.15(+582%), TTRPG 0.12→0.15(+25%)였다. WeSpeaker에서는 AMI 0.022→0.018(−19%), ICSI 0.012→0.019(+58%)였다. 저자들도 예상과 반대 결과라고 적었다. [높음, 단일 연구] — [arXiv 2502.12714](https://arxiv.org/pdf/2502.12714)
- Radboud 학위논문(pyannote 3.1, AMI)의 베이스라인 DER은 18.80%(MD 9.53, FA 3.57, Conf 5.71)였다. [높음, 학부 논문] — [Radboud 학위논문](https://cs.ru.nl/bachelors-theses/2024/Mohamad_Naseb_Aljalab___1071472___Oracle_Component_Analysis_on_Pyannote_speaker-diarization-3.1_Pipeline.pdf)
  - 화자 수를 고정한 "closed clustering"에서는 confusion이 312% 증가했다(oracle 세그멘테이션 조건). 남는 클러스터를 가장 가까운 클러스터에 억지로 병합하면서 잘못된 화자에 붙는다는 설명이다.
  - oracle 세그멘테이션 조건에서 겹침 구간이 confusion의 약 75%를 차지했고, 이는 전체 발화 시간의 약 11%에 해당한다.
- Transcribe-to-Diarize(E2E SA-ASR 기반)의 평균 DER은 화자 수 추정 시 8.4%, 실제 화자 수를 주면 7.9%로 개선 폭이 작았다. 검색 스니펫으로만 확인했다. [낮음–중간] — [arXiv 2110.03151](https://arxiv.org/pdf/2110.03151)
- DiariZen 계열의 화자 수 추정 오류(MSCE)는 pyannote식 AHC에서 평균 0.78이었고, cVBx(짧은 구간 임베딩 필터링과 제약 재할당)로 0.38까지 줄었다. 이때 DER은 14.5→13.0으로 내려갔다. 화자 수 추정 개선이 DER 개선으로 이어진 사례다. [높음] — [arXiv 2510.19572](https://arxiv.org/pdf/2510.19572)
- 같은 논문에서 2명 대화 데이터셋(RAMC, 2–2명)의 MSCE는 cVBx 0.09, cAHC-ASC 0.02로 거의 정확했다. [높음] — [arXiv 2510.19572](https://arxiv.org/pdf/2510.19572)
- DiariZen에 프레임 단위 oracle 화자 수를 FiLM으로 주입한 topline은 매크로 DER 4.9%였고, 단일 채널 베이스라인은 12.2%였다. 이것은 "전체 화자 수"가 아니라 "프레임별 동시 화자 수" oracle이므로 다른 개념이다. [중간] — [arXiv 2601.02231](https://arxiv.org/pdf/2601.02231)
- NOTSOFAR-1 요약은 정확한 화자 계수가 TS-VAD 초기화에 결정적이라고 하며, 여러 팀이 전용 speaker-counting 모듈을 만들었다고 전한다. [높음] — [NOTSOFAR-1 summary](https://arxiv.org/html/2501.17304v2)
- Nemotron-3는 NOTSOFAR1 MHM(3–7명)에서 화자 수 정확도 93.75%로, 베이스라인 35.00%보다 크게 높았다. [중간] — [mixed-news](https://mixed-news.com/en/nvidia-nemotron-3-diarization-eight-speakers-100m-parameters/)
- 한국어 전화 파인튜닝 사례에서는 `num_speakers=2`를 지정하면 클러스터링 임계값 튜닝이 효과가 없다고 한다. 화자 수가 고정되면 임계값이 무시되기 때문이다. [높음] — [HF batispeak-diarize](https://huggingface.co/batiai/batispeak-diarize)

### Inferences
- 2명 대화에서 자동 추정이 1명으로 합쳐 버리면 confusion이 최대 수십 %가 된다(산술적 추정). 이 실패 모드를 막는 데에는 `min_speakers=2`가 가장 저렴한 방어책이다. 반대로 `num_speakers`를 실제보다 크게 주거나, 숨은 잡음 클러스터가 있는 상태에서 정확한 수를 강제하면 위 연구처럼 오히려 악화될 수 있다.
- 따라서 회의 앱 UX에서 "참석자 수"를 입력받는다면 `min_speakers=max_speakers=N`과 `min_speakers=N-1, max_speakers=N+1` 등을 우리 한국어 원거리 녹음으로 A/B 비교해 결정해야 한다.

### Gaps
- 최신 모델(community-1, DiariZen v2, Nemotron-3)에서 "화자 수 지정 vs 자동"을 같은 데이터로 비교한 공개 수치는 찾지 못했다.
- EEND-EDA 계열의 oracle 화자 수 대 추정 화자 수 비교 수치는 이번에 확보하지 못했다.

---

## Q4. 목소리가 비슷한 2인 대화(같은 성별, 비슷한 나이)에서의 동작과 도움이 되는 기법

### Takeaway
pyannote 3.1과 NeMo Sortformer 모두 비슷한 목소리를 합치거나 바꿔치기하는 경향이 문서와 연구로 확인된다. NVIDIA는 공식 문서에서 이를 한계로 명시한다. 완화책으로 근거가 있는 것은 다음과 같다.
- 클러스터링 개선: VBx와 짧은 구간 임베딩 필터링(cVBx)
- 화자 수 하한 지정
- 도메인 데이터로 세그멘테이션 미세조정(한국어 전화 사례에서 DER 25.9→13.2%)
- 실제 회의 데이터로 학습한 겹침 인지형 임베딩

### Cited Findings
- NVIDIA 공식 voice-agent 문서는 Sortformer 계열이 "more likely to merge or swap similar-sounding speakers and accents"하며 "works best when the voices are clearly distinct"라고 쓴다. 기본 모델(Nemotron-3-Diarization)도 "not robust to noise"라고 명시한다. [높음] — [NVIDIA voice-agent docs](https://docs.nvidia.com/nemo/labs-voice-agent/about/core-concepts/speech-pipeline/speaker-diarization)
- TTRPG 연구(pyannote 3.1)에서는 화자 수를 주지 않으면 남성 화자 M1과 M2가 하나로 "merged"되었다. 화자 수를 줘도 모든 남성 화자가 같은 예측 화자에 매핑되었다. [높음] — [arXiv 2502.12714](https://arxiv.org/pdf/2502.12714)
- whisper-diarization 이슈에서는 비슷한 음높이와 억양을 가진 남성 3명의 화자 배정이 "pretty much random"이었고, whisperX(pyannote 기반)에서도 거의 같았다는 사용자 보고가 있다. [중간, 사용자 보고] — [GitLab issue #2](https://gitlab.com/aadnk/whisper-diarization/-/issues/2)
- 한국어 유아-양육자 녹음(2명, collar 0.16, 화자 수 미지정, 최대 4명 설정)에서 결과는 다음과 같았다. 논문은 pyannote의 실패를 아동과 양육자(고음의 '애교' 말투) 음향이 비슷해 체계적으로 분리하지 못한 탓으로 돌린다. [높음] — [arXiv 2606.10213](https://arxiv.org/html/2606.10213)
  - NeMo SortFormer: DER 33.04%, 화자 수 정확도 88.68%
  - pyannote: DER 154.36%, 화자 수 정확도 62.26%
  - SpeechBrain: DER 136.21%
- 성별과 화자 분리 정확도의 상관은 임베딩 모델이 특정 음향 특성을 다루기 어려워하는 데서 올 수 있다는 분석이 있다. [중간] — [arXiv 2106.05792](https://arxiv.org/pdf/2106.05792v1)
- pyannote 3.1의 AHC는 두 클러스터 중심이 임계값보다 가까우면 병합한다. 그래서 임베딩이 가까운 비슷한 목소리는 한 클러스터가 되기 쉽다. [중간] — [Praat 매뉴얼 (adapted pyannote)](https://www.fon.hum.uva.nl/praat/manual/speaker_diarization_with_adapted_pyannote_audio.html)
- **완화 기법 1: cVBx와 짧은 구간 필터링.** 짧거나 겹친 구간에서 뽑은 임베딩이 가짜 클러스터를 만들므로, 이를 클러스터링에서 빼고 나중에 재할당하는 방식이다. 이 방식으로 MSCE 0.78→0.38, 평균 DER 14.5→13.0을 얻었다. 필터링을 끄면 AMI 13.9→16.6, AliMeeting 12.4→13.9로 악화되었다. [높음] — [arXiv 2510.19572](https://arxiv.org/pdf/2510.19572)
- **완화 기법 2: 겹침 인지 세그멘테이션.** 3D-Speaker는 겹침 검출(pyannote seg-3.0)을 켜면 AliMeeting 32.79→19.73%, AMI_SDM 35.76→21.76%로 좋아졌다. [높음] — [3D-Speaker](https://github.com/modelscope/3D-Speaker/tree/main/egs/3dspeaker/speaker-diarization)
- **완화 기법 3: 도메인 미세조정.** pyannote segmentation-3.0만 한국어 합성 데이터(KconfSpeech 기반 24.1시간)로 미세조정했더니, 실제 한국어 통화 3건에서 평균 DER이 25.9%→13.2%가 되었다. 조건은 num_speakers=2, collar 0.5, Clova RTTM 참조이며, Clova 참조의 1초 단위 해상도 때문에 절대값은 거칠다고 저자가 밝힌다. [높음, 표본 3건] — [HF batispeak-diarize](https://huggingface.co/batiai/batispeak-diarize)
- **완화 기법 4: speaker-activity-conditioned WavLM 임베딩.** 겹침 구간을 버리지 않고 화자 활동 정보를 주입한 임베딩을 실제 회의 데이터로 미세조정해 confusion을 줄였다(SLT 2026). [중간, 수치 미확인] — [arXiv 2610.25183](https://arxiv.org/abs/2610.25183)
- **완화 기법 5: 임계값 조정.** NVIDIA 문서는 `diar.threshold`(기본 0.5)를 낮추면 검출이 더 민감해진다고 안내한다. 다만 이는 발화 검출 민감도이지 화자 구분 임계값은 아니다. [높음] — [NVIDIA voice-agent docs](https://docs.nvidia.com/nemo/labs-voice-agent/about/core-concepts/speech-pipeline/speaker-diarization)
- 2명 대화 성능을 보면, Nemotron-3는 CALLHOME-Part2의 2명 부분집합에서 5.98%로 베이스라인 5.68%보다 약간 나빴다. 5–8명에서 강점이 있고 2명에서는 개선이 없다는 뜻이다. [중간] — [mixed-news](https://mixed-news.com/en/nvidia-nemotron-3-diarization-eight-speakers-100m-parameters/)
- ETH 벤치마크에서 pyannoteAI는 2명 9.9%, 5명 이상 6.6%였다. 2명 대화가 반드시 쉬운 것은 아니라는 근거다(collar 0.25). [높음] — [arXiv 2509.26177](https://arxiv.org/html/2509.26177v1)

### Inferences
- 같은 성별 2인 회의에서 가장 흔한 실패는 "1명으로 병합"일 것이다(추정). `min_speakers=2` 또는 화자 수 입력으로 이 모드는 막을 수 있다. 다만 막은 뒤에도 구간별 바꿔치기(swap)는 남는다(TTRPG 결과).
- 원거리 단일 마이크에서는 잔향 때문에 임베딩 간 거리가 더 줄어든다(추정, 직접 근거 없음). 그래서 한국어 원거리 녹음 수십 건으로 클러스터링 임계값과 화자 수 설정을 튜닝하는 단계가 필요하다.
- E2E 계열(Sortformer, Nemotron)은 화자를 슬롯 단위로 직접 예측하므로 클러스터링 임계값이라는 손잡이가 없다. 문제가 생기면 미세조정 외에 손쓸 방법이 적다(추정).

### Gaps
- 같은 성별 2인 대화를 따로 떼어 DER을 보고한 체계적 벤치마크는 찾지 못했다.
- pyannote 공식 GitHub에서 "similar voices merged" 이슈의 메인테이너 답변은 확인하지 못했다.

---

## Q5. 한국어: 화자 분리 결과, 논문, 데이터셋, AI Hub 접근과 라이선스

### Takeaway
한국어 원거리 회의 화자 분리의 공개 DER 벤치마크는 사실상 없다. 다음 두 가지가 확인되었다.
- 한국어 수치는 유아-양육자 녹음(Sortformer 33%, pyannote 154%)과 한국어 전화 3건(pyannote 25.9% → 미세조정 13.2%)뿐이다.
- 주요 모델 중 학습 언어에 한국어를 명시한 것은 없다. Nemotron-3는 영어, 중국어, 인도계 언어를 명시하고 "21개 언어 코퍼스"의 언어 목록은 밝히지 않는다.

AI Hub의 "주요 영역별 회의 음성인식 데이터"(7,000시간, 화자 라벨 포함)는 내국인만 신청할 수 있고 승인이 필요하다. 녹음 환경이 방송, 국회, 팟캐스트 위주라 노트북 원거리 조건과는 다를 가능성이 높다.

### Cited Findings
- Hugging Face의 한국어 전화 화자 분리 모델 카드에는 "Labeled Korean speaker-diarization data is effectively nonexistent"라는 문장이 있다. 저자들은 KconfSpeech(한국어 회의 음성)를 화자별로 잘라 8kHz 합성 통화로 만들어 학습했다(366명, 5,549클립, 300세션, 24.1시간). 라이선스는 BatiAI Community License v2.0이며, 연매출 10억 원 미만 등의 조건으로 무료다. [높음] — [HF batispeak-diarize](https://huggingface.co/batiai/batispeak-diarize)
- 한국어 유아-양육자 녹음 결과는 다음과 같다(2026). [높음] — [arXiv 2606.10213](https://arxiv.org/html/2606.10213)
  - Sortformer DER 33.04%, pyannote 154.36%(collar 0.16)
  - 녹음 장치는 참가자 본인의 스마트폰, 태블릿, 노트북이었다.
  - 대상은 회의가 아니다.
- 한국 학술지에는 단일 레이블 분류 방식의 E2E 화자 분할 연구가 있지만, LibriSpeech 시뮬레이션 데이터로 평가했으며 한국어 회의 데이터는 쓰지 않았다(검색 요약 기준). [낮음] — [KoreaScience](https://koreascience.kr/article/JAKO202335255554420.page?lang=ko)
- ETH의 2025 다국어 벤치마크는 영어, 중국어, 독일어, 일본어, 스페인어로 구성되어 한국어가 없다. [높음] — [arXiv 2509.26177](https://arxiv.org/html/2509.26177v1)
- Nemotron-3-Diarization의 명시 언어는 영어, 중국어, 힌디어, 칸나다어, 텔루구어, 벵골어와 "기타 언어"다. 21개 언어 코퍼스의 언어 목록은 미공개라 한국어 포함 여부를 확인할 수 없다. Sortformer v1과 v2는 "주로 영어로 학습, 비영어에서 성능 저하 가능"이라고 명시한다. [높음] — [HF Nemotron-3](https://huggingface.co/nvidia/Nemotron-3-Diarization), [HF v2](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2)
- **AI Hub "주요 영역별 회의 음성인식 데이터"(dataSetSn=464)**: [높음] — [AI Hub 464](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=464)
  - 규모는 7,000시간이다(2021년 구축).
  - 출처는 방송, 국회 기록, 팟캐스트, UCC, 자체 녹음이다. 마이크 종류와 원거리 여부는 명시되어 있지 않다.
  - 화자 라벨링이 포함되어 있고, WAV마다 JSON이 짝지어져 있으며, 억양구 단위로 전사되어 있다. 발화별 타임스탬프 필드는 페이지에서 명시적으로 확인하지 못했다.
  - 화자 규모 분포(발화 시간 비중)는 2인 32.30%, 3인 17.44%, 4인 10.60%이고 최대 45인까지 있다.
  - "내국인만 데이터 신청이 가능합니다"라고 되어 있으며, 승인 후 다운로드하거나 K-ICT 빅데이터센터 안심구역에서 쓸 수 있다.
  - 초판은 2022-07-28, 최신 v1.5는 2026-03-13(라벨링 데이터 수정)이다.
- 공공누리 AI 유형 정책에 따르면 공공저작물로 학습한 AI 모델은 상업적으로 이용할 수 있지만, 학습용 데이터 재판매는 금지다. 다만 이것이 AI Hub 데이터셋 개별 이용약관과 같은지는 확인하지 못했다. [중간, 적용 범위 불확실] — [정책브리핑](https://www.korea.kr/briefing/pressReleaseView.do?newsId=156790270)
- 2026-08-27 과기정통부는 「독자 AI 파운데이션 모델」 데이터 29종을 AI Hub에 공개했다. 2026-10에는 정부사업 산출 AI 학습데이터를 AI Hub로 연계·제공하도록 하는 AI기본법 개정안이 국무회의를 통과했다. [중간, 검색 요약] — [정책브리핑](https://www.korea.kr/briefing/pressReleaseView.do?newsId=156788357)

### Inferences
- 한국어 원거리 대면 회의의 DER은 자체 평가셋을 만들어 측정할 수밖에 없다. 화자 분리 자체는 언어 의존도가 비교적 낮은 음향 과제다(추정). 그러나 한국어 억양과 발화 리듬, 그리고 학습 분포에 한국어가 적다는 점 때문에 영어나 중국어 벤치마크 수치보다 나쁠 가능성을 전제해야 한다.
- AI Hub 464 데이터는 화자 라벨이 있어 세그멘테이션 미세조정이나 합성 회의 생성의 재료로 쓸 수 있다(batispeak의 KconfSpeech 방식과 유사). 하지만 방송과 국회 음원이라 노트북 원거리 조건과는 도메인 차이가 크다(추정). 원거리 조건은 RIR 합성이나 재녹음으로 보완해야 할 것이다.

### Gaps
- AI Hub 회의 데이터의 JSON 스키마에 발화 시작/종료 시각과 화자 ID가 실제로 들어 있는지 확인하지 못했다(라벨 형식이 이미지로만 제공됨).
- "한국어 대화 음성", 다화자 대화 등 다른 AI Hub 데이터셋 중 화자 분리용 시간 라벨이 있는 것을 특정하지 못했다.
- AI Hub 데이터셋별 이용약관(상업적 모델 학습 허용 여부, 외국 법인 사용 가능 여부)의 원문을 확인하지 못했다.
- KconfSpeech의 출처, 라이선스, 접근 방법을 확인하지 못했다.
- 한국어 회의 데이터로 community-1, DiariZen, Nemotron-3의 DER을 비교한 공개 결과는 찾지 못했다.

---

## Q6. 실무: GPU 추론 속도(1시간 회의 기준), 메모리, 라이선스, ARM64(aarch64) 호환성

### Takeaway
GPU에서 1시간 회의를 처리하는 데 걸리는 추론 시간(모델 추론만)은 다음과 같다. 상대적으로 DiariZen이 가장 느리지만 모두 실시간보다 훨씬 빠르다.

| 모델 | 1시간 처리 시간 (계산) | 측정 GPU |
|---|---|---|
| Nemotron-3 | 수 초 | Blackwell, BF16 |
| Sortformer | 약 17초 | A6000 |
| pyannote 3.1 | 약 80초 | A6000 |
| DiariZen | 약 3분 | A6000 |

ARM64의 핵심 리스크는 pyannote.audio 4.x가 의존하는 torchcodec에 aarch64 PyPI 휠이 없다는 점이다. Nemotron-3 카드는 DGX Spark(Blackwell)를 지원 하드웨어로 나열한다.

### Cited Findings
- ETH 벤치마크(RTX A6000, 모델 추론만, RTF는 클수록 빠름)의 평균 RTF는 Sortformer v2 214.3x, v2-streaming 209.5x, Sortformer(v1) 164.7x, pyannote 3.1 45.0x, DiariZen 20.2x였다. [높음] — [arXiv 2509.26177](https://arxiv.org/html/2509.26177v1)
  - 1시간(3,600초)으로 환산하면(계산) Sortformer v2는 약 17초, pyannote 3.1은 약 80초, DiariZen은 약 178초다.
- Nemotron-3-Diarization의 RTFx(Blackwell RTX PRO 5000, BF16, NeMo PyTorch)는 다음과 같다. [높음] — [HF Nemotron-3](https://huggingface.co/nvidia/Nemotron-3-Diarization)
  - 30.4초 버퍼, batch 1: eager 1340, compiled 4385 → 1시간 약 2.7초 / 0.8초(계산)
  - 0.32초 지연, batch 1: eager 12.5, compiled 54
  - batch 32 eager: 12196
- Streaming Sortformer v2의 RTF(RTX 6000 Ada, batch 1)는 30.4초 지연에서 0.002, 1.04초 지연에서 0.093, 0.32초 지연에서 0.180이다. [높음] — [HF streaming v2](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2)
- Sortformer v1(오프라인)의 RTFx는 DIHARD3에서 437(A6000)이다. 처리 가능한 길이는 약 12분이며 GPU 메모리에 의존하므로, 1시간 회의는 v1 단독으로는 한 번에 처리할 수 없다. [높음] — [HF v1](https://huggingface.co/nvidia/diar_sortformer_4spk-v1)
- 3D-Speaker는 CPU에서 RTF 0.03(겹침 검출 포함)이고, 같은 표에서 pyannote.audio는 0.19, DiariZen은 0.3이다. [높음, 측정 CPU 미상] — [3D-Speaker](https://github.com/modelscope/3D-Speaker/tree/main/egs/3dspeaker/speaker-diarization)
- DiariZen 튜토리얼에서는 30초 녹음 처리에 H200에서 60초 미만이 걸렸다(모델 로딩 포함). 이 수치는 처리량 지표로 쓰기 어렵다. [높음] — [arXiv 2604.21507](https://arxiv.org/pdf/2604.21507)
- pyannote 3.1과 community-1 카드에는 RTF 수치가 없다. GPU로 옮기려면 `.to(cuda)`를 호출해야 하고, preload를 쓰면 빨라질 수 있다고 한다. [높음] — [HF 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1), [HF community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
- **라이선스 요약** [높음]
  - pyannote 3.1: MIT, gated — [HF 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
  - pyannote community-1: CC-BY-4.0, gated — [HF community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
  - DiariZen: 가중치 CC BY-NC 4.0, 코드 MIT — [DiariZen](https://github.com/BUTSpeechFIT/DiariZen)
  - Sortformer v1: CC-BY-NC-4.0 — [HF v1](https://huggingface.co/nvidia/diar_sortformer_4spk-v1)
  - Streaming Sortformer v2: CC-BY-4.0 — [HF v2](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2)
  - Nemotron-3-Diarization: OpenMDW 1.1, 상업 가능 — [HF Nemotron-3](https://huggingface.co/nvidia/Nemotron-3-Diarization)
  - 3D-Speaker와 WeSpeaker 코드: Apache-2.0 — [3D-Speaker](https://github.com/modelscope/3D-Speaker), [WeSpeaker](https://github.com/wenet-e2e/wespeaker)
  - NeMo 프레임워크 코드: Apache-2.0으로 알고 있지만 이번에 API 확인은 실패했다. [중간] — [NVIDIA-NeMo/NeMo](https://github.com/NVIDIA-NeMo/NeMo)
- gated 모델은 처음에 HF 토큰으로 내려받은 뒤 로컬 경로에서 불러오면 오프라인 환경에서도 쓸 수 있다(일반적 운용 방식, 추정). pyannote 블로그와 카드에는 에어갭 운용 언급이 없다. [낮음] — [pyannote blog](https://pyannote.ai/blog/community-1)
- **ARM64(aarch64)**
  - pyannote.audio 4.x(community-1)는 오디오 디코딩에 torchcodec을 쓰는데, torchcodec은 Linux aarch64 휠을 PyPI에 올리지 않았다(2026-03 pyannote discussion). [중간, 미러 페이지로 확인] — [pyannote discussion #1990 (미러)](https://github-users.yhajoa.workers.dev/pyannote/pyannote-audio/discussions/1990)
  - 우회 방법은 DGX Spark 사용자 보고에 나온 `pip install torchcodec --index-url=https://download.pytorch.org/whl/cu130`(torchcodec 0.10.0, Python 3.13 사례)이다. [중간] — [NVIDIA forum](https://forums.developer.nvidia.com/t/unsloth-studio-semi-manual-install/367899)
  - DGX Spark(ARM64, GB10)를 지원한다고 표기한 whisperx-blackwell Docker 이미지에 pyannote.audio 4.0.4가 들어 있다. [중간] — [GitHub whisperx-blackwell](https://github.com/Mekopa/whisperx-blackwell)
  - NGC PyTorch 컨테이너 25.12에서 DGX Spark(GB10) torchaudio 비호환 보고가 있다(제목만 확인). [낮음] — [NVIDIA forum](https://forums.developer.nvidia.com/t/incompatibility-of-torchaudio-in-ngc-pytorch-container-25-12-on-dgx-spark-blackwell-gb10/357745)
  - Nemotron-3-Diarization 카드는 지원 하드웨어로 Ampere, Ada, Blackwell, Hopper를 들고, Blackwell 워크스테이션 항목에 DGX Spark와 DGX Station을 나열한다. Linux를 권장하며, 필요 환경은 Python 3.12 이상과 `nemo-toolkit[asr]`(NeMo Framework v3.0)이다. aarch64 명시는 없다. [높음] — [HF Nemotron-3](https://huggingface.co/nvidia/Nemotron-3-Diarization)
  - pyannote.audio 4.1.0부터 Python 3.11 이상이 필요하다. [중간] — [pyannote releases](https://github.com/pyannote/pyannote-audio/releases)

### Inferences
- 1시간 회의의 배치 후처리라면 어떤 모델이든 GPU 시간은 몇 분 이내다(위 RTF 기준). 오디오 로딩과 디코딩, CPU 단계(클러스터링 등)가 실제 병목이 될 수 있다(추정). 특히 VBx나 AHC 클러스터링은 CPU에서 돌고 녹음 길이에 따라 비용이 커진다(추정, 미측정).
- ARM64 서버에서 pyannote 4.x를 쓰려면 다음 셋 중 하나가 필요하다.
  - torchcodec aarch64 빌드 확보(cu130 인덱스 또는 소스 빌드)
  - 파형을 미리 디코딩해서 `{"waveform", "sample_rate"}` dict로 넘겨 torchcodec 디코딩 경로를 피하기(community-1 카드가 preloaded waveform 입력을 지원하므로 가능할 것으로 추정)
- NeMo(Nemotron-3)는 NVIDIA가 DGX Spark를 지원 대상으로 명시했지만, 실제 aarch64 설치 성공 여부는 직접 검증해야 한다.

### Gaps
- 모델별 GPU 메모리 사용량(1시간 오디오 기준) 수치는 어느 출처에도 없었다.
- pyannote community-1의 공식 GPU RTF 수치는 없다. ETH 벤치마크는 3.1 기준이다.
- Nemotron-3-Diarization의 aarch64 실설치 사례는 찾지 못했다.
- NeMo 프레임워크 라이선스를 이번 세션에서 1차 확인하지 못했다(리포 이전으로 API 응답이 리다이렉트됨).
