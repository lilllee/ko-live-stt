# 화자 구분 정확도를 높이는 파이프라인 기법 (diarization 모델 선택 외)

조사일: 2026-12-13. 대상 조건: 대면 회의, 노트북 1대(원거리 단일 마이크), 한국어, 화자 2–5명, 회의 중 실시간 자막을 띄우고 회의 후 전체 녹음을 다시 처리할 수 있음. 사전 음성 등록(enrollment)은 범위 밖.
신뢰도 표기: [높음] 1차 출처(논문 본문·코드·공식 문서)에서 직접 확인, [중간] 초록·검색 스니펫·벤더 자료 기준이거나 단일 연구, [낮음] 오래됐거나 출처가 약하거나 조건이 많이 다름. "(추정)"은 출처 없는 본인 추론이다.

## 1. ASR과 diarization 결합: 단어 단위 정렬, 경계 처리, joint 모델

### Takeaway
실무 기본형은 "단어 타임스탬프 × diarization 구간 겹침 길이로 단어마다 화자를 정하고, 문장·구두점 단위로 다수결 보정"이다. pyannote community-1의 exclusive diarization(겹침 없는 출력)이 이 정렬을 쉽게 만든다. Joint 모델(SA-ASR, Sortformer+multitalker Parakeet, DiCoW, VibeVoice-ASR)은 빠르게 발전했지만 대부분 영어 중심이다. 한국어를 공식 지원한다고 확인된 것은 VibeVoice-ASR뿐이다.

### Cited Findings
**단어 단위 할당 (cascade)**
- WhisperX `assign_word_speakers`: 단어(또는 세그먼트) 구간과 겹치는 diarization 구간을 interval tree로 찾고, 화자별 교집합 길이를 합해 가장 긴 화자를 고른다. `fill_nearest=True`면 겹침이 없는 단어도 가장 가까운 화자로 채운다. [높음] — [WhisperX diarize.py](https://github.com/m-bain/whisperX/blob/main/whisperx/diarize.py)
- WhisperX는 wav2vec2 forced alignment로 단어 타임스탬프를 만든다. 한국어 기본 정렬 모델은 `kresnik/wav2vec2-large-xlsr-korean`이다. [높음] — [WhisperX alignment.py](https://github.com/m-bain/whisperX/blob/main/whisperx/alignment.py)
- whisper-diarization(MahmoudAshraf97)은 단어에 화자를 붙인 뒤, 구두점 모델로 문장 끝(. ? !)을 찾아 문장마다 우세 화자로 다시 맞춘다(`get_realigned_ws_mapping_with_punctuation`). 한 문장이 두 화자로 쪼개지는 작은 시간 어긋남을 바로잡으려는 것이다. WhisperX 자체에는 이 구두점 단계가 없다. [중간] — [whisper-diarization GitHub](https://github.com/MahmoudAshraf97/whisper-diarization/)
- pyannote community-1은 "exclusive speaker diarization" 출력을 추가했다. 어느 시점에도 화자가 한 명(전사될 가능성이 가장 높은 화자)만 활성이어서, STT 단어 타임스탬프와 화자 라벨을 맞추기 쉽다. 근거로 STT가 겹친 발화와 짧은 맞장구에 약하다는 점을 든다. [높음: 기능 존재 / 중간: 효과] — [pyannoteAI blog: community-1](https://www.pyannote.ai/blog/community-1). 파이프라인 코드에도 `exclusive_speaker_diarization`, `num_speakers`, `min_speakers/max_speakers`, `embedding_exclude_overlap` 옵션이 있다. [높음] — [pyannote speaker_diarization.py](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/pipelines/speaker_diarization.py)
- community-1이 3.1보다 화자 혼동(confusion)을 크게 줄였다는 주장은 있지만 DER 수치는 블로그에 없다. 공개일도 페이지에서 확인되지 않는다(메타데이터와 본문 날짜가 서로 다름). [중간] — [pyannoteAI blog](https://www.pyannote.ai/blog/community-1)

**경계에서 섞인 세그먼트 처리**
- Split-when-merged(SWM, 2025–2026, WPI): 학습이 필요 없는 후처리다. 1.0 s 창을 0.2 s 간격으로 밀며 다수결로 단어 화자를 정하고, 화자 순도(purity)가 θ=0.7 미만인 ASR 세그먼트를 양쪽 일관성이 최대가 되는 지점에서 재귀적으로 나눈다(양쪽 우세 화자가 다를 때만). AMI headset-mix에서 DER 36.32→31.60%, 화자 오류 22.05→17.33%. [중간: 단일 논문] — [arXiv 2509.18377v3](https://arxiv.org/html/2509.18377v3)
- NVIDIA "Contextual Beam Search"(Park et al., 2023): 음향 diarization 확률과 LLM(2B GPT형)의 어휘 확률을 함께 쓰는 beam search로 단어별 화자를 다시 정한다. 상대 delta-SA-WER가 최대 39.8% 개선됐다(초록 기준). NeMo Conformer-CTC ASR로 실험했다. [중간] — [arXiv 2309.05248](https://arxiv.org/pdf/2309.05248). GenSEC 챌린지(SLT 2024) Task 2(speaker tagging 교정)에도 n-gram beam search 베이스라인 코드가 있다. [중간] — [HF GenSEC-LLM/SLT-Task2-ngram-baseline](https://huggingface.co/GenSEC-LLM/SLT-Task2-ngram-baseline/blob/main/beam_search_utils.py)

**Joint / speaker-attributed ASR 모델**
- NVIDIA Multitalker Parakeet Streaming 0.6B v1 + Streaming Sortformer(4spk-v2.1): 화자 임베딩을 쓰지 않는다. Sortformer의 화자별 음성 활동을 "speaker kernel injection"으로 encoder에 넣고, 화자마다 인스턴스를 하나씩 돌린다. 1.12 s 지연에서 cpWER는 AMI IHM 21.26, AMI SDM(원거리 단일 마이크) 37.44, CH109 15.81, Mixer6 23.81. 언어 목록은 명시되지 않았고 학습·평가 데이터는 영어 중심이다. 라이선스는 NVIDIA Open Model License. [높음: 모델 카드] — [HF 모델 카드](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1)
- Streaming Sortformer(2025-07)는 화자를 처음 등장한 순서(arrival-time order)대로 라벨링해서 스트리밍 중 라벨 순열 문제를 줄인다. [높음] — [NeMo docs](https://docs.nvidia.com/nemo/speech/latest/asr/speaker_diarization/models.html), [arXiv 2507.18446](https://arxiv.org/html/2507.18446v1)
- DiCoW(BUT, arXiv 2501.00114, Computer Speech & Language 2026): Whisper에 화자 임베딩 대신 프레임 단위 diarization 마스크(무음/대상 화자/비대상/겹침)를 조건으로 넣어 대상 화자의 발화만 전사한다. ground-truth diarization에서 강하다. 실제 diarization 입력은 향후 과제로 남겼다. 코드는 BUTSpeechFIT/TS-ASR-Whisper. NOTSOFAR-1에서 분리+diarization cascade보다 ORC-WER가 절대 12.9%p 낮았다(선행 논문). [중간] — [arXiv 2501.00114](https://arxiv.org/html/2501.00114), [arXiv 2409.09543](https://www.arxiv.org/pdf/2409.09543)
- 한국어 데이터 포인트(MLC-SLM 2025 챌린지, 11개 언어, dev set): BUT 시스템의 한국어 tcpCER은 정답 분할 기준 베이스라인 13.8 → 미세조정 8.5였다. 실제 diarization을 쓰면 베이스라인 59.6, DiCoW 24.5, 미세조정 22.8이다. 즉 한국어 대화에서도 오류의 대부분이 화자 분할·귀속에서 나온다. [중간] — [BUT System for MLC-SLM, arXiv 2506.13414](https://arxiv.org/pdf/2506.13414). 챌린지 개요: [arXiv 2509.13785](https://arxiv.org/html/2509.13785v1). DKU 시스템은 한국어 베이스라인 59.55 → 24.95(표 헤더가 tcpWER라 공식 tcpCER과 불일치). [낮음] — [arXiv 2507.09499](https://arxiv.org/pdf/2507.09499)
- VibeVoice-ASR(Microsoft, 2026-01 기술 보고서): 최대 60분 오디오를 청크로 자르지 않고 한 번에 처리하며, 인식·diarization·타임스탬프를 하나의 생성 작업으로 통합한다. 출력은 who/when/what 구조. 약 9B 파라미터, 64K 컨텍스트(Azure Labs 페이지 기준). 언어 목록에 한국어(ko)가 있고(50개 이상), 핫워드를 지원하며 MIT 라이선스다. 독립 벤치마크는 찾지 못했다. [높음: 기능·라이선스 / 중간: 성능] — [arXiv 2601.18184](https://arxiv.org/abs/2601.18184), [HF README](https://huggingface.co/microsoft/VibeVoice-ASR/blob/main/README.md), [Azure Labs](https://labs.ai.azure.com/projects/vibevoice-asr/), [Microsoft Foundry blog](https://techcommunity.microsoft.com/t5/microsoft-foundry-blog/introducing-vibevoice-asr-longform-structured-speech-recognition/ba-p/4501276)
- 비자기회귀 LLM으로 단어 타임스탬프와 화자 귀속을 함께 내는 2026년 논문: Fisher WDER 0.49%(GSP 베이스라인 0.87%, pyannote+GSP cascade 3.80%). 검색 스니펫 기준. [낮음–중간] — [arXiv 2609.15218](https://arxiv.org/pdf/2609.15218)
- Transcribe-to-Diarize(Microsoft): end-to-end SA-ASR로 화자 수 제한 없이 diarization하는 계열의 대표 논문이다(제목·초록 수준만 확인). [중간] — [arXiv 2110.03151](https://arxiv.org/pdf/2110.03151)

### Inferences
- (추정) 한국어 원거리 노트북 환경의 현실적 1안: ASR 단어(어절) 타임스탬프 + pyannote exclusive diarization + 단어별 최대 겹침 할당 + 문장(종결어미·구두점) 단위 다수결 또는 SWM식 순도 기반 분할. 한국어 ASR 출력의 구두점 품질이 낮으면 구두점 기반 재정렬은 효과가 줄어든다. 이때는 시간 창 다수결(SWM)이 더 안전하다.
- (추정) Joint 모델 중 한국어로 바로 시험할 후보는 VibeVoice-ASR 하나다. 60분 단일 패스 구조라 회의 후 재처리(2-pass의 오프라인 단계)에 맞고, 실시간 자막 용도에는 맞지 않는다. Multitalker Parakeet/Sortformer는 영어 위주라 한국어에 쓰려면 미세조정이 필요할 것이다.
- (추정) MLC-SLM 수치(정답 분할 8.5 대 실제 diarization 22.8)는 한국어에서도 ASR 개선보다 화자 분할·귀속 개선의 여지가 훨씬 크다는 신호다. 다만 MLC-SLM 데이터는 2인 대화 녹음으로 알고 있어(추정, 미검증), 원거리 3–5인 회의와 조건이 다르다.

### Gaps
- pyannote community-1이 3.1 대비 개선한 DER 수치와 정확한 공개일을 1차 출처에서 확인하지 못했다.
- VibeVoice-ASR의 한국어 DER/cpCER과 원거리 회의 성능은 공개 수치를 찾지 못했다.
- "Sortformer + Canary" 조합으로 명명된 공식 multi-speaker ASR 모델은 확인하지 못했다. 확인된 것은 Sortformer + multitalker Parakeet 조합이다.
- 한국어 어절·조사 단위 정렬이 화자 경계 오류에 주는 영향을 다룬 연구는 찾지 못했다.

## 2. 대화 내용 기반 LLM 화자 라벨 교정 (DiarizationLM 계열)

### Takeaway
미세조정된 LLM은 2인 전화 대화에서 WDER를 크게 낮춘다(DiarizationLM: Fisher 상대 55.5%, Callhome 44.9%). 미세조정 없는 zero/one-shot 프롬프팅은 원문을 지우는 문제 때문에 오히려 나빠졌다. 회의 데이터(AMI·ICSI)에서는 공개 모델의 개선 폭이 작다(AMI WDER 절대 약 0.6–0.8%p). 한국어 결과는 찾지 못했다. 범용 LLM을 쓰려면 출력 형식을 제한하고(라벨만 출력), 음향 신뢰도와 함께 써야 한다는 것이 후속 연구들의 방향이다.

### Cited Findings
- DiarizationLM(Google, arXiv 2401.03506 v5, 2024-06): ASR+diarization 결과를 `<spk:1> ... <spk:2> ...` 형태 텍스트로 만들어 LLM에 넣고, LLM이 고친 라벨을 받는다. USM + turn-to-diarize 베이스라인 대비 미세조정 PaLM 2-S(hyp2ora) 결과는 아래와 같다. WER는 그대로다. [높음] — [arXiv 2401.03506v5](https://arxiv.org/html/2401.03506v5)
  - Fisher: WDER 5.32 → 2.37, cpWER 21.19 → 16.93
  - Callhome: WDER 7.72 → 4.25, cpWER 24.39 → 20.22
- 같은 논문의 zero/one-shot 결과는 모두 베이스라인보다 나빴다. Fisher WDER 기준 PaLM 2-S zero-shot 11.96, one-shot 16.58, PaLM 2-L zero-shot 11.36, PaLM 2-L one-shot 5.94(베이스라인 5.32). 원인은 LLM이 가설 텍스트를 대량으로 삭제했기 때문이다. GPT-4·Claude·Llama의 정량 결과는 논문에 없다. [높음] — [arXiv 2401.03506v5](https://arxiv.org/html/2401.03506v5)
- TPST(Transcript-Preserving Speaker Transfer): LLM 출력 단어를 원래 ASR 단어에 Levenshtein으로 정렬하고, 화자 순열은 Hungarian 알고리즘으로 맞춘 뒤 라벨만 옮긴다. ASR 텍스트는 LLM이 바꿔도 보존된다. [높음] — [arXiv 2401.03506v5](https://arxiv.org/html/2401.03506v5), [코드: google/speaker-id/DiarizationLM](https://github.com/google/speaker-id/tree/master/DiarizationLM)
- 한계: 학습·평가가 모두 2인 전화 음성이다. 입력은 4,096 토큰 상한이라 긴 대화는 재귀적으로 나눈다. 다화자·다국어는 향후 과제다. [높음] — [arXiv 2401.03506v5](https://arxiv.org/html/2401.03506v5). arXiv v1의 수치(Fisher 25.9%, Callhome 31%)는 이후 버전보다 낮으니 버전을 구분해 인용해야 한다. [중간] — [arXiv 2401.03506v1](https://arxiv.org/abs/2401.03506v1)
- 공개 모델: `google/DiarizationLM-13b-Fisher-v1`(Llama 2), `google/DiarizationLM-8b-Fisher-v2`(Llama 3), `diarizers-community/DiarizationLM-Gemma-4-E4B-v1`(Gemma 4 E4B, 다도메인: Fisher+Callhome+ICSI+AMI). GitHub에는 unsloth 기반 Gemma/Llama 미세조정·추론 스크립트와 OpenAI GPT 미세조정 스크립트가 있고, 후자는 비용이 높고 재현성이 보장되지 않는다고 경고한다. [높음] — [GitHub README](https://github.com/google/speaker-id/tree/master/DiarizationLM)
- Gemma-4-E4B-v1 모델 카드(Apache-2.0, 영어 코퍼스만 학습), USM 프런트엔드 기준. [높음: 모델 카드 자기보고] — [HF 모델 카드](https://huggingface.co/diarizers-community/DiarizationLM-Gemma-4-E4B-v1)
  - Fisher: WDER 5.32 → 2.99
  - CALLHOME: WDER 7.74 → 4.92
  - ICSI 회의(3개): WDER 14.70 → 14.10, 유의하지 않음
  - AMI 회의(16개): WDER 15.68 → 14.89
  - 오픈소스 프런트엔드(diarizers) 기준 AMI: WDER 20.68 → 20.13
  - 즉 회의 데이터에서는 개선이 작다.
- Lexical Speaker Error Correction(AWS, Interspeech 2023): 사전학습 LM 기반 2차 교정기를 Fisher로만 학습했다. RT03-CTS·Callhome·Fisher에서 상대 WDER 15–30% 감소. 화자·ASR 오류를 시뮬레이션하면 텍스트만으로 학습할 수 있다. [높음–중간] — [arXiv 2306.09313](https://arxiv.org/pdf/2306.09313), [ISCA](https://www.isca-archive.org/interspeech_2023/paturi23_interspeech.html)
- AG-LSEC(2024): 어휘만 보는 교정은 오교정이 많아서, 기존 diarizer(EEND)의 화자 점수를 함께 넣었다. LSEC 대비 상대 15–25% 추가 개선. [중간] — [arXiv 2406.17266](https://arxiv.org/html/2406.17266)
- SEAL(ICASSP 2025, AWS): 텍스트만 보는 LLM은 오디오를 듣지 못해 과교정·과소교정을 하므로, 음향 diarizer의 세부 정보를 LLM에 조건으로 주고 constrained decoding으로 환각을 줄였다. Fisher·Callhome·RT03-CTS에서 1차 diarization 대비 화자 오류가 상대 24–43% 줄었다. 코드 공개는 확인되지 않았다. [중간] — [arXiv 2501.08421](https://arxiv.org/pdf/2501.08421)
- Speaker Tagging Correction with Non-Autoregressive LMs(2024-08): 화자 간 문장 경계 오류를 겨냥했고 TAL·Fisher에서 WDER가 줄었다(구체 수치는 미확인). [중간] — [arXiv 2409.00151](https://arxiv.org/html/2409.00151)
- "LLM-based speaker diarization correction: a generalizable approach"(2024): 미세조정 LLM의 개선 폭이 학습에 쓴 ASR 시스템에 묶여 일반화가 약했다. 여러 ASR로 학습한 모델을 앙상블해 대응했다. [중간] — [arXiv 2406.04927](https://arxiv.org/pdf/2406.04927v3)
- 학습 없는 프롬프팅 사례(2025-09, v2 2026-08): SD와 ASR 결과를 맞춘 뒤 구조화 프롬프트로 신뢰도 낮은 라벨을 정제하고, 여러 라벨로 쪼개진 화자를 합치고, 역할을 부여한다. 환자–임상의 데이터에서 베이스라인 대비 상대 29.7% 오류 감소. 사용한 LLM은 초록 페이지에 명시되지 않았다. [중간–낮음] — [arXiv 2509.15082](https://arxiv.org/abs/2509.15082)
- 사람 피드백 기반 교정 연구에서는 GPT-4o를 미세조정 없이 프롬프트 튜닝만으로 썼다. 교정 범위를 사용자가 언급한 구절로 좁혀 과교정을 줄였고, 시뮬레이션 교정 정확도는 36.6% → 78.9%로 올랐다. [중간] — [arXiv 2509.18377v3](https://arxiv.org/html/2509.18377v3)

### Inferences
- (추정) 자체 호스팅 100B급 범용 LLM으로 DiarizationLM식 전체 재작성 프롬프트를 쓰면 PaLM 2 zero-shot처럼 텍스트 삭제·변형 위험이 크다. 안전한 방식은 다음과 같다.
  - LLM에는 세그먼트 ID와 화자 후보만 출력하게 한다(JSON, 라벨 이외 변경 금지).
  - 출력은 TPST처럼 원 ASR 단어에 라벨만 옮긴다.
  - 교정 대상은 diarization 신뢰도가 낮은 세그먼트(짧은 발화, 경계, centroid와 거리가 먼 것)로 한정한다. SEAL·AG-LSEC가 보여주듯 음향 점수를 프롬프트에 함께 준다.
- (추정) 한국어 미세조정이 필요하면, LSEC처럼 한국어 회의·대화 텍스트의 화자 라벨을 일부러 섞는 시뮬레이션으로 학습 데이터를 만들 수 있다. DiarizationLM 코드의 데이터 준비 도구를 재사용할 수 있다.
- (추정) 2–5인 회의에서 기대 이득은 2인 전화보다 작을 것이다(AMI·ICSI 결과 근거). 대신 회의 후 오프라인 단계에서 다음 두 작업에 한정해 쓰면 가성비가 있을 것이다.
  - "한 화자가 두 라벨로 쪼개진 경우 병합 제안"
  - 짧은 맞장구 귀속

### Gaps
- 한국어(또는 다국어) LLM 화자 교정 결과는 찾지 못했다.
- GPT-4/Claude/Llama-3-70B·100B급 범용 모델의 zero-shot WDER을 정량 비교한 1차 연구를 찾지 못했다(DiarizationLM은 PaLM 2만 측정).
- Gemma-4-E4B 모델 카드의 "11개 언어 다국어 신모델" 언급은 실제 모델을 찾지 못해 미확인이다.

## 3. 2-pass 구조: 실시간 임시 라벨 → 회의 후 전체 재-diarization으로 덮어쓰기

### Takeaway
"실시간은 스트리밍으로 보여주고, 끝난 뒤 녹음 전체를 배치로 다시 돌려 라벨을 확정한다"는 노트테이커 업계의 일반 관행이었다(AssemblyAI 2026-12 블로그 설명). Google Recorder처럼 녹음 중에도 이전 라벨을 고쳐 화면에 갱신하는 제품도 있다. 실시간 라벨과 최종 라벨은 겹침 시간 행렬에 Hungarian 매칭을 적용해 대응시키는 것이 표준 기법이다(DiarizationLM TPST와 DER 평가와 같은 원리).

### Cited Findings
- AssemblyAI(2026-12-03, 벤더 블로그): 과거에는 실시간 화자 라벨이 통화가 끝나야 안정됐다. 그래서 노트테이커들은 이미 읽힌 줄을 다시 칠하거나 출력을 보류해야 했다. 많은 제품이 라이브 화면은 스트리밍으로 보여주고, 노트용 신뢰 라벨은 녹음을 배치 API로 다시 돌려 얻었다(오디오 비용 이중 지불). [중간: 벤더 자료] — [AssemblyAI blog](https://www.assemblyai.com/blog/real-time-meeting-transcription-live-speaker-labels)
- 같은 글에 따르면 이전 실시간 모델은 `SpeakerRevision` 메시지로 임시 라벨을 정정했다. 신모델은 턴이 끝나면 라벨을 확정하고 더는 정정하지 않는다. 오디오가 약 1초 미만인 턴은 임베딩을 만들 수 없어 `PENDING`으로 반환되고, 세션 초반 턴이 가장 불안정하다. 자사 측정 실시간 DER은 NOTSOFAR(원거리 단일 마이크 회의 129개) 6.30%, CallHome 10.46%. [중간–낮음: 벤더 자기측정] — [AssemblyAI blog](https://www.assemblyai.com/blog/real-time-meeting-transcription-live-speaker-labels)
- Google Recorder Turn-to-Diarize(2022-12): 기기 내 스트리밍으로 동작하며 화자 전환 검출 → 턴별 임베딩 → 다단계 클러스터링 순서다. 긴 녹음은 이전 AHC centroid를 동적 캐시로 재사용한다. 오디오가 더 들어오면 이전의 저신뢰 라벨을 고칠 수 있고, 앱은 녹음 중 화면의 화자 라벨을 최신 예측으로 갱신한다. 녹음별로 "Speaker 2" 같은 라벨 이름을 사용자가 바꿀 수 있다. [높음–중간] — [Google Research blog](https://research.google/blog/who-said-what-recorders-on-device-solution-for-labeling-speakers/)
- Microsoft 2019 회의 전사 연구: 음성인식 뒤에 diarization을 돌려 텍스트는 실시간으로 보여주고 화자 라벨은 나중에 붙이는 구조다. [중간] — [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545)
- 특허 문헌에도 회의 중 증분 diarization과 회의 종료 후 정확도를 높이는 후처리 패스가 함께 기술돼 있다. [낮음] — [US patent 12125487](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12125487)
- 클로바노트 공식 도움말은 "텍스트로 변환된 음성 기록과 참석자 목소리 구분은 녹음 기록을 정리하기 위한 초안으로 활용을 권장"한다고 안내한다. 라벨이 사후 교정 대상이라는 전제를 사용자에게 드러내는 문구다. [높음] — [NAVER WORKS 도움말: 화자 자동 식별](https://help.worksmobile.com/ko/use-guides/clovanote/view/speaker-identification/)
- 라벨 순열 매칭: DiarizationLM TPST는 화자 순열을 Hungarian 알고리즘으로 맞춘다. [높음] — [arXiv 2401.03506v5](https://arxiv.org/html/2401.03506v5). Streaming Sortformer는 등장 순서 기준 라벨이라 실시간 ID가 비교적 안정적이다. [높음] — [NeMo docs](https://docs.nvidia.com/nemo/speech/latest/asr/speaker_diarization/models.html)

### Inferences
- (추정) 실시간→최종 ID 매핑 절차:
  1. 실시간 라벨 i와 최종 라벨 j의 겹침 시간 행렬 M[i,j]를 만든다.
  2. Hungarian(최대 겹침)으로 1:1 대응시킨다.
  3. 사용자가 회의 중 붙인 이름을 대응된 최종 라벨로 옮긴다.
  4. 대응되지 않은 최종 라벨(새로 생긴 화자)은 "화자 N"으로 두고, 실시간 라벨 둘이 한 최종 라벨로 합쳐졌으면 "병합됨" 표시를 남긴다.
- (추정) 사용자가 회의 중 직접 고친 세그먼트는 잠금(override)으로 저장하고 오프라인 결과로 덮어쓰지 않는다. 이를 클러스터링 제약(must-link/cannot-link)이나 사후 재할당에 반영해야 사용자 신뢰가 유지된다.
- (추정) 표시 방식으로는 다음을 생각할 수 있다.
  - 실시간 화면에 "임시 화자" 성격을 표시한다(흐린 색, 또는 AssemblyAI의 PENDING처럼 1초 미만 발화는 라벨 보류).
  - 회의 종료 후 "화자 정리 중" 상태를 보여준다.
  - 완료되면 라벨이 바뀐 줄 수를 알리고 해당 줄을 하이라이트한다.
- (추정) 한국어 원거리 노트북 환경에서는 실시간 단계의 짧은 문맥 때문에 화자 분열(한 사람이 둘로)이 흔할 것이다. 회의 후 전체 재클러스터링과 참석자 수 정보(4장)가 가장 큰 효과를 낼 것이다.

### Gaps
- 실시간 대비 회의 후 재처리의 DER 개선을 같은 데이터에서 정량 비교한 공개 자료는 찾지 못했다(AssemblyAI도 같은 데이터 직접 비교는 없음).
- Otter·Fireflies·Teams 등 특정 제품이 회의 후 라벨을 어떻게 덮어쓰고 사용자에게 알리는지 1차 문서는 확인하지 못했다.

## 4. 참석자 수(k) 활용: "몇 명이세요?" 묻고 k개로 강제 클러스터링

### Takeaway
pyannote·NeMo 모두 화자 수를 고정(`num_speakers`)하거나 범위(`min/max_speakers`)로 줄 수 있다. 자동 추정이 틀릴 때(과분할·과소분할) 효과가 크다. 반대로 분할 단계가 가짜 클러스터를 만들면 k로 강제할 때 엉뚱한 화자로 합쳐져 오히려 나빠진 보고도 있다. 그래서 "정확히 k"보다 "최대 k"(또는 k±1 범위)가 더 안전하다(추정). 회의 후 물어보고 임베딩을 재사용해 재클러스터링만 다시 돌리는 방식이 구현 비용이 가장 낮다.

### Cited Findings
- pyannote 파이프라인은 `num_speakers=4`, `min_speakers=2, max_speakers=10` 같은 인자를 받는다. [높음] — [pyannote speaker_diarization.py](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/pipelines/speaker_diarization.py)
- pyannote AgglomerativeClustering의 강제 방식은 다음과 같다. [높음] — [pyannote clustering.py](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/pipelines/clustering.py)
  - 임계값으로 자른 뒤 `min_cluster_size` 이상인 "큰 클러스터"의 개수가 목표 k와 다르면, 덴드로그램을 임계값에서 가까운 순으로 훑어 큰 클러스터 수가 k에 가장 가까운 지점을 고른다.
  - 찾지 못하면 경고를 출력한다.
  - 작은 클러스터는 centroid가 가장 가까운 큰 클러스터에 흡수된다.
  - `min_clusters`/`max_clusters`는 큰 클러스터 수가 범위를 벗어날 때만 강제한다.
- Edinburgh(2013) 오류 분석: 클러스터링을 언제 멈출지(화자 수)가 핵심 난제이고, 잘못 멈추면 DER가 급격히 오른다. oracle 조건에서는 회의별 실제 화자 수에서 클러스터링을 멈췄다. [중간] — [Where are the challenges in speaker diarization? (2013)](https://www.cstr.ed.ac.uk/downloads/publications/2013/3512.pdf)
- AMI 실험(arXiv 1910.11398): x-vector + PLDA 임계값 클러스터링은 추정 화자 수가 oracle보다 약간 나았다. k-means 등 다른 방법은 추정 화자 수에서 성능이 떨어졌다. 즉 효과는 클러스터링 방식에 따라 다르다. [중간: 스니펫 기준] — [arXiv 1910.11398](https://arxiv.org/pdf/1910.11398)
- 과분할 시 강제 k의 역효과(Radboud 학사논문, 2024): pyannote 3.1 + oracle 분할로 AMI(회의당 정확히 4명)를 실험했더니, 화자 수를 4로 지정한 closed clustering에서 confusion이 312% 늘었다. 이 설정이 화자 수를 크게 과대추정했고, 강제 병합이 남는 클러스터를 틀린 화자에 붙였기 때문이라고 설명한다. 같은 설정에서 겹침 구간이 전체 confusion의 약 75%를 차지했다(화자 시간의 약 11%). [낮음–중간: 학사논문, 특수 설정] — [Oracle Component Analysis on pyannote 3.1 (PDF)](https://cs.ru.nl/bachelors-theses/2024/Mohamad_Naseb_Aljalab___1071472___Oracle_Component_Analysis_on_Pyannote_speaker-diarization-3.1_Pipeline.pdf)
- 화자 수 자동 추정 정확도의 예: NME 기반 추정이 AMI 테스트 녹음에서 3–6명으로 추정했다(실제 4명). [중간] — [arXiv 2402.08932](https://arxiv.org/pdf/2402.08932)
- NME-SC(NeMo 계열 spectral clustering)는 eigengap으로 화자 수를 추정하며 기본 상한 `max_speaker`는 8이다. CH109(2인) 서브셋은 "보통 화자 수를 제공하고" 평가한다. CALLHOME에서 화자 오류율 상대 17% 개선. [중간] — [arXiv 2003.02405](https://arxiv.org/pdf/2003.02405), [GitHub tango4j/Auto-Tuning-Spectral-Clustering](https://www.github.com/tango4j/Auto-Tuning-Spectral-Clustering)
- 제품 사례: 클로바노트는 노트를 만들 때 "'음성 종류'와 '참석자 수'를 선택"하게 한다. 이 선택이 정확도에 미치는 영향은 공개되지 않았다. [높음: UI 사실 / 효과 미상] — [NAVER WORKS 도움말: 노트 생성](https://help.worksmobile.com/ko/use-guides/clovanote/create/note/)

### Inferences
- (추정) 회의 시작 시 묻는 참석자 수는 "발언한 사람 수"와 다를 수 있다(침묵 참석자). 그래서 실시간·오프라인 모두 `max_speakers=k`(필요하면 `min_speakers=max(1,k-1)`)가 `num_speakers=k`보다 안전하다. k=2처럼 작고 확실한 경우만 고정값을 쓰는 것이 합리적이다.
- (추정) 회의 후 "화자가 N명으로 나왔는데 실제 몇 명이었나요?"를 묻는 UX가 비용 대비 효과가 크다. pyannote는 임베딩을 반환하므로(출력에 화자 임베딩 포함) 분할·임베딩은 재사용하고 클러스터링만 k로 다시 돌리면 몇 초 안에 갱신될 것이다.
- (추정) 원거리 노트북 녹음에서는 잡음·웃음·의자 소리가 가짜 소형 클러스터를 만들기 쉽다. k 강제 전에 `min_cluster_size`와 짧은 세그먼트 제외(6장)를 먼저 적용해야 학사논문에서 본 역효과를 줄일 수 있다.

### Gaps
- "참석자 수 제공 시 DER 개선 폭"을 원거리 회의(2–5인)에서 체계적으로 비교한 최신 연구는 찾지 못했다. 위 수치는 방식·데이터별로 상반된다.
- 한국어 데이터에서 k 제공 효과를 측정한 자료는 없다.

## 5. 가벼운 human-in-the-loop 교정 UI (이름 변경, 병합, 분할, 문장 재할당, 유사 구간 전파)

### Takeaway
연구에서는 사람에게 "이 두 구간이 같은 화자인가?" 같은 간단한 질문을 몇 번만 해도 DER가 상대 최대 36.5% 개선됐다(Active correction, ALLIES). 회의 중 음성·텍스트 피드백을 LLM이 해석해 반영하고, 교정된 구간을 그 화자의 온라인 프로필로 추가하면 AMI에서 DER 상대 32%, 화자 오류 상대 53%가 줄었다(시뮬레이션). 제품(클로바노트)도 사용자가 참석자를 지정할수록 이후 자동 식별이 좋아진다고 안내한다. "문장 클릭 → 화자 지정 → 임베딩 유사도로 전파"를 정량 평가한 공개 연구는 찾지 못했다.

### Cited Findings
- Active correction for speaker diarization with human in the loop(LIUM): 사람에게 할 질문 유형(간단한 이진 질문)을 정의하고, 질문 목록을 만드는 알고리즘과 작업량을 제한하는 두 가지 중지 기준을 제안했다. ALLIES 데이터에서 제한된 상호작용만으로 강한 베이스라인 대비 DER가 상대 최대 36.5% 개선됐다. [중간] — [HAL hal-03262923](https://hal.archives-ouvertes.fr/hal-03262923)
- 같은 그룹의 확장판(Applied Sciences 2022)은 반복 등장하는 화자가 있는 녹음 묶음에 대한 증분 diarization으로 넓혔다. [중간] — [MDPI Applied Sciences 12(4):1782](https://mdpi.com/2076-3417/12/4/1782)
- Interactive In-Meeting Speaker Correction(WPI, arXiv 2509.18377 v3): [중간]
  - 사용자가 웨이크워드 뒤에 "사라가 아니라 로사가 말했다" 같은 짧은 음성·텍스트 교정을 한다.
  - LLM이 이를 JSON(틀린 화자, 대상 구간, 올바른 화자)으로 바꿔 해당 구간을 재할당한다.
  - 교정 구간 길이가 5–20 s면 그 오디오를 올바른 화자의 온라인 enrollment에 추가해 이후 오류를 줄인다.
  - 기존 다른 구간을 일괄 재채점하는 기능은 기술되지 않았다.
  - AMI headset-mix(16회의) 결과: DER 36.32 → 24.70%, 화자 오류 22.05 → 10.43%. GPT-4o 시뮬레이션 피드백, 회의당 교정 30회 상한.
  - 파일럿(3명, 약 50분): 교정 13건 중 웨이크워드가 9건을 검출했고, 교정에 쓴 시간은 전체의 7.8%(중앙값 18.5 s)였다.
  - 단, 이 시스템은 시작 시 짧은 사전 등록을 쓴다. 이 부분은 범위 밖이고 "교정→온라인 프로필 추가" 부분만 참고할 만하다.
  - 출처: [arXiv 2509.18377v3](https://arxiv.org/html/2509.18377v3)
- 클로바노트(NAVER WORKS, Business 이상 플랜): [높음: 공식 도움말] — [NAVER WORKS 도움말: 화자 자동 식별](https://help.worksmobile.com/ko/use-guides/clovanote/view/speaker-identification/)
  - 주소록에서 참석자를 지정하면 AI가 목소리를 학습하고, "참석자를 적극적으로 지정할수록 이후 자동 식별 정확도가 향상"된다.
  - 참석자를 바꾸면 해당 구간의 기존 음성 매칭 데이터가 삭제되고 새 참석자 정보로 다시 학습한다.
  - 이것은 회의 후 교정을 이후 회의의 식별로 전파하는 방식이고, 사전 등록과는 다르다.
- Google Recorder: 녹음별로 익명 라벨을 사용자 이름으로 바꾸는 rename 기능. [높음] — [Google Research blog](https://research.google/blog/who-said-what-recorders-on-device-solution-for-labeling-speakers/)
- 구현 기반: pyannote 클러스터링은 centroid 계산 후 모든 임베딩을 가장 가까운 centroid에 다시 할당하는 단계와, 작은 클러스터를 가장 가까운 큰 클러스터에 흡수하는 단계를 이미 갖고 있다. 파이프라인 출력에 화자별 임베딩(num_speakers × dim)이 포함된다. [높음] — [clustering.py](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/pipelines/clustering.py), [speaker_diarization.py](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/pipelines/speaker_diarization.py)

### Inferences
- (추정) 각 조작의 구현 비용: rename(라벨→이름 매핑)과 merge(라벨 합집합 + centroid 재계산)는 낮다. 문장 재할당은 낮음–중간이다. split은 중간이다.
  - 문장 재할당: 단어 라벨을 override하고 잠근다.
  - split: 해당 화자의 세그먼트 임베딩만 k=2로 재클러스터링하거나, 사용자가 두 문장을 seed로 지정해 각 seed에 가까운 쪽으로 나눈다.
- (추정) "클릭 → 전파"는 다음 순서로 구현할 수 있다.
  1. 사용자가 문장 s를 화자 B로 지정한다.
  2. s의 임베딩(1–2 s 이상일 때만)과 코사인 유사도가 높고, 현재 라벨의 centroid 거리가 먼(저신뢰) 세그먼트를 후보로 뽑는다.
  3. 자동 변경하지 말고 "비슷한 구간 N개도 B로 바꿀까요?" 제안 목록으로 보여준다.
  - 원거리 단일 마이크에서는 짧은 구간 임베딩의 신뢰도가 낮아(6장) 자동 전파 시 오교정 위험이 크다.
- (추정) 모든 사용자 교정은 must-link/cannot-link 제약이나 고정 라벨로 저장한다. 그래야 오프라인 재처리나 k 재지정 때 덮어써지지 않는다.

### Gaps
- 임베딩 유사도 기반 교정 전파를 정량 평가한 공개 연구·제품 문서는 찾지 못했다(Otter·Descript 등의 1차 문서 미확인).
- 클로바노트의 문단 단위 대 전체 일괄 변경 옵션 같은 세부 UI는 도움말 본문을 가져오지 못해 확인하지 못했다.

## 6. 비슷한 목소리(동성)와 짧은 맞장구("네", "아") 처리

### Takeaway
표준 기법은 "짧거나 겹친 구간은 클러스터링(centroid 학습)에서 빼고, 클러스터를 만든 뒤 가장 가까운 centroid로 사후 할당"이다. pyannote 코드가 그대로 이렇게 동작한다(단일 화자 프레임이 청크의 20% 미만인 임베딩 제외 → 사후 할당). 1초 미만 발화는 벤더도 라벨을 보류한다. 동성 화자 혼동을 정량화한 자료는 찾지 못했다.

### Cited Findings
- pyannote `filter_embeddings`: NaN 임베딩과, 단일 화자만 활성인 "깨끗한" 프레임 수가 `min_active_ratio`(기본 0.2) × 청크 길이에 못 미치는 (청크, 화자) 임베딩을 클러스터링에서 뺀다. 이후 남은 임베딩으로 centroid를 만들고, 제외된 것을 포함한 모든 임베딩을 가장 가까운 centroid에 할당한다(학습 임베딩도 재할당될 수 있으며, 그 편이 실험상 더 낫다고 주석에 적혀 있다). [높음] — [pyannote clustering.py](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/pipelines/clustering.py)
- `min_cluster_size`(1–20, 하이퍼파라미터): 이보다 작은 클러스터는 가장 가까운 큰 클러스터에 흡수된다. 임베딩 수가 매우 적으면 0.1 × 임베딩 수로 자동 축소된다. [높음] — 같은 출처
- `embedding_exclude_overlap` 옵션은 임베딩을 추출할 때 겹침 구간을 뺀다. 분할 후처리에는 `min_duration_off` 하이퍼파라미터가 있다. [높음] — [pyannote speaker_diarization.py](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/pipelines/speaker_diarization.py)
- pyannote community-1은 짧은 맞장구 검출에 강하다고 주장하고, exclusive 모드로 겹침과 맞장구 때문에 생기는 STT 정렬 문제를 완화한다. [중간: 벤더 주장] — [pyannoteAI blog](https://www.pyannote.ai/blog/community-1)
- AssemblyAI 실시간 모델은 약 1초 미만 턴에 `PENDING`을 반환한다. 음성 임베딩을 만들려면 약 1초 오디오가 필요하기 때문이다. [중간: 벤더] — [AssemblyAI blog](https://www.assemblyai.com/blog/real-time-meeting-transcription-live-speaker-labels)
- 겹침이 confusion의 주원인이라는 보고: pyannote 3.1 + oracle 분할로 AMI를 실험한 결과, 겹침 구간(화자 시간의 약 11%)이 confusion의 약 75%를 차지했다. [낮음–중간: 학사논문] — [Radboud thesis PDF](https://cs.ru.nl/bachelors-theses/2024/Mohamad_Naseb_Aljalab___1071472___Oracle_Component_Analysis_on_Pyannote_speaker-diarization-3.1_Pipeline.pdf)
- 여러 화자가 섞인 ASR 세그먼트는 SWM(1장)처럼 순도 기준으로 분할해 화자 오류를 낮출 수 있다(AMI 화자 오류 22.05→17.33%). [중간] — [arXiv 2509.18377v3](https://arxiv.org/html/2509.18377v3)
- 임베딩에 섞인 잡음 성분은 화자와 무관하게 일관될 수 있어 클러스터링을 방해한다. 이를 분리(disentangle)하는 차원축소 방법이 제안됐다(Naver/KAIST). [중간] — [arXiv 2110.03380](https://arxiv.org/pdf/2110.03380)
- 어휘 기반 교정(LSEC·NAR 계열)은 화자 간 문장 경계에서 생기는 단어 귀속 오류를 직접 겨냥한다. [중간] — [arXiv 2409.00151](https://arxiv.org/html/2409.00151), [arXiv 2306.09313](https://arxiv.org/pdf/2306.09313)

### Inferences
- (추정) 한국어 맞장구("네/예/응/아/음/그쵸", 보통 0.2–0.8 s)는 다음처럼 처리한다.
  - 클러스터링에서 빼고(pyannote 기본 동작과 같은 원리), 사후 할당 때 음향(가까운 centroid)과 대화 구조를 함께 쓴다.
  - 대화 구조 사전: 직전 발화자의 발화 중이나 직후에 나온 맞장구는 대개 다른 사람의 것이다.
  - 신뢰도가 낮으면 UI에서 "화자 미확정"으로 흐리게 표시한다.
  - 회의 후 LLM 교정 대상 1순위로 삼는다.
- (추정) 동성·비슷한 음색 화자는 원거리 단일 마이크에서 임베딩 거리가 좁아진다. 이에 대한 수단은 다음과 같다.
  - 클러스터 수를 k로 제한(4장)해 과분할을 막는다.
  - 화자 수가 맞는데도 두 화자가 섞이면 사용자 split 기능(5장)으로 해결한다.
  - 회의 후 전체 녹음으로 centroid를 만들어 짧은 실시간 창보다 분리력을 높인다.
- (추정) VAD·분할 튜닝(`min_duration_on/off`)은 맞장구를 지우는 쪽으로 너무 세게 잡으면 ASR 텍스트와 화자 타임라인이 어긋난다. 그래서 "VAD는 맞장구를 살리되 클러스터링에서만 제외"하는 분리가 바람직하다.

### Gaps
- 동성 화자 쌍과 이성 화자 쌍의 diarization confusion을 비교한 정량 연구를 찾지 못했다.
- 한국어 맞장구의 diarization 오류 비중이나 처리 기법을 다룬 연구는 찾지 못했다.

## 7. 전처리 영향: 브라우저 noise suppression / AGC / echo cancellation이 화자 임베딩에 해로운가

### Takeaway
WebRTC 처리(NS/AGC/AEC)가 diarization에 주는 영향을 직접 측정한 연구는 찾지 못했다. 다만 음성 향상(SE)의 아티팩트가 ASR과 화자 검증(SV) 성능을 떨어뜨린다는 근거는 여러 개 있다. 브라우저 기본값은 대개 처리 ON이고 플랫폼마다 완전히 끄지 못하는 경우도 있다. 따라서 원본(처리 OFF) 녹음을 오프라인 패스용으로 따로 확보하고 자체 데이터로 A/B 측정하는 것이 합리적이다(추정).

### Cited Findings
- Iwamoto et al.(2022, "How bad are artifacts?"): SE 오차를 잡음 성분과 아티팩트 성분으로 나눴을 때, ASR 성능 저하의 주원인은 아티팩트였다. [높음] — [arXiv 2201.06685](https://arxiv.org/pdf/2201.06685)
- LC4SV(2023): 기존 SE 방법은 출력 신호의 아티팩트 때문에 하위 화자 검증(SV) 성능을 개선하지 못할 수 있다. [중간] — [arXiv 2311.16604](https://arxiv.org/pdf/2311.16604)
- VoxSRC 2020 diarization 시스템 보고: Wiener 필터나 MMSE 같은 전통적 향상은 비정상 잡음에서 스펙트럼 아티팩트를 만들어 화자 정보를 잃게 한다. 그래서 신경망 향상 프런트엔드를 택했다. [중간] — [arXiv 2010.11657](https://arxiv.org/pdf/2010.11657.pdf)
- SEED(2025): 프런트엔드 향상만으로 더 나은 화자 임베딩을 얻을 수 있는지는 열린 문제라고 보고, 임베딩을 직접 정제하는 방법을 택했다. [중간] — [arXiv 2505.16798](https://arxiv.org/pdf/2505.16798)
- Mozilla WebRTC 블로그: 브라우저 오디오는 기본적으로 화상통화 "talking heads"에 맞춰져 있다. 중요한 설정은 명시적으로 constrain하라고 권한다. [중간] — [Mozilla WebRTC blog: audio constraints](https://blog.mozilla.org/webrtc/fiddle-of-the-week-audio-constraints/)
- 브라우저별 기본값·해제 가능성은 다르고 시기에 따라 바뀌었다. 2017년 표에서는 Chrome 62가 AEC/NS/AGC 모두 기본 ON이었고, 당시 NS/AGC constraint는 지원하지 않았다. [낮음: 오래된 자료] — [addpipe blog (2017)](https://blog.addpipe.com/getusermedia-audio-constraints/)
- MDN은 실제 적용값을 `track.getSettings()`로 확인하라고 안내한다. [높음] — [MDN noiseSuppression](https://developer.mozilla.org/en-US/docs/Web/API/MediaTrackSettings/noiseSuppression)
- Chrome에서는 하드웨어(플랫폼) noise suppression의 적용 여부가 `echoCancellation` 설정과 묶여 있다는 공식 블로그 설명이 있다(origin trial 맥락). [중간] — [Chrome for Developers: Disabling hardware noise suppression](https://developer.chrome.com/blog/disabling-hardware-noise-suppression/)
- WebKit 버그 보고: Safari/macOS에서 `echoCancellation: false`여도 고주파가 걸러지는 등 전처리가 완전히 꺼지지 않는다. [낮음–중간] — [WebKit Bug 192932](https://bugs.webkit.org/show_bug.cgi?id=192932)
- 임베딩 속 잡음 성분은 클러스터링을 방해한다(6장 참조). [중간] — [arXiv 2110.03380](https://arxiv.org/pdf/2110.03380)

### Inferences
- (추정) 대면 회의 노트북에서는 스피커로 원격 음성을 재생하지 않으면 AEC가 필요 없다. AEC는 double-talk 억제나 비선형 처리로 겹친 발화나 맞장구를 깎을 수 있으므로 끄는 쪽이 유리할 가능성이 높다.
- (추정) AGC는 원거리 화자와 근거리 화자(노트북 주인)의 레벨 차이를 시간에 따라 바꾼다. 클러스터링에 레벨·채널 특성 단서가 섞이면 같은 화자의 임베딩이 흔들릴 수 있다. 오프라인 diarization용 원본은 AGC/NS/AEC를 모두 OFF로 녹음하는 것을 권장한다. 실시간 ASR이 잡음에 약하면 처리된 스트림을 ASR에만 쓰는 이중 경로를 고려한다.
- (추정) 검증 방법: 같은 회의를 (a) 브라우저 기본값과 (b) 처리 OFF로 동시에 녹음할 수 없으면 원본에 WebRTC APM(오프라인 라이브러리)을 적용해 (b')를 만든다. 그다음 DER/화자 수 추정 오차와 짧은 발화 귀속 정확도를 비교한다.

### Gaps
- WebRTC NS/AGC/AEC가 diarization DER이나 화자 임베딩(ECAPA, WeSpeaker, pyannote 임베딩)에 주는 영향을 직접 측정한 공개 연구를 찾지 못했다.
- 최신 Chrome/Safari/Firefox의 기본값과 `voiceIsolation` 등 신규 constraint의 지원 현황은 1차 문서로 확인하지 못했다(2017년 표는 낡았음).
