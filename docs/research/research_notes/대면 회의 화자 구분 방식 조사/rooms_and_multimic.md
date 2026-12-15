# 회의실 제품과 다중 마이크·다중 기기 방식의 대면 회의 화자 귀속 (사전 음성 등록 없이)

조사 기준일: 2026-12-13. 신뢰도 표기: [high] = 1차 출처(공식 문서·논문 본문)를 직접 확인, [medium] = 검색 요약이나 2차 출처로만 확인했거나 출처 날짜가 오래됨, [low] = 단일 비공식 출처이거나 추정. "추정:"으로 시작하는 항목은 출처 없이 내린 추론이다.
범위 제외: 음성 프로필(voiceprint) 사전 등록 기반 식별은 권고 대상에서 제외하며, 언급할 때는 "(excluded: voice enrollment)"로 표시한다. 얼굴 등록도 같은 성격이므로 "(excluded: face enrollment)"로 표시한다.

## Q1. Microsoft Teams Rooms: 등록 없이 되는 화자 귀속은 무엇이고, 참석자가 각자 노트북으로도 접속하면 어떻게 되나

### Takeaway
Teams Rooms에서 등록 없이 되는 것은 방 오디오를 "Speaker 1, Speaker 2 (방 이름)"처럼 익명 화자로 나누는 diarization까지다. 이 동작은 관리자 정책 `roomAttributeUserOverride = Distinguish`(또는 Attribute 모드에서 미등록자)로 켜진다. 이름을 붙이려면 음성 프로필 등록이 필요하다(excluded). 회의실 참석자가 노트북으로 같이 접속하면 Teams는 에코를 막으려고 노트북의 마이크·스피커를 끈다. 따라서 공식 문서 어디에도 개인 기기 마이크를 화자 귀속용 추가 채널로 쓴다는 내용은 없다.

### Cited Findings
- **정책 3단계 [high]** (Learn 문서 updated 2026-09-16): `roomAttributeUserOverride`의 값은 세 가지다.
  - **Off**: "The Room device won't send audio stream", 방 사용자는 귀속도 구분도 되지 않는다.
  - **Attribute**: 등록자는 이름, 미등록자는 "Speaker"로 표시된다.
  - **Distinguish**: "Rooms users will be distinguished and separated as speaker 1, speaker 2 … Irrespective of enrollment status of the user, their name won't show in the transcription."
  - [Microsoft Learn – voice recognition](https://learn.microsoft.com/en-us/microsoftteams/rooms/voice-recognition)
- **미등록자 표시 [high]** (페이지에 날짜 표기 없음): 음성 프로필이 없으면 전사에 "Speaker 1,2 (Room name)"으로 나온다. speaker recognition을 설정하지 않으면 AI notes에서는 "audio will be attributed to the room"이다. 전사에서 고칠 수 있는 대상은 본인뿐이다("You can only identify yourself … not other attendees"). [Microsoft Support – identify in-room participants](https://support.microsoft.com/en-us/teams/calls-devices/use-microsoft-teams-intelligent-speakers-to-identify-in-room-participants-in-a-meeting-transcription)
- **하드웨어 [high]**:
  - 처음에는 Intelligent Speaker(다중 마이크를 갖춘 인증 스피커) 전용이었으나 지금은 "all Teams Rooms devices"로 확대됐다.
  - 단, 비인증 장비는 "quality may not match that of an intelligent speaker certified device"라고 명시돼 있다.
  - 인증 스피커는 "designed with multiple microphones"라고만 적혀 있고 마이크 개수와 신호처리 방식은 공개하지 않는다.
  - [Microsoft Learn – voice recognition](https://learn.microsoft.com/en-us/microsoftteams/rooms/voice-recognition)
- **운영 권고 [high]**: 정확도를 위해 방 안 인원을 10명 이하로 권장한다. 음성 프로필 보유 초대자는 최대 50명이다. 화자 귀속은 Teams Room 기기가 아닌 다른 참가자가 회의에 들어온 시점부터 시작된다. 전사가 켜져 있어야 동작한다. [Microsoft Learn – voice recognition](https://learn.microsoft.com/en-us/microsoftteams/rooms/voice-recognition)
- **BYOD 지원 여부는 문서 안에서 서로 모순된다 [high]**:
  - 한 섹션은 BYOD 룸 요건(호스트에게 Teams Premium/Copilot 라이선스, USB 스피커폰)과 `Set-CsTeamsAiPolicy -SpeakerAttributionForBYOD Enabled`를 설명한다.
  - 같은 문서의 다른 줄은 "BYOD scenarios aren't supported for identification features"라고 쓴다.
  - 추정: 이름 식별은 BYOD에서 제한되고, 익명 구분은 가능하다는 뜻일 수 있다. 확인되지 않았다.
  - [Microsoft Learn – voice recognition](https://learn.microsoft.com/en-us/microsoftteams/rooms/voice-recognition)
- **"Off" 문구가 시사하는 것 [low]**: Off일 때 "Room device won't send audio stream-saving bandwidth"라는 표현이 있다. 이는 귀속이 켜지면 룸 기기가 일반 회의 오디오와 별도로 화자 귀속용 오디오 스트림을 클라우드에 보낸다는 뜻으로 읽힌다. 다채널인지 단채널인지는 문서에 없다. [Microsoft Learn – voice recognition](https://learn.microsoft.com/en-us/microsoftteams/rooms/voice-recognition)
- **IntelliFrame / Multi-Stream IntelliFrame / People Recognition [medium]** (검색 요약으로 확인):
  - 지능형 카메라(예: Yealink SmartVision 60, Jabra PanaCast 50)가 방 안 사람별 프레이밍 영상을 만든다.
  - 이름 라벨은 얼굴 등록이 필요하다(excluded: face enrollment). 얼굴 등록 전에 음성 등록이 선행돼야 한다.
  - Pro 라이선스가 필요하다. 방 안 최대 12명, 회의 전체 64명까지다.
  - 미등록자는 라벨 없이 표시된다고 서드파티 블로그가 전한다 [low].
  - IntelliFrame을 끄면 카메라는 "only highlight the active speaker"로 동작한다.
  - 영상 프레이밍과 화자 하이라이트가 전사 귀속에 쓰인다는 공식 서술은 찾지 못했다.
  - 출처: [Enable People Recognition on Teams Rooms](https://learn.microsoft.com/en-us/microsoftteams/rooms/teams-rooms-people-recognition), [Multi-Stream IntelliFrame](https://learn.microsoft.com/en-us/microsoftteams/devices/smartvision-admin), [handsontek 블로그](https://m365admin.handsontek.net/microsoft-teams-rooms-identify-room-participants-intelliframe-people-labels/)
- **노트북 동시 접속 [medium]** (검색 요약; 문서 날짜 미확인):
  - 이미 다른 기기로 진행 중인 회의에 노트북이나 휴대폰이 들어오면, Teams는 입장 전에 그 기기의 스피커·카메라·마이크를 꺼서 에코를 막는다. [Join a Teams meeting on a second device](https://support.microsoft.com/teams/meetings/join-a-microsoft-teams-meeting-on-a-second-device)
  - 공유 공간의 주변기기를 감지하면 사전 참가 화면에서 "Room audio"를 제안한다. 회의 중에는 "Optimize for room"으로 켤 수 있다. [Use meeting room mode](https://support.microsoft.com/en-US/teams/calls-devices/use-meeting-room-mode-meeting-rooms)
  - Coordinated Meetings는 같은 방의 여러 기기가 따로 오디오를 켤 때 생기는 에코·하울링을 막는다. [Microsoft Learn – coordinated meetings](https://learn.microsoft.com/microsoftteams/rooms/coordinated-meetings)
- **개인 기기 음성 서명 [high]**: 음성 서명은 사용자 기기에도 저장된다("stored locally on the user's device for Voice Isolation"). 이는 개인 기기에서 본인 목소리만 남기는 Voice Isolation 용도이고(enrollment 기반, excluded), 방 오디오 귀속과는 별개다. [Microsoft Support – identify in-room participants](https://support.microsoft.com/en-us/teams/calls-devices/use-microsoft-teams-intelligent-speakers-to-identify-in-room-participants-in-a-meeting-transcription)

### Inferences
- 추정: Teams에서 등록 없이 얻을 수 있는 최대치는 방 단일 오디오 소스에 대한 익명 diarization("Speaker N (방 이름)")이다. 이를 실명으로 바꾸는 것은 본인의 수동 "Identify speaker"뿐이다. 이 구조는 우리 MVP의 "익명 diarization + 사후 이름 매핑" 패턴과 사실상 같다.
- 추정: Microsoft는 개인 노트북 마이크를 귀속 신호로 쓰기보다 에코 방지를 위해 끄는 쪽을 택했다. 그 대신 다중 마이크 인증 스피커 같은 방 하드웨어 품질에 투자했다. 따라서 개인 기기를 추가 마이크로 쓰는 설계는 Teams의 기본 경로와 다르다.

### Gaps
- Intelligent Speaker가 DOA나 빔포밍 같은 공간 정보를 diarization에 쓰는지, 아니면 단일 빔 출력에 음성 임베딩 클러스터링만 하는지 공식 기술 자료를 찾지 못했다.
- Distinguish 모드의 정확도(DER)와 지원 인원 상한에 대한 공개 수치가 없다.
- Teams가 근접 참가(proximity join)한 개인 기기를 "방 안 참석자"로 인식해 화자 후보 목록에 쓰는지는 확인하지 못했다.

## Q2. Zoom Rooms · Google Meet 하드웨어 · Cisco Webex Rooms는 방 안 화자를 어떻게 식별하나

### Takeaway
- **Zoom**: 이름 부여의 자동 모드는 사진·음성 샘플 등록에 의존한다(excluded). 수동 모드는 등록 없이 동작한다.
- **Cisco Webex**: 방 기기 하나에서 여러 화자를 감지하면 등록 없이 "Speaker 1/2"로 나누고, 호스트나 공동 호스트가 이름을 태깅한다. Teams Distinguish 모드와 같은 패턴이다.
- **Google Meet**: Companion mode 기기는 마이크와 오디오 스트림이 없어 방 화자 귀속에 쓰이지 않는다. 방 하드웨어에서 개별 화자를 가르는 공식 기능은 확인하지 못했다.

### Cited Findings
- **Zoom smart name tags [high]** (페이지 날짜 미표기):
  - smart name tags for video와 for voice는 각각 "use AI to add a name tag and highlight the speaker in a Zoom Room"이다.
  - 자동 모드에서 video는 참조 사진 업로드, voice는 "a voice sample of themselves as a reference audio recording" 업로드가 필요하다(excluded: enrollment).
  - "Manual smart name tags and smart name tags for voice do not utilize user-uploaded images or voice samples."
  - 페이지에는 Intelligent Director("automatically manage multiple cameras")가 있지만, 마이크 어레이나 DOA를 화자 식별에 쓴다는 서술은 없다.
  - [Zoom – AI-enhanced capabilities](https://www.zoom.com/en/products/meeting-rooms/features/ai-enhanced-capabilities/)
- **Zoom 전사 연동 [medium]**: smart name tags for voice와 함께 쓰면 "Transcripts, summaries, and action items are automatically attributed to the right people"라고 Zoom 블로그가 서술한다. Zoomtopia 2024 발표에는 Zoom Room 안 화자를 식별하는 smart speaker tags가 포함됐다. [Zoom blog – innovations for Zoom Spaces](https://www.zoom.com/en/blog/innovations-for-zoom-spaces/), [Zoom news – smart name tags](https://news.zoom.com/zoom-smart-name-tags/)
- **Zoom 실사용 문제 보고 [low]**: 2026-06 커뮤니티 글에 따르면 헝가리어 환경에서 자동 인식이 실패했고, 2명만 있는데 voice tag가 화자를 3명으로 감지했다. 사용자 1인의 보고다. [Zoom Community 81011](https://community.zoom.com/meetings-2/smart-name-tags-video-voice-not-auto-recognizing-in-zoom-rooms-detecting-ghost-speakers-hungarian-language-environment-81011)
- **Zoom 거리 권장값 [low]**: Digital PTZ는 12 ft, Optical PTZ는 18 ft 이내 권장이라고 판매사 블로그가 주장한다. 공식 문서로는 확인되지 않았다. [videoconferencegear 블로그](https://videoconferencegear.com/blog/a-smarter-way-to-meet-how-to-use-zoom-smart-name-tags-in-zoom-rooms)
- **Zoom 개인 노트북 근접 페어링 [medium]**: 데스크톱 클라이언트는 Zoom Room이 내보내는 초음파 신호를 마이크로 감지해 페어링하고 화면을 공유한다. 이를 화자 귀속에 쓴다는 자료는 없다. [U-Michigan KB](https://teamdynamix.umich.edu/TDClient/30/Portal/KB/ArticleDet?ID=12395), [Duke PDF](https://sites.duke.edu/divinityit/files/2026/06/Direct_sharing_zoom.pdf)
- **Cisco Webex 익명 분리 [high]** (help 페이지 날짜 2026-11-13):
  - "When Webex detects multiple speakers from the same room device it creates labels such as Speaker 1 and Speaker 2".
  - "Hosts and cohosts can tag these speakers during the meeting". 이름을 입력하거나 참가자 목록에서 고르면 라이브 캡션과 전사에 모두 반영된다. 노트와 액션 아이템은 갱신되지 않는다.
  - 관리자가 기능을 켜야 하며 "currently supported in English only"다.
  - 분리 방법(음성 임베딩, 얼굴 등)은 문서에 없다.
  - [Webex help – Tag speakers in live captions and transcripts](https://help.webex.com/en-us/article/nrkc03l)
- **Cisco 오디오 기반 [high]** (블로그 2024-10-31): "Using audio intelligence, each speaker is identified". 과거에는 방 이름만 표시돼 귀속 품질이 나빴다고 언급한다. 등록 필요 여부는 언급이 없다. [Webex blog – Cisco AI Assistant new features](https://blog.webex.com/collaboration/cisco-ai-assistant-for-webex-new-features-and-integrations/)
- **Webex 녹화 후 태깅 [high]**: 녹화 전사에서도 사후 태깅이 가능하다. [Webex help – tag speakers in recordings](https://help.webex.com/en-us/article/n9elfjj/)
- **Google Meet Companion mode [medium]** (공식 블로그 2022-01; 검색 요약으로 확인):
  - 에코 방지를 위해 마이크와 오디오가 꺼진다.
  - "Companion mode doesn't have an audio stream, so the participant tile doesn't appear as the active speaker".
  - 로스터에는 Companion 사용자로 표시된다.
  - [Google Workspace Updates – Companion mode](https://workspaceupdates.googleblog.com/2022/01/companion-mode-for-google-meet.html), [Google Meet Help – Companion mode](https://support.google.com/meet/answer/11295507?hl=en-GB)
- **Google Meet 공유 방 기기 귀속 [medium]**: Google Meet의 참가자 이름과 active-speaker 정보를 쓰는 서드파티 도구(Granola) 문서가 근거다. 이 문서는 "participants were speaking through a shared meeting-room device"인 경우 전사 구간에 화자 이름이 붙지 않을 수 있다고 적었다. [Granola – speaker attribution in Google Meet](https://docs.granola.ai/help-center/taking-notes/speaker-attribution-google-meet)
- **Google 대면 회의 "Take notes for me" [high]** (2026-08 공개):
  - Android Meet 앱이나 Chrome에서 기기를 근처에 두고 대면 회의를 기록한다.
  - "This feature supports one language at a time."
  - 도움말에는 화자 라벨 방식, 여러 기기 동시 사용, Meet 하드웨어 지원에 대한 언급이 없다.
  - [Google Meet Help 17020724](https://support.google.com/meet/answer/17020724), [Workspace Updates 2026-08](https://workspaceupdates.googleblog.com/2026/08/take-notes-with-me-for-in-person-meetings-is-now-available.html)

### Inferences
- 추정: 4개 제품 모두 이름을 자동으로 붙이는 기능은 음성이나 얼굴의 사전 등록에 의존한다. 등록 없는 경로는 "익명 Speaker N + 사람이 이름 태깅"으로 수렴한다(Teams Distinguish, Webex 호스트 태깅, Zoom manual tags).
- 추정: 상용 회의실 제품 중 참석자 개인 기기의 마이크를 화자 분리 신호로 쓰는 사례는 확인되지 않았다. 모두 에코 방지를 위해 개인 기기 오디오를 끈다.

### Gaps
- Zoom "manual smart name tags for voice"가 정확히 어떤 UX인지 공식 지원 문서를 확보하지 못했다(누가 어떤 음성 구간에 이름을 붙이는지 불명).
- Webex·Zoom·Teams가 방 마이크 어레이의 DOA를 diarization에 쓰는지에 대한 1차 기술 자료가 없다.
- Google Meet 하드웨어 방에서 방 안 참석자를 개별 라벨링하는 기능은 공식 자료로 확인되지 않았다.

## Q3. 분산·애드혹 마이크(스마트폰·노트북) 기반 회의 diarization 연구: 정확도 이득과 실무 이슈

### Takeaway
- **이득 규모**: 소비자 기기 여러 대를 "가상 마이크 어레이"로 묶으면 단일 기기 대비 화자 귀속 WER이 상대 15~22% 개선된다(Yoshioka 2019, 7대). 다만 이 시스템의 화자 라벨링은 사전 등록된 음성 프린트에 의존했다.
- **등록 없는 방법**: 비동기 휴대폰들의 공간 특징만으로 DER 14% 미만을 보고한 연구가 있다.
- **NOTSOFAR-1**: 단일 기기 기준으로 다채널(7-mic)이 단채널보다 tcpWER을 상대 51% 낮췄다. 공간 정보를 쓰는 것 자체가 큰 이득이다.
- **실무 이슈**: 클럭 드리프트(sampling rate offset), 시작 시각 오프셋, 장치 간 품질 편차, 지속적 재동기화가 반복적으로 등장한다.

### Cited Findings
- **Yoshioka et al. 2019 "Meeting Transcription Using Virtual Microphone Arrays"** (Interspeech 2019, Microsoft) [high, 본문 확인]
  - 설정: 7대의 서로 다른 소비자 기기(iOS 4대, Android 3대)로 사내 실제 회의를 녹음했다. 30~60분, 참석자 3~11명, 발화의 약 10%가 겹침이다. [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545)
  - 동기화: 신호 어긋남의 원인으로 "clock drift on each recording device", 기기 신호처리, 패킷 생성, 전송 채널을 든다. 고정 global lag와 시간에 따라 변하는 local lag를 나눠 연속 동기화한다. [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545)
  - **중요 단서(excluded 관련)**: 이 시스템은 "all meeting attendees have [enrolled] and have provided their voice-prints for speaker identification"를 가정한다. 화자 라벨은 참석자 목록과 사전 계산된 화자 임베딩으로 매칭한다. 따라서 SAWER 개선 수치는 등록 기반 식별 위에서 나온 것이다. [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545)
  - 결과(Table 3), 기기 수 1/3/5/7대 기준 [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545):

    | 기기 수 | WER (%) | SAWER (%) |
    |---|---|---|
    | 1 | 27.0 | 34.4 |
    | 3 | 24.0 | 29.3 |
    | 5 | 22.7 | 27.4 |
    | 7 | 22.3 | 26.7 |

    - SAWER 상대 개선은 3대 14.8%, 5대 20.3%, 7대 22.4%다.
    - 비교 기준인 IHM(헤드셋)+정답 diarization은 14.4%다.
  - DER(Table 6): 채널별 평균 15.6%에서 CNC 결합 후 13.6%로 줄었다. 대부분 놓친 발화이고, 그 상당 부분이 10% 겹침 구간이다. [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545)
  - 비겹침 구간 WER(Table 4)은 다음과 같다. full 시스템은 헤드셋 대비 약 3.0%p 차이다. [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545)

    | 조건 | WER (%) |
    |---|---|
    | SDM | 20.6 |
    | 빔포밍 | 18.1 |
    | 빔포밍+CNC | 16.2 |
    | IHM | 13.2 |

  - NIST RT-07에서는 다중 마이크 이득이 상대 7.8%에 그쳤다. 저자들은 마이크들이 서로 가까이 있어 추가 정보가 적었기 때문으로 해석한다. 마이크를 공간적으로 분산할수록 이득이 크다는 뜻이다. [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545)
  - 품질이 크게 다른 두 번째 마이크를 단순 결합(CNC)하면 오히려 성능이 떨어지는 현상도 관찰됐다. [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545)
- **Yoshioka et al. 2019 "Advances in Online Audio-Visual Meeting Transcription"** (ASRU 2019) [medium, 초록·요약만 확인]
  - 마이크 어레이와 360° 카메라를 쓰는 단일 장치다. face tracking/identification, sound source localization(SSL), speaker identification을 결합한 온라인 audio-visual diarization을 쓴다.
  - 참석자 전원을 알 때 WER과 SAWER의 차이는 1.0%이고, 참석자 절반이 미지(unknown)여도 1.6%다.
  - 겹침 처리에 쓴 CSS가 튜닝된 빔포머 대비 WER을 상대 16.1% 낮췄다.
  - [arXiv 1912.04979](https://arxiv.org/pdf/1912.04979)
- **Chetupalli, Bhowmick, Sreenivas (ICASSP 2019 제출)** [medium, 초록만 확인]
  - 각 휴대폰이 2채널 동기 녹음을 하고, 기기 간에는 비동기다.
  - 프레임별 방향 통계(directional statistics)만 써서 Dirichlet mixture로 공동 모델링한다. 공간 정보만 쓰므로 음성 등록이 필요 없는 구조다.
  - 결과: "diarization error rate of less than 14%". 기기 간 정렬은 음향 이벤트나 RTC 타임스탬프로 거칠게만 한다.
  - [arXiv 1810.13109](https://arxiv.org/abs/1810.13109)
- **Gburrek et al. (Interspeech 2022 제출)** [medium, 초록만 확인]: 위치를 모르는 비동기 마이크 어레이들을 대상으로 SRO(sampling rate offset)와 STO(sampling time offset)를 추정해 동기화한다. 화자와 어레이의 위치를 추정해 diarization하고, 이를 공간 혼합모델 초기화에 쓴다. 분산 어레이 결합이 단일 compact array보다 ASR 정확도를 높인다고 정성적으로 보고한다. [arXiv 2205.00944](https://arxiv.org/abs/2205.00944)
- **LibriWASN (2023)** [medium]: 스마트폰 5대(각 1채널)와 마이크 어레이 4대로 총 29채널을 녹음한 데이터셋이다. 스마트폰 샘플링 클럭은 동기화하지 않았다. 클럭 동기화, 분리, diarization, 전사 평가용이다. [arXiv 2308.10682](https://arxiv.org/pdf/2308.10682v1.pdf)
- **PickNet (2022)** [medium]: 애드혹 어레이에서 클럭 드리프트를 보정하려고 30초마다 재동기화한다. [arXiv 2201.09586](https://arxiv.org/pdf/2201.09586)
- **NOTSOFAR-1 (CHiME-8, Microsoft)** [high, 요약 논문 본문 확인; arXiv 2025-01]
  - 데이터:
    - 영어 회의 315개, 평균 약 6분이다. 30개 방에서 회의당 4~8명이 참석했다.
    - 평가셋은 회의당 단채널(SC) 스트림 6개와 다채널(MC) 기기 4대로 구성된다.
    - MC 기기는 중앙 1개와 주변 6개, 총 7개 마이크를 가진다.
    - 시뮬레이션 학습셋은 약 1,000시간이다.
  - 결과(eval, tcpWER/tcorcWER):

    | 트랙 | 시스템 | tcpWER (%) | tcorcWER (%) |
    |---|---|---|---|
    | SC | baseline | 41.4 | 35.5 |
    | SC | 1위 USTC | 22.2 | 17.7 |
    | MC | baseline | 28.3 | 24.6 |
    | MC | 1위 USTC | 10.8 | 9.5 |

  - MC 1위가 SC 1위 대비 tcpWER을 상대 51% 낮췄다. 저자들은 "single-channel systems are currently unable to bridge a significant performance gap"이라고 결론짓는다.
  - 대부분 팀이 단채널 diarization을 쓰고 공간 정보를 덜 활용했다.
  - Dia→Sep→ASR 파이프라인이 CSS→ASR→Dia보다 우수했다.
  - 낮은 DER이 낮은 tcpWER을 보장하지 않았다. 자체 보고 DER(dev-set-2)은 USTC 14.19%, STCON 7.9%, NTT 9.72%, BUT/JHU MC 10.4%, SC 10.9%다. collar가 달라 직접 비교는 불가하다.
  - 일시 잡음과 웃음이 SC와 MC 모두에 가장 큰 영향을 줬다. 토론형 겹침은 SC에 훨씬 큰 타격을 줬다.
  - [NOTSOFAR-1 summary, arXiv 2501.17304](https://arxiv.org/html/2501.17304v2)
- **NOTSOFAR 초기 버전 [high]**: 데이터셋 논문 초기판은 회의 280개로 기술했다. 이후 요약 논문은 315개로 늘었다. [arXiv 2401.08887](https://arxiv.org/html/2401.08887v1), [arXiv 2501.17304](https://arxiv.org/html/2501.17304v2)
- **CHiME-7 DASR baseline DER (2023)** [medium] [arXiv 2306.13734](https://arxiv.org/pdf/2306.13734):

  | 시나리오 | dev DER (%) | eval DER (%) |
  |---|---|---|
  | CHiME-6 | 40.0 | 56.3 |
  | DiPCo | 29.8 | 27.9 |
  | Mixer 6 | 16.6 | 9.3 |
  | macro 평균 | 28.8 | 31.2 |

  여러 기기를 쓰는 다양한 원거리 시나리오다.
- **CHiME-6 단일 어레이(U06) 참고값 [medium]**: x-vector/AHC baseline DER이 dev 63.42%, eval 68.20%다. 공식 다중 어레이 baseline과는 다른 구성이다. [JHU CHiME-6 system, arXiv 2006.07898](https://arxiv.org/pdf/2006.07898)
- **AliMeeting / M2MeT (ICASSP 2022)** [high]
  - 녹음 조건: 8채널 원거리 어레이를 쓰고, 화자와 어레이 거리는 0.3~5.0 m다. 회의당 2~4명이다. 평균 겹침 비율은 Eval 약 34%다(표와 본문 값이 34.20%와 34.76%로 불일치).
  - 원거리 baseline DER(Eval-Ali-far, collar 0.25s/0s)은 인원 수에 따라 크게 증가한다. 빔포밍 입력(far-bf)은 15.46/24.67로 거의 차이가 없다.

    | 화자 수 | DER (%) collar 0.25s / 0s |
    |---|---|
    | 2,3,4명 전체 | 15.24 / 24.52 |
    | 2명 | 4.84 / 9.32 |
    | 3명 | 10.90 / 19.03 |
    | 4명 | 23.18 / 34.12 |

  - [arXiv 2110.07393 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2110.07393)
- **M2MeT 우승 시스템 [medium]**: DKU는 단채널 TS-VAD로 DER을 12.68%에서 3.14%로 낮췄다. 최종 test DER은 2.98%로 1위다. 강한 diarization 모델이 원거리 DER을 크게 줄일 수 있음을 보여준다. [ICASSP 2022 M2MeT summary, arXiv 2202.03647](https://arxiv.org/pdf/2202.03647)

### Inferences
- 추정: 분산 기기의 이득은 기기들이 공간적으로 퍼져 각 화자에게 가까운 마이크가 생길 때 커지고, 마이크가 서로 가까우면 작아진다(Yoshioka의 RT-07 대비 해석). "참석자 각자의 노트북·휴대폰"은 이득이 큰 쪽의 배치에 해당한다.
- 추정: 등록 없이 쓸 수 있는 신호는 크게 두 갈래다. 하나는 기기 간 에너지·공간 특징(Chetupalli, Group Transcribe 방식)이고, 다른 하나는 음성 임베딩 클러스터링이다. 연구 결과로 보면 둘을 결합할 때 가장 유리할 가능성이 높다.
- 추정: 브라우저 기반 다중 기기 수집에서는 다음 실무 이슈가 핵심 리스크다.
  - 기기별 클럭 드리프트(SRO): 수십 ppm 수준이면 수 분 만에 수십 ms 어긋남이 생긴다(일반적 추정치이며 출처 미확인).
  - 네트워크 지연 지터.
  - 기기별 AEC/AGC/NS 처리 차이.
  - 기기 품질 편차: 단순 결합하면 오히려 악화될 수 있다(Yoshioka 관찰).

### Gaps
- 휴대폰과 노트북 혼합 애드혹 환경에서 등록 없는 diarization DER을 단일 기기 대비로 직접 비교한 최신(2024~2026) 공개 벤치마크를 찾지 못했다. LibriWASN 결과표는 열람하지 못했다.
- Chetupalli 논문의 기기 수, 회의 수, baseline 비교는 초록만으로 확인할 수 없었다.

## Q4. 단일 기기 다중 마이크: 노트북 브라우저가 여러 마이크 채널을 노출하나, 브라우저에서 DOA 기반 diarization이 가능한가

### Takeaway
현실적으로 어렵다.
- Chrome의 `getUserMedia`는 최대 2채널로 하드코딩돼 있다.
- Safari는 1채널만 지원한다.
- Apple Silicon MacBook 내장 마이크(3-mic 어레이)는 1채널로 노출된다.
- 따라서 일반 노트북 내장 마이크로 브라우저에서 DOA를 얻는 것은 사실상 불가능하다.
- 외장 USB 스테레오·어레이 마이크와 Chrome/Firefox 조합에서 처리 기능(AEC/NS/AGC)을 끄면 2채널을 받을 수 있다. 하지만 2채널로는 좌우 1차원 방향 정도만 추정할 수 있다(추정).

### Cited Findings
- **Chrome 2채널 상한 [medium]** (W3C 메일링 2024-11-22, w3c/mediacapture-main #1021 관련): "At least under Chrome, the maximum channel count has been hardcoded to `2`." 이 제한은 getUserMedia가 처음 구현된 이래 계속됐다고 한다. Chromium issue 40403559가 링크돼 있다. Chromium의 공식 입장은 확인하지 못했다. [W3C public-webrtc-logs 2024Nov/0191](https://lists.w3.org/Archives/Public/public-webrtc-logs/2024Nov/0191.html)
- **브라우저와 기기별 2채널 지원 [high]** (AddPipe 2026-05-28)
  - 브라우저: Chrome과 Firefox는 2채널과 `channelCount` 제약을 지원한다. "Safari currently supports only 1-channel audio."
  - 처리 끄기: 진짜 스테레오를 얻으려면 `echoCancellation`, `noiseSuppression`, `autoGainControl`을 모두 false로 해야 한다.
  - 진짜 스테레오가 나온 기기: Logitech C925E(Chrome).
  - 같은 mono가 두 채널로 복제된 기기: OBSBOT Meet 2.
  - 내장 마이크: "our M1, M2 and M3 MacBook PROs had only 1 channel output from the built-in microphones." 2017년형 MacBook Pro와 MacBook 내장 마이크는 2채널 소스로 나열됐다.
  - [AddPipe – Recording True Stereo Audio Using getUserMedia](https://blog.addpipe.com/recording-true-stereo-audio-using-getusermedia/)
- **Safari [medium]**: WebKit 버그로 getUserMedia가 "channelCount" 제약을 지원하지 않는다는 보고가 있다. [WebKit Bug 210231](https://bugs.webkit.org/show_bug.cgi?id=210231)
- **Firefox [medium]** (Mozilla WebRTC 블로그, 검색 요약): `channelCount`를 exact 4로 요구하면 OverconstrainedError가 난다. [Mozilla blog – channelCount constraint](https://blog.mozilla.org/webrtc/channelcount-microphone-constraint/)
- **macOS 네이티브에서도 1채널 [medium]** (사용자 포럼 보고)
  - Audio MIDI Setup에서 2021 M1 Pro 내장 마이크는 1채널만 선택할 수 있다.
  - 2019 16인치 MacBook Pro도 1채널이다(2013년형은 2채널).
  - 4개 구멍 내장 마이크가 "1 channel input (with all 4 channels merged)"로 보인다는 보고가 있다.
  - Apple 공식 가이드는 MacBook Pro에 "three-microphone array"가 있다고만 기술하고, 소프트웨어 노출 방식은 밝히지 않는다.
  - [Apple Community 254122783](https://discussions.apple.com/thread/254122783), [Apple Community 251401935](https://discussions.apple.com/thread/251401935), [Apple Community 254239272](https://discussions.apple.com/thread/254239272), [Apple MacBook Pro guide](https://support.apple.com/guide/macbook-pro/aside/apd8a8f14de5/mac)
- **AVFoundation 기본값 [medium]**: 기본 multichannel 모드는 단일 채널 녹음이다(검색 요약). [Apple Developer – multichannelAudioMode](https://developer.apple.com/documentation/avfoundation/avcapturedeviceinput/multichannelaudiomode.md)
- **Microsoft의 공간 정보 활용 사례 [medium]**: 전용 하드웨어(마이크 어레이와 360° 카메라)에서는 SSL을 diarization에 썼다(Q3의 ASRU 2019 참조). [arXiv 1912.04979](https://arxiv.org/pdf/1912.04979)

### Inferences
- 추정(불확실): Apple 내장 마이크가 1채널로 노출되는 이유는 OS 단에서 어레이를 빔포밍 또는 믹스한 결과만 내보내기 때문으로 보인다. 다만 Apple이 이를 공식 확인한 자료는 찾지 못했다.
- 추정(불확실): Windows 노트북의 2-mic "Microphone Array" 장치는 드라이버나 APO 설정에 따라 2채널로 노출될 수 있다. 그래도 Chrome 상한(2)과 브라우저 기본 신호처리 때문에 DOA 품질은 낮을 것이다. 직접 측정한 자료는 찾지 못했다.
- 추정: 2채널, 간격 수 cm라는 조건은 GCC-PHAT로 좌우 방위각을 거칠게 추정하는 수준이다. 4명 이상이 둘러앉은 회의에서 전후 모호성과 잔향 때문에 단독 diarization 신호로 쓰기는 어렵다. 보조 특징(화자 전환 힌트) 정도로만 쓸 수 있을 것이다.
- 추정: 브라우저에서 DOA가 꼭 필요하다면 현실적인 경로는 둘 중 하나다. 다채널 USB 어레이(예: ReSpeaker류)가 장치 내부에서 DOA를 계산해 HID나 별도 채널로 내보내게 하거나, 네이티브 앱으로 우회하는 것이다.

### Gaps
- Chromium issue 40403559의 현재(2026-12) 상태를 직접 확인하지 못했다.
- 주요 Windows와 Android 노트북·휴대폰에서 브라우저가 실제로 받는 채널 수를 정리한 체계적 측정 자료를 찾지 못했다.
- 브라우저 기반 DOA diarization 구현이나 논문은 찾지 못했다.

## Q5. 참석자 휴대폰을 추가 마이크로 쓰는 대면 회의 전사 제품·앱

### Takeaway
선례가 있다.
- **Microsoft Group Transcribe** (Microsoft Garage, iOS): 같은 방의 각자 휴대폰에서 기기별 음량을 비교해 가장 가까운 기기의 소유자에게 발화를 귀속한다. 음성 등록 없이 동작하며 4명 이하에서 최적이다.
- **Ava** (청각장애인용 캡션): 각자 휴대폰으로 참여해 화자별 색상과 이름으로 구분한다.
- **Microsoft Translator 다중 기기 대화**: 각자 기기로 참여한다.
- 상용 회의실 제품(Teams/Zoom/Meet/Webex)은 이 방식을 쓰지 않는다(Q1·Q2 참조).

### Cited Findings
- **Group Transcribe 귀속 방식 [high]** (FAQ 페이지, 날짜 미표기)
  - 원리: "By comparing the level of a person's voice volume on each microphone across devices, the cloud service attempts to identify which device is closest to the speaker".
  - 조건: 같은 방에서 각자 앱을 써야 한다.
  - 인원: Bluetooth 참여는 4명까지이고, 전체적으로 "works best for in-person meetings up to four people"이다.
  - 등록 없음: "does not create or use speaker recognition identifiers of meeting participants". 표시 이름은 기기에만 저장된다.
  - 앱이 없는 참석자가 있으면 그 사람의 발화는 "will be attributed to other speakers"되어 귀속 정확도가 떨어진다.
  - 같은 방이 아니면 품질이 저하된다.
  - [Microsoft Translator – Group Transcribe FAQ](https://www.microsoft.com/en-us/translator/group-transcribe-faq/)
- **Group Transcribe 현황 [medium]**: 2022년 Microsoft 블로그는 Group Transcribe(iOS)를 대면 대화의 실시간 전사·번역 앱으로 소개했다. 2026년 현재 서비스 상태와 단종 여부는 확인하지 못했다. [Microsoft Translator blog 2022-03-17](https://microsoft.com/en-us/translator/blog/2022/03/17/microsoft-translator-and-group-transcribe-apps-can-help-bridge-the-communication-gap-for-refugees)
- **Ava [medium]**: 참석자 각자가 스마트폰에 앱을 설치하고, 그 마이크로 대화를 전사한다. 캡션은 화자별로 태깅과 색상 구분이 되며, QR로 참여하면 이름이 표시된다. "works best when everyone in the conversation has the Ava app"이다. 출처가 오래됐거나 2차 출처다. [TechCrunch 2016](https://techcrunch.com/2016/11/21/ava-gives-the-hearing-impaired-a-more-present-voice-in-group-conversations), [HearingTracker – Ava](https://www.hearingtracker.com/apps/ava), [Ava Mobile](https://www.ava.me/mobile)
- **Microsoft Translator 다중 기기 대화 [medium]**: 각 참가자가 자기 기기(앱 또는 translate.it 웹)로 QR이나 5자리 코드를 통해 참여한다. Azure Speech의 multi-device conversation은 preview 기능으로 기술돼 있다. 같은 방 다중 기기 간 에코와 중복 처리 방식은 확인하지 못했다. [Microsoft Learn – multi-device conversation](https://learn.microsoft.com/en-ca/azure/ai-services/speech-service/multi-device-conversation), [Microsoft Translator live feature help](https://microsoft.com/translator/help/live-feature)

### Inferences
- 추정: Group Transcribe의 "기기 간 음량 비교 → 가장 가까운 기기 소유자" 방식은 등록 없이 이름까지 붙이는 가장 단순한 방식이다. 우리 MVP의 "참석자가 각자 휴대폰이나 노트북으로 링크 접속" 시나리오에 그대로 대응한다.
  - 한계: 앱이 없는 참석자는 오귀속된다. 인원이 많아지면 기기 간 거리가 비슷해져 판단이 어려워진다. 이것이 4명 권장의 이유로 추정되지만 확인되지 않았다.
- 추정: 브라우저로 구현하면 각 기기에서 AEC/NS/AGC를 꺼야 기기 간 음량 비교가 공정해진다(AddPipe의 처리 해제 요건과 연결). 반대로 AGC가 켜져 있으면 기기마다 증폭이 달라 음량 비교가 왜곡된다.

### Gaps
- Group Transcribe의 귀속 정확도 수치와 2026년 서비스 상태는 공개 자료로 확인하지 못했다.
- Otter·Granola·Fireflies·tl;dv·Plaud 등 주요 노트테이커가 "여러 참석자 휴대폰을 마이크로 묶는" 대면 모드를 제공하는지는 확인하지 못했다(이번 조사 범위에서 검색하지 않음).

## Q6. 원거리 단일 마이크 vs 근접 마이크: DER·WER 차이 수치 (NOTSOFAR, AMI, AliMeeting 등)

### Takeaway
같은 diarization 모델에서 원거리 단일 마이크는 헤드셋 대비 DER이 수 %p 나빠진다(pyannote 3.1, AMI 기준 18.8% → 22.4%). ASR 쪽 격차는 훨씬 크다(AliMeeting CER: 근접 약 8~10% vs 원거리 33~49%). NOTSOFAR-1의 단일 기기는 단채널 22.2%, 다채널 10.8% tcpWER로, 공간 정보 유무가 최상위 시스템 사이에서도 약 2배 차이를 만든다. 사람 수가 늘수록 원거리 DER은 급격히 나빠진다(AliMeeting: 2명 4.8% → 4명 23.2%, collar 0.25s).

### Cited Findings
- **AMI, pyannote 3.1 [high]** (모델 카드; collar 0, 겹침 포함 "Full" 조건): 같은 모델로 헤드셋 대비 원거리 단일 채널에서 3.6%p 나빠졌다. [HF pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)

  | 데이터셋 | DER (%) |
  |---|---|
  | AMI headset mix | 18.8 |
  | AMI array1 channel 1 | 22.4 |
  | AliMeeting channel 1 (원거리 어레이 1채널) | 24.4 |
  | AISHELL-4 | 12.2 |

- **AMI 학습 데이터 겹침 주의 [medium]**: pyannote는 AMI로 학습했으므로 AMI 점수가 낙관적일 수 있다. [arXiv 2502.12714](https://arxiv.org/pdf/2502.12714)
- **AliMeeting ASR, Table 4 단일 화자 CER [high]**: Ali-near가 헤드셋, Ali-far가 원거리다. 근접과 원거리 사이에 약 4배 격차가 있다. [arXiv 2110.07393 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2110.07393)

  | 모델 | 학습 데이터 | Eval-Ali-near CER (%) | Eval-Ali-far CER (%) |
  |---|---|---|---|
  | A | 근접 데이터만 | 9.9 | 49.0 |
  | C | 외부 데이터 추가 | 7.8 | 35.0 |
  | D | 시뮬레이션 증강 | 8.2 | 33.3 |

- **AliMeeting DER [high]**: 근접(헤드셋) 데이터에 대한 diarization DER은 보고되지 않았다. 원거리 DER은 Q3의 표 참조(전체 15.24%, collar 0.25s). [arXiv 2110.07393 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2110.07393)
- **Yoshioka 2019, 사내 회의 [high]**: 단일 기기 SAWER 34.4%, 7대 결합 26.7%, IHM+정답 diarization 14.4%다. 비겹침 WER은 SDM 20.6%, IHM 13.2%다. [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545)
- **Yoshioka 2019, NIST RT-07 [high]**: 원거리가 겹침에 특히 취약함을 보여준다. [arXiv 1905.02545](https://arxiv.org/pdf/1905.02545)

  | 조건 | 비겹침 WER (%) | 겹침 ≤4 WER (%) |
  |---|---|---|
  | SDM | 16.7 | 28.2 |
  | IHM | 12.3 | 15.9 |

- **NOTSOFAR-1 [high]**: 근접(close-talk) 결과는 보고되지 않았다. 같은 기기의 SC와 MC 격차만 있다. eval tcpWER은 SC 1위 22.2%, MC 1위 10.8%다. baseline은 SC 41.4%, MC 28.3%다. [arXiv 2501.17304](https://arxiv.org/html/2501.17304v2)
- **CHiME-6 [medium]**: 일상 대화, 원거리 단일 어레이 baseline DER이 dev 63.42%, eval 68.20%다. 회의보다 훨씬 어려운 디너파티 시나리오다. [arXiv 2006.07898](https://arxiv.org/pdf/2006.07898)

### Inferences
- 추정: 브라우저 노트북 한 대(원거리 단일 채널)를 쓰는 MVP의 DER 기대치는 AMI array 단일 채널(약 22%)과 AliMeeting 1채널(약 24%) 수준이다. 4명 이상이고 겹침이 많은 한국어 회의라면 더 나빠질 수 있다. 이는 공개 벤치마크에서 옮겨온 추정이며, 한국어 실측이 필요하다.
- 추정: 원거리에서 diarization DER 손실(수 %p)보다 ASR 손실(수십 %p CER)이 더 크다. 참석자 개인 기기 마이크를 추가하면 화자 귀속보다 ASR 품질 개선 효과가 더 클 수 있다(Yoshioka: 비겹침 WER이 IHM의 약 3%p 이내로 근접).

### Gaps
- AMI에서 같은 시스템으로 IHM, SDM, MDM의 DER을 나란히 비교한 최신 표는 pyannote 모델 카드 외에 확보하지 못했다. SDBench(arXiv 2507.16136)에 AMI-IHM과 AMI-SDM 수치가 있을 수 있으나 열람하지 못했다.
- NOTSOFAR-1에는 근접 마이크 기준선이 없어, "단일 노트북 vs 근접 마이크" 격차를 NOTSOFAR로는 직접 제시할 수 없다.
- 한국어 회의에서 원거리와 근접 diarization을 비교한 공개 수치는 찾지 못했다.
