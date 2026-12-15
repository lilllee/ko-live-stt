# 글로벌 AI 회의록 앱·녹음기의 화자 구분(diarization) 방식 — 특히 단일 기기 대면 회의

조사 기준일: 2026-12-13. 출처 날짜는 각 항목에 표기했다. Zendesk 도움말(Otter, Plaud)은 공개 Help Center API로 원문을 받아 created/updated 타임스탬프를 확인했다.
신뢰도 표기:
- **[높음]** 제조사 공식 문서(2026년 갱신분)나 공식 엔지니어링 블로그
- **[중간]** 공식이지만 오래됐거나 날짜가 없는 문서, 주요 언론, 벤더가 직접 한 비교 테스트
- **[낮음]** 경쟁사 마케팅, 사용자 1인의 일화, 검색 스니펫만 확인한 경우
- **(추정)** 출처 없이 내가 추론한 내용

---

## Q1. 한 기기로 녹음한 대면 회의에서 화자를 나누는가? (온라인 회의와 구분)

### Takeaway
"온라인 회의의 화자 이름"과 "대면 회의의 화자 분리"는 대부분의 제품에서 완전히 다른 메커니즘이다. 온라인 회의 쪽은 회의 플랫폼의 참가자명·active-speaker 메타데이터를 읽거나, 마이크와 시스템 오디오를 채널로 나눠서 처리한다. 대면 회의(단일 마이크)는 순수 음향 diarization에 의존하고, 결과는 거의 예외 없이 익명 라벨(Speaker 1/2, A/B)로 나온다. Granola 데스크톱과 Notion 데스크톱은 대면 회의에서 사실상 화자를 나누지 못한다. 대면 회의를 위해 따로 만든 모바일 앱(Granola iPhone/Android, Fireflies 모바일, tl;dv Mobile, Fathom iOS, Read.ai iPhone, Krisp 모바일)과 전용 녹음기(Plaud), Pixel Recorder는 익명 라벨로 분리한다.

### Cited Findings

**Granola**
- 데스크톱(macOS/Windows): 화자 태그(speaker tags)가 없거나 꺼져 있으면 전사는 **Me / Them**으로 표시된다. 각각 "your microphone input and system audio"에 해당한다. 이름이 붙는 speaker tags는 Google Meet, Zoom, Microsoft Teams에서만 동작하고, 회의 앱 화면에 보이는 참가자명과 active-speaker 정보를 macOS Accessibility나 Chrome 확장으로 읽는 방식이다. **[높음]** — [Granola Docs: Speaker tags](https://docs.granola.ai/help-center/taking-notes/speaker-attribution) (날짜 없음, 2026-12-13 확인)
- 같은 문서에 "Multiple people speaking through one shared meeting-room device can't be told apart"라고 명시돼 있다. 공용 회의실 장비 한 대로 여러 명이 말하면 구분하지 못한다는 뜻이다. **[높음]** — [Granola Docs: Speaker tags](https://docs.granola.ai/help-center/taking-notes/speaker-attribution)
- 데스크톱 문서는 대면 회의에 대해 "transcript labels your microphone as Me and system audio as Them"이라고만 쓰고 별도 분리 기능은 언급하지 않는다. 대신 "Granola's AI still infers speakers from context"라며, 요약을 만드는 LLM이 맥락으로 화자를 추정하고 사용자가 노트에서 이름을 고치는 방식을 안내한다. **[높음]** — [Granola Docs: How transcription works (llms-full.txt 내)](https://docs.granola.ai/llms-full.txt)
- 모바일(iPhone/Android)은 대면 회의용으로 설계됐다. "The Granola mobile app (iPhone and Android) can also distinguish speakers during in-person meetings." 전사에는 "Speaker A, Speaker B"로 표시되고, 화자 식별이 100% 정확하지 않아도 enhanced notes(LLM 요약)가 뉘앙스를 잘 잡는다고 설명한다. **[높음]** — [Granola Docs: How transcription works on mobile](https://docs.granola.ai/help-center/ios/transcription)
- 모바일 OS는 다른 앱의 오디오를 캡처하지 못하게 막기 때문에, 모바일 Granola는 온라인 회의를 전사하지 못한다. 대면 회의와 Granola 내장 다이얼러로 거는 발신 통화만 지원한다. **[높음]** — [Granola Docs: Mobile getting started](https://docs.granola.ai/llms-full.txt)
- tl;dv 블로그 작성자가 2026-11-21에 2인 카페 대화로 테스트했을 때, Granola iPhone 앱은 "labeled Speaker A and Speaker B correctly from the first line"이었다. 다만 앱 안에서 화자 이름을 바꾸는 방법은 찾지 못했다고 한다. 경쟁사 블로그이고 작성자가 이를 직접 밝혔다. **[중간]** — [tl;dv: AI Note Taker for In-Person Meetings (2026-11-21)](https://tldv.io/blog/ai-note-taker-in-person-meetings/)
- 경쟁사 Wispr는 13개 녹음을 두 도구에 동시에 들려 비교했는데 Granola가 모든 줄을 "Me" 또는 "Them"으로 표시했다고 주장한다. 데스크톱 기준으로 보인다. **[낮음: 경쟁사]** — [Wispr: Granola vs Wispr Notetaker](https://wisprflow.ai/notetaker/vs-granola)
- 한 LessWrong 사용자는 Granola가 대면 회의에서는 누가 말했는지 몰라서 쓸모가 떨어진다며, 별도의 음성 클러스터링 도구를 직접 만들어 보완했다고 적었다. **[중간: 사용자 1인]** — [LessWrong: Vibecoding speaker labeling to supplement Granola](https://lesswrong.com/posts/ztT5FKD7mi7dj6SWj/vibecoding-speaker-labeling-to-supplement-granola)

**Otter.ai**
- 녹음 종류에 따라 라벨링 경로가 다르다. Notetaker로 참여하는 온라인 회의(Zoom/Meet/Teams 등)에서는 "Participant names may pull from your video platform"이라고 해서 플랫폼 참가자명을 쓴다. 반면 "Ad-hoc or uploaded recording"(즉 앱으로 직접 녹음한 대면 회의나 업로드 파일)은 "No participant data is available, so all speakers show as unknown, or Speaker 1, Speaker 2". 이 표는 음성 학습을 끈 경우를 설명하지만, diarization 자체("Speaker segmentation still runs")는 항상 돈다고 명시한다. **[높음]** — [Otter Help: Disable Speaker Learning (2026-05-21 작성, 2026-10-07 갱신)](https://help.otter.ai/hc/en-us/articles/40643231903639-Disable-Speaker-Learning)
- 음성 학습이 켜진 기본 상태에서는 이전에 태그한 화자를 가져온 녹음이나 새 녹음에서도 "automatically identify and label"한다. 처음 보는 화자는 처리가 끝난 뒤 수동으로 이름을 붙여야 한다. **[높음]** — [Otter Help: Transcribe an existing conversation recording (2026-12-09 갱신)](https://help.otter.ai/hc/en-us/articles/360059448294-Transcribe-an-existing-conversation-recording)
- tl;dv 테스트(2인 대면)에서 Otter는 "The transcript itself showed no speaker labels"였고 요약에는 "Unknown Speaker"로 나왔다. 화자 분리 점수는 3점 만점에 1점이다. 공식 문서의 "Speaker 1, 2로 분리"와 충돌하는데, 앱 버전이나 녹음 조건 차이일 수 있다. **[중간]** — [tl;dv 테스트 (2026-11-21)](https://tldv.io/blog/ai-note-taker-in-person-meetings/)

**Notion AI Meeting Notes (Notion Notetaker)**
- 데스크톱 앱의 화자 라벨은 "works best for virtual one-on-one meetings"이다. 대면 회의나 그룹 회의에서는 "speaker labeling may be limited"라고 하고, 특히 "multiple people share one microphone"일 때나 브라우저·모바일 앱을 쓸 때 신뢰도가 떨어진다고 명시한다. **[높음]** — [Notion Help: How to use Notion Notetaker](https://www.notion.com/help/ai-meeting-notes) (날짜 없음, 2026-12-13 확인)
- 브라우저는 마이크 오디오만 받기 때문에 "best suited for in-person conversations"이고, 모바일은 휴대폰 마이크로 녹음한다. 그룹 온라인 회의의 화자 라벨은 Google Meet 애드온(Chrome 데스크톱)과 Zoom(Mac) 참가자 목록·active speaker 읽기로 처리한다. **[높음]** — [Notion Help](https://www.notion.com/help/ai-meeting-notes)
- 서드파티 블로거에 따르면 Speaker Attribution v1.0은 1:1 회의에 최적화돼 있어 local(내 마이크)과 remote(시스템 오디오)를 깔끔하게 나눈다. **[낮음~중간: 검색 스니펫]** — [Matthias Frank: Notion meeting notes speaker attribution](https://matthiasfrank.de/en/notion-updates/notion-meeting-notes-speaker-attribution.md)

**Fireflies.ai**
- 2024~2025년에 출시된 iOS/Android 모바일 앱은 대면 회의를 녹음·전사하고, 공식 블로그는 "Speaker 1, Speaker 2, Speaker 3"로 분리한다고 설명한다. **[중간: 벤더 블로그]** — [Fireflies blog: AI note taker for in-person meetings](https://fireflies.ai/blog/ai-note-taker-for-in-person-meetings); [CXOToday: Fireflies mobile app launch](https://cxotoday.com/media-coverage/fireflies-ai-launches-mobile-app-bringing-its-ai-notetaker-to-in-person-meetings/)
- 반면 Fireflies 지식베이스는 화자 라벨을 수정해야 하는 이유로 "speakers often aren't auto-detected on mobile recordings"를 들고, 업로드 파일은 "label them generically as Speaker 1, 2"라고 적는다. 모바일 대면 녹음의 자동 분리가 불안정하다는 점을 공식 문서가 인정한 셈이다. **[중간: 공식, 날짜는 '1개월 전 갱신'으로만 표시]** — [Fireflies Guide: How to edit speaker labels or names](https://guide.fireflies.ai/hc/en-us/articles/360020248198-How-to-Change-the-Names-of-Speakers)
- tl;dv 테스트에서 Fireflies는 "separated Speaker 1 and Speaker 2 with colors and timestamps"로 3/3점을 받았다. **[중간]** — [tl;dv 테스트](https://tldv.io/blog/ai-note-taker-in-person-meetings/)

**tl;dv**
- tl;dv Mobile은 베타이고 녹음만 하는 "Lite" 앱이다. 녹음은 데스크톱 워크스페이스로 보내져 처리된다. 테스트에서는 "Speaker 00 and Speaker 01"로 분리했고 점수는 3/3이었다. 캘린더 초대가 없으면 참가자를 손으로 추가하라고 요청한다. 화자 수가 아니라 이름 정보를 받는 용도다. **[중간: 자사 블로그 테스트]** — [tl;dv 테스트](https://tldv.io/blog/ai-note-taker-in-person-meetings/)

**Plaud (Note / NotePin / NotePin S)**
- NotePin S는 "separates the different speakers in multi-person conversations and labels them Speaker 1, Speaker 2". 라벨은 "indicate different speakers, not verified names"이다. 소그룹, 한 사람씩 말하기, 기기 근접, 낮은 소음 조건에서 가장 잘 동작한다. **[높음]** — [Plaud Support: Can Plaud NotePin S separate different speakers? (2025-12-29 작성, 2026-10-20 갱신)](https://support.plaud.ai/hc/en-us/articles/53770966441497-Can-Plaud-NotePin-S-separate-different-speakers)
- 현재 앱(v4.0.x 이상)에서는 Settings > Preferences > Transcription & summary > Auto speaker labeling > **Separate speakers**를 켜야 화자가 분리된다. 6시간 넘는 오디오는 지원하지 않는다. **[높음]** — [Plaud Support: Auto speaker labeling (v4, 2026-12-11 갱신)](https://support.plaud.ai/hc/en-us/articles/63429907861657-Auto-speaker-labeling)

**Google Recorder (Pixel)**
- Pixel 6 이상은 온디바이스로 "detect and label distinct speakers"하며 라벨은 Speaker 1, 2, 3 순서로 붙는다. **"Speaker labels are available only in US English."** 한국어는 지원하지 않는다. **[높음]** — [Google Pixel Help: Recorder speaker labels](https://support.google.com/pixelphone/answer/16269004?hl=en) (날짜 없음, 2026-12-13 확인)

**Apple (Voice Memos, Notes 녹음, 통화 녹음)**
- 서드파티 가이드 여러 곳에 따르면 Voice Memos의 내장 전사는 iOS 26 기준으로 화자 분리가 없고 텍스트 한 덩어리로 나온다. **[중간: 서드파티 다수 일치, Apple 공식 확인 못함]** — [convertaudiototext: transcribe voice memo iPhone](https://convertaudiototext.com/blog/how-to-transcribe-voice-memo-iphone); [Speakwise: Does Voice Memos transcribe (2026)](https://speakwiseapp.com/blog/does-voice-memos-transcribe)
- Notes 앱 녹음 전사에 대해서는 증언이 엇갈린다. TechRadar는 iOS 18부터 "Speaker 1, Speaker 2" 같은 익명 라벨이 붙는다고 썼지만(검색 스니펫만 확인), iOS 18 시기 MacRumors 포럼 사용자는 "won't discern between different speaker voices. It's just one long transcript"라고 했다. **[낮음: 상충]** — [TechRadar](https://www.techradar.com/phones/iphone/this-hidden-iphone-feature-lets-you-record-and-transcribe-but-its-still-not-as-good-as-android-voice-recorder); [MacRumors Forums](https://forums.macrumors.com/threads/notes-audio-transcription.2436709)
- 통화 녹음(iOS 18.1 이상)은 녹음과 전사가 Notes에 저장된다. 전사 화자 라벨에 대해 Tom's Guide와 TechRadar는 이름 없는 익명 라벨이라고 했는데, 2024년 리뷰이고 스니펫만 확인했다. Apple 공식 페이지에는 라벨 방식이 나와 있지 않다. **[낮음]** — [Apple Support 121583](https://support.apple.com/en-us/121583); [Tom's Guide (2024)](https://www.tomsguide.com/phones/iphones/i-tried-apples-new-call-recording-feature-and-this-ios-18-1-addition-was-worth-the-wait)
- 2026년 6월 Apple 개발자 포럼에 한 개발자가 SpeechAnalyzer를 쓰면서 "Apple doesn't support this in '26"이라고 적었다. WWDC 2026 세션 목록에서도 diarization 언급을 찾지 못해 FluidAudio(서드파티)를 쓸 예정이라고 했다. Apple 쪽 답변은 없다. 즉 Apple의 공개 음성 API에는 2026년 기준 네이티브 diarization이 없다는 사용자 증언이다. **[중간: 개발자 1인, 반박 없음]** — [Apple Developer Forums: Native diarization in '27? (2026-06)](https://developer.apple.com/forums/thread/829621)

**Microsoft (Word/OneNote Transcribe, Teams/Copilot)**
- Word/OneNote Transcribe는 실시간 녹음과 파일 업로드를 모두 받고, "identifies and separates different speakers and labels them Speaker 1, Speaker 2". 대면 회의에서는 방 전체 소리를 받는 마이크를 쓰라고 권하고, 마이크 입력을 잘못 고르면 "results may be disappointing"이라고 경고한다. **[높음]** — [Microsoft Support: Transcribe your recordings](https://support.microsoft.com/en-us/office/transcribe-your-recordings-7fc2efec-245e-45f0-b053-2a97531ecf57) (날짜 없음)
- Teams Rooms에서 방 안 참가자를 식별하려면 사전 음성 프로필이 있어야 한다(**excluded: voice enrollment**). 프로필이 없으면 전사에 "Speaker 1,2 (Room name)"로 나오거나, AI 노트에서는 발화가 방 이름으로 귀속된다. **[높음]** — [Microsoft Support: Use Teams Rooms to identify in-room participants](https://support.microsoft.com/en-us/teams/calls-devices/use-microsoft-teams-intelligent-speakers-to-identify-in-room-participants-in-a-meeting-transcription)
- 2026-12-02 Message Center 공지 MC1577158: Teams 모바일에 **Facilitator 대면 노트 작성**이 추가되고 "Speaker attribution helps distinguish who said what in the transcript"라고 한다. 2026년 12월 중순부터 전 세계 GA 롤아웃이며 Microsoft 365 Copilot 라이선스가 필요하다. 화자 귀속 방식(diarization인지 음성 프로필인지)은 공개하지 않았다. **[높음: 공지 / 방식은 미상]** — [MC1577158 (2026-12-02)](https://mc.merill.net/message/MC1577158)
- Microsoft Q&A 답변: 한 사람만 단일 기기로 Teams에 접속하고 나머지가 개별 접속하지 않으면, 표준 Teams 전사는 로컬 화자들을 별도 참가자로 안정적으로 구분하지 못한다. **[낮음~중간: 검색 스니펫]** — [Microsoft Q&A: transcribing in face to face meetings](https://learn.microsoft.com/en-us/answers/questions/5849526/transcribing-in-face-to-face-meetings)

**Fathom**
- 예전 도움말에는 "we do not support in-person meetings or conferences natively"라고 돼 있다. 날짜를 확인하지 못했고 현재는 outdated일 가능성이 있다. **[중간]** — [Fathom Help: Can I use Fathom to record in-person meetings?](https://help.fathom.video/en/articles/5500225)
- 2026-04-15에 bot-less 모드를 출시하면서 "focused on getting speaker diarization right"라고 했고, 대면 회의용 iOS 앱 계획을 발표했다. **[높음]** — [TechCrunch (2026-04-15)](https://techcrunch.com/2026/04/15/fathom-adds-a-bot-less-meeting-mode-in-a-bid-to-take-on-granola/)
- 2026년 10월 릴리스 노트: "The Fathom iOS app is now available on the App Store." 휴대폰으로 대면 대화를 녹음하는 용도다. App Store 설명에 "automatic speaker identification for multi-speaker conversations"가 있다는 내용은 검색 스니펫으로만 확인했다. **[높음 / 화자 기능은 낮음~중간]** — [Fathom Release Notes](https://help.fathom.video/en/articles/6220097); [App Store: Fathom AI Notetaker](https://apps.apple.com/app/id6751613402)

**Read.ai**
- 2024-10-21 iPhone 앱을 출시하며 대면 회의 오디오를 캡처한다고 했고, "Unique Speaker Detection: Read AI automatically recognizes each speaker as a unique contributor"라고 소개했다. **[중간: 2024년 자사 발표, 현재 동작은 미확인]** — [Read AI blog (2024-10-21)](https://www.read.ai/post/read-ai-launches-iphone-app-for-in-person-meetings)
- 경쟁사 Wispr는 Read.ai의 로컬 캡처가 화자 귀속 없이 전사되고, 하이브리드 회의의 방 쪽은 "Conference Room - Speaker 1"로 나온다고 주장한다. **[낮음: 경쟁사]** — [Wispr: Best AI meeting assistant for hybrid meetings](https://wisprflow.ai/notetaker/best-ai-meeting-assistant-hybrid-meetings)

**Krisp**
- 마케팅 페이지에 따르면 휴대폰으로 회의실에서 녹음해 업로드하면 "recognizes multiple speakers of your offline call, accurately and labels them automatically". 언어 수는 같은 페이지 안에서 17개와 60개 이상으로 서로 다르게 적혀 있다. **[낮음~중간: 마케팅]** — [Krisp: AI note taker for in-person meetings](https://krisp.ai/ai-note-taker/in-person-meetings)

**기타(관련성 있음)**
- Jamie: tl;dv 테스트에서 Speaker 0/1로 분리해 3/3점을 받았고, 회의 상단에 "Name speakers" 버튼이 있다. **[중간]** — [tl;dv 테스트](https://tldv.io/blog/ai-note-taker-in-person-meetings/)
- Samsung Galaxy Voice Recorder(Transcript Assist): Samsung UK 지원 페이지는 "speaker recognition that captures the individual closest to the microphone"이라고만 설명한다. 기본 라벨이 Speaker 1/2이고 이름 변경이 가능하다는 내용은 Tom's Guide(Galaxy S24) 스니펫으로만 확인했다. 한국어 화자 분리 지원 여부는 확인하지 못했다. **[낮음~중간]** — [Samsung UK: How to use Galaxy AI Transcript Assist](https://www.samsung.com/uk/support/mobile-devices/how-to-use-galaxy-ai-transcript-assist/); [Tom's Guide: Galaxy S24 Voice Recorder](https://www.tomsguide.com/phones/samsung-phones/how-to-transcribe-and-summarize-voice-recordings-on-the-galaxy-s24)

### Inferences

#### 제품별 요약 매트릭스 (위 출처 종합, 단일 기기 대면 회의 기준)

| 제품 | 단일 기기 대면 회의 화자 분리 | 라벨 형태 | 온라인 회의 화자명 출처 |
|---|---|---|---|
| Granola 데스크톱 | 사실상 없음(마이크 전체가 Me) | Me / Them | 회의 앱 UI의 active speaker(Accessibility/확장) |
| Granola 모바일 | 있음(음향 diarization) | Speaker A/B | 해당 없음(온라인 회의 캡처 불가) |
| Otter | 있음 + 과거 태그 기반 음성 매칭 | Speaker N / Unknown → 학습된 이름 | 플랫폼 참가자명 + 음성 매칭 |
| Notion | 제한적(1:1 local/remote 위주) | 새 줄 분리, 라벨은 제한적 | Meet 애드온, Zoom 참가자 목록, 캘린더 |
| Fireflies 모바일 | 있음(공식 문서도 불안정 인정) | Speaker 1/2 | 봇 참여, 플랫폼 이름 |
| tl;dv Mobile(베타) | 있음 | Speaker 00/01 | 봇 |
| Plaud | 있음(후처리) | Speaker 1/2 (+본인 음성 프로필) | 해당 없음(데스크톱 앱 별도) |
| Pixel Recorder | 있음(온디바이스 스트리밍), 미국 영어만 | Speaker 1/2 | 해당 없음 |
| Apple Voice Memos/Notes | 없음 또는 불명확 | 단일 텍스트(추정) | 해당 없음 |
| MS Word/OneNote Transcribe | 있음 | Speaker 1/2 | 해당 없음 |
| MS Teams Rooms | 사전 음성 등록 시에만 이름(제외 대상) | Speaker 1,2 (Room) | Teams 참가자 |
| MS Teams 모바일 Facilitator | 있음(2026-12 롤아웃, 방식 미공개) | 미상 | Teams |
| Fathom iOS | 있음(2026-10 출시, 세부 미상) | 미상 | 봇 / bot-less |
| Read.ai iPhone | 주장은 있음, 경쟁사가 반박 | 미상 | 봇 |
| Krisp 모바일 | 있음(마케팅 주장) | 미상 | 데스크톱 오디오 |

- 데스크톱 bot-less 도구(Granola, Notion)의 "화자 구분"은 사실 **채널 분리(마이크 대 시스템 오디오) + 회의 앱 메타데이터**다. 그래서 같은 방에서 한 마이크를 공유하는 대면 회의에서는 구조적으로 실패한다. 대면 회의는 별도의 모바일 앱이나 전용 녹음기에서 **순수 음향 diarization**으로 처리하는 이원화가 업계 표준으로 보인다.
- 2026년 하반기에 Fathom iOS, Teams 모바일 Facilitator, Otter 다국어 확장, tl;dv Mobile 베타 등 대면 회의 기능 출시가 몰렸다. 이 카테고리는 아직 기능이 굳어지는 중이라는 신호다.

### Gaps
- Granola 모바일 diarization이 녹음 중에 스트리밍으로 도는지, 종료 후 재처리하는지 문서에 나오지 않는다.
- Fathom iOS, Read.ai iPhone, Krisp 모바일, Teams Facilitator의 대면 화자 분리 방식·라벨·정확도에 대한 공식 상세 문서를 찾지 못했다.
- Apple Notes와 통화 녹음 전사에 실제로 화자 라벨이 붙는지, Apple 공식 문서로 확인하지 못했다. iOS 27(2026년 가을)에서 바뀌었는지도 확인하지 못했다.
- Samsung Transcript Assist의 한국어 화자 분리 동작은 공식 문서로 확인하지 못했다. 한국 시장에 중요한 비교 대상이므로 추가 확인이 필요하다.

---

## Q2. 화자 수를 묻거나 받는가? 받는다면 녹음 전인가 후인가?

### Takeaway
조사한 **소비자 앱 중 화자 수를 묻거나 입력받는 제품은 하나도 확인되지 않았다.** 모두 자동 추정 후 익명 라벨을 붙이고, 사용자가 사후에 이름을 붙이거나 병합·분할한다. 화자 수 힌트(min/max/exact)는 상용 API 계층(AssemblyAI, Azure, AWS, Google, Speechmatics)에만 있고, 앱은 이를 UI로 노출하지 않는다. 대신 캘린더 참석자 목록을 이름 후보로 쓰는 경우는 있다.

### Cited Findings
- Plaud FAQ에서 "How many speakers can Plaud detect?"에 대한 답은 "Plaud can detect and label multiple speakers in a recording. For best results, ensure each speaker's voice is clearly distinguishable"뿐이고, 화자 수 설정은 없다. **[높음]** — [Plaud Support: Name Speakers (v3.30.x 이하, 2026-12-11 갱신)](https://support.plaud.ai/hc/en-us/articles/50635937755161-Name-Speakers-for-v3-30-x-or-earlier)
- Plaud v4는 캘린더 이벤트가 연결돼 있으면 참석자를 이름 후보로 보여주지만 "You choose which attendee is which speaker; Plaud doesn't automatically match attendees to speakers." 지원팀에 에스컬레이션할 때는 녹음 샘플과 함께 "speaker count"를 적으라고 한다. 즉 화자 수는 진단 정보로만 쓰인다. **[높음]** — [Plaud Support: Meeting info and Speaker Labels (v4, 2026-12-11)](https://support.plaud.ai/hc/en-us/articles/63429907932569-Meeting-info-and-Speaker-Labels); [Plaud Support: How do I get more reliable speaker labeling? (2026-12-12)](https://support.plaud.ai/hc/en-us/articles/53693906651289-How-do-I-get-more-reliable-speaker-labeling)
- Pixel Recorder는 화자를 자동 검출해 순서대로 라벨링한다. 최대 화자 수는 명시돼 있지 않다. **[높음]** — [Google Pixel Help](https://support.google.com/pixelphone/answer/16269004?hl=en)
- Pixel의 Turn-to-Diarize는 화자 수를 eigen-gap 기준으로 자동 추정한다(중간 길이 시퀀스). 먼저 turn detector가 화자 2명 이상을 찾았는지 확인하고, 짧은 녹음에는 AHC를 쓴다. **[높음]** — [Google Research blog: Who said what? (2022-12-14)](https://www.research.google/blog/who-said-what-recorders-on-device-solution-for-labeling-speakers/)
- tl;dv 테스트 글은 어떤 앱이 화자 수를 물었는지 언급하지 않는다. tl;dv는 캘린더 초대가 없으면 참가자 *이름*을 수동으로 추가하라고 하는데, 이는 화자 수 입력이 아니다. **[중간]** — [tl;dv 테스트](https://tldv.io/blog/ai-note-taker-in-person-meetings/)
- Otter는 화자 수 대신 캘린더 참석자, 화상회의 표시명, Otter 계정명을 통일하라고 권한다("Consistent naming across systems"). 이름 매칭 정확도를 위한 것이다. **[높음]** — [Otter Help: Best Practices to Maximize Speaker Identification (2026-12-11 갱신)](https://help.otter.ai/hc/en-us/articles/37817241040535-Best-Practices-to-Maximize-Speaker-Identification)
- Notion은 화자 전환을 오디오로 감지한 뒤 캘린더 같은 비오디오 맥락으로 라벨을 붙인다. 화자 수 입력은 언급되지 않는다. **[높음]** — [Notion Help](https://www.notion.com/help/ai-meeting-notes)
- AssemblyAI의 notetaker 구축 가이드는 Zoom/Meet/Teams에서 정확한 인원을 알 때만 `speakers_expected`를 쓰라고 하고, 보통은 `min_speakers_expected=2, max_speakers_expected=10`처럼 범위를 쓰라고 예시한다. 앱 개발사가 회의 메타데이터에서 화자 수 힌트를 자동으로 채우는 패턴이다. **[높음]** — [AssemblyAI Docs: Meeting notetaker best practices](https://www.assemblyai.com/docs/meeting-notetaker-best-practices.md)

### Inferences
- 대면 회의에는 참가자 메타데이터가 없으니 앱이 화자 수 힌트를 채울 출처는 캘린더 초대 인원(추정)이나 사용자 입력뿐이다. 그래도 앱들은 화자 수를 묻지 않고, 자동 추정과 사후 수정 UI에 투자하는 쪽을 택했다. (추정) 잘못된 힌트는 성능을 오히려 떨어뜨리고(Q8의 AssemblyAI 경고 참고), 입력 단계가 늘어나면 사용 마찰이 생긴다는 판단으로 보인다.
- 화자 수를 받는다면 녹음 *후*, diarization 재실행 시점에 "N명으로 다시 나누기"를 제공하는 편이 자연스럽다. 소비자 앱에서는 이런 기능을 찾지 못했다. 이 부분은 추정이고, 차별화 여지가 있어 보인다.

### Gaps
- Otter, Fireflies, Granola가 내부적으로 캘린더 초대 인원을 diarization 힌트로 넘기는지는 공개되지 않았다.
- 화자 수 지정 후 재처리(re-diarize with N) 기능을 제공하는 소비자 앱은 확인하지 못했다.

---

## Q3. 실시간 diarization인가, 녹음 후 처리인가? 라이브 라벨을 나중에 고치는가?

### Takeaway
제품마다 세 갈래로 나뉜다. 순수 후처리형은 Plaud, Word 녹음, Notion 모바일이다. 실시간 잠정 라벨을 내고 나중에 고치는 2단계형은 Pixel Recorder와 Otter다. 실시간 스트리밍만 하는 쪽은 Granola 데스크톱과 Notion 데스크톱(채널 기반)이다. 실시간 diarization 엔진(Pixel, AssemblyAI streaming, Azure)은 모두 초기 라벨이 불안정하고 신뢰도 낮은 과거 라벨을 소급 수정할 수 있다고 문서화했다.

### Cited Findings
- **Plaud**: "No, Plaud does not support real-time transcription." 녹음이 끝난 뒤 전체 맥락으로 "speaker-labelled transcripts"를 만든다. 라벨은 "Labels apply at transcription time only"이며, 기존 전사에 라벨을 붙이려면 재전사해야 한다. **[높음]** — [Plaud Support: Does Plaud support real-time transcription? (2026-11-06)](https://support.plaud.ai/hc/en-us/articles/54643893661977-Does-Plaud-support-real-time-transcription); [Plaud: Auto speaker labeling v4](https://support.plaud.ai/hc/en-us/articles/63429907861657-Auto-speaker-labeling)
- **Pixel Recorder**: Turn-to-Diarize는 "diarizing hours of audio in a real-time streaming fashion"을 목표로 하고, 모델이 "may occasionally make corrections to previously predicted low-confidence speaker labels", UI도 그에 맞춰 갱신된다. 모바일 자원 제약 아래 AHC centroid 동적 캐시로 시간·공간 복잡도 상한을 일정하게 유지한다. 최장 18시간 녹음을 지원하며 주로 Tensor CPU에서 돈다. **[높음]** — [Google Research blog (2022-12-14)](https://www.research.google/blog/who-said-what-recorders-on-device-solution-for-labeling-speakers/)
- **Otter**: Notetaker 회의에서는 플랫폼 참가자명으로 실시간 라벨링을 시도하고, 음성 매칭을 끈 경우 "some speakers may temporarily appear as unknown until the meeting ends and final transcript processing is completed"이다. 기본 설정에서는 "Automatically re-label speakers using stored voice data after a meeting ends"가 이뤄진다. 끄기 설정의 '하지 않는 것' 목록에 이 항목이 있으므로 기본값에서는 동작한다. **[높음]** — [Otter Help: Disable Speaker Learning](https://help.otter.ai/hc/en-us/articles/40643231903639-Disable-Speaker-Learning)
- **Otter Rematch**: 나중에 새 회의에서 화자를 태그하면, 과거 회의의 "Speaker #"에 그 음성 데이터를 소급 매칭할 수 있다(3점 메뉴 > Rematch). Unknown 화자에는 적용되지 않는다. **[높음]** — [Otter Help: Rematch a speaker (2024-02-27 작성, 2026-08-26 갱신)](https://help.otter.ai/hc/en-us/articles/21665876084119-Rematch-a-speaker)
- **Granola 데스크톱**: "Audio passes directly from your microphone and system audio to our transcription provider in real time." 오디오를 저장하지 않으므로 사후 재처리도 불가능하다. 사전 녹음 파일 업로드도 지원하지 않는다. **[높음]** — [Granola Docs (llms-full.txt)](https://docs.granola.ai/llms-full.txt)
- **Granola 모바일**: "Granola temporarily caches audio during the meeting - when transcription is completed, cached audio is deleted." 녹음 종료 후 enhanced notes를 생성하고 준비되면 알림을 보낸다. **[높음]** — [Granola Docs: mobile transcription](https://docs.granola.ai/help-center/ios/transcription)
- **Notion**: 데스크톱·브라우저는 "audio file is sent directly to our sub-processors for real-time transcription"이고, 모바일은 "uploaded to Notion's servers and sent to our sub-processors"하는 업로드 후처리 방식이다. **[높음]** — [Notion Help: Notetaker security & privacy](https://www.notion.com/help/notion-notetaker-security-and-privacy)
- **Microsoft Word Transcribe**: "Word transcribes in the background as you record; you won't see text on the page"이고, 전사는 "Save and transcribe now" 후에 보인다. 사용자 관점에서는 후처리형이다. 업로드 파일은 오디오 길이 정도의 시간이 걸린다. **[높음]** — [Microsoft Support: Transcribe your recordings](https://support.microsoft.com/en-us/office/transcribe-your-recordings-7fc2efec-245e-45f0-b053-2a97531ecf57)
- **Teams Rooms**: 방 안 화자 귀속이 회의 중 라이브 전사에 나타나고, 회의 후 전사에도 반영된다. 음성 등록이 전제다(excluded). **[높음]** — [Microsoft Support: Teams Rooms](https://support.microsoft.com/en-us/teams/calls-devices/use-microsoft-teams-intelligent-speakers-to-identify-in-room-participants-in-a-meeting-transcription)

### Inferences
- 대면 전용 하드웨어인 Plaud는 실시간을 포기하고 후처리 품질을 택했다고 명시한다. Pixel은 온디바이스 실시간에 소급 수정을 더하는 절충형이다. 실시간 표시가 필요하면 "잠정 라벨 → 종료 후 전체 재클러스터링으로 확정"하는 2단계가 업계의 사실상 표준이다. 다른 근거로 AssemblyAI도 스트리밍 라벨은 실시간 경험용, 사후 분석용으로는 SpeakerRevision을 따로 두고 있다(Q8).
- 라이브 라벨이 바뀌면 사용자가 혼란스러울 수 있다. Pixel은 "신뢰도 낮은 라벨만" 고치고, AssemblyAI는 1초 미만 발화를 "PENDING"으로 보류한다. 둘 다 이 혼란을 줄이려는 설계다.

### Gaps
- Fireflies 모바일, tl;dv Mobile, Fathom iOS, Read.ai가 실시간으로 화자를 표시하는지, 녹음 후에만 표시하는지 공식 확인을 못 했다.
- Otter 대면(수동) 녹음에서 화자 버블이 녹음 중에 바로 나뉘는지, 종료 후에 나뉘는지 문서에 명시되지 않았다.

---

## Q4. 수정 UI: 이름 변경, 병합, 분할, 문장·세그먼트 단위 재할당

### Takeaway
모든 제품의 공통 분모는 "라벨 클릭 → 이름 입력 → 이 문단만 적용 / 같은 라벨 전체 적용"이다. 문단 분할은 Fireflies와 Pixel만 확인됐다. 화자 병합은 Otter(계정 전체·회의 간)와 Plaud v4(녹음 내)가 지원한다. Plaud v4의 "화자별 발화 시간과 재생 가능한 스니펫을 보면서 이름 붙이기" 팝업과, 캘린더 참석자를 이름 후보로 보여주는 방식은 대면 회의 UX에 특히 참고할 만하다.

### Cited Findings
- **Otter Speaker Management**(2026년 점진 롤아웃): 화자 버블 클릭 후 기존 프로필이나 새 화자로 태그한다. **Merge**는 중복 화자를 합치고 "Merged speakers will update and reflect across all of your conversations"이며, **Unmerge**로 되돌릴 수 있다. **Rename**은 계정의 모든 대화에 적용된다. **Hide**는 영구적이다. 같은 사람이 "Zoom vs. in-person"에서 다르게 들려 중복 태그가 생길 수 있다는 점을 병합이 필요한 이유로 명시한다. 태그 후에는 요약 Update나 Regenerate가 필요하다. **[높음]** — [Otter Help: Speaker Management (2026-05-19 작성, 2026-12-08 갱신)](https://help.otter.ai/hc/en-us/articles/40586357592471-Speaker-Management)
- **Otter**: 버블 하나에만 라벨을 붙이거나 "all bubbles with the same speaker grouping in that transcript"에 일괄 적용할 수 있다. Best practice 문서는 "ensure each paragraph contains audio from only one speaker. Mixing multiple speakers in a single paragraph can reduce future speaker identification accuracy"라고 한다. 수정이 음성 학습 데이터로 쓰인다는 뜻이다. **[높음]** — [Otter Help: Disable Speaker Learning](https://help.otter.ai/hc/en-us/articles/40643231903639-Disable-Speaker-Learning); [Otter Help: Best Practices](https://help.otter.ai/hc/en-us/articles/37817241040535-Best-Practices-to-Maximize-Speaker-Identification)
- **Fireflies**: 라벨 클릭 후 "Apply to current speaker (only that instance)" 또는 "Apply to all 'Speaker X'"를 고른다. **문단 분할**은 연필 아이콘(편집 모드) → 새 화자 문장이 시작되는 위치에서 Enter → 새 줄 옆 화자명 클릭 → 드롭다운에서 이름 지정 → Save 순서다. 미팅 소유자만 편집할 수 있고, 편집 후 Regenerate notes를 권한다. **[중간: 공식, 상대 날짜만]** — [Fireflies Guide: edit speaker labels](https://guide.fireflies.ai/hc/en-us/articles/360020248198-How-to-Change-the-Names-of-Speakers); [Fireflies Guide: uploaded files](https://guide.fireflies.ai/articles/1234873612-how-to-edit-speaker-labels-in-uploaded-files)
- **Plaud v4**: 헤더의 Speakers 칩을 누르면 **Name speakers 팝업**이 열린다. 팝업에 "lists every speaker with their total speaking time and playable transcript snippets"가 표시되고, 스니펫을 재생해 누가 누구인지 확인한다. 캘린더가 연결돼 있으면 참석자 목록에서 고를 수 있다. "Renaming or merging a speaker updates the name in the summary as well." 이름은 해당 녹음에만 적용된다. **[높음]** — [Plaud Support: Meeting info and Speaker Labels (v4, 2026-12-11)](https://support.plaud.ai/hc/en-us/articles/63429907932569-Meeting-info-and-Speaker-Labels)
- **Plaud v3.30.x 이하**: 이 문단에만 적용하거나 같은 라벨 전체에 적용할 수 있다. 잘못 붙은 문단은 해당 라벨을 다시 눌러 고친다. 이름을 기본 라벨(Speaker 1)로 되돌릴 수는 없고, 재전사하면 모든 이름이 초기화된다. 특정 화자나 문단의 라벨만 제거할 수도 없다. **[높음]** — [Plaud Support: Name Speakers (v3)](https://support.plaud.ai/hc/en-us/articles/50635937755161-Name-Speakers-for-v3-30-x-or-earlier)
- **Pixel Recorder**: Transcript 보기에서 메뉴 > "Edit speaker labels"로 들어가 라벨 옆 드롭다운에서 **Rename / Create a new speaker / 다른 기존 라벨 선택**을 고르고 "Save copy"를 누른다. 변경은 "only to the selected paragraph"에만 적용되고 다른 문단의 같은 라벨은 바뀌지 않는다. Edit > **"Split from here"**로 한 문단을 둘로 나눈 뒤 라벨을 다르게 붙일 수 있다. **[높음]** — [Google Pixel Help](https://support.google.com/pixelphone/answer/16269004?hl=en)
- **Microsoft Word/OneNote**: 구간에 마우스를 올리고 "Edit transcript section"을 누른 뒤 "Change all Speaker [x]"를 체크하고 Confirm한다. 같은 창에서 구간의 텍스트와 라벨을 고칠 수 있다. **[높음]** — [Microsoft Support: Transcribe your recordings](https://support.microsoft.com/en-us/office/transcribe-your-recordings-7fc2efec-245e-45f0-b053-2a97531ecf57)
- **Teams Rooms**: 참가자 목록에서 "Misrecognized"를 표시하면 회의 동안 해당 참가자를 게스트로 바꾼다. 사용자는 자기 자신만 식별할 수 있다. **[높음]** — [Microsoft Support: Teams Rooms](https://support.microsoft.com/en-us/teams/calls-devices/use-microsoft-teams-intelligent-speakers-to-identify-in-room-participants-in-a-meeting-transcription)
- **Granola**: 화자 이름을 노트에서 직접 고치거나 "ask Granola Chat to update it"한다. 전사 라벨 편집 UI는 문서에 없다. tl;dv 테스터도 iPhone 앱에서 이름 변경 방법을 찾지 못했다. 데스크톱 Transcript 탭에서는 구간 일시정지, 검색, 복사, 삭제만 할 수 있다. **[높음 / 테스터 관찰은 중간]** — [Granola Docs: Speaker tags](https://docs.granola.ai/help-center/taking-notes/speaker-attribution); [tl;dv 테스트](https://tldv.io/blog/ai-note-taker-in-person-meetings/)
- **Notion**: 도움말에는 화자 라벨 수정 방법이 나와 있지 않다. **[높음: 부재 확인]** — [Notion Help](https://www.notion.com/help/ai-meeting-notes)
- **Krisp**: 변경 로그에 "Krisp 2.19.6 - Set the Speaker name in the Transcript" 항목이 있다(본문 미확인). **[낮음]** — [Krisp changelog](https://krisp.launchnotes.io/announcements/ann_5LvNfFwLi9pGy)
- **Jamie**: 회의 상단에 "Name speakers" 버튼이 있다. **[중간]** — [tl;dv 테스트](https://tldv.io/blog/ai-note-taker-in-person-meetings/)

### Inferences
- 기능 성숙도는 대략 Otter > Fireflies ≈ Plaud v4 > Pixel ≈ Word > Granola ≈ Notion 순으로 보인다(추정). 문장·세그먼트 단위 재할당은 대부분 "문단 분할 후 문단 라벨 변경"으로 구현된다. 단어 단위 경계 드래그 같은 정밀 편집은 어느 제품에서도 확인되지 않았다.
- 두 가지 결함 패턴이 보인다. Pixel은 이름 변경이 문단 단위에만 적용돼 일괄 적용이 없다. Plaud v3은 이름을 기본 라벨로 되돌릴 수 없고 재전사하면 초기화된다. 수정 UI를 설계할 때 "이 문단만 / 이 화자 전체" 선택과 되돌리기(unmerge, undo)를 같이 넣어야 한다는 반면교사다.
- 수정 후 요약 재생성(Otter Update, Fireflies Regenerate, Plaud v3의 재요약 vs v4의 자동 반영)이 공통 과제다. Plaud v4는 이름 변경과 병합이 요약에 자동 반영되도록 개선했다.

### Gaps
- Fireflies와 Otter에 녹음 내에서 두 익명 화자를 병합하는 동작이 별도로 있는지 확인하지 못했다. Otter의 merge는 계정 단위 화자 프로필 병합이다.
- Fathom, Read.ai, tl;dv, Krisp의 수정 UI 공식 문서는 찾지 못했다.

---

## Q5. 공개된 기반 기술 / 벤더

### Takeaway
공식적으로 공개된 경우는 다음과 같다. Otter는 자체 ASR과 화자 식별을 쓴다. Granola는 Deepgram과 AssemblyAI를 쓰고, iOS 초기 베타는 AssemblyAI였다. Notion의 전사 서브프로세서는 AssemblyAI다. Plaud는 OpenAI, Google, Microsoft를 전사·요약에 쓴다. Pixel은 온디바이스 Turn-to-Diarize(Transformer Transducer + d-vector + 다단계 클러스터링)다. Fireflies, tl;dv, Fathom, Read.ai, Krisp의 전사·diarization 벤더는 이번 조사에서 확인하지 못했다.

### Cited Findings
- **Otter**: "Otter's proprietary ASR and speaker identification, built in-house", "Otter's speech models are trained, tuned, and run by Otter on its own infrastructure." CEO는 "We built our speech recognition in-house from the beginning"이라고 했다. **[높음]** — [Otter blog: 27 new languages (2026-11-10)](https://otter.ai/blog/otter-ai-announces-its-biggest-multilingual-leap-yet-27-new-languages-and-multilingual-capabilities)
- **Granola**: 방화벽 허용 목록 문서에 전사 도메인으로 `api.deepgram.com`("Primary Deepgram transcription endpoint")과 전용 Deepgram 엔드포인트, `streaming.us.assemblyai.com`, `streaming.assemblyai.com`, `streaming.eu.assemblyai.com`이 있다. 음성 타이핑에는 `dictation.assemblyai.com`을 쓴다. **[높음]** — [Granola Docs (llms-full.txt, 네트워크 도메인 목록)](https://docs.granola.ai/llms-full.txt)
- **Granola**: 보안 사고 사후 분석에 따르면 "AssemblyAI was exclusively used by our iOS beta builds and our production macOS application uses a different transcription service"이고, 2024-11-27부터 iOS 베타가 AssemblyAI로 전사했다. 2025년 시점 정보이며, 현재 도메인 목록에는 두 벤더가 모두 있다. **[높음, 시점 주의]** — [Granola: Post-Mortem AssemblyAI API Key Exposure](https://docs.granola.ai/help-center/policies/security-reports/post-mortem-assembly-ai-api-key-exposure)
- **Granola**는 "a combination of models across transcription and summarization"을 쓰고 계속 교체·평가한다고 밝혔다. **[높음]** — [Granola Docs](https://docs.granola.ai/llms-full.txt)
- **Notion**: Notetaker는 "(OpenAI, Anthropic, Baseten Labs, X.AI, and AssemblyAI)"로 녹음, 전사, 인사이트 생성을 한다. 서브프로세서 목록에는 AssemblyAI가 "transcription services"로 올라 있다. 그 밖의 LLM 업체는 요약용으로 추정된다. **[높음 / 역할 매핑 일부 추정]** — [Notion Help: Notetaker security & privacy](https://www.notion.com/help/notion-notetaker-security-and-privacy); [Notion's List of Subprocessors](https://notion.notion.site/Notion-s-List-of-Subprocessors-268fa5bcfa0f46b6bc29436b21676734)
- **Plaud**: AI 제공자 표에 "OpenAI LLC | Transcription & Summarization", "Google LLC | Transcription & summarization", "Microsoft Corporation | Transcription & summarization"이 있다. 모두 무보관·무학습 계약이다. 이 문서는 "Applies to: v3.30.x or earlier"로 표시돼 있어 v4 앱의 벤더는 다를 수 있다. **[높음, 버전 주의]** — [Plaud Support: How your data is used in AI processing (2026-12-08 갱신)](https://support.plaud.ai/hc/en-us/articles/57744162858009-How-your-data-is-used-in-AI-processing)
- **Plaud**: diarization은 "speaker separation is based on voice characteristics rather than spoken content"이므로 언어와 무관하다고 주장한다. **[높음: 공식 주장]** — [Plaud Support: Auto speaker labeling (v3)](https://support.plaud.ai/hc/en-us/articles/54027338385177-Auto-speaker-labeling-for-v3-30-x-or-earlier)
- GeekNews의 NotePin 소개글(2025-02)은 Whisper 기반이라고 설명했지만, 댓글에서 광고성 글이라는 지적이 나왔다. **[낮음]** — [GeekNews (2025-02-28)](https://news.hada.io/topic?id=19495)
- **Google Pixel Recorder**: Turn-to-Diarize는 (1) Transformer Transducer가 텍스트와 함께 화자 전환 토큰 `<st>`를 출력하고, (2) **화자 턴 단위** d-vector를 추출하며(고정 길이 세그먼트가 아님), (3) 길이에 따라 다단계 클러스터링을 한다. 짧으면 AHC, 중간이면 spectral과 eigen-gap 화자 수 추정, 길면 AHC 사전 클러스터링 후 본 클러스터링이다. 모두 온디바이스이고 임베딩은 라벨링이 끝나면 삭제된다. **[높음]** — [Google Research blog (2022-12-14)](https://www.research.google/blog/who-said-what-recorders-on-device-solution-for-labeling-speakers/)
- **Microsoft**: Word Transcribe와 Teams의 엔진명은 이번에 읽은 페이지에 명시돼 있지 않다. Azure AI Speech의 conversation transcription 계열로 추정된다. **(추정)** — [Microsoft Support: Transcribe your recordings](https://support.microsoft.com/en-us/office/transcribe-your-recordings-7fc2efec-245e-45f0-b053-2a97531ecf57)
- **Fireflies**: DPA는 서브프로세서 목록 위치를 trust.fireflies.ai/subprocessors로 지정할 뿐이고 목록 본문은 확인하지 못했다. 검색 결과에서 "Fireflies = Deepgram"처럼 보였던 페이지는 다른 회사(convertaudiototext)의 서브프로세서 목록이었다. **[낮음: 미확인]** — [Fireflies DPA](https://fireflies.ai/data-processing-agreement)
- **Fathom**: TechCrunch는 bot-less 모드가 "AI improvements in the last six months across various models" 덕분이라고만 쓰고 벤더명은 없다. **[높음: 부재 확인]** — [TechCrunch (2026-04-15)](https://techcrunch.com/2026/04/15/fathom-adds-a-bot-less-meeting-mode-in-a-bid-to-take-on-granola/)

### Inferences
- 대면 diarization을 자체 개발했다고 확인된 곳은 Otter와 Google(Pixel)뿐이다. Granola와 Notion은 상용 API(Deepgram, AssemblyAI)의 diarization 출력을 거의 그대로 쓰는 것으로 보인다. Granola 모바일의 Speaker A/B 라벨 형식은 AssemblyAI 출력 형식(A, B)과 일치하는데, 이는 정황상 추정이다.
- 상용 API 위에 만든 앱들은 diarization 품질을 직접 통제하기 어렵다. 그래서 Granola처럼 "LLM 요약이 맥락으로 보완한다"는 메시지를 내세운다. 외부 API를 쓸 수 없는 온프레미스 시스템이라면 Pixel식 온디바이스 파이프라인(턴 검출 → 턴 단위 임베딩 → 길이별 클러스터링)이 공개된 설계 중 가장 참고 가치가 높다.

### Gaps
- trust.granola.ai/subprocessors, trust.fireflies.ai/subprocessors는 JS 렌더링 페이지라 본문을 확인하지 못했다.
- tl;dv, Read.ai, Fathom, Krisp의 전사·diarization 벤더는 공개 자료에서 찾지 못했다.
- Plaud v4 앱의 현재 전사 벤더와 diarization 엔진은 불명이다.

---

## Q6. 회의 간 음성 학습 (사전 음성 등록은 제외, 사용자 라벨 기반 학습은 회색지대)

### Takeaway
- 사전 음성 등록(**excluded: voice enrollment**)이 있는 제품: Plaud(본인만 30초 이상 녹음), Teams Rooms(데스크톱 Teams에서 프로필 생성), Speechmatics·Azure의 speaker identification API.
- **사용자가 과거 회의에서 붙인 라벨을 음성 프로필로 학습하는 것(회색지대)**은 Otter가 유일하게 명확히 확인된다. 처음 태그할 때 "speaker enrollment"가 생기고, 이후 회의에서 자동으로 라벨링하며, 과거 회의에도 Rematch로 소급 적용한다.
- Plaud, Notion, Pixel, Fireflies(문서상)는 회의 간 학습을 하지 않는다. 이름은 해당 녹음에만 적용된다.

### Cited Findings
- **Otter [회색지대: 라벨 기반 학습]**: "If a speaker has been tagged previously, Otter uses their existing speaker profile to automatically identify and label them in future recordings… Once tagged, Otter creates a speaker profile." 업로드나 가져온 녹음에도 적용된다. **[높음]** — [Otter Help: Transcribe an existing conversation recording (2026-12-09)](https://help.otter.ai/hc/en-us/articles/360059448294-Transcribe-an-existing-conversation-recording)
- **Otter 용어 정의**: "Speaker Enrollment: Refers to the stored voice data used by Otter to help automatically identify and label speakers across conversations." 워크스페이스 단위로 끌 수 있다(계정 매니저에게 요청). 끄면 수동 라벨은 "stored as a text tag only — it will not be used to identify that person in other meetings"이 된다. 기본값에서는 수동 태그가 음성 학습 데이터가 된다는 뜻이다. **[높음]** — [Otter Help: Disable Speaker Learning (2026-10-07)](https://help.otter.ai/hc/en-us/articles/40643231903639-Disable-Speaker-Learning)
- **Otter [회색지대에 가까운 사전 등록]**: Best practice "Pro Tip"은 자주 대화하는 사람이 나온 과거 녹음 파일을 Import해 화자를 라벨링해 두라고 권한다("helps improve speaker tagging and increases speaker identification accuracy over time"). 표의 첫 항목이 "Speaker enrollment — Builds a voice profile for accuracy"다. **[높음]** — [Otter Help: Best Practices (2026-12-11)](https://help.otter.ai/hc/en-us/articles/37817241040535-Best-Practices-to-Maximize-Speaker-Identification)
- **Otter**: 계정을 만들면 "primary speaker profile is automatically created"된다. 본인 음성을 어떻게 수집하는지는 문서에 나오지 않는다. **[높음 / 수집 방식 미상]** — [Otter Help: Speaker Management](https://help.otter.ai/hc/en-us/articles/40586357592471-Speaker-Management)
- **Otter 개인정보**: 경쟁사 글에 따르면 Otter 개인정보처리방침(2026-06-16 시행)은 이 데이터를 "Speaker Identification and Biometric Information"으로 분류한다. **[낮음: 경쟁사 전언]** — [Wispr: hybrid meetings](https://wisprflow.ai/notetaker/best-ai-meeting-assistant-hybrid-meetings)
- **Plaud [excluded: voice enrollment]**: "Label my voice"를 켜면 동의 체크 후 본인 음성을 30초 이상 녹음한다. "Plaud automatically recognizes only your own voice." 다른 화자는 "Recognize other speakers automatically"를 할 수 없고 이름은 해당 녹음에만 적용된다. 음성 프로필은 삭제할 수 있다. **[높음]** — [Plaud Support: Auto speaker labeling (v4, 2026-12-11)](https://support.plaud.ai/hc/en-us/articles/63429907861657-Auto-speaker-labeling)
- **Notion**: "Speaker labeling happens within a single meeting only." 회의 간 학습은 없다. **[높음]** — [Notion Help](https://www.notion.com/help/ai-meeting-notes)
- **Pixel**: 음성 모델은 "stored temporarily on your device and deleted within a few minutes after labeling is complete"이고 "may be considered biometric data in some countries"라고 적혀 있다. 녹음 간 학습은 없다. **[높음]** — [Google Pixel Help](https://support.google.com/pixelphone/answer/16269004?hl=en)
- **Teams Rooms [excluded: voice enrollment]**: 방 안 참가자 식별에는 사전 음성 프로필이 필요하다. 음성 등록한 초대자가 50명을 넘으면 음성 식별이 동작하지 않는다. **[높음]** — [Microsoft Support: Teams Rooms](https://support.microsoft.com/en-us/teams/calls-devices/use-microsoft-teams-intelligent-speakers-to-identify-in-room-participants-in-a-meeting-transcription)
- **Fireflies**: 화자 편집 문서에 회의 간 음성 학습 언급이 없다. **[중간: 부재 확인]** — [Fireflies Guide](https://guide.fireflies.ai/hc/en-us/articles/360020248198-How-to-Change-the-Names-of-Speakers)
- **AssemblyAI Speaker Identification**(API, 참고용): 음성이 아니라 **대화 내용**으로 화자 이름·역할을 추론한다("no voice enrollment needed… uses conversation content to infer who's speaking"). 이름 목록이나 역할(Interviewer 등)을 입력으로 받는다. 한국어(`ko`)를 지원한다. 음성 생체정보를 저장하지 않는 대안이다. **[높음]** — [AssemblyAI Docs: Speaker Identification](https://www.assemblyai.com/docs/speech-understanding/speaker-identification.md)
- **Granola**: 음성 학습 없이 LLM이 맥락으로 화자를 추론하고 사용자가 Chat으로 고친다. **[높음]** — [Granola Docs: Speaker tags](https://docs.granola.ai/help-center/taking-notes/speaker-attribution)

### Inferences
- 회색지대 정리: Otter 방식은 사용자가 명시적으로 음성을 등록하지 않아도, 태그 행위 자체가 생체 음성 프로필 생성으로 이어진다. 그래서 Otter는 기업 고객용으로 끄기 옵션을 따로 두었다. 이 방식을 참고한다면 (a) 명시적 동의, (b) 끄기 옵션, (c) "텍스트 태그만" 모드를 함께 설계해야 한다(추정).
- 음성 프로필 없이 이름을 붙이는 대안은 두 가지다. 하나는 LLM 맥락 추론(Granola, AssemblyAI Speaker Identification)이고, 다른 하나는 캘린더 참석자를 후보로 제시하고 사용자가 직접 고르는 방식(Plaud v4)이다. 둘 다 음성 등록이나 학습을 피한다.

### Gaps
- Otter primary speaker profile의 음성 수집 경로(첫 회의 자동 추정인지 등)는 불명이다.
- Fathom, Read.ai, Krisp, tl;dv의 회의 간 음성 학습 여부는 확인하지 못했다.

---

## Q7. 사용자 보고 실패 모드와 한국어 품질

### Takeaway
공식 문서가 스스로 인정하는 실패 조건은 겹침 발화, 비슷한 목소리, 짧은 발화, 원거리·큰 방, 소음, 마이크 공유로 제조사를 가리지 않고 거의 같다. 독립적인 실사용 평가는 드물고, 비교 테스트는 대부분 경쟁사 블로그다. **글로벌 앱의 한국어 화자 분리 품질에 대한 사용자 후기는 이번 조사에서 찾지 못했다.** 한국어 지원 현황은 다음과 같다. Otter는 2026-11-10에 한국어를 추가해 이력이 짧다. Granola는 데스크톱·모바일 모두 한국어를 지원한다. Notion은 화자 라벨 지원 언어에 한국어가 들어 있다. Pixel 화자 라벨은 미국 영어 전용이다. Word Transcribe는 한국어 전사를 지원하지만 화자 분리 품질은 미상이다.

### Cited Findings
- **Plaud 공식 실패 조건**: "Speakers may be split or mixed up when: Several people speak at the same time / Two speakers have similar voices / A speaker only talks briefly / The audio is unclear, or a speaker is far from the device." **[높음]** — [Plaud Support: Auto speaker labeling (v4)](https://support.plaud.ai/hc/en-us/articles/63429907861657-Auto-speaker-labeling)
- **Plaud NotePin S**: "Accuracy may decrease with cross-talk, loud environments, large rooms, or when speakers are far from the device." 권장 사항은 그룹 가까이 두기, 천으로 가리지 않기, 소그룹은 위치 고정하기다. 검증 방법으로는 "check whether speech is consistently separated… rather than being merged or frequently switching"을 든다. 병합과 잦은 전환이 대표적인 오류 형태라는 뜻이다. **[높음]** — [Plaud: NotePin S](https://support.plaud.ai/hc/en-us/articles/53770966441497-Can-Plaud-NotePin-S-separate-different-speakers); [Plaud: reliable speaker labeling](https://support.plaud.ai/hc/en-us/articles/53693906651289-How-do-I-get-more-reliable-speaker-labeling)
- **Otter 공식**: "if multiple people speak into the same mic, Otter can struggle to separate speakers when voice quality is poor in a large room." 여러 명이 녹음될 때는 무지향성 마이크를 권하고, 노이즈 캔슬링 마이크는 목소리를 왜곡할 수 있다고 경고한다. **[높음]** — [Otter Help: Best Practices](https://help.otter.ai/hc/en-us/articles/37817241040535-Best-Practices-to-Maximize-Speaker-Identification)
- **Otter**: 같은 사람이 Zoom과 대면 회의에서 다르게 들려 중복 화자 프로필이 생긴다. 채널과 원거리 조건의 불일치가 화자 매칭 실패로 이어지는 사례다. **[높음]** — [Otter Help: Speaker Management](https://help.otter.ai/hc/en-us/articles/40586357592471-Speaker-Management)
- **Otter 사용자 평판**: Circleback 비교 글에 따르면 Reddit 사용자들이 Otter를 "absolutely horrible at capturing multi-speaker transcripts"라고 평했다. **[낮음: 경쟁사의 재인용]** — [Circleback: Fireflies vs Otter](https://circleback.ai/compare/fireflies-ai-vs-otter-ai)
- **Granola 공식**: 공용 장비 한 대로 여러 명이 말하면 구분이 불가능하고, 겹치는 발화는 잘못 귀속될 수 있다. **[높음]** — [Granola Docs: Speaker tags](https://docs.granola.ai/help-center/taking-notes/speaker-attribution)
- **Granola 모바일**: Bluetooth 기기가 연결돼 있으면 그쪽 마이크로 녹음돼 대화를 거의 못 잡을 수 있다. 여러 언어나 지원하지 않는 억양에서는 정확도가 떨어진다. Android는 약 5분 미만 녹음에서 노트가 생성되지 않을 수 있고, 약 10시간 이상은 처리에 실패할 수 있다. **[높음]** — [Granola Docs: mobile transcription](https://docs.granola.ai/help-center/ios/transcription)
- **Notion 공식**: 마이크 공유, 그룹 회의, 브라우저·모바일에서 라벨 신뢰도가 떨어진다. **[높음]** — [Notion Help](https://www.notion.com/help/ai-meeting-notes)
- **Fireflies 공식**: "overlapping or unclear audio can cause misassignment", "speakers often aren't auto-detected on mobile recordings". **[중간]** — [Fireflies Guide](https://guide.fireflies.ai/hc/en-us/articles/360020248198-How-to-Change-the-Names-of-Speakers)
- **Pixel**: 기기가 과열되면("Device is too hot") 화자 라벨이 동작하지 않는다(검색 스니펫). **[중간]** — [Google Pixel Help](https://support.google.com/pixelphone/answer/16269004?hl=en)
- **MS Word**: 헤드셋 마이크가 기본으로 잡혀 있으면 대면 회의 녹음 품질이 나쁘다. **[높음]** — [Microsoft Support](https://support.microsoft.com/en-us/office/transcribe-your-recordings-7fc2efec-245e-45f0-b053-2a97531ecf57)
- **tl;dv 비교 테스트**(2026-11-21, 2인, 카페, tl;dv 소속 작성자): 화자 분리 점수는 tl;dv Mobile, Jamie, Fireflies, Granola가 3/3, Otter가 1/3이었다. 2인 조건이라 다인원 상황에 일반화하기 어렵다. **[중간]** — [tl;dv 테스트](https://tldv.io/blog/ai-note-taker-in-person-meetings/)
- **한국어 지원 현황**
  - Otter: 2026-11-10에 한국어를 포함한 13개 언어를 즉시 제공하기 시작했다. "summaries, action items, speaker identification… work across supported languages". 언어 간 자동 전환은 아직 제공되지 않는다. **[높음]** — [Otter blog (2026-11-10)](https://otter.ai/blog/otter-ai-announces-its-biggest-multilingual-leap-yet-27-new-languages-and-multilingual-capabilities)
  - Granola: 데스크톱 31개, 모바일 17개 언어를 지원하며 표에서 Korean이 양쪽 모두 ✅다. 모바일은 녹음당 단일 언어만 처리한다. **[높음]** — [Granola Docs: Multi-language support](https://docs.granola.ai/llms-full.txt)
  - Notion: 화자 라벨을 지원하는 23개 언어 목록에 Korean이 있다. **[높음]** — [Notion Help](https://www.notion.com/help/ai-meeting-notes)
  - Pixel: 화자 라벨은 미국 영어 전용이다. **[높음]** — [Google Pixel Help](https://support.google.com/pixelphone/answer/16269004?hl=en)
  - MS Word Transcribe: "Korean (Korea)"를 포함한 80개 이상 로캘을 지원한다(전사 기준). **[높음]** — [Microsoft Support](https://support.microsoft.com/en-us/office/transcribe-your-recordings-7fc2efec-245e-45f0-b053-2a97531ecf57)
  - Plaud: 112개 이상 언어를 지원하고, 화자 분리는 언어와 무관하다고 주장한다. v4 앱은 녹음당 단일 언어만 처리해 혼합 언어는 지원하지 않는다. **[높음]** — [Plaud Support: Transcription (v4, 2026-12-11)](https://support.plaud.ai/hc/en-us/articles/63429935417241-Transcription)
- **한국어 후기**: 서울신문의 플라우드 노트 프로 사용기(2026-11)는 녹음·전사·요약의 편의성을 다뤘을 뿐 화자 분리 정확도는 언급하지 않았다. **[중간]** — [서울신문 (2026-11)](https://www.seoul.co.kr/news/newsView.php?id=20261102500271)

### Inferences
- 단일 기기 대면 회의의 실패 원인은 제품과 무관하게 음향 조건(원거리, 잔향, 겹침)과 화자 조건(유사 음색, 짧은 발화)에 집중된다. 제조사들은 이를 기술적으로 해결하기보다 사용 가이드(가까이 두기, 차례로 말하기)와 사후 수정 UI로 흡수하고 있다.
- 한국어 회의에는 "네", "예", "음" 같은 짧은 맞장구가 잦다. 그래서 짧은 발화 오분류가 영어보다 두드러질 수 있다(추정). AssemblyAI의 1초 미만 PENDING 처리나 Speechmatics의 `prefer_current_speaker` 같은 정책이 참고가 된다.

### Gaps
- Otter, Fireflies, Granola, Plaud의 한국어 대면 회의 화자 분리 품질에 대한 한국어 사용자 후기(블로그, 커뮤니티)는 이번 검색에서 찾지 못했다. 네이버 블로그·카페 검색은 이 도구로 커버되지 않는다.
- 다인원(4명 이상) 대면 회의를 대상으로 한 독립 비교 테스트는 찾지 못했다.

---

## Q8. (참고) 상용 음성 API의 diarization 동작: 화자 수 힌트, 실시간/배치, 한국어

> 대상 시스템은 외부 API로 오디오를 보낼 수 없다. 이 절은 설계 원리를 이해하기 위한 참고용이다.

### Takeaway
- 화자 수 힌트는 크게 세 부류다.
  - min/max(또는 exact)를 주는 쪽: AssemblyAI 배치, Azure 배치(minCount/maxCount), Google v2(min/max_speaker_count).
  - 상한만 주는 쪽: AWS(MaxSpeakerLabels ≤30), AssemblyAI 스트리밍(max_speakers 1~10), Speechmatics(max_speakers ≥2).
  - 힌트가 아예 없는 쪽: Deepgram, Rev.ai.
- 벤더들은 공통적으로 "잘못된 힌트는 오히려 해롭다", "상한은 약간 여유 있게"라고 경고한다.
- 실시간 diarization은 Deepgram(v1/latest), AssemblyAI(STT-3.7 realtime, 베타), Speechmatics, Azure(ConversationTranscriber), AWS가 지원한다. Google Chirp 3는 스트리밍 diarization을 지원하지 않는다.
- 한국어 diarization이 문서로 명확히 확인된 것은 Google chirp_3(ko-KR, us/eu 리전)뿐이다.

### Cited Findings
- **AssemblyAI (배치)**: `speaker_labels`, `speakers_expected`(정확한 수, "Only set… when you are certain"), `speaker_options.min_speakers_expected`(하한), `max_speakers_expected`(상한, 초과 화자는 기존 라벨로 병합). 잘못 준 정확 수는 "random splits of single-speaker segments" 같은 정확도 저하를 일으키고, 상한이 너무 높으면 과분할된다. "each speaker should have at least 30 seconds of continuous speech." "Yeah", "Right" 같은 짧은 구는 별도 클러스터가 되지 않을 수 있다. **[높음]** — [AssemblyAI Docs: Speaker diarization](https://www.assemblyai.com/docs/speech-to-text/speaker-diarization)
- **AssemblyAI (스트리밍)**: `speaker_labels: true`와 `max_speakers`(1~10, 힌트가 아니라 강제 상한). `assemblyai-stt-3-7-realtime`, `universal-3-6-pro` 등이 지원하며 "current beta"다. 한계는 다음과 같다. 약 1초 미만 턴은 `"PENDING"`으로 표시되고, 겹침 발화는 한 화자에 귀속되며, 세션 첫 1~2턴은 오배정될 수 있고, 소음·마이크 bleed에서 오배정이 늘어난다. "The server refines its speaker model periodically… labels on new turns can keep improving during a session." **[높음]** — [AssemblyAI Docs: Streaming diarization and multichannel](https://www.assemblyai.com/docs/streaming/diarization-and-multichannel.md)
- **AssemblyAI SpeakerRevision**: 라이브 라벨은 실시간 경험을 이끌고, 사후 분석에는 SpeakerRevision이 "corrected source of truth"를 제공한다(블로그 스니펫). **[중간]** — [AssemblyAI blog: Introducing SpeakerRevision](https://www.assemblyai.com/blog/introducing-speakerrevision)
- **AssemblyAI 한국어**: Speaker Identification(내용 기반 이름 추론, diarization이 선행돼야 함)의 지원 언어에 Korean(`ko`)이 있다. diarization 자체의 언어 목록은 이번에 확인하지 못했다. **[높음 / diarization 언어는 미확인]** — [AssemblyAI Docs: Speaker Identification](https://www.assemblyai.com/docs/speech-understanding/speaker-identification.md)
- **Deepgram**: `diarize_model`(v1 / v2 / latest)로 켠다. 예전 `diarize=true`는 v1으로 라우팅되고 deprecated다. **v2는 배치 전용**이라 스트리밍에서 쓰면 검증 오류가 나고, 스트리밍은 v1/latest만 된다. 배치는 `speaker`와 `speaker_confidence`를, 스트리밍은 `speaker`만 반환한다. Whisper 모델은 diarization을 지원하지 않는다. 화자 수 min/max 파라미터는 문서에 없다. **[높음]** — [Deepgram Docs: Diarization](https://developers.deepgram.com/docs/diarization)
- **Deepgram v2 배치 diarizer**는 2026-05-13 changelog에서 opt-in 롤아웃이 시작됐다. **[중간: 스니펫]** — [Deepgram changelog 2026-05-13](https://developers.deepgram.com/changelog/2026/5/13)
- **Deepgram 언어**: 블로그에서 "Our speaker diarization is language agnostic… Supports any language Deepgram transcribes"라고 주장한다. 커뮤니티 답변에는 일부 특화 모델(nova-phonecall, nova-medical)이 영어 외 언어에서 diarization 오류를 낸다는 내용이 있다(오래된 정보). **[중간]** — [Deepgram blog: Next-gen speaker diarization](https://deepgram.com/learn/nextgen-speaker-diarization-and-language-detection-models)
- **Speechmatics**: diarization은 Batch, Realtime, Agent STT 모두에서 쓸 수 있다. channel+speaker 결합 모드는 Realtime 전용이다. **[높음]** — [Speechmatics Docs: Diarization](https://docs.speechmatics.com/speech-to-text/features/diarization)
- **Speechmatics 파라미터**: `speaker_sensitivity`는 0~1, 기본 0.5이고 높을수록 화자가 더 많이 검출된다. `prefer_current_speaker`(기본 false)를 켜면 비슷한 목소리 사이의 짧은 턴을 놓칠 수 있다. Realtime의 `max_speakers`는 2 이상 정수이고 기본은 무제한이다. 라벨은 S1, S2…, 판별 불가는 `UU`다. 구두점이 켜져 있으면 문장 경계에서 라벨을 보정한다. diarization을 켜면 처리 시간이 10~50% 늘어난다. **[높음]** — [Speechmatics: Batch diarization](https://docs.speechmatics.com/speech-to-text/batch/batch-diarization); [Speechmatics: Realtime diarization](https://docs.speechmatics.com/speech-to-text/realtime/realtime-diarization)
- **Speechmatics speaker identification**은 등록 기반 기능이다(**excluded: voice enrollment**). 문서 URL만 확인했다. **[낮음: 본문 미확인]** — [Speechmatics: Speaker identification](https://docs.speechmatics.com/speech-to-text/features/speaker-identification)
- **Rev.ai**: 영어는 최대 8명, 비영어는 최대 6명이다. "There is currently no way to specify or limit the number of speakers." 화자별 채널이 있으면 `speaker_channels_count`를 쓸 수 있다(비동기). speaker identification은 지원하지 않는다. 스트리밍 diarization은 FAQ에 없다. 2020년 Rev 블로그는 스트림 종료 후 오프라인 diarization을 언급했다. **[높음 / 스트리밍은 낮음]** — [Rev AI FAQ](https://docs.rev.ai/faq); [Rev blog: Interspeech 2020 Q&A](https://www.rev.com/blog/?p=17890)
- **Google Cloud STT v2 Chirp 3**: diarization은 `Recognize`와 `BatchRecognize`에서만 되고 "but not in `StreamingRecognize`"이다. 빈 diarization config로 켜며, `global` 엔드포인트에서는 쓸 수 없다. **[높음]** — [Google Cloud: Chirp 3 model](https://docs.cloud.google.com/speech-to-text/v2/docs/chirp_3-model)
- **Google 한국어**: 지원 언어표에서 ko-KR의 "Speaker diarization"은 **chirp_3(us, eu 리전)에만** 표시된다. ko-KR의 long, short, telephony, chirp, chirp_2 모델은 diarization이 비어 있다. **[높음: 2026-12-13 표 파싱]** — [Google Cloud STT v2 supported languages](https://docs.cloud.google.com/speech-to-text/v2/docs/speech-to-text-supported-languages)
- **Google min/max**: 다중 화자 문서에 `min_speaker_count`/`max_speaker_count` 설정이 나와 있다(검색 스니펫). **[중간]** — [Google Cloud: Detect different speakers](https://docs.cloud.google.com/speech-to-text/docs/multiple-voices)
- **Azure 실시간**: `ConversationTranscriber`가 화자를 "Guest-1, Guest-2"로 표시한다. 중간 결과에서 diarization을 켜면(`DiarizeIntermediateResults`) 초기 중간 결과는 "Speaker ID=Unknown"이다가 화자가 식별되면 Guest-N으로 바뀌고, 이 옵션이 없으면 중간 결과는 항상 Unknown이다. short-audio REST API는 실시간 diarization을 지원하지 않는다. **[높음]** — [Azure: Real-time diarization quickstart](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/get-started-stt-diarization)
- **Azure 배치**: 모노 채널에만 적용되고 스테레오에서는 사용할 수 없다. `diarization.speakers.minCount/maxCount`를 주며 최대 화자 수는 36 미만이다. "For two speakers, setting diarizationEnabled property to true is enough." 이 속성을 쓰면 파일당 오디오가 240분을 넘을 수 없다. REST v3.1 이상이 필요하다. **[높음]** — [Azure: Create a batch transcription](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/batch-transcription-create)
- **Azure fast transcription**: `"diarization": {"enabled": true, "maxSpeakers": N}` 형식이라는 내용은 검색 요약으로만 확인했고 원문에서 재확인하지 못했다. **[낮음]** — [Azure: Fast transcription](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/fast-transcription-create)
- **Azure 한국어**: ko-KR STT는 지원하지만 diarization 지원 로캘을 따로 명시한 문서는 찾지 못했다. **[미확인]** — [Azure: Language support](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=stt)
- **AWS Transcribe**: 최대 30명(`spk_0`~`spk_29`)을 구분한다. 배치는 `ShowSpeakerLabels=true`와 `MaxSpeakerLabels`(콘솔에서 "specify the number of speakers")를 쓴다. 스트리밍은 `show-speaker-label=true` 헤더로 켜고, 문서 예시에는 상한 파라미터가 없다. **[높음]** — [AWS Transcribe: Partitioning speakers](https://docs.aws.amazon.com/transcribe/latest/dg/diarization.html)
- **AWS 한국어**: ko-KR은 batch와 streaming 전사를 모두 지원한다. 언어별 기능표에 diarization 열이 없어서 한국어 스트리밍 diarization 지원 여부는 표로 확인하지 못했다. **[중간 / diarization은 미확인]** — [AWS Transcribe: Supported languages](https://docs.aws.amazon.com/transcribe/latest/dg/supported-languages.html)
- **멀티채널 대안**: AssemblyAI 가이드는 화자별 채널이 있으면 `multichannel=True`로 "Perfect speaker separation - No diarization errors"를 얻을 수 있다고 한다. Granola와 Notion 데스크톱의 Me/Them 방식도 이 원리다. **[높음]** — [AssemblyAI: Meeting notetaker best practices](https://www.assemblyai.com/docs/meeting-notetaker-best-practices.md)

### Inferences
- 공통 설계 원리:
  - (1) 화자 수 힌트는 상한(max) 중심으로 주고, 여유 있게 잡는다.
  - (2) 실시간 라벨은 잠정치로 두고 세션이 길어질수록 수렴하게 한다. 짧은 발화는 보류(PENDING)한다.
  - (3) 배치·재처리로 최종 라벨을 확정한다(Deepgram v2 배치 전용, AssemblyAI SpeakerRevision, Google 스트리밍 diarization 미지원).
  - (4) 겹침 발화는 대부분 한 화자에 귀속시킨다. 겹침 분리는 상용 API에서도 아직 해결되지 않았다.
- 대면 회의 앱이 화자 수를 묻지 않는 이유(Q2)는 API의 "잘못된 정확 수는 해롭다"는 경고와 일치한다. 사용자에게 받는다면 exact가 아니라 상한이나 범위 형태가 안전하다(추정).
- 한국어 diarization을 공식 표로 보장하는 상용 API가 드물다는 점(Google chirp_3 정도만 해당)은, 한국어 대면 회의 diarization 품질이 글로벌 앱에서도 검증이 부족한 영역임을 시사한다(추정).

### Gaps
- AssemblyAI, Deepgram, Speechmatics, Azure, AWS의 diarization 언어별 지원표(특히 ko)를 공식 문서로 확인하지 못했다. Deepgram과 Plaud는 "언어 무관"을 주장한다.
- Rev.ai 스트리밍 diarization의 현재 지원 여부는 확인하지 못했다.
- Google v2의 `min_speaker_count`/`max_speaker_count`가 chirp_3에서 실제로 먹히는지 확인하지 못했다(Chirp 3 문서에는 빈 config 예시만 있다).
