# 한국 회의록/음성기록 서비스의 화자 구분(diarization) 방식: 단일 기기로 녹음한 대면 회의 중심

> 조사 기준일: 2026-12-13. 표기 규칙: 각 주장 끝의 [신뢰도: 높음/중간/낮음]은 출처의 1차성, 최신성, 원문 직접 확인 여부를 반영한다. "원문 미확인"은 검색 스니펫만 보고 페이지 본문은 열지 못한 경우다. 날짜가 2024년 이전인 출처는 지금과 다를 수 있다.
> 범위 메모: 사전 목소리 등록(voice enrollment)은 권고 대상에서 제외하고 "excluded: voice enrollment"로만 적는다. 회의가 끝난 뒤 이름을 고치면 다음 회의에서 자동으로 이름을 붙여 주는 방식은 회색지대라 [회색지대: 회의 간 자동 재라벨링]으로 따로 표시한다.

## 1. 서비스별 개요: 단일 기기 대면 녹음에서 화자를 나누는가, 온라인 회의만 나누는가

### Takeaway
주요 국내 서비스(클로바노트, 다글로, 티로, 갤럭시 음성 녹음/노트, 콜라보)는 모두 **단일 기기로 녹음한 혼합 음성에서도 화자를 나눈다고 공식적으로 밝힌다.** 근거는 공식 문서, 보도자료, 앱 설명이다. 온라인 회의는 대부분 "봇 참여 또는 PC에서 녹음"한 뒤 같은 오디오 기반 파이프라인으로 처리하는 것으로 보인다. Zoom이나 Teams가 주는 참가자별 트랙이나 활성 화자 메타데이터를 쓴다고 명시한 국내 서비스는 찾지 못했다.

### Cited Findings

#### 요약표 (대면, 단일 기기 기준)
| 서비스 | 단일 기기 대면 녹음 화자 분리 | 참석자 수 입력 | 처리 시점 | 교정 UI 핵심 | 회의 간 이름 재사용 |
|---|---|---|---|---|---|
| 클로바노트 (네이버/네이버클라우드) | 지원. 2020년 출시 때부터 "참석자 목소리까지 구분" ([NAVER 2020-11-29](https://navercorp.com/media/pressReleasesDetail?seq=30289)) | 과거와 영문 도움말에는 "음성 종류"와 "참석자 수" 선택 단계가 있음. 한국어 도움말 최신판(2026-12-10 수정)에는 언급 없음 (아래 2절) | 녹음이 끝나거나 업로드한 뒤 변환. 실시간 인식은 2026년 하반기 도입 "예정"이었음 | 참석자 변경(이 구간만 / 이 구간부터 / 전체 구간), 구간 나누기/합치기 | 비즈니스 플랜의 "화자 자동 식별"(2026-04) [회색지대] |
| 다글로 (액션파워) | 지원. "참석자 1, 참석자 2" 표기 ([벤처스퀘어 2026-10-23](https://www.venturesquare.net/1122559/)) | 공식 근거 없음 | 녹음이 끝난 뒤 받아쓰기 ([매경이코노미 2025-10](https://v.daum.net/v/uF3vfnqFvN)) | 이름 변경 (세부 UI는 공식 근거 없음) | "보이스매칭"(2026-10) [회색지대] |
| 티로 Tiro (더플레이토) | 지원. Pro 이상 플랜 ([Tiro Docs](https://docs.tiro.ooo/en/guide/recording/diarization.md)) | 파일 업로드 때 [Number of Speakers] 입력. 기본값은 [Auto detect] | 실시간 녹음 중에는 화자를 나누지 않고, 녹음을 멈춘 뒤 전체 오디오를 다시 분석 | 태그 이름 변경과 적용 범위 3종, Enter로 화자 분할, 태그 해제. 같은 이름을 붙여도 병합되지 않음 | 이름과 이메일 목록만 저장, 목소리 학습 없음 |
| 삼성 갤럭시 음성 녹음/노트 (Transcript Assist) | 지원. "발화자가 여러 명인 경우 구분" ([삼성 커뮤니티 2024-09-19](https://community.samsung.com/kr/conversations/%EA%B0%A4%EB%9F%AD%EC%8B%9C-s/notes-%EC%8B%A0%EA%B7%9C-ai-%EA%B8%B0%EB%8A%A5-%EC%86%8C%EA%B0%9C-1-%EC%9D%8C%EC%84%B1%EB%85%B9%EC%9D%8C-%ED%85%8D%EC%8A%A4%ED%8A%B8-%EB%B3%80%ED%99%98/r1_29406673)) | 근거 없음 | 녹음 후 변환 | Speaker 1/2 이름 변경(전체 또는 해당 위치만) | 근거 없음 |
| 콜라보 Callabo (리턴제로) | 대면 회의용 모바일 앱이 있음. 다만 대면 녹음의 화자 분리 방식은 문서화되지 않음 | 근거 없음 (API에는 spk_count가 있음) | 2026-04 앱에 "실시간 녹음 변환" 추가 | 근거 없음 | 근거 없음 |
| 에이닷 노트 (SKT) | 화자 분리를 명시한 근거를 찾지 못함 | 근거 없음 | 실시간 받아쓰기 | 근거 없음 | 근거 없음 |
| 셀비 노트 (셀바스AI) | "말하는 즉시 화자가 구분"되는 실시간 작성 방식 (B2G) | 근거 없음 | 실시간과 비실시간 모두 | 근거 없음 | 근거 없음 |

#### 클로바노트 (CLOVA Note)
- 2020-11-29 출시 보도자료: 앱에서 직접 녹음하거나 앱/PC에서 파일을 올리면 "참석자의 목소리까지 구분된 텍스트로 변환"된다. 긴 발화 인식용 NEST 엔진과 "참석자의 목소리 차이를 구분해주는 와이즈(WISE, Who Is Speaking) 엔진"이 적용됐다. 즉 **단일 기기 대면 녹음의 화자 분리는 출시 때부터 핵심 기능**이다. [신뢰도: 높음] — [NAVER 보도자료 2020-11-29](https://navercorp.com/media/pressReleasesDetail?seq=30289)
- 2021-11 보도자료: "하이퍼클로바 기반의 음성인식 기술과 화자인식 기술이 적용돼, 정확도 높은 음성인식과 화자분할이 가능하다." [신뢰도: 높음] — [NAVER 보도자료 2021-11-05](https://navercorp.com/media/pressReleasesDetail?seq=30608)
- 온라인 회의 쪽은 두 가지다. 첫째, 2021-06 Zoom 연동: "내가 호스트인 줌 미팅 시에 클로바노트에 자동으로 노트가 생성되어 녹음"한다. 둘째, 네이버웍스용 "화상회의 녹음": "일정에 저장된 화상회의 링크로 클로바노트 봇이 회의에 참여"한다. 두 경우 모두 참가자별 트랙이나 플랫폼 화자 메타데이터를 쓴다는 언급은 없다. [신뢰도: 높음(기능 존재) / 메타데이터 사용 여부는 미확인] — [NAVER 보도자료 2021-09-07](https://navercorp.com/media/pressReleasesDetail?seq=30550); [네이버웍스 도움말 새 노트 생성](https://help.worksmobile.com/ko/use-guides/clovanote/create/note/)
- 2024-10-18 기업용(네이버웍스) 클로바노트가 출시됐고, 이때 "화자 자동 식별" 고도화 계획이 함께 발표됐다. [신뢰도: 높음] — [NAVER 보도자료 2024-10-18](https://navercorp.com/media/pressReleasesDetail?seq=32089)
- 앱스토어 유의사항: "텍스트로 변환된 음성 기록과 참석자 목소리 구분은 녹음 기록을 정리하기 위한 초안으로 활용을 권장 드립니다." [신뢰도: 높음] — [App Store 클로바노트](https://apps.apple.com/kr/app/id1530010245)

#### 다글로 (Daglo, 액션파워)
- 기존 받아쓰기는 발언자를 "참석자 1", "참석자 2" 등으로 나눠 표시했다. 보이스매칭(2026-10)은 그 위에 실명을 붙이는 기능으로 소개된다. [신뢰도: 높음] — [벤처스퀘어 2026-10-23](https://www.venturesquare.net/1122559/)
- 공식 홈페이지(2026-12-13 확인)에 "목소리로 참석자 알아보기 NEW"가 있고, 데모 화면은 "참석자 3명", 각 발화의 "AI" 배지, "참석자 1 → 김지은" 매핑, "기억한 목소리를 이름으로 연결합니다" 문구를 보여 준다. [신뢰도: 높음] — [daglo.ai](https://daglo.ai)
- 다글로 FAQ에 따르면 "[화자표시]를 켜면 여러 사람의 발화를 구분할 수 있다"고 한다. 이는 경쟁사(Subanana) 블로그가 옮긴 것이고 FAQ 원문은 직접 확인하지 못했다. [신뢰도: 낮음] — [Subanana 블로그](https://subanana.com/ko/blog/%EC%88%98%EC%97%85-%EB%85%B9%EC%9D%8C-%EC%96%B4%ED%94%8C-%EB%B9%84%EA%B5%90)

#### 티로 (Tiro, 더플레이토)
- 공식 문서: "Tiro supports speaker diarization... tags the transcript with labels like Speaker A and Speaker B." Pro 이상 플랜과 무료 체험에서 쓸 수 있다. 녹음 경로는 세 가지로 나뉜다. (a) Audio file upload: 변환 즉시 적용. (b) Offline recording: 멈춘 뒤 변환할 때 적용. (c) Live recording: 녹음 중에는 나누지 않고 종료 후 전체 오디오를 재분석. [신뢰도: 높음] — [Tiro Docs: Speaker Diarization](https://docs.tiro.ooo/en/guide/recording/diarization.md)
- 개발사는 더플레이토다. [신뢰도: 중간] — [매경이코노미 2025-10 (Daum)](https://v.daum.net/v/uF3vfnqFvN)

#### 삼성 갤럭시 음성 녹음 / Samsung Notes (Galaxy AI Transcript Assist, 텍스트 변환 어시스트)
- 삼성 공식 지원 페이지(남아공): "It includes speaker recognition that captures the individual closest to the microphone." 음성 녹음과 노트 앱 모두에서 쓸 수 있다. 이 문장은 **뜻이 모호하다.** 마이크에서 가장 가까운 사람을 기준으로 나눈다는 뜻인지, 가까운 화자를 잘 잡는다는 뜻인지 분명하지 않다. [신뢰도: 높음(문구 존재) / 해석은 불확실] — [Samsung ZA Support](https://www.samsung.com/za/support/mobile-devices/how-to-use-galaxy-ai-transcript-assist/)
- 삼성 레반트 지원 페이지: "For an accurate transcription, the speaker must speak clearly and be close to the microphone." [신뢰도: 높음] — [Samsung Levant Support](https://www.samsung.com/levant/support/mobile-devices/how-to-use-transcribe-assist-on-the-galaxy-s24/)
- 삼성 커뮤니티의 Samsung Notes AI 기능 소개글(2024-09-19, 라벨 "팁 후기"): "[텍스트 변환 과 발화자 구분] 텍스트 변환 뿐만 아니라, 발화자가 여러 명인 경우 구분해 줍니다." 작성자가 공식 계정인지는 확인하지 못했다. [신뢰도: 중간] — [삼성 커뮤니티](https://community.samsung.com/kr/conversations/%EA%B0%A4%EB%9F%AD%EC%8B%9C-s/notes-%EC%8B%A0%EA%B7%9C-ai-%EA%B8%B0%EB%8A%A5-%EC%86%8C%EA%B0%9C-1-%EC%9D%8C%EC%84%B1%EB%85%B9%EC%9D%8C-%ED%85%8D%EC%8A%A4%ED%8A%B8-%EB%B3%80%ED%99%98/r1_29406673)
- Tom's Guide(Galaxy S24 기준): 음성 녹음 앱이 "applying speaker labels automatically when multiple people talk during a recording"한다. [신뢰도: 중간~높음] — [Tom's Guide](https://www.tomsguide.com/phones/samsung-phones/how-to-transcribe-and-summarize-voice-recordings-on-the-galaxy-s24)
- 지원 기기는 Galaxy S24/S25/S26, Z Fold, Z Flip과 일부 A 시리즈다(기기, 지역, 소프트웨어 버전에 따라 다름). [신뢰도: 높음] — [Samsung AE Support](https://www.samsung.com/ae/support/mobile-devices/how-to-use-transcript-assist-speech-to-text-and-transformation/)
- 별도로 음성 녹음 앱에는 "인터뷰" 녹음 모드가 있다. 녹음 모드를 일반에서 인터뷰로 바꾸면 화면이 위아래로 나뉘고, 위쪽과 아래쪽 마이크 소리가 따로 표시된다는 사용자 팁이 있다. 이는 마이크 방향으로 2인을 나누는 방식으로, 클러스터링 기반 diarization과는 별개다. [신뢰도: 중간(검색 스니펫 기반, 커뮤니티 원문은 JS 렌더링이라 본문 미확인)] — [삼성 커뮤니티 인터뷰 녹음 팁](https://r1.community.samsung.com/t5/%EA%B0%A4%EB%9F%AD%EC%8B%9C-s/%ED%8C%81-%EC%9D%B8%ED%84%B0%EB%B7%B0-%EB%85%B9%EC%9D%8C/m-p/33882815/highlight/true)

#### 리턴제로 (Return Zero, RTZR): VITO, 콜라보(Callabo), RTZR STT API
- VITO(2020): 통화 앱이다. "본인과 상대방의 목소리를 구분하는 화자 분리 기술이 적용돼 있어 통화내용을 마치 메신저에서 나눈 대화의 형태로" 보여 준다. 회의용이 아니라 2인 통화용이다. [신뢰도: 중간(2020년 기사)] — [디지털인사이트 2020-05-28](https://ditoday.com/?p=39408)
- 콜라보(2023-04 정식 출시): "온라인 원격회의 뿐만 아니라 오프라인 미팅에서도" 텍스트 변환을 지원하고, "대면 회의용 안드로이드 및 iOS 모바일 앱"을 출시했다. "참석자 개개인의 목소리가 분류돼 텍스트로 변환되며, 참석자별 발언 비율도 기록된다"는 문장은 Google 캘린더 연동 **온라인 회의** 맥락의 설명이다. 대면 녹음의 화자 분리 방식은 따로 설명되지 않는다. [신뢰도: 중간] — [ITWorld 2023-04-18](https://www.itworld.co.kr/article/3550036/); [디지털인사이트](https://ditoday.com/?p=71194)
- 앱스토어 설명: "참여자 분석: 누가 어떤 말을 했는지, 누가 가장 많이 말했는지 등을 분석해드려요." 릴리스 노트에는 "실시간 녹음 변환 기능"(2026-04-21), "일반 녹음 지원"(2026-07), "녹음 중 주요 내용과 할 일을 확인하는 실시간 요약 추가"(2026-10-16)가 있다. 2026-10 기준 서비스는 운영 중이다. [신뢰도: 높음] — [App Store 콜라보](https://apps.apple.com/kr/app/callabo/id6445909567)
- 2026-05-27 유베이스 그룹이 리턴제로 인수를 발표했다. 기사는 리턴제로가 "고도화된 화자 구분 인식 기술과 30건의 특허"를 보유했다고 소개한다. 인수 이후 B2C/B2B 제품 방향은 아직 알려지지 않았다. [신뢰도: 높음] — [한국경제 2026-05-27](https://www.hankyung.com/article/202605271433i)

#### 에이닷 노트 (SKT)
- 2025-06-30 베타 출시: "회의나 강의, 상담 등 일상에서의 음성을 AI가 실시간으로 받아쓰고 요약하고 정리"한다. 공유된 노트에는 "참석자 정보"가 들어간다. 화자 분리를 명시한 문구는 확인하지 못했다. [신뢰도: 높음(출시) / 화자 분리는 미확인] — [OSEN 2025-06-30](https://www.osen.co.kr/article/G1112603167)
- 출시 일주일 만에 누적 사용자 30만 명을 넘었다. [신뢰도: 중간] — [Daum/2026-03-31 기사](https://v.daum.net/v/20260331064659286)

#### 셀바스AI 셀비 노트 (B2G/B2B)
- 특허청 공급 사례: 녹음 파일을 올리는 "비 실시간 작성 방식"과 "말하는 즉시 화자가 구분돼 음성기록이 작성되는 '실시간 작성 방식'"을 모두 지원한다. 조사실처럼 마이크를 화자별로 따로 두는 구성일 가능성이 있으나, 이는 추정이고 명시된 바는 없다. [신뢰도: 중간(2023-01-30 기사)] — [ITWorld 2023-01-30](https://www.itworld.co.kr/article/3551679/)

#### 사용자가 언급한 기타 후보
- 타임블럭스, 노타, 솔트룩스: 회의록 검색에서 이들의 회의록/화자 분리 제품을 확인하지 못했다(아래 Gaps 참고). 노타(Nota AI)는 모델 경량화 회사로 알려져 있고, "Notta"는 해외 서비스와 이름이 비슷하다. 이 문장은 추정이며 출처가 없다.

### Inferences
- 국내 서비스 공식 자료 어디에도 온라인 회의에서 참가자별 오디오 트랙이나 플랫폼 화자 메타데이터를 쓴다는 설명이 없다. 따라서 온라인과 대면 모두 혼합 음성 기반 diarization을 쓰고, 차이는 오디오를 어떻게 들여오는지(봇, PC 캡처, 모바일 마이크)뿐일 가능성이 높다. 추론이다.
- "단일 기기 대면 녹음의 화자 분리"는 국내 시장에서 기본 기대치(table stakes)다. 차별점은 (1) 처리 시점(실시간이냐 사후냐), (2) 교정 UI, (3) 회의 간 이름 자동 부여로 옮겨 가고 있다.

### Gaps
- 클로바노트 Zoom/화상회의 봇, 콜라보 Zoom/Meet 연동이 혼합 오디오만 쓰는지 참가자별 스트림을 쓰는지 공식 근거가 없다.
- 타임블럭스와 솔트룩스에 회의록 화자 분리 제품이 있는지 한 차례 검색했지만 결과가 없었다. 존재 여부를 확정하지 못했다.
- 에이닷 노트가 화자를 분리하는지(정식 출시 이후 포함) 확인하지 못했다.
- 오픈위키(wikidocs) 2026 비교글의 "비교 시점 기준 화자 구분 기능이 아직 없었고(추후 업데이트 예정)"라는 문장이 어느 서비스를 가리키는지 확인하지 못했다. 페이지가 403으로 막혔다 — [wikidocs 블로그](https://wikidocs.net/blog/@openwiki/23917/)

## 2. 참석자 수(화자 수)를 묻는가: 시점, 선택 여부, 미설정 시 동작

### Takeaway
**티로**는 공식 문서로 확인된다. 파일 업로드 때만 [Number of Speakers]를 입력받고, 기본값은 [Auto detect]다. 라이브 녹음에서는 묻지 않는다. **클로바노트**는 과거부터 녹음 종료나 업로드 후에 "음성 종류"와 "참석자 수"를 고르게 했다(2022 기사, 영문 도움말). 그런데 2026-12-10에 수정된 한국어 도움말에는 이 단계가 없어, 현재 UI는 확정하지 못했다. 다글로, 갤럭시, 콜라보 앱이 참석자 수를 묻는다는 근거는 찾지 못했다. API 수준에서는 리턴제로(spk_count, 0이면 예측)와 CLOVA Speech(speakerCountMin/Max, -1이면 미지정)가 화자 수 힌트를 선택 항목으로 둔다.

### Cited Findings
- **티로**: "Audio file upload: ... Set the number of people in the [Number of Speakers] field at upload time for better results." "Leave it on [Auto detect] if you don't know." 라이브 녹음 흐름에는 화자 수 입력이 없다. 또한 화자 분리 토글은 "has to be on before you start recording"이라고 되어 있다. [신뢰도: 높음] — [Tiro Docs](https://docs.tiro.ooo/en/guide/recording/diarization.md)
- **클로바노트(2022 기사)**: "녹음이 종료된 이후에는 음성의 종류를 선택해야 한다. 일반대화 혹은 회의나 인터뷰, 개인메모, 강연, 전화통화 등… 음성의 종류를 선택한 이후에는 대화에 참여한 참석자의 수를 선택해주면 된다. 이는 대화에 참여한 참여자의 목소리를 보다 정확하게 구분하기 위한 것이다." 녹음 **후** 단계이고, 목적은 화자 분리 정확도다. [신뢰도: 중간(2022-04-05, 오래됨)] — [덴탈제로 2022-04-05](https://www.dentalzero.com/news/articleView.html?idxno=21334)
- **클로바노트(Wondershare 가이드)**: "녹음을 마쳤다면 종료를 누른 다음 음성 종류와 참석 수를 선택해 대화를 더 정확하게 인식하게 합니다." [신뢰도: 낮음~중간(제3자 가이드, 날짜 미상)] — [필모라 가이드](https://filmora.wondershare.kr/audio-editing/voice-recorder-clovanote-recording.html)
- **클로바노트 영문 공식 도움말**: 파일 업로드 단계에 "Select 'Audio category' and 'Number of participants' of the uploaded file."가 있다. PC웹에서 여러 파일을 한꺼번에 올리면 "the audio type and number of participants are set as default"로 처리된다. 즉 **일괄 업로드에서는 참석자 수를 기본값으로 두는 것이 공식 동작**이다. [신뢰도: 높음(영문판). 다만 한국어판과 내용이 다름] — [NAVER WORKS Help (EN) New note](https://help.worksmobile.com/en/use-guides/clovanote/create/note/)
- **클로바노트 한국어 공식 도움말(2026-12-10 수정본)**: 모바일 업로드는 "'새 노트'에서 제목, 참석자, 메모를 입력"하고, PC웹은 "음성 인식 언어를 선택한 후 업로드할 음성 파일을 끌어오거나 첨부"한다. **"참석자 수"나 "음성 종류" 선택 단계는 없다.** 수정 시각은 WordPress API 기준 `modified 2026-12-10T19:58:27`이다. [신뢰도: 높음] — [네이버웍스 도움말 새 노트 생성 (KO)](https://help.worksmobile.com/ko/use-guides/clovanote/create/note/); 수정일: [wp-json](https://help.worksmobile.com/ko/wp-json/wp/v2/use-guides/346505)
- **클로바노트, 미설정 시 동작**: "참석자 선택하지 않을 시 AI가 음성을 구분하여 자동으로 선택"한다는 설명이 있다. 검색 스니펫만 확인했고 원문은 403이었다. [신뢰도: 낮음] — [wikidocs 263204](https://wikidocs.net/263204)
- **클로바노트, 녹음 "전" 설정 주장**: "녹음 시작 전 참석자 수를 설정하거나 목소리 패턴을 분석해 발언자를 '참석자 1', '참석자 2' 등으로 자동 구분" [신뢰도: 낮음(정리 사이트)] — [moket.kr](https://www.moket.kr/tools/naver-clova-note). 같은 맥락의 "설정 → 화자 수 → 실제 참석 인원 수", "최대 10명 화자 구분" 주장도 있다 [신뢰도: 낮음, 공식 문서와 경로가 맞지 않음] — [toollog.net 2026-03-15](https://toollog.net/clovenote-guide-2026/)
- **CLOVA Speech API(네이버클라우드)**: 요청에서는 `diarization.enable`(기본값 true)을 받는다. 응답에 되돌아오는 `params.diarization`에는 `speakerCountMin`과 `speakerCountMax`("최소 화자 수"/"최대 화자 수")가 있고, 예시 값은 `-1`이다. [신뢰도: 높음] — [NCP CLOVA Speech 장문 인식 API 문서](https://api.ncloud-docs.com/docs/ai-application-service-clovaspeech-longsentence)
- **RTZR STT API(리턴제로)**: `use_diarization`(기본 false)과 `diarization.spk_count`("화자 수", 기본값 "0 (화자 수 예측)")가 있다. 프리셋 `sommers_call_diarization`은 `spk_count=2`로 고정되어 있다. [신뢰도: 높음] — [RTZR Developers: 파일 STT](https://developers.rtzr.ai/docs/stt-file/)
- **갤럭시**: 텍스트 변환 절차는 "Select the desired recording file → Tap Transcribe → Select language"뿐이고 화자 수 입력이 없다. [신뢰도: 높음(절차 문서). 화자 수 미입력은 문서에 없다는 사실에서 나온 추론] — [Samsung Levant Support](https://www.samsung.com/levant/support/mobile-devices/how-to-use-transcribe-assist-on-the-galaxy-s24/)

### Inferences
- 국내 서비스에서 화자 수 입력은 **선택 사항이고, 녹음 후나 업로드 때 묻는 방식**이 주류다. 모르면 자동 추정이 기본값이다(티로 Auto detect, RTZR spk_count=0, CLOVA -1). 녹음 **전에** 필수로 묻는 서비스는 공식 근거로 확인되지 않았다.
- 클로바노트 영문판과 한국어판 도움말이 서로 다르다. 한국어판이 최근 수정되며 참석자 수 단계를 뺐을 수 있고, 영문판이 단순히 오래됐을 수도 있다. 앱에서 직접 확인해야 한다. 추론이다.
- CLOVA Speech가 정확한 개수가 아니라 min/max **범위**로 힌트를 받는 구조라는 점, 그리고 클로바노트 UI의 "참석자 수" 선택은 이 백엔드 힌트에 연결됐을 가능성이 있다는 점은 추정이다(근거 없음).

### Gaps
- 클로바노트 현재 앱(v3.1.0, 2026-10)에서 참석자 수 선택 화면이 아직 있는지, 선택지 범위(예: 1~N명, "모름")가 무엇인지 확인하지 못했다.
- 다글로가 업로드나 녹음 때 화자 수를 입력받는지 공식 근거가 없다.
- 클로바노트에서 참석자 수를 실제보다 적거나 많게 지정하면 어떻게 동작하는지(강제로 그 수만큼 클러스터링하는지, 상한으로만 쓰는지) 문서화된 바가 없다.

## 3. 실시간 처리인가 사후 처리인가, 라이브 라벨을 나중에 고치는가

### Takeaway
국내 주요 서비스의 화자 분리는 **사실상 모두 녹음 후(배치) 처리**다. 실시간 받아쓰기를 제공하는 티로도 녹음 중에는 화자를 나누지 않고, 종료 후 전체 오디오를 다시 분석해 태그를 붙인다. 이것이 "라이브 라벨 없이 사후 확정" 패턴의 가장 명확한 공식 사례다. 클로바노트와 다글로는 녹음이 끝난 뒤 변환하고, 갤럭시도 녹음 후 변환한다. 에이닷 노트와 콜라보는 실시간 받아쓰기가 있으나 실시간 화자 표시 여부는 확인하지 못했다.

### Cited Findings
- **티로**: "Live recording: speakers aren't split while you record. Instead, when you end the recording Tiro re-analyzes the full audio automatically, and the speaker tags appear in the transcript a moment later." FAQ는 이유를 이렇게 설명한다: "Live recording transcribes your audio in short chunks as it comes in, so it doesn't split speakers while you record." 종료 직후에는 "the transcript may briefly show sentences with no tags"이고, 끝나면 같은 화면에 태그가 나타난다. 실패하면 "Speaker separation couldn't be completed" 안내가 뜬다. [신뢰도: 높음] — [Tiro Docs](https://docs.tiro.ooo/en/guide/recording/diarization.md)
- **티로 사용자 테스트**: "티로는 녹음본을 받아쓰는 경우 화자 구분이 정확한 반면, 실시간 대화 기록을 하는 동안에는 화자 구분을 잘 하지 못했다." 위 공식 설명(라이브 중에는 분리하지 않음)과 일치한다. [신뢰도: 중간(기자 1인 테스트, 2025-10)] — [매경이코노미 (Daum)](https://v.daum.net/v/uF3vfnqFvN)
- **클로바노트, 다글로**: "다글로나 클로바노트가 녹음이 모두 끝난 후에 받아쓰기를 진행하는 것과 차별화되는 지점이다"(티로와의 비교). [신뢰도: 중간(2025-10 시점)] — [매경이코노미 (Daum)](https://v.daum.net/v/uF3vfnqFvN)
- **클로바노트 공식 도움말**: "녹음 파일이 업로드되면 음성이 텍스트로 자동 변환되며, 음성 기록 생성 알림 푸시가 발송됩니다." 녹음 후 업로드하고 변환하는 흐름이다. [신뢰도: 높음] — [네이버웍스 도움말 새 노트 생성](https://help.worksmobile.com/ko/use-guides/clovanote/create/note/)
- **클로바노트 실시간 계획**: "올해 하반기에는 실시간 음성 인식 기능 도입과 AI 요약 품질 고도화도 순차적으로 추진된다"(2026-03-31, 네이버웍스 클로바노트). 2026-12 현재 실제로 출시됐는지, 출시됐다면 실시간 화자 표시를 포함하는지는 확인하지 못했다. [신뢰도: 높음(계획 보도) / 출시는 미확인] — [Daum 2026-03-31](https://v.daum.net/v/20260331064659286)
- **갤럭시**: 녹음을 저장한 뒤 Transcribe 버튼을 누르거나, 녹음 완료 후 자동 변환 옵션을 쓴다. 변환 중에는 진행률(%)이 표시된다. [신뢰도: 중간~높음] — [Tom's Guide](https://www.tomsguide.com/phones/samsung-phones/how-to-transcribe-and-summarize-voice-recordings-on-the-galaxy-s24). 삼성 커뮤니티 담당자 답변: "AI 지원 단말에서는 on-device로 최대 3시간까지 텍스트 변환을 지원하고 있으며, 녹음 완료 후 텍스트 변환을 하실 수 있습니다." [신뢰도: 중간(검색 스니펫, 원문 JS 렌더링으로 미확인)] — [삼성 커뮤니티 '녹음 중 텍스트 동시 변환'](https://r1.community.samsung.com/t5/%EA%B0%A4%EB%9F%AD%EC%8B%9C-s/%EB%85%B9%EC%9D%8C-%EC%A4%91-%ED%85%8D%EC%8A%A4%ED%8A%B8-%EB%8F%99%EC%8B%9C-%EB%B3%80%ED%99%98/td-p/32595437). 한편 삼성 서비스센터 페이지는 텍스트 변환과 요약에 "네트워크 연결 및 삼성 계정 로그인이 필요"하다고 해 온디바이스 주장과 부딪힌다(검색 스니펫, 원문 미확인) — [삼성전자서비스](https://www.samsungsvc.co.kr/solution/1847983)
- **Samsung Notes**: 녹음이 끝난 뒤 "[T] 버튼을 누르면 자동으로 텍스트로 변환"되고, 이어 "발화자가 여러 명인 경우 구분"된다. [신뢰도: 중간] — [삼성 커뮤니티 2024-09-19](https://community.samsung.com/kr/conversations/%EA%B0%A4%EB%9F%AD%EC%8B%9C-s/notes-%EC%8B%A0%EA%B7%9C-ai-%EA%B8%B0%EB%8A%A5-%EC%86%8C%EA%B0%9C-1-%EC%9D%8C%EC%84%B1%EB%85%B9%EC%9D%8C-%ED%85%8D%EC%8A%A4%ED%8A%B8-%EB%B3%80%ED%99%98/r1_29406673)
- **에이닷 노트**: "녹음 시작과 동시에 화면에는 현재 발화자의 음성을 변환한 텍스트가 실시간으로 출력됐다. 출력된 텍스트가 수정되는 과정도 지켜볼 수 있다"(예: "베이단 노트" → "에이닷 노트"). 텍스트를 실시간으로 고치는 모습은 있지만 화자 라벨에 대한 언급은 없다. [신뢰도: 중간(2025-07-09 리뷰, 베타)] — [디지털데일리 2025-07-09](https://www.ddaily.co.kr/page/view/2025070914085250365)
- **콜라보**: 온라인 회의는 "회의 종료 후 30초 내외로 텍스트 변환"된다(2023). 모바일 앱에는 2026-04 "실시간 녹음 변환 기능", 2026-06/07 "실시간 전사 시트 드래그 및 녹음 완료 옵션 개선"이 들어갔다. [신뢰도: 중간~높음] — [ITWorld 2023-04-18](https://www.itworld.co.kr/article/3550036/); [App Store 콜라보](https://apps.apple.com/kr/app/callabo/id6445909567)
- **셀비 노트**: "말하는 즉시 화자가 구분돼 음성기록이 작성되는 '실시간 작성 방식'"을 지원한다. 국내 사례 중 실시간 화자 구분을 명시한 유일한 경우다(B2G 조사 환경). [신뢰도: 중간] — [ITWorld 2023-01-30](https://www.itworld.co.kr/article/3551679/)

### Inferences
- 티로의 "라이브 중에는 무라벨로 짧은 청크 STT만 하고, 종료 후 전체 재분석으로 라벨을 확정"하는 설계는 실시간 diarization의 불안정성을 피하는 실무 패턴으로 보인다. 라이브 라벨이 나중에 바뀌는 혼란을 아예 만들지 않는다는 점이 UX상 특징이다. 추론이다.
- 녹음 중 화자 라벨을 보여 주다가 나중에 고치는(revise) 사례는 국내에서 공식 근거로 확인되지 않았다.

### Gaps
- 클로바노트의 2026년 하반기 실시간 인식이 실제로 나왔는지, 실시간 화자 표시가 있는지 모른다.
- 콜라보 모바일 "실시간 녹음 변환"이 녹음 중 화자를 표시하는지, 종료 후에만 붙이는지 모른다.
- 에이닷 노트 정식 버전에서 화자를 분리하는지, 한다면 언제인지 모른다.

## 4. 교정 UI: 이름 변경, 병합, 분할, 문장 단위 화자 변경

### Takeaway
교정 UI가 가장 자세히 문서화된 곳은 **클로바노트**와 **티로**다. 둘 다 "이 구간만 / 이 구간부터 / 전체 구간" 3단계 적용 범위를 둔다. 티로는 문단 안에서 Enter로 화자를 나눌 수 있고, 태그를 해제해 원래 자동 라벨로 되돌릴 수 있다. 같은 이름을 두 라벨에 붙여도 **병합되지 않고 따로 유지되는 것이 명시된 설계**다. 클로바노트는 구간 나누기/합치기와 1단계 실행 취소를 제공한다. 갤럭시는 Speaker N 라벨의 이름 변경(전체 또는 해당 위치만) 정도가 확인된다.

### Cited Findings
- **클로바노트, 참석자 변경**: "노트에서 참석자를 변경하려는 구간의 화자를 길게 누릅니다(PC는 클릭) → '참석자 변경' 메뉴 → 이름을 직접 입력하거나 추가된 참석자 중에 선택(PC는 '주소록' 버튼으로 구성원 선택 가능) → 변경할 구간 선택." 범위는 셋이다. "이 구간만: 이 구간만 선택한 참석자로 변경", "이 구간부터: 이 구간부터 노트 끝까지 해당 화자가 말한 구간이 선택한 참석자로 변경", "전체 구간: 해당 화자가 말한 모든 구간이 선택한 참석자로 변경". [신뢰도: 높음(2026-12-10 수정)] — [네이버웍스 도움말 노트 편집](https://help.worksmobile.com/ko/use-guides/clovanote/manage-share/edit/)
- **클로바노트, 구간 편집**: "음성 기록을 편집하는 중에 구간을 나누거나 위 구간과 합칠 수 있습니다." "나누거나 합친 직후 안내 메시지의 '실행 취소'를 탭하면 직전 1건을 되돌릴 수 있습니다." PC에서는 해당 구간만 재생하며 편집할 수 있다. [신뢰도: 높음] — [네이버웍스 도움말 노트 편집](https://help.worksmobile.com/ko/use-guides/clovanote/manage-share/edit/)
- **클로바노트, 화자 자동 식별 사용 시 교정**: AI 아이콘이 있는 음성 블록을 누르면 "참석자 변경 레이어"가 뜨고, 주소록에서 발언자를 검색해 고른다. "참석자를 변경하면 해당 구간의 기존 음성 매칭 데이터가 삭제되고, 새로운 참석자 정보로 다시 학습이 진행됩니다." [신뢰도: 높음(2026-03-16 수정)] — [네이버웍스 도움말 화자 자동 식별](https://help.worksmobile.com/ko/use-guides/clovanote/view/speaker-identification/)
- **티로, 이름 변경과 범위**: 화자 태그를 클릭하고 "[Search or add participants...]"에서 이름이나 이메일을 고르거나 새로 만든다. 범위는 "[Entire sections], [From this section], [Current section only]"이며 기본값은 Entire sections다. 모바일 앱에서도 태그를 붙이고 바꿀 수 있다. [신뢰도: 높음] — [Tiro Docs](https://docs.tiro.ooo/en/guide/recording/diarization.md)
- **티로, 분할**: "If diarization grouped two people into one segment, press Enter inside the paragraph to split the speaker yourself." [신뢰도: 높음] — [Tiro Docs](https://docs.tiro.ooo/en/guide/recording/diarization.md)
- **티로, 병합하지 않음**: "When one person's voice is split across Speaker A and Speaker B, giving both tags the same name does not merge A and B. Both segments stay separate and both show that person's name." 이유는 "Name A and B as the same person, then reassign or clear only A, and B keeps its tag while A changes."이다. 같은 이름이면 같은 색으로 표시되고, 색은 8개라 8명을 넘으면 반복된다. [신뢰도: 높음] — [Tiro Docs](https://docs.tiro.ooo/en/guide/recording/diarization.md)
- **티로, 태그 해제**: 웹과 데스크톱에서 지정된 사람을 다시 클릭해 체크를 지우고 범위를 고른 뒤 [Apply]를 누르면 "Speaker A or Speaker B"로 되돌아간다. 별도 해제 버튼은 없다. [신뢰도: 높음] — [Tiro Docs](https://docs.tiro.ooo/en/guide/recording/diarization.md)
- **갤럭시 음성 녹음**: "By default, the transcript will only recognize speakers as Speaker 1, Speaker 2 and so on." 편집 모드에서 화자 라벨을 탭하면 팝업에서 이름을 입력하고 "change it throughout the transcript or just the selected instance"를 고른 뒤 Rename을 누른다. [신뢰도: 중간~높음(영문 리뷰, S24, 2024)] — [Tom's Guide](https://www.tomsguide.com/phones/samsung-phones/how-to-transcribe-and-summarize-voice-recordings-on-the-galaxy-s24)
- **다글로**: 임의 참석자 명칭을 실제 이름으로 바꾸는 흐름이 있다(보이스매칭이 학습하는 계기). 병합이나 분할 UI 문서는 찾지 못했다. [신뢰도: 높음(이름 변경 존재)] — [벤처스퀘어 2026-10-23](https://www.venturesquare.net/1122559/)

### Inferences
- 국내 표준 UI는 "라벨을 클릭하고, 이름을 고른 뒤, 적용 범위(해당 문장 / 여기부터 / 전체)를 정하는" 3단계 패턴이다. 클로바노트와 티로가 같은 3단계 범위를 쓴다. "이 구간만"을 고르면 사실상 **문장 단위 화자 변경**이 된다.
- 명시적인 "병합" 버튼은 어느 서비스에서도 확인되지 않았다. 클로바노트는 "전체 구간"으로 이미 있는 참석자 이름을 지정하면 결과적으로 병합 효과가 날 것으로 보인다(추론). 티로는 같은 이름을 붙여도 내부 라벨을 합치지 않는다고 명시한다.
- 분할은 티로(Enter)와 클로바노트(구간 나누기)가 지원한다. 겹치거나 빠르게 주고받는 발화를 사람이 바로잡는 핵심 도구로 보인다.

### Gaps
- 다글로, 콜라보, 에이닷 노트의 교정 UI(범위 선택, 분할, 병합) 공식 문서를 찾지 못했다.
- 갤럭시의 한국어 UI 명칭과 문장 단위 화자 재지정 가능 여부를 확인하지 못했다.

## 5. 공개된 기반 기술: 논문, 블로그, API, 발표, 채용

### Takeaway
**네이버(CLOVA)**만 기술을 구체적으로 공개했다. WISE(Who Is Speaking) 엔진, Interspeech/ICASSP 화자 분리 논문, DIHARD III 시스템 기술서가 있다. 공개된 파이프라인은 EPD(음성 구간 검출), 3-class CRNN 겹침 발화 검출, ResNet34-SE 화자 임베딩(VoxCeleb), 임베딩 적응(오토인코더 + attention 집계), 고유값 개수로 화자 수를 추정하는 spectral clustering으로 이루어진 고전적 클러스터링 방식이다. 리턴제로는 API 파라미터만, 액션파워는 "자체 성문 인식"이라는 문구만, 삼성과 티로는 사실상 공개한 것이 없다. pyannote, NeMo, EEND 같은 모델명을 국내 서비스가 공개한 사례는 찾지 못했다.

### Cited Findings
- **NAVER WISE 엔진**: "참석자의 목소리 차이를 구분해주는 와이즈(WISE, Who Is Speaking)엔진"(2020). "참석자별로 음성 인식 결과를 분리하는 화자인식 엔진 'WISE'도 성능을 꾸준히 개선하고 있으며, 최근 관련 연구가 … '인터스피치 2021'에서 발표"(2021-09). [신뢰도: 높음] — [NAVER 2020-11-29](https://navercorp.com/media/pressReleasesDetail?seq=30289); [NAVER 2021-09-07](https://navercorp.com/media/pressReleasesDetail?seq=30550)
- **Interspeech 2021**: "Adapting Speaker Embeddings for Speaker Diarisation"은 "Speaker Diarization 성능 개선을 위한 Speaker Embedding 강화 방법 연구"이며 "'클로바노트' 서비스 개선 등에 활용되고 있다." [신뢰도: 높음] — [NAVER 보도자료 2021-09-06](https://navercorp.com/media/pressReleasesDetail?seq=30548). 저자는 Kwon, Jung, Heo, Kim, Lee, Chung(NAVER)이다. 제안 기법은 "dimensionality reduction, attention-based embedding aggregation, and non-speech clustering" 세 가지다. [신뢰도: 높음] — [arXiv 2104.02879](https://arxiv.org/abs/2104.02879)
- **같은 보도자료 목록**: "Three-class Overlapped Speech Detection using a Convolutional Recurrent Neural Network"(Interspeech 2021) [신뢰도: 중간(검색 스니펫)] — [NAVER 보도자료 2021-09-06](https://navercorp.com/media/pressReleasesDetail?seq=30548)
- **ICASSP 투고**: "Multi-scale speaker embedding-based graph attention networks for speaker diarisation"(Kwon, Heo, Jung, Kim, Lee, Chung). 여러 시간 스케일의 임베딩을 graph attention으로 결합하며, arXiv 코멘트는 "submitted to ICASSP"다. 최종 채택 여부는 확인하지 못했다. 검색 요약에 따르면 기준선 대비 speaker confusion이 평균 10% 이상 줄었다. [신뢰도: 중간] — [arXiv 2110.03361](https://arxiv.org/abs/2110.03361)
- **DIHARD III NAVER CLOVA 시스템**: 5개 하위 시스템은 "end-point detection, overlapped speech detection, speaker embedding extraction, feature enhancement, and clustering"이다. EPD는 DIHARD III 베이스라인(Kaldi Aspire TDNN SAD + HMM 평활화)이다. OSD는 3-class(무음/단일/겹침) CRNN 3종을 앙상블한다. 임베딩은 `clovaai/voxceleb_trainer`의 ResNet34-SE를 VoxCeleb1/2 dev로 학습했다. feature enhancement는 발화 단위 오토인코더로 차원을 줄인 뒤 self-attention으로 집계한다. 클러스터링은 코사인 유사도 affinity에 대한 spectral clustering이다. "To determine the number of clusters, eigen-values greater than 20 are counted"로 화자 수를 정한 뒤 spectral embedding에 k-means를 쓴다. 겹침 구간은 top-2 centroid로 두 화자를 할당한다. 결과는 Track1 CORE 평가셋 DER 15.40%, 3위다. [신뢰도: 높음(1차 문서). 다만 대회용 시스템이라 클로바노트 운영 시스템과 같다는 보장은 없다] — [DIHARD III NAVER CLOVA 시스템 기술서 PDF](https://dihardchallenge.github.io/dihard3/system_descriptions/dihard3_system_description_team73.pdf)
- **VoxConverse**: "Spot the conversation: speaker diarisation in the wild"(Chung, Huh, Nagrani, Afouras, Zisserman). 시청각 diarization 데이터셋 VoxConverse를 만들었다. 제1저자 Joon Son Chung은 위 NAVER 논문들의 공저자다. 이 논문이 NAVER의 Interspeech 2020 발표 목록에 들어 있다는 것은 검색 스니펫으로만 확인했다. [신뢰도: 중간] — [arXiv 2007.01216](https://arxiv.org/abs/2007.01216)
- **CLOVA Speech API(NCP)**: 장문 인식에 "화자 인식(Batch)" 옵션이 있고 과금 항목도 따로 있다. 요청 파라미터는 `diarization.enable`이고, 응답 params에는 `speakerCountMin/Max`가 있다. [신뢰도: 높음] — [NCP CLOVA Speech 상품](https://www.ncloud.com/product/aiService/clovaSpeech); [API 문서](https://api.ncloud-docs.com/docs/ai-application-service-clovaspeech-longsentence)
- **DEVIEW**: DEVIEW 2023의 클로바노트 관련 세션은 "HyperCLOVA 요약 서비스: Long-Form Open-Domain Dialogue Summarization"(AI 요약)이었다. 화자 분리 세션은 찾지 못했다. [신뢰도: 중간] — [Daum/DEVIEW 2023 기사](https://v.daum.net/v/20230301102726081)
- **리턴제로**: RTZR STT API에 `use_diarization`과 `diarization.spk_count`(0이면 예측)가 있다. 모델 프리셋은 sommers(자체), whisper(영어)다. [신뢰도: 높음] — [RTZR Developers](https://developers.rtzr.ai/docs/stt-file/). 서비스 라인업(B2C VITO, B2B SaaS Callabo, 온프레미스 RTZR STT, LEXINOS)은 Google 개발자 블로그 사례글에서 언급된다. [신뢰도: 중간(검색 스니펫)] — [Google Developers Korea 블로그 2024-12](https://developers-kr.googleblog.com/2024/12/gemma-casestudy-returnzero.html). 화자 분리 기술 블로그 글은 찾지 못했다.
- **액션파워(다글로)**: "자체 개발한 성문(음성 지문) 인식 기술"로 "사람마다 다른 음성 특성을 추출하고 비교"한다. "실환경 데이터 기준 발화자 매칭 정확도는 약 94%"라고 하지만 측정 조건은 공개하지 않았다. [신뢰도: 높음(보도 내용으로서). 94%는 회사 주장이며 검증되지 않음] — [벤처스퀘어 2026-10-23](https://www.venturesquare.net/1122559/); [이코노미스트 2026-10-22](https://economist.co.kr/article/view/ecn202610220047)
- **삼성**: "speaker recognition that captures the individual closest to the microphone"(공식) 외에는 모델이나 기법을 공개하지 않았다. [신뢰도: 높음] — [Samsung ZA Support](https://www.samsung.com/za/support/mobile-devices/how-to-use-galaxy-ai-transcript-assist/)

### Inferences
- 클로바노트의 기반은 "임베딩 + 클러스터링(+ OSD)" 계열의 모듈형 파이프라인일 가능성이 높다. DIHARD III 시스템과 Interspeech 2021 논문이 그 근거다. 이 경우 화자 수는 클러스터링 단계에서 추정되고(고유값 기준), 사용자가 준 "참석자 수"나 min/max는 그 추정을 제약하는 힌트로 쓰였을 것이다. 운영 시스템이 실제로 이렇다는 공개 근거는 없다.
- 리턴제로 API의 `spk_count=0` 기본값과 통화용 프리셋의 2명 고정은, 통화처럼 인원이 정해진 도메인에서는 화자 수를 고정하고 회의에서는 자동 추정하는 실무 관행을 보여 준다.

### Gaps
- 네이버, 리턴제로, 액션파워, SKT의 채용 공고에서 pyannote, NeMo, EEND 같은 모델명을 확인하는 검색은 하지 못했다(도구 호출 예산 문제).
- 리턴제로 기술 블로그에 화자 분리 글이 있는지, if(kakao) 같은 다른 컨퍼런스에 관련 발표가 있는지 확인하지 못했다.
- 2022년 이후 네이버 화자 분리 논문이 클로바노트 운영 시스템에 어떻게 반영됐는지(예: end-to-end 전환 여부) 공개 근거가 없다.

## 6. 실제 한국 사용자 피드백과 대표 실패 유형

### Takeaway
국내 서비스의 화자 분리 정확도를 정량 비교한 독립 자료는 없다. 정성 후기로는 다음이 확인된다. 다글로는 한국어 3인 이상 대화에서 정확했다(기자 테스트). 티로는 녹음 파일에서는 정확하지만 실시간에서는 약하다. 클로바노트는 "내가 말했는데 상대방이 말한 것으로 처리"되는 사례가 있다. 갤럭시는 한국어 변환 오류 불만이 주로 보이고 화자 분리 자체에 대한 후기는 적다. 공식 문서들이 공통으로 꼽는 조건은 "마이크 가까이", "음질", "초안으로 활용"이다.

### Cited Findings
- **클로바노트 App Store 리뷰(2021-07-15)**: "가끔 화자가 잘못 설정되는 경우가 있는데, 말하는 사람 아이콘도 변경할수 있으면 좋겠어요. 제가 말했는데 상대발이 말한걸로 되는 경우도 있더라구요." 같은 리뷰에는 편집 중 재생이 안 되고, 편집을 누르면 위치가 튄다는 UX 불만도 있다. [신뢰도: 중간(2021, 오래됨)] — [App Store 클로바노트](https://apps.apple.com/kr/app/id1530010245)
- **매경이코노미 체험기(2025-10)**: "다글로는 영어 대화에서 화자 구별이 다소 미흡했지만 3명 이상 등장하는 우리말 대화에서 화자를 정확히 구별했다." "티로는 녹음본을 받아쓰는 경우 화자 구분이 정확한 반면, 실시간 대화 기록을 하는 동안에는 화자 구분을 잘 하지 못했다." 테스트 조건은 한국어 인터뷰(실제 취재)와, 사무실에서 유튜브 영상을 재생해 녹음한 외국어 테스트다. 클로바노트의 화자 분리는 따로 평가하지 않았다. [신뢰도: 중간(기자 1인, 비통제 실험)] — [매경이코노미 (Daum)](https://v.daum.net/v/uF3vfnqFvN)
- **이데일리 클로바 vs 다글로(2024-08-03)**: 1분 분량 쇼케이스 영상으로 맞춤법과 단어 인식만 비교했고 화자 분리는 비교하지 않았다. 화자 분리 근거로는 쓸 수 없다. [신뢰도: 높음(비교 범위에 대해)] — [이데일리 (Daum)](https://v.daum.net/v/20240803080505092)
- **클로바노트 녹음 환경 조언(2022)**: "스마트폰의 마이크를 화자와 가까운 곳에 위치해두면 된다. 마이크 방향과 거리에 따라 인식률이 달라지므로 마이크의 방향을 말하는 화자 방향으로 두는 것이 중요하다." [신뢰도: 중간] — [덴탈제로 2022-04-05](https://www.dentalzero.com/news/articleView.html?idxno=21334)
- **클로바노트 "3인 이내 최적"**: 경쟁사 블로그가 "공식 도움말은 3인 이내 대화에서 가장 정확하다고 안내"한다고 옮겼으나, 공식 원문은 찾지 못했다. [신뢰도: 낮음] — [Subanana 블로그](https://subanana.com/ko/blog/ko-clova-alternative)
- **갤럭시**: 공식 문구는 "the speaker must speak clearly and be close to the microphone"이다 [신뢰도: 높음] — [Samsung Levant](https://www.samsung.com/levant/support/mobile-devices/how-to-use-transcribe-assist-on-the-galaxy-s24/). 경쟁사 블로그는 갤럭시가 "마이크에 가장 가까이 있는 사람을 기준으로 화자를 구분"해 대형 강의실처럼 먼 화자가 섞이면 정확도가 떨어질 수 있다고 해석했다. 삼성 공식 문구를 확대 해석한 것이고 자사 홍보 맥락이다. [신뢰도: 낮음(해석)] — [Subanana 블로그](https://subanana.com/ko/blog/%EC%88%98%EC%97%85-%EB%85%B9%EC%9D%8C-%EC%96%B4%ED%94%8C-%EB%B9%84%EA%B5%90). 커뮤니티 불만은 주로 한국어를 다른 언어로 인식하는 문제(2024-12)와 변환 품질에 관한 것이고, 화자 분리 실패를 다룬 글은 찾지 못했다. [신뢰도: 중간] — [삼성 커뮤니티 언어 오인식 글](https://r1.community.samsung.com/t5/%EA%B0%A4%EB%9F%AD%EC%8B%9C-s/%EC%9D%8C%EC%84%B1-%EB%85%B9%EC%9D%8C-%EC%95%B1%EC%97%90%EC%84%9C-%ED%85%8D%EC%8A%A4%ED%8A%B8-%EB%B3%80%ED%99%98-%EC%8B%9C-%ED%95%9C%EA%B5%AD%EC%96%B4%EB%A5%BC-%EB%8B%A4%EB%A5%B8-%EC%96%B8%EC%96%B4%EB%A1%9C-%EC%9D%B8%EC%8B%9D%ED%95%98%EB%8A%94-%EB%AC%B8%EC%A0%9C/m-p/30581007/highlight/true)
- **티로 실패 상태 노출**: diarization이 실패하면 "Speaker separation couldn't be completed" 안내를 띄우고 전사는 그대로 쓸 수 있다. 실패가 드물지 않다는 방증일 수 있으나 빈도는 알 수 없다. [신뢰도: 높음(문구)] — [Tiro Docs](https://docs.tiro.ooo/en/guide/recording/diarization.md)

### Inferences
- 공식 문서와 후기에 반복해서 나오는 실패 조건은 세 가지다. (1) 마이크에서 먼 화자, (2) 참석자가 많을 때, (3) 실시간 처리. 비슷한 목소리나 겹침 발화를 구체적으로 다룬 국내 후기는 찾지 못했다. 다만 네이버가 겹침 발화 검출(OSD) 연구를 따로 했다는 점에서, 이것이 내부적으로 인식된 실패 유형임을 알 수 있다(추론).
- 국내 후기는 대부분 단어 정확도(CER)에 집중하고 화자 분리는 부수적으로만 언급한다. 정량 비교가 필요하면 직접 벤치마크해야 한다.

### Gaps
- 클리앙, 뽐뿌, 디시 등 커뮤니티에서 화자 분리 실패를 구체적으로 적은 최근(2025~2026) 후기를 찾지 못했다. 클리앙 2022-12 글은 "회의록 만들때 최고"라는 일반 평가뿐이다 — [클리앙](https://www.clien.net/service/board/cm_iphonien/17780718)
- "2인 대화는 정확하지만 참석자가 많아질수록 오인식이 는다"는 서술이 검색 요약에 나왔으나 원 출처를 특정하지 못해 인용에서 뺐다.
- 비슷한 목소리(같은 성별/연령대), 겹침 발화, 원거리 마이크 조건별 국내 서비스 비교 데이터는 없다.

## 7. 회의 간 화자 이름 재사용("목소리 학습")과 사전 등록

### Takeaway
2026년에 **클로바노트(비즈니스, 4월)**와 **다글로(10월)**가 둘 다 "한 번 이름을 고치면 이후 녹음에서 같은 목소리에 자동으로 이름을 붙이는" 회의 간 자동 재라벨링을 출시했다. [회색지대: 회의 간 자동 재라벨링]. 별도 녹음으로 미리 등록하는 방식이 아니라, **회의록에서 이름을 지정하는 행위가 곧 등록**이 되는 구조다. 둘 다 민감정보(음성) 동의 절차를 요구한다. 티로는 이름과 이메일만 저장하고 목소리는 학습하지 않는다.

### Cited Findings
- **클로바노트 화자 자동 식별 (Business, Business Plus, Enterprise 전용, 관리자 활성화 필요)** [회색지대: 회의 간 자동 재라벨링]
  - "노트 내 음성 블록에서 주소록을 통해 참석자를 직접 지정해 AI가 목소리를 학습할 수 있도록 해야 합니다. 참석자를 한 번 지정하면 이후 회의에서 AI가 동일 인물을 자동으로 인식해…" "참석자를 지정하면 해당 구간의 음성 데이터가 저장되어 AI 식별 학습에 활용됩니다." 식별되면 "'참석자 n'으로 표기되던 임시 명칭이 주소록의 실제 사용자 이름으로 변경"된다. 문서 작성 2026-03-10, 수정 2026-03-16. [신뢰도: 높음] — [네이버웍스 도움말 화자 자동 식별](https://help.worksmobile.com/ko/use-guides/clovanote/view/speaker-identification/); 날짜: [wp-json](https://help.worksmobile.com/ko/wp-json/wp/v2/use-guides/398276)
  - 관리자 설정: "화자 자동 식별 기능은 민감정보인 음성 정보를 활용합니다… 구성원으로부터 민감정보 처리에 대한 별도 사전 동의를 확보"해야 한다. 기능을 끄면 수집 데이터는 7일 뒤 영구 삭제되고, 7일 안에 다시 켜면 그대로 쓸 수 있다. [신뢰도: 높음] — [네이버웍스 관리자 가이드 클로바노트 일반 설정](https://help.worksmobile.com/ko/admin-guides/manage-service/clovanote/general-settings/)
  - 보도: "사용자가 회의록에서 '참석자 1'을 '홍길동'으로 한 번만 수정하면, 이후 동일 화자의 음성을 AI가 알아서 인식해 자동으로 이름을 부여"하며, 2026년 4월 도입 예정이었다. [신뢰도: 높음] — [Daum 2026-03-31](https://v.daum.net/v/20260331064659286)
  - 신호가 이름 하나에 묶여 있어 주소록 구성원(사내 인원)만 대상이 되는 구조다. 외부 참석자는 학습 대상에서 빠지는 것으로 보인다(추론).
- **다글로 보이스매칭(2026-10-22 출시)** [회색지대: 회의 간 자동 재라벨링]
  - "이용자가 기능 사용에 동의한 뒤 임의로 붙은 참석자 명칭을 실제 이름으로 바꾸면 해당 목소리를 학습하고, 이후 녹음에서 같은 목소리가 감지되면 등록된 이름을 표기"한다. 기사는 "사용자가 한 번 등록한 목소리를 AI가 학습"한다고도 표현해, 등록이 이름 변경을 통해 이루어진다는 뜻으로 읽힌다. 실환경 매칭 정확도는 약 94%(회사 주장)이고, "일반 이용자 대상 성문 기반 발화자 자동 식별"로는 국내 최초라고 주장한다. [신뢰도: 높음(보도)] — [벤처스퀘어 2026-10-23](https://www.venturesquare.net/1122559/); [이코노미스트 2026-10-22](https://economist.co.kr/article/view/ecn202610220047)
  - 별도의 사전 녹음 등록 화면이 있는지는 확인하지 못했다. 있다면 excluded: voice enrollment에 해당한다.
- **티로 Conversation Participants**: 자주 만나는 사람의 이름과 이메일을 저장해 "assign names to speakers more quickly after speaker separation"하게 해 준다. 목소리 학습이나 자동 매칭 언급은 없으므로, 이름 후보 목록일 뿐 회의 간 자동 재라벨링은 아니다. [신뢰도: 높음] — [Tiro Docs: Participants](https://docs.tiro.ooo/en/guide/recording/participants.md)
- **클로바노트 일반(소비자) 버전**: "클로바노트를 사용한 시간이 누적될수록 음성인식 정확도가 높아지며"(2020)는 STT 적응에 관한 문장이고 화자 학습과는 별개다. [신뢰도: 높음] — [NAVER 2020-11-29](https://navercorp.com/media/pressReleasesDetail?seq=30289)
- **갤럭시, 콜라보, 에이닷 노트**: 회의 간 화자 이름을 재사용한다는 근거를 찾지 못했다.

### Inferences
- 두 국내 선두 서비스가 2026년에 같은 방향, 즉 "사후 교정을 암묵적 등록으로 쓰는" 회의 간 자동 재라벨링으로 수렴했다. 사용자가 별도 등록 절차 없이 평소 교정만 하면 되므로 마찰은 낮다. 대신 **음성 정보(민감정보) 수집과 동의라는 법적 부담**이 생기고(클로바노트 관리자 가이드에 명시), 기업용이나 동의 기반으로 제한된다.
- 클로바노트가 "참석자를 변경하면 기존 음성 매칭 데이터가 삭제되고 다시 학습"한다고 밝힌 점에서, 잘못된 교정이 다음 회의 오식별로 번지는 문제를 의식하고 있음을 알 수 있다.

### Gaps
- 클로바노트 화자 자동 식별과 다글로 보이스매칭의 실제 정확도, 오식별 사례, 사용자 후기(출시 후 2~8개월)를 찾지 못했다.
- 다글로 보이스매칭에 별도 목소리 사전 등록 경로가 있는지(excluded: voice enrollment 여부) 확인하지 못했다.
- 클로바노트 화자 자동 식별이 소비자용 무료 버전에도 확대됐는지 확인하지 못했다(2026-03 기준 기업용 상위 플랜 전용).
