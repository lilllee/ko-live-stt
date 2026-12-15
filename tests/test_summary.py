from server.mvp.summary import SUMMARY_PROMPT, summarize, transcript_for_llm

T0 = 1_800_000_000_000          # 2027-01-15 08:00:00 UTC = 17:00:00 KST


def u(text, spk, src="mic", start=0):
    return {"utt_id": f"{src}-{start}", "source": src, "start_ms": start, "end_ms": start + 1000,
            "start_unix_ms": T0 + start, "text": text, "speaker": spk}


def test_transcript_for_llm_names():
    s = transcript_for_llm([u("안녕", "S1"), u("네", "S2", start=2000), u("원격입니다", None, "sys", 3000),
                            u("누구지", None, start=4000)], {"S1": "김대리"})
    assert s.splitlines() == ["[17:00:00] 김대리: 안녕", "[17:00:02] 화자 2: 네", "[17:00:03] 원격: 원격입니다",
                              "[17:00:04] 미확인: 누구지"]


def test_transcript_without_unix_time_uses_offset():
    x = u("a", "S1", start=65000); del x["start_unix_ms"]
    assert transcript_for_llm([x], {}) == "[00:01:05] 화자 1: a"


async def test_summarize_short_is_one_call():
    calls = []

    async def chat(system, user):
        calls.append((system, user)); return "## 요약\n- x"
    out = await summarize(chat, "[00:00:00] 화자 1: 짧은 회의")
    assert out == "## 요약\n- x" and len(calls) == 1 and calls[0][0] == SUMMARY_PROMPT


async def test_summarize_chunks_long_transcript():
    calls = []

    async def chat(system, user):
        calls.append(user); return "PARTIAL-OUT"
    line = "[00:00:00] 화자 1: " + "가" * 90
    text = "\n".join([line] * 300)                     # ~30000 chars
    await summarize(chat, text, max_chars=12000)
    assert len(calls) == 4 and all(len(c) <= 12000 for c in calls[:3])
    assert calls[-1].count("PARTIAL-OUT") == 3


def test_prompt_sections():
    for h in ("## 요약", "## 결정 사항", "## 할 일", "없음"):
        assert h in SUMMARY_PROMPT
