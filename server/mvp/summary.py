"""Meeting summary from a stored transcript, by the LAN LLM. The transcript is speech recognition output: the prompt
says so and forbids content that is not in it."""
import datetime
from typing import Awaitable, Callable

KST = datetime.timezone(datetime.timedelta(hours=9))

SUMMARY_PROMPT = (
    "아래는 회의를 음성 인식(STT)으로 받아 적은 기록입니다. 인식 오류가 섞여 있을 수 있습니다. "
    "각 줄은 '[시각] 화자: 발화' 형식입니다. 한국어 마크다운으로 다음 세 섹션만 쓰세요.\n"
    "## 요약\n핵심 내용 3~7개 불릿\n"
    "## 결정 사항\n회의에서 정해진 것을 불릿으로\n"
    "## 할 일\n'- 담당자: 할 일 (기한)' 형식. 담당자나 기한이 언급되지 않았으면 그 부분은 빼세요.\n"
    "기록에 없는 내용은 절대 쓰지 마세요. 해당 내용이 없는 섹션에는 '없음'이라고 쓰세요. 섹션 외의 설명은 쓰지 마세요.")

PARTIAL_PROMPT = (
    "아래는 긴 회의를 음성 인식으로 받아 적은 기록의 일부입니다. 인식 오류가 섞여 있을 수 있습니다. "
    "이 부분에서 논의된 내용, 정해진 것, 할 일(담당자·기한이 있으면 포함)을 빠짐없이 짧은 불릿으로 정리하세요. "
    "기록에 없는 내용은 쓰지 마세요.")


def _name(u: dict, names: dict) -> str:
    if u.get("source") == "sys":
        return "원격"
    spk = u.get("speaker")
    if not spk:
        return "미확인"
    return names.get(spk) or f"화자 {spk[1:]}"


def _clock(u: dict) -> str:
    if u.get("start_unix_ms") is not None:
        return datetime.datetime.fromtimestamp(u["start_unix_ms"] / 1000, KST).strftime("%H:%M:%S")
    s = int(u.get("start_ms", 0)) // 1000
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def transcript_for_llm(utts: list, names: dict) -> str:
    return "\n".join(f"[{_clock(u)}] {_name(u, names)}: {u['text']}" for u in utts)


def _chunks(text: str, max_chars: int) -> list:
    out, cur, n = [], [], 0
    for line in text.splitlines():
        if cur and n + len(line) + 1 > max_chars:
            out.append("\n".join(cur)); cur, n = [], 0
        cur.append(line[:max_chars]); n += len(cur[-1]) + 1
    if cur:
        out.append("\n".join(cur))
    return out


async def summarize(chat: Callable[[str, str], Awaitable[str]], transcript: str, max_chars: int = 12000) -> str:
    if len(transcript) <= max_chars:
        return await chat(SUMMARY_PROMPT, transcript)
    parts = [await chat(PARTIAL_PROMPT, c) for c in _chunks(transcript, max_chars)]
    joined = "\n\n".join(f"### 부분 {i + 1}\n{p}" for i, p in enumerate(parts))
    return await chat(SUMMARY_PROMPT, "다음은 회의 기록을 시간순으로 나눠 정리한 부분 요약입니다.\n\n" + joined)
