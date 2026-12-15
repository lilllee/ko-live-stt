"""Gateway: the single entry point for the web UI. Serves the page, lists models, proxies audio to the
selected model worker and (optionally) does end-of-utterance detection with Silero VAD.

  envs/gateway/bin/python server/gateway.py --port 8003            # binds 127.0.0.1 only

Security: there is NO authentication in this server. It binds to localhost and is meant to be reached
through `tailscale serve` (HTTPS/WSS, tailnet members only). Do not put it on a public interface.

HTTP  GET /api/llm, POST /api/llm {task, text}   LLM post-processing after ASR (LAN LLM, env STT_LLM_URL / STT_LLM_MODEL)
Client WebSocket /ws?model=<name>&vad=1|0[&det=1][&end_silence_ms=700][&terms=a,b,c][&save=1]
       terms = vocabulary hints (Qwen: system-message context, Whisper: prompt_ids; other engines ignore them)
       save  = write every utterance and the whole stream as 16 kHz WAV to results/recordings/ (debugging)
  client -> gateway   binary PCM16 mono 16 kHz ; {"type":"end"} (stop button / end of file) ; {"type":"reset"}
  ?gain=0 turns the server-side automatic gain (Agc) off; default on, capped at max_gain (default 8).
  Input gate (vad=1): a frame is voiced only if Silero says >= 0.5 AND its RAW level >= floor_db (default -58 dBFS).
  An utterance with < min_voiced_ms (200) voiced audio or voiced level < min_utt_db (-60 dBFS) is dropped: its final
  arrives with text "" and `dropped` (gate=0 disables dropping). Text guards (guard=0 disables): repeated 1..8-word
  units collapsed to 2 copies; a final that is only a repeated unit or a known outro phrase is emptied (`guard` notes).
  Finals carry `voiced_ms` / `voiced_db`; `raw_text` keeps the model's original text whenever a guard changed it.
  Recordings (save=1) are written RAW, before the server gain.
  fuse=<model> (e.g. cohere): the audio also goes to that worker; every final is merged with its final for the same
  utterance by the LAN LLM (`fusion` field: alt_text, llm_ms, applied). Partials come from the primary model only.
  gateway -> client   {"type":"ready",...} ; {"type":"speech_start","stream_ms"} ; {"type":"speech_end","stream_ms"}
                      {"type":"partial","text","audio_ms","stream_ms"}      stream_ms = position in the client's audio stream
                      {"type":"final","text",...,"stream_ms","end_to_final_ms"} ; {"type":"idle"} ; {"type":"error"}
vad=1: audio is forwarded to the model only while speech is detected (with 400 ms pre-roll); after
       `end_silence_ms` of silence the utterance is closed and the model returns its final text.
vad=0: every byte is forwarded; the utterance ends only when the client sends {"type":"end"}.
"""
import argparse
import asyncio
import collections
import contextlib
import json
import os
import re
import sys
import time
import zlib

import datetime

import httpx
import numpy as np
import soundfile as sf
import uvicorn
import websockets
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.registry import DIAR, MODELS  # noqa: E402
from server.mvp.api import make_router  # noqa: E402
from server.mvp.live import get_live  # noqa: E402
from server.mvp.split_text import split_text  # noqa: E402
from server.mvp.word_speakers import word_parts, words_match  # noqa: E402
from server.mvp.store import SOURCE_RE, SessionStore  # noqa: E402

SR = 16000
FRAME = 512                 # Silero VAD v5 frame at 16 kHz = 32 ms
VAD_PATH = os.path.join(ROOT, "server", "silero_vad.onnx")
REC_DIR = os.path.join(ROOT, "results", "recordings")    # ws?save=1 writes the received audio here (16 kHz mono WAV)


@contextlib.asynccontextmanager
async def lifespan(_app):
    async def purge_loop():                      # recordings of MVP sessions are kept 14 days (transcripts stay)
        while True:
            try:
                n = STORE.purge_audio(AUDIO_KEEP_DAYS)
                if n:
                    print(f"[gateway] purged {n} session audio files older than {AUDIO_KEEP_DAYS} days", flush=True)
            except Exception as ex:
                print(f"[gateway] purge failed: {ex!r}", flush=True)
            await asyncio.sleep(86400)
    t = asyncio.create_task(purge_loop())
    yield
    t.cancel()


app = FastAPI(lifespan=lifespan)
http = httpx.AsyncClient(timeout=120)
AUDIO_KEEP_DAYS = 14
SESSIONS_DIR = os.environ.get("STT_SESSIONS_DIR") or os.path.join(ROOT, "results", "sessions")
STORE = SessionStore(SESSIONS_DIR)                     # MVP meeting sessions (/ws?session=...)
UPSTREAM_OPEN = collections.Counter()                  # open worker connections per model (busy indicator)
LABEL_WAIT_S = 3.0        # how long a final waits for the diarization timeline to cover it
MAX_GAP_MS = 86_400_000             # a reported capture gap longer than a day is not believed
CLIENT_NOTICES = {"input_stall"}   # client {"type":"notice"} kinds stored with the session (mic frames stopped)
SPLIT_MIN_MS = 400        # another speaker talking this long inside an utterance splits it
SPLIT_TIMEOUT_S = 2.0     # re-transcribing the split parts: base budget ...
SPLIT_PART_S = 0.6        # ... plus this per part (the worker serves them one at a time) ...
SPLIT_MAX_S = 10.0        # ... at most this; past it the utterance keeps one majority label
# How a final is split at speaker changes. "words": at the final's own word timestamps (server/mvp/word_speakers.py, no
# ASR call; models that do not time words fall back to "retx"). "retx": re-transcribe each part and use the parts only
# to find where to cut (server/mvp/split_text.py). Kept selectable to compare the two (A/B).
SPEAKER_SPLIT = os.environ.get("STT_SPEAKER_SPLIT", "words")


class SileroVAD:
    """Silero VAD v5 (ONNX, CPU). One instance per connection: it carries recurrent state."""
    _sess = None

    def __init__(self):
        if SileroVAD._sess is None:
            import onnxruntime as ort
            o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
            SileroVAD._sess = ort.InferenceSession(VAD_PATH, sess_options=o, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros(64, np.float32)

    def prob(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.ctx, frame])[None, :].astype(np.float32)
        out, self.state = SileroVAD._sess.run(None, {"input": x, "state": self.state, "sr": np.array(SR, dtype=np.int64)})
        self.ctx = frame[-64:]
        return float(out[0][0])


# ---- input gate (2026-12-11). Real iPhone recordings with browser AGC off arrived at -43..-55 dBFS and were mostly hiss
# (energy above 4 kHz 30-58 %, almost nothing below 300 Hz). A 30x gain turned that hiss into "speech" for the VAD and the
# models hallucinated on it ("방탄 방탄 ...", repeated phrases, empty strings). So: the VAD may only open on frames whose
# RAW (pre-gain) level is above FLOOR_DB, the gain is capped lower, and an utterance whose voiced frames are too few or too
# quiet is dropped (its final is sent with empty text and a `dropped` reason). Query params override the defaults.
# Calibrated on all 226 FLEURS ko clips (clean but quiet, voiced level down to -55.7 dBFS): floor -50 dropped 6 clips and
# lost a median 19 % of voiced frames; floor -58 drops none (median 9 % lost) and still rejects the hiss-only clips.
# Hiss segments from the phone (about -40 dBFS) are louder than clean quiet speech, so MIN_UTT_DB is only a near-silence
# backstop; the voiced-duration rule and the floor do the work.
FLOOR_DB = float(os.environ.get("STT_FLOOR_DB", "-58"))          # raw frame RMS needed for a frame to count as voiced
MIN_UTT_DB = float(os.environ.get("STT_MIN_UTT_DB", "-60"))      # mean raw RMS of the voiced frames of a kept utterance
MIN_VOICED_MS = float(os.environ.get("STT_MIN_VOICED_MS", "200"))  # voiced audio needed for a kept utterance
MAX_GAIN = float(os.environ.get("STT_MAX_GAIN", "8"))            # server AGC cap (was 30)


def rms_db(x: np.ndarray) -> float:
    """RMS level of int16 or float audio in dBFS."""
    f = x.astype(np.float32) / (32768.0 if x.dtype != np.float32 else 1.0)
    return float(20 * np.log10(np.sqrt(np.mean(f * f)) + 1e-9)) if len(f) else -120.0


class Agc:
    """Server-side automatic gain. Phone/laptop mics with browser AGC off arrive at -40..-55 dBFS (seen 2026-12-10),
    too quiet for the VAD to fire and for the models (they hallucinate on it). Gain = target / running peak, clamped to
    [1, max_gain]; the peak decays slowly so a loud burst drops the gain quickly and silence lets it recover over ~5 s.
    The cap is MAX_GAIN (8): at 30x the room hiss of an AGC-off phone mic was amplified into fake speech."""

    def __init__(self, target=0.5, max_gain=MAX_GAIN, decay_per_s=0.5):
        self.target, self.max_gain, self.decay = target, max_gain, decay_per_s
        self.peak, self.gain = 0.0, 1.0

    def apply(self, pcm: np.ndarray) -> np.ndarray:
        x = pcm.astype(np.float32) / 32768.0
        self.peak = max(float(np.abs(x).max()), self.peak * self.decay ** (len(x) / SR))
        self.gain = 1.0 if self.peak < 1e-4 else min(self.max_gain, max(1.0, self.target / self.peak))
        return np.clip(x * self.gain * 32768.0, -32768, 32767).astype("<i2")


# Meeting sessions: in fast talk (no 0.7 s pause for a long time) an utterance would only end at max_utt_s, so the text
# would come in 28 s blocks cut mid-word. Once an utterance is this long (s), a shorter pause (ms) ends it instead.
SESSION_END_STEPS = ((6.0, 300), (10.0, 100))
SESSION_MAX_UTT_S = 15.0
DRAIN_S = 30.0            # after a session client leaves, wait this long for finals still on their way


class Endpointer:
    """Speech start/end decisions on 32 ms frames. start: 3 consecutive voiced frames ; end: `end_ms` below 0.35.
    end_steps: ((after_s, end_ms), ...) shorter end silences once the utterance has lasted after_s.
    A frame is voiced when the VAD (run on the gained frame) says >= 0.5 AND the raw frame is above `floor_db`.
    push() takes RAW audio and yields gained frames for the model plus the raw frames for recording.
    start_pos: stream sample index of the first pushed sample (resumed connections). last_voiced_t / last_voiced_pos:
    arrival time (t_arrival given to push, else perf_counter) and end position of the latest voiced frame."""

    def __init__(self, end_ms=700, max_utt_s=28.0, preroll_ms=400, agc=None, floor_db=FLOOR_DB, start_pos=0,
                 end_steps=()):
        self.vad = SileroVAD()
        self.agc, self.floor_db = agc, floor_db
        self.end_frames = max(1, int(end_ms / 32))
        self.end_steps = [(int(a * SR / FRAME), max(1, int(ms / 32))) for a, ms in sorted(end_steps)]
        self.max_frames = int(max_utt_s * SR / FRAME)
        self.pre = collections.deque(maxlen=max(1, int(preroll_ms / 32)))
        self.buf = np.zeros(0, np.int16)
        self.speech = False
        self.run = self.sil = self.n = 0
        self.start_pos = int(start_pos)
        self.pos = self.start_pos  # samples consumed so far (absolute position in the client's stream)
        self.utt_start_pos = self.start_pos
        self.last_voiced_t, self.last_voiced_pos = None, None
        self.reset_stats()

    def reset_stats(self):
        self.voiced, self.voiced_pow = 0, 0.0

    def stats(self):
        """Voiced frames of the current utterance: count, voiced ms, mean raw level (dBFS)."""
        db = float(10 * np.log10(self.voiced_pow / self.voiced + 1e-12)) if self.voiced else -120.0
        return {"voiced_ms": self.voiced * 32, "voiced_db": round(db, 1)}

    def commit_pos(self) -> int:
        """Stream position before which the client's audio is no longer needed: the start of the open utterance (with
        its pre-roll), or, between utterances, the oldest frame still held as pre-roll."""
        if self.speech:
            return self.utt_start_pos
        return max(self.start_pos, self.pos - len(self.pre) * FRAME)

    def push(self, pcm: np.ndarray, t_arrival=None):
        """Yields (kind, gained, raw, pos): kind = "start" | "audio" | "end"; pos = stream sample index after this frame."""
        t_arrival = time.perf_counter() if t_arrival is None else t_arrival
        self.buf = np.concatenate([self.buf, pcm])
        while len(self.buf) >= FRAME:
            raw, self.buf = self.buf[:FRAME], self.buf[FRAME:]
            self.pos += FRAME
            g = self.agc.apply(raw) if self.agc is not None else raw
            p = self.vad.prob(g.astype(np.float32) / 32768.0)
            lvl = rms_db(raw)
            voiced = p >= 0.5 and lvl >= self.floor_db
            if voiced:
                self.last_voiced_t, self.last_voiced_pos = t_arrival, self.pos
            if not self.speech:
                self.pre.append((g, raw, voiced, lvl))
                self.run = self.run + 1 if voiced else 0
                if self.run >= 3:
                    self.speech, self.sil, self.n, self.run = True, 0, len(self.pre), 0
                    self.utt_start_pos = self.pos - len(self.pre) * FRAME
                    self.reset_stats()
                    for _, _, v, l in self.pre:
                        if v:
                            self.voiced += 1; self.voiced_pow += 10 ** (l / 10)
                    yield ("start", np.concatenate([a for a, _, _, _ in self.pre]),
                           np.concatenate([b for _, b, _, _ in self.pre]), self.pos)
                    self.pre.clear()
            else:
                self.n += 1
                if voiced:
                    self.voiced += 1; self.voiced_pow += 10 ** (lvl / 10)
                self.sil = self.sil + 1 if (p < 0.35 or lvl < self.floor_db) else 0
                yield "audio", g, raw, self.pos
                need = self.end_frames
                for after, frames in self.end_steps:
                    if self.n >= after:
                        need = min(need, frames)
                if self.sil >= need or self.n >= self.max_frames:
                    self.speech = False
                    self.vad.reset()
                    yield "end", None, None, self.pos


def drop_reason(st: dict, min_voiced_ms=MIN_VOICED_MS, min_utt_db=MIN_UTT_DB):
    """Why an utterance should be dropped (None = keep), from Endpointer.stats()."""
    if st["voiced_ms"] < min_voiced_ms:
        return f"voiced {st['voiced_ms']} ms < {min_voiced_ms:.0f} ms"
    if st["voiced_db"] < min_utt_db:
        return f"level {st['voiced_db']} dBFS < {min_utt_db:.0f} dBFS"
    return None


# ---- text guards: model-agnostic hallucination filters on partial/final text
HALLUCINATIONS = {re.sub(r"[\s.,!?·~]", "", s) for s in [
    "시청해 주셔서 감사합니다", "시청해주셔서 감사합니다", "구독과 좋아요 부탁드립니다", "구독과 좋아요", "구독 좋아요 알림설정",
    "MBC 뉴스 이덕영입니다", "자막 제공", "자막은 설정에서 선택하실 수 있습니다", "다음 영상에서 만나요",
]}


def _key(w):
    return re.sub(r"[^\w]", "", w)


def collapse_repeats(text: str, max_rep=2):
    """Collapse a run of 3+ consecutive repeats of a 1..8-word unit to `max_rep` copies. Returns (text, longest run)."""
    words = text.split()
    keys = [_key(w) for w in words]
    out, i, longest = [], 0, 1
    while i < len(words):
        best = None
        for n in range(1, 9):
            if i + 2 * n > len(words):
                break
            unit, k = keys[i:i + n], 1
            if not any(unit):
                continue
            while keys[i + k * n:i + (k + 1) * n] == unit:
                k += 1
            # one-word units need 4+ copies ("네 네 네" is normal speech), longer units 3+
            if k >= (4 if n == 1 else 3) and (best is None or k * n > best[0] * best[1]):
                best = (k, n)
        if best:
            k, n = best
            out += words[i:i + n * max_rep]; longest = max(longest, k); i += k * n
        else:
            out.append(words[i]); i += 1
    return " ".join(out), longest


def trim_loop(text: str):
    """Cut a looping tail: at any 3rd+ occurrence of a word pair, if the tail from there has 4+ word pairs and at least
    half of them already occurred earlier, the tail is the decoder looping (Cohere "야끼리 거 먹을 때 ..." on hiss)."""
    words = text.split()
    keys = [_key(w) for w in words]
    pairs = [(keys[i], keys[i + 1]) for i in range(len(keys) - 1)]
    seen = collections.Counter()
    for i, p in enumerate(pairs):
        if not all(p):
            continue
        seen[p] += 1
        if seen[p] >= 3:
            before = set(pairs[:i])
            rest = [q for q in pairs[i:] if all(q)]
            if len(rest) >= 4 and sum(q in before for q in rest) / len(rest) >= 0.5:
                return " ".join(words[:i]).rstrip(" ,"), True
    return text, False


def guard_text(text: str, final: bool):
    """Returns (clean text, list of guard notes). Finals that are only a repeated unit or a known outro are dropped."""
    notes = []
    t = (text or "").strip()
    if not t:
        return t, notes
    p = re.sub(r"([,.!?~·])(?:\s*\1)+", r"\1", t)          # ",,,,,," / ". . ." runs -> one mark
    if p != t:
        notes.append("punctuation run"); t = p
    c, run = collapse_repeats(t)
    if c != t:
        notes.append(f"repeat x{run} collapsed")
    c2, cut = trim_loop(c)
    if cut:
        notes.append("looping tail cut"); c = c2
    if final:
        if run >= 5 and len(c.split()) <= 4:
            return "", notes + ["only a repeated unit"]
        if _key(c.replace(" ", "")) in HALLUCINATIONS or re.sub(r"[\s.,!?·~]", "", c) in HALLUCINATIONS:
            return "", notes + ["known hallucination phrase"]
        b = c.encode("utf-8")
        if len(b) > 60 and len(b) / max(1, len(zlib.compress(b))) > 2.6:
            notes.append("high compression ratio")
    return c, notes


async def worker_info(name):
    try:
        r = await http.get(f"http://127.0.0.1:{MODELS[name]['port']}/info", timeout=2)
        return {"name": name, "up": True, **r.json()}
    except Exception:
        return {"name": name, "up": False, "title": MODELS[name]["title"]}


@app.get("/")
def index():
    """MVP meeting page (2026-12-11). The model comparison / bench page moved to /bench."""
    return FileResponse(os.path.join(ROOT, "server", "static", "mvp.html"), headers={"Cache-Control": "no-cache"})


@app.get("/bench")
def bench():
    return FileResponse(os.path.join(ROOT, "server", "static", "index.html"), headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=os.path.join(ROOT, "server", "static")), name="static")


@app.get("/info")
def info():
    return {"service": "stt-bench gateway", "models": list(MODELS)}


@app.get("/api/models")
async def models():
    return await asyncio.gather(*[worker_info(n) for n in MODELS])


@app.get("/api/stats")
async def stats():
    out = {}
    for n in MODELS:
        try:
            out[n] = (await http.get(f"http://127.0.0.1:{MODELS[n]['port']}/stats", timeout=2)).json()
        except Exception:
            out[n] = None
    return out


# ---- LLM post-processing (the layer after ASR: cleanup, summary, notes, PII masking). Not part of the STT
# measurements. Talks to an OpenAI-compatible text LLM on the LAN; the transcript text leaves this machine.
LLM_URL = os.environ.get("STT_LLM_URL", "http://127.0.0.1:8000/v1").rstrip("/")
LLM_MODEL = os.environ.get("STT_LLM_MODEL", "")          # empty = first model the server lists
LLM_TASKS = {
    "cleanup": ("구두점·오탈자 교정",
                "아래는 한국어 음성 인식(STT) 결과입니다. 내용과 말의 순서는 그대로 두고 띄어쓰기와 구두점만 고치세요. "
                "단어를 의미가 다른 단어로 바꾸지 마세요. 무의미해 보이는 음절(예: 가나다라, 아에이오우)이나 낯선 고유명사도 그대로 두세요. "
                "문장을 추가하거나 요약하지 말고, 고친 본문만 출력하세요."),
    "summary": ("요약",
                "아래 한국어 음성 인식 결과를 핵심만 3~6개의 불릿으로 요약하세요. 녹취에 없는 내용은 넣지 마세요."),
    "notes": ("회의 노트",
              "아래 한국어 음성 인식 결과로 회의 노트를 만드세요. 섹션: '요약', '논의 사항', '결정 사항', '할 일(담당자가 있으면 표시)'. "
              "녹취에 근거가 없는 항목은 쓰지 말고, 없으면 해당 섹션에 '없음'이라고 적으세요."),
    "pii": ("PII 마스킹",
            "아래 한국어 음성 인식 결과에서 개인정보를 토큰으로 바꾸세요: 사람 이름→{NAME}, 전화번호→{PHONE}, 이메일→{EMAIL}, 주소→{ADDRESS}, "
            "주민번호·계좌·카드번호→{ID_NUMBER}. 나머지는 한 글자도 바꾸지 말고 본문만 출력하세요."),
}


async def llm_model_name():
    if LLM_MODEL:
        return LLM_MODEL
    r = await http.get(f"{LLM_URL}/models", timeout=5)
    return r.json()["data"][0]["id"]


FUSION_PROMPT = (
    "같은 한국어 음성을 두 음성 인식 모델이 받아 적은 결과 A와 B가 있습니다. 실제로 말한 문장으로 가장 그럴듯한 것을 한 줄로 쓰세요. "
    "A와 B 중 하나를 고르거나 단어 단위로 섞을 수 있지만, A와 B 어디에도 없는 단어를 새로 만들지 마세요. "
    "숫자 표기와 띄어쓰기는 자연스러운 한국어로 쓰세요. 설명 없이 결과 문장만 출력하세요.")


async def llm_fuse(a: str, b: str, timeout=6.0):
    """Merge two hypotheses of the same utterance with the LAN LLM (same prompt as scripts/eval_real.py). None on error."""
    if not LLM_URL:
        return None
    try:
        r = await http.post(f"{LLM_URL}/chat/completions", json={
            "model": await llm_model_name(), "temperature": 0, "max_tokens": 512,
            "messages": [{"role": "system", "content": FUSION_PROMPT}, {"role": "user", "content": f"A: {a}\nB: {b}"}],
            "chat_template_kwargs": {"enable_thinking": False}}, timeout=timeout)
        r.raise_for_status()
        return (r.json()["choices"][0]["message"].get("content") or "").strip().splitlines()[0].strip() or None
    except Exception:
        return None


async def llm_chat(system: str, user: str, max_tokens: int = 2048, timeout: float = 180, temperature: float = 0.2,
                   with_usage: bool = False):
    """One chat completion on the LAN LLM -> (text, model) or (text, model, usage). Raises on HTTP errors."""
    model = await llm_model_name()
    r = await http.post(f"{LLM_URL}/chat/completions", json={
        "model": model, "temperature": temperature, "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "chat_template_kwargs": {"enable_thinking": False}}, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    out = (j["choices"][0]["message"].get("content") or "").strip()
    return (out, model, j.get("usage")) if with_usage else (out, model)


@app.get("/api/llm")
async def llm_info():
    try:
        return {"ok": True, "url": LLM_URL, "model": await llm_model_name(),
                "tasks": [{"id": k, "title": v[0]} for k, v in LLM_TASKS.items()]}
    except Exception as e:
        return {"ok": False, "url": LLM_URL, "error": repr(e)[:200], "tasks": [{"id": k, "title": v[0]} for k, v in LLM_TASKS.items()]}


@app.post("/api/llm")
async def llm_run(req: Request):
    body = await req.json()
    task, text = body.get("task", "cleanup"), (body.get("text") or "").strip()
    terms = [str(t).strip() for t in (body.get("terms") or []) if str(t).strip()][:100]
    if task not in LLM_TASKS:
        return JSONResponse({"error": "unknown task"}, 400)
    if not text:
        return JSONResponse({"error": "empty text"}, 400)
    t = time.perf_counter()
    try:
        system = LLM_TASKS[task][1]
        if terms:
            system += ("\n사용자가 지정한 용어 목록: " + ", ".join(terms) +
                       ". 이 용어와 발음이 비슷하게 잘못 적힌 부분은 이 표기로 고치고, 용어 자체는 절대 다른 말로 바꾸지 마세요.")
        out, model, usage = await llm_chat(system, text, with_usage=True)
        return {"task": task, "model": model, "terms": terms, "text": out,
                "latency_ms": round(1000 * (time.perf_counter() - t)), "usage": usage}
    except Exception as e:
        return JSONResponse({"error": repr(e)[:300], "latency_ms": round(1000 * (time.perf_counter() - t))}, 502)


@app.post("/api/transcribe")
async def transcribe(req: Request, model: str):
    if model not in MODELS:
        return JSONResponse({"error": "unknown model"}, 404)
    body = await req.body()
    qp = req.query_params
    raw = np.frombuffer(body[:len(body) // 2 * 2], "<i2")
    gate = {"floor_db": float(qp.get("floor_db", FLOOR_DB)), "min_utt_db": float(qp.get("min_utt_db", MIN_UTT_DB)),
            "max_gain": float(qp.get("max_gain", MAX_GAIN))}
    peak = float(np.abs(raw.astype(np.float32)).max()) / 32768.0 if len(raw) else 0.0
    gain = min(gate["max_gain"], 0.5 / peak) if qp.get("gain", "1") != "0" and 1e-4 < peak < 0.5 else 1.0
    # same gate as the live path: count voiced frames (VAD on the gained frame, raw level above the floor)
    vad, voiced, pow_sum = SileroVAD(), 0, 0.0
    for i in range(0, len(raw) - FRAME + 1, FRAME):
        f = raw[i:i + FRAME]; lvl = rms_db(f)
        if vad.prob(np.clip(f.astype(np.float32) / 32768.0 * gain, -1, 1)) >= 0.5 and lvl >= gate["floor_db"]:
            voiced += 1; pow_sum += 10 ** (lvl / 10)
    st = {"voiced_ms": voiced * 32, "voiced_db": round(float(10 * np.log10(pow_sum / voiced + 1e-12)) if voiced else -120.0, 1)}
    if qp.get("gate", "1") != "0":
        why = drop_reason(st, min_utt_db=gate["min_utt_db"])
        if why:
            return JSONResponse({"model": model, "text": "", "dropped": why, **st, "gain": round(gain, 2)})
    if gain != 1.0:
        body = np.clip(raw.astype(np.float32) * gain, -32768, 32767).astype("<i2").tobytes()
    r = await http.post(f"http://127.0.0.1:{MODELS[model]['port']}/transcribe", content=body,
                        params={"terms": qp.get("terms", "")})
    j = r.json()
    if qp.get("guard", "1") != "0" and "text" in j:
        clean, notes = guard_text(j["text"], final=True)
        if notes:
            j["raw_text"], j["text"], j["guard"] = j["text"], clean, notes
    return JSONResponse({**j, **st, "gain": round(gain, 2)})


@app.websocket("/ws")
async def ws_proxy(ws: WebSocket):
    await ws.accept()
    q = ws.query_params
    model = q.get("model", "")
    if model not in MODELS:
        await ws.send_text(json.dumps({"type": "error", "message": f"unknown model {model}"})); await ws.close(); return
    use_vad = q.get("vad", "1") == "1"
    # MVP session (2026-12-11): session/source/t0_unix_ms/offset_ms. Without `session` everything below behaves as before.
    sess = q.get("session") or None
    source = q.get("source", "mic")
    t0_unix = float(q["t0_unix_ms"]) if q.get("t0_unix_ms") else None
    offset = int(q.get("offset_ms", 0) or 0) * SR // 1000
    if sess:
        try:
            if not SOURCE_RE.match(source):
                raise ValueError(f"bad source {source!r}")
            STORE.open(sess, {"model": model, **({"cloud": True} if MODELS[model].get("cloud") else {})})
            STORE.update_meta(sess, {"sources": sorted(set(STORE.meta(sess).get("sources", [])) | {source})})
        except ValueError as ex:
            await ws.send_text(json.dumps({"type": "error", "message": str(ex)})); await ws.close(); return
    url = f"ws://127.0.0.1:{MODELS[model]['port']}/ws" + ("?det=1" if q.get("det") == "1" else "")
    try:
        up = await websockets.connect(url, max_size=None, ping_interval=None)
    except Exception as ex:
        await ws.send_text(json.dumps({"type": "error", "message": f"{model} 워커에 연결할 수 없습니다: {ex!r}"})); await ws.close(); return
    UPSTREAM_OPEN[model] += 1
    up2 = live = live_cb = task = task2 = st = None

    async def send_json(obj):
        try:
            await ws.send_text(json.dumps(obj, ensure_ascii=False))
        except Exception:
            pass                 # client gone; the store already has it and a resumed client gets it replayed
    try:   # everything after the worker connection, setup included, ends in the finally below
        # fuse=<model>: the same audio also goes to a second worker; each final of the primary is merged with the second
        # model's final for the same utterance by the LAN LLM (real-speech set 2026-12-11: qwen_ko 8.75 % -> 6.00 % CER).
        fuse = q.get("fuse", "")
        up2 = None
        if fuse and fuse != model and fuse in MODELS:
            try:
                up2 = await websockets.connect(f"ws://127.0.0.1:{MODELS[fuse]['port']}/ws", max_size=None, ping_interval=None)
                UPSTREAM_OPEN[fuse] += 1
            except Exception as ex:
                await ws.send_text(json.dumps({"type": "error", "message": f"융합 모델 {fuse} 연결 실패, 단일 모델로 진행: {ex!r}"}))
                up2 = None
        fuse_wait = float(q.get("fuse_wait_ms", 2500)) / 1000.0
        sec = {"finals": [], "cv": asyncio.Condition()}

        async def send_all(data):
            await up.send(data)
            if up2 is not None:
                try:
                    await up2.send(data)
                except Exception:
                    pass
        terms = [t.strip() for t in q.get("terms", "").split(",") if t.strip()][:100]
        if terms:
            await send_all(json.dumps({"type": "terms", "terms": terms}, ensure_ascii=False))
        save = q.get("save") == "1" and not MODELS[model].get("cloud")     # cloud test models: audio is never written
        save_rec = save and not sess          # sessions keep their audio in the session folder instead of results/recordings
        if sess:
            STORE.update_meta(sess, {"fuse": fuse if up2 is not None else None, "terms": terms})
            if offset > 0:
                STORE.append_event(sess, {"type": "reconnect", "source": source, "offset_ms": offset * 1000 // SR,
                                          "t": int(time.time() * 1000)})
            for f in STORE.finals_since(sess, source, offset * 1000 // SR):
                await ws.send_text(json.dumps({"type": "final", **f, "replayed": True}, ensure_ascii=False))
        # diar=1 (needs a session): live speaker labels from the diarization worker, which gets the RAW continuous stream
        # capture gaps (audio the page never got, measured on its audio clock): (stream ms, gap ms), also the ones
        # reported on earlier connections of this source
        cap_gaps = sorted((n["at_ms"], n["gap_ms"]) for n in (STORE.events(sess, "notice") if sess else ())
                          if n.get("source") == source and n.get("gap_ms") and n.get("at_ms") is not None)

        def gap_before(ms, strict=False) -> int:
            """Capture gaps at or before stream position `ms` (strict: before it)."""
            return sum(g for at, g in cap_gaps if (at < ms if strict else at <= ms))

        def wall_at(ms, strict=False) -> int:
            """Wall clock of stream position `ms`: t0 + stream ms + the audio lost before it (session elapsed)."""
            return int(t0_unix + ms + gap_before(ms, strict))

        # seed: where an earlier stream of this source left off (it may have been reaped while the laptop slept)
        live = get_live(sess, source, seed=(STORE.meta(sess).get("diar") or {}).get(source)) \
            if sess and q.get("diar") == "1" else None
        if live is not None:
            live.clients += 1

            def with_unix(d):
                if t0_unix is not None:
                    for k in ("from_ms", "to_ms"):
                        if k in d:          # a span starting where audio was lost starts before that loss
                            d[k.replace("_ms", "_unix_ms")] = wall_at(d[k], strict=k == "from_ms")
                return d

            async def on_live(ev):          # diarizer lost / back / break: shown to the client
                await send_json(with_unix(ev))
            live_cb = on_live
            live.listeners.add(live_cb)
            # a break (span where speaker continuity is unknown) is stored once, as a notice
            live.on_break = lambda b: STORE.append_event(sess, with_unix({
                "type": "notice", "kind": "diar_break", "source": source, "from_ms": b["from_ms"], "to_ms": b["to_ms"],
                "t": int(time.time() * 1000)}))
            if not await live.ensure_diar(f"ws://127.0.0.1:{DIAR['port']}/ws"):
                await send_json({"type": "diar_lost", "source": source})
        gate = {"floor_db": float(q.get("floor_db", FLOOR_DB)), "min_utt_db": float(q.get("min_utt_db", MIN_UTT_DB)),
                "min_voiced_ms": float(q.get("min_voiced_ms", MIN_VOICED_MS)), "max_gain": float(q.get("max_gain", MAX_GAIN)),
                "drop": q.get("gate", "1") != "0", "guard": q.get("guard", "1") != "0"}
        agc = Agc(max_gain=gate["max_gain"]) if q.get("gain", "1") != "0" else None   # gain=0 disables the server-side AGC
        ep = Endpointer(end_ms=int(q.get("end_silence_ms", 700)), agc=agc, floor_db=gate["floor_db"], start_pos=offset,
                        **({"end_steps": SESSION_END_STEPS, "max_utt_s": SESSION_MAX_UTT_S} if sess else {})
                        ) if use_vad else None
        # recordings are saved RAW (before the server gain) so a replay through this gateway is not gained twice
        st = {"recv": offset, "utt_start": offset, "in_utt": False, "t_end": None, "rec_all": [], "rec_utt": [], "saved": None,
              "n_saved": 0, "tag": f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{model}", "verdicts": collections.deque(),
              "n_final": 0, "utts": collections.deque(), "last_commit": 0.0, "last_t": None, "utt_t0": None,
              "utt_audio": [], "last_utt": None, "ending": False, "final_t": None,
              "final_utt": -1, "p_utt": None, "p_seq": 0,     # partial guard: newest final / partial from the worker
              "labels": set(), "done_sent": False,             # speaker-label tasks still running; `done` went out
              "notice_keys": None}

        async def downstream2():
            """Finals of the fusion model, in utterance order (index = utterance number)."""
            try:
                async for m in up2:
                    e = json.loads(m)
                    if e.get("type") == "final":
                        t = e.get("text", "") or ""
                        if gate["guard"] and t:
                            t = guard_text(t, final=True)[0]
                        async with sec["cv"]:
                            sec["finals"].append(t)
                            sec["cv"].notify_all()
            except Exception:
                pass

        async def fuse_final(e):
            idx = st["n_final"]; st["n_final"] += 1
            alt = None
            try:
                async with sec["cv"]:
                    await asyncio.wait_for(sec["cv"].wait_for(lambda: len(sec["finals"]) > idx), timeout=fuse_wait)
                    alt = sec["finals"][idx]
            except asyncio.TimeoutError:
                pass
            info = {"model": fuse, "alt_text": alt, "applied": False}
            if alt and e.get("text") and not e.get("dropped") and alt != e["text"]:
                t0 = time.perf_counter()
                fused = await llm_fuse(e["text"], alt)
                info["llm_ms"] = round(1000 * (time.perf_counter() - t0))
                if fused and 0.5 <= len(fused) / max(1, len(e["text"])) <= 1.6:
                    e["raw_text"] = e.get("raw_text", e["text"])
                    e["text"], info["applied"] = fused, True
            elif alt is None:
                info["note"] = "fusion model final not in time"
            e["fusion"] = info

        def write_wav(name, chunks):
            os.makedirs(REC_DIR, exist_ok=True)
            path = os.path.join(REC_DIR, name)
            sf.write(path, np.concatenate(chunks).astype("<i2"), SR, subtype="PCM_16")
            return os.path.relpath(path, ROOT)

        def commit_pos():
            if st["ending"] and not st["in_utt"] and not st["utts"]:
                return st["recv"]    # stop pressed and every final is in: no pre-roll is needed any more
            pos = ep.commit_pos() if ep is not None else (st["utt_start"] if st["in_utt"] else st["recv"])
            # never past an utterance whose final has not come back: a drop then would lose it (the client drops
            # committed audio, the server drops the upstream connection with the pending final)
            return min(pos, st["utts"][0]["start"]) if st["utts"] else pos

        async def send_commit():
            st["last_commit"] = time.perf_counter()
            try:
                await ws.send_text(json.dumps({"type": "commit", "stream_ms": commit_pos() * 1000 // SR}))
            except Exception:
                pass                 # client gone (a session keeps storing the finals still on their way)

        async def send_done_if_drained():
            """Session client asked to end: `done` once no utterance is open or waiting for its final or its speaker
            label. A last commit first covers every sample received, so the client can tell whether the server got
            all of its audio (the pre-roll an open stream still holds back is not needed any more)."""
            if sess and st["ending"] and not st["in_utt"] and not st["utts"] and not st["labels"] \
                    and not st["done_sent"]:
                st["done_sent"] = True
                await send_commit()          # covers every received sample now (commit_pos)
                await send_json({"type": "done"})

        def store_notice(c):
            """A client notice (input_stall): wall times for display; stream_ms = where the gap sits in the audio
            (no frames came, so the stream did not advance), which orders it among the utterances. gap_ms = audio
            lost there, measured on the page's audio clock (absent: not measured, e.g. stopped during the stall); it
            moves every later utterance by that much. Clients re-send their notices on every connection: one of each
            is kept."""
            try:
                a, b = int(c["from_unix_ms"]), int(c["to_unix_ms"])
                at = int(c["stream_ms"]) if c.get("stream_ms") is not None else None
                if at is not None and at < 0:
                    return
                gap = c.get("gap_ms")
                if gap is not None:
                    if isinstance(gap, bool) or not isinstance(gap, (int, float)) or not 0 <= gap <= MAX_GAP_MS \
                            or at is None:
                        return
                    gap = int(gap)
            except (KeyError, TypeError, ValueError, OverflowError):
                return
            if st["notice_keys"] is None:     # read the stored ones once per connection
                st["notice_keys"] = {(n.get("kind"), n.get("source"), n.get("from_unix_ms"))
                                     for n in STORE.events(sess, "notice")}
            if (c["kind"], source, a) in st["notice_keys"]:
                return
            st["notice_keys"].add((c["kind"], source, a))
            n = {"type": "notice", "kind": c["kind"], "source": source, "from_unix_ms": a, "to_unix_ms": max(a, b),
                 "t": int(time.time() * 1000)}
            if at is not None:
                n["at_ms"] = at
                if t0_unix is not None:
                    n["at_unix_ms"] = wall_at(at, strict=True)  # where the audio stopped: earlier gaps only
            if gap:
                n["gap_ms"] = gap
                cap_gaps.append((at, gap))
                cap_gaps.sort()
            STORE.append_event(sess, n)

        async def label(e, audio, t_sent):
            try:
                await resolve_speaker(e, audio, t_sent)
            except Exception as ex:
                print(f"[gateway] speaker label of {e.get('utt_id')} failed: {ex!r}", flush=True)
            finally:
                st["labels"].discard(asyncio.current_task())
                await send_done_if_drained()

        async def session_final(e) -> bool:
            """Adds the session fields to a final and stores it. False = duplicate of a stored final (do not send)."""
            u = st["utts"].popleft() if st["utts"] else {"start": st["utt_start"], "end": st["recv"], "voiced_t": None,
                                                         "catchup": False}
            s_ms, e_ms = u["start"] * 1000 // SR, u["end"] * 1000 // SR
            e.update({"utt_id": f"{source}-{s_ms}", "source": source, "start_ms": s_ms, "end_ms": e_ms, "catchup": u["catchup"]})
            if t0_unix is not None:
                e["start_unix_ms"], e["end_unix_ms"] = wall_at(s_ms), wall_at(e_ms)
            if gap_before(s_ms):
                e["gap_before_ms"] = gap_before(s_ms)
            st["final_t"] = time.perf_counter()     # final -> label is timed from here (see resolve_speaker)
            e["speech_end_to_final_ms"] = (None if u["catchup"] or u["voiced_t"] is None
                                           else round(1000 * (st["final_t"] - u["voiced_t"]), 1))
            if not words_match(e.get("words"), e.get("text") or ""):
                e.pop("words", None)            # guard / fusion / drop changed the text: the timed words no longer fit
            keep = ("utt_id", "source", "start_ms", "end_ms", "start_unix_ms", "end_unix_ms", "text", "raw_text", "dropped",
                    "guard", "fusion", "speech_end_to_final_ms", "end_to_final_ms", "voiced_db", "voiced_ms", "catchup",
                    "words", "gap_before_ms")
            st["last_utt"] = u
            return STORE.append_final(sess, {k: e[k] for k in keep if k in e})

        async def transcribe_part(pcm):
            r = await http.post(f"http://127.0.0.1:{MODELS[model]['port']}/transcribe", content=pcm.astype("<i2").tobytes(),
                                params={"terms": ",".join(terms)})
            t = (r.json().get("text") or "").strip()
            return guard_text(t, final=True)[0] if gate["guard"] and t else t

        def part_msg(a, b, text, speaker):
            p = {"utt_id": f"{source}-{a}", "source": source, "text": text, "speaker": speaker, "start_ms": a, "end_ms": b}
            if t0_unix is not None:
                p["start_unix_ms"], p["end_unix_ms"] = wall_at(a), wall_at(b)
            return p

        async def send_label(msg, t_sent):
            msg["delay_ms"] = round(1000 * (time.perf_counter() - t_sent))
            STORE.append_event(sess, msg)
            await send_json(msg)

        async def resolve_speaker(e, audio, t_sent):
            """After a final: wait for the timeline, then send `revise` (split at speaker changes) or `speaker` (one
            label, None when unknown). Both are stored as events, with `split` (how: "words" or "retx") and `asr_calls`
            (parts sent back to the ASR worker). A split keeps the final's own words: with SPEAKER_SPLIT "words" it cuts
            at the final's word timestamps; otherwise the parts are re-transcribed only to find where in that text each
            part ends (see server/mvp/split_text.py)."""
            s_ms, e_ms = e["start_ms"], e["end_ms"]
            await live.wait_covered(e_ms, LABEL_WAIT_S)
            tl = live.timeline
            if SPEAKER_SPLIT == "words" and words_match(e.get("words"), e["text"]):
                ps = word_parts(e["words"], s_ms, e_ms, tl, SPLIT_MIN_MS)
                if len(ps) >= 2:
                    await send_label({"type": "revise", "utt_id": e["utt_id"], "split": "words", "asr_calls": 0,
                                      "parts": [part_msg(p["start_ms"], p["end_ms"], p["text"], p["speaker"])
                                                for p in ps]}, t_sent)
                else:
                    await send_label({"type": "speaker", "utt_id": e["utt_id"], "split": "words", "asr_calls": 0,
                                      "speaker": ps[0]["speaker"] or tl.label(s_ms, e_ms)}, t_sent)
                return
            # cloud test models have no /transcribe (and the audio must not go out a second time): majority label only
            cps = tl.change_points(s_ms, e_ms, SPLIT_MIN_MS) \
                if audio is not None and len(audio) and not MODELS[model].get("cloud") else []
            calls = 0
            if cps:
                bounds = [s_ms] + cps + [e_ms]
                spans = list(zip(bounds, bounds[1:]))
                calls = len(spans)
                try:
                    # the worker takes the parts one at a time (~0.35 s per 3 s part on qwen_ko), so the budget grows
                    # with the number of parts; quick turn-taking in a long utterance is where the split matters most
                    texts = await asyncio.wait_for(asyncio.gather(*[
                        transcribe_part(audio[(a - s_ms) * SR // 1000:(b - s_ms) * SR // 1000]) for a, b in spans]),
                        min(SPLIT_MAX_S, SPLIT_TIMEOUT_S + SPLIT_PART_S * len(spans)))
                    spans = [sp for sp, t in zip(spans, texts) if t]      # a part with no speech gets no text
                    pieces = split_text(e["text"], [t for t in texts if t], spans)
                    parts = [part_msg(a, b, t, tl.label(a, b)) for (a, b), t in zip(spans, pieces) if t]
                    if len(parts) >= 2:
                        await send_label({"type": "revise", "utt_id": e["utt_id"], "split": "retx", "asr_calls": calls,
                                          "parts": parts}, t_sent)
                        return
                except Exception as ex:
                    print(f"[gateway] split of {e['utt_id']} into {len(spans)} parts failed, majority label instead: "
                          f"{ex!r}", flush=True)
            await send_label({"type": "speaker", "utt_id": e["utt_id"], "split": "retx", "asr_calls": calls,
                              "speaker": tl.label(s_ms, e_ms)}, t_sent)

        def stale_partial(e) -> bool:
            """A partial of an utterance whose final already came, or older than one already shown (the worker's
            utt / seq; one worker connection per client connection, so both restart with it). Workers that do not
            number their partials are passed through."""
            u, q = e.get("utt"), e.get("seq")
            if not isinstance(u, int):
                return False
            if u <= st["final_utt"] or (u == st["p_utt"] and isinstance(q, int) and q <= st["p_seq"]):
                return True
            st["p_utt"], st["p_seq"] = u, q if isinstance(q, int) else 0
            return False

        async def downstream():
            try:
                async for m in up:
                    e = json.loads(m)
                    if e["type"] == "partial" and stale_partial(e):
                        continue
                    if e["type"] == "final" and isinstance(e.get("utt"), int):
                        st["final_utt"] = max(st["final_utt"], e["utt"])
                    if e["type"] in ("partial", "final"):
                        e["stream_ms"] = int(1000 * st["utt_start"] / SR) + e.get("audio_ms", 0)
                        if gate["guard"] and e.get("text"):
                            clean, notes = guard_text(e["text"], final=e["type"] == "final")
                            if notes:
                                e["raw_text"], e["text"], e["guard"] = e["text"], clean, notes
                                if e["type"] == "partial" and "stable" in e:
                                    e["stable"] = min(e["stable"], len(clean))
                    if e["type"] == "final":
                        v = st["verdicts"].popleft() if st["verdicts"] else None
                        if v:
                            e.update({k: v[k] for k in ("voiced_ms", "voiced_db") if k in v})
                            if v.get("dropped"):
                                e["raw_text"], e["text"], e["dropped"] = e.get("raw_text", e.get("text", "")), "", v["dropped"]
                        if up2 is not None:
                            await fuse_final(e)
                    if e["type"] == "final" and st["t_end"] is not None:
                        e["end_to_final_ms"] = round(1000 * (time.perf_counter() - st["t_end"]), 1)
                        st["t_end"] = None
                    if e["type"] == "ready":
                        e["vad"], e["terms"], e["save"], e["gain"], e["gate"] = use_vad, terms, save, agc is not None, gate
                        e["cloud"] = bool(MODELS[model].get("cloud"))
                        e["fuse"] = fuse if up2 is not None else None
                        if sess:
                            e["session"], e["source"] = sess, source
                    if e["type"] == "final" and st["saved"]:
                        e["saved"], st["saved"] = st["saved"], None
                    if e["type"] == "final" and sess:
                        if not await session_final(e):
                            # already stored (audio re-sent after a reconnect / 다시 보내기): nothing to show, but the
                            # stop still needs its commit and `done`
                            await send_commit()
                            await send_done_if_drained()
                            continue
                    if sess:
                        await send_json(e)
                    else:
                        await ws.send_text(json.dumps(e, ensure_ascii=False))
                    if e["type"] == "final" and sess:
                        await send_commit()
                        if live is not None and (e.get("text") or "").strip():
                            u = st["last_utt"] or {}
                            st["labels"].add(asyncio.create_task(label(dict(e), u.get("audio"), st["final_t"])))
                        await send_done_if_drained()
            except Exception:
                pass

        async def end_utt(end_pos):
            st["in_utt"], st["t_end"] = False, time.perf_counter()
            v = None
            if ep is not None:
                v = ep.stats()
                if gate["drop"]:
                    v["dropped"] = drop_reason(v, gate["min_voiced_ms"], gate["min_utt_db"])
                ep.reset_stats()
            st["verdicts"].append(v)
            # catchup = this utterance's audio arrived much faster than real time (re-sent buffer after a reconnect, file
            # replay): its speech-end -> final time says nothing about live latency.
            wall = (st["last_t"] or 0) - (st["utt_t0"] or 0)
            st["utts"].append({"start": st["utt_start"], "end": end_pos, "catchup": wall < 0.5 * (end_pos - st["utt_start"]) / SR,
                               "voiced_t": ep.last_voiced_t if ep is not None else st["last_t"],
                               "audio": np.concatenate(st["utt_audio"]) if st["utt_audio"] else None})
            st["utt_audio"] = []
            if save_rec and st["rec_utt"]:
                st["n_saved"] += 1
                st["saved"] = write_wav(f"{st['tag']}_u{st['n_saved']}.wav", st["rec_utt"])
            st["rec_utt"] = []
            await send_all(json.dumps({"type": "end"}))

        task = asyncio.create_task(downstream())
        task2 = asyncio.create_task(downstream2()) if up2 is not None else None
        while True:
            m = await ws.receive()
            if m["type"] == "websocket.disconnect":
                break
            if m.get("bytes") is not None:
                pcm = np.frombuffer(m["bytes"], "<i2")
                st["last_t"] = time.perf_counter()
                if save_rec:
                    st["rec_all"].append(pcm)
                if save and sess:
                    STORE.write_audio(sess, source, st["recv"], pcm)
                if live is not None:
                    await live.send_audio(st["recv"], pcm)
                if ep is None:
                    if not st["in_utt"]:
                        st["in_utt"], st["utt_start"], st["utt_t0"] = True, st["recv"], st["last_t"]
                    if save_rec:
                        st["rec_utt"].append(pcm)
                    g = agc.apply(pcm) if agc is not None else pcm
                    if live is not None:
                        st["utt_audio"].append(g.astype("<i2"))
                    await send_all(g.astype("<i2").tobytes())
                else:
                    for kind, data, raw, pos in ep.push(pcm, st["last_t"]):
                        if kind == "start":
                            st["in_utt"], st["utt_start"], st["utt_t0"] = True, ep.utt_start_pos, st["last_t"]
                            await ws.send_text(json.dumps({"type": "speech_start", "stream_ms": int(1000 * st["utt_start"] / SR)}))
                            if save_rec:
                                st["rec_utt"].append(raw.astype("<i2"))
                            if live is not None:
                                st["utt_audio"] = [data.astype("<i2")]
                            await send_all(data.astype("<i2").tobytes())
                        elif kind == "audio":
                            if save_rec:
                                st["rec_utt"].append(raw.astype("<i2"))
                            if live is not None:
                                st["utt_audio"].append(data.astype("<i2"))
                            await send_all(data.astype("<i2").tobytes())
                        else:
                            await ws.send_text(json.dumps({"type": "speech_end", "stream_ms": int(1000 * pos / SR)}))
                            await end_utt(pos)
                st["recv"] += len(pcm)
                if sess and not st["in_utt"] and time.perf_counter() - st["last_commit"] >= 1.0:
                    await send_commit()
                continue
            c = json.loads(m.get("text") or "{}")
            if c.get("type") == "end":
                st["ending"] = True
                if st["in_utt"]:
                    if ep is not None:
                        ep.speech = False; ep.vad.reset()
                    await end_utt(ep.pos if ep is not None else st["recv"])
                else:
                    await ws.send_text(json.dumps({"type": "idle"}))
                    await send_done_if_drained()
            elif c.get("type") == "reset":
                st["in_utt"] = False
                st["verdicts"].clear(); st["utts"].clear()
                if ep is not None:
                    ep.reset_stats()
                await send_all(json.dumps({"type": "reset"}))
            elif c.get("type") == "live":
                pass                     # client finished re-sending its buffer (informational; catchup is measured)
            elif c.get("type") == "gap" and sess:
                g = {"type": "gap", "source": source, "from_ms": int(c.get("from_ms", 0)),
                     "to_ms": int(c.get("to_ms", 0)), "t": int(time.time() * 1000)}
                if t0_unix is not None:          # on the utterances' clock (capture gaps included)
                    g["from_unix_ms"], g["to_unix_ms"] = wall_at(g["from_ms"], strict=True), wall_at(g["to_ms"])
                STORE.append_event(sess, g)
            elif c.get("type") == "notice" and sess and isinstance(c.get("kind"), str) and c["kind"] in CLIENT_NOTICES:
                store_notice(c)
    except WebSocketDisconnect:
        pass
    finally:
        # a meeting's last utterance can still be on its way (a long one takes seconds to finalize): keep the worker
        # connection until its final is stored, even though the client has already gone
        t_drain = time.monotonic() + DRAIN_S
        while (sess and st is not None and st["utts"] and task is not None and not task.done()
               and time.monotonic() < t_drain):
            await asyncio.sleep(0.05)
        if task is not None:
            task.cancel()
        UPSTREAM_OPEN[model] -= 1
        if live is not None:
            live.clients -= 1
            live.last_seen = time.monotonic()
            live.listeners.discard(live_cb)
            try:   # for a stream made after this one is reaped (long sleep): speakers apart, break from here
                STORE.update_meta(sess, {"diar": {**(STORE.meta(sess).get("diar") or {}), source: live.snapshot()}})
            except Exception as ex:
                print(f"[gateway] diar state of {sess} not saved: {ex!r}", flush=True)
        await up.close()
        if up2 is not None:
            UPSTREAM_OPEN[fuse] -= 1
            if task2 is not None:
                task2.cancel()
            try:
                await up2.close()
            except Exception:
                pass
        if st is not None and save_rec and st["rec_all"]:
            try:
                write_wav(f"{st['tag']}_stream.wav", st["rec_all"])
            except Exception:
                pass


app.include_router(make_router(
    STORE, chat=lambda system, user: llm_chat(system, user, max_tokens=3000, timeout=300),
    llm_enabled=lambda: bool(LLM_URL), conns=lambda: dict(UPSTREAM_OPEN)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8003)
    ap.add_argument("--host", default="127.0.0.1", help="keep 127.0.0.1 and publish with `tailscale serve`; there is no auth here")
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", ws_max_size=16 * 2**20)
