"""Cloud reference benchmark: Deepgram nova-3 and AssemblyAI STT-3.7 realtime on the PUBLIC evaluation clips.

  envs/gateway/bin/python scripts/cloud_ref.py run OUT_DIR --providers deepgram,assembly [--clips lz,l7,yeai]
                                                  [--reps 1] [--max-s 0] [--diarize] [--speed 1.0] [--max-minutes 120]
  envs/analysis/bin/python scripts/cloud_ref.py summary OUT_DIR          (kocer needs the analysis env)

This is a MEASUREMENT of where the on-device pipeline stands against commercial APIs. It is not a product path: the
project rule stays that meeting audio never leaves the machine. Only the three public YouTube evaluation clips
(results/missing_analysis/config.json, human subtitles as reference) may be sent; anything under results/sessions or
outside the allow-list is refused (allowed_audio). Every run appends what was sent to OUT_DIR/ledger.jsonl and a cap on
audio minutes per provider per run (--max-minutes) is checked before each clip. API keys come from the .env file next
to the project (DEEPGRAM, ASSEMBLY); they are never printed or written. Deepgram is called with mip_opt_out=true.

Audio is streamed as 100 ms PCM16 frames paced at real time (--speed), so partial intervals and end->final latencies
are comparable with the phase-3 load test: end->final = wall time the final arrived - wall time the frame holding the
final's last audio sample was handed to the socket. Raw server messages are kept per run.
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from urllib.parse import urlencode

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.sub_cer import parse_subs, score_text  # noqa: E402

ENV_FILE = os.path.join(os.path.dirname(ROOT), ".env")
CLIP_CFG = os.path.join(ROOT, "results", "missing_analysis", "config.json")
SR, FRAME_MS = 16000, 100
PROVIDERS = ("deepgram", "assembly")
PRICE_USD_PER_H = {"deepgram": 0.0048 * 60, "assembly": 0.30}        # list prices read 2026-12-14 (deepgram promo)
DIAR_USD_PER_H = {"deepgram": 0.002 * 60, "assembly": 0.12}


def pct(xs, q):
    """Same as scripts.stream_client.pct (q as a fraction; None when empty), without importing websockets."""
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q * len(s)))], 1)


class Refused(Exception):
    """Something the rules of this project do not allow (audio outside the allow-list, over the budget cap)."""


# ---- keys, allow-list, ledger

def load_env(path=ENV_FILE) -> dict:
    """KEY=VALUE lines of a .env file (export prefix and quotes allowed). Not put into os.environ."""
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.replace("export ", "", 1).strip()
            out[k] = v.strip().strip("'\"")
    return out


def redact(secret: str) -> str:
    return f"{secret[:2]}…({len(secret)})"


def clips() -> dict:
    with open(CLIP_CFG) as f:
        return {c["name"]: c for c in json.load(f)}


def allowed_audio(path: str) -> str:
    """The absolute path if it is one of the public evaluation clips; Refused otherwise (never session recordings)."""
    p = os.path.realpath(path)
    allow = {os.path.realpath(os.path.join(ROOT, c["wav"])) for c in clips().values()}
    if p not in allow or os.path.realpath(os.path.join(ROOT, "results", "sessions")) in p:
        raise Refused(f"not a public evaluation clip: {path}")
    return p


class Ledger:
    """Audio seconds sent per provider, appended to a jsonl file; reserve() refuses past max_minutes per run."""

    def __init__(self, path, max_minutes=120.0):
        self.path, self.max_s, self.used = path, max_minutes * 60, {}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def reserve(self, provider, audio_s):
        if self.used.get(provider, 0.0) + audio_s > self.max_s + 1e-9:
            raise Refused(f"{provider}: {self.used.get(provider, 0.0) + audio_s:.0f} s would pass the cap of "
                          f"{self.max_s:.0f} s audio per provider per run")
        self.used[provider] = self.used.get(provider, 0.0) + audio_s

    def record(self, provider, audio_s, session_s, run):
        with open(self.path, "a") as f:
            f.write(json.dumps({"provider": provider, "audio_s": audio_s, "session_s": session_s, "run": run,
                                "at": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


# ---- provider messages -> events {kind, t, text, start_ms, end_ms, words}

def deepgram_event(msg: dict, t_recv: float):
    if msg.get("type") != "Results":
        return None
    alt = (msg.get("channel") or {}).get("alternatives") or [{}]
    text = (alt[0].get("transcript") or "").strip()
    if not text:
        return None
    s = float(msg.get("start", 0.0))
    return {"kind": "final" if msg.get("is_final") else "partial", "t": t_recv, "text": text,
            "start_ms": round(1000 * s), "end_ms": round(1000 * (s + float(msg.get("duration", 0.0)))),
            "words": [{"text": w.get("word", ""), "start_ms": round(1000 * w["start"]), "end_ms": round(1000 * w["end"]),
                       "speaker": w.get("speaker")} for w in alt[0].get("words") or []],
            "speech_final": bool(msg.get("speech_final"))}


def assembly_event(msg: dict, t_recv: float):
    if msg.get("type") != "Turn":
        return None
    text = (msg.get("transcript") or "").strip()
    words = msg.get("words") or []
    if not text and not words:
        return None
    final = bool(msg.get("end_of_turn")) and bool(msg.get("turn_is_formatted"))
    return {"kind": "final" if final else "partial", "t": t_recv, "text": text,
            "start_ms": words[0]["start"] if words else None, "end_ms": words[-1]["end"] if words else None,
            "words": [{"text": w.get("text", ""), "start_ms": w["start"], "end_ms": w["end"], "speaker": w.get("speaker")}
                      for w in words], "turn_order": msg.get("turn_order")}


# ---- latency

def wall_of(audio_ms, sent) -> float:
    """Wall time the frame holding audio position audio_ms was handed to the socket (sent: [(frame start ms, wall)])."""
    for p, w in sent:
        if p + FRAME_MS >= audio_ms:               # the frame whose last sample completes audio_ms
            return w
    return sent[-1][1]


def latencies(events, sent) -> dict:
    fin = [e for e in events if e["kind"] == "final" and e.get("end_ms") is not None]
    e2f = [round(1000 * (e["t"] - wall_of(e["end_ms"], sent))) for e in fin]
    ts = sorted(e["t"] for e in events)
    gaps = [round(1000 * (b - a)) for a, b in zip(ts, ts[1:])]
    return {"final_e2f_ms": e2f, "gaps_ms": gaps, "stalls_3s": sum(g >= 3000 for g in gaps)}


# ---- streaming

async def _pace(ws, audio: np.ndarray, speed: float, sent: list):
    n = SR * FRAME_MS // 1000
    t0 = time.perf_counter()
    for i in range(0, len(audio), n):
        target = t0 + (i / SR) / speed
        d = target - time.perf_counter()
        if d > 0:
            await asyncio.sleep(d)
        sent.append((round(1000 * i / SR), time.time()))
        await ws.send(audio[i:i + n].tobytes())


async def stream(provider: str, key: str, audio: np.ndarray, diarize: bool, speed: float) -> dict:
    import websockets
    sent, raw, events = [], [], []
    if provider == "deepgram":
        q = {"model": "nova-3", "language": "ko", "encoding": "linear16", "sample_rate": SR, "channels": 1,
             "interim_results": "true", "smart_format": "true", "punctuate": "true", "mip_opt_out": "true"}
        if diarize:
            q["diarize"] = "true"
        url, headers = "wss://api.deepgram.com/v1/listen?" + urlencode(q), {"Authorization": f"Token {key}"}
        close, done, to_event = {"type": "CloseStream"}, lambda m: m.get("type") == "Metadata", deepgram_event
    else:
        q = {"sample_rate": SR, "encoding": "pcm_s16le", "speech_model": "assemblyai-stt-3-7-realtime",
             "language_codes": "ko", "format_turns": "true"}
        if diarize:
            q["speaker_labels"] = "true"
        url, headers = "wss://streaming.assemblyai.com/v3/ws?" + urlencode(q), {"Authorization": key}
        close, done, to_event = {"type": "Terminate"}, lambda m: m.get("type") == "Termination", assembly_event
    t_open = time.time()
    async with websockets.connect(url, additional_headers=headers, max_size=None) as ws:
        async def reader():
            async for m in ws:
                t = time.time()
                msg = json.loads(m)
                raw.append({"t": t, "msg": msg})
                ev = to_event(msg, t)
                if ev:
                    events.append(ev)
                if done(msg):
                    return
        rd = asyncio.create_task(reader())
        await _pace(ws, audio, speed, sent)
        await ws.send(json.dumps(close))
        try:
            await asyncio.wait_for(rd, 60)
        except asyncio.TimeoutError:
            raw.append({"t": time.time(), "msg": {"type": "_local", "note": "no end-of-stream message within 60 s"}})
    return {"url_params": q, "sent": sent, "events": events, "raw": raw, "audio_s": round(len(audio) / SR, 3),
            "session_s": round(time.time() - t_open, 3)}


# ---- scoring

def score_run(run: dict) -> dict:
    with open(run["vtt"], encoding="utf-8-sig") as f:
        cues = parse_subs(f.read(), run["from_s"], run["to_s"])
    ref = " ".join(c["text"] for c in cues)
    fin = [e for e in run["events"] if e["kind"] == "final"]
    hyp = " ".join(e["text"] for e in fin)
    out = {**score_text(ref, hyp), "finals": len(fin), "partials": sum(e["kind"] == "partial" for e in run["events"])}
    lat = latencies(run["events"], run["sent"])
    out["e2f_p50_p95_p99_max"] = [pct(lat["final_e2f_ms"], p) or 0 for p in (0.5, 0.95, 0.99)] + [max(lat["final_e2f_ms"] or [0])]
    out["gap_p50_p95_max"] = [pct(lat["gaps_ms"], 0.5) or 0, pct(lat["gaps_ms"], 0.95) or 0, max(lat["gaps_ms"] or [0])]
    out["stalls_3s"] = lat["stalls_3s"]
    try:
        from scripts.meeting_eval import kocer_pair, windows
        rrows = [{"start_ms": round(1000 * (c["start_s"] - run["from_s"])), "end_ms": round(1000 * (c["end_s"] - run["from_s"])),
                  "text": c["text"]} for c in cues]
        # one row per timed word (a provider turn can run over a minute, so a final's midpoint would put it all in one
        # window); finals without word times fall back to one row
        hrows = [{"start_ms": w["start_ms"], "end_ms": w["end_ms"], "text": w["text"]} for e in fin for w in e["words"]] or \
                [{"start_ms": e["start_ms"] or 0, "end_ms": e["end_ms"] or 0, "text": e["text"]} for e in fin]
        out.update(kocer_pair(windows(rrows, hrows)))
    except ImportError:
        out["kocer"] = None                              # analysis env only
    return out


def summary(out_dir: str) -> str:
    rows = []
    for fn in sorted(os.listdir(os.path.join(out_dir, "runs"))):
        with open(os.path.join(out_dir, "runs", fn)) as f:
            run = json.load(f)
        rows.append({"run": fn[:-5], "provider": run["provider"], "clip": run["clip"], **score_run(run),
                     "audio_s": run["audio_s"], "session_s": run["session_s"]})
    lines = ["| 실행 | 서비스 | 클립 | CER % | kocer % | 간투어 제외 % | 확정 수 | 끝→확정 p50/p95/p99/최대 ms | 메시지 간격 p50/p95/최대 ms | 3초+ 공백 | 오디오 s / 세션 s |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['provider']} | {r['clip']} | {r['cer']} | {r.get('kocer')} | {r.get('kocer_fillers')} | "
                     f"{r['finals']} | {' / '.join(str(round(x)) for x in r['e2f_p50_p95_p99_max'])} | "
                     f"{' / '.join(str(round(x)) for x in r['gap_p50_p95_max'])} | {r['stalls_3s']} | {r['audio_s']} / {r['session_s']} |")
    pooled = {}
    for r in rows:
        p = pooled.setdefault(r["provider"], {"errors": 0, "ref": 0, "audio_s": 0.0, "session_s": 0.0})
        p["errors"] += r["errors"]; p["ref"] += r["ref_chars"]; p["audio_s"] += r["audio_s"]; p["session_s"] += r["session_s"]
    lines += ["", "| 서비스 | 합산 CER % | 보낸 오디오 분 | 세션 분 | 추정 비용 USD (정가) |", "|---|---|---|---|---|"]
    for k, p in pooled.items():
        billed_h = (p["session_s"] if k == "assembly" else p["audio_s"]) / 3600
        lines.append(f"| {k} | {round(100 * p['errors'] / max(p['ref'], 1), 2)} | {p['audio_s'] / 60:.1f} | "
                     f"{p['session_s'] / 60:.1f} | {billed_h * PRICE_USD_PER_H[k]:.3f} |")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(text)
    return text


# ---- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "summary"))
    ap.add_argument("out")
    ap.add_argument("--providers", default="deepgram,assembly")
    ap.add_argument("--clips", default="lz,l7,yeai")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-s", type=float, default=0, help="send only the first N seconds of each clip (0 = whole clip)")
    ap.add_argument("--diarize", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--max-minutes", type=float, default=120.0, help="cap on audio minutes per provider in this run")
    ap.add_argument("--env", default=ENV_FILE)
    a = ap.parse_args()
    if a.cmd == "summary":
        print(summary(a.out))
        return
    keys = load_env(a.env)
    cfg = clips()
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    led = Ledger(os.path.join(a.out, "ledger.jsonl"), a.max_minutes)
    with open(os.path.join(a.out, "config.json"), "a") as f:
        f.write(json.dumps({"argv": sys.argv, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "keys": {k: redact(v) for k, v in keys.items()},
                            "prices_usd_per_h": PRICE_USD_PER_H}, ensure_ascii=False) + "\n")
    for rep in range(1, a.reps + 1):
        for prov in a.providers.split(","):
            key = keys[{"deepgram": "DEEPGRAM", "assembly": "ASSEMBLY"}[prov]]
            for name in a.clips.split(","):
                c = cfg[name]
                path = os.path.join(a.out, "runs", f"{prov}_{name}_r{rep}.json")
                if os.path.exists(path):
                    continue
                audio, sr = sf.read(allowed_audio(os.path.join(ROOT, c["wav"])), dtype="int16")
                assert sr == SR and audio.ndim == 1
                if a.max_s:
                    audio = audio[:int(a.max_s * SR)]
                led.reserve(prov, len(audio) / SR)
                print(f"== {time.strftime('%H:%M:%S')} {prov} {name} rep={rep} {len(audio) / SR:.0f} s", flush=True)
                res = asyncio.run(stream(prov, key, audio, a.diarize, a.speed))
                led.record(prov, res["audio_s"], res["session_s"], os.path.basename(path)[:-5])
                run = {"provider": prov, "clip": name, "rep": rep, "vtt": os.path.join(ROOT, c["vtt"]), "from_s": c["from_s"],
                       "to_s": c["from_s"] + (a.max_s or (c["to_s"] - c["from_s"])), "diarize": a.diarize, "speed": a.speed, **res}
                with open(path, "w") as f:
                    json.dump(run, f, ensure_ascii=False)
                sc = score_run(run)
                print(f"   finals {sc['finals']} CER {sc['cer']} e2f p50/p95 {sc['e2f_p50_p95_p99_max'][:2]} "
                      f"session {res['session_s']} s", flush=True)


if __name__ == "__main__":
    main()
