"""Phase-3 task 5: run models over one meeting recording and write the manifest that scripts/meeting_eval.py scores.

  envs/gateway/bin/python scripts/meeting_run.py AUDIO OUT_DIR --models cohere qwen_ko whisper nemotron
      [--modes offline live] [--ref REF.tsv] [--terms TERMS.tsv] [--name NAME] [--split eval] [--speed 1.0]
      [--diar-models cohere] [--max-s 28] [--gateway ws://127.0.0.1:8003/ws] [--save-audio]

offline  the recording goes through the gateway's input chain offline (server/gateway.py Agc gain, Silero VAD, level
         floor), is cut at pauses into chunks of <= --max-s s (scripts/retx_eval.segments), and once more at the longest
         pause within 3 s of every 60 s scoring-window edge of meeting_eval (so a chunk reaches at most 3 s into the
         next window); each chunk goes to the model worker's POST /transcribe, one at a time.
live     the recording is streamed through the gateway /ws as a new MVP session per model (scripts/stream_client.run:
         real time x --speed, reconnects; diar=1 for --diar-models); the session's stored finals with their speaker
         labels are the hypothesis.
Written to OUT_DIR: hyp_<model>_<mode>.json ([{start_ms, end_ms, text, speaker}]), manifest.json (one entry per model
and mode, absolute paths) and run.json (timings, sessions, errors; a model that fails is skipped, the rest go on).
OUT_DIR must not hold an earlier manifest.json. Defaults: --ref = ref.tsv next to AUDIO (it may be written later),
--terms = terms.tsv next to AUDIO if it exists, --name = AUDIO's folder name. Any media file works (PyAV decode).
Workers and the gateway are shared: run outside load tests. Everything stays on this machine (localhost only);
--save-audio also keeps the streamed audio in the session folder (purged after 14 days like MVP sessions).
"""
import argparse
import asyncio
import json
import os
import sys
import time
import uuid

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SR, FRAME = 16000, 512    # Silero frame (32 ms), as in server/gateway.py
WIN_S = 60.0              # scripts/meeting_eval.py WIN_MS


def speech_probs(audio: np.ndarray):
    """(per-frame speech probability, gained audio) through the live input chain: Agc gain frame by frame, Silero on
    the gained frame, probability 0 where the raw frame is below the level floor (hiss)."""
    from server.gateway import FLOOR_DB, Agc, SileroVAD, rms_db
    agc, vad, probs, gained = Agc(), SileroVAD(), [], []
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        raw = audio[i:i + FRAME]
        g = agc.apply(raw)
        gained.append(g)
        probs.append(vad.prob(g.astype(np.float32) / 32768.0) if rms_db(raw) >= FLOOR_DB else 0.0)
    return np.array(probs), (np.concatenate(gained) if gained else np.zeros(0, "<i2"))


def grid_cuts(probs: np.ndarray, win_s=WIN_S, search_s=3.0) -> list:
    """A frame index near every multiple of win_s: the middle of the longest pause (< 0.35) within search_s of it,
    else the least speech-like frame (the nearest of equals)."""
    fps, out = SR / FRAME, []
    for b in (int(k * win_s * fps) for k in range(1, int(len(probs) / fps // win_s) + 1)):
        lo, hi = max(0, b - int(search_s * fps)), min(len(probs), b + int(search_s * fps))
        if hi <= lo:
            continue
        best, run, i = None, 0, lo
        while i < hi:
            j = i
            while j < hi and probs[j] < 0.35:
                j += 1
            if j - i > run:
                best, run = (i + j) // 2, j - i
            i = max(j, i + 1)
        out.append(best if best is not None else min(range(lo, hi), key=lambda f: (probs[f], abs(f - b))))
    return out


def chunk_spans(probs: np.ndarray, max_s=28.0, win_s=WIN_S) -> list:
    """[(start_sample, end_sample)]: scripts/retx_eval.segments on each block between grid_cuts."""
    from scripts.retx_eval import segments
    edges = [0] + grid_cuts(probs, win_s) + [len(probs)]
    return [(a + c0 * FRAME, b + c0 * FRAME)
            for c0, c1 in zip(edges, edges[1:]) for a, b in segments(probs[c0:c1], max_s)]


def run_offline(audio: np.ndarray, url: str, max_s=28.0, timeout=300.0) -> list:
    """Hypothesis rows of one model: every chunk POSTed to url (a worker's /transcribe), empty texts dropped."""
    import httpx
    probs, gained = speech_probs(audio)
    rows = []
    with httpx.Client(timeout=timeout) as http:
        for a, b in chunk_spans(probs, max_s):
            r = http.post(url, content=gained[a:b].astype("<i2").tobytes())
            r.raise_for_status()
            text = (r.json().get("text") or "").strip()
            if text:
                rows.append({"start_ms": a * 1000 // SR, "end_ms": b * 1000 // SR, "text": text, "speaker": None})
    return rows


def session_rows(sessions_dir: str, sid: str) -> list:
    from server.mvp.store import SessionStore
    return [{"start_ms": u["start_ms"], "end_ms": u["end_ms"], "text": u["text"], "speaker": u.get("speaker")}
            for u in SessionStore(sessions_dir).utterances(sid)]


async def stream_live(audio, gw_url, model, sessions_dir, diar, speed=1.0, tail_s=60.0, save=False):
    """(hypothesis rows, stream summary) of one model streamed as a new MVP session."""
    from scripts.stream_client import run
    sid = str(uuid.uuid4())
    limit = len(audio) / SR / speed * 1.5 + tail_s + 120         # the client reconnects forever on a dead worker
    r = await asyncio.wait_for(run(audio, url=gw_url, model=model, source="mic", session=sid, diar=diar, speed=speed,
                                   save=save, tail_s=tail_s), limit)
    info = {k: r[k] for k in ("session", "n_finals", "reconnects", "n_revise", "speech_end_to_final_ms",
                              "label_delay_ms", "final_integrity")}
    return session_rows(sessions_dir, sid), info


def write_rows(out_dir, model, mode, rows) -> str:
    p = os.path.abspath(os.path.join(out_dir, f"hyp_{model}_{mode}.json"))
    with open(p, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    return p


def entry(name, split, ref, terms, model, mode, hyp, session=None) -> dict:
    """One manifest entry of scripts/meeting_eval.py."""
    e = {"name": name, "split": split, "ref": ref, "model": model, "mode": mode, "hyp_rows": hyp}
    if terms:
        e["terms"] = terms
    if session:
        e["session"] = session
    return e


def parse_args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("out")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", choices=["offline", "live"], default=["offline", "live"])
    ap.add_argument("--ref")
    ap.add_argument("--terms")
    ap.add_argument("--name")
    ap.add_argument("--split", choices=["eval", "tune"], default="eval")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--diar-models", nargs="*", default=["cohere"])
    ap.add_argument("--max-s", type=float, default=28.0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--gateway", default="ws://127.0.0.1:8003/ws")
    ap.add_argument("--sessions-dir",
                    default=os.environ.get("STT_SESSIONS_DIR") or os.path.join(ROOT, "results", "sessions"))
    ap.add_argument("--tail", type=float, default=60.0, help="max seconds to wait for the last finals after the end")
    ap.add_argument("--save-audio", action="store_true")
    a = ap.parse_args(argv)
    if a.terms and not os.path.exists(a.terms):
        ap.error(f"--terms {a.terms}: 파일이 없습니다")
    folder = os.path.dirname(os.path.abspath(a.audio))
    a.name = a.name or os.path.basename(folder)
    a.ref = os.path.abspath(a.ref or os.path.join(folder, "ref.tsv"))
    t = a.terms or os.path.join(folder, "terms.tsv")
    a.terms = os.path.abspath(t) if (a.terms or os.path.exists(t)) else None
    return a


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    if os.path.exists(os.path.join(a.out, "manifest.json")):
        sys.exit(f"{a.out}에 이전 실행(manifest.json)이 있습니다. 덮어쓰지 않으니 새 폴더를 지정하세요.")
    import httpx
    from common.registry import MODELS
    from scripts.stream_client import decode
    os.makedirs(a.out, exist_ok=True)
    audio = decode(a.audio)
    man, runs = [], []
    log = {"audio": os.path.abspath(a.audio), "audio_s": round(len(audio) / SR, 1), "name": a.name, "runs": runs}
    if not os.path.exists(a.ref):
        print(f"[meeting_run] 정답 전사 {a.ref}가 아직 없습니다. 점수는 전사를 넣은 뒤에 냅니다.", flush=True)
    for mode in a.modes:
        for model in a.models:
            t0, rec = time.time(), {"model": model, "mode": mode}
            print(f"[meeting_run] {model} {mode} ...", flush=True)
            try:
                if model not in MODELS:
                    raise KeyError(f"unknown model {model}")
                base = f"http://{a.host}:{MODELS[model]['port']}"
                httpx.get(f"{base}/info", timeout=5).raise_for_status()
                if mode == "offline":
                    rows = run_offline(audio, f"{base}/transcribe", a.max_s)
                else:
                    rows, info = asyncio.run(stream_live(audio, a.gateway, model, a.sessions_dir,
                                                         model in a.diar_models, a.speed, a.tail, a.save_audio))
                    rec.update(info)
                hyp = write_rows(a.out, model, mode, rows)
                man.append(entry(a.name, a.split, a.ref, a.terms, model, mode, hyp, rec.get("session")))
                rec["rows"] = len(rows)
            except Exception as ex:
                rec["error"] = repr(ex)[:500]
                print(f"[meeting_run] {model} {mode} 실패: {rec['error']}", flush=True)
            rec["seconds"] = round(time.time() - t0, 1)
            runs.append(rec)
            for name, obj in (("manifest.json", man), ("run.json", log)):
                with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
                    json.dump(obj, f, ensure_ascii=False, indent=1)
    print(json.dumps({"manifest": os.path.join(a.out, "manifest.json"),
                      "runs": [{k: r.get(k) for k in ("model", "mode", "rows", "seconds", "error")} for r in runs]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
