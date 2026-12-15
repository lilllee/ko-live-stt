"""Headless check of the MVP meeting page (/) with a fake microphone (a WAV played as the mic, looped by Chromium).

  envs/gateway/bin/python scripts/mvp_ui_test.py --wav eval_media/ui_two_speakers.wav [--url http://127.0.0.1:8003/]
Checks: page load, meeting start, finals with speaker labels, forced socket drop -> "재연결 중" -> recovered,
stop -> summary (if the LAN LLM is configured), the session in "지난 회의". Screenshots in results/mvp_ui_test/.
Chromium stands in for layout / JS logic only; Safari on an iPhone and a real laptop mic must still be tried by hand."""
import argparse
import glob
import json
import os
import sys

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--wav", required=True)
ap.add_argument("--url", default="http://127.0.0.1:8003/")
ap.add_argument("--seconds", type=float, default=16)
ap.add_argument("--out", default="results/mvp_ui_test")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
chrome = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome")))
logs, res, ok = [], {}, {}
UTT = "#transcript .utt:not(.partial):not(.note)"
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=chrome[-1] if chrome else None, args=[
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-audio-capture={os.path.abspath(a.wav)}", "--autoplay-policy=no-user-gesture-required"])
    ctx = b.new_context(viewport={"width": 1280, "height": 900}, permissions=["microphone"])
    pg = ctx.new_page()
    pg.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
    pg.on("pageerror", lambda e: logs.append(f"PAGEERROR: {e}"))
    pg.goto(a.url)
    pg.wait_for_function("document.querySelector('#model').options.length > 0", timeout=15000)
    res["model"] = pg.input_value("#model")
    # default model: cohere (lower CER than qwen_ko on 3 human-subtitled videos, 2026-12-11) when its worker is up
    ups = [m["name"] for m in pg.evaluate("fetch('/api/models').then(r => r.json())") if m.get("up")]
    ok["default_model"] = res["model"] == ("cohere" if "cohere" in ups else "qwen_ko" if "qwen_ko" in ups else res["model"])
    ok["notice"] = "tailnet 구성원 모두가 볼 수 있습니다" in pg.inner_text("body")
    pg.click("#go")
    pg.wait_for_timeout(int(a.seconds * 1000))
    res["sid"] = pg.evaluate("window.__mvp.sid")
    res["live"] = pg.inner_text("#transcript")
    n_utts = pg.locator(UTT).count()
    whos = pg.eval_on_selector_all(UTT + " .who", "els => els.map(e => e.textContent)")
    ok["finals>=2"] = n_utts >= 2
    ok["speaker_label"] = any(w.startswith("화자") for w in whos)
    ok["rec_flag"] = pg.is_visible("#recFlag")
    pg.screenshot(path=f"{a.out}/live.png", full_page=True)
    pg.evaluate("window.__mvp.streams.mic.dropForTest()")
    pg.wait_for_timeout(200)
    res["status_after_drop"] = pg.inner_text("#status")
    ok["reconnecting_shown"] = "재연결 중" in res["status_after_drop"]
    pg.wait_for_function("document.querySelector('#status').textContent.includes('연결: 정상')", timeout=15000)
    ok["recovered"] = True
    try:                                     # the looped WAV has a final every ~5-8 s of stream time
        pg.wait_for_function(f"document.querySelectorAll('{UTT}').length > {n_utts}", timeout=25000)
        ok["kept_transcribing"] = True
    except Exception:
        ok["kept_transcribing"] = False
    pg.click("#go")
    llm = pg.evaluate("fetch('/api/mvp/status').then(r => r.json()).then(j => j.llm)")
    if llm:
        pg.wait_for_function("document.querySelector('#summary').textContent.length > 0", timeout=120000)
        res["summary"] = pg.inner_text("#summary")
        ok["summary"] = "요약" in res["summary"]
    pg.screenshot(path=f"{a.out}/after_stop.png", full_page=True)
    ids = pg.eval_on_selector_all(UTT, "els => els.map(e => e.dataset.id)")
    ok["no_duplicate_ids"] = len(ids) == len(set(ids))
    # a new meeting started right after the button comes back must keep its microphone (the previous meeting's
    # delayed AudioContext close must not hit the new one)
    pg.wait_for_function("!document.querySelector('#go').disabled", timeout=15000)
    pg.click("#go")
    pg.wait_for_timeout(5000)
    res["restart"] = pg.evaluate("({state: window.__mvp.ctx.state, pcm_age_ms: Date.now() - window.__mvp.lastPcm})")
    ok["restart_keeps_mic"] = res["restart"]["state"] == "running" and res["restart"]["pcm_age_ms"] < 1000
    pg.click("#go")
    pg.wait_for_function("!document.querySelector('#go').disabled", timeout=15000)
    pg.goto(a.url + "#/sessions")
    pg.wait_for_selector("#sessions .sess", timeout=10000)
    ok["in_history"] = any(res["sid"] in h for h in pg.eval_on_selector_all("#sessions .sess", "els => els.map(e => e.href)"))
    pg.click(f"#sessions .sess[href*='{res['sid']}']")
    pg.wait_for_function("document.querySelectorAll('#detailUtts .utt').length > 0", timeout=10000)
    pg.screenshot(path=f"{a.out}/history.png", full_page=True)
    b.close()
res["checks"] = ok
res["page_errors"] = [l for l in logs if l.startswith("PAGEERROR") or l.startswith("error")]
print(json.dumps(res, ensure_ascii=False, indent=1))
passed = all(ok.values()) and not res["page_errors"]
print("PASS" if passed else "FAIL")
sys.exit(0 if passed else 1)
