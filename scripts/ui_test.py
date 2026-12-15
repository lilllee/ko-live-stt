"""Headless-browser check of the web UI with a fake microphone (a wav file played as the mic input).

  <python with playwright> scripts/ui_test.py --wav some_16k.wav [--url http://127.0.0.1:8003/] [--model nemotron]
Exercises: page load, model list, mic start (getUserMedia + AudioWorklet + resampling), partial/final text,
latency stats, mic stop, re-sending the recording to every running model, JSON export. Saves a phone-sized screenshot.
Chromium only stands in for the layout / JS logic; Safari on a real iPhone still has to be tried by hand.
"""
import argparse, glob, json, os, sys
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--wav", required=True); ap.add_argument("--url", default="http://127.0.0.1:8003/")
ap.add_argument("--model", default=""); ap.add_argument("--seconds", type=float, default=14)
ap.add_argument("--out", default="results/ui_test"); ap.add_argument("--llm", action="store_true", help="also exercise the LLM post-processing panel")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
chrome = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome")))
logs = []
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=chrome[-1] if chrome else None, args=[
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-audio-capture={os.path.abspath(a.wav)}", "--autoplay-policy=no-user-gesture-required"])
    ctx = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True,
                        permissions=["microphone"], accept_downloads=True, ignore_https_errors=False)
    pg = ctx.new_page()
    pg.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
    pg.on("pageerror", lambda e: logs.append(f"PAGEERROR: {e}"))
    pg.goto(a.url); pg.wait_for_function("document.querySelector('#model').options.length > 0", timeout=15000)
    opts = pg.eval_on_selector_all("#model option", "els => els.map(o => [o.value, o.textContent, o.disabled])")
    if a.model:
        pg.select_option("#model", a.model)
    res = {"url": a.url, "models": opts, "selected": pg.input_value("#model"), "kind": pg.inner_text("#kind")}
    if a.llm:
        pg.wait_for_function("document.querySelector('#llmTask').options.length > 0", timeout=15000)
        res["llm_info"] = pg.inner_text("#llmInfo"); pg.check("#llmLive")
    pg.click("#go"); pg.wait_for_timeout(int(a.seconds * 1000))
    res["status_while_recording"] = pg.inner_text("#status"); res["rate"] = pg.inner_text("#rate")
    res["transcript_live"] = pg.inner_text("#transcript")
    pg.screenshot(path=f"{a.out}/recording.png")
    pg.click("#go"); pg.wait_for_timeout(2500)
    res["transcript_after_stop"] = pg.inner_text("#transcript")
    res["stats"] = {k: pg.inner_text("#" + k) for k in ("sLag", "sFirst", "sFinal", "sRtf")}
    res["recinfo"] = pg.inner_text("#recinfo")
    if a.llm:
        pg.wait_for_timeout(4000)
        res["llm_live_lines"] = [t for t in pg.inner_text("#transcript").split("\n") if t.startswith("교정:") or "LLM 교정" in t]
        res["llm_runs"] = {}
        for task in ("cleanup", "summary"):
            pg.select_option("#llmTask", task); pg.click("#llmGo")
            pg.wait_for_function("!document.querySelector('#llmGo').disabled", timeout=120000)
            res["llm_runs"][task] = {"out": pg.inner_text("#llmOut"), "meta": pg.inner_text("#llmMeta")}
    res["cmp_enabled"] = pg.is_enabled("#cmpGo")
    if res["cmp_enabled"]:
        for cb in pg.query_selector_all("#cmpModels input[type=checkbox]"):
            if cb.is_enabled() and not cb.is_checked():
                cb.check()
        pg.click("#cmpGo")
        try:
            pg.wait_for_function("!document.querySelector('#cmpGo').disabled", timeout=240000)
        except Exception as e:
            logs.append(f"compare timeout: {e}")
        res["compare_rows"] = pg.eval_on_selector_all("#cmpTable tbody tr", "rs => rs.map(r => [...r.cells].map(c => c.innerText))")
    try:
        with pg.expect_download(timeout=5000) as d:
            pg.click("#json")
        path = f"{a.out}/export.json"; d.value.save_as(path)
        exp = json.load(open(path)); res["json_export_keys"] = list(exp.keys())
        s0 = exp["sessions"][0] if exp.get("sessions") else {}
        res["capture"] = {k: s0.get(k) for k in ("mic_processing", "resampling", "constraints", "applied", "input_sample_rate")}
        parts = [e for e in s0.get("events", []) if e.get("type") == "partial"]
        res["partials"] = {"n": len(parts), "with_stable": sum(1 for e in parts if e.get("stable")),
                           "sample": [(e["text"][:e["stable"]], e["text"][e["stable"]:]) for e in parts if e.get("stable")][:3]}
    except Exception as e:
        res["json_export_error"] = str(e)[:200]
    pg.screenshot(path=f"{a.out}/final.png", full_page=True)
    res["console"] = logs
    b.close()
json.dump(res, open(f"{a.out}/ui_test.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
