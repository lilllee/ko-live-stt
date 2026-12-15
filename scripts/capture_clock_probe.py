"""Can the meeting page tell a browser hiccup from audio it never captured? (phase 3, timeline question)

Headless Chromium with a fake microphone (a wav file). An AudioWorklet posts, per 128-frame block, the audio clock
(currentFrame) and how many input samples it saw; the page records each message's arrival (performance.now()).
Scenarios, each after a few seconds of normal capture:
  block    main thread busy for 4 s (a slow page / GC / heavy tab): messages queue up and arrive in a burst
  suspend  AudioContext suspended for 5 s, then resumed (what a sleeping laptop / interrupted iOS session looks like)
  ended    the microphone track is stopped (device unplugged)
For each, the wall gap between messages, the audio-clock advance and the samples delivered around the event.

  envs/gateway/bin/python scripts/capture_clock_probe.py --wav CLIP.wav OUT_DIR [--url http://127.0.0.1:8003/] [--page]
Needs the gateway only to serve a localhost page (a secure context for getUserMedia / AudioWorklet); nothing is sent.
--page runs the same scenarios through the meeting page's own capture.js + CaptureClock (from --url's
/static/mvp/), recording the gaps it reports: none expected for block / ended, one of about 5 s for suspend."""
import argparse
import glob
import json
import os

from playwright.sync_api import sync_playwright

JS_SETUP = """async () => {
  const ctx = new AudioContext();
  const code = `class P extends AudioWorkletProcessor{process(i){const c=i[0]&&i[0][0];` +
    `this.port.postMessage({f:currentFrame,n:c?c.length:0});return true}}registerProcessor("p",P)`;
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([code], {type: "application/javascript"})));
  const s = await navigator.mediaDevices.getUserMedia({audio: true});
  const node = new AudioWorkletNode(ctx, "p");
  ctx.createMediaStreamSource(s).connect(node);
  window.__log = [];
  node.port.onmessage = (e) => window.__log.push([performance.now(), e.data.f, e.data.n]);
  window.__ctx = ctx; window.__stream = s;
  await ctx.resume();
  return ctx.sampleRate;
}"""


def analyse(log, sr, t_event, t_after):
    """Messages around [t_event, t_after] (performance.now ms): the largest wall gap between consecutive messages,
    the audio clock advance and the samples delivered over the whole window, and the wall time it spans."""
    win = [m for m in log if t_event - 1000 <= m[0] <= t_after + 1500]
    if len(win) < 2:
        return {"messages": len(win)}
    gaps = [(b[0] - a[0], a, b) for a, b in zip(win, win[1:])]
    g, a, b = max(gaps, key=lambda x: x[0])
    wall = win[-1][0] - win[0][0]
    audio = (win[-1][1] - win[0][1]) / sr * 1000
    samples = sum(m[2] for m in win[1:]) / sr * 1000
    # the audio clock against the wall clock: offset = arrival - audio time; its minimum before vs after the event
    off = [m[0] - m[1] / sr * 1000 for m in win]
    pre = [o for m, o in zip(win, off) if m[0] < t_event]
    post = [o for m, o in zip(win, off) if m[0] > t_after + 500]
    return {"messages": len(win), "max_wall_gap_ms": round(g, 1),
            "audio_advance_in_that_gap_ms": round((b[1] - a[1]) / sr * 1000, 1),
            "window_wall_ms": round(wall, 1), "window_audio_clock_ms": round(audio, 1),
            "window_samples_ms": round(samples, 1),
            "offset_base_shift_ms": round(min(post) - min(pre), 1) if pre and post else None,
            "zero_sample_messages": sum(1 for m in win if m[2] == 0)}


JS_PAGE = """async (base) => {
  const cap = await import(base + "static/mvp/capture.js"), st = await import(base + "static/mvp/stream.js");
  const ctx = cap.makeCtx(); await ctx.resume();
  const s = await navigator.mediaDevices.getUserMedia({audio: cap.micConstraints()});
  const clock = new st.CaptureClock({sr: ctx.sampleRate});
  window.__events = []; window.__pcm = 0; window.__ended = 0; window.__lag = 0;
  s.getAudioTracks()[0].addEventListener("ended", () => { window.__ended++; });
  await cap.capture(ctx, s, (pcm) => { window.__pcm += pcm.length; }, null,
    (t, f, n) => { window.__lag = Math.max(window.__lag, Date.now() - t);   // arrival after the audio-thread stamp
                   const e = clock.push(t, f, n); if (e) window.__events.push({...e, t: performance.now()}); });
  window.__log = []; window.__ctx = ctx; window.__stream = s;
  return ctx.sampleRate;
}"""


def scenarios(pg):
    pg.wait_for_timeout(3000)
    t0 = pg.evaluate("performance.now()")
    pg.evaluate("() => { const t = performance.now(); while (performance.now() - t < 4000) {} }")   # block
    t1 = pg.evaluate("performance.now()")
    pg.wait_for_timeout(3000)
    t2 = pg.evaluate("async () => { const t = performance.now(); await window.__ctx.suspend(); return t; }")
    pg.wait_for_timeout(5000)
    t3 = pg.evaluate("async () => { await window.__ctx.resume(); return performance.now(); }")
    pg.wait_for_timeout(3000)
    t4 = pg.evaluate("() => { const t = performance.now(); window.__stream.getTracks().forEach(x => x.stop()); "
                     "return t; }")
    pg.wait_for_timeout(5000)
    return t0, t1, t2, t3, t4, pg.evaluate("performance.now()")


def page_run(b, a):
    """The page's own modules: which gaps does CaptureClock report in each scenario?"""
    pg = b.new_context(permissions=["microphone"]).new_page()
    pg.goto(a.url)
    sr = pg.evaluate(JS_PAGE, a.url)
    t0, t1, t2, t3, t4, t5 = scenarios(pg)
    ev, pcm, ended, lag = pg.evaluate("[window.__events, window.__pcm, window.__ended, window.__lag]")

    def within(lo, hi):     # reported up to confirm time (+1.5 s) after the scenario ended
        return [{k: round(e[k], 1) for k in ("gapMs", "posMs")} for e in ev if lo <= e["t"] <= hi + 1500]
    return {"sample_rate": sr, "block": within(t0, t1), "suspend": within(t2, t3), "ended": within(t4, t5),
            "all_events": len(ev), "pcm_s": round(pcm / 16000, 1), "track_ended_events": ended,
            # ~4000 when the worklet stamps on the audio thread (the busy page delayed delivery, not the stamp)
            "max_stamp_lag_ms": lag,
            "note": "track.stop() by the page fires no 'ended' (spec); a real unplug cannot be simulated headless"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8003/")
    ap.add_argument("--page", action="store_true", help="also run the page's capture.js + CaptureClock")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    chrome = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome")))
    res = {}
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=chrome[-1] if chrome else None, args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={os.path.abspath(a.wav)}", "--autoplay-policy=no-user-gesture-required"])
        pg = b.new_context(permissions=["microphone"]).new_page()
        pg.goto(a.url)
        sr = pg.evaluate(JS_SETUP)
        res["sample_rate"] = sr
        t0, t1, t2, t3, t4, t5 = scenarios(pg)
        log = pg.evaluate("window.__log")
        if a.page:
            res["page"] = page_run(b, a)
        b.close()
    res["block"] = analyse(log, sr, t0, t1)
    res["suspend"] = analyse(log, sr, t2, t3)
    res["ended"] = analyse(log, sr, t4, t5)
    res["ended"]["samples_after_stop_ms"] = round(sum(m[2] for m in log if m[0] > t4 + 200) / sr * 1000, 1)
    res["ended"]["messages_after_stop"] = sum(1 for m in log if m[0] > t4 + 200)
    with open(os.path.join(a.out, "probe.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
