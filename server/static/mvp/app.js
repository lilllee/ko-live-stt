// MVP meeting page: live transcript with speaker labels, reconnecting streams, summary, past sessions.
import {SourceStream, InputWatch, CaptureClock} from "./stream.js?v=20261214c";   // bump with mvp.html: imports are cached apart
import {capture, makeCtx, micConstraints} from "./capture.js?v=20261214c";   // the worklet message shape changed
import {feedFile} from "./filein.js?v=20261214e";                             // audio file -> stream, flow-controlled
import {relabelBar} from "./relabel.js?v=20261215a";                          // past meeting: fix speakers
import {decodeFile} from "../wav_in.js?v=20261214a";                          // audio file -> 16 kHz mono Int16

const $ = (s) => document.querySelector(s);
const WSBASE = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws";
const COLORS = ["#2f7de1", "#e0752d", "#2ea86b", "#b04fd1", "#c8a400", "#d1477a", "#1a9aa0", "#7a6a58"];
const KST = {timeZone: "Asia/Seoul", hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit"};
let LLM = false;

const S = {running: false, sid: null, t0: 0, streams: {}, gapMs: {}, clocks: {}, stops: [], tracks: [], ctx: null, utts: new Map(),
           partial: {}, lat: [], names: {}, lastPcm: 0, hiddenAt: null, clockT: null, pollT: null,
           watch: null, watchT: null, unsent: [], file: null};   // mic frame watchdog; unconfirmed streams; file feed control
const UNSENT_TOL_MS = 50;          // rounding between the page's ms and the server's samples
const STALL_MS = 3000;             // no microphone frames this long = input stopped (sleep, lock, device gone)

function status(t, cls) { const e = $("#status"); e.textContent = t; e.className = cls || "sub"; }
function uuid() {
  if (crypto.randomUUID) return crypto.randomUUID();
  const b = crypto.getRandomValues(new Uint8Array(16)); b[6] = (b[6] & 15) | 64; b[8] = (b[8] & 63) | 128;
  const h = [...b].map((x) => x.toString(16).padStart(2, "0")).join("");
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}
function clockOf(u) {
  if (u.start_unix_ms != null) return new Date(u.start_unix_ms).toLocaleTimeString("ko-KR", KST);
  const s = Math.floor((u.start_ms || 0) / 1000);
  return [s / 3600, (s % 3600) / 60, s % 60].map((x) => String(Math.floor(x)).padStart(2, "0")).join(":");
}
function median(a) { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; }

// ---- transcript rendering (shared by the live view and the past-session view)
// S1..S8 from the palette; S9.. (numbered after the diarizer reconnected) must not look like S1..S8
function speakerColor(n) { return n <= COLORS.length ? COLORS[n - 1] : `hsl(${(n * 67) % 360} 45% 42%)`; }
function whoLabel(u, names) {
  if (u.source === "sys") return {text: "원격", color: "var(--sub)"};
  if (u.speaker) return {text: names[u.speaker] || `화자 ${u.speaker.slice(1)}`, color: speakerColor(+u.speaker.slice(1))};
  return {text: u.pending ? "…" : "미확인", color: "var(--line)"};
}
function uttEl(u, names, onRename) {
  const d = document.createElement("div"); d.className = "utt"; d.dataset.id = u.utt_id;
  d.dataset.k = u.start_unix_ms ?? u.start_ms ?? 0;
  const t = document.createElement("span"); t.className = "t";
  t.textContent = clockOf(u) + (u.end_ms != null ? "–" + clockOf({start_unix_ms: u.end_unix_ms, start_ms: u.end_ms}) : "");
  const w = document.createElement("button"); w.className = "who";
  const dot = document.createElement("i"); const lab = whoLabel(u, names); dot.style.background = lab.color;
  w.append(dot, document.createTextNode(lab.text + (u.speaker_unsure ? " ?" : "")));
  if (u.speaker_unsure) w.title = "자동 정리 결과가 확실하지 않습니다";
  if (u.speaker && onRename) w.onclick = () => onRename(u.speaker);
  const x = document.createElement("span"); x.className = "x"; x.textContent = u.text;
  d.append(t, w, x);
  return d;
}
function insertSorted(box, el) {
  const k = +el.dataset.k;
  for (const c of box.children) if (c.dataset.k !== undefined && +c.dataset.k > k) { box.insertBefore(el, c); return; }
  box.appendChild(el);
}
function clock(ms) { return new Date(ms).toLocaleTimeString("ko-KR", KST); }
function noticeText(n) {
  const a = n.from_unix_ms, b = n.to_unix_ms;
  const span = a != null && b != null ? ` (${clock(a)}–${clock(b)})` : "";
  if (n.kind === "input_stall") return `입력 끊김 ${Math.round((n.gap_ms ?? b - a) / 1000)}초${span}: 마이크 입력이 들어오지 않아 받아 적지 못했습니다 (절전·화면 잠금·장치 분리 등)`;
  return `화자 구분이 끊긴 구간${span}: 이후 화자 번호는 이전과 같은 사람인지 확인되지 않았습니다`;
}
function noteEl(text, k) { const d = document.createElement("div"); d.className = "utt note"; d.textContent = text; d.dataset.k = k; return d; }
function renderSummary(box, md) {
  box.textContent = "";
  let ul = null;
  for (const line of (md || "").split("\n")) {
    const l = line.trim(); if (!l) continue;
    if (l.startsWith("#")) { const h = document.createElement("h3"); h.textContent = l.replace(/^#+\s*/, ""); box.appendChild(h); ul = null; }
    else if (/^[-*]\s/.test(l)) { if (!ul) { ul = document.createElement("ul"); box.appendChild(ul); } const li = document.createElement("li"); li.textContent = l.slice(2); ul.appendChild(li); }
    else { const p = document.createElement("div"); p.textContent = l; box.appendChild(p); ul = null; }
  }
}
function exportLinks(box, sid, sources) {
  box.textContent = "";
  for (const f of ["txt", "md", "json"]) { const a = document.createElement("a"); a.href = `/api/sessions/${sid}/export?fmt=${f}`; a.textContent = f.toUpperCase() + " 내려받기"; box.appendChild(a); }
  for (const s of sources || []) { const a = document.createElement("a"); a.href = `/api/sessions/${sid}/audio/${s}.wav`; a.textContent = `녹음(${s})`; box.appendChild(a); }
}
async function rename(sid, spk, names, rerender) {
  const v = prompt(`${names[spk] || "화자 " + spk.slice(1)}의 이름`, names[spk] || "");
  if (v === null) return;
  const r = await fetch(`/api/sessions/${sid}/speakers`, {method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify({[spk]: v})});
  if (!r.ok) return;
  const m = await r.json();
  for (const k of Object.keys(names)) delete names[k];
  Object.assign(names, m.speakers || {});
  rerender();
}

// ---- live session
function liveRename(spk) { rename(S.sid, spk, S.names, rerenderLive); }
function rerenderLive() {
  for (const [id, u] of S.utts) { const old = u.el; u.el = uttEl(u, S.names, liveRename); old.replaceWith(u.el); }
}
function putUtt(u) {
  const prev = S.utts.get(u.utt_id);
  const el = uttEl(u, S.names, liveRename);
  if (prev) prev.el.replaceWith(el); else insertSorted($("#transcript"), el);
  S.utts.set(u.utt_id, {...u, el});
  $("#transcript").scrollTop = 1e9;
}
function onMsg(m, src) {
  if (m.type === "partial") {
    if (!m.text || !m.text.trim()) return;
    let el = S.partial[src];
    if (!el) { el = uttEl({utt_id: "p-" + src, source: src, text: "", pending: true, start_unix_ms: Date.now()}, S.names); el.classList.add("partial"); $("#transcript").appendChild(el); S.partial[src] = el; }
    el.querySelector(".x").textContent = m.text; $("#transcript").scrollTop = 1e9;
  } else if (m.type === "final") {
    if (S.partial[src]) { S.partial[src].remove(); delete S.partial[src]; }
    if (m.replayed && S.utts.has(m.utt_id)) return;
    if (!m.text || !m.text.trim()) { if (m.dropped) status(`버린 발화: ${m.dropped}`, "sub"); return; }
    putUtt({...m, pending: src === "mic" && m.speaker === undefined});
    if (!S.file && m.speech_end_to_final_ms != null) { S.lat.push(m.speech_end_to_final_ms); $("#lat").textContent = `말끝→텍스트 ${(median(S.lat) / 1000).toFixed(1)}s`; }
  } else if (m.type === "speaker") {
    const u = S.utts.get(m.utt_id); if (u) putUtt({...u, speaker: m.speaker, pending: false});
  } else if (m.type === "revise") {
    const u = S.utts.get(m.utt_id);
    if (u) { u.el.remove(); S.utts.delete(m.utt_id); }
    for (const p of m.parts) putUtt({...p, pending: false});
  } else if (m.type === "diar_lost") {
    status("화자 구분 연결이 끊겨 다시 연결하는 중 — 텍스트는 계속 받아 적습니다", "warn");
  } else if (m.type === "diar_ok") {
    status("화자 구분 다시 연결됨", "sub");
  } else if (m.type === "diar_break") {
    status("화자 구분 다시 연결됨 — 끊긴 뒤의 화자 번호는 새로 매겨집니다", "warn");
    insertSorted($("#transcript"), noteEl(noticeText({kind: "diar_break", ...m}), m.from_unix_ms ?? Date.now()));
  } else if (m.type === "gap") {
    insertSorted($("#transcript"), noteEl(`누락 구간 ${Math.round((m.to_ms - m.from_ms) / 1000)}초 (연결이 오래 끊겨 받아 적지 못했습니다)`, Date.now()));
  } else if (m.type === "error") {
    status(m.message, "err");
  } else if (m.type === "ready" && m.cloud) {
    status("외부 전송 중 — " + (S.file ? "파일" : "마이크") + " 음성이 " + (m.title || m.model) + " 서버로 나갑니다 (시험용, 녹음 저장 안 함)", "err");
  }
}
function onState(src, st, info) {
  if (st === "reconnecting") status(`재연결 중… (${Math.round((info.bufferedMs || 0) / 1000)}초 분량 보관 중)`, "warn");
  else if (st === "open") status(S.running ? "연결: 정상 · 듣는 중" : "연결: 정상", "sub");
  else if (st === "closed" && !S.running) status("대기 중");
  if (st === "open" && src === "sys") status("연결: 정상 · 마이크 + 원격 소리", "sub");
}
function streamParams(src, t0) {
  const model = $("#model").value || "cohere";
  const p = {model, session: S.sid, source: src, diar: src === "mic" ? "1" : "0", save: $("#save").checked ? "1" : "0", t0_unix_ms: String(t0)};
  if ($("#fuse").checked) p.fuse = model === "qwen_ko" ? "cohere" : "qwen_ko";
  const terms = $("#terms").value.split(",").map((t) => t.trim()).filter(Boolean).slice(0, 100).join(",");
  if (terms) p.terms = terms;
  return p;
}
async function openSource(src, stream) {
  const t0 = Date.now();
  const ss = new SourceStream({base: WSBASE, params: streamParams(src, t0), onMessage: (m) => onMsg(m, src), onState: (st, i) => onState(src, st, i)});
  S.streams[src] = ss; ss.start();
  const clock = new CaptureClock({sr: S.ctx.sampleRate}); S.gapMs[src] = 0; S.clocks[src] = clock;
  S.stops.push(await capture(S.ctx, stream, (pcm) => {
    S.lastPcm = Date.now(); ss.pushAudio(pcm);
    if (src === "mic" && S.watch && S.watch.frame(S.lastPcm)) status("마이크 입력이 다시 들어옵니다", "sub");
  },
    src === "mic" ? (rms) => { $("#level").style.width = Math.min(100, rms * 500) + "%"; } : null,
    (t, f, n) => { const ev = clock.push(t, f, n); if (ev) captureGap(src, ev); }));
  S.tracks.push(...stream.getTracks());
  if (src === "mic") for (const tr of stream.getAudioTracks()) {
    // an unplugged or revoked microphone keeps the context delivering silence: only the track tells
    tr.addEventListener("ended", () => { if (S.running) status("마이크 장치가 끊겼습니다 (분리·권한 해제) — 이후 소리는 받아 적지 못합니다. 장치를 확인한 뒤 회의를 다시 시작하세요", "err"); });
    tr.addEventListener("mute", () => { if (S.running) status("마이크 입력이 막혔습니다 (시스템·장치에서 음소거) — 풀리면 이어서 받아 적습니다", "err"); });
    tr.addEventListener("unmute", () => { if (S.running) status("마이크 입력이 다시 들어옵니다", "sub"); });
  }
}
function inputStalled() {
  status("마이크 입력이 끊겼습니다 — 절전·화면 잠금·장치 분리를 확인하세요. 입력이 돌아오면 이어서 받아 적습니다", "err");
  try { S.ctx && S.ctx.resume(); } catch (e) {}
}
// Audio the browser never captured, measured on the audio clock (a page that was only busy loses nothing and reports
// nothing). The gap sits at the stream position where the audio stopped; the server moves every later utterance by
// gap_ms (utterance time = t0 + stream position + gaps before it), so the note is ordered on that clock too.
function captureGap(src, ev) {
  const ss = S.streams[src]; if (!ss) return;
  const n = {kind: "input_stall", from_unix_ms: Math.round(ev.at - ev.gapMs), to_unix_ms: Math.round(ev.at),
             stream_ms: Math.round(ev.posMs), gap_ms: Math.round(ev.gapMs)};
  insertSorted($("#transcript"), noteEl(noticeText(n), +ss.params.t0_unix_ms + n.stream_ms + S.gapMs[src]));
  S.gapMs[src] += n.gap_ms;
  ss.notice({type: "notice", ...n});
}
// Stopped while the input was still gone: the wall-clock span, without gap_ms (nothing after it to move).
function inputGoneAtStop(ev) {
  const ss = S.streams.mic; if (!ss) return;
  const n = {kind: "input_stall", from_unix_ms: ev.from, to_unix_ms: ev.to, stream_ms: ss.buf.endMs};
  insertSorted($("#transcript"), noteEl(noticeText(n), +ss.params.t0_unix_ms + n.stream_ms + (S.gapMs.mic || 0)));
  ss.notice({type: "notice", ...n});
}
async function start() {
  if (S.unsent.length && !confirm("이전 회의의 마지막 부분이 서버에 전달되지 않았습니다. 버리고 새 회의를 시작할까요?")) return;
  S.unsent = []; $("#resend").classList.add("hidden");
  S.sid = uuid(); S.utts.clear(); S.partial = {}; S.lat = []; S.names = {}; S.gapMs = {}; S.file = null;
  $("#transcript").textContent = ""; $("#viewSummary").classList.add("hidden"); $("#lat").textContent = "";
  try {
    S.ctx = makeCtx(); await S.ctx.resume();
    const mic = await navigator.mediaDevices.getUserMedia({audio: micConstraints()});
    S.running = true; S.t0 = Date.now();
    await openSource("mic", mic);
  } catch (e) { status("마이크를 열 수 없습니다: " + e.message, "err"); S.running = false; return; }
  $("#go").textContent = "■ 회의 끝"; $("#go").className = "stop";
  $("#recFlag").classList.toggle("hidden", !$("#save").checked);
  S.clockT = setInterval(() => { const s = Math.floor((Date.now() - S.t0) / 1000); $("#clock").textContent = [s / 3600, (s % 3600) / 60, s % 60].map((x) => String(Math.floor(x)).padStart(2, "0")).join(":"); }, 500);
  pollStatus(); S.pollT = setInterval(pollStatus, 10000);
  S.watch = new InputWatch({stallMs: STALL_MS}); S.watch.frame(Date.now());   // a mic that never delivers counts too
  S.watchT = setInterval(() => { if (S.watch && S.watch.tick()) inputStalled(); }, 1000);
  if ($("#sysaudio").checked) {
    try {
      const ds = await navigator.mediaDevices.getDisplayMedia({video: true, audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
      ds.getVideoTracks().forEach((t) => t.stop());
      if (!ds.getAudioTracks().length) status("공유에 오디오가 없습니다 — '오디오 공유'를 켜고 다시 시작하세요 (마이크만 받는 중)", "err");
      else await openSource("sys", ds);
    } catch (e) { status("원격 소리 캡처 실패: " + e.message + " (마이크만 받는 중)", "err"); }
  }
}
// Audio file instead of the microphone: same session, same stream protocol and speaker labels, fed faster than real
// time. Utterance times are file offsets (no t0_unix_ms), so the transcript reads like subtitles of the file.
async function startFile(f) {
  if (S.running || !f) return;
  if (S.unsent.length && !confirm("이전 회의의 마지막 부분이 서버에 전달되지 않았습니다. 버리고 파일 테스트를 시작할까요?")) return;
  S.unsent = []; $("#resend").classList.add("hidden");
  $("#fileInfo").textContent = "변환 중…"; $("#fileInfo").className = "sub";
  let d;
  try { d = await decodeFile(f, 3600); } catch (e) { $("#fileInfo").textContent = "파일을 읽지 못했습니다: " + (e.message || e); $("#fileInfo").className = "err"; $("#wavFile").value = ""; return; }
  S.sid = uuid(); S.utts.clear(); S.partial = {}; S.lat = []; S.names = {}; S.gapMs = {};
  $("#transcript").textContent = ""; $("#viewSummary").classList.add("hidden"); $("#lat").textContent = "";
  S.running = true; S.t0 = Date.now(); S.file = {aborted: false};
  const p = streamParams("mic", 0); delete p.t0_unix_ms;
  const ss = new SourceStream({base: WSBASE, params: p, onMessage: (m) => onMsg(m, "mic"), onState: (st, i) => onState("mic", st, i)});
  S.streams.mic = ss; ss.start();
  $("#go").textContent = "■ 중지"; $("#go").className = "stop"; $("#wavFile").disabled = true;
  $("#recFlag").classList.toggle("hidden", !$("#save").checked);
  pollStatus(); S.pollT = setInterval(pollStatus, 10000);
  const title = ($("#model").selectedOptions[0] || {}).textContent || p.model;
  $("#fileInfo").textContent = `${f.name} · ${d.duration_s.toFixed(1)}초 · ${d.input_rate} Hz ${d.channels}ch → 16 kHz · ${title}`;
  await feedFile(ss, d.pcm, {ctl: S.file, onProgress: (ms, total) =>
    status(`파일 전송 중 ${Math.round(ms / total * 100)}% (${Math.round(ms / 1000)}/${Math.round(total / 1000)}초)`, "sub")});
  if (S.running) await stop();
}
async function stop() {
  S.running = false;
  if (S.file) { S.file.aborted = true; $("#wavFile").disabled = false; $("#wavFile").value = ""; }   // S.file stays set until the next start
  for (const [src, clock] of Object.entries(S.clocks)) { const ev = clock.flush(); if (ev) captureGap(src, ev); }
  S.clocks = {};
  const open = S.watch && S.watch.open(Date.now());      // stopped while the input was still gone
  if (open) inputGoneAtStop(open);
  clearInterval(S.clockT); clearInterval(S.pollT); clearInterval(S.watchT); S.watch = null;
  for (const f of S.stops) f();
  for (const t of S.tracks) t.stop();
  S.stops = []; S.tracks = [];
  const streams = Object.values(S.streams); S.streams = {};
  $("#go").textContent = "● 회의 시작"; $("#go").className = "primary"; $("#go").disabled = true;
  $("#recFlag").classList.add("hidden"); $("#level").style.width = "0"; $("#busy").classList.add("hidden");
  status("마지막 발화를 정리하는 중…");
  // `done` comes once the last final and its speaker label are out (a long last utterance takes seconds); while the
  // connection is down the stream keeps reconnecting and re-sends the held audio first
  // a file fed faster than real time can leave the server (or a cloud service) with much audio still to process
  const ends = await Promise.all(streams.map((s) => s.stop(S.file ? 120000 : 30000)));
  // close THIS meeting's context: S.ctx may already be the next meeting's if 회의 시작 is pressed within 2.5 s
  const ctx = S.ctx;
  setTimeout(() => { try { ctx && ctx.close(); } catch (e) {} }, 2500);
  $("#go").disabled = false;
  await finishStop(streams, ends, S.sid);
}
// After stop: labels that never came stay "미확인" (the text is kept); audio the server did not confirm can be resent.
async function finishStop(streams, ends, sid) {
  let open = 0;
  for (const u of S.utts.values()) if (u.pending) { open++; putUtt({...u, pending: false}); }
  // "timeout" with every sample committed: the server has all the audio and every final; only labels were late
  S.unsent = streams.filter((s, i) => ends[i] === "offline" || s.unsentMs > UNSENT_TOL_MS);
  if (S.unsent.length) {
    const ms = S.unsent.reduce((n, s) => n + s.unsentMs, 0);
    status(ms > UNSENT_TOL_MS
      ? `서버가 마지막 ${Math.max(1, Math.round(ms / 1000))}초 분량을 받았는지 확인하지 못했습니다. 연결을 확인하고 '다시 보내기'를 누르세요`
      : "서버 연결을 확인하지 못했습니다. 연결을 확인하고 '다시 보내기'를 누르세요", "err");
    $("#resend").classList.remove("hidden");
    return;
  }
  $("#resend").classList.add("hidden");
  status(open ? `종료 — 화자 확인이 안 된 마지막 발화 ${open}개는 '미확인'으로 남겼습니다 (텍스트는 저장됨)` : "대기 중");
  showSummaryPanel(sid);
}
async function resend() {
  const streams = S.unsent, sid = S.sid; if (!streams.length) return;
  $("#resend").disabled = true; $("#go").disabled = true; status("다시 보내는 중…");
  const ends = await Promise.all(streams.map((s) => s.stop(30000)));
  $("#resend").disabled = false; $("#go").disabled = false;
  await finishStop(streams, ends, sid);
}
async function makeSummary(sid, box, statusEl) {
  statusEl.textContent = "요약 만드는 중… (10~30초)";
  const r = await fetch(`/api/sessions/${sid}/summary`, {method: "POST"});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { statusEl.textContent = "요약 실패: " + (j.error || r.status); return; }
  renderSummary(box, j.text); statusEl.textContent = `${j.model} · ${(j.ms / 1000).toFixed(1)}초`;
}
async function showSummaryPanel(sid) {
  if (!S.utts.size) return;
  $("#viewSummary").classList.remove("hidden");
  const r = await fetch(`/api/sessions/${sid}`); const j = r.ok ? await r.json() : {};
  exportLinks($("#exportRow"), sid, j.audio);
  $("#resum").classList.toggle("hidden", !LLM);
  if (LLM) await makeSummary(sid, $("#summary"), $("#exportRow").appendChild(document.createElement("span")));
  else $("#summary").textContent = "LLM 서버가 설정되지 않아 요약을 만들 수 없습니다.";
}
async function pollStatus() {
  try { const j = await (await fetch("/api/mvp/status")).json(); LLM = j.llm; $("#busy").classList.toggle("hidden", !(j.busy && S.running)); } catch (e) {}
}

// ---- past sessions
async function showList() {
  const box = $("#sessions"); box.textContent = "불러오는 중…";
  const list = await (await fetch("/api/sessions")).json();
  box.textContent = list.length ? "" : "아직 회의 기록이 없습니다.";
  for (const s of list) {
    const a = document.createElement("a"); a.className = "sess"; a.href = `#/s/${s.id}`;
    const when = new Date(s.created_unix_ms).toLocaleString("ko-KR", {timeZone: "Asia/Seoul"});
    const b = document.createElement("div"); b.textContent = `${when} · ${Math.round(s.duration_ms / 60000)}분 · 발화 ${s.n_utts}개` + (s.has_summary ? " · 요약 있음" : "");
    const p = document.createElement("div"); p.className = "sub"; p.textContent = s.preview || "(내용 없음)";
    a.append(b, p); box.appendChild(a);
  }
}
let relabelUi = null;                // the open past meeting's speaker-fixing bar
function closeRelabel() { if (relabelUi) { relabelUi.close(); relabelUi.box.remove(); relabelUi = null; } }
async function showDetail(sid) {
  const r = await fetch(`/api/sessions/${sid}`);
  if (!r.ok) { $("#detailTitle").textContent = "회의를 찾을 수 없습니다"; return; }
  const j = await r.json(); const names = j.meta.speakers || {};
  $("#detailTitle").textContent = new Date(j.meta.created_unix_ms).toLocaleString("ko-KR", {timeZone: "Asia/Seoul"});
  exportLinks($("#detailExport"), sid, j.audio);
  renderSummary($("#detailSummary"), j.summary || "");
  $("#detailSum").textContent = j.summary ? "요약 다시 만들기" : "요약 만들기";
  $("#detailSum").classList.toggle("hidden", !LLM);
  $("#detailSum").onclick = () => makeSummary(sid, $("#detailSummary"), $("#detailSumStatus"));
  closeRelabel();
  const bar = relabelUi = relabelBar({sid, names, hasAudio: (j.audio || []).includes("mic"), get: () => j.utterances,
                                      set: (us) => { j.utterances = us; draw(); }});
  if (j.utterances.some((u) => u.source === "mic")) $("#detailUtts").before(bar.box);
  const draw = () => {
    const box = $("#detailUtts"), at = box.scrollTop; box.textContent = "";
    bar.draw();
    for (const u of j.utterances) box.appendChild(bar.decorate(uttEl(u, names, (spk) => rename(sid, spk, names, draw)), u));
    for (const g of j.gaps || []) {
      const ref = j.utterances.find((u) => u.source === g.source && u.start_unix_ms != null);
      const k = g.from_unix_ms ?? (ref ? ref.start_unix_ms - ref.start_ms + g.from_ms : g.from_ms);
      insertSorted(box, noteEl(`누락 구간 ${Math.round((g.to_ms - g.from_ms) / 1000)}초 (연결이 오래 끊겨 받아 적지 못했습니다)`, k));
    }
    for (const n of j.notices || []) insertSorted(box, noteEl(noticeText(n), n.at_unix_ms ?? n.from_unix_ms ?? n.from_ms ?? 0));
    box.scrollTop = at;
  };
  draw();
}
function route() {
  const h = location.hash || "#/";
  const live = h === "#/" || h === "";
  for (const id of ["#viewLive", "#viewTranscript"]) $(id).classList.toggle("hidden", !live);
  if (!live) $("#viewSummary").classList.add("hidden");
  $("#viewList").classList.toggle("hidden", h !== "#/sessions");
  $("#viewDetail").classList.toggle("hidden", !h.startsWith("#/s/"));
  if (!h.startsWith("#/s/")) closeRelabel();
  if (h === "#/sessions") showList();
  if (h.startsWith("#/s/")) showDetail(h.slice(4));
}

// ---- init
async function init() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) $("#sysRow").classList.add("hidden");
  try {
    const ms = await (await fetch("/api/models")).json();
    for (const m of ms.filter((x) => x.up)) { const o = document.createElement("option"); o.value = m.name; o.textContent = m.title; $("#model").appendChild(o); }
    // default: cohere (lower CER than qwen_ko on 3 human-subtitled videos, 2026-12-11), then qwen_ko, then any model up
    const pick = ["cohere", "qwen_ko"].find((n) => ms.some((m) => m.name === n && m.up));
    $("#model").value = pick || ($("#model").options[0] || {}).value;
  } catch (e) {}
  $("#terms").value = localStorage.getItem("mvp_terms") || ""; $("#terms").oninput = () => localStorage.setItem("mvp_terms", $("#terms").value);
  $("#go").onclick = () => (S.running ? stop() : start());
  $("#wavFile").onchange = () => startFile($("#wavFile").files[0]);
  $("#resend").onclick = resend;
  $("#resum").onclick = () => makeSummary(S.sid, $("#summary"), $("#exportRow").appendChild(document.createElement("span")));
  // back from a locked screen / background tab: restart audio if the browser suspended it (the input watchdog notes
  // the gap itself, from the first frame that comes back)
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && S.running && S.ctx && S.ctx.state !== "running") S.ctx.resume().catch(() => {});
  });
  window.addEventListener("beforeunload", (e) => { if (S.running || S.unsent.length) { e.preventDefault(); e.returnValue = ""; } });
  window.addEventListener("hashchange", route);
  await pollStatus();
  route();
}
window.__mvp = S;                    // test hook (scripts/mvp_ui_test.py)
init();
