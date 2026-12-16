// Past meeting: say who spoke a few lines, then let the server label the rest ("나머지 자동 정리", server/mvp/relabel.py).
export const NEED = 2, MIN_MS = 1000;            // as MIN_EXAMPLES / MIN_EXAMPLE_MS on the server

const num = (s) => +s.slice(1);
const mic = (utts) => utts.filter((u) => u.source === "mic");

// what the user has labeled so far: lines long enough per speaker, whether that is enough, and the speakers shown now
// that nobody was given as an example (their lines would go to the others)
export function progress(utts) {
  const n = {};
  for (const u of mic(utts)) if (u.speaker_by === "user") n[u.speaker] = (n[u.speaker] || 0) + (u.end_ms - u.start_ms >= MIN_MS ? 1 : 0);
  const who = Object.keys(n).sort((a, b) => num(a) - num(b));
  const lost = [...new Set(mic(utts).map((u) => u.speaker).filter((s) => s && !(s in n)))].sort((a, b) => num(a) - num(b));
  return {who, n, lost, ready: who.length >= 2 && who.every((s) => n[s] >= NEED), auto: utts.some((u) => u.speaker_by === "auto")};
}
// numbers to offer: every speaker in use, at least two, and one new person
export function choices(utts) {
  const used = mic(utts).map((u) => u.speaker).filter(Boolean).map(num);
  const top = Math.max(1, ...used) + 1;
  return Array.from({length: top}, (_, i) => `S${i + 1}`).filter((s) => num(s) <= 2 || num(s) === top || used.includes(num(s)));
}

function el(tag, props, ...kids) { const e = Object.assign(document.createElement(tag), props || {}); e.append(...kids); return e; }

// The bar above a past meeting's lines. get() -> current utterances, set(utts) stores new ones and redraws.
export function relabelBar({sid, hasAudio, names, get, set}) {
  const label = (s) => names[s] || `화자 ${s.slice(1)}`;
  const st = {on: false, busy: false, au: null, url: null, stopAt: 0, dead: false};
  const msg = el("span", {className: "sub"}); msg.setAttribute("role", "status");
  const call = async (path, method, body) => {
    const r = await fetch(`/api/sessions/${sid}${path}`, {method, headers: {"Content-Type": "application/json"}, body: body && JSON.stringify(body)});
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || r.status);
    return j;
  };
  const guard = (f) => async () => {
    if (st.busy) return;
    st.busy = true; draw();
    try { await f(); } catch (e) { msg.textContent = "실패: " + e.message; }
    st.busy = false; set(get());
  };
  const mode = el("button", {onclick: () => { st.on = !st.on; if (!st.on && st.au) st.au.pause(); msg.textContent = ""; set(get()); }});
  const go = el("button", {className: "primary", textContent: "나머지 자동 정리", onclick: guard(async () => {
    const p = progress(get());
    if (p.lost.length && !confirm(`${p.lost.map(label).join(", ")}은(는) 예시가 없어 다른 화자로 바뀝니다. 계속할까요?`)) return;
    msg.textContent = "정리하는 중… (10분 회의에 30초쯤)";
    const j = await call("/relabel", "POST"); set(j.utterances);
    msg.textContent = `${j.changed}줄을 바꿨습니다. 확인이 필요한 줄 ${j.unsure}개는 ?로 표시했습니다. 요약은 다시 만들어야 반영됩니다.`;
  })});
  const undo = el("button", {textContent: "자동 정리 되돌리기", onclick: guard(async () => {
    set((await call("/relabel", "DELETE")).utterances); msg.textContent = "되돌렸습니다. 직접 고른 줄은 그대로입니다.";
  })});
  const help = el("div", {className: "sub"});
  const box = el("div", {id: "relabelBar"}, el("div", {className: "row"}, mode, go, undo, msg), help);

  function draw() {
    const p = progress(get());
    mode.textContent = st.on ? "고치기 끝내기" : "화자 고치기";
    mode.disabled = st.busy;
    go.classList.toggle("hidden", !st.on); go.disabled = st.busy || !p.ready || !hasAudio;
    undo.classList.toggle("hidden", !p.auto); undo.disabled = st.busy;
    help.classList.toggle("hidden", !st.on);
    help.textContent = !hasAudio ? "녹음이 없는 회의입니다. 한 줄씩 고칠 수는 있지만 자동 정리는 할 수 없습니다."
      : `▶로 듣고 사람마다 1초 넘는 줄을 ${NEED}개 이상 골라 주세요. 이미 맞는 줄도 직접 골라야 예시가 됩니다. ` +
        (p.who.length ? "고른 줄: " + p.who.map((s) => `${label(s)} ${p.n[s]}/${NEED}`).join(" · ") : "");
  }
  async function play(u) {
    try {
      if (!st.au) {
        msg.textContent = "녹음 불러오는 중…";
        const r = await fetch(`/api/sessions/${sid}/audio/mic.wav`); if (!r.ok) throw new Error("녹음이 없습니다");
        const b = await r.blob(); if (st.dead) return;
        st.url = URL.createObjectURL(b); st.au = new Audio(st.url); msg.textContent = "";
        st.au.ontimeupdate = () => { if (st.au.currentTime >= st.stopAt) st.au.pause(); };
      }
      st.stopAt = u.end_ms / 1000 + 0.2; st.au.currentTime = Math.max(0, u.start_ms / 1000 - 0.2); await st.au.play();
    } catch (e) { if (e.name !== "AbortError") msg.textContent = "재생 실패: " + e.message; }
  }
  // in fixing mode a line's speaker button becomes play + choice
  function decorate(row, u) {
    if (!st.on || u.source !== "mic") return row;
    const sel = el("select", {className: "pick", ariaLabel: "말한 사람", disabled: st.busy});
    if (u.speaker_by !== "user") sel.append(el("option", {value: "", textContent: (u.speaker ? label(u.speaker) : "미확인") + (u.speaker_unsure ? " ?" : "")}));
    for (const s of choices(get())) sel.append(el("option", {value: s, textContent: "✔ " + label(s)}));
    if (u.speaker_by === "user") sel.append(el("option", {value: "-", textContent: "직접 고른 것 취소"}));
    sel.value = u.speaker_by === "user" ? u.speaker : "";
    sel.onchange = guard(async () => {
      const v = sel.value === "-" ? null : sel.value;
      set((await call(`/utterances/${encodeURIComponent(u.utt_id)}/speaker`, "PUT", {speaker: v})).utterances); msg.textContent = "";
    });
    const w = el("span", {className: "fix"}, sel);
    if (hasAudio) w.prepend(el("button", {textContent: "▶", ariaLabel: "이 줄 듣기", onclick: () => play(u)}));
    row.querySelector(".who").replaceWith(w);
    sel.style.width = "9.5em"; row.querySelector(".x").style.gridColumn = "1 / -1";     // the text gets its own line (phones)
    return row;
  }
  return {box, draw, decorate, close() { st.dead = true; if (st.au) st.au.pause(); if (st.url) URL.revokeObjectURL(st.url); }};
}
