"""One self-contained HTML page to correct a stored meeting by ear (text, speaker, times) into a scoring reference.

  envs/gateway/bin/python scripts/make_label_page.py SESSION_ID OUT.html [SOURCE]

The page embeds the recording and the stored transcript, makes no network request, keeps work in the browser's local
storage and saves <session>.truth.json through a download. Both files hold a real conversation: OUT must be outside
this repository. Saved segments are [{start_ms, end_ms, speaker, text, unsure, checked}] (the shape scripts/diar_score.py
reads, plus text); unsure rows are to be left out of text scoring."""
import base64
import io
import json
import os
import sys
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def page(sid, pcm, segs, spk=4):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
    data = {"session": sid, "audio_ms": len(pcm) // 32, "speakers": spk, "segments": segs}
    js = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return HTML.replace("__DATA__", js).replace("__WAV__", base64.b64encode(b.getvalue()).decode())


def main(argv):
    if len(argv) not in (2, 3):
        sys.exit(__doc__)
    from server.mvp.store import SessionStore
    sid, out, src = argv[0], os.path.realpath(argv[1]), (argv + ["mic"])[2]
    if os.path.commonpath([out, os.path.realpath(ROOT)]) == os.path.realpath(ROOT):
        sys.exit("OUT is inside the repository: pick a folder outside it (the page holds the recording)")
    st = SessionStore(os.path.join(ROOT, "results", "sessions"))
    segs = [{"start_ms": u["start_ms"], "end_ms": u["end_ms"], "speaker": u.get("speaker") or "", "text": u["text"]}
            for u in st.utterances(sid) if u["source"] == src]
    with open(os.path.join(st._dir(sid), src + ".raw"), "rb") as f:
        pcm = f.read()
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(page(sid, pcm[:len(pcm) // 2 * 2], segs))
    print(json.dumps({"out": out, "segments": len(segs), "audio_s": round(len(pcm) / 32000, 1)}, ensure_ascii=False))


HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src blob:">
<title>회의 정답 고치기</title>
<style>
:root{color-scheme:light dark}
body{font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:0 auto;padding:0 12px 80px}
header{position:sticky;top:0;background:Canvas;padding:10px 0;border-bottom:1px solid #8886;z-index:1}
header audio{width:100%}
.bar,.top{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.row{border:1px solid #8886;border-left:6px solid #888;border-radius:8px;padding:8px 10px;margin:10px 0}
.row.ok{opacity:.65}.row.now{outline:2px solid #3b82f6}
.S1{border-left-color:#2563eb}.S2{border-left-color:#d97706}.S3{border-left-color:#059669}.S4{border-left-color:#c026d3}
.gap{border-style:dashed;color:GrayText}
textarea{width:100%;box-sizing:border-box;font:inherit;margin-top:6px;field-sizing:content;min-height:2.6em}
input[type=number]{width:5.5em;font:inherit}button,select{font:inherit;padding:4px 10px}
summary{cursor:pointer}#msg{color:#3b82f6}
</style></head><body>
<header><audio id="au" controls></audio>
<div class="top"><b id="prog"></b><label>속도 <select id="rate"><option>0.75</option><option selected>1</option><option>1.25</option></select></label>
<button id="save">정답 파일 저장</button><button id="reset">처음으로 되돌리기</button><span id="msg" role="status"></span></div></header>
<details open><summary>하는 방법</summary><ol>
<li>▶ 를 눌러 듣고, <b>들린 그대로</b> 글을 고칩니다. "어", "그" 같은 말도 적습니다. 화면의 글이 그럴듯해도 꼭 듣고 확인해 주세요.</li>
<li>말한 사람을 고릅니다. 같은 사람은 끝까지 같은 번호로 둡니다. 실제 이름은 쓰지 마세요.</li>
<li>한 칸에 두 사람이 있으면: 바뀌는 지점에서 재생을 멈추고, 글에서도 그 자리에 커서를 둔 뒤 <b>나누기</b>.</li>
<li>점선 칸은 글이 없는 구간입니다. 들어 보고 말이 있으면 <b>말 추가</b>. 두 사람이 겹쳐 말했으면 <b>겹친 말 추가</b>.</li>
<li>도저히 안 들리면 <b>안 들림</b>을 켭니다. 추측해서 적지 않아도 됩니다.</li>
<li>다 들은 칸은 <b>확인함</b>을 켜고, 끝나면 <b>정답 파일 저장</b>.</li></ol></details>
<main id="list"></main>
<script>
const D=__DATA__;
const $=i=>document.getElementById(i),KEY='label:'+D.session,au=$('au');
const raw=atob("__WAV__"),by=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)by[i]=raw.charCodeAt(i);
au.src=URL.createObjectURL(new Blob([by],{type:'audio/wav'}));
const fresh=()=>D.segments.map(s=>({...s,unsure:false,checked:false}));
let S=fresh(),stopAt=null;
try{const o=JSON.parse(localStorage.getItem(KEY));if(Array.isArray(o)&&o.length)S=o}catch(e){}
const say=t=>{$('msg').textContent=t};
const prog=()=>{$('prog').textContent=`확인 ${S.filter(s=>s.checked).length} / ${S.length}`};
function keep(){prog();try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){say('자동 저장이 안 됩니다. 중간중간 정답 파일을 저장하세요.')}}
const mm=t=>`${Math.floor(t/60000)}:${(t%60000/1000).toFixed(1).padStart(4,'0')}`;
function play(a,b){stopAt=b/1000;au.currentTime=Math.max(0,a/1000);au.play()}
function el(t,p={},...c){const e=Object.assign(document.createElement(t),p);e.append(...c);return e}
const btn=(t,f)=>el('button',{type:'button',textContent:t,onclick:f});
function draw(){
 S.sort((a,b)=>a.start_ms-b.start_ms||a.end_ms-b.end_ms);const L=$('list');L.textContent='';let end=0;
 const gap=(a,b)=>{if(b-a<700)return;L.append(el('div',{className:'row gap'},el('div',{className:'bar'},btn('▶',()=>play(a,b)),`${mm(a)} ~ ${mm(b)} 글 없음`,
   btn('말 추가',()=>{S.push({start_ms:a,end_ms:b,speaker:'',text:'',unsure:false,checked:false});keep();draw()}))))};
 for(const s of S){gap(end,s.start_ms);end=Math.max(end,s.end_ms);L.append(row(s))}
 gap(end,D.audio_ms);prog()}
function row(s){
 const r=el('section');const cls=()=>{r.className='row '+s.speaker+(s.checked?' ok':'')};cls();r.seg=s;
 const sp=el('select',{ariaLabel:'말한 사람'},el('option',{value:'',textContent:'누구?'}));
 for(let i=1;i<=D.speakers;i++)sp.append(el('option',{value:'S'+i,textContent:'화자 '+i}));
 sp.value=s.speaker;sp.onchange=()=>{s.speaker=sp.value;cls();keep()};
 const num=k=>{const n=el('input',{type:'number',step:'0.1',min:'0',value:(s[k]/1000).toFixed(1),ariaLabel:k==='start_ms'?'시작(초)':'끝(초)'});
  n.onchange=()=>{const v=Math.round(n.value*1000),o={...s,[k]:v};
   if(n.value===''||!(v>=0)||v>D.audio_ms||o.end_ms<=o.start_ms){n.value=(s[k]/1000).toFixed(1);say('시작은 끝보다 앞이어야 합니다.');return}
   s[k]=v;keep();draw()};return n};
 const ta=el('textarea',{value:s.text,ariaLabel:'들린 글'});ta.oninput=()=>{s.text=ta.value;keep()};
 const chk=(k,t)=>{const c=el('input',{type:'checkbox',checked:s[k]});c.onchange=()=>{if(k==='checked'&&c.checked&&!s.speaker){c.checked=false;say('말한 사람을 먼저 골라 주세요.');return}
   s[k]=c.checked;cls();keep()};return el('label',{},c,t)};
 r.append(el('div',{className:'bar'},btn('▶',()=>play(s.start_ms-200,s.end_ms+200)),sp,mm(s.start_ms)+' ~ '+mm(s.end_ms),chk('checked','확인함'),chk('unsure','안 들림')),ta,
  el('details',{},el('summary',{textContent:'시간 · 나누기 · 추가 · 삭제'}),el('div',{className:'bar'},num('start_ms'),'~',num('end_ms'),'초',
   btn('나누기',()=>{const t=Math.round(au.currentTime*1000);if(t<=s.start_ms+50||t>=s.end_ms-50){say('이 칸을 재생하다가 사람이 바뀌는 곳에서 멈춘 뒤 눌러 주세요.');return}
    const c=ta.selectionStart;S.push({...s,start_ms:t,text:s.text.slice(c).trim(),checked:false});Object.assign(s,{end_ms:t,text:s.text.slice(0,c).trim(),checked:false});keep();draw();say('나눴습니다.')}),
   btn('겹친 말 추가',()=>{S.push({...s,speaker:'',text:'',unsure:false,checked:false});keep();draw();say('같은 시간에 칸을 하나 더 만들었습니다.')}),
   btn('삭제',()=>{if(confirm('이 칸을 지울까요?')){S.splice(S.indexOf(s),1);keep();draw()}}))));
 return r}
(function tick(){const t=au.currentTime;if(stopAt!==null&&!au.paused&&t>=stopAt){au.pause();stopAt=null}
 for(const r of document.querySelectorAll('section.row'))r.classList.toggle('now',!au.paused&&t*1000>=r.seg.start_ms&&t*1000<r.seg.end_ms);requestAnimationFrame(tick)})();
$('rate').onchange=e=>{au.playbackRate=+e.target.value};
$('reset').onclick=()=>{if(confirm('고친 내용을 모두 버릴까요?')){S=fresh();keep();draw()}};
$('save').onclick=()=>{const n=S.filter(s=>!s.checked).length,o={session:D.session,audio_ms:D.audio_ms,complete:!n,segments:S};
 const a=el('a',{href:URL.createObjectURL(new Blob([JSON.stringify(o,null,1)],{type:'application/json'})),download:D.session.slice(0,8)+'.truth.json'});
 document.body.append(a);a.click();a.remove();say(n?`저장했습니다. 아직 확인하지 않은 칸이 ${n}개 있습니다.`:'저장했습니다. 모두 확인했습니다.')};
draw();
</script></body></html>"""


if __name__ == "__main__":
    main(sys.argv[1:])
