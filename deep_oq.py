# ================= PACK 98: BEAUTIFUL OFFLINE PAGE (new design for /offline) =================
# Paste at the VERY BOTTOM of deep_oq.py, below Pack 97. Paste the whole file in one go.
# Needs Pack 97 above it. It replaces the look of https://YOUR-SITE/offline. Nothing else changes.
#
# WHAT IS NEW
#   - Deep OQ look: dark navy sky, glowing orange orb, big greeting, tap-to-ask suggestion cards
#   - Real GPU check (the chip tells you honestly if on-device AI can run on this device)
#   - Each answer shows where it came from: Server AI, On-device or My PC, with a Copy button
#   - Code blocks, bold and inline code are shown nicely; typing animation; works on phone and laptop
#   - If every brain fails, it lists WHY for each one instead of only the last error
#   - Settings drawer (gear button): mode, offline model size, download with progress, install app
try:
    if "_P97_HTML" not in globals():
        print("Pack 98: Pack 97 not found above it, skipped")
    else:
        _P98_HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0b0c2b">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" href="/p97-icon.svg" type="image/svg+xml">
<title>Deep OQ Offline</title>
<style>
:root{
  --bg1:#0b0c2b;--bg2:#12143f;--bg3:#23246b;
  --card:rgba(255,255,255,.055);--card2:rgba(255,255,255,.09);--line:rgba(255,255,255,.12);
  --txt:#eef0ff;--mut:#a3a8d6;--org:#ff8a1f;--org2:#ffb35c;--ok:#5eead4;--warn:#ffd37a;--bad:#ff8f9a;
  --serif:Georgia,'Iowan Old Style','Palatino Linotype',serif;
  --sans:system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{height:100%}
body{margin:0;color:var(--txt);font:16px/1.55 var(--sans);
  background:radial-gradient(1100px 600px at 50% -12%,var(--bg3) 0%,var(--bg2) 46%,var(--bg1) 100%) fixed;
  display:flex;flex-direction:column;height:100dvh;overflow:hidden}
button,select,textarea{font:inherit;color:inherit}
button{cursor:pointer;border:0}
.orb{width:26px;height:26px;border-radius:50%;flex:none;
  background:radial-gradient(circle at 34% 30%,#ffe2b0 0%,#ff9a2e 42%,#c4476b 100%);
  box-shadow:0 0 18px rgba(255,138,31,.55)}
.orb.big{width:92px;height:92px;box-shadow:0 0 70px rgba(255,138,31,.55),0 0 140px rgba(196,71,107,.25);animation:float 5s ease-in-out infinite}
@keyframes float{50%{transform:translateY(-8px)}}

/* header */
header{display:flex;align-items:center;gap:10px;padding:12px 16px;border-bottom:1px solid var(--line);
  backdrop-filter:blur(10px);background:rgba(11,12,43,.55)}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:18px;letter-spacing:.2px;flex:none}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin-left:auto;justify-content:flex-end}
.chip{display:inline-flex;align-items:center;gap:6px;font-size:12px;padding:4px 10px;border-radius:99px;
  background:var(--card);border:1px solid var(--line);color:var(--mut);white-space:nowrap}
.chip i{width:7px;height:7px;border-radius:50%;background:var(--mut)}
.chip.ok{color:var(--ok)}.chip.ok i{background:var(--ok);box-shadow:0 0 8px var(--ok)}
.chip.warn{color:var(--warn)}.chip.warn i{background:var(--warn)}
.chip.bad{color:var(--bad)}.chip.bad i{background:var(--bad)}
.icon{width:38px;height:38px;border-radius:12px;background:var(--card);border:1px solid var(--line);
  display:grid;place-items:center;flex:none;transition:.15s}
.icon:hover{background:var(--card2)}
.icon svg{width:19px;height:19px;stroke:var(--txt);fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}

/* settings drawer */
#settings{display:none;margin:12px 16px 0;padding:16px;border-radius:20px;background:var(--card);
  border:1px solid var(--line);backdrop-filter:blur(12px);max-width:880px;width:calc(100% - 32px);align-self:center}
#settings.open{display:block;animation:pop .22s ease}
@keyframes pop{from{opacity:0;transform:translateY(-6px)}}
.sec{margin-bottom:14px}.sec:last-child{margin-bottom:0}
.lab{font-size:12px;text-transform:uppercase;letter-spacing:1.1px;color:var(--mut);margin-bottom:8px}
.seg{display:flex;flex-wrap:wrap;gap:8px}
.pill{padding:8px 14px;border-radius:99px;background:rgba(255,255,255,.06);border:1px solid var(--line);color:var(--txt);font-size:14px;transition:.15s}
.pill.on{background:linear-gradient(135deg,var(--org),#e8566b);border-color:transparent;color:#fff;font-weight:600}
.models{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}
.mc{text-align:left;padding:11px 13px;border-radius:14px;background:rgba(255,255,255,.05);border:1px solid var(--line);color:var(--txt)}
.mc b{display:block;font-size:15px}.mc span{font-size:12px;color:var(--mut)}
.mc.on{border-color:var(--org);background:rgba(255,138,31,.12)}
.acts{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.btn{padding:10px 16px;border-radius:12px;font-weight:600;font-size:14px;background:linear-gradient(135deg,var(--org),#e8566b);color:#fff}
.btn.ghost{background:rgba(255,255,255,.07);border:1px solid var(--line);font-weight:500}
.btn:disabled{opacity:.5;cursor:default}
#prog{display:none;margin-top:10px}
#prog .bar{height:8px;border-radius:99px;background:rgba(255,255,255,.1);overflow:hidden}
#prog .bar i{display:block;height:100%;width:0;background:linear-gradient(90deg,var(--org),var(--org2));transition:width .25s}
#prog small{display:block;margin-top:6px;color:var(--mut);font-size:12px;word-break:break-word}
.note{font-size:13px;color:var(--mut);margin:0}

/* chat */
main{flex:1;overflow:auto;padding:18px 16px 8px;scroll-behavior:smooth}
.wrap{max-width:820px;margin:0 auto}
#hero{text-align:center;padding:30px 0 10px;display:flex;flex-direction:column;align-items:center;gap:18px}
#hero h1{font:400 clamp(30px,6vw,46px)/1.15 var(--serif);margin:0}
#hero h1 em{font-style:normal;color:var(--org2)}
#hero p{margin:0;color:var(--mut)}
.sugs{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;width:100%;margin-top:10px;text-align:left}
.sug{padding:14px 16px;border-radius:16px;background:var(--card);border:1px solid var(--line);color:var(--txt);
  font-size:15px;transition:.15s;display:flex;gap:10px;align-items:center}
.sug:hover{background:var(--card2);transform:translateY(-2px)}
.sug span{font-size:20px}
.row{display:flex;gap:10px;margin:14px 0;align-items:flex-start}
.row.user{justify-content:flex-end}
.avatar{margin-top:3px}
.col{max-width:min(86%,680px);min-width:0}
.bubble{padding:11px 15px;border-radius:18px;white-space:pre-wrap;word-wrap:break-word;overflow-wrap:anywhere}
.user .bubble{background:linear-gradient(135deg,#3f55ff,#6a3df0);border-bottom-right-radius:6px}
.bot .bubble{background:var(--card);border:1px solid var(--line);border-top-left-radius:6px}
.bubble pre{margin:8px 0;padding:12px;border-radius:12px;background:rgba(0,0,0,.35);overflow:auto;white-space:pre;font-size:13.5px}
.bubble code{font-family:ui-monospace,Consolas,Menlo,monospace;font-size:.92em}
.bubble :not(pre)>code{background:rgba(255,255,255,.1);padding:1px 6px;border-radius:6px}
.meta{display:flex;align-items:center;gap:8px;margin-top:5px;font-size:12px;color:var(--mut)}
.src{padding:2px 8px;border-radius:99px;border:1px solid var(--line);background:rgba(255,255,255,.05)}
.cp{background:none;color:var(--mut);padding:2px 6px;border-radius:8px}.cp:hover{color:var(--txt);background:var(--card)}
.dots{display:inline-flex;gap:5px;padding:4px 0}
.dots i{width:7px;height:7px;border-radius:50%;background:var(--org2);animation:b 1s infinite}
.dots i:nth-child(2){animation-delay:.15s}.dots i:nth-child(3){animation-delay:.3s}
@keyframes b{0%,80%,100%{opacity:.25;transform:scale(.8)}40%{opacity:1;transform:scale(1.15)}}
.err{border-color:rgba(255,143,154,.4)!important}
.err ul{margin:8px 0 0;padding-left:18px;color:var(--mut);font-size:13.5px}
.sysmsg{text-align:center;color:var(--mut);font-size:13px;margin:12px 0}

/* composer */
footer{padding:8px 16px calc(12px + env(safe-area-inset-bottom))}
.comp{max-width:820px;margin:0 auto;display:flex;gap:8px;align-items:flex-end;padding:8px 8px 8px 16px;border-radius:26px;
  background:rgba(255,255,255,.07);border:1px solid var(--line);backdrop-filter:blur(10px);transition:.15s}
.comp:focus-within{border-color:rgba(255,138,31,.7);box-shadow:0 0 0 4px rgba(255,138,31,.12)}
textarea{flex:1;resize:none;background:none;border:0;outline:0;padding:9px 0;max-height:160px;min-height:24px;line-height:1.45}
textarea::placeholder{color:var(--mut)}
#send{width:42px;height:42px;border-radius:50%;background:linear-gradient(135deg,var(--org),#e8566b);display:grid;place-items:center;flex:none}
#send:disabled{opacity:.45}
#send svg{width:20px;height:20px;stroke:#fff;fill:none;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round}
.hint{max-width:820px;margin:6px auto 0;text-align:center;font-size:12px;color:var(--mut)}
#toast{position:fixed;left:50%;bottom:92px;transform:translateX(-50%) translateY(20px);opacity:0;background:#000c;color:#fff;
  padding:8px 14px;border-radius:99px;font-size:13px;pointer-events:none;transition:.25s}
#toast.show{opacity:1;transform:translateX(-50%)}
@media(max-width:560px){.chips .chip:nth-child(2){display:none}.col{max-width:92%}#hero{padding-top:14px}.orb.big{width:76px;height:76px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>

<header>
  <div class="brand"><span class="orb"></span>Deep OQ</div>
  <div class="chips">
    <span class="chip" id="cNet"><i></i><b>...</b></span>
    <span class="chip" id="cGpu"><i></i><b>...</b></span>
    <span class="chip" id="cDev"><i></i><b>...</b></span>
  </div>
  <button class="icon" id="gear" aria-label="Settings" title="Settings">
    <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.9l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.9-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.9.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.9 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.9l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.9.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.9-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.9V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/></svg>
  </button>
</header>

<section id="settings">
  <div class="sec">
    <div class="lab">Which AI should answer?</div>
    <div class="seg" id="modes">
      <button class="pill" data-v="auto">Auto (best available)</button>
      <button class="pill" data-v="online">Online only</button>
      <button class="pill" data-v="device">On-device only</button>
      <button class="pill" data-v="pc">My PC (Wi-Fi)</button>
    </div>
  </div>
  <div class="sec">
    <div class="lab">Offline model (runs inside this browser)</div>
    <div class="models" id="models"></div>
  </div>
  <div class="sec">
    <div class="acts">
      <button class="btn" id="dl">Download offline AI</button>
      <button class="btn ghost" id="inst" style="display:none">Install app</button>
      <button class="btn ghost" id="clr">Clear chat</button>
    </div>
    <div id="prog"><div class="bar"><i></i></div><small id="ptxt"></small></div>
    <p class="note" id="gnote" style="margin-top:10px"></p>
  </div>
</section>

<main id="main"><div class="wrap">
  <div id="hero">
    <div class="orb big"></div>
    <h1><span id="greet">Hello</span>, <em>friend</em></h1>
    <p>Online ya offline, Deep OQ hamesha aapke saath.</p>
    <div class="sugs">
      <button class="sug" data-q="Article 21 ko simple Hindi mein samjhao"><span>⚖️</span>Article 21 ko simple Hindi mein samjhao</button>
      <button class="sug" data-q="Write a Python program and explain it line by line"><span>💻</span>Write a Python program and explain it line by line</button>
      <button class="sug" data-q="Explain photosynthesis in simple words"><span>🔬</span>Explain photosynthesis in simple words</button>
      <button class="sug" data-q="Make me a 7-day study plan for UPSC"><span>📅</span>Make me a 7-day study plan for UPSC</button>
    </div>
  </div>
  <div id="log"></div>
</div></main>

<footer>
  <form class="comp" id="f">
    <textarea id="box" rows="1" placeholder="Ask Deep OQ..." autocomplete="off" aria-label="Message"></textarea>
    <button id="send" aria-label="Send"><svg viewBox="0 0 24 24"><path d="M12 19V5M5 12l7-7 7 7"/></svg></button>
  </form>
  <div class="hint">Enter to send &middot; Shift+Enter for a new line &middot; offline answers can be less accurate</div>
</footer>
<div id="toast"></div>

<script>
const $=id=>document.getElementById(id);
const log=$('log'),main=$('main'),box=$('box');
const MODELS=[
  {id:'Qwen2.5-0.5B-Instruct-q4f16_1-MLC',name:'Small',size:'about 0.4 GB',note:'Best for phones'},
  {id:'Llama-3.2-1B-Instruct-q4f16_1-MLC',name:'Medium',size:'about 0.9 GB',note:'Balanced'},
  {id:'Llama-3.2-3B-Instruct-q4f16_1-MLC',name:'Large',size:'about 2 GB',note:'Laptops, smartest'}
];
const SRC={server:'Server AI',device:'On-device',pc:'My PC'};
const SYS='You are a helpful AI assistant running offline on the user device. Reply in the same language as the user. If unsure, say so.';
const secure=window.isSecureContext;
let gpuOK=false,engine=null,loading=null,history=[],deferred=null,busy=false;
let mode='auto',model=MODELS[0].id;
const store={get(k){try{return localStorage.getItem(k)}catch(e){return null}},set(k,v){try{localStorage.setItem(k,v)}catch(e){}},del(k){try{localStorage.removeItem(k)}catch(e){}}};
mode=store.get('p97_mode')||'auto';model=store.get('p97_model')||MODELS[0].id;

(function(){const h=new Date().getHours();$('greet').textContent=h<5?'Good night':h<12?'Good morning':h<17?'Good afternoon':'Good evening';})();

function setChip(id,text,cls){const e=$(id);e.className='chip '+cls;e.lastChild.textContent=text;}
function ready(){return store.get('p97_ready')==='1'&&store.get('p97_model')===model;}
function refresh(){
  setChip('cNet',navigator.onLine?'Online':'Offline',navigator.onLine?'ok':'bad');
  setChip('cGpu',gpuOK?'GPU found':'No GPU for on-device AI',gpuOK?'ok':'warn');
  setChip('cDev',ready()?'Offline AI ready':'Offline AI not downloaded',ready()?'ok':'warn');
  $('gnote').textContent=gpuOK?'Tip: download once while online. After that it works with no internet.'
    :'This browser has no usable GPU (WebGPU), so on-device AI cannot run here. Try Chrome on an Android phone, or use "My PC (Wi-Fi)" mode.';
}
async function detectGPU(){
  if(!secure||!('gpu' in navigator))return false;
  try{const a=await navigator.gpu.requestAdapter();return !!a;}catch(e){return false;}
}
window.addEventListener('online',refresh);window.addEventListener('offline',refresh);

/* settings UI */
function drawSettings(){
  document.querySelectorAll('#modes .pill').forEach(b=>b.classList.toggle('on',b.dataset.v===mode));
  $('models').innerHTML='';
  MODELS.forEach(m=>{
    const b=document.createElement('button');b.type='button';b.className='mc'+(m.id===model?' on':'');
    b.innerHTML='<b>'+m.name+'</b><span>'+m.size+' &middot; '+m.note+'</span>';
    b.onclick=()=>{model=m.id;engine=null;store.set('p97_model',model);if(store.get('p97_ready')==='1'&&store.get('p97_model')!==m.id){}drawSettings();refresh();};
    $('models').appendChild(b);
  });
}
document.querySelectorAll('#modes .pill').forEach(b=>b.onclick=()=>{mode=b.dataset.v;store.set('p97_mode',mode);drawSettings();});
$('gear').onclick=()=>$('settings').classList.toggle('open');
$('clr').onclick=()=>{history=[];log.innerHTML='';$('hero').style.display='flex';toast('Chat cleared');};

function toast(t){const e=$('toast');e.textContent=t;e.classList.add('show');clearTimeout(toast.t);toast.t=setTimeout(()=>e.classList.remove('show'),1600);}

/* download */
function prog(p,t){$('prog').style.display='block';$('prog').querySelector('i').style.width=Math.round(p*100)+'%';$('ptxt').textContent=Math.round(p*100)+'%  '+(t||'');}
function progDone(){$('prog').style.display='none';}
async function loadModel(){
  if(engine)return engine;
  if(loading)return loading;
  loading=(async()=>{
    const w=await import('https://esm.run/@mlc-ai/web-llm');
    const e=await w.CreateMLCEngine(model,{initProgressCallback:r=>prog(r.progress||0,r.text||'')});
    engine=e;store.set('p97_model',model);store.set('p97_ready','1');
    return e;
  })();
  try{return await loading;}finally{loading=null;progDone();refresh();}
}
$('dl').onclick=async()=>{
  $('settings').classList.add('open');
  if(!secure||!gpuOK){sysmsg('On-device AI needs HTTPS and a GPU with WebGPU. This browser does not have one. Try Chrome on an Android phone.');return;}
  if(!navigator.onLine){sysmsg('Connect to the internet once to download the offline AI.');return;}
  $('dl').disabled=true;sysmsg('Downloading offline AI. Keep this page open. This happens only once.');
  try{if(navigator.storage&&navigator.storage.persist)await navigator.storage.persist();}catch(e){}
  try{await loadModel();sysmsg('Offline AI is ready. It now works without internet on this device.');}
  catch(e){sysmsg('Download failed: '+(e&&e.message?e.message:e));}
  $('dl').disabled=false;refresh();
};
window.addEventListener('beforeinstallprompt',e=>{e.preventDefault();deferred=e;$('inst').style.display='inline-block';});
$('inst').onclick=async()=>{if(deferred){deferred.prompt();deferred=null;$('inst').style.display='none';}};

/* rendering */
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function md(s){
  let t=esc(s);
  t=t.replace(/```(\w*)\n?([\s\S]*?)```/g,(m,l,c)=>'<pre><code>'+c+'</code></pre>');
  t=t.replace(/`([^`\n]+)`/g,'<code>$1</code>');
  t=t.replace(/\*\*([^*\n]+)\*\*/g,'<b>$1</b>');
  return t;
}
function scroll(){main.scrollTop=main.scrollHeight;}
function hideHero(){$('hero').style.display='none';}
function sysmsg(t){const d=document.createElement('div');d.className='sysmsg';d.textContent=t;log.appendChild(d);scroll();}
function userRow(t){
  hideHero();
  const r=document.createElement('div');r.className='row user';
  const c=document.createElement('div');c.className='col';
  const b=document.createElement('div');b.className='bubble';b.textContent=t;
  c.appendChild(b);r.appendChild(c);log.appendChild(r);scroll();
}
function botRow(){
  const r=document.createElement('div');r.className='row bot';
  const a=document.createElement('span');a.className='orb avatar';
  const c=document.createElement('div');c.className='col';
  const b=document.createElement('div');b.className='bubble';
  b.innerHTML='<span class="dots"><i></i><i></i><i></i></span>';
  const m=document.createElement('div');m.className='meta';
  c.appendChild(b);c.appendChild(m);r.appendChild(a);r.appendChild(c);log.appendChild(r);scroll();
  return {bubble:b,meta:m};
}
function finishBot(o,text,src){
  o.bubble.innerHTML=md(text);
  o.meta.innerHTML='';
  const s=document.createElement('span');s.className='src';s.textContent=SRC[src]||src;
  const cp=document.createElement('button');cp.className='cp';cp.type='button';cp.textContent='Copy';
  cp.onclick=async()=>{try{await navigator.clipboard.writeText(text);toast('Copied');}catch(e){toast('Copy not allowed here');}};
  o.meta.appendChild(s);o.meta.appendChild(cp);
}
function failBot(o,errs){
  o.bubble.classList.add('err');
  const items=errs.map(e=>'<li>'+esc(e)+'</li>').join('');
  o.bubble.innerHTML='Sorry, no AI could answer right now.<ul>'+items+'</ul>';
  o.meta.innerHTML='<span class="src">Open the gear button for help</span>';
}

/* brains */
async function viaServer(path,text){
  const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({input:text,history:history.slice(-10)})});
  const j=await r.json().catch(()=>({}));
  if(!r.ok||!j.ok)throw new Error(j.error||('server error '+r.status));
  return j.result;
}
async function viaDevice(text,o){
  if(!secure||!gpuOK)throw new Error('this browser has no usable GPU (WebGPU)');
  if(!ready())throw new Error('offline AI not downloaded yet (gear button, then Download)');
  o.bubble.innerHTML='<span class="dots"><i></i><i></i><i></i></span> loading offline AI...';
  const e=await loadModel();
  const msgs=[{role:'system',content:SYS}].concat(history.slice(-10),[{role:'user',content:text}]);
  const st=await e.chat.completions.create({messages:msgs,stream:true,temperature:0.6,max_tokens:700});
  let out='';
  for await(const ch of st){
    const t=ch.choices[0]&&ch.choices[0].delta&&ch.choices[0].delta.content;
    if(t){out+=t;o.bubble.innerHTML=md(out);scroll();}
  }
  if(!out)throw new Error('empty answer');
  return out;
}
async function ask(text){
  userRow(text);
  const o=botRow();
  let order;
  if(mode==='online')order=['server'];
  else if(mode==='device')order=['device'];
  else if(mode==='pc')order=['pc'];
  else order=navigator.onLine?['server','device','pc']:['device','pc'];
  const errs=[];let out=null,used='';
  for(const step of order){
    try{
      if(step==='server')out=await viaServer('/api/p97/chat',text);
      else if(step==='pc')out=await viaServer('/api/offline/chat',text);
      else out=await viaDevice(text,o);
      used=step;break;
    }catch(e){errs.push(SRC[step]+': '+(e&&e.message?e.message:e));out=null;}
  }
  if(out===null){failBot(o,errs);return;}
  finishBot(o,out,used);
  history.push({role:'user',content:text},{role:'assistant',content:out});
  if(history.length>20)history=history.slice(-20);
}

async function submit(t){
  t=(t||'').trim();if(!t||busy)return;
  busy=true;box.value='';box.style.height='auto';$('send').disabled=true;
  try{await ask(t);}finally{busy=false;$('send').disabled=false;box.focus();}
}
$('f').onsubmit=e=>{e.preventDefault();submit(box.value);};
box.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();submit(box.value);}});
box.addEventListener('input',()=>{box.style.height='auto';box.style.height=Math.min(box.scrollHeight,160)+'px';});
document.querySelectorAll('.sug').forEach(b=>b.onclick=()=>submit(b.dataset.q));

if('serviceWorker' in navigator){navigator.serviceWorker.register('/p97-sw.js',{scope:'/'}).catch(()=>{});}

drawSettings();refresh();
detectGPU().then(ok=>{gpuOK=ok;refresh();if(!ready())$('settings').classList.add('open');});
</script></body></html>
"""
        globals()["_P97_HTML"] = _P98_HTML   # Pack 97's /offline route reads this name on every request
        print("Pack 98 ready: new /offline page design loaded")
except Exception as _e98:
    print("Pack 98 failed:", _e98)
# ================= END PACK 98 =================
