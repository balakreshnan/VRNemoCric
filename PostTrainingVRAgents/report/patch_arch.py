"""One-off edit of report/template.html: animated model architecture (Mamba / MoE / attention stack) with forward and
training passes. Layer layout is derived in the page from the adapter's own tensors; the other figures are from the
model's public config.json (read 2 December 2026)."""
from pathlib import Path

p = Path(__file__).parent / "template.html"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("<h2>What one training step does</h2>", """<h2 id="arch">Inside the model: 52 layers and where the experts sit</h2>
<p>Nemotron 3.5 Lightning stacks three kinds of layer. A token's 2,688-number representation passes through all 52 in order; each layer adds its result back to it. The animation follows one token through the stack and opens up whichever layer it is in.</p>
<div class="card">
<div class="controls"><button id="aplay" class="on">Pause</button>
<span role="group" aria-label="Pass" style="display:flex;gap:8px;flex-wrap:wrap"><button id="a_fwd" class="on" aria-pressed="true">Forward pass (generating or scoring a token)</button><button id="a_bwd" aria-pressed="false">Training update (backward)</button></span>
<select id="aspeed" aria-label="Speed"><option value="1.7">Slow</option><option value="1" selected>Normal</option><option value="0.45">Fast</option></select>
<input id="ascrub" type="range" min="0" max="53" value="0" aria-label="Position in the stack"></div>
<div class="legend"><span><i style="background:var(--s1)"></i>M: Mamba (state-space) layer</span><span><i style="background:var(--s2)"></i>E: mixture-of-experts layer</span><span><i style="background:var(--s3)"></i>A: attention layer</span><span><i style="background:var(--t1);border-radius:50%;width:7px;height:7px"></i>LoRA adapter trained here</span></div>
<svg id="astack" viewBox="0 0 1080 96" role="img" aria-label="The 52 layers of the model in order"></svg>
<div class="grid" style="grid-template-columns:minmax(0,1.5fr) minmax(240px,1fr);gap:16px;margin-top:6px" id="agrid">
<div><h3 id="a_title"></h3><svg id="adetail" viewBox="0 0 640 210" role="img" aria-label="Inside the current layer"></svg></div>
<div><div id="a_text" style="min-height:150px"></div></div></div>
<div class="grid g4" id="a_facts" style="margin-top:10px"></div>
<p class="sub" id="a_note"></p></div>

<h2>What one training step does</h2>""")

rep(".traj{display:grid;gap:6px}", """#astack .lay rect{transition:opacity .2s,stroke-width .2s}#astack .lay text{fill:#fff;font-size:10px;font-weight:700;pointer-events:none}#astack .lay.act rect{stroke:var(--t1);stroke-width:3}#astack .lay.dim rect{opacity:.35}#astack .lay{cursor:pointer}
#astack .lora{fill:var(--t1);transition:r .2s,fill .2s}#astack .lora.hot{fill:var(--crit)}#adot{fill:var(--t1);stroke:var(--surface);stroke-width:2}
#adetail .bx rect{fill:var(--surface);stroke:var(--line);stroke-width:1.5;rx:7;transition:fill .2s,stroke .2s}#adetail .bx.on rect{fill:var(--hl);stroke:var(--t1);stroke-width:2.5}#adetail .bx text{fill:var(--t1);font-size:11.5px;font-weight:600}#adetail .bx text.s{fill:var(--t3);font-weight:400;font-size:10px}
#adetail .bx.frozen rect{stroke-dasharray:4 3}#adetail .ex{fill:var(--grid);transition:fill .25s}#adetail .ex.pick{fill:var(--s2)}#adetail .edge{fill:none;stroke:var(--line);stroke-width:1.5}
@media(max-width:820px){#agrid{grid-template-columns:1fr !important}}
.traj{display:grid;gap:6px}""")

rep("/* ---------- step loop ---------- */", r"""/* ---------- model architecture ---------- */
// Layer layout comes from the adapter itself (which module each layer's adapter attaches to); the other figures are
// from the model's public config.json: 128 routed experts, 6 active per token, 1 shared expert, 32 attention heads.
const ARCH=(()=>{const t={};D.runs.r1.x.merge_tensors.forEach(([n])=>{if(n.startsWith('mtp'))return;const i=+n.match(/layers\.(\d+)\./)[1];t[i]=n.includes('in_proj')?'M':n.includes('shared_experts')?'E':'A'});return Object.keys(t).sort((a,b)=>a-b).map(i=>t[i])})();
const AKIND={M:{name:'Mamba (state-space) layer',col:'--s1',lora:'input projection',steps:[['Input projection','2,688 → wider, LoRA here',1],['Convolution','mixes the last 4 tokens',0],['State update','running memory, 128 states per head',0],['Output projection','back to 2,688',0]],
  txt:'Keeps a running summary of everything read so far and updates it with each new token, so the cost per token does not grow with the length of the text. 23 of the 52 layers are of this kind.'},
 E:{name:'Mixture-of-experts layer',col:'--s2',lora:'shared expert',steps:[['Router','scores all 128 experts',0],['6 experts chosen','only these run for this token',0],['Shared expert','always runs, LoRA here',1],['Weighted sum','routed experts + shared expert',0]],
  txt:'Holds 128 small expert networks. A router picks 6 of them for each token, and one shared expert always runs. That is why only about 3 billion of the model\'s 30 billion parameters work on any one token. 23 of the 52 layers are of this kind.'},
 A:{name:'Attention layer',col:'--s3',lora:'q, k, v and o projections',steps:[['Query, key, value','projections, LoRA here',1],['32 heads attend','look back at earlier tokens',0],['Output projection','LoRA here',1],['Add to stream','result joins the token\'s representation',0]],
  txt:'Lets the token look directly at any earlier token, for example a number returned by a tool many lines up. Only 6 of the 52 layers are attention; the Mamba layers carry most of the sequence mixing.'}};
let aPos=0,aT=0,aLast=0,aRun=true,aBack=false,aTok=0,aShown=-9,aSub=-1;
function archPicks(layer,tok){let x=(layer*7919+tok*104729+13)>>>0;const out=new Set();while(out.size<6){x=(x*1664525+1013904223)>>>0;out.add(x%128)}return out}
function archStack(){const n=ARCH.length,bw=17,gap=2,x0=62,y=30,h=34;let g=S('path',{class:'edge',d:`M10 ${y+h/2} H 1070`,style:'fill:none;stroke:var(--line);stroke-width:1.5'});
 g+=`<g class="lay" data-p="0"><rect x="8" y="${y}" width="46" height="${h}" rx="5" fill="var(--t3)"/><text x="31" y="${y+21}" text-anchor="middle">embed</text></g>`;
 ARCH.forEach((k,i)=>{const x=x0+i*(bw+gap);g+=`<g class="lay" data-p="${i+1}" tabindex="0" role="button" aria-label="Layer ${i+1}, ${AKIND[k].name}"><rect x="${x}" y="${y}" width="${bw}" height="${h}" rx="4" fill="var(${AKIND[k].col})"/><text x="${x+bw/2}" y="${y+21}" text-anchor="middle">${k}</text></g><circle class="lora" id="alo${i}" cx="${x+bw/2}" cy="${y-9}" r="2.6"/>`;
  if(i%10===9||i===0)g+=S('text',{x:x+bw/2,y:y+h+16,'text-anchor':'middle'},i+1)});
 const xe=x0+n*(bw+gap)+2;g+=`<g class="lay" data-p="${n+1}"><rect x="${xe}" y="${y}" width="${1072-xe}" height="${h}" rx="5" fill="var(--t3)"/><text x="${(xe+1072)/2}" y="${y+21}" text-anchor="middle">out</text></g>`;
 g+=S('circle',{id:'adot',r:6,cx:31,cy:y+h+2});$('astack').innerHTML=g;
 $('astack').querySelectorAll('.lay').forEach(e=>{const go=()=>{aPos=+e.dataset.p;aT=0;archFrameDraw(0,true)};e.onclick=go;e.onkeydown=k=>{if(k.key==='Enter'||k.key===' '){k.preventDefault();go()}}})}
function archDetail(pos){const n=ARCH.length;let g='';
 if(pos===0||pos===n+1){const first=pos===0;$('a_title').textContent=first?'Embedding':'Final norm and output head';
  g=`<g class="bx on"><rect x="140" y="70" width="360" height="64"/><text x="160" y="97">${first?'Token id → 2,688 numbers':'2,688 numbers → a score for each of 131,072 tokens'}</text><text class="s" x="160" y="117">${first?'one row of a 131,072-row table; not trained in this run':'the highest-scoring token is the next piece of text; not trained in this run'}</text></g>`;
  $('adetail').innerHTML=g;$('a_text').innerHTML=`<p>${first?'The text is split into tokens. Each token starts as a list of 2,688 numbers looked up from a table, and that list is what flows through the 52 layers.':'After layer 52 the representation is normalised and turned into a score for every possible next token. In a tool-use episode the next token may be part of the model\'s reasoning, a tool call, or the final answer.'}</p>`;return}
 const k=ARCH[pos-1],K=AKIND[k];$('a_title').textContent=`Layer ${pos} of ${n}: ${K.name}`;
 const bw=132,gapx=(640-4*bw)/3,top=k==='E'?112:70;
 K.steps.forEach((st,i)=>{const x=i*(bw+gapx);g+=`<g class="bx${st[2]?'':' frozen'}" id="abx${i}"><rect x="${x}" y="${top}" width="${bw}" height="58"/><text x="${x+9}" y="${top+23}">${st[0]}</text><text class="s" x="${x+9}" y="${top+41}">${st[1]}</text></g>`;if(i<3)g+=S('path',{class:'edge',d:`M${x+bw} ${top+29} H ${x+bw+gapx}`})});
 if(k==='E'){const picks=archPicks(pos,aTok);for(let i=0;i<128;i++)g+=S('rect',{class:'ex'+(picks.has(i)?' tp':''),id:'aex'+i,x:4+(i%32)*19.8,y:8+Math.floor(i/32)*19,width:16,height:15,rx:3});
  g+=S('text',{x:4,y:100},'128 experts in this layer; the 6 chosen for this token light up (which six depends on the token; this picture is illustrative)')}
 $('adetail').innerHTML=g;
 $('a_text').innerHTML=`<p>${K.txt}</p><p class="sub">Solid boxes carry a LoRA adapter (${K.lora}); dashed boxes are frozen base weights.</p>`}
function archFrameDraw(p,force){const n=ARCH.length,bw=17,gap=2,x0=62;
 if(aPos!==aShown||force){archDetail(aPos);aShown=aPos;aSub=-1;$('ascrub').value=aPos;
  $('astack').querySelectorAll('.lay').forEach(e=>{const q=+e.dataset.p;e.classList.toggle('act',q===aPos);e.classList.toggle('dim',aBack?q>aPos:q<aPos&&false)})}
 const cx=aPos===0?31:aPos===n+1?(x0+n*(bw+gap)+2+1072)/2:x0+(aPos-1)*(bw+gap)+bw/2;$('adot').setAttribute('cx',cx);
 if(aPos>=1&&aPos<=n){const sub=Math.min(3,Math.floor(p*4)),i=aBack?3-sub:sub;if(i!==aSub){aSub=i;for(let j=0;j<4;j++)$('abx'+j)&&$('abx'+j).classList.toggle('on',j===i);
   if(ARCH[aPos-1]==='E')$('adetail').querySelectorAll('.ex').forEach(e=>e.classList.toggle('pick',e.classList.contains('tp')&&(aBack?i<=1:i>=1)))}
  ARCH.forEach((_,j)=>$('alo'+j).classList.toggle('hot',aBack&&j===aPos-1));ARCH.forEach((_,j)=>$('alo'+j).setAttribute('r',aBack&&j===aPos-1?5:2.6))}}
function archFrame(now){requestAnimationFrame(archFrame);if(!$('adot'))return;const dt=Math.min(100,now-aLast);aLast=now;if(!aRun)return;
 const n=ARCH.length,inLayer=aPos>=1&&aPos<=n,dur=(inLayer?(ARCH[aPos-1]==='E'?1500:1000):1300)*(+$('aspeed').value);
 aT+=dt;let p=aT/dur;if(p>=1){aT=0;p=0;aPos+=aBack?-1:1;if(aPos>n+1){aPos=0;aTok++}if(aPos<0){aPos=n+1;aTok++}}
 archFrameDraw(p,false)}
function arch(){archStack();aShown=-9;archFrameDraw(0,true);const n=ARCH.length,cnt=k=>ARCH.filter(x=>x===k).length,st=ST[cur-1];
 $('a_facts').innerHTML=[['Layers',`${n}`,`${cnt('M')} Mamba, ${cnt('E')} mixture-of-experts, ${cnt('A')} attention`],['Experts per MoE layer','128 + 1 shared','6 of the 128 run for each token'],
  ['Parameters','about 30 billion','about 3 billion active per token'],['Trained in this run',`${D.merge.merged_tensors-6} matrices`,'LoRA rank 32 on every layer; base weights frozen']]
  .map(v=>`<div class="tile"><div class="k">${v[0]}</div><div class="v" style="font-size:21px">${v[1]}</div><div class="d">${v[2]}</div></div>`).join('');
 archMode()}
function archMode(){const st=ST[cur-1];$('a_fwd').classList.toggle('on',!aBack);$('a_bwd').classList.toggle('on',aBack);$('a_fwd').setAttribute('aria-pressed',!aBack);$('a_bwd').setAttribute('aria-pressed',aBack);
 $('a_note').innerHTML=aBack?`<b style="color:var(--t1)">Training update.</b> After the rollouts are scored, the error signal travels back through the same 52 layers, from the output to the embedding. It passes through every box, but only the LoRA adapters (the dots, shown enlarged as the signal reaches them) are changed; the 128 routed experts, the router and all other base weights stay as they were. This happens once per training step.`
  :`<b style="color:var(--t1)">Forward pass.</b> This is what happens for every token the model reads or writes. In one training step it runs twice over the step's episodes: once in vLLM to generate them (in step ${cur}, 256 episodes of about ${f(st['Mean Generation Length'],0)} output tokens each, roughly ${f(256*st['Mean Generation Length'],0)} generated tokens) and once in the trainer to recompute their probabilities.`}
$('aplay').onclick=()=>{aRun=!aRun;$('aplay').textContent=aRun?'Pause':'Play';$('aplay').classList.toggle('on',aRun)};
$('a_fwd').onclick=()=>{aBack=false;aShown=-9;archMode()};$('a_bwd').onclick=()=>{aBack=true;aShown=-9;archMode()};
$('ascrub').oninput=e=>{aPos=+e.target.value;aT=0;archFrameDraw(0,true)};
if(matchMedia('(prefers-reduced-motion:reduce)').matches){aRun=false;$('aplay').textContent='Play';$('aplay').classList.remove('on')}
requestAnimationFrame(archFrame);

/* ---------- step loop ---------- */""")
rep(" converge();phCur=phaseChart();hCur=heat();", " converge();arch();phCur=phaseChart();hCur=heat();")
p.write_text(s, encoding="utf-8")
print("patched")
