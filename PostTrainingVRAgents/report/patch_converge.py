"""One-off edit of report/template.html: an animation of all 60 steps showing how the run converges."""
from pathlib import Path

p = Path(__file__).parent / "template.html"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("<h2>Training playback</h2>", """<h2 id="converge">All 60 steps: how the run converges</h2>
<p>The whole run in one animation. Each step repeats the loop above; as the steps go by, the task types that started far apart close in on 100%, more of the 256 episodes come out correct, and episodes get shorter and need fewer tool calls.</p>
<div class="card">
<div class="controls"><button id="cvplay">Play</button><select id="cvspeed" aria-label="Playback speed"><option value="420">Slow</option><option value="200" selected>Normal</option><option value="90">Fast</option></select><input id="cvscrub" type="range" min="1" max="60" value="1" aria-label="Training step"><span id="cvstep" style="min-width:110px;font-size:20px;font-weight:650;font-variant-numeric:tabular-nums"></span></div>
<div class="cvgrid">
<div><h3>Accuracy of each task type, step by step</h3>
<div class="legend"><span><i style="background:var(--s1)"></i>Average reward</span><span><i style="background:var(--t3)"></i>Each of the 10 task types</span><span><i style="background:var(--s1);opacity:.25"></i>Range between weakest and strongest type</span></div>
<div id="cv_chart"></div></div>
<div>
<h3>The step's 256 episodes</h3><p class="sub" id="cv_wlabel"></p><div id="cv_waffle"></div>
<h3 style="margin-top:12px">Compared with the start of the run</h3><div id="cv_bars"></div>
</div></div>
<p id="cv_cap" style="min-height:48px;color:var(--t1);margin-top:8px"></p></div>

<h2>Training playback</h2>""")
rep(".traj{display:grid;gap:6px}", """.cvgrid{display:grid;grid-template-columns:minmax(0,2fr) minmax(250px,1fr);gap:18px;align-items:start}@media(max-width:820px){.cvgrid{grid-template-columns:1fr}}
#cv_waffle rect{transition:fill .25s}#cv_bars .cmprow{grid-template-columns:104px 1fr 96px;margin:7px 0}#cv_bars .bar{transition:width .3s linear}#cv_bars .lab{font-size:12.5px}
.traj{display:grid;gap:6px}""")
rep("/* ---------- playback ---------- */", r"""/* ---------- convergence of the whole run ---------- */
let cvI=1,cvTimer=null,cvAuto=false,CV=null;
function convBuild(){const types=Object.keys(BT[0].by).sort(),nb=BT.length;
 // each type's accuracy, averaged over the last three rollout batches (a batch has about 25 episodes of each type)
 const sm=types.map(q=>BT.map((b,i)=>{const w=BT.slice(Math.max(0,i-2),i+1).map(x=>x.by[q]).filter(v=>v!=null);return w.length?w.reduce((a,v)=>a+v,0)/w.length:null}));
 const W=700,H=300,L=44,R=14,T=12,B=28,lo=.4,X=st=>L+(W-L-R)*(st-1)/59,Y=v=>T+(H-T-B)*(1-(Math.max(lo,v)-lo)/(1-lo)),bx=i=>X(1+59*i/(nb-1));
 let g='';[.4,.6,.8,1].forEach(v=>g+=S('line',{class:'gridl',x1:L,x2:W-R,y1:Y(v),y2:Y(v)})+S('text',{x:L-6,y:Y(v)+4,'text-anchor':'end'},v*100+'%'));
 [1,15,30,45,60].forEach(st=>g+=S('text',{x:X(st),y:H-8,'text-anchor':'middle'},'step '+st));
 const mx=BT.map((_,i)=>Math.max(...sm.map(a=>a[i]??0))),mn=BT.map((_,i)=>Math.min(...sm.map(a=>a[i]??1)));
 const band='M'+mx.map((v,i)=>bx(i).toFixed(1)+' '+Y(v).toFixed(1)).join('L')+'L'+mn.map((v,i)=>bx(i).toFixed(1)+' '+Y(v).toFixed(1)).reverse().join('L')+'Z';
 g+=`<clipPath id="cvclip"><rect id="cvclipr" x="${L}" y="0" width="0" height="${H}"/></clipPath><g clip-path="url(#cvclip)">`+S('path',{d:band,fill:'var(--s1)',opacity:.14});
 sm.forEach(a=>g+=S('path',{d:a.map((v,i)=>(i?'L':'M')+bx(i).toFixed(1)+' '+Y(v??1).toFixed(1)).join(''),fill:'none',stroke:'var(--t3)','stroke-width':1.2,opacity:.75}));
 g+=S('path',{d:ST.map((x,i)=>(i?'L':'M')+X(x.step).toFixed(1)+' '+Y(x['Avg Reward']).toFixed(1)).join(''),fill:'none',stroke:'var(--s1)','stroke-width':3,'stroke-linejoin':'round'})+'</g>';
 g+=S('line',{id:'cvcur',x1:L,x2:L,y1:T,y2:H-B,stroke:'var(--t1)','stroke-width':1.5})+S('circle',{id:'cvworst',r:5,fill:'var(--surface)',stroke:'var(--t1)','stroke-width':2,cx:L,cy:T})+`<text id="cvworstt" x="${L}" y="${T}" style="fill:var(--t1);font-weight:600"></text>`;
 $('cv_chart').innerHTML=S('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':'Accuracy of each task type converging over the 60 steps; the axis starts at 40%'},g)+'<p class="sub">The axis starts at 40%. Grey lines are averages over the last three rollout batches.</p>';
 let wf='';for(let i=0;i<256;i++)wf+=S('rect',{x:(i%32)*10,y:Math.floor(i/32)*10,width:8,height:8,rx:2,fill:'var(--grid)'});
 $('cv_waffle').innerHTML=S('svg',{viewBox:'0 0 320 80',role:'img','aria-label':'256 episodes of the step, correct and wrong'},wf);
 const base={tok:ST[0]['Mean Generation Length'],calls:BT[0].calls,sec:Math.max(...ST.slice(1,4).map(x=>x['Total step time']))};
 $('cv_bars').innerHTML=[['Output tokens','tok'],['Tool calls','calls'],['Step time','sec']].map(r=>`<div class="cmprow"><span class="lab">${r[0]}</span><div class="trk"><div class="bar" id="cvb_${r[1]}" style="background:var(--s2)"></div></div><span class="val" id="cvv_${r[1]}" style="font-size:13px"></span></div>`).join('');
 CV={types,sm,X,Y,bx,L,W,R,nb,base}}
function convSet(st){if(!CV)return;cvI=Math.max(1,Math.min(60,st));$('cvscrub').value=cvI;const {types,sm,X,Y,L,W,R,nb,base}=CV,x=X(cvI),bi=Math.min(nb-1,Math.round((cvI-1)/59*(nb-1))),step=ST[cvI-1],bt=BT[bi];
 $('cvclipr').setAttribute('width',x-L+1);$('cvcur').setAttribute('x1',x);$('cvcur').setAttribute('x2',x);
 let wi=0;sm.forEach((a,i)=>{if((a[bi]??1)<(sm[wi][bi]??1))wi=i});const wv=sm[wi][bi]??1,right=x>W-R-170;
 $('cvworst').setAttribute('cx',x);$('cvworst').setAttribute('cy',Y(wv));const tx=$('cvworstt');tx.setAttribute('x',right?x-10:x+10);tx.setAttribute('y',Y(wv)+(wv>.9?16:4));tx.setAttribute('text-anchor',right?'end':'start');tx.textContent=`weakest: ${types[wi].replace(/_/g,' ')} ${f(100*wv,0)}%`;
 const ok=Math.round(bt.acc*256);[...$('cv_waffle').querySelectorAll('rect')].forEach((r,i)=>r.setAttribute('fill',i<ok?'var(--s1)':'var(--crit)'));
 $('cv_wlabel').innerHTML=`<b style="color:var(--t1)">${ok}</b> of 256 correct, <b style="color:var(--t1)">${256-ok}</b> wrong (rollout batch nearest to this step)`;
 const cur={tok:step['Mean Generation Length'],calls:bt.calls,sec:step['Total step time']},fm={tok:v=>f(v,0),calls:v=>f(v,2),sec:v=>f(v,0)+' s'};
 Object.keys(cur).forEach(k=>{$('cvb_'+k).style.width=Math.min(100,100*cur[k]/base[k])+'%';$('cvv_'+k).textContent=`${fm[k](cur[k])} (${cur[k]<=base[k]?'−':'+'}${f(100*Math.abs(1-cur[k]/base[k]),0)}%)`});
 $('cvstep').textContent=`Step ${cvI} / 60`;
 const spread=Math.max(...sm.map(a=>a[bi]??0))-wv;
 $('cv_cap').innerHTML=cvI<60?`Reward <b>${f(step['Avg Reward'],3)}</b>. The task types are spread over <b>${f(100*spread,0)} points</b>, from ${f(100*wv,0)}% (${types[wi].replace(/_/g,' ')}) to ${f(100*(wv+spread),0)}%.`
  :`<b>Converged.</b> Reward went from ${f(ST[0]['Avg Reward'],2)} to ${f(step['Avg Reward'],2)}; the spread between task types closed from ${f(100*(Math.max(...sm.map(a=>a[2]??0))-Math.min(...sm.map(a=>a[2]??1))),0)} points to ${f(100*spread,0)}; output tokens fell from ${f(base.tok,0)} to ${f(cur.tok,0)} and tool calls from ${f(base.calls,2)} to ${f(cur.calls,2)} per episode. Most of the change happened in the first 15 steps; after that the run mainly got shorter and steadier.`}
function cvStop(){clearInterval(cvTimer);cvTimer=null;$('cvplay').textContent=cvI>=60?'Replay':'Play';$('cvplay').classList.remove('on')}
function cvGo(){if(cvI>=60)convSet(1);cvTimer=setInterval(()=>{if(cvI>=60){cvStop();return}convSet(cvI+1)},+$('cvspeed').value);$('cvplay').textContent='Pause';$('cvplay').classList.add('on')}
$('cvplay').onclick=()=>{if(cvTimer)cvStop();else cvGo()};$('cvspeed').onchange=()=>{if(cvTimer){cvStop();cvGo()}};$('cvscrub').oninput=e=>{if(cvTimer)cvStop();convSet(+e.target.value)};
function converge(){if(cvTimer)cvStop();convBuild();convSet(cvAuto?60:1);$('cvplay').textContent=cvAuto?'Replay':'Play';
 if(!cvAuto&&'IntersectionObserver' in window&&!matchMedia('(prefers-reduced-motion:reduce)').matches){const io=new IntersectionObserver(e=>{if(e.some(x=>x.isIntersecting)&&!cvAuto){cvAuto=true;cvGo();io.disconnect()}},{threshold:.5});io.observe($('cv_chart'))}}

/* ---------- playback ---------- */""")
rep("function renderAll(){tiles();cmp();retrain();flow();stack();", "function renderAll(){tiles();cmp();retrain();flow();stack();")
rep(" phCur=phaseChart();hCur=heat();", " converge();phCur=phaseChart();hCur=heat();")
p.write_text(s, encoding="utf-8")
print("patched")
