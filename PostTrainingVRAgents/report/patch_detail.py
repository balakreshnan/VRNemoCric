"""One-off edit of report/template.html: loss and KL charts, per-GPU telemetry playback, benchmark detail, weight changes.

Kept for the record of what was added; running it twice fails on purpose (every anchor must match exactly once).
"""
from pathlib import Path

here = Path(__file__).parent
p = here / "template.html"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


# A. loss and KL
rep("""<div><h3>Step time by phase (seconds)</h3>""", """<div><h3>Training loss per step</h3><p class="sub">GRPO loss on the step's 256 episodes. It is not expected to fall steadily: it depends on that step's advantages.</p><div id="c_loss"></div></div>
<div><h3>Generation KL error per step</h3><p class="sub">Gap between the token probabilities vLLM sampled with and the ones the trainer recomputes. Small values mean rollouts and training agree.</p><div id="c_kl"></div></div>
<div><h3>Step time by phase (seconds)</h3>""")
rep("let cur=1,timer=null,sub=0,chR,chL;", "let cur=1,timer=null,sub=0,chR,chL,chLo,chK;")
rep(" chR.cursor(cur-1);chL.cursor(cur-1);", " chR.cursor(cur-1);chL.cursor(cur-1);chLo.cursor(cur-1);chK.cursor(cur-1);")
rep(" phCur=phaseChart();hCur=heat();", r""" chLo=lineChart($('c_loss'),{x:ST.map(s=>s.step),series:[{n:'Loss',v:ST.map(s=>s.Loss??null),c:'var(--s3)'}],fmt:v=>f(v,1),xname:'Step',xticks:[0,14,29,44,59],label:'Training loss per step'});
 chK=lineChart($('c_kl'),{x:ST.map(s=>s.step),series:[{n:'KL error',v:ST.map(s=>s['Generation KL Error']??null),c:'var(--s4)'}],min:0,fmt:v=>f(v,4),xname:'Step',xticks:[0,14,29,44,59],label:'Generation KL error per step'});
 phCur=phaseChart();hCur=heat();""")

# B. per-GPU playback
rep("""<div class="grid g3" id="tanim" style="margin-top:10px"></div></div>""", """<div class="grid g3" id="tanim" style="margin-top:10px"></div>
<h3 style="margin-top:14px">Each GPU separately</h3><p class="sub">The four GPUs of whichever node was running at that time.</p>
<div class="legend"><span><i style="background:var(--s1)"></i>GPU 0</span><span><i style="background:var(--s2)"></i>GPU 1</span><span><i style="background:var(--s3)"></i>GPU 2</span><span><i style="background:var(--s4)"></i>GPU 3</span></div>
<div class="grid g2" id="tgpu"></div></div>""")
rep("let tCh=[],tI=0,tTimer=null,tDefs=[],tMeta=null;", "let tCh=[],tChG=[],tI=0,tTimer=null,tDefs=[],tMeta=null;")
rep(" $('tscrub').max=ts.length-1;telSet(tI)}", r""" const G=D.x.gpu_ts,gd=[['Utilisation','%','util',0,0,100],['Power','W','power',0],['Memory used','GiB','mem',0,0],['Temperature','°C','temp',1]];
 $('tgpu').innerHTML=gd.map((d,i)=>`<div><h3>${d[0]} (${d[1]})</h3><div id="tg${i}"></div></div>`).join('');
 tChG=gd.map((d,i)=>lineChart($('tg'+i),{x,series:[0,1,2,3].map(g=>({n:'GPU '+g,v:G[d[2]][g],c:`var(--s${g+1})`})),fmt:v=>f(v,d[3])+' '+d[1],min:d[4],max:d[5],h:150,bands,xfmt:v=>f(v,0)+' min',label:d[0]+' per GPU'}));
 $('tscrub').max=ts.length-1;telSet(tI)}""")
rep(" tCh.forEach(c=>c.reveal(tI));", " tCh.forEach(c=>c.reveal(tI));tChG.forEach(c=>c.reveal(tI));")

# C and D. new sections
rep("<h2>Training cost</h2>", """<h2>Benchmark in detail</h2>
<p>The same 2,400 episodes per model, looked at as distributions and tool-call patterns.</p>
<div class="card">
<div class="legend"><span><i style="background:var(--s1)"></i>Base model</span><span><i style="background:var(--s2)"></i>Base + adapter</span></div>
<div class="grid g2">
<div><h3>Output tokens per episode</h3><div id="h_tok"></div></div>
<div><h3>Seconds per episode (64 running at once)</h3><div id="h_sec"></div></div>
<div><h3>Model turns per episode</h3><div id="h_turn"></div></div>
<div><h3>Tasks by how many of their 4 episodes were correct</h3><div id="h_pass"></div></div>
</div>
<h3 style="margin-top:14px">Most common tool-call sequences</h3>
<div class="grid g2"><div class="tw" id="t_seq_b"></div><div class="tw" id="t_seq_t"></div></div>
<h3 style="margin-top:14px">Use of the calculate tool by task type</h3><div class="tw" id="t_calc"></div>
<h3 style="margin-top:14px">Failures</h3><p id="failp"></p><div class="tw" id="t_fail"></div></div>

<h2>What changed in the weights</h2>
<p>Relative change of each of the 99 weight matrices the adapter touches (size of the merged update divided by the size of the original weight), by layer.</p>
<div class="card"><div class="legend"><span><i style="background:var(--s1)"></i>Mamba input projection</span><span><i style="background:var(--s2)"></i>Attention q/k/v/o projections</span><span><i style="background:var(--s3)"></i>Shared-expert MLP</span></div>
<div id="c_w"></div><div class="tw" id="t_w"></div><p class="sub" id="w_note"></p></div>

<h2>Training cost</h2>""")
rep("/* ---------- training cost ---------- */", r"""/* ---------- benchmark detail ---------- */
function gbars(el,labels,vb,vt,label){const W=520,H=190,L=40,R=8,T=10,B=40,n=labels.length,gw=(W-L-R)/n,sb=vb.reduce((a,x)=>a+x,0)||1,st=vt.reduce((a,x)=>a+x,0)||1,max=Math.max(...vb.map(v=>v/sb),...vt.map(v=>v/st))*1.1||1;const Y=v=>T+(H-T-B)*(1-v/max);let g='';
 ticks(0,max*100,4).forEach(t=>g+=S('line',{class:'gridl',x1:L,x2:W-R,y1:Y(t/100),y2:Y(t/100)})+S('text',{x:L-6,y:Y(t/100)+4,'text-anchor':'end'},t+'%'));
 labels.forEach((lb,i)=>{const bw=gw*.36,x=L+i*gw+gw*.12;[[vb[i]/sb,vb[i],'--s1','Base'],[vt[i]/st,vt[i],'--s2','Adapter']].forEach(([v,c,col,nm],j)=>{if(v>0)g+=S('rect',{class:'bb',x:x+j*(bw+2),y:Y(v),width:bw,height:H-B-Y(v),rx:3,fill:`var(${col})`,'data-t':`<b>${lb}</b><br>${nm}: <b>${f(100*v,1)}%</b> (${f(c,0)})`})});
  g+=S('text',{x:x+bw+1,y:H-B+14,'text-anchor':'middle'},lb)});
 el.innerHTML=S('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':label},g);el.querySelectorAll('.bb').forEach(r=>{r.onmousemove=e=>showTip(e,r.dataset.t);r.onmouseleave=hideTip})}
function benchDetail(){const X=D.x.bench,bb=X.base,tt=X.tuned,rng=e=>e.map((v,i)=>i<e.length-1?`${v}–${e[i+1]}`:`${v}+`);
 gbars($('h_tok'),rng(X.tok_edges),bb.tok,tt.tok,'Output tokens per episode');gbars($('h_sec'),rng(X.sec_edges),bb.sec,tt.sec,'Seconds per episode');
 const tk=[...new Set([...Object.keys(bb.turns),...Object.keys(tt.turns)])].sort((a,c)=>a-c);gbars($('h_turn'),tk.map(k=>k+' turns'),tk.map(k=>bb.turns[k]||0),tk.map(k=>tt.turns[k]||0),'Model turns per episode');
 const pk=['0','1','2','3','4'];gbars($('h_pass'),pk.map(k=>k+' of 4'),pk.map(k=>bb.passk[k]||0),pk.map(k=>tt.passk[k]||0),'Tasks by correct episodes');
 const seq=(m,nm)=>`<table><tr><th>${nm}: sequence</th><th class="n">Episodes</th><th class="n">Share</th><th class="n">Correct</th></tr>${m.seqs.map(([q,c])=>`<tr><td>${q}</td><td class="n">${f(c,0)}</td><td class="n">${f(100*c/m.n,1)}%</td><td class="n">${pct(m.seq_correct[q])}</td></tr>`).join('')}</table>`;
 $('t_seq_b').innerHTML=seq(bb,'Base model');$('t_seq_t').innerHTML=seq(tt,'Base + adapter');
 $('t_calc').innerHTML=`<table><tr><th>Task type</th><th class="n">Base: episodes using calculate</th><th class="n">Adapter: episodes using calculate</th><th class="n">Base tool calls</th><th class="n">Adapter tool calls</th><th class="n">Base accuracy</th><th class="n">Adapter accuracy</th></tr>${Object.keys(bb.calc).map(q=>`<tr><td>${q}</td><td class="n">${f(100*bb.calc[q].calc,1)}%</td><td class="n">${f(100*tt.calc[q].calc,1)}%</td><td class="n">${f(bb.calc[q].calls)}</td><td class="n">${f(tt.calc[q].calls)}</td><td class="n">${pct(bb.calc[q].acc)}</td><td class="n">${pct(tt.calc[q].acc)}</td></tr>`).join('')}</table>`;
 const fl=m=>`${m.fail.total} of ${f(m.n,0)} episodes failed (${m.fail.wrong_number} wrong number, ${m.fail.no_answer_line} without a final-answer line, ${m.fail.unfinished} unfinished)`;
 $('failp').innerHTML=`<b>Base model:</b> ${fl(bb)}. <b>Base + adapter:</b> ${fl(tt)}. The adapter's failures are listed below${tt.fail.total>tt.wrong_examples.length?` (first ${tt.wrong_examples.length})`:''}.`;
 $('t_fail').innerHTML=`<table><tr><th>Task</th><th>Type</th><th class="n">Gold</th><th class="n">Answered</th><th>Tool calls</th><th>calculate expression</th></tr>${tt.wrong_examples.map(w=>`<tr><td>${w.qid}</td><td>${w.qtype}</td><td class="n">${w.gold}</td><td class="n">${w.pred}</td><td>${w.calls.join(' → ')}</td><td>${w.expr||'(none: arithmetic done without the tool)'}</td></tr>`).join('')}</table>`}

/* ---------- weights ---------- */
function weights(){const M=D.x.merge_tensors.map(([n,v])=>{const mt=n.startsWith('mtp'),li=+n.match(/layers\.(\d+)\./)[1],k=n.includes('in_proj')?0:n.includes('shared_experts')?2:1;return {n,v:100*v,mt,li,k}});
 const bk=M.filter(m=>!m.mt),W=1060,H=230,L=46,R=12,T=12,B=30,maxL=Math.max(...bk.map(m=>m.li)),maxV=Math.max(...bk.map(m=>m.v))*1.08;const X=l=>L+(W-L-R)*l/maxL,Y=v=>T+(H-T-B)*(1-v/maxV);let g='';
 ticks(0,maxV,4).forEach(t=>g+=S('line',{class:'gridl',x1:L,x2:W-R,y1:Y(t),y2:Y(t)})+S('text',{x:L-6,y:Y(t)+4,'text-anchor':'end'},f(t,1)+'%'));
 for(let l=0;l<=maxL;l+=5)g+=S('text',{x:X(l),y:H-10,'text-anchor':'middle'},'layer '+l);
 bk.forEach(m=>g+=S('circle',{class:'wp',cx:X(m.li),cy:Y(m.v),r:4.5,fill:`var(--s${m.k+1})`,stroke:'var(--surface)','stroke-width':2,'data-t':`<b>${m.n.replace('backbone.','').replace('.weight','')}</b><br>relative change <b>${f(m.v,2)}%</b>`}));
 $('c_w').innerHTML=S('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':'Relative weight change by layer'},g);$('c_w').querySelectorAll('.wp').forEach(r=>{r.onmousemove=e=>showTip(e,r.dataset.t);r.onmouseleave=hideTip});
 const nm=['Mamba input projection','Attention q/k/v/o projections','Shared-expert MLP'],rows=nm.map((x,k)=>{const a=bk.filter(m=>m.k===k).map(m=>m.v);return [x,a.length,a.reduce((p,c)=>p+c,0)/a.length,Math.max(...a)]});
 $('t_w').innerHTML=`<table><tr><th>Module type</th><th class="n">Matrices</th><th class="n">Mean relative change</th><th class="n">Largest</th></tr>${rows.map(r=>`<tr><td>${r[0]}</td><td class="n">${r[1]}</td><td class="n">${f(r[2],2)}%</td><td class="n">${f(r[3],2)}%</td></tr>`).join('')}</table>`;
 const mt=M.filter(m=>m.mt);$('w_note').textContent=`The chart shows the ${bk.length} matrices of the main network. The other ${mt.length} belong to the checkpoint's multi-token-prediction layers; their adapter tensors ${mt.every(m=>m.v===0)?'are all zero, so those layers were not changed':'changed by up to '+f(Math.max(...mt.map(m=>m.v)),2)+'%'}. Hover a point for the matrix name.`}

/* ---------- training cost ---------- */""")
rep("showEx();bench();cost();", "showEx();bench();benchDetail();weights();cost();")
p.write_text(s, encoding="utf-8")

b = here / "build.py"
t = b.read_text(encoding="utf-8")
old = "blob = json.dumps(data"
assert t.count(old) == 1
b.write_text(t.replace(old, 'data["x"] = json.loads((here / "run1_data2.json").read_text(encoding="utf-8"))   # per-GPU traces, benchmark distributions, adapter changes\n' + old), encoding="utf-8")
print("patched")
