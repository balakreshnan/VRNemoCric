"""One-off edit of report/template.html and build.py: add the retrain (run 2) as a comparison section and cost row."""
from pathlib import Path

here = Path(__file__).parent
p = here / "template.html"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("This page covers the first training run; a retrain on the corrected dataset was still in progress when it was written.</p>",
    "This page covers the first training run in detail; the retrain on the corrected dataset, which finished later the same day and whose adapter is the one now published, is compared with it <a href=\"#retrain\" style=\"color:var(--s1)\">below</a>.</p>")

rep("<h2>End-to-end flow</h2>", """<h2 id="retrain">Retrain on the corrected dataset</h2>
<p>The same recipe and seed were run again on the second dataset upload, which no longer has the ambiguous same-day double-header tasks. The retrained adapter replaced the first one on Hugging Face.</p>
<div class="card">
<div class="grid g4" id="r2tiles"></div>
<div class="legend" style="margin-top:12px"><span><i style="background:var(--s1)"></i>First run</span><span><i style="background:var(--s2)"></i>Retrain</span></div>
<div class="grid g2">
<div><h3>Average reward per step</h3><div id="r2_reward"></div></div>
<div><h3>Output tokens per episode</h3><div id="r2_len"></div></div>
<div><h3>Step time (seconds)</h3><div id="r2_time"></div></div>
<div><h3>Benchmark accuracy by task type</h3><p class="sub">Each adapter against the base model measured in the same benchmark job.</p><div id="r2_bars"></div></div>
</div>
<div class="tw" id="r2_tab" style="margin-top:10px"></div><p class="sub" id="r2_note"></p></div>

<h2>End-to-end flow</h2>""")

rep("/* ---------- flow diagram ---------- */", r"""/* ---------- retrain comparison ---------- */
function retrain(){const R=D.r2,e1=D.eval.replay,e2=R.eval,t1=e1.tuned,t2=e2.tuned,b1=e1.base,b2=e2.base,S2=R.steps,x=ST.map(s=>s.step);
 const gh1=4*TS.seconds/3600,gh2=4*R.tel.seconds/3600;
 $('r2tiles').innerHTML=[['Benchmark accuracy',`${f(100*b2.accuracy,1)}%<span class="arrow">→</span>${f(100*t2.accuracy,1)}%`,`first run ${f(100*b1.accuracy,1)}% → ${f(100*t1.accuracy,1)}%`],
  ['Output tokens per episode',`${f(b2.mean_completion_tokens,0)}<span class="arrow">→</span>${f(t2.mean_completion_tokens,0)}`,`first run ${f(b1.mean_completion_tokens,0)} → ${f(t1.mean_completion_tokens,0)}`],
  ['Tool calls per episode',`${f(b2.mean_tool_calls)}<span class="arrow">→</span>${f(t2.mean_tool_calls)}`,`first run ${f(b1.mean_tool_calls)} → ${f(t1.mean_tool_calls)}`],
  ['Training GPU energy',`${f(R.tel.totals.gpu_energy_kwh)} kWh`,`first run ${f(TS.totals.gpu_energy_kwh)} kWh; ${f(gh2,1)} against ${f(gh1,1)} GPU-hours`]]
  .map(v=>`<div class="tile"><div class="k">${v[0]}</div><div class="v" style="font-size:22px">${v[1]}</div><div class="d">${v[2]}</div></div>`).join('');
 const two=(k,nm)=>[{n:'First run',v:ST.map(s=>s[k]??null),c:'var(--s1)'},{n:'Retrain',v:S2.map(s=>s[k]??null),c:'var(--s2)'}];
 lineChart($('r2_reward'),{x,series:two('Avg Reward'),min:.8,max:1,fmt:v=>f(v,3),xname:'Step',xticks:[0,14,29,44,59],label:'Average reward per step, both runs'});
 lineChart($('r2_len'),{x,series:two('Mean Generation Length'),min:0,fmt:v=>f(v,0),xname:'Step',xticks:[0,14,29,44,59],label:'Output tokens per episode, both runs'});
 lineChart($('r2_time'),{x,series:two('Total step time'),min:0,fmt:v=>f(v,0)+' s',xname:'Step',xticks:[0,14,29,44,59],label:'Step time, both runs'});
 const qs=Object.keys(t2.by_type).sort(),W=520,H=200,L=40,Rr=8,T=10,B=50,lo=.9,gw=(W-L-Rr)/qs.length,Y=v=>T+(H-T-B)*(1-(Math.max(lo,v)-lo)/(1-lo));let g='';
 [.9,.925,.95,.975,1].forEach(v=>g+=S('line',{class:'gridl',x1:L,x2:W-Rr,y1:Y(v),y2:Y(v)})+S('text',{x:L-6,y:Y(v)+4,'text-anchor':'end'},f(v*100,1)+'%'));
 qs.forEach((q,i)=>{const cx=L+i*gw+gw/2;[[t1.by_type[q].accuracy,'--s1','First run',-7],[t2.by_type[q].accuracy,'--s2','Retrain',7]].forEach(([v,c,nm,dx])=>{g+=S('line',{x1:cx+dx,x2:cx+dx,y1:Y(lo),y2:Y(v),stroke:`var(${c})`,'stroke-width':2})+S('circle',{class:'bb',cx:cx+dx,cy:Y(v),r:5,fill:`var(${c})`,stroke:'var(--surface)','stroke-width':2,'data-t':`<b>${q}</b><br>${nm}: <b>${pct(v)}</b><br>base in that job: ${pct((nm==='Retrain'?b2:b1).by_type[q].accuracy)}`})});
  g+=`<text x="${cx}" y="${H-B+14}" text-anchor="end" transform="rotate(-35 ${cx} ${H-B+14})">${q.replace('_',' ')}</text>`});
 $('r2_bars').innerHTML=S('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':'Adapter accuracy by task type, both runs; axis starts at 90%'},g)+'<p class="sub">Dots, not bars: the axis starts at 90% to separate values that are all close to 100%.</p>';
 $('r2_bars').querySelectorAll('.bb').forEach(r=>{r.onmousemove=e=>showTip(e,r.dataset.t);r.onmouseleave=hideTip});
 const row=(n,a,b,c,d)=>`<tr><td>${n}</td><td class="n">${a}</td><td class="n">${b}</td><td class="n">${c}</td><td class="n">${d}</td></tr>`;
 $('r2_tab').innerHTML=`<table><tr><th>Measure</th><th class="n">Base (first run's job)</th><th class="n">First adapter</th><th class="n">Base (retrain's job)</th><th class="n">Retrained adapter</th></tr>`+
  row('Accuracy',pct(b1.accuracy),pct(t1.accuracy),pct(b2.accuracy),pct(t2.accuracy))+row('Solved in at least 1 of 4 episodes',pct(b1.pass_at_k),pct(t1.pass_at_k),pct(b2.pass_at_k),pct(t2.pass_at_k))+
  row('Tool calls per episode',f(b1.mean_tool_calls),f(t1.mean_tool_calls),f(b2.mean_tool_calls),f(t2.mean_tool_calls))+row('Output tokens per episode',f(b1.mean_completion_tokens,0),f(t1.mean_completion_tokens,0),f(b2.mean_completion_tokens,0),f(t2.mean_completion_tokens,0))+
  row('Episodes ending in an empty visible reply',pct(b1.empty_final_rate),pct(t1.empty_final_rate),pct(b2.empty_final_rate),pct(t2.empty_final_rate))+
  row('Energy per correct answer',f(b1.mwh_per_correct_answer,1)+' mWh',f(t1.mwh_per_correct_answer,1)+' mWh',f(b2.mwh_per_correct_answer,1)+' mWh',f(t2.mwh_per_correct_answer,1)+' mWh')+
  row('milestone accuracy',pct(b1.by_type.milestone.accuracy),pct(t1.by_type.milestone.accuracy),pct(b2.by_type.milestone.accuracy),pct(t2.by_type.milestone.accuracy))+
  row('Training tasks available','','95,788','',f(R.train_tasks,0))+row('Mean relative weight change','',f(100*D.merge.rel_change_mean,2)+'%','',f(100*R.merge.rel_change_mean,2)+'%')+'</table>';
 const d=Math.round((t2.accuracy-t1.accuracy)*t2.episodes);
 $('r2_note').textContent=`The two adapters were benchmarked in separate jobs on the same 600 tasks, each alongside the base model; the base model itself differs by ${f(100*Math.abs(b2.accuracy-b1.accuracy),2)} points between the two jobs, which is sampling variation. The adapters differ by ${f(100*(t2.accuracy-t1.accuracy),2)} points, or ${Math.abs(d)} of ${f(t2.episodes,0)} episodes, from one seed each, so this does not show that the retrain is more accurate. It is consistently shorter and uses fewer tool calls.`}

/* ---------- flow diagram ---------- */""")

rep("function renderAll(){tiles();cmp();flow();", "function renderAll(){tiles();cmp();retrain();flow();")

# training cost: add the retrain as a second row
rep("""['NeMo RL (GRPO) + LoRA, 60 steps, tool-use agent task','Nemotron-3.5-Lightning-30B-A3B',`4 × ${f(TS.seconds/3600)} h`,gh,`${pct(b.accuracy)} → ${pct(t.accuracy)}`,`${f(b.mean_completion_tokens,0)} → ${f(t.mean_completion_tokens,0)}`,'SGLang agent benchmark',0]];""",
    """['First run: NeMo RL (GRPO) + LoRA, 60 steps, tool-use agent task','Nemotron-3.5-Lightning-30B-A3B',`4 × ${f(TS.seconds/3600)} h`,gh,`${pct(b.accuracy)} → ${pct(t.accuracy)}`,`${f(b.mean_completion_tokens,0)} → ${f(t.mean_completion_tokens,0)}`,'SGLang agent benchmark',0],
 ['Retrain on the corrected dataset, same recipe','Nemotron-3.5-Lightning-30B-A3B',`4 × ${f(D.r2.tel.seconds/3600)} h`,4*D.r2.tel.seconds/3600,`${pct(D.r2.eval.base.accuracy)} → ${pct(D.r2.eval.tuned.accuracy)}`,`${f(D.r2.eval.base.mean_completion_tokens,0)} → ${f(D.r2.eval.tuned.mean_completion_tokens,0)}`,'SGLang agent benchmark',0]];""")
rep("$('cost_note').textContent=`This run's ${f(gh,1)} GPU-hours are", "$('cost_note').textContent=`The first run's ${f(gh,1)} GPU-hours are")
rep("It used ${f(TS.totals.gpu_energy_kwh)} kWh of GPU energy.`}", "It used ${f(TS.totals.gpu_energy_kwh)} kWh of GPU energy; the retrain used ${f(D.r2.tel.totals.gpu_energy_kwh)} kWh.`}")
rep("<p>Compute used by this training run and what it bought on the benchmark.</p>", "<p>Compute used by the two training runs and what each bought on the benchmark.</p>")
rep("tr.this td{background:var(--hl);font-weight:600}", "tr.this td{font-weight:600}")
rep("['Caveat: scope.',`One training run, one seed,", "['Caveat: scope.',`Two training runs with the same seed,")
p.write_text(s, encoding="utf-8")

b = here / "build.py"
t = b.read_text(encoding="utf-8")
old = "blob = json.dumps(data"
assert t.count(old) == 1
b.write_text(t.replace(old, 'data["r2"] = json.loads((here / "run2_data.json").read_text(encoding="utf-8"))   # the retrain on the corrected dataset\n' + old), encoding="utf-8")
print("patched")
