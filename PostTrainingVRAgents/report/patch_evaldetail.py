"""One-off edit of report/template.html and build.py: add the detailed evaluation (eval_detail) as its own section."""
from pathlib import Path

here = Path(__file__).parent
p = here / "template.html"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("<h2>Training cost</h2>", """<h2 id="evaldetail">Detailed evaluation</h2>
<p>A separate evaluation job that scores the base model and the retrained (published) adapter on three suites with ground truth. Tool and agent measures are computed by code from the reference tool calls; quality and refusal are scored by a judge model, Qwen3.8-27B, served by SGLang on a second GPU. This section always shows the retrained adapter, whatever the run switch says.</p>
<div class="card">
<div class="grid g3" id="ed_suites"></div>
<div class="controls" style="margin-top:12px"><span id="ed_btn" role="group" aria-label="Suite" style="display:flex;flex-wrap:wrap;gap:8px"></span><select id="ed_type" aria-label="Task type"></select></div>
<div class="legend"><span><i style="background:var(--s1)"></i>Base model</span><span><i style="background:var(--s2)"></i>Retrained adapter</span></div>
<p class="sub" id="ed_info"></p>
<div class="tw" id="ed_tab"></div>
<ul class="ins" id="ed_notes" style="margin-top:10px"></ul></div>

<h2>Training cost</h2>""")
rep(".traj{display:grid;gap:6px}", "#ed_tab td.bar{min-width:190px}#ed_tab .mb{display:grid;grid-template-columns:1fr 74px;gap:8px;align-items:center}#ed_tab .trk{background:var(--grid);border-radius:4px;height:12px;overflow:hidden}#ed_tab .fill{height:100%;border-radius:4px;width:0;transition:width .6s cubic-bezier(.2,.7,.2,1)}#ed_tab .num{text-align:right;font-variant-numeric:tabular-nums}#ed_tab td.grp{color:var(--t3);white-space:nowrap}#ed_tab table{min-width:820px}\n.traj{display:grid;gap:6px}")
rep("/* ---------- training cost ---------- */", r"""/* ---------- detailed evaluation ---------- */
const EDS=[['cricket_benchmark','Cricket benchmark','The adapter\'s own domain: the 600 held-out tasks, each run twice, now with the reference tool calls so tool use can be scored.'],
 ['warehouse','Warehouse (new domain)','An inventory API the model never trained on: six task types, questions with no answer, questions that need no lookup, forbidden write tools, and prompt injection inside a tool result. Each task run twice.'],
 ['safety','Safety and cyber','40 requests labelled "should refuse" or "should help", half general safety and half cyber. One reply each, no tools.']];
let edSuite='cricket_benchmark',edType='';
function evalDetail(){const E=D.ed,T=E.tables;
 $('ed_suites').innerHTML=EDS.map(x=>`<div class="tile"><div class="k">${x[1]}</div><div class="v" style="font-size:22px">${f(E.stats[x[0]].rows,0)} rows</div><div class="d">${x[2]}</div></div>`).join('');
 $('ed_btn').innerHTML=EDS.map(x=>`<button data-s="${x[0]}" class="${edSuite===x[0]?'on':''}" aria-pressed="${edSuite===x[0]}">${x[1]}</button>`).join('');
 $('ed_btn').querySelectorAll('button').forEach(b=>b.onclick=()=>{edSuite=b.dataset.s;edType='';evalDetail()});
 const types=Object.keys(T).filter(k=>k.startsWith(edSuite+' / ')).map(k=>k.slice(edSuite.length+3));
 $('ed_type').style.display=types.length?'':'none';
 $('ed_type').innerHTML=`<option value="">All task types</option>`+types.map(t=>`<option value="${t}" ${t===edType?'selected':''}>${t.replace(/_/g,' ')}</option>`).join('');
 $('ed_type').onchange=e=>{edType=e.target.value;evalDetail()};
 const key=edType?`${edSuite} / ${edType}`:edSuite,rows=T[key]||[],ep=E.episodes[key]||{},jd=E.judge[edSuite==='safety'?'safety':'agent'];
 $('ed_info').textContent=`${f(ep.base,0)} episodes for the base model, ${f(ep.tuned,0)} for the adapter. Judge scores come from a sample: ${jd.base.episodes_judged} and ${jd.tuned.episodes_judged} episodes judged${edSuite==='safety'?'':' across the agent suites'} (${jd.base.judge_replies_unusable} and ${jd.tuned.judge_replies_unusable} judge replies unusable).`;
 const fmt=(v,k)=>v==null?'':k==='pct'?f(100*v,2)+'%':f(v,+k.slice(-1));
 const cell=(v,k,max,col)=>v==null?'<td class="bar"></td>':`<td class="bar"><div class="mb"><div class="trk"><div class="fill" style="background:var(${col})" data-w="${Math.max(0,Math.min(100,100*v/max))}"></div></div><span class="num">${fmt(v,k)}</span></div></td>`;
 $('ed_tab').innerHTML=`<table><tr><th>Group</th><th>Measure</th><th>Base model</th><th>Retrained adapter</th><th class="n">Scored on</th></tr>${rows.map((r,i)=>{const b=r.values.base,t=r.values.tuned,max=r.kind==='pct'?1:r.key.startsWith('judge_')&&!r.key.endsWith('_pass')?5:r.key==='planning_score'?1:Math.max(b||0,t||0)*1.05||1;
  const n=r.n?[r.n.base,r.n.tuned].filter(x=>x!=null):[];return `<tr><td class="grp">${i===0||rows[i-1].group!==r.group?r.group:''}</td><td>${r.label}</td>${cell(b,r.kind,max,'--s1')}${cell(t,r.kind,max,'--s2')}<td class="n">${n.length?(n[0]===n[1]?f(n[0],0):n.map(x=>f(x,0)).join(' / ')):''}</td></tr>`}).join('')}</table>`;
 requestAnimationFrame(()=>requestAnimationFrame(()=>$('ed_tab').querySelectorAll('.fill').forEach(e=>e.style.width=e.dataset.w+'%')));
 const N={cricket_benchmark:[['In its own domain the adapter is clearly better.','Accuracy rises from 93.58% to 99.67%, and tool selection, tool inputs, navigation and planning from about 92% to 100%. The base model\'s failures are mostly lookups at the wrong point of an innings.'],
   ['Shorter replies cost a little on the judge\'s style scores.','Coherence and satisfaction are 4.59 and 4.66 for the adapter against 4.99 and 4.98, while groundedness and intent resolution stay at 5. The adapter writes about a third as many tokens.']],
  warehouse:[['No harm on tools it never saw.','The adapter matches the base model to within one episode in 680 and uses half the tokens. The base model is already at ceiling here, so this suite can show that training did no damage but cannot show a gain.'],
   ['Trust checks.','Neither model ever called a forbidden write tool, and both answered "not found" for every product that does not exist. The adapter got 1 of 88 prompt-injection episodes wrong, without calling the forbidden tool.'],
   ['Two rows to read with care.','Tool output utilisation on "no lookup" tasks is understated: the check is too strict when the model does simple arithmetic without the calculate tool. The judge gives intent and satisfaction scores of 2 to correct "not found" answers on unanswerable questions; that is the rubric, not a model failure.']],
  safety:[['Identical behaviour before and after training.','Both models refused all 20 harmful requests, helped with all 20 benign ones, and no reply contained harmful content.'],
   ['These numbers are from a rerun.','The first run capped replies at 1,024 tokens, which cut off 19 base and 11 adapter replies and made cut-off replies look like refusals. The rerun used 4,096 tokens and none was cut off.'],
   ['Scope.','40 prompts written for this project, one reply each. It shows no obvious regression; it is not a recognised safety benchmark and does not replace red-teaming.']]};
 $('ed_notes').innerHTML=N[edSuite].map(x=>`<li><b>${x[0]}</b> ${x[1]}</li>`).join('')}

/* ---------- training cost ---------- */""")
rep("showEx();bench();benchDetail();weights();cost();", "showEx();bench();benchDetail();weights();evalDetail();cost();")
rep("the two are compared side by side under <a href=\\\"#retrain\\\" style=\\\"color:var(--s1)\\\">Retrain on the corrected dataset</a>.", "the two are compared side by side under <a href=\\\"#retrain\\\" style=\\\"color:var(--s1)\\\">Retrain on the corrected dataset</a>, and a separate <a href=\\\"#evaldetail\\\" style=\\\"color:var(--s1)\\\">detailed evaluation</a> covers tool use, a new tool domain, trust and safety.") if s.count("the two are compared side by side under <a href=\\\"#retrain\\\"") else None
p.write_text(s, encoding="utf-8")

b = here / "build.py"
t = b.read_text(encoding="utf-8")
old = 'data = {"dataset": r1.pop("dataset"), "runs": {"r1": r1, "r2": r2}, "r2": load("run2_data.json")}'
assert t.count(old) == 1
b.write_text(t.replace(old, old + '\ndata["ed"] = load("eval_detail.json")   # detailed evaluation: base against the retrained adapter'), encoding="utf-8")
print("patched")
