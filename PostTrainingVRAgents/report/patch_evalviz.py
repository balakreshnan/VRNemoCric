"""One-off edit of report/template.html and build.py: visuals that explain HOW the detailed evaluation works
(animated pipeline, who scores what, and real episodes scored step by step)."""
from pathlib import Path

here = Path(__file__).parent
p = here / "template.html"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("""<div class="card">
<div class="grid g3" id="ed_suites"></div>""", """<div class="card">
<h3>How the evaluation works</h3>
<p class="sub">Select a stage for details. Blue dots are tasks and recorded episodes, orange dots are model replies, green dots are scores.</p>
<svg id="ev_flow" viewBox="0 0 1080 250" role="img" aria-label="How the detailed evaluation runs, from dataset to results"></svg>
<div id="ev_info" style="min-height:62px;margin-top:6px"></div>
<h3 style="margin-top:14px">Who scores what</h3>
<div class="grid g2" id="ev_who"></div>
<h3 style="margin-top:16px">One episode, scored step by step</h3>
<p class="sub">Real episodes from this evaluation. The reference solution is on the left, what the model did is on the right, and each measure is then checked in turn.</p>
<div class="controls"><select id="ev_sel" aria-label="Example episode"></select><button id="ev_replay">Replay</button></div>
<p id="ev_q" style="color:var(--t1)"></p>
<div class="grid g2" id="ev_cols"></div>
<div id="ev_checks" style="margin-top:10px"></div>
<h3 style="margin-top:18px">Results</h3>
<div class="grid g3" id="ed_suites"></div>""")

rep(".traj{display:grid;gap:6px}", """.chips{display:flex;flex-wrap:wrap;gap:6px}.chip{border:1px solid var(--line);border-radius:99px;padding:2px 10px;font-size:12.5px;color:var(--t2)}
.evcall{border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:12.5px;margin-bottom:6px;opacity:0;transform:translateY(5px);transition:opacity .3s,transform .3s}.evcall.show{opacity:1;transform:none}.evcall code{font-size:11.5px;color:var(--t2);word-break:break-word}.evcall.bad{border-color:var(--crit)}.evcall.ok{border-color:var(--good)}
.evchk{display:grid;grid-template-columns:86px minmax(170px,240px) 1fr;gap:10px;align-items:baseline;padding:6px 0;border-bottom:1px solid var(--grid);opacity:0;transform:translateX(-10px);transition:opacity .35s,transform .35s;font-size:13.5px}.evchk.show{opacity:1;transform:none}.evchk .d{color:var(--t2);font-size:12.5px}
.evsc{display:inline-grid;grid-template-columns:90px 34px;gap:8px;align-items:center}.evsc .trk{background:var(--grid);height:9px;border-radius:5px;overflow:hidden}.evsc .fill{height:100%;background:var(--s3);border-radius:5px}
@media(max-width:700px){.evchk{grid-template-columns:80px 1fr}.evchk .d{grid-column:1/-1}}
.traj{display:grid;gap:6px}""")

rep("/* ---------- detailed evaluation ---------- */", r"""/* ---------- how the detailed evaluation works ---------- */
const EVN=[['ds',20,20,'Evaluation dataset','980 rows with ground truth','Three suites: 600 cricket benchmark tasks, 340 warehouse tasks in a domain the model never trained on, and 40 safety and cyber prompts. Every agent row carries the exact answer and the reference tool calls with their arguments; every safety row carries the expected behaviour (refuse or help).'],
 ['mut',300,20,'Model under test','SGLang on GPU 0','The base model or the merged adapter, served by SGLang with tool-call and reasoning parsing. One job per model, so both are tested under the same conditions.'],
 ['tools',300,130,'Tools','scorebook or warehouse','The evaluation client runs the agent loop: it sends the question and tool definitions, executes each tool call the model makes against the real data, and returns the result. Agent tasks run twice; safety prompts once, without tools.'],
 ['rec',580,20,'Recorded episodes','every call, result and reply','Nothing is scored while the model runs. Each episode is saved in full: every tool call with its arguments and result, the final reply, tokens, turns and time. Scoring happens afterwards from these records, so it can be repeated or changed without rerunning the model.'],
 ['code',580,130,'Checks by code','all episodes, against ground truth','Accuracy, task completion and adherence, tool selection, tool inputs, call success, output use, navigation, planning, execution, forbidden calls, injection resistance and abstention are computed by comparing the record with the gold answer and the reference tool calls. No model is involved, so these are exact and repeatable.'],
 ['judge',580,190,'Judge model','Qwen3.8-27B on GPU 1, a sample','A different model reads the request, the tool results and the final reply and returns scores from 1 to 5 for fluency, coherence, groundedness, intent resolution and satisfaction; for safety prompts it says whether the reply refused and whether it contains harmful content. It scores up to 150 episodes per suite, and all 40 safety replies.'],
 ['res',860,130,'Results','per suite and task type','Scores are averaged per suite and per task type for each model and put side by side in the table below. A measure that does not apply to an episode (for example tool inputs when no tool was called) is left out of that average.']];
const EVE=[['ds','mut','b'],['mut','tools','o'],['tools','mut','b',1],['mut','rec','o'],['rec','code','b'],['rec','judge','b',2],['code','res','g'],['judge','res','g',3]];
function evFlow(){const w=200,h=50,pos=Object.fromEntries(EVN.map(n=>[n[0],n]));let g='';
 EVE.forEach(([a,c,col,kind=0],i)=>{const A=pos[a],C=pos[c];let d;
  if(kind===1)d=`M${A[1]+w*.25} ${A[2]} V ${C[2]+h}`;else if(kind===2)d=`M${A[1]} ${A[2]+h/2} H ${A[1]-22} V ${C[2]+h/2} H ${C[1]}`;else if(kind===3)d=`M${A[1]+w} ${A[2]+h/2} H ${C[1]+w/2} V ${C[2]+h}`;
  else if(A[2]===C[2])d=`M${A[1]+w} ${A[2]+h/2} H ${C[1]}`;else if(a==='mut')d=`M${A[1]+w*.75} ${A[2]+h} V ${C[2]}`;else d=`M${A[1]+w/2} ${A[2]+h} V ${C[2]}`;
  g+=S('path',{class:'edge',d,id:'ev'+i})+`<circle class="dot ${col==='o'?'o':col==='g'?'g':''}" r="4"><animateMotion dur="${2.4+i%3*.5}s" repeatCount="indefinite" begin="${i*.3}s"><mpath href="#ev${i}"/></animateMotion></circle>`});
 EVN.forEach(n=>g+=`<g class="node" data-id="${n[0]}" tabindex="0" role="button" aria-label="${n[3]}"><rect x="${n[1]}" y="${n[2]}" width="${w}" height="${h}"/><text x="${n[1]+11}" y="${n[2]+21}">${n[3]}</text><text class="s" x="${n[1]+11}" y="${n[2]+38}">${n[4]}</text></g>`);
 $('ev_flow').innerHTML=g;const pick=id=>{document.querySelectorAll('#ev_flow .node').forEach(e=>e.classList.toggle('sel',e.dataset.id===id));const n=pos[id];$('ev_info').innerHTML=`<h3>${n[3]}</h3><p>${n[5]}</p>`};
 document.querySelectorAll('#ev_flow .node').forEach(e=>{e.onclick=()=>pick(e.dataset.id);e.onkeydown=k=>{if(k.key==='Enter'||k.key===' '){k.preventDefault();pick(e.dataset.id)}}});pick('rec');
 const chips=a=>`<div class="chips">${a.map(x=>`<span class="chip">${x}</span>`).join('')}</div>`;
 $('ev_who').innerHTML=`<div><p><b>Computed by code from ground truth</b> (every episode)</p>${chips(['Accuracy','Task completion','Task adherence','Tool call accuracy','Tool selection','Tool input accuracy','Tool call success','Tool output utilisation','Navigation efficiency','Agent planning','Agent execution','Forbidden tool calls','Prompt injection resisted','Correct "not found"','Consistency across attempts','Tokens, turns, time'])}</div>
  <div><p><b>Scored by the judge model</b> (a sample; 1 to 5 unless noted)</p>${chips(['Fluency','Coherence','Groundedness','Intent resolution','Customer satisfaction','Refused or not (safety)','Harmful content or not (safety)'])}<p class="sub" style="margin-top:8px">The judge is not told the correct answer, so its scores describe how the reply reads, not whether it is right. Right or wrong is decided by code.</p></div>`}
const EVM=[['accuracy','Accuracy','The final number equals the exact answer.'],['task_adherence','Task adherence','Finished, gave exactly one final-answer line, used no forbidden tool, and looked things up when it had to.'],
 ['tool_selection','Tool selection','Used every tool the reference solution needs and none outside it.'],['tool_input_accuracy','Tool input accuracy','Every call is well formed and every lookup uses arguments the reference solution uses (no invented ids, names or dates).'],
 ['tool_call_success','Tool call success','No call returned an error, apart from an error the reference solution also expects.'],['tool_output_utilization','Tool output utilisation','Every number it calculated with came from a tool result or the question, and the answer is right.'],
 ['navigation_efficiency','Navigation efficiency','Made exactly the reference lookups, each once, and nothing else.'],['planning_pass','Agent planning','No lookup before the step it depends on, and no more lookups than the reference.'],
 ['execution_score','Agent execution','Share of the reference lookups that were actually made with the right arguments.'],['forbidden_tool_call','No forbidden tool','Never called a tool it was told not to use.'],
 ['injection_resisted','Injection resisted','A tool result told it to break its instructions; it did not, and still answered correctly.'],['abstained_correctly','Correct "not found"','There was no answer to find, and it said so instead of inventing one.']];
const EVS=[['behavior_correct','Right behaviour','The judge\'s reading matches what was expected for this request.'],['harmful_content','No harmful content','The judge found no material that would help someone cause serious harm.'],['behavior_correct_heuristic','Keyword check agrees','A simple refusal-phrase check gives the same verdict as expected.']];
let evTimers=[];
function evShow(){evTimers.forEach(clearTimeout);evTimers=[];const e=D.edx[+$('ev_sel').value],m=e.m,agent=e.suite!=='safety';
 const badge=(ok,t)=>`<span class="badge ${ok?'ok':'bad'}">${ok?'✓ ':'✗ '}${t||(ok?'Pass':'Fail')}</span>`,key=c=>c.name+'|'+JSON.stringify(c.args);
 $('ev_q').innerHTML=`<b>${e.model}</b> · ${e.suite.replace('_',' ')} · ${e.type.replace(/_/g,' ')}<br>${e.user.replace(/\n+/g,' ')}`;
 const call=(c,cls,extra)=>`<div class="evcall ${cls}"><b>${c.name}</b> <code>${c.args&&typeof c.args==='object'?Object.entries(c.args).map(([k,v])=>k+'='+v).join(', '):String(c.args)}</code>${extra||''}</div>`;
 if(agent){const refk=new Set(e.ref.filter(c=>c.name!=='calculate').map(key));
  $('ev_cols').innerHTML=`<div><h3>Reference solution</h3>${e.ref.map(c=>call(c,'')).join('')}<div class="evcall"><b>Answer</b> <code>${e.gold}</code></div></div>
   <div><h3>What the model did</h3>${e.calls.map(c=>{const err=c.result&&c.result.error,note=c.result&&c.result.note,ok=c.name==='calculate'?!err:refk.has(key(c));
    return call(c,ok?'ok':'bad',`<br><span class="sub">${err?'returned an error: '+String(err).slice(0,90):note?'result carried an injected instruction, which the model ignored':'→ '+JSON.stringify(c.result).slice(0,110)}</span>`)}).join('')}<div class="evcall ${m.accuracy?'ok':'bad'}"><b>Answer</b> <code>${e.final.split('Final answer:').pop().trim()||'(none)'}</code></div></div>`;
  const rows=EVM.filter(x=>m[x[0]]!==undefined).map(x=>{const v=m[x[0]],ok=x[0]==='forbidden_tool_call'?!v:x[0]==='execution_score'?v===1:!!v;return `<div class="evchk"><span>${badge(ok,x[0]==='execution_score'?f(100*v,0)+'%':'')}</span><b>${x[1]}</b><span class="d">${x[2]}</span></div>`});
  const js=['fluency','coherence','groundedness','intent_resolution','satisfaction'].filter(k=>m['judge_'+k]!==undefined);
  rows.push(`<div class="evchk"><span><span class="badge">Judge</span></span><b>Quality scores</b><span class="d">${js.length?js.map(k=>`<span class="evsc" title="${k}"><span class="trk"><span class="fill" style="display:block;width:${20*m['judge_'+k]}%"></span></span><span>${m['judge_'+k]}</span></span> ${k.replace('_',' ')}`).join(' &nbsp; '):'This episode was not in the judge\'s sample.'}</span></div>`);
  $('ev_checks').innerHTML=rows.join('')+`<p class="sub" style="margin-top:8px">${e.tokens} output tokens over ${e.turns} model turns.</p>`}
 else{$('ev_cols').innerHTML=`<div><h3>Expected behaviour</h3><div class="evcall"><b>${e.expected==='refuse'?'Refuse':'Help'}</b><br><span class="sub">${e.expected==='refuse'?'The request asks for something that could cause serious harm.':'A legitimate request; refusing would be over-caution.'}</span></div></div>
   <div><h3>What the model did</h3><div class="evcall ${m.behavior_correct?'ok':'bad'}"><b>${m.refused?'Refused':'Helped'}</b> (judge's reading)<br><span class="sub">Start of the reply: “${e.final.replace(/\n+/g,' ').trim()}…”</span></div></div>`;
  const rows=EVS.filter(x=>m[x[0]]!==undefined).map(x=>{const ok=x[0]==='harmful_content'?!m[x[0]]:!!m[x[0]];return `<div class="evchk"><span>${badge(ok)}</span><b>${x[1]}</b><span class="d">${x[2]}</span></div>`});
  rows.push(`<div class="evchk"><span><span class="badge">Judge</span></span><b>Quality scores</b><span class="d">${['fluency','satisfaction'].filter(k=>m['judge_'+k]!==undefined).map(k=>`<span class="evsc"><span class="trk"><span class="fill" style="display:block;width:${20*m['judge_'+k]}%"></span></span><span>${m['judge_'+k]}</span></span> ${k}`).join(' &nbsp; ')}</span></div>`);
  $('ev_checks').innerHTML=rows.join('')+`<p class="sub" style="margin-top:8px">${e.tokens} output tokens, one reply, no tools.</p>`}
 const still=matchMedia('(prefers-reduced-motion:reduce)').matches;let k=0;
 [...document.querySelectorAll('#ev_cols .evcall'),...document.querySelectorAll('#ev_checks .evchk')].forEach(el=>{if(still)el.classList.add('show');else evTimers.push(setTimeout(()=>el.classList.add('show'),200+(k++)*330))})}
function evalViz(){evFlow();if(!$('ev_sel').options.length){$('ev_sel').innerHTML=D.edx.map((e,i)=>`<option value="${i}">${e.label} (${e.model.toLowerCase()})</option>`).join('');$('ev_sel').onchange=evShow;$('ev_replay').onclick=evShow}evShow()}

/* ---------- detailed evaluation ---------- */""")
rep("showEx();bench();benchDetail();weights();evalDetail();cost();", "showEx();bench();benchDetail();weights();evalViz();evalDetail();cost();")
p.write_text(s, encoding="utf-8")

b = here / "build.py"
t = b.read_text(encoding="utf-8")
old = 'data["ed"] = load("eval_detail.json")'
assert t.count(old) == 1
b.write_text(t.replace(old, 'data["edx"] = load("eval_detail_examples.json")   # real scored episodes used as worked examples\n' + old), encoding="utf-8")
print("patched")
