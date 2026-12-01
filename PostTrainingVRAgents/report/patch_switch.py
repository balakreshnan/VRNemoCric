"""One-off edit of report/template.html and build.py: a run switch so every detailed section can show either run."""
from pathlib import Path

here = Path(__file__).parent
p = here / "template.html"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


def between(start, end, new):
    """Replace the text from the unique `start` up to (not including) the unique `end`."""
    global s
    assert s.count(start) == 1 and s.count(end) == 1, (start[:50], end[:50])
    a, b = s.index(start), s.index(end)
    assert a < b
    s = s[:a] + new + s[b:]


# ---- switch bar and intro ----
rep(".tw{overflow-x:auto}", ".tw{overflow-x:auto}\n.runbar{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:8px 0;margin:14px 0 0;display:flex;flex-wrap:wrap;gap:8px;align-items:center}.runbar .sub{margin-left:4px}")
rep('<div class="grid g4" id="tiles"></div>', '''<div class="runbar" role="group" aria-label="Run shown in the detailed sections"><span>Show details for</span><button id="run_r1" class="on" aria-pressed="true">First run</button><button id="run_r2" aria-pressed="false">Retrain (published adapter)</button><span class="sub" id="runinfo"></span></div>
<div class="grid g4" id="tiles"></div>''')
between("This page covers the first training run in detail;", "</p>\n<div class=\"runbar\"",
        "The first run trained on the first dataset upload; a retrain with the same recipe on the corrected dataset produced the adapter that is now published. Use the switch below to see either run in every detailed section; the two are compared side by side under <a href=\"#retrain\" style=\"color:var(--s1)\">Retrain on the corrected dataset</a>.")
rep("<p>Built with NeMo Curator from the cricket reasoning dataset. Counts below are for the corrected dataset now published. This run trained on the first upload, which had 95,788 training tasks including 1,786 ambiguous ones that were later removed.</p>",
    '<p id="ds_p"></p>')

# ---- run-dependent globals ----
rep("const D=JSON.parse(document.getElementById('data').textContent);", "const D=JSON.parse(document.getElementById('data').textContent);let RUN='r1';Object.assign(D,D.runs.r1);")
rep("const EV=D.eval.replay,b=EV.base,t=EV.tuned,TS=D.tel_summary;", "let EV,b,t,TS;")
rep("const ST=D.steps,BT=D.batches,PK=", "let ST,BT;const PK=")
rep("function renderAll(){", """const RUNNAME={r1:'First run',r2:'Retrain'};
function useRun(k){RUN=k;Object.assign(D,D.runs[k]);EV=D.eval.replay;b=EV.base;t=EV.tuned;TS=D.tel_summary;ST=D.steps;BT=D.batches;
 if(!D.eval.drop)mode='replay';if(typeof tI!=='undefined'){tI=0}
 ['r1','r2'].forEach(r=>{$('run_'+r).classList.toggle('on',r===k);$('run_'+r).setAttribute('aria-pressed',r===k)});
 $('runinfo').textContent=k==='r1'?'run agentic-nemorl-1n-1201, trained on the first dataset upload (95,788 training tasks)':'run agentic-nemorl-v2-1201, trained on the corrected dataset (94,002 training tasks)';
 $('b_drop').disabled=!D.eval.drop;$('b_drop').title=D.eval.drop?'':'Not measured for this run';$('b_drop').style.opacity=D.eval.drop?1:.45;
 $('b_replay').classList.toggle('on',mode==='replay');$('b_drop').classList.toggle('on',mode==='drop')}
$('run_r1').onclick=()=>{useRun('r1');renderAll()};$('run_r2').onclick=()=>{useRun('r2');renderAll()};
function renderAll(){""")
rep("\nrenderAll();\n</script>", "\nuseRun('r1');renderAll();\n</script>")

# ---- sections that compare the two runs stay pinned to their own data ----
rep("function retrain(){const R=D.r2,e1=D.eval.replay,e2=R.eval,t1=e1.tuned,t2=e2.tuned,b1=e1.base,b2=e2.base,S2=R.steps,x=ST.map(s=>s.step);",
    "function retrain(){const R=D.r2,P=D.runs.r1,ST=P.steps,TS=P.tel_summary,e1=P.eval.replay,e2=R.eval,t1=e1.tuned,t2=e2.tuned,b1=e1.base,b2=e2.base,S2=R.steps,x=ST.map(s=>s.step);")
rep("row('Mean relative weight change','',f(100*D.merge.rel_change_mean,2)+'%'", "row('Mean relative weight change','',f(100*P.merge.rel_change_mean,2)+'%'")
rep("function cost(){const gh=4*TS.seconds/3600,", "function cost(){const P=D.runs.r1,ST=P.steps,TS=P.tel_summary,b=P.eval.replay.base,t=P.eval.replay.tuned,gh=4*TS.seconds/3600,")

# ---- pieces that have to cope with a run that has no "reasoning dropped" benchmark ----
rep("function bench(){const E=D.eval[mode],", "function bench(){const E=D.eval[mode]||D.eval.replay,")
rep("function insights(){const s1=ST[0],sl=ST[59],d=D.eval.drop,", "function insights(){const s1=ST[0],sl=ST[59],d=D.eval.drop||D.runs.r1.eval.drop,own=!!D.eval.drop,")
between(" ['How the evaluation client handles reasoning changes the result.',", " ['GPUs were busy about a quarter of the time.',",
        """ ['How the evaluation client handles reasoning changes the result.',own?`With earlier reasoning dropped from the conversation history the adapter scores ${pct(d.tuned.accuracy)} and ${pct(d.tuned.empty_final_rate)} of episodes end in an empty visible reply; with reasoning replayed, as in training, it scores ${pct(t.accuracy)} with none. The base model is ${pct(d.base.accuracy)} and ${pct(b.accuracy)}. The two settings were measured on the same 600 tasks in separate runs.`:`This was measured on the first run's adapter only: ${pct(d.tuned.accuracy)} with earlier reasoning dropped from the conversation history (${pct(d.tuned.empty_final_rate)} of episodes ending in an empty visible reply) against ${pct(D.runs.r1.eval.replay.tuned.accuracy)} with it replayed. It was not re-measured for the retrained adapter, whose ${pct(t.accuracy)} is with reasoning replayed.`],
""")
between(" ['Caveat: dataset.',", " ['Caveat: NVLink numbers.',",
        """ ['Caveat: dataset.',RUN==='r1'?`This run trained on the first dataset upload, in which ${f(100*1786/95788,1)}% of training tasks were ambiguous (two matches between the same teams on the same day). The benchmark shown here is from the corrected dataset.`:`This run trained on the corrected dataset, from which the ambiguous tasks (two matches between the same teams on the same day) had been removed. Recipe and seed are the same as the first run's, so differences between the two runs mix the dataset change with run-to-run variation.`],
""")
rep("function dataset(){const d=D.dataset,", "function dataset(){$('ds_p').textContent='Built with NeMo Curator from the cricket reasoning dataset. Counts below are for the corrected dataset now published. '+(RUN==='r1'?'The first run trained on the first upload, which had 95,788 training tasks including 1,786 ambiguous ones that were later removed.':'The retrain trained on this dataset.');const d=D.dataset,")
rep(" if(!$('exsel').options.length){$('exsel').innerHTML=D.examples.map((e,i)=>`<option value=\"${i}\">${e.qtype}: ${e.qid}</option>`).join('');$('exsel').onchange=showEx;$('replay').onclick=showEx}",
    " $('exsel').innerHTML=D.examples.map((e,i)=>`<option value=\"${i}\">${e.qtype}: ${e.qid}</option>`).join('');$('exsel').onchange=showEx;$('replay').onclick=showEx;")
rep("<p>Three benchmark tasks where the base model answered wrongly and the adapter answered correctly, replayed call by call.</p>",
    "<p>Up to three benchmark tasks where the base model answered wrongly and the selected run's adapter answered correctly, replayed call by call.</p>")
p.write_text(s, encoding="utf-8")

(here / "build.py").write_text('''#!/usr/bin/env python
"""Put the run data into the report template -> report/run1_report.html.

Inputs (all produced on Rhea and pulled through the bridge; nothing is computed here):
  run1_full.json, run2_full.json   output of extract_run.py for the first run and the retrain
  run2_data.json                   the retrain's summary used by the side-by-side section
"""
import json
from pathlib import Path

here = Path(__file__).parent
load = lambda n: json.loads((here / n).read_text(encoding="utf-8"))  # noqa: E731
r1, r2 = load("run1_full.json"), load("run2_full.json")
data = {"dataset": r1.pop("dataset"), "runs": {"r1": r1, "r2": r2}, "r2": load("run2_data.json")}
r2.pop("dataset", None)
blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\\\/")
html = (here / "template.html").read_text(encoding="utf-8")
assert html.count("/*DATA*/") == 1
out = html.replace("/*DATA*/", blob)
(here / "run1_report.html").write_text(out, encoding="utf-8")
print("wrote", here / "run1_report.html", round(len(out) / 1024), "KiB")
''', encoding="utf-8")
print("patched")
