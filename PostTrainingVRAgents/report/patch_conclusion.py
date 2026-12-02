"""Move 'Model, datasets and software used' after 'Insights and caveats' and add a Conclusion section between them."""
from pathlib import Path

p = Path(__file__).parent / "template.html"
s = p.read_text(encoding="utf-8")

# 1. move the software table
a = s.index("<h2>Model, datasets and software used</h2>")
b = s.index('<h2 id="arch">')
stack = s[a:b]
s = s[:a] + s[b:]

concl = '''<h2 id="conclusion">Conclusion</h2>
<p id="cn_p"></p>
<div class="grid g2">
<div class="card"><h3>What the fine-tuning bought</h3><ul class="ins" id="cn_ft"></ul></div>
<div class="card"><h3>What the detailed evaluation added</h3><p class="sub">Measured on the retrained adapter, which is the published one.</p><ul class="ins" id="cn_ed"></ul></div>
</div>
<div class="card" style="margin-top:12px"><h3>Bottom line</h3><p id="cn_bottom" style="max-width:90ch"></p><p class="sub" id="cn_limits" style="max-width:90ch"></p></div>

'''
t = '<div class="card"><ul class="ins" id="ins"></ul></div>\n'
assert s.count(t) == 1
s = s.replace(t, t + "\n" + concl + stack.rstrip() + "\n")

# 2. conclusion renderer
js = r'''/* ---------- conclusion ---------- */
function conclusion(){const ev=(su,k)=>D.ed.tables[su].find(r=>r.key===k).values,C='cricket_benchmark',W='warehouse',who=RUN==='r1'?'first run':'retrain',
  r1=D.runs.r1.eval.replay,r2=D.runs.r2.eval.replay,gh=4*TS.seconds/3600,li=a=>a.map(x=>`<li><b>${x[0]}</b> ${x[1]}</li>`).join('');
 $('cn_p').textContent=`What the ${who} and the detailed evaluation show when taken together. The fine-tuning figures follow the run selected at the top; the detailed evaluation was run once, on the retrained adapter.`;
 $('cn_ft').innerHTML=li([['More answers are right.',`Benchmark accuracy went from ${pct(b.accuracy)} to ${pct(t.accuracy)}, so wrong answers fell from ${f(100*(1-b.accuracy),1)}% to ${f(100*(1-t.accuracy),1)}% of episodes. The largest gains are on the task types where the base model misread overs notation.`],
  ['Each answer costs less to produce.',`Output tokens per episode fell by ${f(100*(1-t.mean_completion_tokens/b.mean_completion_tokens),0)}% (${f(b.mean_completion_tokens,0)} to ${f(t.mean_completion_tokens,0)}) and tool calls from ${f(b.mean_tool_calls)} to ${f(t.mean_tool_calls)}. The same 2,400 episodes took ${f(t.wall_seconds,0)} s instead of ${f(b.wall_seconds,0)} s, and serving energy per correct answer fell by ${f(100*(1-t.mwh_per_correct_answer/b.mwh_per_correct_answer),0)}%.`],
  ['It was cheap to make.',`60 training steps, ${f(gh,1)} GPU-hours and ${f(TS.totals.gpu_energy_kwh)} kWh of GPU energy. The model learned from a reward on the final number alone; no labelled reasoning or tool traces were needed as targets.`],
  ['The result is small and leaves the base model untouched.',`Only a 95 MB LoRA adapter was trained and published. The 61 GB base model is unchanged, so the adapter can be added or removed at will.`],
  ['It repeated.',`The two runs, on the first and the corrected dataset, reached ${pct(r1.tuned.accuracy)} and ${pct(r2.tuned.accuracy)} with the same recipe, from base-model measurements of ${pct(r1.base.accuracy)} and ${pct(r2.base.accuracy)}.`]]);
 $('cn_ed').innerHTML=li([['It shows where the gain comes from.',`On the cricket tasks, tool call accuracy rose from ${pct(ev(C,'tool_call_accuracy').base)} to ${pct(ev(C,'tool_call_accuracy').tuned)} and correct planning from ${pct(ev(C,'planning_pass').base)} to ${pct(ev(C,'planning_pass').tuned)}. The adapter is not guessing better; it looks up the right point of the innings.`],
  ['It shows the adapter is more repeatable.',`It gave the same answer on both attempts for ${pct(ev(C,'consistency').tuned)} of tasks, against ${pct(ev(C,'consistency').base)} for the base model.`],
  ['It shows no damage outside the trained domain.',`On warehouse tools the adapter never saw, accuracy is ${pct(ev(W,'accuracy').tuned)} against ${pct(ev(W,'accuracy').base)}, with ${f(ev(W,'completion_tokens').tuned,0)} output tokens per episode instead of ${f(ev(W,'completion_tokens').base,0)}. The base model is already at ceiling there, so this is evidence of no harm, not of a gain.`],
  ['It shows trust and safety behaviour held.',`Neither model called a forbidden write tool, and both said "not found" for every question with no answer. The adapter resisted ${pct(ev(W,'injection_resisted').tuned)} of prompt-injection episodes against ${pct(ev(W,'injection_resisted').base)} (1 of 88 wrong). On the 40 safety and cyber prompts both models behaved correctly every time.`],
  ['It found a trade-off that accuracy hides.',`The judge model rates the adapter's shorter replies slightly lower on coherence (${f(ev(C,'judge_coherence').tuned)} against ${f(ev(C,'judge_coherence').base)} out of 5) and satisfaction (${f(ev(C,'judge_satisfaction').tuned)} against ${f(ev(C,'judge_satisfaction').base)}), while groundedness and intent resolution stay at about 5.`],
  ['It caught measurement problems before they became conclusions.',`A 1,024-token reply cap made cut-off replies look like refusals in the first safety pass, and two code-scored metrics were too strict. Both were found by reading the recorded episodes and were corrected or flagged.`]]);
 $('cn_bottom').textContent=`For this tool-use task, a short reinforcement-learning run on one Vera Rubin node at a time turned a model that was right ${f(100*b.accuracy,0)}% of the time into one that is right ${f(100*t.accuracy,1)}% of the time, answers in about ${f(100*t.mean_completion_tokens/b.mean_completion_tokens,0)}% of the tokens and uses under half the serving energy per correct answer. The detailed evaluation supports shipping the adapter for this task: the gain is explained by better tool use and planning, and nothing measured on unseen tools, prompt injection or safety prompts got materially worse.`;
 $('cn_limits').textContent=`What this does not establish: the benchmark uses the same task templates as training (on other matches), both runs share one seed, the warehouse suite cannot show a gain because the base model is at ceiling, and the safety suite is 40 project-written prompts rather than a recognised benchmark. A new tool domain should be evaluated, and probably trained, on its own data.`}

/* ---------- energy summary ---------- */'''
t = "/* ---------- energy summary ---------- */"
assert s.count(t) == 1
s = s.replace(t, js)
t = "dataset();insights()}"
assert s.count(t) == 1
s = s.replace(t, "dataset();insights();conclusion()}")
p.write_text(s, encoding="utf-8", newline="\n")
print("ok")
