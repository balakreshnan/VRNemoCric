"""Add the energy summary section and the explanation under the training-step animation to template.html."""
from pathlib import Path

p = Path(__file__).parent / "template.html"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)


# 1. explanation under the training-step animation
rep('''<div id="loopcap" style="min-height:74px;margin-top:6px"></div></div>''',
'''<div id="loopcap" style="min-height:74px;margin-top:6px"></div>
<h3 style="margin-top:14px">The three pieces behind this loop, and why each is there</h3>
<div class="grid g3" style="margin-top:8px">
<div class="role"><h4>NeMo RL <span class="sub">NVIDIA · the trainer</span></h4>
<p><b>What it does here.</b> Runs the whole loop. It draws the 32 tasks, asks for 8 episodes of each, turns the rewards into advantages, takes one GRPO step on the rank-32 LoRA adapter (Automodel backend, spread over the 4 GPUs), and pushes the merged weights back to the generation engines. It also writes the checkpoints the three chained jobs resume from.</p>
<p><b>Why it is used.</b> The task has no labelled reasoning to imitate, only a check of whether the final number is right. GRPO learns from that reward alone, by comparing episodes of the same task with each other.</p>
<p class="sub">Phases 1, 4, 5 and 6 above.</p></div>
<div class="role"><h4>NeMo Gym <span class="sub">NVIDIA · the environment</span></h4>
<p><b>What it does here.</b> Hosts the cricket scorebook as a tool server and runs the agent loop for every episode: it sends the conversation to the model, executes each tool call the model makes (<i>find_match</i>, <i>get_score</i>, <i>get_batter</i>, <i>calculate</i>), returns the result, and repeats for up to 8 turns. At the end it checks the final answer and returns the reward.</p>
<p><b>Why it is used.</b> It gives the trainer a standard interface to an agentic task: tasks go in, complete multi-turn episodes with rewards come out. The tools and the answer check are the same code that built the dataset.</p>
<p class="sub">Phases 2 and 3 above.</p></div>
<div class="role"><h4>vLLM <span class="sub">open source · the generation engine</span></h4>
<p><b>What it does here.</b> Generates every model turn of the 256 episodes, with one engine on each of the 4 GPUs, on the same GPUs the trainer uses. It also turns the model's raw output into structured tool calls and separates the reasoning from the visible reply. After each update it receives the new weights in place, without reloading the model.</p>
<p><b>Why it is used.</b> Rollouts are the largest part of a step, so they need a fast batched engine. NeMo RL's NeMo Gym integration accepts only vLLM or TensorRT-LLM for generation, so SGLang could not be used inside the loop. SGLang serves the model for the benchmark and the detailed evaluation afterwards.</p>
<p class="sub">Phase 2 above; receives the weights in phase 6.</p></div>
</div>
<p class="sub" style="margin-top:8px">How they connect in one step: NeMo RL hands tasks to NeMo Gym → NeMo Gym asks vLLM for each model turn and runs the tools → NeMo Gym returns episodes and rewards → NeMo RL updates the adapter → vLLM gets the new weights.</p></div>''')
rep('''ul.ins{padding-left:18px''', '''.role{border:1px solid var(--grid);border-radius:8px;padding:10px 12px}.role h4{margin:0 0 6px;font-size:15px}.role h4 .sub{font-weight:400;margin-left:4px}.role p{margin:6px 0;font-size:13.5px;color:var(--t2)}.role p b{color:var(--t1)}
ul.ins{padding-left:18px''')

# 2. energy summary section
rep('''<h2>Telemetry playback, start to end</h2>''',
'''<h2 id="energy">Energy summary</h2>
<p id="en_p"></p>
<div class="grid g4" id="en_tiles"></div>
<div class="card" style="margin-top:12px"><div class="grid g2">
<div><h3>Cumulative GPU energy during training (kWh)</h3><p class="sub">Shaded bands are the three chained jobs. The slower rise at the start of each job is model loading.</p><div id="en_cum"></div></div>
<div><h3>Training energy by job</h3><div class="tw" id="en_jobs"></div></div></div>
<h3 style="margin-top:14px">Serving energy on the benchmark (2,400 episodes each)</h3><div class="tw" id="en_serve"></div>
<ul class="ins" id="en_notes" style="margin-top:10px"></ul></div>

<h2>Telemetry playback, start to end</h2>''')
rep('''/* ---------- telemetry playback ---------- */''',
'''/* ---------- energy summary ---------- */
function energy(){const TSm=D.tel_summary,tot=TSm.totals,ts=D.tel_ts,eb=D.eval.replay.base,et=D.eval.replay.tuned,kwh=tot.gpu_energy_kwh,
  stepS=ST.reduce((a,x)=>a+x['Total step time'],0),save=eb.mwh_per_correct_answer-et.mwh_per_correct_answer,even=kwh*1e6/save;
 $('en_p').textContent=`GPU energy of the ${RUN==='r1'?'first run':'retrain'}, from the power reading of every GPU sampled every few seconds and multiplied by the time between samples. It covers the GPUs only: CPUs, cooling and the rest of the node are not measured.`;
 const it=[['Training GPU energy',`${f(kwh)} kWh`,`3 jobs, 4 GPUs each, ${f(TSm.seconds/60,0)} minutes`],
  ['Mean power per GPU',`${f(tot.gpu_power_w.mean,0)} W`,`peak ${f(tot.gpu_power_w.max,0)} W, lowest ${f(tot.gpu_power_w.min,0)} W`],
  ['Energy per training step',`${f(kwh*1000/60,1)} Wh`,`whole run divided by 60 steps, start-ups included`],
  ['Energy per training episode',`${f(kwh*1e6/(60*256),0)} mWh`,`${f(60*256,0)} episodes`],
  ['Serving, per correct answer',`${f(eb.mwh_per_correct_answer,1)}<span class="arrow">→</span>${f(et.mwh_per_correct_answer,1)} mWh`,`${f(100*save/eb.mwh_per_correct_answer,0)}% less with the adapter`],
  ['Answers to repay training',`${f(even,0)}`,`training energy ÷ ${f(save,1)} mWh saved per correct answer`]];
 $('en_tiles').innerHTML=it.map(x=>`<div class="card tile"><div class="k">${x[0]}</div><div class="v">${x[1]}</div><div class="d">${x[2]}</div></div>`).join('');
 let c=0;const cum=ts.map(r=>{if(r.gpu_power_total_w!=='')c+=+r.gpu_power_total_w*30/3.6e6;return c}),t0=+ts[0].unix_time;
 const starts=D.jobs.filter(j=>j[2]==='start'),end=+D.jobs.filter(j=>j[2]==='end').pop()[1],idx=u=>Math.max(0,Math.min(ts.length-1,Math.round((u-t0)/30)));
 const bands=starts.map((j,i)=>[idx(+j[1]),idx(i<starts.length-1?+starts[i+1][1]-60:end)]);
 lineChart($('en_cum'),{x:ts.map(r=>+r.seconds/60),series:[{n:'Energy',v:cum,c:'var(--s2)'}],min:0,fmt:v=>f(v,1),xfmt:v=>f(v,0)+' min',xname:'Minute',bands,label:'Cumulative GPU energy'});
 const rows=starts.map((j,i)=>{const n=TSm.nodes[j[4]],g=Object.values(n.gpus),e=g.reduce((a,v)=>a+v.energy_kwh,0),secs=(i<starts.length-1?+starts[i+1][1]:end)-+j[1];
  return [j[0],j[4],secs/60,e,g.reduce((a,v)=>a+v.power_w.mean,0)/g.length]}),mx=Math.max(...rows.map(r=>r[3]));
 $('en_jobs').innerHTML=`<table><tr><th>Job</th><th>Node</th><th class="n">Minutes</th><th>GPU energy (kWh)</th><th class="n">Mean W per GPU</th><th class="n">Share</th></tr>${rows.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td><td class="n">${f(r[2],0)}</td><td><span class="gh" style="width:${Math.max(3,110*r[3]/mx)}px;background:var(--s2)"></span>${f(r[3])}</td><td class="n">${f(r[4],0)}</td><td class="n">${f(100*r[3]/kwh,0)}%</td></tr>`).join('')}<tr class="this"><td>Total</td><td>3 nodes</td><td class="n">${f(TSm.seconds/60,0)}</td><td>${f(kwh)}</td><td class="n">${f(tot.gpu_power_w.mean,0)}</td><td class="n">100%</td></tr></table>`;
 const srow=(name,e,tl)=>{const g=Object.values(Object.values(tl.nodes)[0].gpus).map(v=>v.energy_kwh),idle=g.slice(1).reduce((a,v)=>a+v,0),ok=Math.round(e.accuracy*e.episodes);
  return `<tr><td>${name}</td><td class="n">${f(e.wall_seconds,0)} s</td><td class="n">${f(e.gpu0_power_w_mean,0)} W</td><td class="n">${f(1000*e.gpu0_energy_kwh,1)} Wh</td><td class="n">${f(ok,0)}</td><td class="n">${f(e.mwh_per_correct_answer,1)} mWh</td><td class="n">${f(e.completion_tokens_per_second,0)}</td><td class="n">${f(1000*idle,1)} Wh</td></tr>`};
 $('en_serve').innerHTML=`<table><tr><th>Model</th><th class="n">Benchmark time</th><th class="n">Serving GPU mean power</th><th class="n">Serving GPU energy</th><th class="n">Correct answers</th><th class="n">Energy per correct answer</th><th class="n">Tokens per second</th><th class="n">3 idle GPUs on the node</th></tr>${srow('Base model',eb,D.eval_tel.base)}${srow('Base + adapter',et,D.eval_tel.tuned)}</table>`;
 $('en_notes').innerHTML=[`<b>Where the training energy goes.</b> The GPUs average ${f(tot.gpu_power_w.mean,0)} W each against a peak of ${f(tot.gpu_power_w.max,0)} W, at ${f(tot.gpu_util_pct.mean,0)}% mean utilisation. About ${f(100*(1-stepS/TSm.seconds),0)}% of the recorded time is start-up and shut-down of the three jobs rather than training steps, and a GPU still draws around ${f(tot.gpu_power_w.min,0)} W while idle.`,
  `<b>Why serving energy falls.</b> The adapter answers in ${f(et.mean_completion_tokens,0)} tokens instead of ${f(eb.mean_completion_tokens,0)}, so the same 2,400 episodes finish in ${f(et.wall_seconds,0)} s instead of ${f(eb.wall_seconds,0)} s. Power while serving is similar; the saving comes from the shorter time.`,
  `<b>Break-even.</b> At ${f(save,1)} mWh saved per correct answer, the training energy is repaid after about ${f(even,0)} answers. This counts the serving GPU only and assumes the benchmark's load of 64 episodes at once.`,
  `<b>What is not counted.</b> Jobs take a whole node, so three GPUs sat idle during each benchmark; their energy is shown in the last column and is not part of the per-answer figure. The detailed evaluation, the dataset build and the earlier trial runs are also outside these figures.`].map(x=>`<li>${x}</li>`).join('')}

/* ---------- telemetry playback ---------- */''')
rep('''evalDetail();cost();telAnim();''', '''evalDetail();cost();energy();telAnim();''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched")
