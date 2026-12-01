"""One-off edit of report/template.html: animate the "What one training step does" diagram on its own clock."""
from pathlib import Path

p = Path(__file__).parent / "template.html"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("""<p>Each of the 60 steps runs this loop on one node with 4 GPUs: 32 tasks, 8 episodes each, 256 episodes. The highlighted box follows the playback below.</p>
<div class="card"><svg id="loop" viewBox="0 0 1080 150" role="img" aria-label="Training step loop"></svg></div>""",
    """<p>Each of the 60 steps runs this loop on one node with 4 GPUs: 32 tasks, 8 episodes each, 256 episodes. The animation spends time in each phase in proportion to how long that phase took in the step selected in the playback below.</p>
<div class="card"><div class="controls"><button id="lplay" class="on">Pause</button><span id="lstep" class="sub"></span></div>
<svg id="loop" viewBox="0 0 1080 150" role="img" aria-label="Training step loop"></svg>
<div id="loopcap" style="min-height:74px;margin-top:6px"></div></div>""")

rep(".phase text{fill:var(--t1)", ".phase .pbar{fill:var(--s2);stroke:none}.phase .ptrk{fill:var(--grid);stroke:none}#ldot{fill:var(--s2);stroke:var(--surface);stroke-width:2}\n.phase text{fill:var(--t1)")

# diagram: add a progress track per phase and a travelling dot
rep("""<text class="s" id="pht${i}" x="${x+10}" y="106"></text></g>`;""",
    """<rect class="ptrk" x="${x}" y="93" width="${w}" height="5" rx="2.5"/><rect class="pbar" id="phb${i}" x="${x}" y="93" width="0" height="5" rx="2.5"/><text class="s" id="pht${i}" x="${x+10}" y="114"></text></g>`;""")
rep("""g+=S('path',{class:'edge',d:`M${1080-w/2} 88 V 130 H ${w/2} V 88`})+S('text',{x:540,y:144,'text-anchor':'middle'},'next step');$('loop').innerHTML=g}""",
    """g+=S('path',{class:'edge',d:`M${1080-w/2} 98 V 134 H ${w/2} V 98`})+S('text',{x:540,y:147,'text-anchor':'middle'},'next step')+S('circle',{id:'ldot',r:6,cx:0,cy:30});$('loop').innerHTML=g;LG={w,gap}}
let LG=null,lPh=0,lT=0,lLast=0,lRun=true;
const PCAP=[
 s=>`32 tasks are drawn from the training set; each will be attempted 8 times, giving 256 episodes for this step.`,
 (s,p)=>`vLLM generates on all 4 GPUs while NeMo Gym runs the agent loop: the model calls <i>find_match</i>, then <i>get_score</i> or <i>get_batter</i>, then usually <i>calculate</i>, reading each result before the next call. Episodes finished: <b>${Math.round(256*p)}</b> of 256, about ${f(s['Mean Generation Length'],0)} output tokens each.`,
 s=>`The environment checks every final answer against the exact number. A correct answer earns 1 minus small costs for tokens and extra tool calls; anything else earns 0. Average reward this step: <b>${f(s['Avg Reward'],3)}</b>.`,
 s=>`The trainer recomputes the log-probability of every generated token, then scores each episode against the other 7 episodes of the same task (leave-one-out baseline) to get its advantage.`,
 s=>`One GRPO gradient step on the rank-32 LoRA adapter (Automodel, FSDP over the 4 GPUs). The base model's weights stay frozen. Loss this step: <b>${f(s.Loss,2)}</b>.`,
 s=>`The adapter is merged into the weights and pushed to the four vLLM engines, so the next step's rollouts come from the updated policy.`];
function loopFrame(now){requestAnimationFrame(loopFrame);if(!LG||!$('ldot'))return;const dt=Math.min(100,now-lLast);lLast=now;if(!lRun)return;
 const st=ST[cur-1],secs=PH.map(p=>st[p[2]]||0),tot=secs.reduce((a,v)=>a+v,0)||1,dur=lPh<6?Math.max(900,Math.min(5200,9000*secs[lPh]/tot)):900;
 lT+=dt;let p=lT/dur;if(p>=1){p=0;lT=0;lPh=(lPh+1)%7}
 const {w,gap}=LG;PH.forEach((_,i)=>{$('ph'+i).classList.toggle('act',i===lPh);$('phb'+i).setAttribute('width',i<lPh?w:i===lPh?w*p:0)});
 const dot=$('ldot');if(lPh<6){dot.setAttribute('cx',lPh*(w+gap)+w*p);dot.setAttribute('cy',30)}
 else{const pts=[[1080-w/2,98],[1080-w/2,134],[w/2,134],[w/2,98]],len=[36,1080-w,36],L=len[0]+len[1]+len[2];let d=p*L,k=0;while(k<2&&d>len[k]){d-=len[k];k++}const q=d/len[k];dot.setAttribute('cx',pts[k][0]+(pts[k+1][0]-pts[k][0])*q);dot.setAttribute('cy',pts[k][1]+(pts[k+1][1]-pts[k][1])*q)}
 $('lstep').textContent=`Timings from step ${cur} of 60 (${f(st['Total step time'],0)} s in total)`;
 $('loopcap').innerHTML=lPh<6?`<h3>${lPh+1}. ${PH[lPh][0]} <span class="sub" style="font-weight:400">${f(secs[lPh],1)} s, ${f(100*secs[lPh]/st['Total step time'],0)}% of this step</span></h3><p>${PCAP[lPh](st,p)}</p>`:`<h3>Next step</h3><p>The loop repeats with 32 new tasks. Over 60 steps the run made ${f(60*256,0)} episodes.</p>`}
$('lplay').onclick=()=>{lRun=!lRun;$('lplay').textContent=lRun?'Pause':'Play';$('lplay').classList.toggle('on',lRun)};
if(matchMedia('(prefers-reduced-motion:reduce)').matches){lRun=false;$('lplay').textContent='Play';$('lplay').classList.remove('on')}
requestAnimationFrame(loopFrame);""")

# the training playback no longer drives the diagram: it only advances the step
rep("""function tick(){sub=(sub+1)%PH.length;PH.forEach((_,i)=>$('ph'+i).classList.toggle('act',i===sub));if(sub===0){if(cur>=60){stop();return}setStep(cur+1)}}""",
    """function tick(){if(cur>=60){stop();return}setStep(cur+1)}""")
rep("timer=setInterval(tick,110);", "timer=setInterval(tick,450);")
p.write_text(s, encoding="utf-8")
print("patched")
