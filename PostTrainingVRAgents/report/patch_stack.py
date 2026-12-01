"""One-off edit of report/template.html: table of the model, datasets and software used, NVIDIA components marked."""
from pathlib import Path

p = Path(__file__).parent / "template.html"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("<h2>What one training step does</h2>", """<h2>Model, datasets and software used</h2>
<p>Everything the run was built on. Components from NVIDIA carry a badge. "Checked" versions were printed by jobs on Rhea on 1 December 2026; "recorded" versions come from the notes of the 24 November run on the same environments and were not printed again.</p>
<div class="card"><div class="controls" id="stk_btn" role="group" aria-label="Filter"></div><p class="sub" id="stk_count"></p><div class="tw" id="t_stack"></div></div>

<h2>What one training step does</h2>""")
rep(".traj{display:grid;gap:6px}", ".badge.nv{border-color:var(--good);color:var(--good);font-weight:600}#t_stack td:first-child{white-space:nowrap;color:var(--t3)}#t_stack table{min-width:900px}\n.traj{display:grid;gap:6px}")
rep("/* ---------- step loop ---------- */", r"""/* ---------- software stack ---------- */
const STACK=[
 ['Model','Nemotron 3.5 Lightning 30B-A3B (BF16)',1,'Base model that was post-trained: hybrid Mamba-Transformer, mixture of experts, about 3B parameters active per token','nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, 61 GB'],
 ['Model','LoRA adapter (output of this run)',0,'The only trained weights: rank 32, 99 weight pairs','95 MB, public on Hugging Face'],
 ['Dataset','CricketData-T20-Reasoning-Qwen3.8-Full',0,'Source: 500,000 cricket questions with the match state each was computed from','Balab2021, CC0'],
 ['Dataset','CricketData-T20-Agentic-ToolUse',0,'Built in this project: tool-use tasks, scorebook, checker','Balab2021, CC0, public'],
 ['Data pipeline','NeMo Curator',1,'Pipeline framework: readers, writers, custom stages for extraction, de-duplication, filtering, task generation, validation','1.4.0 (checked)'],
 ['Data pipeline','Cosmos Xenna',1,'Executor that runs the Curator stages on Ray','0.2.0 (checked)'],
 ['Data pipeline','Ray',0,'Distributed runtime under Xenna','2.60.1 (checked)'],
 ['Data pipeline','pandas, PyArrow',0,'Tables and Parquet files','3.1.2, 26.0.1 (checked)'],
 ['Training','NeMo RL',1,'Reinforcement-learning loop: GRPO, leave-one-out baseline, checkpointing, weight sync to the rollout engines','main, commit a03ffa1 (checked)'],
 ['Training','NeMo Automodel',1,'Training backend: its own Nemotron-H implementation, LoRA layers, FSDP across the 4 GPUs','0.6.1 on PyTorch 2.13 (recorded)'],
 ['Training','NeMo Gym',1,'Environment framework: agent loop, tool endpoints, reward; hosts the cricket_agent environment','version pinned by NeMo RL (not printed)'],
 ['Training','Transformer Engine',1,'Attention and linear kernels used by Automodel','2.18 (recorded)'],
 ['Training','vLLM',0,'Rollout generation inside NeMo RL, one engine per GPU, tool-call and reasoning parsing','0.33 on PyTorch 2.14 (recorded)'],
 ['Training','flash-attn, mamba-ssm, causal-conv1d, DeepEP, FlashInfer',0,'Compiled kernels for training and rollouts, built from source for sm_90 and sm_100','2.8.1, 2.3.2, 1.6.2, FlashInfer 0.7.2 (recorded)'],
 ['Training','Triton',0,'JIT kernels; patched at start-up by the project to target Vera Rubin','3.7 and 3.8 (recorded)'],
 ['Training','Ray, Hydra / OmegaConf, uv',0,'Process orchestration, configuration, Python environments','Python 3.13.14 (recorded)'],
 ['Serving and evaluation','SGLang, Vera Rubin build',1,'Serves base and tuned models for evaluation and inference. SGLang is open source; the Rubin image is built by NVIDIA','0.5.20, image dl/dgx/sglang:rubin-py3-devel (checked)'],
 ['Serving and evaluation','PyTorch, NVIDIA Rubin build',1,'Framework inside the SGLang and tooling containers','2.15.0a0 rubin, CUDA 13.5 (checked)'],
 ['Serving and evaluation','sgl-kernel, FlashInfer, transformers',0,'Kernels and tokenizer under SGLang','0.4.7, 0.7.1, 5.12.1 (checked)'],
 ['Serving and evaluation','Evaluation client (project code)',0,'Agent loop against the OpenAI-compatible API, tool execution, scoring','Python standard library'],
 ['Telemetry','nvidia-smi',1,'GPU utilisation, memory, power, temperature; NVLink counters; GPU processes','driver 620.70.10 (checked)'],
 ['Telemetry','Sampler and analysis (project code)',0,'Reads nvidia-smi, /proc and /sys every few seconds; computes energy and network volumes','Python standard library'],
 ['Publishing and tracking','Hugging Face Hub (huggingface_hub)',0,'Public dataset and adapter repositories','not printed'],
 ['Publishing and tracking','Weights & Biases',0,'Training metrics, telemetry time series, benchmark tables','not printed'],
 ['Publishing and tracking','safetensors',0,'Adapter files and the file-level merge into the checkpoint','not printed'],
 ['Infrastructure','Vera Rubin GPUs (VR NVL72)',1,'4 per node, 286.5 GB each','Rhea cluster'],
 ['Infrastructure','Vera CPU',1,'Host processors: 352 threads and about 1.43 TB memory per node','aarch64'],
 ['Infrastructure','NVLink',1,'GPU-to-GPU links, 36 per GPU','counters sampled'],
 ['Infrastructure','CUDA toolkit',1,'Compilers and libraries in the containers','13.5 (checked)'],
 ['Infrastructure','NVIDIA PyTorch container',1,'Tooling image that hosts the Curator, NeMo RL and merge environments','dl/dgx/pytorch:main-py3-devel, arm64'],
 ['Infrastructure','enroot and pyxis',1,'Container runtime and Slurm plugin used to run the images','cluster install'],
 ['Infrastructure','Slurm, Lustre, RoCE network',0,'Scheduler, shared storage for models, data and runs, node networking','cluster install']];
let stkF='all';
function stack(){const nv=STACK.filter(r=>r[2]).length;$('stk_btn').innerHTML=[['all','All components'],['nv','NVIDIA only'],['other','Others']].map(b=>`<button data-f="${b[0]}" class="${stkF===b[0]?'on':''}" aria-pressed="${stkF===b[0]}">${b[1]}</button>`).join('');
 $('stk_btn').querySelectorAll('button').forEach(b=>b.onclick=()=>{stkF=b.dataset.f;stack()});
 const rows=STACK.filter(r=>stkF==='all'||(stkF==='nv')===!!r[2]);
 $('stk_count').textContent=`${STACK.length} components, ${nv} from NVIDIA. Showing ${rows.length}.`;
 $('t_stack').innerHTML=`<table><tr><th>Area</th><th>Component</th><th>What it did in this run</th><th>Version or identifier</th></tr>${rows.map((r,i)=>`<tr><td>${i===0||rows[i-1][0]!==r[0]?r[0]:''}</td><td><b>${r[1]}</b>${r[2]?' <span class="badge nv">NVIDIA</span>':''}</td><td>${r[3]}</td><td>${r[4]}</td></tr>`).join('')}</table>`}

/* ---------- step loop ---------- */""")
rep("function renderAll(){tiles();cmp();flow();", "function renderAll(){tiles();cmp();flow();stack();")
p.write_text(s, encoding="utf-8")
print("patched")
