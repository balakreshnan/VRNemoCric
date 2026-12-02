"""Move the NeMo RL / NeMo Gym / vLLM explanation from the training-step animation to the End-to-end flow section."""
from pathlib import Path

p = Path(__file__).parent / "template.html"
s = p.read_text(encoding="utf-8")
a = s.index('\n<h3 style="margin-top:14px">The three pieces behind this loop')
b = s.index('NeMo RL updates the adapter → vLLM gets the new weights.</p>') + len('NeMo RL updates the adapter → vLLM gets the new weights.</p>')
block = s[a:b]
s = s[:a] + s[b:]
block = block.replace("The three pieces behind this loop, and why each is there",
                      "The training loop in the middle row: NeMo RL, NeMo Gym and vLLM, and why each is there")
block = block.replace('<p class="sub">Phases 1, 4, 5 and 6 above.</p>', '<p class="sub">In the diagram: “NeMo RL trainer”. It sends weights (orange) to vLLM and produces the LoRA adapter.</p>')
block = block.replace('<p class="sub">Phases 2 and 3 above.</p>', '<p class="sub">In the diagram: “NeMo Gym environment”. It takes tasks (blue) from the agentic dataset.</p>')
block = block.replace('<p class="sub">Phase 2 above; receives the weights in phase 6.</p>', '<p class="sub">In the diagram: “vLLM rollouts”. It sits between the environment and the trainer.</p>')
assert "Phase" not in block
t = '<div id="flowinfo" style="min-height:66px;margin-top:8px"></div>'
assert s.count(t) == 1
s = s.replace(t, t + block)
p.write_text(s, encoding="utf-8", newline="\n")
print("moved")
