#!/usr/bin/env python
"""Install the cricket_agent environment into NeMo RL's NeMo Gym checkout. Standard library only.

usage: install.py <code_dir> <agentic_data_dir> <nemo_rl_repo>
  <agentic_data_dir> is the output of the Curator pipeline: gym/train.jsonl, gym/validation.jsonl, hf/scorebook/.
Env: NRL_GYM_CFG (config file name, default cricket_agent.yaml), NRL_LEN_COEF (0), NRL_CALL_COST (0), NRL_ANSWER_LOG ("").
Several jobs may run this at the same time: files are written only when their content differs, and atomically.
"""
import json
import os
import re
import sys
from pathlib import Path

code, data, repo = (Path(p) for p in sys.argv[1:4])
gym = repo / "3rdparty" / "Gym-workspace" / "Gym"
dst = gym / "resources_servers" / "cricket_agent"
src = code / "gym" / "cricket_agent"
(dst / "configs").mkdir(parents=True, exist_ok=True)
(dst / "data").mkdir(exist_ok=True)


def put(path, text):
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


put(dst / "app.py", (src / "app.py").read_text(encoding="utf-8"))
put(dst / "scorebook.py", (code / "agentic" / "scorebook.py").read_text(encoding="utf-8"))
cfg = (src / "configs" / "cricket_agent.yaml").read_text(encoding="utf-8")
for key, val in (("SCOREBOOK_DIR", str(data / "hf" / "scorebook")), ("LEN_COEF", str(float(os.environ.get("NRL_LEN_COEF", "0")))),
                 ("CALL_COST", str(float(os.environ.get("NRL_CALL_COST", "0")))), ("ANSWER_LOG", os.environ.get("NRL_ANSWER_LOG", ""))):
    cfg, n = re.subn(rf"\b{key}\b(?=\s*\"?\s*$)", val, cfg, flags=re.M)
    assert n == 1, f"{key} placeholder not found exactly once"
put(dst / "configs" / os.environ.get("NRL_GYM_CFG", "cricket_agent.yaml"), cfg)

# Same dependency file as a simple existing environment, under this environment's name.
pp = (gym / "resources_servers" / "example_multi_step" / "pyproject.toml").read_text()
put(dst / "pyproject.toml", pp.replace("gym-resources-servers-example-multi-step", "gym-resources-servers-cricket-agent"))

rows = {}
for name in ("train", "validation"):
    f = data / "gym" / f"{name}.jsonl"
    link = dst / "data" / f"{name}.jsonl"
    if link.is_symlink() or link.exists():
        if not (link.is_symlink() and os.readlink(link) == str(f)):
            link.unlink()
    if not link.exists():
        try:
            os.symlink(f, link)
        except FileExistsError:
            pass
    with open(f, encoding="utf-8") as fh:
        rows[name] = sum(1 for _ in fh)
with open(data / "gym" / "validation.jsonl", encoding="utf-8") as fh:
    put(dst / "data" / "example.jsonl", "".join(fh.readline() for _ in range(6)))
first = json.loads(open(data / "gym" / "validation.jsonl", encoding="utf-8").readline())
assert [t["name"] for t in first["responses_create_params"]["tools"]] == ["find_match", "get_score", "get_batter", "calculate"]
print(f"cricket_agent installed in {dst}: {rows['train']} train tasks, {rows['validation']} validation tasks; "
      f"config {os.environ.get('NRL_GYM_CFG', 'cricket_agent.yaml')} (len_coef {os.environ.get('NRL_LEN_COEF', '0')}, call_cost {os.environ.get('NRL_CALL_COST', '0')})")
