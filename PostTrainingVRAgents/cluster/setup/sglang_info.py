#!/usr/bin/env python3
"""Report what the SGLang image provides, or (--flags) print the parser flags to serve Nemotron 3.5 with.

Parser names are read from the installed SGLang instead of being assumed, because they differ between versions.
"""
import glob
import importlib
import os
import re
import sys


def names_from(module, attr_candidates):
    try:
        m = importlib.import_module(module)
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"[:200]
    for cls, attr in attr_candidates:
        obj = getattr(m, cls, None)
        d = getattr(obj, attr, None) if obj is not None else None
        if isinstance(d, dict):
            return sorted(d), None
    return None, "no known registry attribute in " + module


tool, tool_err = names_from("sglang.srt.function_call.function_call_parser",
                            [("FunctionCallParser", "ToolCallParserEnum")])
reason, reason_err = names_from("sglang.srt.parser.reasoning_parser", [("ReasoningParser", "DetectorMap")])
if reason is None:
    reason, reason_err = names_from("sglang.srt.reasoning_parser", [("ReasoningParser", "DetectorMap")])


def pick(names, prefs):
    for p in prefs:
        for n in names or []:
            if n == p:
                return n
    for p in prefs:
        for n in names or []:
            if p in n:
                return n
    return None


# Nemotron 3.5 writes tool calls in the Qwen3-Coder XML style (NeMo RL's Lightning recipe uses vLLM's qwen3_coder
# parser) and reasoning between <think> tags.
tool_pick = pick(tool, ["nemotron_v3", "nemotron", "qwen3_coder", "qwen3-coder", "qwen_coder", "qwen"])
reason_pick = pick(reason, ["nemotron_v3", "nemotron_3", "nemotron", "nano_v3", "qwen3", "deepseek-r1"])

if "--flags" in sys.argv:
    out = []
    if tool_pick:
        out += ["--tool-call-parser", tool_pick]
    if reason_pick:
        out += ["--reasoning-parser", reason_pick]
    print(" ".join(out))
    sys.exit(0)

import platform

import torch

print("python", sys.version.split()[0], platform.machine(), "torch", torch.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0), "arch list", torch.cuda.get_arch_list())
for mod in ("sglang", "sgl_kernel", "flashinfer", "triton", "transformers"):
    try:
        m = importlib.import_module(mod)
        print(mod, getattr(m, "__version__", "?"), os.path.dirname(getattr(m, "__file__", "") or ""))
    except Exception as e:  # noqa: BLE001
        print(mod, "not importable:", type(e).__name__, str(e)[:120])
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _k(p, n: tl.constexpr):
        o = tl.arange(0, n)
        tl.store(p + o, tl.load(p + o) + 1.0)

    t = torch.zeros(64, device="cuda")
    _k[(1,)](t, 64)
    print("triton kernel ok", float(t.sum()) == 64.0)
except Exception as e:  # noqa: BLE001
    print("triton kernel FAIL", type(e).__name__, str(e)[:200])

import sglang

root = os.path.dirname(sglang.__file__)
models = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(root, "srt", "models", "*.py")))
print("model files matching nemotron/mamba/hybrid:", [m for m in models if re.search(r"nemotron|mamba|hybrid|nano", m, re.I)])
hits = []
for p in glob.glob(os.path.join(root, "srt", "**", "*.py"), recursive=True):
    try:
        txt = open(p, encoding="utf-8", errors="ignore").read()
    except OSError:
        continue
    if re.search(r"NemotronH", txt):
        hits.append(os.path.relpath(p, root))
print("files mentioning NemotronH:", hits[:12])
print("tool-call parsers:", tool or tool_err)
print("reasoning parsers:", reason or reason_err)
print("picked: tool", tool_pick, "| reasoning", reason_pick)
lora = [os.path.relpath(p, root) for p in glob.glob(os.path.join(root, "srt", "lora", "*.py"))]
print("lora support files:", len(lora))
