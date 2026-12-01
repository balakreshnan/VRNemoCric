#!/usr/bin/env python
"""Merge a NeMo RL LoRA adapter into the Nemotron 3.5 Lightning checkpoint at the file level, for serving with SGLang.

usage: merge_safetensors.py <base_model_dir> <adapter_dir> <out_dir>
For every adapter pair (lora_A, lora_B) the base weight becomes  W + (lora_alpha / r) * B @ A  (computed in float32,
stored in the base dtype). All other tensors, the tensor names, the shard layout and the config files are kept exactly
as in the base checkpoint, so anything that loads the base model loads the merged one. Shards without a merged tensor
are linked, not copied. Fails unless every adapter tensor found its base weight.

Adapter names (PEFT style, written by NeMo RL):  base_model.model.model.layers.N.mixer.X.lora_A.weight
Base names:                                       backbone.layers.N.mixer.X.weight      (mtp.* stays mtp.*)
"""
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

base, adapter, out = (Path(p) for p in sys.argv[1:4])
cfg = json.loads((adapter / "adapter_config.json").read_text())
assert cfg.get("peft_type", "LORA") == "LORA" and not cfg.get("use_dora"), "only plain LoRA adapters are supported"
r, alpha = cfg["r"], cfg["lora_alpha"]
scale = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
lora = load_file(str(adapter / "adapter_model.safetensors"))


def base_name(k):
    k = k.removeprefix("base_model.model.")
    k = "backbone." + k.removeprefix("model.") if k.startswith("model.") else k
    return k


pairs = {}
for k, v in lora.items():
    for tag in (".lora_A.weight", ".lora_B.weight"):
        if k.endswith(tag):
            pairs.setdefault(base_name(k[:-len(tag)]) + ".weight", {})[tag[6]] = v
assert all(set(p) == {"A", "B"} for p in pairs.values()), "adapter has an unpaired lora_A / lora_B tensor"
assert 2 * len(pairs) == len(lora), f"{len(lora) - 2 * len(pairs)} adapter tensors are not lora_A/lora_B weights"

out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
done, report = set(), []
shards = sorted(base.glob("*.safetensors"))
for shard in shards:
    with safe_open(str(shard), "pt") as f:
        keys = set(f.keys())
        meta = f.metadata()
    hit = sorted(keys & set(pairs))
    dst = out / shard.name
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if not hit:
        os.symlink(shard.resolve(), dst)
        continue
    tensors = load_file(str(shard))
    for k in hit:
        w = tensors[k]
        a, b = pairs[k]["A"].to(dev, torch.float32), pairs[k]["B"].to(dev, torch.float32)
        delta = scale * (b @ a)
        assert delta.shape == w.shape, f"{k}: delta {tuple(delta.shape)} does not fit weight {tuple(w.shape)}"
        w32 = w.to(dev, torch.float32)
        merged = (w32 + delta).to(w.dtype)
        report.append({"tensor": k, "shard": shard.name, "rel_change": round(float(delta.norm() / w32.norm()), 6),
                       "max_abs_delta": round(float(delta.abs().max()), 6),
                       "changed_after_rounding": bool((merged.to(torch.float32) != w32).any())})
        tensors[k] = merged.cpu()
        done.add(k)
    save_file(tensors, str(dst), metadata=meta or {"format": "pt"})
    del tensors
    print(f"{shard.name}: merged {len(hit)} tensors", flush=True)
missing = sorted(set(pairs) - done)
assert not missing, f"{len(missing)} adapter targets not found in the base checkpoint, e.g. {missing[:4]}"
for f in base.iterdir():
    if f.is_file() and f.suffix in (".json", ".jinja", ".txt", ".model") and not (out / f.name).exists():
        shutil.copy(f, out / f.name)
rel = [x["rel_change"] for x in report]
summary = {"base": str(base), "adapter": str(adapter), "r": r, "lora_alpha": alpha, "scale": scale, "merged_tensors": len(done),
           "adapter_tensors": len(lora), "shards_rewritten": len({x["shard"] for x in report}), "shards_linked": len(shards) - len({x["shard"] for x in report}),
           "rel_change_mean": round(sum(rel) / len(rel), 6), "rel_change_max": max(rel),
           "tensors_unchanged_after_rounding": sum(not x["changed_after_rounding"] for x in report), "tensors": report}
(out / "merge_report.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k != "tensors"}))
