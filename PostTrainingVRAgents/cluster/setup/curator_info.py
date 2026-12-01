#!/usr/bin/env python3
"""Print the installed NeMo Curator version and the parts of its API that the dataset pipeline needs."""
import importlib
import inspect
import pkgutil
import sys
from importlib import metadata

print("python", sys.version.split()[0])
for d in ("nemo-curator", "nemo_curator", "ray", "pandas", "pyarrow", "cosmos-xenna"):
    try:
        print(d, metadata.version(d))
    except metadata.PackageNotFoundError:
        pass
import nemo_curator as nc

print("nemo_curator at", nc.__file__)
print("top-level:", sorted(n for n in dir(nc) if not n.startswith("_"))[:60])
mods = sorted(m.name for m in pkgutil.walk_packages(nc.__path__, "nemo_curator.") if m.name.count(".") <= 2)
print("modules (depth<=2):", mods[:120])
for name in ("nemo_curator.pipeline", "nemo_curator.stages.base", "nemo_curator.tasks", "nemo_curator.stages.text.io.reader",
             "nemo_curator.stages.text.io.writer", "nemo_curator.stages.text.filters", "nemo_curator.stages.text.modules",
             "nemo_curator.stages.deduplication.exact", "nemo_curator.backends.xenna", "nemo_curator.backends.experimental.ray_data"):
    try:
        m = importlib.import_module(name)
        pub = sorted(n for n in dir(m) if not n.startswith("_") and (inspect.isclass(getattr(m, n)) or inspect.isfunction(getattr(m, n))))
        print(f"{name}: {pub[:40]}")
    except Exception as e:  # noqa: BLE001
        print(f"{name}: import failed: {type(e).__name__}: {str(e)[:160]}")
for path, cls in (("nemo_curator.pipeline", "Pipeline"), ("nemo_curator.stages.base", "ProcessingStage"),
                  ("nemo_curator.tasks", "DocumentBatch"), ("nemo_curator.stages.text.io.reader", "JsonlReader"),
                  ("nemo_curator.stages.text.io.writer", "JsonlWriter"), ("nemo_curator.stages.text.io.writer", "ParquetWriter")):
    try:
        c = getattr(importlib.import_module(path), cls)
        print(f"{cls}{inspect.signature(c.__init__)}"[:500])
        if cls in ("ProcessingStage", "Pipeline"):
            print("  methods:", [n for n in dir(c) if not n.startswith("_")][:40])
    except Exception as e:  # noqa: BLE001
        print(f"{cls}: {type(e).__name__}: {str(e)[:160]}")
