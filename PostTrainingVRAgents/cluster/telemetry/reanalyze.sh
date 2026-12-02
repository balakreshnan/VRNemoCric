#!/bin/bash
# Re-run analyze.py for a finished run with the same windows finish.sbatch uses. Keeps the previous outputs as *.old.
# usage: reanalyze.sh <run_name>
source "${CODE_DIR:-/home/bbalakreshna/agentic-vr}/env.sh"
RUN=$AG_RUNS/${1:?run name}
declare -A s; win=""
while read -r job ts what rest; do
  [[ $what == start ]] && s[$job]=$ts
  [[ $what == end && -n ${s[$job]:-} ]] && win="$win --window job$job:${s[$job]}:$ts"
done < "$RUN/jobs.tsv"
first=$(awk '$3=="start"{print $2; exit}' "$RUN/jobs.tsv"); last=$(awk '$3=="end"{v=$2} END{print v}' "$RUN/jobs.tsv")
for f in summary.json timeseries.csv; do [[ -f $RUN/telemetry.$f.old ]] || cp -p "$RUN/telemetry.$f" "$RUN/telemetry.$f.old"; done
python3 "$CODE_DIR/telemetry/analyze.py" "$RUN/telemetry" "$RUN/telemetry" --window "training:$first:$last" $win --bucket 30 | head -3
python3 - "$RUN" <<'PY'
import csv, json, sys
R = sys.argv[1]
def col(f):
    return [float(r["gpu_power_total_w"]) for r in csv.DictReader(open(f)) if r["gpu_power_total_w"]]
o, n = col(R + "/telemetry.timeseries.csv.old"), col(R + "/telemetry.timeseries.csv")
so, sn = json.load(open(R + "/telemetry.summary.json.old")), json.load(open(R + "/telemetry.summary.json"))
print("power series W  old mean/max %.0f/%.0f  new mean/max %.0f/%.0f" % (sum(o)/len(o), max(o), sum(n)/len(n), max(n)))
print("series energy kWh  old %.2f  new %.2f  summary %.3f" % (sum(o)*30/3.6e6, sum(n)*30/3.6e6, sn["windows"]["training"]["totals"]["gpu_energy_kwh"]))
print("summary unchanged:", so["windows"] == sn["windows"])
PY
