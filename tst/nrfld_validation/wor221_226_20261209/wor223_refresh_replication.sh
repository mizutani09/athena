#!/usr/bin/env bash
# Refresh Slurm receipts and validated run CSV, then regenerate supplemental results.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$here/wor223_replication_results
remote=mizutaniks@xd02.cfca.nao.ac.jp
root=/work/mizutaniks/wor221_226_20261209
mkdir -p "$out"
ssh -o BatchMode=yes "$remote" \
  'sacct -n -X -P -j 357976,357977,357978,357983,359878,359879,359880,360020,360021,361113,361830,361831,361832,361833,361850,361851,361852,361853,361854,361855,361862,362233,362235,362236,362237,362238,362239,362240 --format=JobID,JobName%30,Partition,State,Submit,Start,End,Elapsed,NNodes,AllocNodes,NodeList%150,ExitCode' \
  > "$out/slurm_metadata_20261211.psv"
ssh -o BatchMode=yes "$remote" \
  'cd /work/mizutaniks/wor221_226_20261209/output; for d in wor223_weak_90step_n*_* wor223_104pilot_job359878; do test -d "$d" || continue; for f in placement.txt modules.log input_binary_source.sha256 slurm_job.txt protocol.txt start.txt complete.txt numerical_gate.txt kernel.txt lscpu.txt; do test -f "$d/$f" && printf "%s\n" "$d/$f"; done; done | tar -cf - -T -' \
  | tar -xf - -C "$out"
# Normalize presentation-only whitespace in local copies of Slurm/module receipts.
# Exact originals remain on XD2000.
python3 - "$out" <<'PY'
from pathlib import Path
import sys
for name in ("modules.log", "slurm_job.txt"):
    for path in Path(sys.argv[1]).glob(f"wor223_weak_90step_n*_*/{name}"):
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()).rstrip()+"\n")
PY
if ssh -o BatchMode=yes "$remote" \
    "test -f $root/analysis_replication_20261210/wor223_replication_results/wor223_weak_runs_90step.csv"; then
  scp -q "$remote:$root/analysis_replication_20261210/wor223_replication_results/wor223_weak_runs_90step.csv" \
    "$out/remote_all_validated_jobs.csv"
fi
if test -f "$out/remote_all_validated_jobs.csv"; then
  python3 "$here/wor223_replication_statistics.py" "$out/remote_all_validated_jobs.csv"
else
  python3 "$here/wor223_replication_statistics.py"
fi
