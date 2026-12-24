#!/usr/bin/env python3
"""Add a synchronized 90-step wall timer to an isolated PLUTO main.c copy."""
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()

def replace(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit(f"expected one insertion point: {old!r}, found {s.count(old)}")
    s = s.replace(old, new)

replace('  double scrh;\n  Data   data;',
        '  double scrh;\n  double bench_start = 0.0, bench_local = 0.0, bench_max = 0.0;\n  Data   data;')
replace('  while (!last_step){\n',
        '''  while (!last_step){
    if (g_stepNumber == 1) {
      MPI_Barrier(MPI_COMM_WORLD);
      bench_start = MPI_Wtime();
    }
''')
replace('  /*  Prevent double output when maxsteps == 0 */',
        '''  if (g_stepNumber > 1) {
    MPI_Barrier(MPI_COMM_WORLD);
    bench_local = MPI_Wtime() - bench_start;
    MPI_Allreduce(&bench_local, &bench_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    print("> BENCH_WARMUP=1 TIMED_STEPS=%d MAX_WALL_SECONDS=%.12f SEC_PER_STEP=%.12f FINAL_TIME=%.12e\\n",
          g_stepNumber-1, bench_max, bench_max/(g_stepNumber-1), g_time);
  }

  /*  Prevent double output when maxsteps == 0 */''')
p.write_text(s)
