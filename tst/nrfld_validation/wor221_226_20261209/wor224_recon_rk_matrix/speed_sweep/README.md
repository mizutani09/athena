# WOR-224: radiation-pulse travel-distance check

Purpose: test whether increasing the imposed advective travel makes the RK2
versus RK3 difference easier to resolve. This is a **verification experiment**,
not a performance benchmark or a publication-solver change.

The existing `v_adv=1e6 cm/s` static and moving calculations from XD job
360355 are the baseline. The eight static profiles are reused unchanged.
The additional moving-frame calculations use `v_adv=4e6` and `8e6 cm/s`.
All other input parameters, the `128 × 8 × 8` cubic-cell mesh, the physical
end time `4.8005617271e-5 s`, solver tolerances, reconstruction/RK choices,
periodic boundaries and output rules are unchanged. Imposed travel is
approximately 24 and 48 coarse cells, versus 6 baseline cells. The largest
speed is about 0.33 of the background ideal-gas sound speed and only
`2.7e-4 c`. The 48-cell case crosses the periodic plot boundary in its tail;
analysis must align the moving profile **periodically**.

The publication source baseline is commit
`54494e9ee31c8abf87e2a7b9429748516383dd5d`, `src` tree
`62db17d416cd7f2e733b134d95f939a7c33746cf`. The isolated reconstruction
overlay has `src` tree `e422a2b834c3f7b4c62900a2f9540a0d41bf6350`.
The reused XD binary SHA-256 is
`32df02c482babb21753062f249dfce465e933a119594f3fa10d8425291177949`.
It was built with MPI, double-precision HDF5, `--nghost=3`, and `-O3`.

Input generation:

```bash
python3 make_inputs.py inputs_full
python3 make_inputs.py inputs_pilot --pilot-steps 30
```

The remote root is
`/work/mizutaniks/wor224_speed_sweep_20261209/`. XD pilot job **360741**
completed on P-debug in 29 seconds (exit 0). All eight 30-step cases have
positive saved fields, at most three Newton iterations per step, true FGMRES
relative residual below `1e-8`, and no retry. The largest Slurm step MaxRSS
was approximately 1.20 GiB, below the 24 GiB allocation. Four full jobs
depend on its successful completion and use
P-test-a, with four cases per job: **360743** (`v4`, `3/3f`), **360744**
(`v4`, `3c/wenoz`), **360745** (`v8`, `3/3f`), and **360746** (`v8`,
`3c/wenoz`). Their status and numerical results must be checked before any
conclusion. The 30-step local one-rank pilot at `v8` also completed for all eight
choices with no retry; Newton required at most three iterations and true
FGMRES residuals stayed below `1e-8`. The local pilot files are at
`/home/kosuke/simulation/wor224_speed_sweep_runs_20261209/local_pilot_v8/`.

After the full results are available, use `analyze_speeds.py` with the
existing 360355 run, the four new job directories and an output directory.
The script audits solver convergence, conservation and positivity; it aligns
the periodic moving profiles, subtracts the imposed bulk velocity, and
reports frame consistency and RK2/RK3 profile differences at all speeds.
