# WOR-199: uniform MPI coupled restart gate

This is a **small local** 2-rank, 2-MeshBlock, 8×8×16 periodic coupled
closed-box experiment. It compares two continuous steps with one step,
checkpoint, and one restarted step for native FGMRES+MG and Lis USER
FGMRES+MG. Source head during the builds:
`e3ba9955e753896c62042206ec673f74246427a4`. No WOR-114 source or
running paper calculation was modified.

## Reproduce

The committed input is
[`athinput.wor199_coupled_restart`](../tst/nrfld_solver_poc/athinput.wor199_coupled_restart),
SHA256 `3ebf61a1169d2e0ecff4e70654822836517a2494af54322bf5e0d1238bbafbf3`.
It is the serial coupled test input with `nx3=16`, `x3max=3.0`, two
8-cubed MeshBlocks, and an every-cycle restart output.

Build two binaries from this isolated source worktree. For the opt-in Lis
binary, use pinned Lis 2.1.26 at `/tmp/wor196-lis-install`:

```sh
python3 configure.py --prob=nrfld_advect_radiation_pulse -nrmgfld \
  -hdf5 -h5double -mpi --ccmd=mpicxx \
  --include=/tmp/wor196-lis-install/include \
  --lib_path=/tmp/wor196-lis-install/lib --lib=lis \
  '--cflag=-DNRFLD_LIS_MPI -DOMPI_SKIP_MPICXX'
make clean && make -j8
cp bin/athena /tmp/wor199-restart-lis-athena
```

For the native binary, configure without Lis and rebuild:

```sh
python3 configure.py --prob=nrfld_advect_radiation_pulse -nrmgfld \
  -hdf5 -h5double -mpi --ccmd=mpicxx
make clean && make -j8
cp bin/athena /tmp/wor199-restart-native-athena
```

Binary SHA256: Lis
`c4aaf8e06836d278c2b0fba1ce9f14bb33e9db9d238874bd2399044608104afc`;
native `cfe2ce5852a167f7f22cda2e93754075e4f37204d58c25de0b1dabf5b7b32d7c`.

For each binary, run direct `time/nlim=2` and segment `time/nlim=1` with
`mpirun -np 2`, the committed input, and separate `-d` output directories.
The Lis runs additionally set `nrfld/linear_solver=lis_user`,
`nrfld/lis_method=fgmres`, and `nrfld/lis_preconditioner=mg_vcycle`. Resume
the segment's `nrfld_closed_box.00001.rst` with `-r`, a new `-d` directory,
and `time/nlim=2`. Name the subdirectories/logs
`{native,lis}/{direct,segment,restarted}` and
`{native,lis}/{direct,segment,restarted}.log`. Analyze with:

```sh
python3 tst/nrfld_solver_poc/wor199_restart_compare.py \
  --root /tmp/wor199-restart-2rank \
  --output tst/nrfld_solver_poc/wor199_mpi_restart_results.csv
```

The script requires every Newton solve to converge, exact final time and
topology equality, final field difference ≤`1e-10` per variable after
division by `max(1, max(abs(reference variable)))`, and mass/energy relative
drift and direct-vs-restart difference ≤`1e-12`. This denominator treats
near-zero velocity components by their absolute magnitude; it is stricter
than scaling all variables by the largest radiation or gas field.

## Observed result

| Method | Direct / segment / restarted Newton solves | Time difference | Max per-variable scaled field difference | Final mass drift | Final energy drift | Result |
|---|---:|---:|---:|---:|---:|---|
| Native FGMRES+MG | 2 / 1 / 1 | 0 ULP | 1.63e-15 | 0 | 5.51e-15 | PASS |
| Lis FGMRES+MG | 2 / 1 / 1 | 0 ULP | 1.23e-11 | 0 | 5.51e-15 | PASS |

Both final mass and energy values matched between direct and restarted runs.
The Lis-vs-native direct final field difference was `3.71e-11` under the
same per-variable scale. The largest differences are in nearly zero `vel2`
and `vel3`; all other variables differed by less than `1e-14` under this
scale. The result supports this small uniform MPI restart path only. It does
not establish AMR restart, long-time drift, or production performance.
