# WOR-206: bounded tangential reconstruction at conservative AMR faces

## Decision and scope

The unbounded tangential coarse-side reconstruction can produce a negative
radiation-energy ghost at a steep, oblique front. A cell-energy floor applied
only to that ghost would change the fine face flux without changing the
coarse face moment, so it is not a conservative fix. This candidate instead
uses **one positivity scale for all four fine subfaces** of a coarse face and
applies the scaled offset in the ghost, coarse face moment, and linear
correction paths. Tangential reconstruction is restored as the default for
the qualified conservative AMR operator. The existing environment override
still permits an explicit off control.

This change is for the conservative AMR path only. The FLD constructor still
allows that path by default only for qualified Test C, Mach 5, and the
specified coupled thermal-wave configuration. It does not qualify arbitrary
AMR problem generators or resolve a pre-existing negative active-cell Er.

## Mechanism

At each 2-by-2 fine face patch, let `F_i` be the four fine cell-center Er
values, `C` the coarse cell-center Er, and `delta_i` the paired tangential
linear offset. The fine ghost is

```text
G_i = [F_i + 2 (C + theta delta_i)] / 3.
```

For nonnegative `F_i`, `F_i - delta_i` is the average of the two paired
tangential neighbors and is nonnegative. The four `delta_i` sum to zero.
The new common `theta` is the largest value in `[0,1]` (with a roundoff
margin) that keeps all four `C + theta delta_i` nonnegative. Thus a smooth
positive linear patch retains `theta=1`; an endangered patch flattens only
as far as needed. The same `theta delta_i` enters the D-weighted coarse face
moment. One-sided clipping of `G_i` would not have that property and would
introduce a kink inconsistent with the Krylov correction operator.

The frozen scale used by the Krylov direction is an approximation to the
derivative where the limiter activates. The nonlinear solve and conservation
were checked in the active-interface and regridding runs below.

## Controls and results

All thermal controls use the same fixed opacity floor `sigma_r_floor=0.01
cm^-1`, RK2, `dt=10^-9 s`, and elapsed time `10^-7 s`. Four MPI ranks were
used. The static x=50 cm interface is a stress test; the paper AMR case is
the separate adopted configuration. The comparison uniform mesh has the
same finest cell width, `3.125 cm`, as the static-interface cases.

| Case | Tangential rule | Front at 10 K (cm) | Tgas contrast L1 vs uniform | Erad contrast L1 vs uniform | Maximum relative total-energy drift |
| --- | --- | ---: | ---: | ---: | ---: |
| Static x=50 cm | off | 58.08526962 | 0.001565652 | 0.001757866 | 8.88e-16 |
| Static x=50 cm | bounded on | 58.08523084 | 0.001557141 | 0.001746255 | 1.11e-15 |
| Static x=25 cm | off | 59.95932454 | 0.003233288 | 0.014176532 | 9.99e-16 |
| Static x=25 cm | bounded on | 59.95932287 | 0.003100110 | 0.013522942 | 7.77e-16 |
| Uniform comparison | no AMR face | 57.82520438 | — | — | 1.33e-15 |

At x=50 cm the unbounded rule had failed before the first step, with
`Er_ghost=-3.13109e-5`; reducing `dt` by ten did not remove that negative
state (see the preceding qualification report). The bounded rule finished
101 cycles with zero mass drift. At x=25 cm, bounded and unbounded tangent
gave identical saved fields, demonstrating that the scale is inactive on a
smooth enough interface. Relative to tangent off, the bounded x=25 cm run
reduced Tgas/Erad contrast L1 by 4.12%/4.61%; the x=50 cm reductions were
0.54%/0.66%. The front difference is small in these controls and the large
static x=25 cm front error is mainly due to its coarse outer region.

The paper AMR case with bounded tangent has identical saved `Tgas`, `Erad`,
coordinates, and topology to the adopted tangent-off candidate. Its 10 K
front remains `60.75429256 cm`, maximum relative total-energy drift
`3.22e-15`, and mass drift zero. Its AMR face lies away from the steep front
over this interval, so this equality does not test the active limiter.

The restart/regrid control created 168 MeshBlocks after the checkpoint
(120 to 288 total). The first restarted step changed global total energy by
`7.46e-16`; combined maximum drift was `7.77e-16`, with zero mass drift.
In the multidimensional Test C N32 controls with either a fixed flux
limiter at opacity `4` or a variable flux limiter at opacity `0.04`, bounded
and unbounded builds gave
identical summaries and all 36 shared-mode VTK files in each case were
byte-identical. The shared-mode diffusion ledgers were `4.35e-21` and
`4.76e-20`, respectively; minimum Er values were `0.22931` and `0.37712`.

## Reproduction and provenance

The source changes are limited to the common-face tangential offset,
ghost application, coarse face moments, Krylov correction path, and the
qualified default. The publication candidate, its input files, and the
`fld-paper` TeX and figures were not changed. The controls are under
`/home/kosuke/simulation/wor206_tangent_runs_20261205`; prior controls are
under `/home/kosuke/simulation/wor206_amr_runs_20261205`. The corresponding
input files are in `../wor206_amr_qualification_20261205/inputs/`.

Build thermal-wave executable:

```sh
python3 configure.py --prob=nrfld_thermal_wave --eos=general/thermal_wave -nrmgfld -hdf5 -mpi -debug
make -j12
```

Run each thermal control from its own directory with the matching input:

```sh
env -u ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION \
  mpiexec -n 4 /path/to/bin/athena -i input.used > run.log 2>&1
```

To analyze saved runs and remake the comparison plot:

```sh
python3 doc/wor206_tangential_positivity_20261205/analyze.py \
  --candidate-runs /home/kosuke/simulation/wor206_tangent_runs_20261205 \
  --previous-runs /home/kosuke/simulation/wor206_amr_runs_20261205
```

For the default-on regrid control, run
`doc/wor206_amr_qualification_20261205/reproduce_regrid.sh RUN_ROOT 4`
with the thermal executable. For Test C, configure with
`--prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -mpi` and invoke
`tst/nrfld_validation/wor102_profile_comparison.py` with
`--resolutions 32 --contrast 0.1 --transverse-amplitude 0.8
--assembled-jv --tangential-reconstruction --mpi-ranks 4 --skip-two-point`.
Use `--opacity 4 --fixed-limiter` for the fixed control and `--opacity 0.04`
for the variable control. The unpacked `raw/` archives reproduce all
reported comparisons without a new solve.

The source tree and executable SHA are in `provenance.txt`. The detailed
values, input and HDF hashes, and regrid topology are in `metrics.json`.
Compressed thermal snapshots, histories, logs, the regrid checkpoint, and
Test C shared-mode VTK output are in `raw/`. They can be restored with
`bash doc/wor206_tangential_positivity_20261205/unpack.sh DESTINATION`.
Analysis also needs the previous uniform and unbounded controls; those are
packaged in `../wor206_amr_qualification_20261205/raw/` and can be restored
with its `unpack.sh`. The earlier unbounded failure log is in
`../wor206_amr_qualification_20261205/logs/front_fail.log.gz`.

## Practical guidance

For a supported conservative AMR problem, leave bounded tangential
reconstruction enabled when face-parallel Er gradients matter. It restores
the linear coarse-side profile and has improved the measured Test C and
thermal-wave interface errors. It offers no spatial advantage on a flat
face. Sharp low-Er fronts are the risk case for the unbounded formula;
the bounded formula safely reduces the offset there. Explicit off remains
useful as an A/B diagnostic. The paper thermal-wave result is unchanged
by this candidate, but any new AMR application still needs its own
conservation, positivity, and convergence checks.
