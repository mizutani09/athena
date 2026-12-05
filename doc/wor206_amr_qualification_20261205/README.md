# WOR-206: thermal-wave AMR qualification (2026-12-05)

## Decision

The coupled, fixed-limiter 3-D thermal-wave test can use the conservative
common-face AMR operator with **tangential reconstruction disabled by default
for this problem**. The paper configuration and an independent static mesh
with an active coarse/fine flux both complete with roundoff-level mass and
total-energy conservation. The production branch is unchanged; the narrow
source changes and evidence are in this branch for integration.

This conclusion applies to the settings below. It is not a qualification of
every FLD AMR configuration or a claim that the similarity profile is an exact
solution of the finite-exchange numerical model.

## Source and settings

- Base publication snapshot: `a1f1e1c7dd16e3fa21099e3a3789e8f461e385ac`;
  base `src/` tree: `746a47b858197419a21ad9662da3c6f3a92b5487`.
- Candidate commit: `e5435c28a3fa566ef6f463c0be471a7ca7e30f6a`; candidate `src/` tree: `2bd2d5c6e4e85742e5a1b50abb4d4f6e6a7dde9e`.
  MPI/HDF5 executable SHA-256: `e3b5a73ad10da323d295a2a202e59cb8602c21fc41ad2504294430c9c89976d6`.
- Build: `python3 configure.py --prob=nrfld_thermal_wave
  --eos=general/thermal_wave -nrmgfld -hdf5 -mpi`, then `make -j12`.
  All full controls used four local MPI ranks and RK2.
- The PGen uses synchronized hydro primitive variables for **ghost-cell
  opacity**, while active cells use the FLD gas energy. Optional
  `analytic_init_cell_average=true` averages gas energy as T and radiation
  energy as T⁴ over each cell with a five-point tensor Gauss rule. Both are
  enabled for the adopted calculations. No Rosseland-floor change was made:
  `sigma_r_floor=0.01 cm^-1` in all matched paper runs.
- The thermal-wave conservative default requires Cartesian cubic cells,
  six user boundaries, `hydro/active=background`, coupled gas and radiation,
  a fixed flux limiter, and the existing common-face guard conditions in
  `src/fld/fld.cpp`. Other problem generators retain their current defaults.

| Control | Domain and mesh | AMR geometry | Time and physical differences |
| --- | --- | --- | --- |
| paper uniform | [-200,200]³ cm, 64³ | none | init 10^-6 s; elapsed 10^-7 s; dt 10^-9 s |
| paper AMR | [-200,200]³ cm, root 32³, fine 64³ | adaptive, gradient factor 0.4 | same physics/time as paper uniform |
| active-interface uniform | [-100,100]³ cm, 64³ | none | same physical coefficients/time, finest dx 3.125 cm |
| active-interface AMR | [-100,100]³ cm, root 32³, fine 64³ | static cube [-50,50]³ cm | same as active-interface uniform; interface intersects the thermal gradient |

The paper pair shares 6.25 cm finest spacing. The active-interface pair
shares 3.125 cm finest spacing. All have eight cells per block. Effective
inputs are in [inputs](inputs); compressed initial/final HDF and histories are
in [raw](raw), with logs in [logs](logs).

## Numerical results

The numerical front is the 10 K crossing of the volume-weighted radial-shell
mean at elapsed time 10^-7 s. The PGen `all_E` is the volume integral of gas
plus radiation energy **after subtracting the constant 1 K ambient energy**;
it is read from `%.16e` history output. The maximum drift covers every
recorded cycle.

| Run | Front (cm) | Max |Δall_E/all_E₀| | Final Δall_E/all_E₀ | Max |Δmass/mass₀| |
| --- | ---: | ---: | ---: | ---: |
| paper uniform | 60.75429 | 5.77×10^-15 | +4.88×10^-15 | 0 |
| paper AMR, conservative | 60.75429 | 3.22×10^-15 | -2.22×10^-15 | 0 |
| active-interface uniform | 57.82520 | 1.33×10^-15 | +2.22×10^-16 | 0 |
| active-interface AMR, conservative | 58.08527 | 8.88×10^-16 | -7.77×10^-16 | 0 |

For the paper pair, the finest cells have identical Tgas and Erad, and each
coarse AMR cell equals the volume average of the eight corresponding uniform
cells to HDF output precision. Both field-wise comparison L1 values are zero.
The earlier seven-point cell-average reference gives a 10 K front of
61.22007 cm and final Tgas contrast L1 of 0.00340265 for this shared
numerical field. The reference data in
[paper_cell_average_reference.csv](paper_cell_average_reference.csv) and its
quadrature script are from the [matched diagnostic report](https://github.com/mizutani09/athena/blob/0cb3d51baec08f30ebea2e2e419005fd33998208/doc/fld_paper_verification_20261205/README.md).

The active-interface pair has Tgas contrast L1=0.00156565 and Erad contrast
L1=0.00175787 after projecting the uniform values to AMR leaf cells. Its
front difference is +0.26007 cm. At the central x=50 cm face, the initial
coarse/fine-face-mean Erad values are 3.93161×10^-4 and 2.07490×10^-3
erg cm^-3, and at the final time they are 1.62587×10^-4 and 2.00525×10^-3.
Thus this control actually places a nonzero radiation-energy gradient across
the coarse/fine face; it does not merely compare an ambient interface.
These are cell samples, not a direct output of the discrete face flux.

Plots: [paper pair](paper_uniform_paper_amr.pdf) and
[active-interface pair](uniform100_static50.pdf). Plotting CSVs are alongside
[metrics.json](metrics.json); [analyze.py](analyze.py) regenerates the metrics,
CSVs, and PDFs from the raw HDF files.

## Failure found and narrow fix

With the previous common-face default, the static cube [-50,50]³ cm stopped
on the first step because a fine ghost radiation energy was negative
(`-3.13109×10^-5` at local `(k,j,i)=(2,9,1)`). Reducing dt from 10^-9 to
10^-10 s gave the same value. The pre-change executable SHA-256 was
`bd6c9915f3ee39016cb242974951c74ac426df866071d18a6c4f867c0a4de8ea`;
the fatal log is [front_fail.log.gz](logs/front_fail.log.gz). Setting
`ATHENA_NRFLD_EXPERIMENTAL_TANGENTIAL_RECONSTRUCTION=0` allowed the same
configuration to run to 10^-7 s. The code constructs the nearest fine ghost
at a coarse/fine face as

```text
Er_ghost = [Er_fine + 2 (Er_coarse + tangential_offset)] / 3.
```

At a steep oblique front, the offset can be negative enough to make the ghost
Er negative even when both adjacent cell values are nonnegative. The NR-FLD
coefficient check then aborts. With zero offset the displayed expression is
a nonnegative convex combination. The conservative common-face exchange
still works: the active-interface run conserves total energy to 8.88×10^-16.
The source therefore disables this offset **only by default in the thermal
wave PGen**. Explicit experimental override remains possible. The same
default result exactly matches the earlier explicit-offset-off control in
both topology and all saved fields. Test C and Mach 5 defaults are unchanged.

The front-region failure was a solver ghost-state issue, not a smaller-dt
effect and not evidence for changing opacity or the analytic reference.
Refining only a central [-25,25]³ cm cube also completed with the old offset,
but had a larger 2.13 cm front difference because it left more of the wave on
coarse cells. Thus it is not a suitable accuracy control for the adopted
Figure 5 configuration.

## Regridding control

This is a separate controlled diagnostic, not a Figure 5 setting. The
[-100,100]³ cm, root-32³ adaptive mesh was run for one 10^-9 s step with
`amr_grad_factor=1000`, then restarted from its saved state with **only** the
refinement factor changed to 0.4 and continued to 10^-8 s. The source,
physical coefficients, and 10^-9 s time step were unchanged. The last seed
snapshot had 56 coarse and 64 fine MeshBlocks (120 total). The first
restarted output, after one step, had 32 coarse and 256 fine blocks (288
total); the run log reports 168 created and zero destroyed. This is actual
regridding after restart, rather than refinement during initialization.

Across the first restarted step **including** regridding, the total-energy
change relative to the last seed history value was +8.70×10^-16. Across the
combined seed and continuation histories, maximum relative total-energy
drift was 6.66×10^-16, final drift +2.22×10^-16, and mass drift zero. The
continuation completed with the strict solver settings and no negative
radiation state. [regrid_topology.csv](regrid_topology.csv) and
[regrid_topology.pdf](regrid_topology.pdf) show the block-count transition.
The restart threshold switch is deliberately external to the paper setup;
it isolates the mesh-change path without altering the physical PDE.

## Reproduction and use in the paper

Run [reproduce.sh](reproduce.sh) after building the candidate executable, for
example `reproduce.sh paper_amr /path/to/new/runs 4`. To rerun analysis from
the packaged data, run [unpack.sh](unpack.sh) with a new destination, then
invoke `analyze.py --runs /path/to/unpacked --paper-uniform
/path/to/unpacked/paper_uniform`.
The actual regrid control is reproduced by
[reproduce_regrid.sh](reproduce_regrid.sh).
The saved input and binary SHA make the adopted setup unambiguous. The paper
can state that the corrected coupled AMR result agrees with the matched
uniform result and conserves mass and total energy to roundoff. It should
present the 0.4658 cm front difference from the **cell-averaged similarity
reference** as a numerical/reference comparison, not as an AMR-specific
error. The active-interface control is supporting qualification data; its
different domain and spacing mean it is not a replacement Figure 5 curve.

Integrating this branch changes the thermal-wave PGen and its conservative
AMR default. Existing uniform thermal-wave results are unaffected unless
the new cell-average input option is selected. Existing published AMR
diagnostics that used `ATHENA_NRFLD_LEGACY_INTERFACE=1` should be superseded
by the new conservative paper-AMR files and source SHA above.
