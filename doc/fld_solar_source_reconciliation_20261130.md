# Solar 96 km source reconciliation (WOR-114, 2026-11-30)

## Result

The unified review candidate has source HEAD `11172045eead848c64127f1752a88d4c673594f0`
and `src/` tree `ac742c9b6f63e20bd2970f001a0c5e0fa1a3fd6d` before this
documentation commit. XD job 351928 built it with Intel oneAPI and ran 32 MPI
ranks for two cycles from the same cycle-370590, time-113215 restart as the
historical WOR-91 binary. Both runs completed and all reported FGMRES true
relative residuals met their targets (`9.18e-9` historical maximum,
`9.69e-9` candidate maximum; zero bounded-inexact accepts). Candidate
Newton calls were 3 versus 2 historical calls, both converged. The first
and second steps had the same cycle numbers and essentially the same stdout
physical times; old HDF stores float32 time and fields, candidate HDF float64.

For the second step, the maximum absolute difference divided by the maximum
absolute value of each *historical field* was:

| Field | Difference / historical field scale |
| --- | ---: |
| rho | `3.12e-8` |
| pressure | `5.79e-8` |
| E_rad | `1.85e-6` |
| T_gas | `4.05e-5` |

The comparator matches blocks by refinement level and logical location,
compares the intersection of variables, rejects nonfinite values, and checks
linear true residuals against their printed limits. Historical `prim_full`
omits `Er` and uses float32; candidate `prim_full` adds `Er` and uses float64.
These numbers establish short-term agreement, not exact bitwise identity,
long-run thermal-balance equivalence, or a speedup. The historical binary's
complete build-time source snapshot is unavailable, so its precise source
commit cannot be independently proved from the currently dirty worktree.

## Differential diagnosis

Every row started from the same historical restart. Values below are maximum
absolute differences divided by the historical field's maximum magnitude.
The final comparison is after two cycles except where labelled one cycle.

| Candidate state | XD job | rho | E_rad | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Fixed lower radiative flux alone, `src/` `fd6d725...` | 351892 | `2.69e-2` | `1.64e-2` | Selected pgen behavior was still missing. |
| Same source, fixed flux disabled on both sides (one cycle) | 351896 | `1.52e-2` | `9.29e-3` | Fixed-flux port did not cause the large difference. |
| Unified solver with historical solar pgen (one cycle) | 351900 | `3.12e-8` | `2.40e-6` | Difference localized primarily to pgen. Diagnostic hybrid, not a proposed release source. |
| Historical reflective lower boundary restored, `src/` `8c55f13...` | 351902 | `2.13e-4` | `3.27e-3` | Major reduction; another selected path remained. |
| Lower-layer heating restored, `src/` `1513bd28...` | 351904 | `2.13e-4` | `3.29e-3` | Heating was small over these two cycles. |
| Selected conservative face-flux gravity work restored, `src/` `ac742c9...` | 351928 | `3.12e-8` | `1.85e-6` | Short replay agrees to near historical output precision. |

The source additions are separate commits: `f204dddd5` for fixed lower
radiative flux in FLD/NRFLD, `3c30d4eda` for the reflective lower hydro
boundary, `b881e3f0f` for volume heating in the lower 10%, and `11172045e`
for face-mass-flux gravity work. The historical input explicitly selects all
four paths, including `exact_bottom_radiative_flux=true`,
`bottom_bc_mode=reflective_heated`, `bottom_heating_cgs=6.3e10`, and
`gravity_work_face_flux=true`; the runner selects upper-face opacity
reconstruction and `nrfld/nr_threshold=5e-6`. Optional candidate defaults
remain off where applicable. The older source also differs in diagnostics
and inactive initialization/refinement paths. It is not textually identical.

## Assets and provenance

The seed restart SHA-256 is
`3dd30827ddd6a5dc9301de4648b4ae23ee180004e44bf692c329389fdc839038`;
base input `f72fb435444011d19897a7fa10409a21429b1dce023dfe5a0a489bc7e2b89a7b`;
solar EOS table `f739c49977386de284acf8ffefc86cbc9df067fc37a33ed449ebf1561231f044`;
opacity table `cc5912dd3896c39c1ea3fde0d315dc16c136303a8c363ab58fa56b705b909aaf`;
historical binary `3e1769a43310ecb80f4d5fa471e1e3f31d394773853b87263a35a81d6c77a4fe`.
The candidate binary hash, exact command overrides, stdout, comparison JSON,
and source tree are in
`tst/nrfld_validation/wor114_results_20261130/solar_gravity_351928/` and
`tst/nrfld_validation/run_wor114_solar_gravity_xd_20261130.sbatch`.
Compact evidence for earlier isolation runs is in adjacent `solar_*` folders.
Large HDF/restart outputs remain on XD under `/work/mizutaniks/wor114/`.

WOR-190 must select the final convection run and figure window. Only then
can the selected run be compared over a scientifically relevant time window
and its heat balance/figures linked to a unified source. Existing figures
retain the historical binary provenance. The collapse and WOR-187 performance
figures likewise retain their own pinned source identities.
