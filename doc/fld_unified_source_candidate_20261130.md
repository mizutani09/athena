# FLD publication source integration candidate, 2026-11-30

This is the 30 November integration record. The later collapse-v2 and
48/24 km solar review freeze is
[`fld_unified_publication_source_20261202.md`](fld_unified_publication_source_20261202.md).

## Identity and scope

This is a **review candidate**, not the source of the already completed
collapse, solar, or HD/MHD/FLD scaling runs. Branch
`codex/wor114-paper-integration-clean-20261130` starts from the tested collapse review
branch at `a0464082941c2b21029fcdb742487a6696b06a7c`. The integration
commits are small and traceable:

| Unit | Commit | Source files | Integration decision |
| --- | --- | --- | --- |
| General-EOS MHD magnetic-energy accounting (WOR-112) | `3740c651b` from `33a3cb420` | `fld/fld.cpp` | Include; periodic MHD energy and B=0 collapse screens passed |
| Paired Planck/Rosseland table lookup | `d41482083` from `bde7b92cc` | `fld/opacity_table.hpp`, `fld/read_opacity_table.cpp`, collapse pgen and opacity-test pgen | Include; exact scalar-equivalence and XD B32 collapse A/B passed |
| Periodic general-EOS MHD regression support | `61ce19a07` from `e4a6206fc` | `pgen/nrfld_performance.cpp` | Include as test support; not used by either paper application |
| Solar upper-face Rosseland opacity, default off (WOR-174) | `66744896d` from `2670facd1` | `pgen/simple_convection_lhllc_fld.cpp`, `pgen/solar_top_face_opacity.hpp` | Include as a separately selectable solar application option; publication use requires the exact solar input and final data choice from WOR-190 |
| Intel table-hydro compilation compatibility | `93a3daa88` from `777a77a1b` | `eos/general/general_hydro.cpp` | Include; the EOS-table temperature-floor exception cannot appear in an OpenMP SIMD region. Other EOS variants retain the directive. |
| Solar fixed lower-face radiative flux, default off | `f204dddd5` ported from the dirty XD WOR-91 tallbox source | `fld/fld.cpp`, `fld/fld.hpp`, `nr_multigrid/NRFLD.cpp`, solar pgen | Include; the historical 96 km input enables it. This is a physical boundary contribution in the implicit residual and Jacobian, not merely a pgen setting. |
| Solar reflective heated lower boundary | `3c30d4eda` | Solar pgen | Restore the historical 96 km lower hydro boundary selected by `bottom_bc_mode=reflective_heated`. |
| Solar lower-layer volume heating | `b881e3f0f` | Solar pgen | Restore the selected `bottom_heating_cgs=6.3e10` source in the bottom 10% of the box. |
| Solar face-flux gravity work | `11172045e` | Solar pgen | Restore the selected `gravity_work_face_flux=true` conservative gravity work path; keep the candidate default false for other inputs. |

The 30 November `src/` tree was `ac742c9b6f63e20bd2970f001a0c5e0fa1a3fd6d`.
The pre-solar-PGen-reconciliation tree was
`fd6d725904a98398c44295ec9eae944fac9374b8`; tests labelled with that
hash below and in the raw reports must not be attributed to the current tree.
The preceding combined tree `0b767cd6dd94737badb18ac0af2f27ff40066133`
did not include the fixed lower-face flux. The XD 351878 and local AMR
results below belong to that preceding tree, not the current one.
The pre-solar integration tree with its test-only pgen was
`51029fd0844e31b138b5c2219e3b6ac7daa324c6`; the solar step changes only
its pgen and header, followed by the table-hydro SIMD compile fix. The solar option
defaults to `false`. The 96 km solar runner under
`athena-wor91/results/wor91_paper_96km_20261130/inputs/runner.sbatch`
explicitly sets it to `true`, so the option must be recorded in any solar
reproduction recipe. The initial upper-face option did not alter the FLD
operator. The later fixed lower-face option adds a boundary term to the
implicit operator only when enabled; it does not change Newton/FGMRES/MG
policy, collapse pgen, or table-free sample tolerance.

The attempted gradient-magnitude fast path is **excluded** after an XD paired
3D slowdown of 7.08%; its commit `7ccff4401`, reversal `9e6d5d262`, and
raw data remain in the history and
`tst/nrfld_validation/wor114_source_unification_gate_20261130.md`.
Closure quotient, MG predictor/smoother, MPI batching, prototype flags,
and sample-only relaxed inner tolerance remain outside this candidate.

## Evidence attached to this exact integration chain

| Gate | Source actually run | Result and limit |
| --- | --- | --- |
| Paired opacity interpolation, seven table-edge cases | `bde7b92cc` chain | Scalar/pair exact; synthetic tables only |
| 64-rank B32 table-collapse opacity A/B, XD 351707/351708 | WOR-187 measured collapse source with pgen call switched | All final primitive/FLD fields and history exactly equal; measures lookup equivalence, not this candidate's speed |
| B=0 first-core initial and same-seed restart, XD 351715/351716/351719/351721 | Pre-solar integration production source `fd86c4bc...` versus pinned collapse review source | 120-block main fields agreed at small field-scale differences, both Newton solves accepted; not a long evolution |
| Periodic general/ideal MHD+FLD, 2 ranks, 16³, 2 steps | Integration chain after `e4a6206fc` | B=0 and B=(0.1,0.1,0.1): mass/total-energy sums unchanged; maximum reported nonlinear true residual about `1e-12`; not table-MHD or AMR |
| Solar top-face unit and local 2-rank, 2-step 3D smoke | This branch after `d654f8d70` | Pure reconstruction test passed; omitted and explicit false final full fields identical, true changes fields, all two Newton steps converged; not a mature solar-run replay |
| Combined Intel/XD table-EOS build and 3D smoke, job 351878 | `src/` tree `0b767cd6dd94737badb18ac0af2f27ff40066133` | Solar and MHD collapse binaries built; 2-rank solar default/false/true each completed 2 cycles with two converged Newton steps. Full `prim_full` and `uov_full` outputs are exactly equal for default versus false; true changes 6 and 5 fields, respectively. One-cycle first-core B=0 rho, press, Er and mass/total energy match the pre-solar candidate exactly. This is a short integration screen, not a mature run or performance benchmark. |
| Local AMR/regrid/restart/rank-change regression | Pre-fixed-flux `src/` tree `0b767cd6dd94737badb18ac0af2f27ff40066133`, GNU GCC 15.2/Open MPI 4.1.6, double HDF5 | The existing `fgmres_amr_restart_validation.py` passed: six cycles, mesh topology 18→4 blocks, direct and checkpointed 1-rank runs and direct/restarted 2-rank runs. Final radiation field matched exactly (`relative_L1=relative_max=0`); all Newton and FGMRES solves passed, maximum recomputed relative linear residual `8.0611e-9`. This is a synthetic AMR problem, not a table-EOS application replay. |
| Solar fixed lower-face flux local A/B | `fd6d725904a98398c44295ec9eae944fac9374b8`, GNU/MPI table-EOS solar, two ranks, 32×32×16, two steps | Omitted and explicit false full primitive fields exactly equal; enabled changes rho, press, three velocities, and Er. All Newton calls converged; maximum recorded FGMRES true relative residual `9.251e-9` against `1e-8`. The original upper-face option smoke still passed with this added path. Not a 96 km mature run. |
| AMR/regrid/restart/rank-change regression after fixed-flux port | `src/` tree `fd6d725904a98398c44295ec9eae944fac9374b8`, GNU/MPI double HDF5 | Repeated the same six-cycle test after `f204dddd5`: topology 18→4 blocks, direct/restarted and 1→2-rank final Er exactly equal, all nonlinear and linear solves converged, maximum true relative linear residual `8.0611e-9`. Later source changes only touch the solar pgen. |
| Table-EOS first-core B=0 one-cycle after fixed-flux port | `src/` tree `fd6d725904a98398c44295ec9eae944fac9374b8`, GNU/MPI | With the specified EOS environment loaded, two Newton solves completed; recomputed true relative linear residuals were `1.77e-8` and `5.73e-8`, both within the configured `1e-7` bounded-inexact cap. This is a local short screen; later commits only modify the solar pgen. |
| Same-restart 96 km solar two-cycle replay, XD 351928 | Current `src/` tree `ac742c9b6f63e20bd2970f001a0c5e0fa1a3fd6d`, Intel/MPI table EOS, 32 ranks, 320 blocks | Old and candidate binaries both completed cycles 370591–370592 from the same restart. After two steps, max difference relative to old field scale was rho `3.12e-8`, press `5.79e-8`, Er `1.85e-6`, Tgas `4.05e-5`; old HDF is float32 and new HDF float64. Both sides passed all FGMRES true residual targets, worst old `9.18e-9`, candidate `9.69e-9`; no inexact accepts. This is short-term numerical agreement, not long-run figure reproduction or a performance result. |

The exact comparison numbers and raw reports for the first four rows are in
`tst/nrfld_validation/wor114_source_unification_gate_20261130.md` and its
`wor114_results_20261130/` directory. The new solar smoke uses
`verify_wor114_solar_option.py` and
`wor114_results_20261130/solar_option_local.json`. Its input comes from the
WOR-174 96 km smoke input and is reduced to 32×32×16 cells with 8³
MeshBlocks; the script records the generated input hash. The EOS and opacity
table SHA-256 values are respectively
`981b6dad13d1ceb55352088dd15797bfa73d6a12408e3503c5c538a395c938fe`
and `cc5912dd3896c39c1ea3fde0d315dc16c136303a8c363ab58fa56b705b909aaf`.
The former mature WOR-174 same-restart XD A/B is job 343705 on its original
source, not on this combined branch.
The fixed lower-face A/B was repeated at both `rad_flux_cgs=6.3e10` and the
historical input value `3.54354335e5`. Both have default/false identity and
enabled field changes. Raw reports are
`wor114_results_20261130/fixed_bottom_flux_local.json`,
`fixed_bottom_flux_solar_value_local.json`, and
`solar_option_after_fixed_flux.json`. The local solar binary SHA-256 is
`35f7c69bc28fc276b728834a8c9e911729f87c70990a0d60483f985c77eab1b2`.
The new AMR result is under
`wor114_results_20261130/fixed_flux_amr_restart_local/`.

Job 351878's run completed both applications. Its batch exit was 1 because
the comparison harness expected two FLD snapshots in a one-cycle collapse
run; this input writes only the initial FLD snapshot. The corrected comparator
was rerun against the preserved outputs without rerunning either simulation
and passed. Its report, asset and binary hashes, and build configurations
are under `tst/nrfld_validation/wor114_results_20261130/combined_gate_351878/`.
The two earlier attempts failed before comparison: 351876 exposed the Intel
table-hydro SIMD compilation error fixed by `93a3daa88`; 351877 used an
unsupported command-line override for a missing solar input key, fixed by
placing the key in the per-run input. Neither is numerical evidence.
The corrected comparator also checks each logged FGMRES true relative
residual against its configured acceptance limit: all 6 linear solves per
solar mode were below the `1e-8` target (worst `9.25e-9`, no inexact
accepts); both collapse linear solves used the configured bounded-inexact
`1e-7` cap (worst `4.66e-8`). No precision-floor or roundoff acceptance
occurred. The collapse nonlinear solve reported `converged`; this one-cycle
screen does not replace a long-evolution conservation or accuracy test.
GNU local builds also passed for solar table EOS, MHD first-core table EOS,
and FLD-off HD and MHD `linear_wave`; the latter two completed one step on
2 MPI ranks with 16³ cells and 8³ MeshBlocks. This confirms configuration
compatibility only, not scientific results for HD/MHD.
The AMR regression command was `python3 configure.py
--prob=nrfld_diff_amr_interface -nrmgfld -hdf5 -h5double -mpi
--cflag=-O3`, `make -j8`, then `python3
tst/nrfld_validation/fgmres_amr_restart_validation.py --reuse-build .
--output-root /tmp --run-name wor114_clean_amr_20261130 --max-cores 4`.
Its binary SHA-256 was
`c67f20940764276939dbeee28e474ea939ab3173b5e00586a6a6b37b3f1e976f`;
the input SHA-256 was
`866d0e6b00691a6c112a3994e9b358615d7b42cba4f6a0d200110b477e6027ac`.
The compact manifest and summary are in
`tst/nrfld_validation/wor114_results_20261130/clean_amr_restart_local/`.

## Solver freeze boundary before the final convection data

The selected 96 km runner enables `reconstruct_top_face_opacity=true`, and
its base input enables `exact_bottom_radiative_flux=true`,
`bottom_bc_mode=reflective_heated`, `bottom_heating_cgs=6.3e10`, and
`gravity_work_face_flux=true`. The fixed flux needs
the fixed-face term in `NRFLD.cpp`, `fld.cpp`, and `fld.hpp`; the source before
`f204dddd5` was therefore incomplete outside the pgen. The selected solar
pgen paths are now implemented and passed the matched short replay. The pgen
also accepts `s_in_from_profile` and `rad_top_alpha`. The runner sets
`nrfld/nr_threshold=5e-6`; an exact-source replay must preserve and report
that solver tolerance.

The historical 96 km runner points to XD binary SHA-256
`3e1769a43310ecb80f4d5fa471e1e3f31d394773853b87263a35a81d6c77a4fe`.
Its worktree `/home/mizutaniks/simulation/athena-wor91-tallbox-20261121`
is dirty against commit `1924314e6` in three common source files
(`fld.cpp`, `fld.hpp`, `NRFLD.cpp`) and the solar pgen. The three common-file
changes implement the optional fixed-face flux and were ported in
`f204dddd5`. The original full source is older and is not byte-identical
to this candidate. The worktree source files predate the archived binary,
but no complete build-time source snapshot was recorded, so timestamps
alone cannot prove exact binary-source equivalence.

WOR-190 still chooses the final run, restart, and time window. The current
tree built on XD and matched a two-cycle replay of the provisional 96 km run;
the candidate is therefore a viable unified source for short-term evolution.
No further common-solver change is identified from the historical worktree's
dirty diff. A final selected-run/time-window comparison and scientific
figure audit remain before the historical convection computation can be
called reproduced. Any new solver edit should be separately reviewed and tested.
The previously plotted solar run keeps its separate binary provenance
unless regenerated from this tree.

## Publication provenance that must remain distinct

The selected first-core trajectory and figures used commit
`ff60f8f07842acb00e7753932bcfe30867e3a66e`, `src/` tree
`c4ab200383c7317a2feccc50aa9578d5cf71478d`, and fixed input SHA-256
`aad81db83087d27351db59ef70b9b14a68e8a2dc3e6fc164a4cb73e8d413e7e6`.
The EOS and opacity table hashes are in `SOURCE_VERSION.md`. Existing solar
96 km results belong to the separately recorded WOR-91 source/binary and
input overrides. The WOR-187 table-free HD/MHD/FLD figure uses three other
exact replay source snapshots and binaries; its 20-node efficiency and cost
numbers cannot be relabelled as measurements of this tree.

## Remaining gates before a release tag or paper-source claim

1. Recheck the solar option on the chosen WOR-190 restart/time window. The
   combined source now has XD build and a two-cycle same-restart comparison
   with binary, input, and table hashes; a mature time-window comparison is
   still needed if the final solar figures are to be attributed to this source.
2. Decide the final solar run and Figure set in WOR-190; record the actual
   option value and source identity. Keep the B=0 first-core source/figure
   provenance distinct if those results are not regenerated.
3. Align WOR-191 Method claims and WOR-192 application settings with these
   exact configurations. The publication source may provide both application
   builds, while the plotted runs still cite their own original binaries.
4. If the paper calls this one source the origin of the sample performance
   figure, rerun that figure or a strict matched check from this source;
   otherwise retain the WOR-187 figure's separate source provenance.
5. Author review of the branch and scope precedes any official tag, merge,
   or release assertion. Future upstream patch packaging remains WOR-117.

No fork master, pinned collapse branch, or completed application data was
changed to produce this candidate.
