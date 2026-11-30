# FLD publication source integration candidate, 2026-11-30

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

The current `src/` tree is `0b767cd6dd94737badb18ac0af2f27ff40066133`.
The pre-solar integration tree with its test-only pgen was
`51029fd0844e31b138b5c2219e3b6ac7daa324c6`; the solar step changes only
its pgen and header, followed by the table-hydro SIMD compile fix. The solar option
defaults to `false`. The 96 km solar runner under
`athena-wor91/results/wor91_paper_96km_20261130/inputs/runner.sbatch`
explicitly sets it to `true`, so the option must be recorded in any solar
reproduction recipe. The current branch does not alter the FLD operator,
Newton/FGMRES/MG policy, collapse pgen, or table-free sample tolerance through
the solar step.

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
| Local AMR/regrid/restart/rank-change regression | This exact `src/` tree, GNU GCC 15.2/Open MPI 4.1.6, double HDF5 | The existing `fgmres_amr_restart_validation.py` passed: six cycles, mesh topology 18→4 blocks, direct and checkpointed 1-rank runs and direct/restarted 2-rank runs. Final radiation field matched exactly (`relative_L1=relative_max=0`); all Newton and FGMRES solves passed, maximum recomputed relative linear residual `8.0611e-9`. This is a synthetic AMR problem, not a table-EOS application replay. |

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

The combined solver source can be reviewed and frozen now. The selected
solar 96 km runner explicitly enables `reconstruct_top_face_opacity=true`;
the combined pgen accepts that option and the short solar smoke passed.
Source review also confirms that this pgen accepts the runner's
`bottom_bc_mode`, `bottom_heating_cgs`, `s_in_from_profile`, and
`rad_top_alpha` settings. The runner sets `nrfld/nr_threshold=5e-6`,
so a final exact-source replay must preserve and report that solver
tolerance. The historical 96 km runner points to a separate XD binary;
its binary hash is archived with the draft figure kit, but no equivalence
between that binary's complete source and this candidate is assumed.
WOR-190 still chooses the final run, restart, and time window. That choice
may change the application input or pgen recipe, but currently identifies
no required change to the common Newton/FGMRES/MG/FLD solver. Any new
solver edit should be a separately reviewed change with a regression, not
an implicit part of final solar figure selection. The previous plotted
solar run used a separately recorded binary, so a final figure must keep
that provenance or be rerun from this tree before claiming exact-source
reproduction.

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
   combined source now has XD build and short-run evidence with binary,
   input, and table hashes; a mature same-restart comparison is still needed
   if the final solar figures are to be attributed to this source.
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
