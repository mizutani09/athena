# WOR-224 pause checkpoint — 2026-12-10 23:24 JST

The user requested a pause while computations run. Do not treat the pending
pilot as a production result or submit 512³ production until its receipts
have been inspected.

## Source and branch

- Integration candidate branch: `codex/wor224-wenomz-integration-audit-20261210`.
- Executed source: `ab8b4fb244f2aa253872b7ded6ec707f6ab9d46e`;
  `src/` tree: `496ec9e92483946e26b319bac72d81449b4a1792`.
- Fixed publication baseline: `54494e9ee31c8abf87e2a7b9429748516383dd5d`;
  `src/` tree: `62db17d416cd7f2e733b134d95f939a7c33746cf`.
- Candidate source/default/TeX have not been edited in this audit worktree.

## In-flight calculations

1. Local 128×8×8 RK2 pulse matrix: PID `46594`, unified command session
   `23879`, 16 cases through one candidate binary, SHA-256
   `57d98208862be901df423def04924e0a8477d391d236d3c5e42e3ffe88b541d5`.
   Raw root:
   `/home/kosuke/simulation/wor224_integration_runs_20261210/pulse_matrix_full`.
   At pause, 9/16 cases had a valid completion manifest: four static cases,
   all four v1 moving cases, and v4 moving PLM. The original launcher stopped
   after the turn ended. The seven unfinished cases were restarted with a
   detached launcher, PID **62316**, log
   `/home/kosuke/simulation/wor224_integration_runs_20261210/pulse_matrix_resume_launcher.log`.
   Interrupted partial directories were archived in `pulse_matrix_interrupted_20261210`.
   Verify all 16 `complete.txt` files before analyzing.
2. XD 512³ four-case pilot: Slurm job **361983**, currently pending.
   Remote root:
   `/work/mizutaniks/wor224_wenomz_release_20261210/`.
   It runs four steps each for static/moving × PLM/WENO-MZ, serially within
   one 10-node/1024-rank allocation. The original 20-node job **361868**
   was canceled before starting after comparing the queue estimates.
   The 10-node script is `xd_512_pilot_10n.sbatch`. Optimized binary SHA-256:
   `fef2d02bcd17d0e59e9ff11ca7bea0c3128b22901e39a759b8644234cdbc98c9`.
   The 512³ full cases have **not** been submitted.

The persistent XD SSH master is `/tmp/wor224_xd.sock`; reuse it with
`ssh -o ControlPath=/tmp/wor224_xd.sock -o ControlMaster=no
mizutaniks@xd02.cfca.nao.ac.jp ...`.

## Resume order

1. Check job `361983` with `sacct -j 361983 --format=JobID,State,ExitCode`
   and inspect its four case logs, rank receipts, memory, and completion marker.
   Use the measured memory and wall time to choose the smallest practical
   allocation. If it passed, submit four 512³ cases using the staged
   `xd_512_production_stage.sbatch CASE 0` for
   `pulse_static_plm`, `pulse_moving_plm`, `pulse_static_wenomz`, and
   `pulse_moving_wenomz`. The old 20-node estimate was about 640 node-hours;
   the pilot refines both node count and cost. The stage script resumes
   each case from its own restart and marks completion only at physical tlim.
2. When local matrix PID `62316` exits, verify all 16 manifests and HDFs.
   Run `analyze_pulse_matrix.py` to obtain CSV, PDF/PNG, profiles, and output
   hashes. Confirm common physical time, positivity, solver convergence,
   source/binary identity, and mass/energy drifts.
3. Run the prepared short controls: fixed-source versus candidate PLM/PPM;
   WENO-Z prior overlay versus candidate with variable limiter; WENO-MZ
   RK3 pulse; SMR boundary PLM/WENO-MZ; AMR regrid final-field; MHD+FLD RK2;
   and 3D Sod/Brio–Wu WENO-MZ outflow tests. Inputs are saved in this
   directory; compiled diagnostic binaries are in the local raw root.
4. After all four 512³ production runs finish, run `xd_512_analysis.sbatch`,
   download its small CSV/JSON, regenerate the PDF/PNG, update `AUDIT.md`,
   commit/push the result material, and update Linear WOR-224. Do not merge
   the candidate into the fixed publication branch or edit paper TeX/Figures.

The key preliminary result is the complete v1 128-grid quartet: pulse-contrast
gas-temperature relative L1 of `1.352826e-3` (PLM), `2.501503e-4` (PPM 3f),
`3.053890e-4` (WENO-Z), and `9.517267e-5` (WENO-MZ). The old WENO-Z overlay
and candidate static/v1-moving fixed-closure fields match bitwise; the old
overlay already had the corrected scalar-loop bounds. `AUDIT.md` contains
the full source audit and interim regressions.
