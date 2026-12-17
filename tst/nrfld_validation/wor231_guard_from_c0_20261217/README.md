# WOR-231 guarded collapse from the initial state

This isolated application run uses the WOR-231 conservative MHD remap source
with the WOR-216 guarded interface candidate and the two PR #21 follow-up
changes. It does not change the production or publication branches.

The frozen XD binary has SHA256
`debfd188cf95e8bb067e245daec5c3b425a26827adb9c488ce38347fb206ab97`.
Its Git base is `f173246c045a6bab40d7fb602157be3df23f40e0`; hashes of the 11
modified source files are in `source_manifest.sha256`. The new input differs
from the original c0 input only in `nrfld/post_mg_smooth=0`, required because
the guarded coarse/fine Schur action is incompatible with the legacy
seven-point post smoother. Its SHA256 is
`d89f200a5fd39536223a4711f7a7ed06617374ad4d88108fc178fbb2df88f27f`.

The pilot jobs passed checks of the actual restart cycle, solver status,
opacity diagnostics, and physical history:

| Slurm job | Cycles | MPI layout | Result |
| --- | --- | --- | --- |
| 366851 | 0–30 | 16 ranks, 1 node | Accepted, 120 MeshBlocks |
| 366852 | 30–130 | 64 ranks, 2 nodes | Accepted, 904 MeshBlocks |
| 366853 | 130 onward | 320 ranks, 5 nodes | Submitted after 366852 |
| 366854 | continuation | 320 ranks, 5 nodes | Submitted after 366853 |

The main job retains the original WOR-231 adaptive level and output protocol.
It verifies cycle progress and physical/solver diagnostics after each segment,
stops on a failure marker or second-core candidate, and distinguishes an MPI
startup error from an application failure. The 24-hour jobs can run in the
M-large-a or P-large-a queues. They do not alter the existing collapse run.

The Japanese status report is `report_ja.html`. Small raw pilot logs and
histories are at
`/mnt/d/output/simulation/wor231_guard_from_c0_20261217/`; large restart and
HDF data stay on XD under
`/work/mizutaniks/output/fld/collapse/wor124_gravity_rerun_prep_20261210/guard_from_c0_20261217/`.
