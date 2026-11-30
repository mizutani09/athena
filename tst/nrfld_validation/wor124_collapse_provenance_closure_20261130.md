# WOR-124 collapse launch and EOS provenance closure (2026-11-30)

## Finding

The paper-review concern is valid for the previously curated portable kit but
is now resolved from the original XD records.  The file
`athinput.protostellar_firstcore_tabular_v1` is not the complete executed
rotation+magnetic setup: its enable switches are false.  The actual c0 run was
XD job `340773`, which read the pilot input and overrode those values on the
Athena++ command line.  The original job provenance and run log still exist on
XD and provide the input, binary, table hashes, effective switches, and
initialization values.

The compact immutable receipt is
[`job340773_c0_launch_receipt.txt`](wor124_rotmhd_20261116/job340773_c0_launch_receipt.txt).
The exact base input and runner are
[`input_table_mhd_pilot.in`](wor124_rotmhd_20261116/input_table_mhd_pilot.in)
and [`xd_mtest_fourway.sbatch`](wor124_rotmhd_20261116/xd_mtest_fourway.sbatch).

## Actual c0 launch

| Item | Executed value / identity |
| --- | --- |
| XD job | `340773`, case `combined`, COMPLETED c0 to c30 |
| source commit/tree | `7dccd1afed951217168d54155f92dcca93d51bb0` / `cff00992b14e5907d52dc22d8197b7fe98a0625f` |
| binary SHA-256 | `f4ba920bb57839a0849b922393062847e708627226a3915f5b2b6cc6a877c588` |
| input SHA-256 | `d48bcd1126ae1f92908e8b8f71b7689c8b467b2acdbb46ad25a3441c8a4998b4` |
| rotation | `problem/enable_rotation=true`, `Omega=1.48e-13 s^-1`, about the Cartesian z axis |
| magnetic field | `problem/enable_magnetic_field=true`, `enable_tabular_mhd_pilot=true`, uniform `Bz=B0=3.225e-5 G` |
| time / mesh at launch | CFL 0.3, RK2, xorder 2, root 32 cubed, 8 cubed cells/MeshBlock, `numlevel=2` |
| linear solver at launch | FGMRES threshold `2e-8`, restart 160, max 600, MG3 |
| boundaries | periodic hydro/FLD on all faces; isolated multipole gravity, order 2, automatic origin |

The executed binary printed a maximum initial rotation speed of
`6350.330495 cm s^-1`, `B0=3.225e-5 G`, and
`Erot/|Egrav|=0.00497298798`.  These are independent confirmation that the
false switch values in the base file were not the effective settings.

The initialized core density was `5.251585416e-18 g cm^-3`; the pgen reports
`1.010346828 Msun` on the Cartesian grid for a nominal `1 Msun`, 3000 au,
14 K core.  The approximately 1.03% grid-integrated excess must not be silently
replaced by the nominal mass when reporting the discretized initial state.

## Exact tables

| Table | SHA-256 | Scope |
| --- | --- | --- |
| `protostellar_tomida2015_material.tab` | `742a3456923d4c7056c3705accbcc793af3e0c79408a2f597a0cd9271b13ba43` | material-only Tomida H/He EOS; no photon term |
| `protostellar_semenov2003_nrm_c_a.h5` | `6c42445452bca6aeca1253f31ab049b2ff107dea3601f946b4c61c93db022f94` | Semenov normal-silicate composite aggregate mean-extinction table |

The EOS sidecar identifies LTE chemical equilibrium, an ideal seven-species
H/He mixture, fixed H2 ortho:para 3:1, `X=0.70`, `Y=0.28`, metals omitted,
Tomida-2015 H2 vibration, and no photon pressure/energy/entropy.  Its grid is
`log10 rho[g cm^-3] = -21...-4` (96 points) and
`log10 T[K] = 0.7...5` (256 points).  The sidecar SHA-256 is
`a0b2e8e2f722b6807c7f012b23753c1ce59eefd4c262b848111e27a4bd735726`.

The opacity table covers 5--9900 K and `1e-21...1e-7 g cm^-3`.  Its Planck
quantity is mean extinction rather than an independently supplied
absorption-only mean; using it for matter-radiation exchange is a documented
pilot approximation.  The opacity sidecar SHA-256 is
`2aae1396c89dcbd649fb2c5b5db5537aed4acd8b5e37c5d2cfc93cc626b096a9`.

Both table hashes occur in the c0 job provenance and again in the c40--50 and
c1780 v2 gate provenance.  They are therefore not hashes inferred from only a
same-named local file.

## Restart and source lineage

The paper endpoint is not a single clean-source c0-to-c2400 run.  The exact
lineage must be stated as follows.

| Cycles | Job | Source/binary evidence | Important override |
| --- | --- | --- | --- |
| 0--30 | `340773` | commit/tree and binary SHA above | rotation+B enabled, `B0=3.225e-5`, FGMRES 160/600 MG3, `numlevel=2` |
| 30--40 | `340788` | same binary `f4ba920b...`; restart SHA `cf9f8bd1...` | `numlevel=11` |
| 40--50 | `340793` | same binary and table hashes; restart SHA `ba30c730...` | `numlevel=11` |
| 50--1780 (parent run continued to 2250) | `341015` | base commit `7dccd1af...`, patched `general_mhd.cpp` SHA `fc526cb4...`, binary `2a8b93e1...` | FGMRES 160/600 MG3, inexact cap `1e-6`, `numlevel=11` |
| 1780--1790 | `344377` | frozen `protostellar-firstcore-v2` commit `577f273b...`, binary `7eba175e...`, parent restart SHA `b99b44e8...` | `numlevel=12`, FGMRES 40/300 MG2, inexact cap `1e-7` |
| 1790--2400 | `344378` | same frozen v2 binary; gate restart SHA `d9432479...` | same final policy |

Consequently, the frozen v2 tag is the source for the final AMR+1 continuation
and its endpoint, not a claim that every cycle since c0 used that clean tag.
The c50--1780 parent segment is pinned by a binary SHA and critical modified
source-file SHA but was based on an experimental source tree.  This distinction
belongs in the paper's data/code-availability record.

## Values suitable for the paper setup table

The journal table may now state the following as executed, not inferred:

- nominal core `1 Msun`, radius 3000 au, initial gas/radiation temperature
  14 K, uniform core density `5.251585416e-18 g cm^-3`;
- solid-body rotation about the Cartesian z axis with `Omega=1.48e-13 s^-1` and
  `Erot/|Egrav|=0.00497298798`;
- uniform initial field `B=B0 z-hat`, `B0=3.225e-5 G`, ideal MHD;
- exact EOS and opacity identities and hashes above;
- periodic gas/FLD boundaries and isolated multipole gravity;
- staged AMR/solver policy rather than attributing the final `numlevel=12` and
  FGMRES 40/300 MG2 values to the c0 launch.

Do not cite the old base input's false enable flags or nominal `B0=1.29e-4 G`
as executed.  Do not describe the full lineage as starting from the clean v2
tag.  The source receipts now close the provenance gap without another
collapse run.
