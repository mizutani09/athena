# Message to the Codex responsible for protostellar collapse

Please review and finish the WOR-124 collapse provenance and paper handoff,
using the new WOR-220 archived-HDF audit. Read the descriptions and latest
comments of WOR-124, WOR-220, WOR-192 and WOR-189 first. Work in a dedicated
branch/worktree; preserve existing raw data. Do not change the production
FLD solver, merge into main/upstream, or edit the paper TeX as part of this
audit.

The starting evidence is athena commit `73d5bf49f`, directory
`tst/nrfld_validation/wor213_review_20261209/`, especially
`WOR220_application_data_audit.md`,
`collapse_peak_temperature_extended.csv/.pdf`, the three accepted-peak
CSVs and their selector scripts/audit JSONs. Local raw receipts are under
`/home/kosuke/simulation/wor213_runs_20261209/` and Dropbox
`AstroResearch/FLD_Paper_WOR213_Review_20261209/raw_packages/`.
The newly discovered XD long-chain HDF folder is
`/work/mizutaniks/output/fld/collapse/wor124_rotmhd_20261116/secondcollapse_2000K_20261204/long_chain/output/`.
The large original HDFs remain there. Use the existing XD SSH master
connection if available and avoid needless new connections.

1. Independently check the accepted execution lineage and scientific
   meaning of the 216 long-chain, six early/EOS-edge and 56 late saved
   HDF states. The new Figure 12 candidate contains 278 qualified HDF
   cycles plus 76 early direct history values, giving 354 directly
   measured temperatures at the density-maximum cell. The sparse
   original trajectory has 3918 rows; the expanded plot has 4078 rows.
   Explain the 160 HDF-only rows, duplicate rejection, HDF/HST matching,
   and missing intervals. Never fill missing same-cell temperatures by
   interpolation or identify the post-c2400 historical temperature
   column as T(rho_max): it is the independent domain maximum.
2. Check the actual source and configuration of the late selective-HLLE
   continuation (`b669a8b3d` candidate), its fallback trigger, and
   whether the fallback activation count can be recovered from existing
   logs or snapshots. Report it as unmeasured if the original run did not
   record it. Keep this run distinct from fixed publication source
   `54494e9ee31c8abf87e2a7b9429748516383dd5d` / src tree
   `62db17d416cd7f2e733b134d95f939a7c33746cf`.
3. Review the Figure 13 profile at c22540: time, density-maximum-cell
   center, spherical bin edges and weights, profile clipping, radial
   velocity frame, center drift, and the interpretation of pressure
   support/Mach number if existing snapshots support it. Check the
   extended material EoS and opacity generation, range, interpolation,
   extrapolation, temperature inversion and heat capacity against the
   exact executed tables and source.
4. Give the paper author a short, traceable Figure 12/13 caption and
   Section 5 wording proposal, distinguishing directly measured results
   from missing diagnostics. State what supports the onset of second-core
   formation and what does not support long-term hydrostatic equilibrium
   or claims about an unresolved temperature peak.
5. Save any new small scripts/data, exact input/source/binary/table SHA,
   execution and analysis receipts, then comment on WOR-124 and WOR-220.
   Hand figure changes to WOR-189 and setup/provenance wording to WOR-192.
   Include measured values, paths, commit, unresolved items and paper
   adoption status. Do not rerun the long collapse solely to reproduce
   existing results.
