# WOR-227 SQUID CPU pilot preparation

SQUID access is currently blocked: a noninteractive SSH attempt to
`squidhpc.hpc.cmc.osaka-u.ac.jp` on 2026-12-10 returned
`Permission denied (keyboard-interactive)`. Linear WOR-55 previously recorded
that SQUID access was unavailable on 2026-11-04. Therefore the files here are
prepared but **not built or run on SQUID**, and no SQUID wall time or speed ratio
is claimed.

Official D3 Center documentation identifies the SQUID generic CPU node as two
Xeon Platinum 8368 processors (76 physical cores total), 256 GiB RAM, and
InfiniBand HDR. The recommended `BaseCPU/2025` module uses Intel oneAPI;
`mpiicpx` is the documented oneAPI C++/Intel MPI wrapper. The site's PBS
examples use `#PBS -q SQUID`, `#PBS -T intmpi`, `#PBS -b 1` and
`mpirun ${NQSV_MPIOPTS}`. These are documentation values, not a measurement of
the user's allocation or installed versions. Confirm `module list`, compiler
version, MPI wrapper, node file and scheduler limits after login.

The prepared test has exactly the same pinned source tree and 256³ periodic
coupled HD+FLD input family as the XD short test. It runs one node / 64 ranks,
one thread/rank, 64³ MeshBlocks (one per rank) by default. Set
`WOR227_BLOCK_SIZE=32` for eight MeshBlocks/rank. It alternates inner FGMRES
thresholds 1e-8 and 1e-6 in A/B/B/A order, 20 cycles each. Strict Newton
threshold stays 1e-8. `prepare_squid_cpu.sh` checks the exact publication
commit and `src/` tree, then builds in a new staging directory. Its output
directory must be on SQUID work storage rather than the small home filesystem.

Once interactive authentication and the account group are available:

1. Stage a checkout at commit `54494e9ee31c8abf87e2a7b9429748516383dd5d`
   and these two scripts on SQUID. Run `prepare_squid_cpu.sh` with the checkout
   and work destination. Inspect the build log and hashes.
2. Submit `run_squid_cpu_abba.pbs` from the staged source root with the user's
   actual group via `qsub --group=<group>`. Use `-v WOR227_BLOCK_SIZE=32` for
   the multi-block pilot. Verify the local `qsub` syntax before submission.
3. Analyze all rank receipts and the saved history, then repeat in a distinct
   allocation. Compare B/A within SQUID to B/A within XD; absolute runtimes
   alone mix architectures and compilers.

Official references:

- https://www.hpc.cmc.osaka-u.ac.jp/squid.html
- https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/login/
- https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/cpu-intelmpi/
- https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/cpu-library/
- https://www.hpc.cmc.osaka-u.ac.jp/system/manual/squid-use/jobscript/
