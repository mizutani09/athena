#!/bin/bash
# Run on SQUID frontend after staging a checkout of the pinned publication commit.
# Usage: prepare_squid_cpu.sh /path/to/fixed-source /sqfs/work/<group>/<user>/wor227
set -euo pipefail
source_dir=${1:?fixed-source checkout required}
stage=${2:?SQUID work directory required}
test "$(git -C "$source_dir" rev-parse HEAD)" = 54494e9ee31c8abf87e2a7b9429748516383dd5d
test "$(git -C "$source_dir" rev-parse HEAD:src)" = 62db17d416cd7f2e733b134d95f939a7c33746cf
mkdir -p "$stage"
git -C "$source_dir" archive HEAD | tar -x -C "$stage"
cd "$stage"
module purge
module load BaseCPU/2025 hdf5
module list 2> modules.build.txt
command -v icpx > compiler.path.txt
command -v mpiicpx > mpi.path.txt
icpx --version > compiler.version.txt
mpiicpx -show > mpi.wrapper.txt
printf '%s\n' '--prob=nrfld_lis_performance_ideal --coord=cartesian --eos=adiabatic -nrmgfld -hdf5 -mpi --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3' > configure.args
./configure.py --prob=nrfld_lis_performance_ideal --coord=cartesian --eos=adiabatic \
  -nrmgfld -hdf5 -mpi --cxx=icpx --mpiccmd=mpiicpx --cflag=-O3 > configure.log 2>&1
make -j 8 > build.log 2>&1
sha256sum bin/athena inputs/radiation/athinput.nrfld_lis_performance_ideal_64 > build.sha256
printf '54494e9ee31c8abf87e2a7b9429748516383dd5d\n' > source.commit
