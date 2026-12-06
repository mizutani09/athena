#!/bin/bash
#SBATCH --partition=M-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/work/mizutaniks/wor182/thermal_build_%j.out
set -euo pipefail
source /etc/profile.d/modules.sh
export MODULEPATH=/work/opt/intel/modulefiles:/work/opt/local_oneapi/modulefiles:/work/opt/local/modulefiles
module purge
module load tbb/2022.1 compiler-rt/2025.1.1 umf/0.10.0 PrgEnv-oneapi/2025.1 hdf5-parallel/1.14.5
cd /home/mizutaniks/simulation/athena-wor182-thermal-budget
make -j8
sha256sum bin/athena src/pgen/scf_rsg.cpp src/defs.hpp Makefile
