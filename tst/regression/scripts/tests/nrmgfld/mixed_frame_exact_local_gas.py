"""Check exact table-EOS gas elimination with a mixed-frame trial stencil."""

import glob
import os
import subprocess

import scripts.utils.athena as athena
from scripts.tests.nrmgfld.adiabatic_gradient import (
    _write_nonideal_table, _write_opacity_table)


_PROBE = r'''
#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "eos/eos.hpp"
#include "nr_multigrid/NRFLD.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

// Pointer-to-member access keeps test-only accessors out of production code.
struct Access : NRFLD {
  static AthenaArray<Real> NRFLD::* Gas() { return &Access::u_gas_; }
  static AthenaArray<Real> NRFLD::* Drift() { return &Access::mixed_drift_; }
  static bool NRFLD::* Exact() { return &Access::exact_local_gas_solve_; }
};

struct DriverAccess : NRFLDDriver {
  static Real NewtonRaphsonDriver::* Dt() { return &DriverAccess::dt_; }
  static Real NewtonRaphsonDriver::* Step() { return &DriverAccess::step_scale_; }
};

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &Globals::my_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &Globals::nranks);
  bool ok = true;
  {
    ParameterInput pin;
    std::ifstream input(argv[1]);
    pin.LoadFromStream(input);
    pin.SetString("hydro", "eos_file_name", argv[2]);
    pin.SetString("fld", "opacity_table_file", argv[3]);
    pin.SetString("fld", "include_mixed_frame_terms", "true");
    pin.SetString("fld", "mixed_frame_transport", "true");
    pin.SetString("nrfld", "exact_local_gas_solve", "true");
    pin.SetString("mesh", "nx1", "8");
    pin.SetString("mesh", "nx2", "8");
    pin.SetString("mesh", "nx3", "8");
    pin.SetString("meshblock", "nx1", "8");
    pin.SetString("meshblock", "nx2", "8");
    pin.SetString("meshblock", "nx3", "8");
    Mesh mesh(&pin);
    MeshBlock *mb = mesh.my_blocks(0);
    auto *nr = static_cast<NRFLD*>(mb->pnr);
    auto &gas = nr->*Access::Gas();
    auto &drift = nr->*Access::Drift();
    auto *driver = static_cast<NewtonRaphson*>(nr)->pmy_driver_;
    auto *fld = mb->prfld;
    const Real rho = 1.0;
    const Real egas_old = 0.7;
    const Real velocity = 0.3;
    const Real dt = 0.2;
    fld->c_ph = 10.0;
    fld->a_r = 1.0;

    for (int k=0; k<mb->ncells3; ++k)
      for (int j=0; j<mb->ncells2; ++j)
        for (int i=0; i<mb->ncells1; ++i) {
          mb->phydro->w(IDN,k,j,i) = rho;
          mb->phydro->w(IVX,k,j,i) = velocity;
          mb->phydro->w(IVY,k,j,i) = 0.0;
          mb->phydro->w(IVZ,k,j,i) = 0.0;
          mb->phydro->w(IPR,k,j,i) =
              mb->peos->PresFromRhoEg(rho, egas_old);
          mb->phydro->u(IDN,k,j,i) = rho;
          mb->phydro->u(IM1,k,j,i) = rho*velocity;
          mb->phydro->u(IM2,k,j,i) = 0.0;
          mb->phydro->u(IM3,k,j,i) = 0.0;
          mb->phydro->u(IEN,k,j,i) =
              egas_old + 0.5*rho*velocity*velocity;
          fld->u_rad(k,j,i) = 0.35 + 0.01*i;
          fld->sigma_p(k,j,i) = 50.0;
          fld->sigma_r(k,j,i) = 1.0;
        }
    nr->LoadVariables();

    // Freeze a directed q*v coefficient.  The correction varies with x, so
    // the mixed drift at the complete trial state differs from its base value.
    drift.ZeroClear();
    for (int k=0; k<mb->ncells3; ++k)
      for (int j=0; j<mb->ncells2; ++j)
        for (int i=0; i<mb->ncells1; ++i) {
          drift(0,k,j,i) = 0.4;
          drift(1,k,j,i) = 0.4;
        }
    driver->*DriverAccess::Dt() = dt;
    driver->*DriverAccess::Step() = 1.0;

    auto reset = [&]() {
      nr->derivetive_.ZeroClear();
      nr->coeff_.ZeroClear();
      nr->src_.ZeroClear();
      for (int k=0; k<mb->ncells3; ++k)
        for (int j=0; j<mb->ncells2; ++j)
          for (int i=0; i<mb->ncells1; ++i) {
            nr->u_(k,j,i) = fld->u_rad(k,j,i);
            nr->uold_(k,j,i) = fld->u_rad(k,j,i);
            gas(k,j,i) = egas_old;
            nr->delta_u_(k,j,i) = 0.12 + 0.025*i;
            nr->def_coeff_(NewtonRaphsonFLD::DRHO,k,j,i) = rho;
            nr->def_coeff_(NewtonRaphsonFLD::DCOUPLE,k,j,i) = 0.0;
          }
      nr->CalculateCoefficients(nr->uold_, nr->u_, nr->def_coeff_,
                                nr->coeff_, nr->derivetive_, nr->src_, dt);
    };

    auto apply_and_measure = [&](bool exact) {
      reset();
      nr->*Access::Exact() = exact;
      nr->AddDifference(nr->u_, nr->delta_u_, nr->derivetive_);
      nr->CalculateCoefficients(nr->uold_, nr->u_, nr->def_coeff_,
                                nr->coeff_, nr->derivetive_, nr->src_, dt);
      Real maximum = 0.0;
      // Skip block-edge cells because their neighbour correction belongs to
      // the boundary-exchange path, which this single-block probe does not run.
      for (int k=mb->ks+1; k<=mb->ke-1; ++k)
        for (int j=mb->js+1; j<=mb->je-1; ++j)
          for (int i=mb->is+1; i<=mb->ie-1; ++i) {
            const Real residual = std::abs(
                nr->derivetive_(NewtonRaphsonFLD::Fg,k,j,i));
            const Real scale = std::max(egas_old, std::abs(gas(k,j,i)));
            maximum = std::max(maximum, residual/scale);
          }
      return maximum;
    };

    const Real linearized_residual = apply_and_measure(false);
    const Real exact_residual = apply_and_measure(true);
    std::cout << std::setprecision(16)
              << "linearized_relative_residual=" << linearized_residual << '\n'
              << "exact_relative_residual=" << exact_residual << '\n';
    // The first condition ensures the case genuinely distinguishes the old
    // mixed-frame linearized update from exact local gas elimination.
    ok &= std::isfinite(linearized_residual) && linearized_residual > 1.e-6;
    ok &= std::isfinite(exact_residual) && exact_residual < 1.e-10;
  }
  MPI_Finalize();
  if (ok) std::cout << "PASS\n";
  return ok ? 0 : 1;
}
'''


def prepare(**kwargs):
    athena.configure('nrmgfld', 'hdf5', 'mpi',
                     prob='simple_convection_lhllc_fld', coord='cartesian',
                     flux='lhllc', eos='general/eos_table', cxx='g++', **kwargs)
    athena.make()
    root = os.path.abspath(athena.athena_rel_path)
    objects = sorted(glob.glob(os.path.abspath(os.path.join('obj', '*.o'))))
    objects = [path for path in objects if os.path.basename(path) != 'main.o']
    command = ['mpicxx', '-std=c++11', '-O2', '-I'+os.path.join(root, 'src'),
               '-x', 'c++', '-', '-x', 'none'] + objects
    command += ['-lhdf5', '-o', 'bin/mixed_frame_exact_local_gas']
    subprocess.run(command, input=_PROBE.encode(), check=True)
    _write_nonideal_table('bin/mixed_frame_exact_local_gas_eos.tab',
                          temperature_kink=True)
    _write_opacity_table('bin/mixed_frame_exact_local_gas_opacity.h5')


def run(**kwargs):
    command = [kwargs['mpirun_cmd']] + kwargs['mpirun_opts']
    if os.geteuid() == 0 and kwargs['mpirun_cmd'] == 'mpirun' \
            and '--allow-run-as-root' not in command:
        command.append('--allow-run-as-root')
    command += [
        '-n', '1', './mixed_frame_exact_local_gas',
        '../'+athena.athena_rel_path+'inputs/radiation/athinput.adiabatic_gradient',
        'mixed_frame_exact_local_gas_eos.tab',
        'mixed_frame_exact_local_gas_opacity.h5']
    with open('bin/mixed_frame_exact_local_gas.log', 'w') as log:
        subprocess.check_call(command, cwd='bin', stdout=log,
                              stderr=subprocess.STDOUT)


def analyze():
    with open('bin/mixed_frame_exact_local_gas.log') as log:
        return 'PASS' in log.read().splitlines()
