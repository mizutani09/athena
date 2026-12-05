# Release regression logs

The compressed files preserve full standard Athena++ regression harness logs.
The source commit and source tree are recorded by each run directory and in
the parent [release report](../../README.md). Run the standard tests from
`tst/regression` with `python3 run_tests.py <category>`; this host's parallel
HDF5 installation requires `--config=--ccmd=mpicxx` for HDF5 tests.

| Log | Source `src/` tree | Result |
| --- | --- | --- |
| `nrmgfld_final_9.log.gz` | `6c12005803535e0e57a4dd1e751db847fed7482f` | 9/9 pass |
| `standard_extra_19.log.gz` | `6c12005803535e0e57a4dd1e751db847fed7482f` | 19/19 pass: NR radiation, implicit radiation, diffusion, OpenMP, hydro4 |
| `eos_hdf_compat.log.gz` | `6c12005803535e0e57a4dd1e751db847fed7482f` | 1/1 standard HDF EOS pass |
| `carbuncle.log.gz` | `6c12005803535e0e57a4dd1e751db847fed7482f` | 1/1 MHD carbuncle pass after LHLLD guard |
| `fftw_gravity.log.gz` | `844328ec83761439473e5ef693cbb4ed08f30928` | 2/2 pass with locally supplied FFTW development headers |
| `nonfld_float_build.log.gz` | `844328ec83761439473e5ef693cbb4ed08f30928` | Full ordinary non-FLD single-precision executable build passes |
| `float_guard.log` | `6c12005803535e0e57a4dd1e751db847fed7482f` | Expected configuration rejection for `--prob=nrfld_diff -nrmgfld -float` |
| `pgen_compile_141.log.gz` | `844328ec83761439473e5ef693cbb4ed08f30928` | 1/1 test pass: 141 configure/build checks, covering 61 generic PGen files in both precisions and 19 FLD PGen files in supported double precision |

The all-PGen test ran before the final HDF5 EOS loader edit; its `src/` tree
differs from the final source only in that loader. The standard HDF5 EOS test
and final-source `nrmgfld` 9/9 regression cover the final source directly.
`SHA256SUMS` verifies the compressed logs and expected-error receipt.
