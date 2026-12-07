# WOR-182 common solver integration candidate (2026-12-07)

Parents: stellar 4c294f805 and WOR-114 common solver 2719d60f0.
This is a separate experimental branch, not a replacement of running production.

Conflict decisions:
- Retain initialized empty-array ownership (equivalent fixes on both branches).
- Retain the table EOS SIMD error reduction; exceptions remain outside SIMD.
- Retain 4wz stage-specific radiation source array and physical-state positivity
  handling, adding the integrated optional mixed source ledger.
- Retain the stellar upwind mixed drift with its matching Schur Jacobian and
  gas/radiation active floor constraints. Recompute diagonal diffusion sums so
  a previously constrained row can become active again.
- Adopt direct total-energy Schur RHS to avoid cancellation of stiff thermal
  and mixed-frame exchange; keep floor-constrained rows separately handled.
- Retain stellar AddDifference exact local gas solve and trial-stencil update.
  The integrated special cut_diff closed-box gas solve is deferred here; these
  stellar tests have diffusion enabled. Do not transfer closed-box validation
  claims from the publication branch to this candidate.
- Preserve both the radiation-pulse cell-average diagnostic and closed-box pgen.
- Adopt reusable Schur solver machinery and integrated NR-FLD diagnostics.

Scope: three-dimensional Cartesian RSG, implicit mixed drift, existing 4wz.
New generic geometry/optional explicit drift paths are not validated by RSG tests.
Required checks: build; same restart short replay with unchanged physics;
paired-source ledger; cold-atmosphere startup; debug preflight before any long run.
No claim of several-t_dyn stability follows from a smoke test.
