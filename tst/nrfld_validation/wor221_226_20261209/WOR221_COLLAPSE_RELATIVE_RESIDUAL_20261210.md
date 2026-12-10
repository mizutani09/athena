# WOR-221: spatial distribution of the second-core first-Schur true residual

This diagnostic answers how a one-iteration FGMRES+MG solve can satisfy its
linear stopping condition while local correction error remains visible. It
uses the same archived read-only c22553 checkpoint and first post-explicit
Schur system as [the coauthor follow-up](WOR221_WOR124_COAUTHOR_FOLLOWUP_20261210.md).
The actual collapse source is `b669a8b3de8b77a8a6f9dc9b6bd4900d6a410eec`;
the publication solver remains `54494e9ee31c8abf87e2a7b9429748516383dd5d`
with `src` tree `62db17d416cd7f2e733b134d95f939a7c33746cf`. Only a
disposable diagnostic build was instrumented. Its binary SHA-256 is
`39ac52148f95f9d06b2c88586fc6f37c0f8ccdf85da81859bcebf9afff8a0950`,
and its modified FGMRES source SHA-256 is
`6c944faf0dde3904e32630fd14ceec69037820802b16add3dff473ec9c6cb01c`.
XD jobs 361633 (no PC), 361634 (FGMRES+MG), and 361635 (fixed-Schur diagnostic
MG) are indexed in `wor221_restart_analysis/collapse_run_manifest.csv` with
input, binary, log, and checkpoint provenance. The accepted MG runs reached
c22554; no PC failed in its **second** Schur solve. Its first-system iterates
remain valid diagnostics. The saved checkpoint and existing jobs were not
modified.

## Definition and norms

The instrumented solver computes the actual cellwise defect
`r_i(k)=b_i-(S δE_k)_i` with an additional diagnostic matrix-vector product
after each saved iteration. This product and the CSV output are excluded from
performance timings. The FGMRES and MG runs share the same frozen RHS to
sampled volume-relative `L2` difference `4.16e-19`; the largest absolute
RHS entry difference is `0.1875` code units. The common plotting scale is

`B_RMS = sqrt(Σ_sample V_i b_i² / Σ_sample V_i) = 1.85448763008819e7`
in code-energy units. A level, radius, or property bin displays
`sqrt(Σ_bin V_i r_i² / Σ_bin V_i) / B_RMS`. The map displays `|r_i|/B_RMS`
and uses one shared colorbar. It does **not** divide by each cell's `b_i`,
which can be near zero. A local plotted value can exceed one even when the
global system has converged. Its number is not a per-cell convergence test.

The native FGMRES stopping norm is the **unweighted full-leaf-cell**
`||r||_2/||b||_2`, with target `2e-8`. The plotted bin values are neither that
norm nor error to a converged correction. The global sampled-volume ratio
`sqrt(Σ_sample V_i r_i²/Σ_sample V_i b_i²)` is recorded separately:

| First Schur solver / iterate | Native full-cell true residual | Full-cell volume true residual | Sampled-volume ratio |
|---|---:|---:|---:|
| No PC, k=88 | `1.819e-8` | `4.815e-7` | `6.849e-8` |
| FGMRES+MG, k=1 | `1.235e-10` | `2.490e-10` | `2.461e-10` |
| Fixed-Schur MG, k=1 application (2 V-cycles) | `1.235e-10` | `2.490e-10` | `2.461e-10` |

The native values are read from the diagnostic run logs, and the sampled
values from `collapse_relative_residual_global.csv`. The no-PC ratio differs
noticeably between full and sampled volumes because cells below AMR level 20
were sampled every fourth index per coordinate (one in 64), whereas all
level-20/21 cells were saved. Hence the plots describe **sampled cells**;
their bin RMS and squared-error fractions must not be interpreted as exact
full-domain statistics. In particular the map's streaks and blank areas
reflect the sampling and AMR layout as well as the physical geometry.

## Figures and reading

- `collapse_relative_residual_distribution.pdf`: bin RMS versus AMR level
  and radius, with no-PC k=1/20/88 and the two MG k=1 methods. A point at
  `1e-3` means that the bin's defect RMS is `1e-3 B_RMS`, not that the full
  solve has residual `1e-3`.
- `collapse_relative_residual_midplane.pdf`: the same cellwise defect near
  the central `y=0` plane. The four panels share a color scale. Yellow means
  large `|r_i|/B_RMS`; purple means small. Values are sampled at
  `|y_i| ≤ Δx_i`.
- `collapse_relative_residual_properties.pdf`: bin RMS versus the pre-step
  density and gas temperature, and versus the actual frozen six-face
  diffusion-number diagnostic `q_face`. These are correlations, not a causal
  attribution to density, temperature, or diffusion coefficient.
- `collapse_true_residual_history.pdf`: the native stopping norm and the
  full-cell volume norm across all first-Schur FGMRES iterations. MG k=1
  curves coincide to graphical precision. The horizontal `2e-8` line applies
  only to the native norm in the left panel.

The three spatial PDF/PNG pairs, their compact bin/global CSVs, the signed
midplane CSV, and normalization metadata are in `wor221_restart_analysis/`.
The plotting script is `wor221_plot_collapse_relative_residual.py`. Raw
per-rank records remain on XD in the three job directories listed in the
manifest.
These are **linear iterations within one frozen system**, not the physical
time evolution of the collapse. No paper TeX, production solver setting, or
publication source was changed.
