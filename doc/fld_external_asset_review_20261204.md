# FLD paper external-table and exclusion review (2026-12-04)

## Paper scope

RSG calculations, the stellar SMR prototype, RSG EOS/opacity tables and their development figures are **outside** the FLD paper and its reproduction bundle. The research source and RSG assets are preserved at `codex/wor117-rsg-research-preserved-20261204` (`ed103408b1a3c65e56093cdd99df261ad761d5e1`). The separate distribution code commit is `07a56f059cef8e60bbd9589ed574e3636e6fc353`, with `src/` tree `746a47b858197419a21ad9662da3c6f3a92b5487`. It excludes RSG pgens, inputs, data, generators and dedicated tests, and omits research evidence tarballs from the snapshot. Its current tree has no `data/eos/`, `data/opacity/`, `data/ic/`, `inputs/rsg/`, `tools/rsg/` or `repro/` files.

No RSG table ownership or redistribution decision is needed to freeze the FLD code because those payloads are omitted from the distribution snapshot. Their private research provenance remains in the preserved branch's `data/eos/MANIFEST` and `data/opacity/MANIFEST`.

## Tables needed for the selected FLD applications

| Application | SHA-256 and current access | Publication task |
| --- | --- | --- |
| First-core collapse, Tomida material EOS and Semenov opacity | EOS `742a3456923d4c7056c3705accbcc793af3e0c79408a2f597a0cd9271b13ba43`; opacity `6c42445452bca6aeca1253f31ab049b2ff107dea3601f946b4c61c93db022f94`. The asset bundle is outside public Git; `COLLABORATOR_START_HERE.md` records its checksum and how collaborators obtain and verify it. | Record original table owner, version and source/generation recipe. Publish the bundle only if authorized; otherwise provide a reproducible acquisition or generation route. |
| Solar local convection, material EOS and opacity | EOS `f739c49977386de284acf8ffefc86cbc9df067fc37a33ed449ebf1561231f044`; opacity `cc5912dd3896c39c1ea3fde0d315dc16c136303a8c363ab58fa56b705b909aaf`. The opacity hash matches a tracked research snapshot named `rsg_gray_opacity.h5`, but **the application is solar, not RSG**. | For the planned new figure runs, record the actual EOS/opacity inputs, composition, original OPTAB layers or authorized acquisition route, version and file hashes. Do not include the tracked snapshot in a public code release merely because it is already in the private research history. |

The repository's BSD-3-Clause `LICENSE` describes Athena++ code. It does not by itself establish the terms for externally sourced EOS/opacity tables. The paper source can compile and run constant-opacity verification without any of these application tables. The public software package can therefore contain code, approved input templates and instructions while keeping the application data in a separately reviewed deposit.

Each planned figure recalculation should save the source commit and `src/` tree, binary/configuration hash, effective input, external-table and restart/import hashes, Slurm job ID and analysis-script hash. The historical figures retain their historical execution provenance until replaced.
