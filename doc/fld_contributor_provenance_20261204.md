# FLD distribution contributor provenance (author review draft)

The distribution branch uses a compact source snapshot from the upstream common ancestor. That construction does **not** retain the individual FLD development commits in its own ancestry. The preserved research branch `codex/wor117-rsg-research-preserved-20261204` at `ed103408b1a3c65e56093cdd99df261ad761d5e1` retains the detailed history, including the integrated source `2719d60f079ef089e6800902f7d9a6a9b8112765`.

The recorded Git authors touching `src/` between common ancestor `a5fcc9dc7d1d3d11857c8ae84b1ad7c9361d6c10` and the integrated research source are **Kengo Tomida** and **mizutani**. Tomida-authored examples in that history include nonlinear multigrid (`493c13b8eb1ab1f2fe66129acf758a20d1cad789`) and initial-data restriction repair (`d13859c82ac49342014d9f9d791b851a686db051`). The existing Athena++ framework retains its BSD-3-Clause license and original method-paper citation in `LICENSE` and `README.md`.

## Concrete author review before the tag

The review is a short wording check, not a request to redo code integration. A
draft credit for the fork's release notes is: "The FLD implementation includes
contributions recorded under the Git author names `mizutani` and Kengo Tomida.
Athena++ remains credited to its original authors under the BSD-3-Clause
license; cite the Athena++ method paper and the FLD paper when using this
version." The authors should confirm the preferred full names, order or roles,
and citation text with Tomida and the other coauthors. Then copy the agreed
wording into the release notes. No message has been sent on their behalf.

Do not infer authorship solely from the new snapshot commit's author field.
This record is a provenance aid and does not substitute for the authors'
agreed publication credit.
