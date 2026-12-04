# RSG-free FLD distribution source receipt

| Item | Identity |
| --- | --- |
| Original integrated research source | `2719d60f079ef089e6800902f7d9a6a9b8112765`, `src/` tree `8d9c05b3d54dde8ac16527498eef76e2e74c67fc` |
| Preserved RSG research branch | `codex/wor117-rsg-research-preserved-20261204` at `ed103408b1a3c65e56093cdd99df261ad761d5e1` |
| Locally tested RSG-free source | `f6924d0dca4a8a3c365fdda2b5c44b10bf753c32`, `src/` tree `746a47b858197419a21ad9662da3c6f3a92b5487` |
| Distribution snapshot commit | `07a56f059cef8e60bbd9589ed574e3636e6fc353`, tree `30a1efcd2cb7607c6373dac4207242929e23f24f`, `src/` tree `746a47b858197419a21ad9662da3c6f3a92b5487` |
| Parent for clean distribution history | Upstream common ancestor `a5fcc9dc7d1d3d11857c8ae84b1ad7c9361d6c10` |
| XD source transfer | `git archive 07a56f0 configure.py Makefile.in src`, tar SHA-256 `8d188caac6fd44ed7660bb687de696b057caf06630cb48bf4622f0c279f8faf4` |

The research-to-distribution source difference is four deleted RSG-only pgens (`nrfld_conv_star`, `nrfld_conv_star_ce`, `nrfld_star_in_box`, `rsg_star_in_box`), one removed RSG-only Makefile dependency, and RSG-specific wording replaced by generic wording in `linearMG.cpp` and `schur_native_fgmres.cpp`. The common solver branches, Newton backup, native FGMRES+MG, Schur driver and application pgens are retained. `configure.py`, `Makefile.in` and `src/` blobs of the distribution snapshot match the locally tested RSG-free source exactly.

RSG data, inputs, generators, dedicated tests and documents were removed from the distribution snapshot. The snapshot also excludes 39 research `*.tar.gz` evidence archives; two of those archives contained a copied RSG source file or external first-core EOS/opacity tables. No `data/eos/`, `data/opacity/`, `data/ic/`, `inputs/rsg/`, `tools/rsg/`, `repro/` or `*.tar.gz` paths appear in the current tree. RSG data blobs from the preserved research line are not reachable from this distribution branch. The upstream ancestor contains an older historical `rsg_star.cpp` object, but the current distribution tree and generated tag archive do not contain that file.

The distribution source is an independent branch intended for the user's fork. This record does not assert that a GitHub tag, Release, Zenodo deposit or upstream PR exists. Any documentation-only commit following the source snapshot must retain the `src/` tree above, and the final tag should identify that full documentation commit while citing this code source identity.
