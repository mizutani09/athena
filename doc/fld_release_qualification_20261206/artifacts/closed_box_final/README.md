# Final-source closed-box conservation

The five-case tolerance/CFL sweep passed on source commit
`f1c87418610f01895b12a520e75be204ae638193`, `src/` tree
`6c12005803535e0e57a4dd1e751db847fed7482f`. Binary SHA-256:
`97a3f318b524d03a020ef89fdfa63149e1631fc15482c21e99c36e78b3a3ff19`.

Maximum relative mass drift across the sweep was `8.659739592076221e-15`;
maximum relative total-energy drift was `8.770761894538737e-15`.
Every numerical case summary exactly matches the predecessor-source sweep.
The effective inputs, histories, solver logs, source/binary receipt and three
comparison plots are archived here. Run `sha256sum -c SHA256SUMS` to verify
the 23 archived files. Reproduce with
`python3 tst/nrfld_validation/closed_box_validation.py --max-cores 4
--output-root OUTPUT_DIR --run-name final` from the source repository root.
