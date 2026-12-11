Answer keys for the stability test of the AAA and AAdA fits: for each case, the
binary64 bits of alpha, beta, gamma and phi, the seasonal period, and whether
every root of the polynomial P of the ETS module documentation lies strictly
inside the unit circle. Synthetic inputs only; no published numeric data are
used. `generate.py` decides every case by two independent routes, an exact
dense Schur-Cohn reduction in rational arithmetic and the eigenvalues of the
transition matrix at 80 significant digits, and stops unless they agree. Run
`python3 generate.py OUTPUT_DIR` with the mpmath version that
`requirements.txt` pins (mpmath is under the BSD 3-Clause licence and is not
part of the crate). `manifest.json` holds the size and SHA-256 of every other
file; the tests pin the manifest's own SHA-256. Licensed under MIT OR
Apache-2.0, by the accompanying notices.
