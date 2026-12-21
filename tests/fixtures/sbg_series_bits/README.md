# Recorded outputs of the sBG discounted series

`keys.json` holds 203 inputs of `sbg::discounted_series` and what the crate's
earlier directed-interval implementation of the series returned for each: the
value bits, the term count and the tail-bound bits, or the refusal text. The
current implementation uses a fast certified running-error-bound evaluator with
the directed-interval evaluator as fallback, so term counts, tail bounds, and
last value bits can differ within the requested tolerance.
`tests/sbg_series_bits.rs` verifies that every refusal returns the exact
recorded refusal text and every success certifies its requested tolerance and
agrees with the recorded value within `2 * tol`.

The inputs were made for this key, except the shapes alpha = 0.704,
beta = 1.182 of the first refusal input, `refusal-0`, which are the estimates for the
Regular segment first reported in Fader and Hardie (2007), "How to Project Customer Retention", Journal of
Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074 (p. 9 of the May 2006 working paper, page 11 of the
PDF file).
Each pair `base-N-tightest` and `base-N-next-below`
sits at the smallest tolerance that still stops at the same term count and at
the next tolerance below it, so a success there is as close to its certificate
threshold as the arithmetic allows. Three more inputs refuse. Every input is
stored by its exact bits, and the recorder forms every input with exact or
correctly rounded operations, so it chooses the same inputs on every platform.

`tools/reference/sbg_series_bits/record.py` builds the recorder in that folder
against a crate source and writes every file here; with `--check` it records
again and compares. `manifest.json` records the tool versions and the SHA-256 of
every other file. Its `recorder_sha256`, `rustc` and `platform` are those of the
run that recorded `keys.json`. The recorder has changed since then in its
comments, in the README text it writes and in how it calls cargo; nothing was
recorded again. These values are recorded outputs of this crate, not
independent keys: the independent keys of the series are in
`tests/fixtures/sbg_duration/` and `tests/fixtures/sbg_boundary_keys/`.
