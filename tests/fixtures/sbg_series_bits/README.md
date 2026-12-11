# Recorded outputs of the sBG discounted series

`keys.json` holds 203 inputs of `sbg::discounted_series` and what the crate's
earlier implementation of the series returned for each: the value bits, the
term count and the tail-bound bits, or the refusal text. The current
implementation skips the two tail bounds at terms where neither can succeed and
advances the double-word bound only when it is read. It must return exactly the
same for every input; `tests/sbg_series_bits.rs` compares bit for bit.

The inputs were made for this key, except the shapes alpha = 0.704,
beta = 1.182 of the first refusal input, `refusal-0`, which are the estimates for the
Regular segment first reported in Fader and Hardie (2007), "How to Project Customer Retention", Journal of
Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074 (p. 9 of the May 2006 working paper, page 11 of the
PDF file), and restated in Table 2, p. 3, of Fader, Hardie,
Liu, Davin and Steenburgh (2018), "'How to Project Customer Retention' Revisited: The Role of Duration
Dependence", Journal of Interactive Marketing 43, 1-16, DOI 10.1016/j.intmar.2018.01.002 (which writes the shapes
gamma and delta).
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
