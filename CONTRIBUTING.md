# Contributing

Use Rust 1.88 or later. Run formatting, strict Clippy and all tests before proposing a change:

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo clippy --locked --all-targets --features serde -- -D warnings
cargo test --locked
cargo test --locked --features serde
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features serde
```

## Rules for public methods

For each new public function or inherent method, document its contract
and add a generated test in `tests/rules/`. Write the rule above the test
and list the full paths on `// checks` lines. Include invalid inputs and
the limits, ties, orders and units that matter to the result. Enumerate
small spaces. Use the shared generator or count completed exhaustive
cases with `report`. Keep failures as small fixed regression tests.

Run `python3 tests/rules/record.py --write` from the repository root and
commit the updated `docs/RULES.md`. Run `python3 tests/rules/record.py`
before submitting. It checks both feature sets and reruns the ordinary
rules. `tests/rules/not_covered.txt` lists functions without a rule. It is
empty. Do not add a new function to it. See `docs/CHECKS.md` for the deeper run and the proof bounds.

## Sources and answers

Each model needs a named primary peer-reviewed article or a standard textbook. Cite authors, year, title, journal or publisher, and DOI where available. Explain assumptions, required inputs, units, limits and situations where the result should not be trusted. Add a short compiling example and an answer-key test against a reference implementation or independent high-precision values.

Keep reference answers and their provenance separate from the implementation. Record source revisions, fixture hashes, data origin and comparison tolerances. Use synthetic data, never customer records. A published parameter estimate may be an input when the file that uses it cites it: authors, year, title, journal, table and page, the version read, and the number of decimals if it is rounded. Published records, such as one customer's history or a retention series from a table or figure, stay out of the repository, even rounded. Use only data with terms that permit redistribution. Keep borrowed prose, scans and logos out of a contribution.

Do not rewrite an expected answer or loosen a tolerance just to make a test pass. Investigate discrepancies against the primary source. A deliberate correction must explain the changed output and its reason in the changelog. Bug fixes need a regression that fails before the fix and passes afterward. Preserve existing public behavior unless an intentional versioned change is documented.

Keep inputs simple and refuse invalid or failed calculations clearly. Numerical routines belong in the library; file imports, databases and application policy do not. Retain source attribution and licence notices when adapting code. Package files must include required notices and keep repository fixtures out of the crate archive.

## Sign-off

Sign off each commit under the [Developer Certificate of Origin](https://developercertificate.org/):

```sh
git commit -s
```

Use your own name and email. The sign-off records your certification that you may submit the contribution under the project's licence. Contributions use MIT OR Apache-2.0, at the recipient's option.

Pareto/NBD has sealed fixed-history integrations, synthetic fitting data and independent fit-score checks in `tests/fixtures/pareto_nbd`. Keep its complete notices and separate seal. Do not rewrite expected answers or loosen tolerances to make a test pass. Its fixed cases also check equal rates, the `s = 1` limit, time scaling and weighted histories. The timing test is opt-in and sets no speed promise.
