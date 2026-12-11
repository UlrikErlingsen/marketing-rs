# Independent TSB reference bundle

This directory holds the independent answer keys for the TSB demand smoothing of this crate. It contains 52 original synthetic series and 21 invalid or unsupported records. It contains no target implementation, external observations, publication text, archives or runtime binaries.

Read METHODS.md before comparing outputs. Known-state exact recurrences and empirical package fits use different initialization inputs. They must remain separate. Positive arithmetic underflow and subnormal fields have explicit qualifications. Exact rational truth is authoritative for the declared recurrence; raw package outputs remain unchanged.

The principal reference is StatsForecast 2.1.1, Apache-2.0, at source commit `264166ec0ddbfd481ee8e0b71e5ca42d2c0676fc`. Exact generator arithmetic uses Python Fraction. The independent validator uses exact identities and Decimal closed forms. The example compiles as Python and runs in the recorded environment. No Rust interface or compilation is claimed.

`manifest.json` holds the SHA-256 of every other file in this directory. `tests/tsb_golden.rs` checks the manifest's own SHA-256, the SHA-256 of the complete file list and every entry of the manifest. From the repository root, the validator rechecks the manifest and the keys:

```sh
shasum -a 256 tests/fixtures/tsb/manifest.json
python tests/fixtures/tsb/validate.py --root tests/fixtures/tsb
```

All six generated JSON outputs must match a separate generator process byte for byte. No numeric bound may be changed to accommodate a target result.

`generation-verification.json` records the run that produced the generated files, with the SHA-256 of the generator and the validator that ran. Both files have changed since that run, and nothing was generated again: the validator now raises an error instead of an assertion in its manifest, seal and invalid-record count checks and refuses to run under optimized Python, and the licence header of both files now reads `MIT OR Apache-2.0` with the author's full name. `manifest.json` holds the hashes of the files as they are now.
