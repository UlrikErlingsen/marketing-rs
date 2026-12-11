# Pareto/NBD synthetic references

This bundle contains original synthetic inputs, immutable expected outputs, an original generator and an independent numerical validator. It covers fixed-parameter log likelihood, posterior active probability, finite-horizon expected repeat purchases, and one unpenalized synthetic maximum-likelihood fit. It establishes no native implementation parity.

The original source and data use MIT OR Apache-2.0 at the recipient's choice. Third-party notices retain their own terms. Package source, archives and dependency binaries remain external. No customer dataset or author-supplied input dataset was used.

Use Python 3.13.5 on arm64 macOS with requirements.txt. All numerical thread pools must use one thread. The generator sets those values before importing numerical packages. requirements.txt pins wheel hashes for this platform. installed-hashes.json records the actual reused environment. The Lifetimes runtime modules match the pinned source and wheel. Its installed source-distribution metadata differs from the downloaded wheel's metadata. Dill's wheel scripts relocate during installation. dependency-hashes.json preserves those differences; it does not assert every installed metadata byte equals the wheel.

Run with an output directory outside this bundle.

```sh
python generate.py --output regenerated
python validate.py --bundle . --regenerated regenerated
```

The generated files are fixed-input.json, fixed-expected.json, fit-input.json, simulation.json, fit.json and runtime.json. regeneration.json records two separate generator runs that gave these files byte for byte, with the SHA-256 of the generator that ran. The generator has changed since then, and nothing was generated again: its check of the pinned package hash now raises an error instead of using an assertion, and its copyright line now gives the author's full name. manifest.json holds the hash of the generator as it is now. The validator checks byte equality when given regenerated output. It also checks the sealed file inventory, independent precision, exact identities, package qualification, fit objective, score, curvature and transformations. It refuses an exhausted optimizer result even if the package returns parameters.

The fixed set has 52 cases. Forty-eight cross six parameter families with eight histories. Two more change time units by factors 1e-6 and 1e6. Two valid extreme-scale cases use rate and time magnitudes 1e-300 and 1e308. A native implementation may produce a finite independently qualified answer there or explicitly refuse unsupported numerical range. It must not return an unchecked nonfinite value as an estimate. These cases do not establish a global floating-point support domain.

The set includes zero repeats, tx = T, nearly equal alpha and beta, exact equal rates, s below, at and above one, short and long periods, and zero, short and long finite horizons. The independent answers cover valid mathematical inputs even where package doubles fail. Domain refusal cases are separate in refusals.json and are never passed to a package that silently casts frequency to integer.

The fit has 1,000 generated customers with varying observation ages and all zero-repeat rows retained. simulation.json specifies the seed and exact draw order. fit.json retains four package attempts, four independent attempts, one deliberately exhausted attempt, objective normalization and time correction, stationary-score checks and fitted predictions. Only successful attempts meeting the frozen independent score criterion can be selected.

See EQUATIONS.md for the likelihood convention, posterior identities and explicit Jacobians. sources.json records the confirmed citation and primary mathematical source. provenance.json describes the source pins and replay scope. manifest.json lists SHA-256 hashes for all other files. The external seal hashes manifest.json, avoiding a circular self-hash. Preserve that seal separately from the bundle.
