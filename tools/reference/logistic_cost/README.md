# The cost of a logistic fit by size

`src/main.rs` times `logistic::prepare` and `logistic::fit` on synthetic designs at the crate's term limit of
64, for any number of rows. Build it outside the repository:

```sh
cargo run --locked --release -- 1000000 64 ordinary 1
cargo run --locked --release -- 1000000 64 separated 1
cargo run --locked --release -- 1000000 64 missed 1
```

Run these commands in this directory with a build directory outside the repository.
The last argument sets the number of repetitions. The program reports median
times for preparation and fitting, and the decision for the final fit.

Use `ordinary` for the weak-effect design. Both `separated` and `missed` assign
the last predictor only to rows with a negative outcome. The latter uses
0.1 and 1.1 in place of 0 and 1. The separation check now detects both encodings.
Compare decisions as well as running times on the same machine.
