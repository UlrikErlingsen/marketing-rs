// SPDX-License-Identifier: MIT OR Apache-2.0

//! Runs every program in `examples/`, the way a reader does.
//!
//! `cargo test` builds the examples but does not start them, so an example that ends with an error passes unseen. This
//! test starts each one and asks for a clean end and some output. It finds the programs beside its own build, where a
//! plain `cargo test` has just put them.

use std::path::Path;
use std::process::Command;

#[test]
fn every_example_runs_to_its_end() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut names: Vec<String> = std::fs::read_dir(source)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "rs"))
        .map(|path| path.file_stem().unwrap().to_str().unwrap().to_owned())
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no example found");

    // Cargo puts the examples in `examples/` of the folder it built this test in. How deep the test itself lies
    // there differs between versions of Cargo. The nearest such folder counts. `cargo test` builds the examples anew;
    // after `cargo test --test examples_run` alone they can be older than the source.
    let test_program = std::env::current_exe().unwrap();
    let mut folders = test_program.ancestors().skip(1);
    let built = folders
        .find_map(|f| Some(f.join("examples")).filter(|e| e.is_dir()))
        .expect("the examples are not built");
    let find = |file: &str| Some(built.join(file)).filter(|p| p.is_file());
    let mut faults = Vec::new();
    for name in &names {
        let program =
            find(&format!("{name}{}", std::env::consts::EXE_SUFFIX)).unwrap_or_else(|| {
                panic!("{name} is not built; run `cargo test`, or `cargo build --examples` first")
            });
        let run = Command::new(&program).output().unwrap();
        if !run.status.success() || run.stdout.is_empty() {
            faults.push(format!(
                "{name}: {}, {} bytes of output\n{}",
                run.status,
                run.stdout.len(),
                String::from_utf8_lossy(&run.stderr)
            ));
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}
