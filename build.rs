// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Repository-only build script. The published package does not include this
// file, so it never runs for users of the crate. In the repository it turns on
// the unit tests that read the answer keys under `tests/`, which the package
// does not ship.

use std::path::Path;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(repository_tests)");
    println!("cargo::rerun-if-changed=tests");
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR");
    if Path::new(&manifest_dir).join("tests/support").is_dir() {
        println!("cargo::rustc-cfg=repository_tests");
    }
}
