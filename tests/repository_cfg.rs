//! The repository build script sets `repository_tests` when `tests/support`
//! exists. Without it, the unit tests that read the answer keys would be
//! skipped silently. This test fails in that case.

#[test]
fn repository_build_enables_answer_key_unit_tests() {
    #[cfg(not(repository_tests))]
    panic!("build.rs did not set cfg(repository_tests); the answer-key unit tests would not run");
}
