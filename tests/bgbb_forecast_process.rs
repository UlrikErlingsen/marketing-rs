use std::{
    process::{Command, Stdio},
    time::{Duration, Instant},
};
#[test]
fn huge_future_horizon_refuses_in_a_bounded_child_process() {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "regression_child", "--ignored", "--nocapture"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // The budget refusal takes about 1e-7 seconds; the unbounded forecast it
    // replaces runs 4e9 recurrence steps, minutes in a debug build. A 30-second
    // deadline separates the two even on a loaded machine. If the unbounded work
    // did finish in time, as it might in a release build, the child still fails,
    // because it requires the work-budget refusal.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            let output = child.wait_with_output().unwrap();
            assert!(
                status.success(),
                "child failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("resource refusal"));
            break;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            let output = child.wait_with_output().unwrap();
            panic!(
                "forecast exceeded the 30-second regression deadline; child was killed and reaped: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}
#[test]
#[ignore = "process isolation helper; launched by the parent regression"]
fn regression_child() {
    use marketing::bgbb::{self, History, Parameters};
    let p = Parameters {
        alpha: 1.375,
        beta: 2.125,
        gamma: 1.,
        delta: 3.25,
    };
    let h = History {
        opportunities: 1,
        last_repeat_opportunity: 1,
        repeat_purchases: 1,
        weight: 1.,
    };
    eprintln!("entered forecast with {} future periods", u32::MAX);
    match bgbb::predict(p, h, u32::MAX) {
        Err(e) if e.to_string().contains("work budget") => println!("resource refusal: {e}"),
        other => panic!("expected deterministic resource refusal, got {other:?}"),
    }
}
