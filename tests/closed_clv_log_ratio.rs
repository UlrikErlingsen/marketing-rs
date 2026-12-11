// CLV multiples at a discount near minus one, against independent 300-digit polynomial block answers.
use marketing::clv::{Window, finite_multiple, window_multiple};
fn checked(got: f64, want: f64) {
    assert!(
        (got / want - 1.).abs() <= 3e-12,
        "got={got:e}, expected={want:e}, relative_error={:e}",
        (got / want - 1.).abs()
    );
}
#[test]
fn finite_sum_near_minus_one_discount_keeps_qualified_precision() {
    let want:f64="130520077642469816357138905697528395816647313502943135563724932949020692172575162665315203550130134619259312132458547325575083827295099970635729208905870995398085474904186845853402019580049540305243171397830449699584930643945447506909317733489840245196592517288634554606817622306773248031136.683929717".parse().unwrap();
    checked(
        finite_multiple(1.0631734882807913e-11, -0.9999999999906019, 5399).unwrap(),
        want,
    );
}
#[test]
fn inclusive_window_near_minus_one_discount_keeps_qualified_precision() {
    let want:f64="3.0946392742618746484420197008185765530620010352981483627238187409411624518183496340182870687625889110377212480658932339536427228508443873765656886323530357120021692313816764111081841092841927664699235e290".parse().unwrap();
    checked(
        window_multiple(
            1.0631734882807913e-11,
            -0.9999999999906019,
            Window {
                first: 8,
                last: 5406,
            },
        )
        .unwrap(),
        want,
    );
}
