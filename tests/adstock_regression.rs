//! Adstock cases at the edges of the binary64 range: long silent stretches that decay into the
//! subnormal range or to zero, the stall at a small subnormal value, and overflow.

use marketing::adstock::{adstock_half_life, adstock_rows, geometric_adstock};

// The recurrence written as one plain expression. Rust rounds the product and the sum separately and
// never fuses them, so this is the same two-step recurrence.
fn plain_loop(input: &[f64], retention: f64) -> Vec<u64> {
    let mut carried = 0.0;
    input
        .iter()
        .map(|&amount| {
            carried = amount + retention * carried;
            carried.to_bits()
        })
        .collect()
}
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}
fn dark_stretch(zeros: usize) -> Vec<f64> {
    let mut input = vec![1e4];
    input.extend(std::iter::repeat_n(0., zeros));
    input.push(5e4);
    input
}

#[test]
fn finite_input_cannot_produce_infinite_adstock() {
    assert!(geometric_adstock(&[f64::MAX, f64::MAX], 0.5).is_err());
}

#[test]
fn rounded_subnormal_tails_are_returned() {
    let s = f64::from_bits(1);
    assert_eq!(bits(&geometric_adstock(&[s, 0.], 0.5).unwrap()), [1, 0]);
    assert_eq!(bits(&geometric_adstock(&[s, 0.], 0.95).unwrap()), [1, 1]);
}

#[test]
fn the_whole_retention_range_answers() {
    assert_eq!(
        geometric_adstock(&[1., 2., 3.], 1.).unwrap(),
        vec![1., 3., 6.]
    );
    assert_eq!(geometric_adstock(&[1., 0.], 0.99).unwrap(), vec![1., 0.99]);
    assert!(adstock_half_life(1.).is_err());
    assert_eq!(adstock_half_life(0.5).unwrap(), 1.);
    assert_eq!(
        adstock_rows(&[&[1.], &[2.]], &[0.99, 1.]).unwrap(),
        vec![vec![1.], vec![2.]]
    );
}

#[test]
fn dark_stretch_keeps_the_later_exact_value() {
    // 1e4, then 518 or 519 zeros, then 5e4 at retention 0.2. The carry passes through 23 subnormal
    // values (periods 446 to 468) and is zero from period 469, so the last value is exactly 50000.
    for zeros in [518, 519] {
        let input = dark_stretch(zeros);
        let ys = geometric_adstock(&input, 0.2).unwrap();
        assert_eq!(bits(&ys), plain_loop(&input, 0.2), "{zeros}");
        assert_eq!(ys.last().unwrap().to_bits(), 50000_f64.to_bits());
        let subnormal: Vec<usize> = (0..ys.len())
            .filter(|&i| ys[i] > 0. && ys[i] < f64::MIN_POSITIVE)
            .collect();
        assert_eq!(
            (subnormal.len(), subnormal[0], subnormal[22]),
            (23, 446, 468)
        );
        assert_eq!(ys[445..470].iter().position(|v| *v == 0.), Some(24));
    }
}

#[test]
fn carry_that_reaches_zero_then_takes_new_input() {
    // Bits computed independently in CPython floats, which round each operation once with no fused
    // multiply-add.
    let input = [1e-300, 0., 0., 0., 0., 0., 0., 0., 7.];
    let expected = [
        0x01a5_6e1f_c2f8_f359,
        0x00d1_8e3b_9b37_416a,
        0x0007_30d6_7819_e8d3,
        0x0000_002f_201d_49fb,
        0x0000_0000_0134_d761,
        0x0000_0000_0000_07e8,
        0,
        0,
        0x401c_0000_0000_0000,
    ];
    assert_eq!(bits(&geometric_adstock(&input, 1e-4).unwrap()), expected);
    assert_eq!(plain_loop(&input, 1e-4), expected);
}

#[test]
fn carry_can_stop_at_a_small_subnormal_value() {
    // 0.8 * k * 2^-1074 rounds back to k * 2^-1074 for k <= 2, so the decay stops there.
    let mut input = vec![1.];
    input.extend(std::iter::repeat_n(0., 4000));
    let ys = geometric_adstock(&input, 0.8).unwrap();
    assert_eq!(bits(&ys), plain_loop(&input, 0.8));
    // Computed independently in CPython floats: the carry first equals 2 * 2^-1074 at period 3332.
    assert_eq!(ys.iter().position(|v| v.to_bits() == 2), Some(3332));
    assert!(ys[3332..].iter().all(|v| v.to_bits() == 2));
    let s = f64::from_bits(1);
    assert_eq!(
        bits(&geometric_adstock(&[5. * s, 0., 0., 0.], 0.8).unwrap()),
        [5, 4, 3, 2]
    );
}

#[test]
fn overflow_refuses_with_no_partial_values() {
    let input = [1., f64::MAX, f64::MAX, 2.];
    let message = "adstock carryover exceeds the largest finite number";
    assert_eq!(
        geometric_adstock(&input, 0.5).unwrap_err().to_string(),
        message
    );
    assert_eq!(
        geometric_adstock(&input, 1.).unwrap_err().to_string(),
        message
    );
    assert_eq!(
        adstock_rows(&[&[1.; 4], &input], &[0.5, 0.5])
            .unwrap_err()
            .to_string(),
        message
    );
    // An exact sum less than half a unit above the largest finite number rounds back to it and is not
    // overflow. Half a unit above is a tie, and the tie goes to the even neighbour, which is infinity.
    let ulp = f64::MAX - f64::MAX.next_down();
    assert_eq!(
        geometric_adstock(&[f64::MAX, ulp / 4.], 1.).unwrap(),
        vec![f64::MAX, f64::MAX]
    );
    assert_eq!(
        geometric_adstock(&[f64::MAX, 0.], 1.).unwrap(),
        vec![f64::MAX, f64::MAX]
    );
    assert_eq!(
        geometric_adstock(&[f64::MAX, ulp / 2.], 1.)
            .unwrap_err()
            .to_string(),
        message
    );
}

#[test]
fn rows_check_every_row_before_any_arithmetic() {
    let rows: [&[f64]; 2] = [&[f64::MAX, f64::MAX, 0., 0.], &[1.; 4]];
    let retention_error = geometric_adstock(&[1.], 1.5).unwrap_err();
    assert_eq!(
        adstock_rows(&rows, &[0.5, 1.5]).unwrap_err(),
        retention_error
    );
    let late: [&[f64]; 2] = [&[f64::MAX, f64::MAX, 0., 0.], &[1., 1., f64::INFINITY, 1.]];
    assert_eq!(
        adstock_rows(&late, &[0.5, 0.5]).unwrap_err(),
        geometric_adstock(&[f64::INFINITY], 0.5).unwrap_err()
    );
}
