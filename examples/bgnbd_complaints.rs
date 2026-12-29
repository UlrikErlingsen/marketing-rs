// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! BG/NBD with Customer Complaints (Van Oest & Knox 2011) and Modified BG/NBD
//! (Batislam, Denizel, & Filiztekin 2007; Wagner & Hoppe 2008).
//!
//! Run with: `cargo run --example bgnbd_complaints`

use marketing::bgnbd_complaints::{
    ComplaintHistory, ComplaintParams, MbgNbdHistory, MbgNbdParams, discounted_expected_purchases,
    fit, mbgnbd_predict, predict,
};

fn main() -> Result<(), marketing::Error> {
    println!("=== 1. Effect of a Recent Complaint on Activity & Expected Purchases ===");
    let params = ComplaintParams::new(1.5, 40.0, 0.8, 3.2, 0.25, 12.0, 0.12, 25.0, 4.0, 6.0)?;
    let no_complaint = ComplaintHistory::new(2, 0, 0, false, 20.0, 35.0)?;
    let with_complaint = ComplaintHistory::new(2, 1, 1, true, 20.0, 35.0)?;

    let pred_clean = predict(&params, &no_complaint, 26.0)?;
    let pred_comp = predict(&params, &with_complaint, 26.0)?;
    let dert_clean = discounted_expected_purchases(&params, &no_complaint, None, 0.005)?;
    let dert_comp = discounted_expected_purchases(&params, &with_complaint, None, 0.005)?;

    println!(
        "No complaint:   P(active at T)={:.3}, P(active T+26)={:.3}, E[Y(26)]={:.3}, DERT(inf)={:.3}",
        pred_clean.probability_active_at_t,
        pred_clean.probability_active_at_horizon,
        pred_clean.expected_purchases,
        dert_clean,
    );
    println!(
        "With complaint: P(active at T)={:.3}, P(active T+26)={:.3}, E[Y(26)]={:.3}, DERT(inf)={:.3}",
        pred_comp.probability_active_at_t,
        pred_comp.probability_active_at_horizon,
        pred_comp.expected_purchases,
        dert_comp,
    );

    println!("\n=== 2. MBG/NBD Special Case (Immediate Post-Acquisition Dropout) ===");
    let mbg_p = MbgNbdParams::new(1.2, 30.0, 1.8, 4.5)?;
    let zero_rep = MbgNbdHistory::new(0, 0.0, 30.0)?;
    let freq_rep = MbgNbdHistory::new(3, 18.0, 30.0)?;
    let p0 = mbgnbd_predict(&mbg_p, &zero_rep, 26.0)?;
    let p3 = mbgnbd_predict(&mbg_p, &freq_rep, 26.0)?;
    println!(
        "Zero-repeat customer: P(active at T)={:.3}, E[Y(26)]={:.3}",
        p0.probability_active_at_t, p0.expected_purchases
    );
    println!(
        "3-repeat customer:    P(active at T)={:.3}, E[Y(26)]={:.3}",
        p3.probability_active_at_t, p3.expected_purchases
    );

    println!("\n=== 3. Synthetic Cohort MLE Fit ===");
    // The fit needs customers who show more than one occasion of each kind: two purchases without a complaint, two
    // complaints, and a repeat purchase. Without them it returns an error. With a few hundred customers a parameter can
    // still end at a limit of the search, where it is no estimate.
    let cohort = vec![
        ComplaintHistory::new(0, 0, 0, false, 0.0, 52.0)?.with_weight(120.0)?,
        ComplaintHistory::new(0, 1, 0, true, 0.0, 52.0)?.with_weight(8.0)?,
        ComplaintHistory::new(0, 0, 1, true, 9.0, 52.0)?.with_weight(4.0)?,
        ComplaintHistory::new(1, 0, 0, false, 11.0, 52.0)?.with_weight(34.0)?,
        ComplaintHistory::new(1, 1, 0, true, 14.0, 52.0)?.with_weight(4.0)?,
        ComplaintHistory::new(2, 0, 0, false, 24.0, 52.0)?.with_weight(18.0)?,
        ComplaintHistory::new(2, 0, 2, false, 30.0, 52.0)?.with_weight(3.0)?,
        ComplaintHistory::new(3, 0, 0, false, 31.0, 52.0)?.with_weight(11.0)?,
        ComplaintHistory::new(3, 1, 1, false, 35.0, 52.0)?.with_weight(3.0)?,
        ComplaintHistory::new(5, 0, 0, false, 40.0, 52.0)?.with_weight(8.0)?,
        ComplaintHistory::new(5, 1, 0, false, 42.0, 52.0)?.with_weight(3.0)?,
        ComplaintHistory::new(8, 0, 0, false, 46.0, 52.0)?.with_weight(5.0)?,
        ComplaintHistory::new(8, 2, 1, false, 47.0, 52.0)?.with_weight(2.0)?,
        ComplaintHistory::new(13, 0, 0, false, 49.0, 52.0)?.with_weight(3.0)?,
    ];
    let fitted = fit(&cohort)?;
    println!(
        "Fitted 10-param LL={:.2}, AIC={:.2}, BIC={:.2}, r={:.3}, alpha={:.2}, u_p={:.3}, v_p={:.3}",
        fitted.log_likelihood,
        fitted.aic,
        fitted.bic,
        fitted.params.r,
        fitted.params.alpha,
        fitted.params.u_p,
        fitted.params.v_p,
    );
    Ok(())
}
