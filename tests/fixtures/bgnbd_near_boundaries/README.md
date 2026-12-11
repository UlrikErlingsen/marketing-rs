# Synthetic near-one boundary regressions

The 153 mathematical inputs reproduce independently checked new answers in a
432-case boundary grid. They span tiny distinguishable rate shapes, the value
one and its next representable neighbor, both near-one band endpoints, b from
1e-8 to 10000, and horizon/base from 1e-12 to 1e8. The complete 432 input grid
is also recorded. A separate 150-case executable range test covers subnormal
and extreme normal time scales and overflow-prone time combinations.

The primary model source is Fader, Hardie and Lee, 2005, Counting Your Customers
the Easy Way, Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.
The input-only producer evaluates the original equation 10 and its independent
Euler-transformed expression. At a=1 it differentiates those expressions.
It imports no Rust code or native outputs. Both formulations use mpmath, so
this is mathematical-formulation independence, not independent software.

Runs at 100 and 140 decimal digits produced identical rounded expected bytes.
The largest equation disagreement was 7.15e-70 and 1.32e-109 respectively.
The fixed comparison allowance is 1e-11 relative, with no absolute slack.
The 432-case contract counts describe retained answers/refusals; refused cases
are not claimed to have nonexistent mathematical answers. No dense-domain or
portable floating-point proof is implied by this finite fixture.

The generator refuses an existing output path. Generate into a new external
file and compare with expected.json. Do not replace expected answers.
The manifest hashes every other fixture file. Its external digest is pinned
by the regression test. Synthetic inputs and original producer/prose are
MIT OR Apache-2.0. The mpmath license notice is retained.
