# Synthetic BG/NBD low-shape references

These 245 invented inputs contain zero-repeat histories with r at most one and
near-one dropout shape. Five inputs reproduce a reported long-horizon refusal;
the others vary rate shape, dropout shapes and horizon ratio. The five take one
draw of a seeded pseudo-random sample of log-uniform parameters, rounded to four
significant digits: r = 0.1704, alpha = 5.92, a = 1.012, b = 7.727, T = 2.383.
They are not a fit to any data. Each JSON float is
interpreted at its exact binary64 rational value.

The primary model source is Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee,
2005, Counting Your Customers the Easy Way, Marketing Science 24(2), 275-284,
DOI 10.1287/mksc.1040.0098. The generator evaluates the active posterior integral
and equation 10 separately. It imports no Rust code, native outputs or existing
answer keys. At a=1 it evaluates the analytic expression by differentiation.

Independent runs at 60 and 90 decimal digits produced byte-identical rounded
JSON answers. The largest relative difference between the integral and analytic
expression was 9.53e-52 at 60 digits and 3.37e-81 at 90 digits. The expected file
retains both rounded equation values. The target comparison uses relative error
at most 1e-11, without an absolute allowance; expected values are never replaced.

Run the generator with its --precision and --output arguments in a separate
output path. It refuses to overwrite answers. The manifest hashes all other
bundle files. Its external digest is pinned by the regression test. Original
inputs, generator and prose are MIT OR Apache-2.0; the mpmath notice remains.
