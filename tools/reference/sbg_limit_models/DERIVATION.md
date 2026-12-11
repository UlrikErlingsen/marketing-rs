# sBG: the limit models and the rules that decide where the likelihood is highest

Everything below is derived here, unless it says otherwise. The model is that of Peter S. Fader and Bruce G. S.
Hardie (2007), "How to Project Customer Retention", *Journal of Interactive Marketing* 21(1), 76–90,
<https://doi.org/10.1002/dir.20074> (read in the authors' May 2006 working paper): a customer churns at each renewal opportunity with a constant probability
`theta`, so the period of churn `T` is geometric given `theta`, `P(T = t | theta) = theta (1 - theta)^(t-1)` and
`P(T > t | theta) = (1 - theta)^t`; and `theta` has a beta law with shapes `alpha, beta > 0` across customers. The
derivation uses only these two assumptions; no equation of the article is quoted.

## 1. The data and the likelihood

One cohort: survivor counts `s_0 >= s_1 >= ... >= s_n` at equal renewal intervals, `s_0 > 0`, and departures
`d_t = s_(t-1) - s_t`, `t = 1, ..., n`. Write `D = s_0 - s_n` (everyone who left), `X = s_0 + ... + s_(n-1)` (customer
periods at risk) and `E = X - D = s_1 + ... + s_n` (renewals: each survivor of period `t` renewed once in it).

For any law `G` of `theta` on `[0, 1]`, a customer who leaves in period `t` contributes
`P_t = E_G[theta (1 - theta)^(t-1)]` and one still there after period `n` contributes `S_n = E_G[(1 - theta)^n]`, so

    l(G) = sum_(t=1..n) d_t ln P_t + s_n ln S_n,                                   (1)

with `0 ln 0 = 0` (a count of zero adds nothing) and `l(G) = -infinity` when a positive count meets a zero
probability.

**Conditional churn probabilities.** Let `S_t = E_G[(1 - theta)^t]` and, where `S_(t-1) > 0`,
`pi_t = P_t / S_(t-1)`, the probability of leaving in period `t` given that one was there at its start. Then
`P_t = S_(t-1) pi_t` and `S_t = S_(t-1) (1 - pi_t)`, so `S_t = (1 - pi_1) ... (1 - pi_t)`, and collecting the powers
of each `(1 - pi_u)` (they come from every departure after `u` and from the survivors, `d_(u+1) + ... + d_n + s_n = s_u`):

    l(G) = sum_(t=1..n) [ d_t ln pi_t + s_t ln(1 - pi_t) ].                       (2)

Each term is a binomial log likelihood with `s_(t-1) = d_t + s_t` trials. For a beta law,
`P_t / S_(t-1) = B(alpha + 1, beta + t - 1) / B(alpha, beta + t - 1)`, that is

    pi_t = alpha / (alpha + beta + t - 1),                                         (3)

which falls strictly as `t` grows.

**Periods with anyone at risk.** Period `t` has someone at risk when `s_(t-1) > 0`. If the survivors reach zero at
period `k < n` (`s_k = 0`), every later count and departure is zero, so (1) and (2) are those of `s_0, ..., s_k`: the
cohort has `k` periods with anyone at risk, whatever the length of the input. When no count is zero it has `n`.

## 2. The limit models, and why there are no others

Write a beta law by its mean and size, `mu = alpha / (alpha + beta)` and `nu = alpha + beta`. Its moments are

    m_j = E[theta^j] = prod_(i=0..j-1) (mu nu + i) / (nu + i).                     (4)

`P_t` and `S_n` in (1) are polynomials in `theta` of degree at most `n`, so `l` is a function of `(m_1, ..., m_n)`;
it is continuous there into `[-infinity, 0]`, because each `ln` is continuous into `[-infinity, 0]` on `[0, 1]` and
every count is nonnegative.

Take any sequence of shapes that leaves every compact set of `(0, infinity)^2`. Some subsequence has `mu -> m` in
`[0, 1]` and `nu -> nu*` in `[0, infinity]`. Then, from (4):

| Case | Limit of `m_j` | The law with those moments | Limit model |
|---|---|---|---|
| `nu* = infinity`, `0 < m < 1` | `m^j` (each factor tends to `m`) | `theta = m` for everyone | common churn, `p = m` |
| `nu* = 0`, `0 < m < 1` | `m` (the factor `i = 0` tends to `m`, the others to 1) | `theta = 1` for a share `m`, `theta = 0` for the rest | polarized churn, share `m` |
| `m = 0` (any `nu*`) | `0` | `theta = 0` | no churn |
| `m = 1` (any `nu*`) | `1` | `theta = 1` | churn at once |
| `0 < nu* < infinity` | | then `alpha = mu nu` or `beta = (1 - mu) nu` must tend to 0 (the sequence leaves every compact set and `nu` stays bounded away from 0 and infinity), so `m = 0` or `m = 1`, the two rows above | |

For `m = 0`: `m_j <= m_1 = mu -> 0`. For `m = 1`: `1 - m_j <= j (1 - m_1) -> 0`, because
`1 - theta^j <= j (1 - theta)` on `[0, 1]`. The laws named have exactly these moments (a law on `[0, 1]` with
`E[theta (1 - theta)] = m_1 - m_2 = 0` lives on `{0, 1}`), and each is reached by the path named in its row: for
example `alpha = p c`, `beta = (1 - p) c` with `c -> infinity` for common churn, and `alpha = m / c`, `beta =
(1 - m) / c` for polarized churn. Each path can be taken in many ways (no churn also as `beta -> infinity` with `alpha`
fixed, or as `alpha -> 0` with `beta` fixed); every one gives the same limit value of `l`.

So the moment vectors of beta laws, together with those of the four limit models, form a closed and bounded, hence
compact, set of `R^n`, and `l` is continuous on it. **The supremum of the likelihood over all shapes is reached,
either at finite shapes or at one of the four limit models, and the supremum over the boundary is the largest of the
four limit models' maxima.** That is the completeness of the list. The map to the crate's `ModelLimit`:

| Limit model | `ModelLimit` | Parameter |
|---|---|---|
| no churn | `NoDropout` | none |
| common churn | `CommonDropout` | `p`, the churn probability of everyone |
| polarized churn | `PolarizedDropout` | `m`, the share that leaves at the first renewal opportunity |
| churn at once | `ImmediateDropout` | none |

**Nesting.** No churn and churn at once are common churn at `p = 0` and `p = 1`, and polarized churn at `m = 0` and
`m = 1`. Common and polarized churn share only these two laws and are not nested in each other. All four are limits of
the full model. A tie between nested models keeps the one with fewer parameters (no churn or churn at once); the
order no churn, common, polarized, churn at once settles the rest. With exact totals (section 3), common and
polarized churn tie in three cases only:

- `D = 0`: both reduce to no churn, total 0;
- `s_1 = 0`: both reduce to churn at once, total 0;
- two counts (one period with anyone at risk) with `0 < d_1 < s_0`: both are the binomial
  `d_1 ln q + s_1 ln(1 - q)`, highest at `q = d_1 / s_0`, so `p = m` and the totals are equal. The crate forms both
  totals from the same two integers by the same expression, so they are equal bit for bit, and the order keeps
  common churn. Example: `[10, 4]`, `p = m = 0.6`, both totals `-6.730116670092565`.

No other tie occurs. With two or more periods, `d_1 > 0` and `s_1 > 0`, polarized churn needs `s_1 = s_n`; then
`D = d_1` and `E = s_1 + ... + s_n = n s_1`, and common churn's total `h(d_1, n s_1)` is strictly below polarized
churn's `h(d_1, s_1)`, where `h(a, b) = a ln(a / (a + b)) + b ln(b / (a + b))` falls strictly in `b` for `a > 0`
(its derivative in `b` is `ln(b / (a + b)) < 0`).

## 3. The fits of the limit models in closed form

Under each law, by (2) with its conditional probabilities:

- **No churn** (`pi_t = 0`): `l = 0` when `D = 0`, otherwise `-infinity`.
- **Churn at once** (`pi_1 = 1`): `l = 0` when `s_1 = 0`, otherwise `-infinity` (a survivor of period 1 has
  probability zero).
- **Common churn** (`pi_t = p`): `l = D ln p + E ln(1 - p)`; the derivative `D / p - E / (1 - p)` is zero at
  `p = D / (D + E) = D / X`, and `l` is concave in `p`. The maximum is

      D ln(D / X) + E ln(E / X)  =  -( D ln(1 + E / D) + E ln(1 + D / E) ).          (5)

  At `D = 0` it is no churn (`p = 0`, total 0) and at `E = 0` churn at once (`p = 1`, total 0).
- **Polarized churn** (`pi_1 = m`, `pi_t = 0` for `t >= 2`): `l = -infinity` when someone leaves after period 1
  (`d_t > 0` for some `t >= 2`, that is `s_1 > s_n`); otherwise `l = d_1 ln m + s_1 ln(1 - m)`, highest at
  `m = d_1 / s_0` with the total `-( d_1 ln(1 + s_1 / d_1) + s_1 ln(1 + d_1 / s_1) )`.

**Arithmetic.** The crate sums the counts exactly in 128-bit integers (`D`, `X`, `E`, `d_1`, `s_1`), rounds each to
binary64 once, divides once for a parameter (at most `3u` from the exact ratio, `u = 2^-53`), and forms each total as
the right-hand side of (5): two terms of one sign, so nothing cancels, each from one division, one `ln_1p` and one
product. With `ln_1p` within two units in the last place (an assumption about the platform's library, not proven
here), each term is within `7u` and the total within `9u` of the exact value. A count above `2^53` is rounded; for
example `[2^64 - 1, 1, 0]` has `p = 1 - 2^-64`, which rounds to `1`, while its total stays accurate.

## 4. The rules

Steps 4.1 to 4.5 decide the supremum exactly; step 4.6 says what is left.

### 4.1 Nobody leaves, everyone leaves at once

If `D = 0`, by (2), `l = sum_t s_t ln(1 - pi_t) <= 0`, with equality only when
every `pi_t = 0`: under a beta law `pi_1 > 0`, so the supremum `0` is reached only at no churn. If `s_1 = 0`,
`l = s_0 ln pi_1 <= 0`, with equality only at `pi_1 = 1`: churn at once.

### 4.2 One period with anyone at risk: not identified

With two counts and `0 < s_1 < s_0`, `l = d_1 ln mu + s_1 ln(1 - mu)` depends on the shapes only through
`mu = alpha / (alpha + beta)`: every point of the line `mu = d_1 / s_0` is a maximum, and so are common and
polarized churn with `p = m = d_1 / s_0`. The data fix `mu` only. `sbg::fit` needs three counts, so it never sees such
a cohort: a cohort of three or more counts has one period with anyone at risk only when `s_1 = 0`, which 4.1 decides
as churn at once (an identified limit, not a line of maxima). **No input that `sbg::fit` accepts is `NotIdentified`
by this rule.** With two or more periods at risk the likelihood is not a function of `mu` alone: on the line
`mu = c`, `0 < c < 1`, it tends to the polarized value as `nu -> 0` and to the common value as `nu -> infinity`;
where someone leaves after period 1 the first is `-infinity` and the second finite, and otherwise
`S_n -> 1 - c` against `(1 - c)^n < 1 - c` with `s_n = s_1 > 0`. (This does not prove that the maximum of a longer
cohort is a single point; see 4.6.)

### 4.3 Nobody leaves after the first period: polarized churn

If `d_t = 0` for every `t >= 2` and `0 < d_1 < s_0`, then for any beta law, by (2) and (3),
`l = d_1 ln pi_1 + s_1 ln(1 - pi_1) + s_1 sum_(t>=2) ln(1 - pi_t) < d_1 ln pi_1 + s_1 ln(1 - pi_1)`, because
`pi_t > 0` and `s_1 > 0`; the right side is at most the polarized maximum. Common churn is a law with `pi_2 = pi_1`
and is lower by the same argument unless `pi_1 = 0`, which gives `-infinity`. So polarized churn, share `d_1 / s_0`,
is the unique supremum.

### 4.4 The head-rate condition: common churn

Let `p* = D / X` and suppose `0 < D < X`. Write `g_t = d_t - p* s_(t-1)` and `G_k = g_1 + ... + g_k`, so that
`G_n = D - p* X = 0`. `G_k <= 0` says that the share of the customer periods at risk in periods `1..k` that ended in
a departure is at most `p*`:

    (s_0 - s_k) / (s_0 + ... + s_(k-1))  <=  D / X.                                 (6)

**Claim.** If (6) holds for every `k = 1, ..., n - 1`, the cohort has two or more periods with anyone at risk, and
someone leaves after period 1, then common churn at `p*` is higher than every beta law and every other limit model.

*Proof.* Each term `l_t(pi) = d_t ln pi + s_t ln(1 - pi)` of (2) is concave, with
`l_t'(p*) = (d_t - p* s_(t-1)) / (p* (1 - p*)) = g_t / (p* (1 - p*))`. For any law whose conditional probabilities
`pi_1 >= pi_2 >= ...` do not rise (beta laws by (3); common churn; polarized churn `m, 0, 0, ...`),

    l - l(p*)  <=  sum_t l_t'(p*) (pi_t - p*)  =  [ sum_t g_t pi_t ] / (p* (1 - p*)),

since `sum_t g_t = G_n = 0`. Summation by parts gives
`sum_t g_t pi_t = sum_(k=1..n-1) G_k (pi_k - pi_(k+1)) + G_n pi_n <= 0`, because `G_k <= 0`, `pi_k >= pi_(k+1)` and
`G_n = 0`. So `l <= l(p*)`. Equality needs equality in the concavity step for every period with someone at risk
(each `l_t` is then strictly concave), so `pi_1 = pi_2 = p*`: a beta law has `pi_2 < pi_1`, and polarized churn has
`pi_2 = 0 < p*`. No churn and churn at once have `-infinity` here. Laws whose `S_(t-1) = 0` for some `t` with someone
at risk have `-infinity` too. ∎

The condition is checked in integers as `(s_0 - s_k) X <= D (s_0 + ... + s_(k-1))`, with 256-bit products. A cohort
with constant churn shares, `d_t / s_(t-1)` the same in every period with anyone at risk, meets it with equality.

### 4.5 Exactly two periods with anyone at risk

Here `s_1 > 0` and the cohort is `s_0, s_1, s_2` (the last count or the first zero). With `q_0 = d_1 / s_0`,
`q_1 = d_2 / s_1` and, from (3), `pi_1 = alpha / (alpha + beta)`, `pi_2 = alpha / (alpha + beta + 1)`,

    l = d_1 ln pi_1 + s_1 ln(1 - pi_1) + d_2 ln pi_2 + s_2 ln(1 - pi_2).

The map from the shapes to `(pi_1, pi_2)` is one to one from `(0, infinity)^2` onto `0 < pi_2 < pi_1 < 1`, with the
inverse `alpha = pi_1 pi_2 / (pi_1 - pi_2)`, `beta = (1 - pi_1) pi_2 / (pi_1 - pi_2)` (then `alpha + beta =
pi_2 / (pi_1 - pi_2)`; substituting gives back `pi_1` and `pi_2`). Its closure is the triangle
`0 <= pi_2 <= pi_1 <= 1`: the edge `pi_2 = pi_1` is common churn, the edge `pi_2 = 0` polarized churn, the corner
`(0, 0)` no churn, and `pi_1 = 1` churn at once. `l` is a sum of a concave function of `pi_1` and one of `pi_2`, each
highest at `q_0` and `q_1`.

| Data | Decision | Why |
|---|---|---|
| `d_1 = d_2 = 0` | no churn | 4.1 |
| `d_1 > 0`, `d_2 = 0` (`q_1 = 0`) | polarized churn, `m = q_0` | 4.3; `(q_0, 0)` is on the triangle's edge |
| `d_2 > 0`, `q_1 >= q_0` (also `d_1 = 0`, and `q_1 = 1`) | common churn, `p = (d_1 + d_2) / (s_0 + s_1)` | (6) for `k = 1` is `q_0 <= p*`, that is `q_0 <= q_1` (the mediant lies between `q_0` and `q_1`); 4.4 |
| `0 < q_1 < q_0 < 1` | interior maximum at `(q_0, q_1)` | the unconstrained maximum lies inside the triangle; it is the unique maximum, since each binomial term has positive counts on both sides |
| `s_1 = 0` | churn at once (one period at risk) | 4.1 |

At the interior maximum, with `Delta = d_1 s_1 - d_2 s_0 > 0` (the condition `q_1 < q_0`),

    alpha = d_1 d_2 / Delta,   beta = s_1 d_2 / Delta,   alpha + beta = d_2 s_0 / Delta,          (7)

    l = -( d_1 ln(1 + s_1 / d_1) + s_1 ln(1 + d_1 / s_1) + d_2 ln(1 + s_2 / d_2) + s_2 ln(1 + d_2 / s_2) ).

The crate forms the products in 128-bit integers (each is a product of two 64-bit counts), rounds `Delta` and the
numerators once and divides once (at most `3u`). Whether `ln alpha` and `ln beta` lie strictly inside the search box
`(-12, 12)` is decided on these binary64 values, so the decision can differ from the exact one only when `ln alpha` or
`ln beta` lies within about `2e-15` of a wall. The data with `q_1 = q_0` are common churn, not an interior maximum: the
maximum of the full model is approached only as `alpha + beta -> infinity`.

So **every cohort with at most two periods with anyone at risk is decided exactly**, as one of the four limit models,
an interior maximum inside the box, an interior maximum outside the box, or (two counts only) not identified.

The gain of the interior maximum over common churn can be far below the resolution of the totals: the cohort
`[10^6, 500000, 250001]` has an interior maximum inside the box (`ln alpha = 11.7`) that is higher than common churn by
`2.7e-6` on a total of about `-1.04e6`, a relative `2.6e-12`; `[10^9, 5 10^8, 250000001]` gains `2.7e-9` on `-1.04e9`,
below the binary64 rounding of the totals. Only the integer rule tells these apart.

### 4.6 Longer cohorts: the one-sided derivatives, and what stays open

For three or more periods with anyone at risk, 4.1, 4.3 and 4.4 still decide the cohorts they cover. For the rest:

**The path into common churn.** Put `kappa = 1 / (alpha + beta)` and keep `alpha / (alpha + beta) = p`; by (3),
`pi_t = p / (1 + (t - 1) kappa)`, which is analytic in `kappa` near 0. Differentiating (2) at `kappa = 0`, with
`d pi_t / d kappa = -(t - 1) p`,

    dl/dkappa (0) = sum_t (t - 1) ( p s_t / (1 - p) - d_t ).

At `p = p*`, `p* / (1 - p*) = D / E`, so

    dl/dkappa (0) = (D S_1 - E S_2) / E,    S_1 = sum_t (t - 1) s_t,   S_2 = sum_t (t - 1) d_t,      (8)

and, by summation by parts, this equals `(G_1 + ... + G_(n-1)) / (1 - p*)`. Its sign is decided in integers. When it
is positive, beta laws near common churn are higher than common churn; and if also someone leaves after period 1 and
`s_1 > 0`, polarized churn, no churn and churn at once are `-infinity`, and common churn at any other `p` is lower
than at `p*`. By section 2 the supremum is then reached at finite shapes: **a finite maximum exists**, higher than
every limit model. Its location has no closed form here, and it can lie outside the search box. In the search's
coordinates `u = ln(alpha + beta) = -ln kappa`, `dl/du = -kappa dl/dkappa`, which tends to 0: along the ridge into
common churn the slope in the log parameters vanishes like `1 / (alpha + beta)`.

**Not decided.** When (8) is negative or zero and (6) fails for some `k`, the rules decide nothing. Where (8) is
negative, common churn is a local maximum of the closure: in the coordinates `(p, kappa)`, `kappa >= 0`, the
derivative in `p` is zero at `p*` with a negative second derivative, and the derivative in `kappa` is negative.
Where (8) is zero, these first-order terms do not decide even that. In either case **a beta law further away can be
higher than common churn**, and then the likelihood has two local maxima: the limit at common churn and a higher
point at finite shapes. The key holds three such cohorts, decided "not decided"; for each, the generator records
the local maximum that Newton's method reaches at 150 digits from the best point of its grid, with a negative
definite Hessian, and `sweep.py`'s binary64 search finds the same gain:

| Cohort | (8) | Common churn's total | Local maximum, `ln alpha`, `ln beta` | Its total | Gain |
|---|---|---|---|---|---|
| `[5, 2, 2, 2, 2, 2, 0]` | `0` | `-9.5477125244221923` | `0.509059`, `0.640345` | `-9.5190060032689810` | `0.0287065` |
| `[3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1]` | `-9/19` | `-6.6043362269096236` | `-0.950435`, `0.199353` | `-6.5890357206823929` | `0.0153005` |
| `[24, 23 (ten times), 22]`, monthly | `-5/126` | `-11.680479408709728` | `-3.741715`, `-0.374671` | `-11.496019143885757` | `0.184460` |

So "not decided" does not mean common churn, and a search that ends on the path into common churn has not shown
that common churn is the supremum. `sweep.py gap` draws cohorts of this class (three to seven periods, churn shares
drawn per period from a short list) and searches the full model on each; on its recorded run (README) it found no
beta law above common churn on 1,000 such cohorts. That is an observation on that sample only; the cohorts above
show that the class holds both outcomes. Neither is it proven that the maximum of a longer cohort is a single
point.

**The other paths.** Along `alpha + beta = nu -> 0` with `alpha / (alpha + beta) = m`, `pi_1 = m` and
`pi_t = m nu / (nu + t - 1)` for `t >= 2`. Where someone leaves after period 1, `l -> -infinity` like `d_t ln nu`.
Otherwise

    dl/dnu (0) = -m sum_(t>=2) s_t / (t - 1)  < 0,

so `l` rises toward polarized churn, as 4.3 says. Along `alpha -> 0` with `beta` fixed, `l -> -infinity` when `D > 0`;
when `D = 0`, `dl/dalpha (0) = -s_0 sum_(t=1..n) 1 / (beta + t - 1) < 0`. Along `beta -> 0` with `alpha` fixed,
`l -> -infinity` when `s_1 > 0`; when `s_1 = 0`, `l = s_0 ln(alpha / (alpha + beta))` and `dl/dbeta (0) = -s_0 /
alpha < 0`.

## 5. Summary of the rules as the crate applies them

`supremum` in `src/sbg/limits.rs`, in order:

1. `D = 0`: no churn.
2. `s_1 = 0`: churn at once.
3. Two counts (one period at risk) and `0 < d_1 < s_0`: not identified, `mu = d_1 / s_0`.
4. `s_1 = s_n` (nobody leaves after period 1): polarized churn.
5. (6) for every `k`: common churn.
6. Exactly two periods with anyone at risk: the interior maximum (7), inside or outside the box.
7. (8) positive: a finite maximum exists.
8. Otherwise: not decided.

Rules 1 to 6 decide every cohort with at most two periods with anyone at risk.
