# Primary Sources

See [Checks on the new methods in 0.4.0](CHECKS.md) for the results compared
with published work and outside packages.

Module-level primary references for the models and statistical procedures in `marketing` (elementary definitions such as `cost_metrics` have no single primary paper, and low-level numerical or algorithmic helpers cited inside individual modules appear in those modules' rustdoc). See the modules' rustdoc (`cargo doc --open`) for implementation conventions, stopping rules and numerical limits.

A citation marked **(not opened)** gives bibliographic information only.
The formulas and conventions in the documentation describe the calculations in this crate.
A method is sometimes called by its usual name, such as Firth-type penalized likelihood or the
Kish effective sample size. The name identifies the method. It says nothing about what the work
it is named after contains.

**Open comparison (row 25).** For `bass::adjust_purchase_intent` and
`bass::estimate_trial_potential`, the full text of Jamieson and Bass (1989)
was not found (not opened). No outside package or published worked example
was found for this check. The tests check the arithmetic with synthetic inputs.

## Data Preparation & Descriptive Segmentation

- **`clv_prep`:**
  - H. Hinnant (2021), [*chrono-Compatible Low-Level Date Algorithms*](https://howardhinnant.github.io/date_algorithms.html) (author technical note, page dated 2021-09-01, not peer reviewed; proleptic Gregorian `days_from_civil` and `civil_from_days` epoch-day conversions anchored at `1970-01-01 = 0`).
  - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "'Counting Your Customers' the Easy Way: An Alternative to the Pareto/NBD Model," *Marketing Science* 24(2), 275–284. [DOI: 10.1287/mksc.1040.0098](https://doi.org/10.1287/mksc.1040.0098).
  - P. S. Fader, B. G. S. Hardie, and J. Shang (2010), "Customer-Base Analysis in a Discrete-Time Noncontractual Setting," *Marketing Science* 29(6), 1086–1108. [DOI: 10.1287/mksc.1100.0580](https://doi.org/10.1287/mksc.1100.0580).
  - P. S. Fader and B. G. S. Hardie (2007), "How to Project Customer Retention," *Journal of Interactive Marketing* 21(1), 76–90. [DOI: 10.1002/dir.20074](https://doi.org/10.1002/dir.20074).
- **`rfm`:**
  - J. R. Bult and T. Wansbeek (1995), "Optimal Selection for Direct Mail," *Marketing Science* 14(4), 378–394. [DOI: 10.1287/mksc.14.4.378](https://doi.org/10.1287/mksc.14.4.378) (not opened). The band, tie and missing-value rules are crate conventions.
- **`clustering`:**
  - J. MacQueen (1967), "Some Methods for Classification and Analysis of Multivariate Observations," *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, Vol. 1, 281–297.
  - S. P. Lloyd (1982), "Least Squares Quantization in PCM," *IEEE Transactions on Information Theory* 28(2), 129–137. [DOI: 10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489).
  - D. Arthur and S. Vassilvitskii (2007), "k-means++: The Advantages of Careful Seeding," *Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, 1027–1035.
  - J. H. Ward Jr. (1963), "Hierarchical Grouping to Optimize an Objective Function," *Journal of the American Statistical Association* 58(301), 236–244. [DOI: 10.1080/01621459.1963.10500845](https://doi.org/10.1080/01621459.1963.10500845) (not opened).
  - G. N. Lance and W. T. Williams (1967), "A General Theory of Classificatory Sorting Strategies: 1. Hierarchical Systems," *The Computer Journal* 9(4), 373–380. [DOI: 10.1093/comjnl/9.4.373](https://doi.org/10.1093/comjnl/9.4.373) (not opened).
  - P. J. Rousseeuw (1987), "Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis," *Journal of Computational and Applied Mathematics* 20, 53–65. [DOI: 10.1016/0377-0427(87)90125-7](https://doi.org/10.1016/0377-0427(87)90125-7).
- **`positioning`:**
  - K. R. Gabriel (1971), "The Biplot Graphic Display of Matrices with Application to Principal Component Analysis," *Biometrika* 58(3), 453–467. [DOI: 10.1093/biomet/58.3.453](https://doi.org/10.1093/biomet/58.3.453) (not opened).
  - I. T. Jolliffe (2002), *Principal Component Analysis*, 2nd ed., Springer. [DOI: 10.1007/b98835](https://doi.org/10.1007/b98835) (not opened).
  - J. D. Carroll (1972), "Individual Differences and Multidimensional Scaling," in R. N. Shepard, A. K. Romney, and S. B. Nerlove (eds.), *Multidimensional Scaling*, Vol. 1, Seminar Press (not opened).

## Customer Lifetime Value & Retention Models

- **`clv` and `clv_extended`:**
  - S. Gupta and D. R. Lehmann (2003), "Customers as Assets," *Journal of Interactive Marketing* 17(1), 9–24. [DOI: 10.1002/dir.10045](https://doi.org/10.1002/dir.10045).
  - S. Gupta, D. R. Lehmann, and J. A. Stuart (2004), "Valuing Customers," *Journal of Marketing Research* 41(1), 7–18. [DOI: 10.1509/jmkr.41.1.7.25084](https://doi.org/10.1509/jmkr.41.1.7.25084) (read in the authors' version of February 2003).
  - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "RFM and CLV: Using Iso-Value Curves for Customer Base Analysis," *Journal of Marketing Research* 42(4), 415–430. [DOI: 10.1509/jmkr.2005.42.4.415](https://doi.org/10.1509/jmkr.2005.42.4.415).
  - H. Takahasi and M. Mori (1973/1974), "Double Exponential Formulas for Numerical Integration," *Publications of the Research Institute for Mathematical Sciences* 9(3), 721–741 (volume dated 1973, issued 1974). [DOI: 10.2977/prims/1195192451](https://doi.org/10.2977/prims/1195192451) (not opened).
- **`bgnbd`:**
  - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "'Counting Your Customers' the Easy Way: An Alternative to the Pareto/NBD Model," *Marketing Science* 24(2), 275–284. [DOI: 10.1287/mksc.1040.0098](https://doi.org/10.1287/mksc.1040.0098).
- **`bgnbd_complaints`:**
  - R. van Oest and G. Knox (2011), "Extending the BG/NBD: A simple model of purchases and complaints," *International Journal of Research in Marketing* 28(1), 30–37. [DOI: 10.1016/j.ijresmar.2010.11.001](https://doi.org/10.1016/j.ijresmar.2010.11.001); Erratum, *IJRM* 28(3), 280. [DOI: 10.1016/j.ijresmar.2011.08.001](https://doi.org/10.1016/j.ijresmar.2011.08.001).
  - E. P. Batislam, M. Denizel, and A. Filiztekin (2007), "Empirical validation and comparison of models for customer base analysis," *International Journal of Research in Marketing* 24(3), 201–209. [DOI: 10.1016/j.ijresmar.2006.12.005](https://doi.org/10.1016/j.ijresmar.2006.12.005) (not opened).
  - U. Wagner and D. Hoppe (2008), "Erratum on the MBG/NBD model," *International Journal of Research in Marketing* 25(3), 225–226. [DOI: 10.1016/j.ijresmar.2008.06.003](https://doi.org/10.1016/j.ijresmar.2008.06.003) (not opened).
  - G. H. Golub and J. H. Welsch (1969), "Calculation of Gauss quadrature rules," *Mathematics of Computation* 23(106), 221–230. [DOI: 10.1090/S0025-5718-69-99647-1](https://doi.org/10.1090/S0025-5718-69-99647-1) (not opened).
  - H. Takahasi and M. Mori (1973/1974), "Double Exponential Formulas for Numerical Integration," *Publications of the Research Institute for Mathematical Sciences* 9(3), 721–741 (volume dated 1973, issued 1974). [DOI: 10.2977/prims/1195192451](https://doi.org/10.2977/prims/1195192451) (not opened).
- **`pareto_nbd`:**
  - D. C. Schmittlein, D. G. Morrison, and R. Colombo (1987), "Counting Your Customers: Who-Are They and What Will They Do Next?," *Management Science* 33(1), 1–24. [DOI: 10.1287/mnsc.33.1.1](https://doi.org/10.1287/mnsc.33.1.1) (not opened).
  - P. S. Fader and B. G. S. Hardie (2005), ["A Note on Deriving the Pareto/NBD Model and Related Expressions"](https://brucehardie.com/notes/009/pareto_nbd_derivations_2005-11-05.pdf) (authors' technical note, not peer reviewed).
  - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), *Journal of Marketing Research* 42(4), 415–430. [DOI: 10.1509/jmkr.2005.42.4.415](https://doi.org/10.1509/jmkr.2005.42.4.415).
- **`bgcnbdk`:**
  - T. Reutterer, M. Platzer, and N. Schröder (2021), "Leveraging Purchase Regularity for Predicting Customer Behavior the Easy Way," *International Journal of Research in Marketing* 38(1), 194–215. [DOI: 10.1016/j.ijresmar.2020.09.002](https://doi.org/10.1016/j.ijresmar.2020.09.002).
  - M. Platzer and T. Reutterer (2016), "Ticking Away the Moments: Timing Regularity Helps to Better Predict Customer Activity," *Marketing Science* 35(5), 779–799. [DOI: 10.1287/mksc.2015.0963](https://doi.org/10.1287/mksc.2015.0963) (not opened).
- **`bgbb`:**
  - P. S. Fader, B. G. S. Hardie, and J. Shang (2010), "Customer-Base Analysis in a Discrete-Time Noncontractual Setting," *Marketing Science* 29(6), 1086–1108. [DOI: 10.1287/mksc.1100.0580](https://doi.org/10.1287/mksc.1100.0580).
  - F. W. J. Olver et al., eds., *NIST Digital Library of Mathematical Functions*, [5.11.1](https://dlmf.nist.gov/5.11#E1) (Stirling's series), [15.6.1](https://dlmf.nist.gov/15.6#E1) (Euler's integral for the normalized hypergeometric function), [15.2.1 and 15.2.2](https://dlmf.nist.gov/15.2) (conversion to the ordinary hypergeometric function), and [15.8.4](https://dlmf.nist.gov/15.8#E4) (linear transformation in `1 - z` used by the reference key generator).
  - S. E. Notaris (2016), "Gauss–Kronrod quadrature formulae — a survey of fifty years of research," *Electronic Transactions on Numerical Analysis* 45, 371–404 (7/15-point Gauss–Kronrod Legendre quadrature). It surveys work by A. S. Kronrod (1964/1965, not opened) and by R. Piessens et al. (1983, listed below, not opened).
  - T. J. Dekker (1971), "A Floating-Point Technique for Extending the Available Precision," *Numerische Mathematik* 18(3), 224–242. [DOI: 10.1007/BF01397083](https://doi.org/10.1007/BF01397083).
  - D. E. Knuth (1997), *The Art of Computer Programming, Volume 2: Seminumerical Algorithms*, 3rd ed., Addison-Wesley (not opened).
  - J. R. Shewchuk (1997), "Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates," *Discrete & Computational Geometry* 18(3), 305–363. [DOI: 10.1007/PL00009321](https://doi.org/10.1007/PL00009321).
  - M. Joldes, J.-M. Muller, and V. Popescu (2017), "Tight and Rigorous Error Bounds for Basic Building Blocks of Double-Word Arithmetic," *ACM Transactions on Mathematical Software* 44(2), Article 15. [DOI: 10.1145/3121432](https://doi.org/10.1145/3121432) (not opened).
  - R. Piessens, E. de Doncker-Kapenga, C. W. Überhuber, and D. K. Kahaner (1983), *QUADPACK: A Subroutine Package for Automatic Integration*, Springer. [DOI: 10.1007/978-3-642-61786-7](https://doi.org/10.1007/978-3-642-61786-7) (not opened).
- **`sbg`:**
  - P. S. Fader and B. G. S. Hardie (2007), "How to Project Customer Retention," *Journal of Interactive Marketing* 21(1), 76–90. [DOI: 10.1002/dir.20074](https://doi.org/10.1002/dir.20074).
  - P. S. Fader and B. G. S. Hardie (2010), "Customer-Base Valuation in a Contractual Setting: The Perils of Ignoring Heterogeneity," *Marketing Science* 29(1), 85–93. [DOI: 10.1287/mksc.1080.0482](https://doi.org/10.1287/mksc.1080.0482), and its [authors' technical appendix](https://www.brucehardie.com/notes/020/) (not peer reviewed).
  - P. S. Fader, B. G. S. Hardie, Y. Liu, J. Davin, and T. Steenburgh (2018), "'How to Project Customer Retention' Revisited: The Role of Duration Dependence," *Journal of Interactive Marketing* 43, 1–16. [DOI: 10.1016/j.intmar.2018.01.002](https://doi.org/10.1016/j.intmar.2018.01.002) (not opened).
  - S. G. Self and K.-Y. Liang (1987), "Asymptotic Properties of Maximum Likelihood Estimators and Likelihood Ratio Tests Under Nonstandard Conditions," *Journal of the American Statistical Association* 82(398), 605–610. [DOI: 10.1080/01621459.1987.10478472](https://doi.org/10.1080/01621459.1987.10478472).
  - J. R. Shewchuk (1997), "Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates," *Discrete & Computational Geometry* 18(3), 305–363. [DOI: 10.1007/PL00009321](https://doi.org/10.1007/PL00009321).
- **`exponential_gamma`:**
  - D. G. Morrison (1978), "On Linearly Increasing Mean Residual Lifetimes," *Journal of Applied Probability* 15(3), 617–620. [DOI: 10.2307/3213124](https://doi.org/10.2307/3213124).
  - D. G. Morrison and D. C. Schmittlein (1980), "Jobs, Strikes, and Wars: Probability Models for Duration," *Organizational Behavior and Human Performance* 25(2), 224–251. [DOI: 10.1016/0030-5073(80)90065-3](https://doi.org/10.1016/0030-5073(80)90065-3).
  - M. G. Dekimpe and D. G. Morrison (1991), "A Modeling Framework for Analyzing Retail Store Durations," *Journal of Retailing* 67(1), 68–92.
  - B. G. S. Hardie, P. S. Fader, and M. Wisniewski (1998), "An Empirical Comparison of New Product Trial Forecasting Models," *Journal of Forecasting* 17, 209–229. DOI `10.1002/(SICI)1099-131X(199806/07)17:3/4<209::AID-FOR694>3.0.CO;2-3`.
  - P. S. Fader and B. G. S. Hardie (2009), "Probability Models for Customer-Base Analysis," *Journal of Interactive Marketing* 23(1), 61–69. [DOI: 10.1016/j.intmar.2008.11.003](https://doi.org/10.1016/j.intmar.2008.11.003).
  - F. W. J. Olver et al., eds., *NIST Digital Library of Mathematical Functions*, [dlmf.nist.gov](https://dlmf.nist.gov/) (Release 1.2.8, sections 5.7.3, 8.19.8, 8.19.10, 8.19.16, 8.19.17).
- **`gamma_gamma`:**
  - R. Colombo and W. Jiang (1999), "A stochastic RFM model," *Journal of Interactive Marketing* 13(3), 2–12. DOI `10.1002/(SICI)1520-6653(199922)13:3<2::AID-DIR1>3.0.CO;2-H` (not opened).
  - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), *Journal of Marketing Research* 42(4), 415–430. [DOI: 10.1509/jmkr.2005.42.4.415](https://doi.org/10.1509/jmkr.2005.42.4.415).
  - P. S. Fader and B. G. S. Hardie (2013), ["The Gamma-Gamma Model of Monetary Value"](https://www.brucehardie.com/notes/025/gamma_gamma.pdf) (authors' technical note, not peer reviewed).
- **`markov`:**
  - P. E. Pfeifer and R. L. Carraway (2000), "Modeling Customer Relationships as Markov Chains," *Journal of Interactive Marketing* 14(2), 43–55. DOI `10.1002/(SICI)1520-6653(200021)14:2<43::AID-DIR4>3.0.CO;2-H`.
  - S. Gupta, D. R. Lehmann, and J. A. Stuart (2004), "Valuing Customers," *Journal of Marketing Research* 41(1), 7–18. [DOI: 10.1509/jmkr.41.1.7.25084](https://doi.org/10.1509/jmkr.41.1.7.25084) (read in the authors' version of February 2003).
  - R. T. Rust, K. N. Lemon, and V. A. Zeithaml (2004), "Return on Marketing: Using Customer Equity to Focus Marketing Strategy," *Journal of Marketing* 68(1), 109–127. [DOI: 10.1509/jmkg.68.1.109.24030](https://doi.org/10.1509/jmkg.68.1.109.24030) (not opened).
  - N. J. Higham (1988), "FORTRAN codes for estimating the one-norm of a real or complex matrix, with applications to condition estimation," *ACM Transactions on Mathematical Software* 14(4), 381–396. [DOI: 10.1145/50063.214386](https://doi.org/10.1145/50063.214386). The estimator here is a variant of its Algorithm 4.1 with slightly different stopping tests.

## Financial Valuation & Campaign Efficiency

- **`customer_equity`:**
  - R. C. Blattberg and J. Deighton (1996), "Manage Marketing by the Customer Equity Test," *Harvard Business Review* 74(4), 136–144 (not opened).
  - P. D. Berger and N. Nasr (1998), "Customer Lifetime Value: Marketing Models and Applications," *Journal of Interactive Marketing* 12(1), 17–30. DOI `10.1002/(SICI)1520-6653(199824)12:1<17::AID-DIR3>3.0.CO;2-K` (not opened).
  - P. D. Berger and N. Nasr-Bechwati (2001), "The Allocation of Promotion Budget to Maximize Customer Equity," *Omega* 29(1), 49–61. [DOI: 10.1016/S0305-0483(00)00023-2](https://doi.org/10.1016/S0305-0483(00)00023-2) (not opened).
  - S. Gupta and D. R. Lehmann (2003), "Customers as Assets," *Journal of Interactive Marketing* 17(1), 9–24. [DOI: 10.1002/dir.10045](https://doi.org/10.1002/dir.10045).
  - R. T. Rust, K. N. Lemon, and V. A. Zeithaml (2004), "Return on Marketing: Using Customer Equity to Focus Marketing Strategy," *Journal of Marketing* 68(1), 109–127. [DOI: 10.1509/jmkg.68.1.109.24030](https://doi.org/10.1509/jmkg.68.1.109.24030) (not opened).
  - P. E. Pfeifer (2005), "The optimal ratio of acquisition and retention costs," *Journal of Targeting, Measurement and Analysis for Marketing* 13(2), 179–188. [DOI: 10.1057/palgrave.jt.5740142](https://doi.org/10.1057/palgrave.jt.5740142).
  - W. Reinartz, J. S. Thomas, and V. Kumar (2005), "Balancing Acquisition and Retention Resources to Maximize Customer Profitability," *Journal of Marketing* 69(1), 63–79. [DOI: 10.1509/jmkg.69.1.63.55511](https://doi.org/10.1509/jmkg.69.1.63.55511) (not opened).
- **`projections`:**
  - I. Fisher (1930), *The Theory of Interest*, Macmillan, New York (not opened).
  - M. J. Gordon and E. Shapiro (1956), "Capital Equipment Analysis: The Required Rate of Profit," *Management Science* 3(1), 102–110. [DOI: 10.1287/mnsc.3.1.102](https://doi.org/10.1287/mnsc.3.1.102) (not opened).
  - R. A. Brealey, S. C. Myers, and F. Allen (2020), *Principles of Corporate Finance*, 13th ed., McGraw-Hill (not opened).
  - S. Gupta, D. R. Lehmann, and J. A. Stuart (2004), *Journal of Marketing Research* 41(1), 7–18. [DOI: 10.1509/jmkr.41.1.7.25084](https://doi.org/10.1509/jmkr.41.1.7.25084) (read in the authors' version of February 2003).
  - D. M. McCarthy, P. S. Fader, and B. G. S. Hardie (2017), "Valuing Subscription-Based Businesses Using Publicly Disclosed Customer Data," *Journal of Marketing* 81(1), 17–35. [DOI: 10.1509/jm.15.0519](https://doi.org/10.1509/jm.15.0519).
- **`cost_metrics`:** Standard definitions (CPM, CPC, cost per redemption, ROAS), stated without a published source.

## Pricing, Product Design, Diffusion & Spatial Competition

- **`pricing`:**
  - A. P. Lerner (1934), "The Concept of Monopoly and the Measurement of Monopoly Power," *The Review of Economic Studies* 1(3), 157–175. [DOI: 10.2307/2967480](https://doi.org/10.2307/2967480) (not opened).
  - A. Gabor and C. W. J. Granger (1966), "Price as an Indicator of Quality: Report on an Enquiry," *Economica* 33(129), 43–70. [DOI: 10.2307/2552272](https://doi.org/10.2307/2552272) (not opened).
  - P. H. van Westendorp (1976), "NSS-Price Sensitivity Meter (PSM): A New Approach to Study Consumer Perception of Price," *Proceedings of the ESOMAR 29th Congress*, Venice, 139–167 (not opened).
- **`bundling`:**
  - W. J. Adams and J. L. Yellen (1976), "Commodity Bundling and the Burden of Monopoly," *Quarterly Journal of Economics* 90(3), 475–498. [DOI: 10.2307/1886045](https://doi.org/10.2307/1886045).
  - R. H. Thaler (1985), "Mental Accounting and Consumer Choice," *Marketing Science* 4(3), 199–214. [DOI: 10.1287/mksc.4.3.199](https://doi.org/10.1287/mksc.4.3.199) (not opened).
  - R. H. Thaler (2008), "Mental Accounting and Consumer Choice," *Marketing Science* 27(1), 15–25. [DOI: 10.1287/mksc.1070.0330](https://doi.org/10.1287/mksc.1070.0330) (not opened).
  - A. Tversky and D. Kahneman (1991), "Loss Aversion in Riskless Choice: A Reference-Dependent Model," *Quarterly Journal of Economics* 106(4), 1039–1061. [DOI: 10.2307/2937956](https://doi.org/10.2307/2937956) (not opened).
  - M. S. Yadav and K. B. Monroe (1993), "How Buyers Perceive Savings in a Bundle Price," *Journal of Marketing Research* 30(3), 350–358. [DOI: 10.2307/3172886](https://doi.org/10.2307/3172886) (not opened).
  - G. Kalyanaram and R. S. Winer (1995), "Empirical Generalizations from Reference Price Research," *Marketing Science* 14(3_supplement), G161–G169. [DOI: 10.1287/mksc.14.3.G161](https://doi.org/10.1287/mksc.14.3.G161) (not opened).
- **`conjoint`:**
  - P. E. Green and V. R. Rao (1971), "Conjoint Measurement for Quantifying Judgmental Data," *Journal of Marketing Research* 8(3), 355–363. [DOI: 10.1177/002224377100800312](https://doi.org/10.1177/002224377100800312).
  - P. E. Green and V. Srinivasan (1978), "Conjoint Analysis in Consumer Research: Issues and Outlook," *Journal of Consumer Research* 5(2), 103–123. [DOI: 10.1086/208721](https://doi.org/10.1086/208721).
  - P. E. Green and V. Srinivasan (1990), "Conjoint Analysis in Marketing: New Developments with Implications for Research and Practice," *Journal of Marketing* 54(4), 3–19. [DOI: 10.1177/002224299005400402](https://doi.org/10.1177/002224299005400402).
- **`bass`:**
  - F. M. Bass (1969), "A New Product Growth for Model Consumer Durables," *Management Science* 15(5), 215–227. [DOI: 10.1287/mnsc.15.5.215](https://doi.org/10.1287/mnsc.15.5.215).
  - V. Srinivasan and C. H. Mason (1986), "Nonlinear Least Squares Estimation of New Product Diffusion Models," *Marketing Science* 5(2), 169–178. [DOI: 10.1287/mksc.5.2.169](https://doi.org/10.1287/mksc.5.2.169).
  - L. F. Jamieson and F. M. Bass (1989), "Adjusting Stated Intention Measures to Predict Trial Purchase of New Products: A Comparison of Models and Methods," *Journal of Marketing Research* 26(3), 336–345. [DOI: 10.1177/002224378902600307](https://doi.org/10.1177/002224378902600307) (not opened).
- **`reach`:**
  - D. L. Huff (1964), "Defining and Estimating a Trading Area," *Journal of Marketing* 28(3), 34–38. [DOI: 10.2307/1249154](https://doi.org/10.2307/1249154) (not opened).
  - M. Nakanishi and L. G. Cooper (1974), "Parameter Estimation for a Multiplicative Competitive Interaction Model: Least Squares Approach," *Journal of Marketing Research* 11(3), 303–311. [DOI: 10.2307/3151146](https://doi.org/10.2307/3151146) (not opened).
  - G. J. Goodhardt, A. S. C. Ehrenberg, and C. Chatfield (1984), "The Dirichlet: A Comprehensive Model of Buying Behaviour," *Journal of the Royal Statistical Society: Series A (General)* 147(5), 621–655. [DOI: 10.2307/2981696](https://doi.org/10.2307/2981696) (not opened).

## Attribution, Media Response & Budget Allocation

- **`adstock`:**
  - D. G. Clarke (1976), "Econometric measurement of the duration of advertising effect on sales," *Journal of Marketing Research* 13(4), 345–357. [DOI: 10.1177/002224377601300404](https://doi.org/10.1177/002224377601300404).
- **`allocation`:**
  - J. D. C. Little (1970), "Models and Managers: The Concept of a Decision Calculus," *Management Science* 16(8), B466–B485. [DOI: 10.1287/mnsc.16.8.B466](https://doi.org/10.1287/mnsc.16.8.B466) (read in the Massachusetts Institute of Technology working paper 403-69 of June 1969; the ADBUDG curve is its equation (1) on page 13).
  - A. V. Hill (1910), "The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves," *Journal of Physiology* 40(Suppl), iv–vii (not opened).
  - L. M. Lodish (1971), "CALLPLAN: An Interactive Salesman's Call Planning System," *Management Science* 18(4), P25–P40. [DOI: 10.1287/mnsc.18.4.P25](https://doi.org/10.1287/mnsc.18.4.P25) (not opened).
  - L. M. Lodish (1980), "A User-Oriented Model for Sales Force Size, Product, and Market Allocation Decisions," *Journal of Marketing* 44(3), 70–78. [DOI: 10.2307/1251113](https://doi.org/10.2307/1251113) (not opened).
- **`attribution`:**
  - L. S. Shapley (1953), "A Value for *n*-Person Games," in H. W. Kuhn and A. W. Tucker (eds.), *Contributions to the Theory of Games*, Vol. II, Annals of Mathematics Studies 28, Princeton University Press.
  - E. Anderl, I. Becker, F. von Wangenheim, and J. H. Schumann (2016), "Mapping the customer journey: Lessons learned from graph-based online attribution modeling," *International Journal of Research in Marketing* 33(3), 457–474. [DOI: 10.1016/j.ijresmar.2016.03.001](https://doi.org/10.1016/j.ijresmar.2016.03.001) (not opened).

## Experimentation, Decision Analysis, Funnels & Targeting

- **`experiment`:**
  - E. B. Wilson (1927), "Probable Inference, the Law of Succession, and Statistical Inference," *Journal of the American Statistical Association* 22(158), 209–212. [DOI: 10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953).
  - R. G. Newcombe (1998), "Interval estimation for the difference between independent proportions: comparison of eleven methods," *Statistics in Medicine* 17(8), 873–890. DOI `10.1002/(SICI)1097-0258(19980430)17:8<873::AID-SIM779>3.0.CO;2-I` (not opened).
  - K. Pearson (1900), "On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling," *Philosophical Magazine* Series 5, 50(302), 157–175. [DOI: 10.1080/14786440009463897](https://doi.org/10.1080/14786440009463897).
  - S. S. Wilks (1938), "The Large-Sample Distribution of the Likelihood Ratio for Testing Composite Hypotheses," *Annals of Mathematical Statistics* 9(1), 60–62. [DOI: 10.1214/aoms/1177732360](https://doi.org/10.1214/aoms/1177732360) (not opened).
  - A. Fabijan, J. Gupchup, S. Gupta, J. Omhover, W. Qin, L. Vermeer, and P. Dmitriev (2019), "Diagnosing Sample Ratio Mismatch in Online Controlled Experiments: A Taxonomy and Rules of Thumb for Practitioners," *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD '19)*, 2156–2164. [DOI: 10.1145/3292500.3330722](https://doi.org/10.1145/3292500.3330722).
  - B. L. Welch (1947), "The generalization of 'Student's' problem when several different population variances are involved," *Biometrika* 34(1–2), 28–35. [DOI: 10.1093/biomet/34.1-2.28](https://doi.org/10.1093/biomet/34.1-2.28) (not opened).
  - B. L. Welch (1951), "On the Comparison of Several Mean Values: An Alternative Approach," *Biometrika* 38(3–4), 330–336. [DOI: 10.1093/biomet/38.3-4.330](https://doi.org/10.1093/biomet/38.3-4.330) (not opened).
  - R. A. Fisher (1925), *Statistical Methods for Research Workers*, Oliver and Boyd, Edinburgh (not opened).
  - R. A. Fisher (1925), "Expansion of 'Student's' Integral in Powers of n^(-1)," *Metron* 5(3), 109–120 (not opened).
  - W. L. Hays (1963), *Statistics for Psychologists*, Holt, Rinehart and Winston, New York (not opened).
  - A. Deng, Y. Xu, R. Kohavi, and T. Walker (2013), "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data," *Proceedings of the Sixth ACM International Conference on Web Search and Data Mining (WSDM '13)*, 123–132. [DOI: 10.1145/2433396.2433413](https://doi.org/10.1145/2433396.2433413).
  - W. Lin (2013), "Agnostic notes on regression adjustments to experimental data: Reexamining Freedman's critique," *Annals of Applied Statistics* 7(1), 295–318. [DOI: 10.1214/12-AOAS583](https://doi.org/10.1214/12-AOAS583).
  - J. G. MacKinnon and H. White (1985), "Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties," *Journal of Econometrics* 29(3), 305–325. [DOI: 10.1016/0304-4076(85)90158-7](https://doi.org/10.1016/0304-4076(85)90158-7).
  - R. Davidson and J. G. MacKinnon (1993), *Estimation and Inference in Econometrics*, Oxford University Press (not opened). Lin (2013, p. 18) cites it for the approximate jackknife `1/(1 - h_i)^2` HC3 scaling that this crate uses.
  - M. Bertrand, E. Duflo, and S. Mullainathan (2004), "How Much Should We Trust Differences-in-Differences Estimates?," *Quarterly Journal of Economics* 119(1), 249–275. [DOI: 10.1162/003355304772839588](https://doi.org/10.1162/003355304772839588).
  - O. J. Dunn (1961), "Multiple Comparisons among Means," *Journal of the American Statistical Association* 56(293), 52–64. [DOI: 10.1080/01621459.1961.10482090](https://doi.org/10.1080/01621459.1961.10482090).
  - S. Holm (1979), "A Simple Sequentially Rejective Multiple Test Procedure," *Scandinavian Journal of Statistics* 6(2), 65–70 (not opened).
  - Y. Benjamini and Y. Hochberg (1995), "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing," *Journal of the Royal Statistical Society: Series B (Methodological)* 57(1), 289–300. [DOI: 10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
  - J. Cohen (1988), *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed., Lawrence Erlbaum Associates (not opened).
  - J. L. Fleiss, B. Levin, and M. C. Paik (2003), *Statistical Methods for Rates and Proportions*, 3rd ed., Wiley (not opened).
- **`decision`:**
  - H. Raiffa and R. Schlaifer (1961), *Applied Statistical Decision Theory*, Division of Research, Graduate School of Business Administration, Harvard University, Boston. Read in the fifth printing (1970).
  - R. A. Howard (1966), "Information Value Theory," *IEEE Transactions on Systems Science and Cybernetics* 2(1), 22–26. [DOI: 10.1109/TSSC.1966.300074](https://doi.org/10.1109/TSSC.1966.300074).
- **`funnel`:**
  - E. B. Wilson (1927), *Journal of the American Statistical Association* 22(158), 209–212. [DOI: 10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953).
  - M. Greenwood (1926), "The Natural Duration of Cancer," *Reports on Public Health and Medical Subjects*, No. 33, His Majesty's Stationery Office, London (not opened).
  - E. L. Kaplan and P. Meier (1958), "Nonparametric Estimation from Incomplete Observations," *Journal of the American Statistical Association* 53(282), 457–481. [DOI: 10.1080/01621459.1958.10501452](https://doi.org/10.1080/01621459.1958.10501452).
  - N. Mantel (1966), "Evaluation of Survival Data and Two New Rank Order Statistics Arising in Its Consideration," *Cancer Chemotherapy Reports* 50(3), 163–170 (not opened).
  - W. Nelson (1972), "Theory and Applications of Hazard Plotting for Censored Failure Data," *Technometrics* 14(4), 945–966. [DOI: 10.1080/00401706.1972.10488991](https://doi.org/10.1080/00401706.1972.10488991) (not opened).
  - O. O. Aalen (1978), "Nonparametric Inference for a Family of Counting Processes," *The Annals of Statistics* 6(4), 701–726. [DOI: 10.1214/aos/1176344247](https://doi.org/10.1214/aos/1176344247) (not opened).
  - J. D. Kalbfleisch and R. L. Prentice (1980), *The Statistical Analysis of Failure Time Data*, John Wiley & Sons, New York (not opened).
- **`targeting`:**
  - G. W. Brier (1950), "Verification of Forecasts Expressed in Terms of Probability," *Monthly Weather Review* 78(1), 1–3. DOI `10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2`.
  - A. H. Murphy (1973), "A New Vector Partition of the Probability Score," *Journal of Applied Meteorology* 12(4), 595–600. DOI `10.1175/1520-0450(1973)012<0595:ANVPOT>2.0.CO;2`. The decomposition is its equation (6) on page 596, for the vector score; the binary Brier score here is half of it.
  - J. A. Hanley and B. J. McNeil (1982), "The Meaning and Use of the Area under a Receiver Operating Characteristic (ROC) Curve," *Radiology* 143(1), 29–36. [DOI: 10.1148/radiology.143.1.7063747](https://doi.org/10.1148/radiology.143.1.7063747) (not opened).
  - L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone (1984), *Classification and Regression Trees*, Wadsworth & Brooks/Cole, Monterey, CA (not opened).
  - N. J. Radcliffe (2007), "Using Control Groups to Target on Predicted Lift: Building and Assessing Uplift Models," *Direct Marketing Analytics Journal* 1, 14–21. `qini_curve` estimates each point of the curve by its equation (6) in Section 4.2, with the treated-to-control ratio within the targeted prefix, as the footnote to that section recommends. A prefix without a control observation has no estimate and reports none, and `share_without_estimate` gives the share of the ranking that this leaves unmeasured. `area_ratio_to_perfect_curve` divides the area above random targeting by that of the perfect curve as scikit-uplift's `perfect_qini_curve` draws it, which counts every treated converter of its first segment as incremental; `qini_curve` itself gives that segment no value, so even on a perfect ranking its area can be smaller. With a control observation in the highest-scored tie group, the prefix convention agrees with that of scikit-uplift's `qini_auc_score`. Otherwise the scores can differ. The ratio can exceed 1 in small or very unbalanced samples. It is not the Q or q0 of Section 4.2, which divide by the theoretical optimum and zero-downlift optimum curves.
  - E. B. Wilson (1927), *Journal of the American Statistical Association* 22(158), 209–212. [DOI: 10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953).
- **`beta_binomial`:**
  - J. G. Skellam (1948), "A Probability Distribution Derived from the Binomial Distribution by Regarding the Probability of Success as Variable between the Sets of Trials," *Journal of the Royal Statistical Society: Series B* 10(2), 257–261. [DOI: 10.1111/j.2517-6161.1948.tb00014.x](https://doi.org/10.1111/j.2517-6161.1948.tb00014.x) (not opened).
  - A. Gelman, J. B. Carlin, H. S. Stern, D. B. Dunson, A. Vehtari, and D. B. Rubin (2013), *Bayesian Data Analysis*, 3rd ed., Chapman and Hall/CRC, Chapter 2. [DOI: 10.1201/b16018](https://doi.org/10.1201/b16018).

## Survey Research, Recommendations & Econometrics

- **`tracking`:**
  - L. Kish (1965), *Survey Sampling*, John Wiley & Sons, New York (not opened).
  - W. G. Cochran (1954), "Some Methods for Strengthening the Common χ² Tests," *Biometrics* 10(4), 417–451. [DOI: 10.2307/3001616](https://doi.org/10.2307/3001616) (not opened).
  - P. Armitage (1955), "Tests for Linear Trends in Proportions and Frequencies," *Biometrics* 11(3), 375–386. [DOI: 10.2307/3001775](https://doi.org/10.2307/3001775) (not opened).
  - E. B. Wilson (1927), *Journal of the American Statistical Association* 22(158), 209–212. [DOI: 10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953).
  - F. F. Reichheld (2003), "The One Number You Need to Grow," *Harvard Business Review* 81(12), 46–54 (not opened).
- **`measure`:**
  - L. J. Cronbach (1951), "Coefficient alpha and the internal structure of tests," *Psychometrika* 16(3), 297–334. [DOI: 10.1007/BF02310555](https://doi.org/10.1007/BF02310555).
  - R. P. McDonald (1999), *Test Theory: A Unified Treatment*, Lawrence Erlbaum Associates, Mahwah, NJ (not opened).
  - M. S. Bartlett (1950), "Tests of significance in factor analysis," *British Journal of Psychology (Statistical Section)* 3(2), 77–85. [DOI: 10.1111/j.2044-8317.1950.tb00285.x](https://doi.org/10.1111/j.2044-8317.1950.tb00285.x) (not opened); M. S. Bartlett (1954), "A note on the multiplying factors for various chi-square approximations," *Journal of the Royal Statistical Society, Series B* 16(2), 296–298. [DOI: 10.1111/j.2517-6161.1954.tb00174.x](https://doi.org/10.1111/j.2517-6161.1954.tb00174.x) (not opened).
  - H. F. Kaiser (1970), "A second generation Little Jiffy," *Psychometrika* 35(4), 401–415. [DOI: 10.1007/BF02291817](https://doi.org/10.1007/BF02291817) (not opened); H. F. Kaiser and J. Rice (1974), "Little Jiffy, Mark IV," *Educational and Psychological Measurement* 34(1), 111–117. [DOI: 10.1177/001316447403400115](https://doi.org/10.1177/001316447403400115) (not opened).
  - H. F. Kaiser (1958), "The varimax criterion for analytic rotation in factor analysis," *Psychometrika* 23(3), 187–200. [DOI: 10.1007/BF02289233](https://doi.org/10.1007/BF02289233).
  - G. H. Thomson (1951), *The Factorial Analysis of Human Ability*, 5th ed., University of London Press (not opened); H. H. Harman (1976), *Modern Factor Analysis*, 3rd ed., University of Chicago Press (not opened).
- **`driver`:**
  - J. W. Johnson (2000), "A Heuristic Method for Estimating the Relative Weight of Predictor Variables in Multiple Regression," *Multivariate Behavioral Research* 35(1), 1–19. [DOI: 10.1207/S15327906MBR3501_1](https://doi.org/10.1207/S15327906MBR3501_1) (not opened).
  - R. H. Lindeman, P. F. Merenda, and R. Z. Gold (1980), *Introduction to Bivariate and Multivariate Analysis*, Scott, Foresman, Glenview, IL (not opened).
  - U. Grömping (2006), "Relative Importance for Linear Regression in R: The Package relaimpo," *Journal of Statistical Software* 17(1), 1–27. [DOI: 10.18637/jss.v017.i01](https://doi.org/10.18637/jss.v017.i01).
  - J. A. Martilla and J. C. James (1977), "Importance-Performance Analysis," *Journal of Marketing* 41(1), 77–79. [DOI: 10.1177/002224297704100112](https://doi.org/10.1177/002224297704100112) (not opened).
- **`recommend`:**
  - R. Agrawal, T. Imieliński, and A. Swami (1993), "Mining Association Rules between Sets of Items in Large Databases," *Proceedings of the 1993 ACM SIGMOD International Conference on Management of Data*, 207–216. [DOI: 10.1145/170035.170072](https://doi.org/10.1145/170035.170072).
  - S. Brin, R. Motwani, J. D. Ullman, and S. Tsur (1997), "Dynamic Itemset Counting and Implication Rules for Market Basket Data," *Proceedings of the 1997 ACM SIGMOD International Conference on Management of Data*, 255–264. [DOI: 10.1145/253260.253325](https://doi.org/10.1145/253260.253325).
  - R. A. Fisher (1922), "On the Interpretation of chi^2 from Contingency Tables, and the Calculation of P," *Journal of the Royal Statistical Society* 85(1), 87–94. [DOI: 10.2307/2340521](https://doi.org/10.2307/2340521). The chi-square of a 2x2 table with one degree of freedom.
  - R. A. Fisher (1935), "The Logic of Inductive Inference," *Journal of the Royal Statistical Society* 98(1), 39–54. [DOI: 10.2307/2342435](https://doi.org/10.2307/2342435). Pages 48–50: the exact test of a 2x2 table conditioned on its margins, which `evaluate_rule` reports as a one-sided upper-tail probability.
  - B. Sarwar, G. Karypis, J. Konstan, and J. Riedl (2001), "Item-Based Collaborative Filtering Recommendation Algorithms," *Proceedings of the 10th International Conference on World Wide Web (WWW10)*, 285–295. [DOI: 10.1145/371920.372071](https://doi.org/10.1145/371920.372071).
- **`logistic`:**
  - J. Berkson (1944), "Application of the Logistic Function to Bio-Assay," *Journal of the American Statistical Association* 39(227), 357–365. [DOI: 10.1080/01621459.1944.10500699](https://doi.org/10.1080/01621459.1944.10500699) (not opened).
  - D. R. Cox (1958), "The Regression Analysis of Binary Sequences," *Journal of the Royal Statistical Society, Series B* 20(2), 215–232. [DOI: 10.1111/j.2517-6161.1958.tb00292.x](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x) (not opened).
  - S. S. Wilks (1938), *The Annals of Mathematical Statistics* 9(1), 60–62. [DOI: 10.1214/aoms/1177732360](https://doi.org/10.1214/aoms/1177732360) (not opened).
  - A. Wald (1943), "Tests of Statistical Hypotheses Concerning Several Parameters When the Number of Observations is Large," *Transactions of the American Mathematical Society* 54(3), 426–482. [DOI: 10.1090/S0002-9947-1943-0012401-3](https://doi.org/10.1090/S0002-9947-1943-0012401-3) (not opened).
  - M. J. Silvapulle (1981), "On the existence of maximum likelihood estimators for the binomial response models," *Journal of the Royal Statistical Society, Series B* 43(3), 310–313.
  - A. Albert and J. A. Anderson (1984), "On the existence of maximum likelihood estimates in logistic regression models," *Biometrika* 71(1), 1–10. [DOI: 10.1093/biomet/71.1.1](https://doi.org/10.1093/biomet/71.1.1).
  - T. J. Santner and D. E. Duffy (1986), "A note on A. Albert and J. A. Anderson's conditions for the existence of maximum likelihood estimates in logistic regression models," *Biometrika* 73(3), 755–758. [DOI: 10.2307/2336546](https://doi.org/10.2307/2336546).
  - P. McCullagh and J. A. Nelder (1989), *Generalized Linear Models*, 2nd ed., Chapman and Hall, London (digital reissue [DOI: 10.1201/9780203753736](https://doi.org/10.1201/9780203753736)) (not opened).
  - D. Firth (1993), "Bias reduction of maximum likelihood estimates," *Biometrika* 80(1), 27–38. [DOI: 10.1093/biomet/80.1.27](https://doi.org/10.1093/biomet/80.1.27) (not opened).
  - P. Peduzzi, J. Concato, E. Kemper, T. R. Holford, and A. R. Feinstein (1996), "A simulation study of the number of events per variable in logistic regression analysis," *Journal of Clinical Epidemiology* 49(12), 1373–1379. [DOI: 10.1016/S0895-4356(96)00236-3](https://doi.org/10.1016/S0895-4356(96)00236-3) (not opened).
  - G. Heinze and M. Schemper (2002), "A solution to the problem of separation in logistic regression," *Statistics in Medicine* 21(16), 2409–2419. [DOI: 10.1002/sim.1047](https://doi.org/10.1002/sim.1047) (not opened).
  - I. Kosmidis and D. Firth (2009), "Bias reduction in exponential family nonlinear models," *Biometrika* 96(4), 793–804. [DOI: 10.1093/biomet/asp055](https://doi.org/10.1093/biomet/asp055) (not opened).
- **`panel`:**
  - P. A. V. B. Swamy and S. S. Arora (1972), "The Exact Finite Sample Properties of the Estimators of Coefficients in the Error Components Regression Models," *Econometrica* 40(2), 261–275. [DOI: 10.2307/1909405](https://doi.org/10.2307/1909405) (not opened).
  - J. A. Hausman (1978), "Specification Tests in Econometrics," *Econometrica* 46(6), 1251–1271. [DOI: 10.2307/1913827](https://doi.org/10.2307/1913827) (read in the author's working paper No. 185 of the Department of Economics, Massachusetts Institute of Technology, revised August 1976: Lemma 2.1, Corollary 2.6, equation (2.7) and Section 4).
  - M. Arellano (1987), "Computing Robust Standard Errors for Within-groups Estimators," *Oxford Bulletin of Economics and Statistics* 49(4), 431–434. [DOI: 10.1111/j.1468-0084.1987.mp49004006.x](https://doi.org/10.1111/j.1468-0084.1987.mp49004006.x).
  - B. H. Baltagi and Y.-J. Chang (1994), "Incomplete panels: A comparative study of alternative estimators for the unbalanced one-way error component regression model," *Journal of Econometrics* 62(2), 67–89. [DOI: 10.1016/0304-4076(94)90017-5](https://doi.org/10.1016/0304-4076(94)90017-5) (not opened).
  - Y. Croissant and G. Millo (2008), "Panel Data Econometrics in R: The plm Package," *Journal of Statistical Software* 27(2), 1–43. [DOI: 10.18637/jss.v027.i02](https://doi.org/10.18637/jss.v027.i02).
  - B. H. Baltagi (2021), *Econometric Analysis of Panel Data*, 6th ed., Springer. [DOI: 10.1007/978-3-030-53953-5](https://doi.org/10.1007/978-3-030-53953-5) (not opened).
- **`networks`:**
  - M. E. J. Newman and M. Girvan (2004), "Finding and evaluating community structure in networks," *Physical Review E* 69, 026113. [DOI: 10.1103/PhysRevE.69.026113](https://doi.org/10.1103/PhysRevE.69.026113).
  - M. E. J. Newman (2004), "Analysis of weighted networks," *Physical Review E* 70, 056131. [DOI: 10.1103/PhysRevE.70.056131](https://doi.org/10.1103/PhysRevE.70.056131).
  - A. Clauset, M. E. J. Newman, and C. Moore (2004), "Finding community structure in very large networks," *Physical Review E* 70, 066111. [DOI: 10.1103/PhysRevE.70.066111](https://doi.org/10.1103/PhysRevE.70.066111).
  - J. Reichardt and S. Bornholdt (2006), "Statistical mechanics of community detection," *Physical Review E* 74, 016110. [DOI: 10.1103/PhysRevE.74.016110](https://doi.org/10.1103/PhysRevE.74.016110).
  - V. D. Blondel, J.-L. Guillaume, R. Lambiotte, and E. Lefebvre (2008), "Fast unfolding of communities in large networks," *Journal of Statistical Mechanics*, P10008. [DOI: 10.1088/1742-5468/2008/10/P10008](https://doi.org/10.1088/1742-5468/2008/10/P10008).

## Time-Series Demand Forecasting & Optimization

- **`ets`:**
  - R. J. Hyndman, A. B. Koehler, R. D. Snyder, and S. Grose (2002), "A state space framework for automatic forecasting using exponential smoothing methods," *International Journal of Forecasting* 18(3), 439–454. [DOI: 10.1016/S0169-2070(01)00110-8](https://doi.org/10.1016/S0169-2070(01)00110-8).
  - E. S. Gardner Jr. and E. McKenzie (1985), "Forecasting Trends in Time Series," *Management Science* 31(10), 1237–1246. [DOI: 10.1287/mnsc.31.10.1237](https://doi.org/10.1287/mnsc.31.10.1237).
- **`tsb`:**
  - R. H. Teunter, A. A. Syntetos, and M. Z. Babai (2011), "Intermittent demand: Linking forecasting to inventory obsolescence," *European Journal of Operational Research* 214(3), 606–615. [DOI: 10.1016/j.ejor.2011.05.018](https://doi.org/10.1016/j.ejor.2011.05.018).
- **Simplex search of parameter fits:**
  - J. A. Nelder and R. Mead (1965), "A Simplex Method for Function Minimization," *The Computer Journal* 7(4), 308–313. [DOI: 10.1093/comjnl/7.4.308](https://doi.org/10.1093/comjnl/7.4.308).
