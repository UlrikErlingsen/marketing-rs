//! Sparse co-occurrence counts and scoped community-detection heuristics.
//!
//! In marketing text, the records are usually posts and the tokens are terms or
//! hashtags that the caller has already prepared. The counts show which terms
//! appear together in the same posts, and the community methods group terms
//! that co-occur more than chance would suggest. The result describes structure
//! in the supplied posts. It makes no causal or predictive claim about
//! audiences, topics or campaigns.
//!
//! Each supplied record counts once; repeated tokens inside it count once.
//! Callers prepare tokens. The builder does no Unicode normalization or case folding.
//! Vocabulary IDs follow Rust string lexicographic order before filters, which can
//! leave gaps. Duplicate-content records remain separate observations.
//!
//! This CNM/Louvain implementation makes explicit choices. Greedy accepts zero gain
//! and, among equal computed gains, takes the smallest pair of minimum member IDs.
//! Merges with mathematically equal gains can compute to different values. Louvain can
//! move a node into an empty singleton, accepts gain above `1e-14`, and among equal
//! computed destination scores takes the lowest current community ID. Mathematically
//! equal scores can compute to different values. Each sweep
//! starts from ascending IDs and optionally shuffles them with MT19937 draws whose
//! seeding and order match NumPy's legacy `RandomState`. A continuous draw stream spans sweeps and levels. This
//! differs from Python random.Random and from other packages' visit schedules.
//! Partitions are canonical and repeatable for fixed inputs and settings. They
//! need not be globally optimal, unique or identical to another implementation.
//! A high modularity does not establish meaning, influence or causation.
//!
//! Modularity follows M. E. J. Newman and M. Girvan, 2004, "Finding and
//! evaluating community structure in networks", Physical Review E 69, 026113.
//! <https://doi.org/10.1103/PhysRevE.69.026113>. Its weighted form follows
//! M. E. J. Newman, 2004, "Analysis of weighted networks", Physical Review E 70,
//! 056131. <https://doi.org/10.1103/PhysRevE.70.056131>.
//! Sparse greedy merging follows Aaron Clauset, M. E. J. Newman and Cristopher
//! Moore, 2004, "Finding community structure in very large networks", Physical
//! Review E 70, 066111. <https://doi.org/10.1103/PhysRevE.70.066111>.
//! Local moves and contraction follow Vincent D. Blondel, Jean-Loup Guillaume,
//! Renaud Lambiotte and Etienne Lefebvre, 2008, "Fast unfolding of communities
//! in large networks", Journal of Statistical Mechanics, P10008.
//! <https://doi.org/10.1088/1742-5468/2008/10/P10008>.
//! The seeded shuffle draws from MT19937, the Mersenne Twister generator. For it
//! this crate cites Makoto Matsumoto and Takuji Nishimura, 1998, "Mersenne Twister:
//! A 623-Dimensionally Equidistributed Uniform Pseudo-Random Number Generator",
//! *ACM Transactions on Modeling and Computer Simulation* 8(1), 3-30,
//! <https://doi.org/10.1145/272991.272995> (not opened). The seeding and the order
//! of draws are those of NumPy's legacy `RandomState`, as stated above.
//!
//! Resolution gamma scales the null-model penalty following J. Reichardt and
//! S. Bornholdt (2006), "Statistical mechanics of community detection",
//! *Physical Review E* 74, 016110, <https://doi.org/10.1103/PhysRevE.74.016110>.
//! The four Physical Review articles were read in their authors' preprints on
//! arXiv (cond-mat/0308217 version 1, cond-mat/0407503 version 1,
//! cond-mat/0408187 version 2 and cond-mat/0603718 version 1), and the article by
//! Blondel and others in its published version.
//!
//! These choices are this crate's own, not the articles': the word "resolution";
//! dividing by the total weight at every gamma, where Reichardt and Bornholdt
//! state modularity as minus their Hamiltonian over the total weight only at
//! gamma equal to one; the stopping rule of [`greedy`] and its handling of zero
//! gains and ties; allowing a Louvain move to an empty singleton community (whereas
//! Blondel et al. 2008 move only to neighbor communities or keep the current community);
//! and the stopping threshold (`1e-14`), exact tie-breaking rule, and whole-level convergence
//! check of [`louvain`], where Blondel and others stop within the first phase.
//!
//! Symbols: Newman (2004) writes the weight of the edge between vertices `i` and
//! `j` as `A_ij`, the weighted degree as `k_i` and the total weight as `m`. Here
//! [`Edge::weight`] is `A_ij`, [`Graph::degrees`] holds the `k_i`, and
//! [`Graph::total_weight`] is `m`, the sum over undirected edges with each edge
//! counted once. Newman and Girvan (2004) write the fraction of edge weight
//! between communities `i` and `j` as `e_ij` and its row sum as `a_i`, so that
//! `Q` is the sum over communities of `e_ii - a_i^2`. [`modularity`] uses that
//! form, with `e_ii = L / m` and `a_i = K / (2m)`, where `L` is the weight inside
//! a community counted once and `K` the sum of its degrees, and multiplies
//! `a_i^2` by the resolution gamma.
//!
//! ```
//! use marketing::networks::{build, BuildSettings, greedy, GreedySettings};
//! let network = build(&[&["a", "b"][..], &["b", "c"][..]], BuildSettings::default())?;
//! let result = greedy(&network.graph, GreedySettings::default())?;
//! assert_eq!(result.partition, vec![vec![0, 1, 2]]);
//! # Ok::<(), marketing::Error>(())
//! ```
//!
//! Hashtags from six posts form two groups of terms that appear together:
//!
//! ```
//! use marketing::networks::{build, BuildSettings, greedy, GreedySettings};
//! let posts: [&[&str]; 6] = [
//!     &["coffee", "morning", "latte"],
//!     &["coffee", "latte"],
//!     &["coffee", "morning"],
//!     &["running", "shoes", "marathon"],
//!     &["running", "marathon"],
//!     &["shoes", "running"],
//! ];
//! let network = build(&posts, BuildSettings::default())?;
//! let communities = greedy(&network.graph, GreedySettings::default())?;
//! let names: Vec<Vec<&str>> = communities
//!     .partition
//!     .iter()
//!     .map(|group| group.iter().map(|&id| network.term(id).map(|t| t.token.as_str())).collect())
//!     .collect::<Option<_>>()
//!     .expect("every node of the graph is a retained term");
//! assert_eq!(names, [["coffee", "latte", "morning"], ["marathon", "running", "shoes"]]);
//! # Ok::<(), marketing::Error>(())
//! ```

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

mod communities;
mod graph;
mod random;
pub use communities::*;
pub use graph::*;

use crate::Error;

pub(crate) fn fail(message: &'static str) -> Error {
    crate::Error::invalid(message)
}
