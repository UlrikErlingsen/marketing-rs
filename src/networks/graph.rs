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

use super::{Error, fail};
use crate::exact_sum::ExactSum;
use std::collections::{BTreeMap, BTreeSet};

/// Admission budgets, checked before the work they bound. No operation silently samples or
/// truncates. A budget may rise in any release and falls only in a minor release, with a
/// changelog entry. Maximum node count.
pub const MAX_NODES: usize = 100_000;
/// Maximum admitted input or observed edge count (`1,000,000`). In [`build`], this counts
/// distinct observed token pairs as posts are scanned, before [`BuildSettings::min_term_posts`]
/// or [`BuildSettings::min_pair_posts`] filtering runs.
pub const MAX_EDGES: usize = 1_000_000;
/// Maximum supplied record count.
pub const MAX_POSTS: usize = 1_000_000;
/// Maximum raw token count in one record.
pub const MAX_TOKENS_PER_POST: usize = 4096;
/// Maximum distinct pair expansions in one record.
pub const MAX_PAIRS_PER_POST: usize = 100_000;
/// Maximum total within-record pair expansions before filtering.
pub const MAX_PAIR_EXPANSIONS: usize = 10_000_000;
/// Maximum bytes in one supplied token.
pub const MAX_TOKEN_BYTES: usize = 1024;
/// Maximum bytes in the distinct observed vocabulary.
pub const MAX_VOCABULARY_BYTES: usize = 16_000_000;

/// One undirected edge. The constructor validates endpoints and weight in `Graph::new`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edge {
    /// First endpoint node ID.
    pub u: u32,
    /// Second endpoint node ID.
    pub v: u32,
    /// Nonnegative edge weight.
    pub weight: f64,
}
impl Edge {
    /// Construct an edge between nodes `u` and `v` with `weight`. `Graph::new`
    /// validates it.
    pub const fn new(u: u32, v: u32, weight: f64) -> Self {
        Self { u, v, weight }
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
/// One adjacent node and its edge weight.
pub struct Neighbor {
    /// Declared node ID.
    pub node: u32,
    /// Nonnegative edge weight.
    pub weight: f64,
}

/// Validated graph. IDs need not be contiguous. Nodes, edges and neighbors are sorted.
/// Duplicate input edges, including reversed duplicates and zero-weight duplicates, refuse.
/// Zero-weight edges are omitted after validation; declared nodes remain.
#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    nodes: Vec<u32>,
    edges: Vec<Edge>,
    neighbors: Vec<Vec<Neighbor>>,
    degrees: Vec<f64>,
    total_weight: f64,
}
impl Graph {
    /// Validate declared node IDs and weighted edges, and build the graph. Refuses
    /// duplicate nodes or edges, self-loops, endpoints that are not declared
    /// nodes, invalid weights and graphs beyond the node or edge budget.
    ///
    /// A weight is invalid when it is not finite or is negative. Two further refusals concern the
    /// size of the weights together: the total weight or a node's degree overflows to infinity, or a
    /// positive weight is below `1e-150` times the total weight, too small next to the total for the
    /// normalized arithmetic of the community methods.
    pub fn new(nodes: &[u32], edges: &[Edge]) -> Result<Self, Error> {
        if nodes.len() > MAX_NODES || edges.len() > MAX_EDGES {
            return Err(crate::Error::work_limit(
                "graph exceeds node or edge budget",
            ));
        }
        let mut nodes = nodes.to_vec();
        nodes.sort_unstable();
        if nodes.windows(2).any(|w| w[0] == w[1]) {
            return Err(fail("node IDs must be unique"));
        }
        let mut canonical = Vec::with_capacity(edges.len());
        for e in edges {
            if !e.weight.is_finite() || e.weight < 0. {
                return Err(fail("edge weights must be finite and nonnegative"));
            }
            if e.u == e.v {
                return Err(fail("input self-loops are not allowed"));
            }
            if nodes.binary_search(&e.u).is_err() || nodes.binary_search(&e.v).is_err() {
                return Err(fail("edge endpoint is not a declared node"));
            }
            canonical.push(Edge::new(e.u.min(e.v), e.u.max(e.v), e.weight));
        }
        canonical.sort_unstable_by_key(|e| (e.u, e.v));
        if canonical
            .windows(2)
            .any(|w| (w[0].u, w[0].v) == (w[1].u, w[1].v))
        {
            return Err(fail("duplicate undirected edge"));
        }
        canonical.retain(|e| e.weight > 0.);
        let mut total = ExactSum::new();
        let mut degrees = vec![ExactSum::new(); nodes.len()];
        let mut neighbors = vec![Vec::new(); nodes.len()];
        for e in &canonical {
            total.add(e.weight);
            let u = nodes.binary_search(&e.u).unwrap();
            let v = nodes.binary_search(&e.v).unwrap();
            degrees[u].add(e.weight);
            degrees[v].add(e.weight);
            neighbors[u].push(Neighbor {
                node: e.v,
                weight: e.weight,
            });
            neighbors[v].push(Neighbor {
                node: e.u,
                weight: e.weight,
            });
        }
        let overflow = "total weight or degree overflow";
        let total = total.sum(overflow)?;
        let degrees = degrees
            .iter()
            .map(|s| s.sum(overflow))
            .collect::<Result<Vec<_>, _>>()?;
        if canonical.iter().any(|e| e.weight / total < 1e-150) {
            return Err(crate::Error::out_of_range(
                "edge weight range is unsafe for normalized arithmetic",
            ));
        }
        for n in &mut neighbors {
            n.sort_unstable_by_key(|e| e.node);
        }
        Ok(Self {
            nodes,
            edges: canonical,
            neighbors,
            degrees,
            total_weight: total,
        })
    }
    /// Return the sorted declared node IDs, including isolates.
    pub fn nodes(&self) -> &[u32] {
        &self.nodes
    }
    /// Return sorted positive-weight edges with canonical endpoint order.
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }
    /// Degrees in node-ID order, each rounded once from the sum of its incident weights.
    pub fn degrees(&self) -> &[f64] {
        &self.degrees
    }
    /// Sum the stored weights exactly and round once, counting each undirected edge once.
    pub fn total_weight(&self) -> f64 {
        self.total_weight
    }
    /// Return sorted adjacent nodes for a declared node ID, or None for an unknown ID.
    pub fn neighbors(&self, node: u32) -> Option<&[Neighbor]> {
        self.nodes
            .binary_search(&node)
            .ok()
            .map(|i| self.neighbors[i].as_slice())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Policy for retained terms with no surviving edge.
pub enum Isolates {
    /// Keep surviving terms even when they have no surviving edge.
    Retain,
    /// Keep only endpoints of surviving edges.
    Drop,
}
#[derive(Debug, Clone, Copy)]
/// Inclusive term/pair count filters and isolate policy.
///
/// The type may gain fields in a later release, so build it from its default:
///
/// ```
/// let mut settings = marketing::networks::BuildSettings::default();
/// settings.min_term_posts = 2;
/// ```
#[non_exhaustive]
pub struct BuildSettings {
    /// Inclusive minimum number of posts containing a retained term. It must be at least 1;
    /// [`build`] refuses zero.
    pub min_term_posts: u64,
    /// Inclusive minimum number of posts containing a retained pair. It must be at least 1;
    /// [`build`] refuses zero.
    pub min_pair_posts: u64,
    /// Whether to retain terms without a surviving edge.
    pub isolates: Isolates,
}
impl Default for BuildSettings {
    fn default() -> Self {
        Self {
            min_term_posts: 1,
            min_pair_posts: 1,
            isolates: Isolates::Retain,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
/// Counts before and after term/pair filtering.
#[non_exhaustive]
pub struct Coverage {
    /// Number of supplied records, including empty records.
    pub supplied_posts: usize,
    /// Number of records containing at least one token.
    pub nonempty_posts: usize,
    /// Records containing at least one retained term.
    pub retained_term_posts: usize,
    /// Records containing at least one retained pair.
    pub retained_edge_posts: usize,
    /// Number of distinct terms before filtering.
    pub observed_terms: usize,
    /// Number of distinct pairs before filtering.
    pub observed_pairs: usize,
    /// Total distinct within-record pair occurrences before filtering.
    pub pair_expansions: usize,
    /// Number of retained terms.
    pub retained_terms: usize,
    /// Number of retained pairs.
    pub retained_pairs: usize,
}
#[derive(Debug, Clone, PartialEq, Eq)]
/// A retained vocabulary entry.
pub struct Term {
    /// Declared node ID.
    pub node: u32,
    /// Exact caller-supplied token text.
    pub token: String,
    /// Number of supplied records that contain this term.
    pub post_count: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
/// An unordered retained term pair and its integer post count.
pub struct PairCount {
    /// First endpoint node ID.
    pub u: u32,
    /// Second endpoint node ID.
    pub v: u32,
    /// Number of supplied records that contain both terms of this pair.
    pub post_count: u64,
}
#[derive(Debug, Clone, PartialEq)]
/// Graph, integer counts and corpus coverage for prepared records.
#[non_exhaustive]
pub struct Network {
    /// Validated graph of retained terms and pair counts.
    pub graph: Graph,
    /// Retained terms and their integer post counts in node order.
    pub terms: Vec<Term>,
    /// Retained pairs and their integer post counts in endpoint order.
    pub pairs: Vec<PairCount>,
    /// Corpus and filtering counts.
    pub coverage: Coverage,
}
impl Network {
    /// The retained term with node ID `node`, or `None` when no retained term has that ID.
    ///
    /// Node IDs are vocabulary ranks before filtering, so the IDs of a filtered network can
    /// have gaps and `terms[node as usize]` can name another term or lie out of bounds. This
    /// lookup searches `terms`, which is in node order.
    pub fn term(&self, node: u32) -> Option<&Term> {
        self.terms
            .binary_search_by_key(&node, |t| t.node)
            .ok()
            .map(|i| &self.terms[i])
    }
}

/// Prepared tokens only. Each supplied record counts once, even if another record is identical.
/// Repeated tokens within a record count once. Empty tokens refuse; no normalization is performed.
/// IDs are lexicographic vocabulary ranks before filtering, so filters can leave gaps.
///
/// [`MAX_EDGES`] (`1,000,000`) counts distinct observed token pairs during post scanning before
/// [`BuildSettings::min_term_posts`] or [`BuildSettings::min_pair_posts`] filtering applies.
/// So higher thresholds do not help a call that is over the limit; pass fewer tags per post or
/// fewer posts per call.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `min_term_posts == 0` or
///   `min_pair_posts == 0`, empty token, or invalid post-filtering graph structure.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): exceeding [`MAX_POSTS`],
///   [`MAX_TOKENS_PER_POST`], [`MAX_TOKEN_BYTES`], [`MAX_PAIRS_PER_POST`],
///   [`MAX_PAIR_EXPANSIONS`], [`MAX_NODES`], [`MAX_VOCABULARY_BYTES`], or [`MAX_EDGES`]
///   (pre-filtering distinct observed pairs).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): post-filtering edge weight or
///   degree overflow, or edge-to-total ratio below `1e-150`.
pub fn build(posts: &[&[&str]], settings: BuildSettings) -> Result<Network, Error> {
    if settings.min_term_posts == 0 || settings.min_pair_posts == 0 {
        return Err(fail("minimum post counts must be positive"));
    }
    if posts.len() > MAX_POSTS {
        return Err(crate::Error::work_limit("post count exceeds budget"));
    }
    let mut frequency = BTreeMap::<&str, u64>::new();
    let mut pair_counts = BTreeMap::<(&str, &str), u64>::new();
    let mut expansions = 0_usize;
    let mut bytes = 0;
    let mut nonempty = 0;
    for post in posts {
        if post.len() > MAX_TOKENS_PER_POST {
            return Err(crate::Error::work_limit("tokens per post exceed budget"));
        }
        if post.iter().any(|t| t.is_empty()) {
            return Err(fail("tokens must be nonempty and at most 1024 bytes"));
        }
        if post.iter().any(|t| t.len() > MAX_TOKEN_BYTES) {
            return Err(crate::Error::work_limit(
                "tokens must be nonempty and at most 1024 bytes",
            ));
        }
        let terms: Vec<_> = post
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        nonempty += usize::from(!terms.is_empty());
        let pairs = terms.len() * terms.len().saturating_sub(1) / 2;
        expansions = expansions
            .checked_add(pairs)
            .ok_or_else(|| crate::Error::work_limit("pair expansion overflow"))?;
        if pairs > MAX_PAIRS_PER_POST || expansions > MAX_PAIR_EXPANSIONS {
            return Err(crate::Error::work_limit(
                "within-post pair expansion exceeds budget",
            ));
        }
        for &t in &terms {
            if !frequency.contains_key(t) {
                bytes += t.len();
                if frequency.len() == MAX_NODES || bytes > MAX_VOCABULARY_BYTES {
                    return Err(crate::Error::work_limit(
                        "vocabulary exceeds node or byte budget",
                    ));
                }
            }
            *frequency.entry(t).or_default() += 1;
        }
        for (i, &u) in terms.iter().enumerate() {
            for &v in &terms[i + 1..] {
                if !pair_counts.contains_key(&(u, v)) && pair_counts.len() == MAX_EDGES {
                    return Err(crate::Error::work_limit(
                        "observed pairs exceed edge budget",
                    ));
                }
                *pair_counts.entry((u, v)).or_default() += 1;
            }
        }
    }
    let observed_terms = frequency.len();
    let observed_pairs = pair_counts.len();
    let ids: BTreeMap<_, _> = frequency
        .keys()
        .enumerate()
        .map(|(i, &t)| (t, i as u32))
        .collect();
    let mut retained: BTreeSet<_> = frequency
        .iter()
        .filter(|(_, c)| **c >= settings.min_term_posts)
        .map(|(&t, _)| t)
        .collect();
    pair_counts.retain(|(u, v), c| {
        *c >= settings.min_pair_posts && retained.contains(u) && retained.contains(v)
    });
    if settings.isolates == Isolates::Drop {
        retained = pair_counts.keys().flat_map(|&(u, v)| [u, v]).collect();
    }
    let terms: Vec<_> = retained
        .iter()
        .map(|&t| Term {
            node: ids[t],
            token: t.into(),
            post_count: frequency[t],
        })
        .collect();
    let pairs: Vec<_> = pair_counts
        .iter()
        .map(|(&(u, v), &c)| PairCount {
            u: ids[u],
            v: ids[v],
            post_count: c,
        })
        .collect();
    let edges: Vec<_> = pairs
        .iter()
        .map(|p| Edge::new(p.u, p.v, p.post_count as f64))
        .collect();
    let graph = Graph::new(&terms.iter().map(|t| t.node).collect::<Vec<_>>(), &edges)?;
    let mut term_posts = 0;
    let mut edge_posts = 0;
    for post in posts {
        term_posts += usize::from(post.iter().any(|t| retained.contains(t)));
        let unique: Vec<_> = post
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        edge_posts += usize::from(unique.iter().enumerate().any(|(i, &u)| {
            unique[i + 1..]
                .iter()
                .any(|&v| pair_counts.contains_key(&(u, v)))
        }));
    }
    let coverage = Coverage {
        supplied_posts: posts.len(),
        nonempty_posts: nonempty,
        retained_term_posts: term_posts,
        retained_edge_posts: edge_posts,
        observed_terms,
        observed_pairs,
        pair_expansions: expansions,
        retained_terms: terms.len(),
        retained_pairs: pairs.len(),
    };
    Ok(Network {
        graph,
        terms,
        pairs,
        coverage,
    })
}
