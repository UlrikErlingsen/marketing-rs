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

use super::random::Mt;
use super::{Error, Graph, fail};
use crate::exact_sum::ExactSum;
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BinaryHeap},
};

/// A collection of communities, each containing original node IDs.
pub type Partition = Vec<Vec<u32>>;
const MAX_WORK: usize = 10_000_000;
const MOVE_EPSILON: f64 = 1e-14;

fn check_resolution(gamma: f64) -> Result<(), Error> {
    if !gamma.is_finite() || gamma <= 0. || gamma > 1e6 {
        return Err(fail(
            "resolution must be finite, positive and at most 1000000",
        ));
    }
    Ok(())
}
fn labels(graph: &Graph, partition: &[Vec<u32>]) -> Result<Vec<usize>, Error> {
    let mut labels = vec![usize::MAX; graph.nodes().len()];
    for (c, group) in partition.iter().enumerate() {
        if group.is_empty() {
            return Err(fail("partition contains an empty community"));
        }
        for node in group {
            let i = graph
                .nodes()
                .binary_search(node)
                .map_err(|_| fail("partition contains an unknown node"))?;
            if labels[i] != usize::MAX {
                return Err(fail("partition contains a node more than once"));
            }
            labels[i] = c;
        }
    }
    if labels.contains(&usize::MAX) {
        return Err(fail("partition must include every graph node"));
    }
    Ok(labels)
}
fn canonical(nodes: &[u32], labels: &[usize]) -> Partition {
    let mut groups = BTreeMap::<usize, Vec<u32>>::new();
    for (&node, &label) in nodes.iter().zip(labels) {
        groups.entry(label).or_default().push(node);
    }
    let mut groups: Vec<_> = groups.into_values().collect();
    groups.sort_unstable();
    groups
}

/// Weighted undirected Q = sum(L/m - resolution * (K/(2m))^2), where `resolution` is the
/// null-model penalty gamma of Reichardt and Bornholdt (2006), the same quantity as the
/// `resolution` field of [`GreedySettings`] and [`LouvainSettings`]; 1 gives the modularity of Newman and Girvan (2004).
/// Zero total edge weight is undefined and refuses, including an empty graph.
///
/// The partition must place every node of the graph in exactly one nonempty community, by its
/// original node ID. The call refuses a `resolution` that is not finite, not positive or above
/// `1e6`, an empty community, a node that is not in the graph, a node listed more than once, and a
/// graph node that no community lists.
pub fn modularity(graph: &Graph, partition: &[Vec<u32>], resolution: f64) -> Result<f64, Error> {
    check_resolution(resolution)?;
    let labels = labels(graph, partition)?;
    let work = Work::new(graph)?;
    Ok(work.q_at(&labels, resolution))
}

#[derive(Debug, Clone, PartialEq)]
/// A heuristic partition and its objective value.
#[non_exhaustive]
pub struct Communities {
    /// Communities with sorted members and lexicographically sorted groups.
    pub partition: Partition,
    /// Weighted modularity of this partition at the declared resolution.
    pub modularity: f64,
}
#[derive(Debug, Clone, Copy)]
/// Resolution for sparse greedy community merging.
///
/// The type may gain fields in a later release, so build it from its default:
///
/// ```
/// let mut settings = marketing::networks::GreedySettings::default();
/// settings.resolution = 0.5;
/// ```
#[non_exhaustive]
pub struct GreedySettings {
    /// Null-model penalty gamma, following Reichardt and Bornholdt (2006); see the module sources.
    pub resolution: f64,
}
impl Default for GreedySettings {
    fn default() -> Self {
        Self { resolution: 1. }
    }
}

#[derive(Clone)]
struct Candidate {
    gain: f64,
    u: usize,
    v: usize,
    vu: usize,
    vv: usize,
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .total_cmp(&other.gain)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
            .then(self.vu.cmp(&other.vu))
            .then(self.vv.cmp(&other.vv))
    }
}

/// Sparse CNM-style agglomeration. Merge adjacent communities with the largest nonnegative
/// delta, including zero. Ties are judged on the computed gains, and the lexicographically
/// smallest pair of minimum member IDs wins when those are equal. Merges with mathematically
/// equal gains can compute to different values. Isolates stay separate. A bounded stale-entry heap avoids dense matrices.
///
/// The heap has a work budget. On some graphs that `Graph::new` admits, greedy
/// refuses with "greedy heap work budget exhausted". One example has 20,000 nodes
/// and 30,000 edges: node 0 joined to each of the other 19,999 nodes, plus a path
/// through nodes 1 to 10,002. There greedy refuses and `louvain` with default
/// settings answers with 85 communities. `louvain` can refuse as well: with the
/// path through all nodes (39,997 edges) both methods refuse, and `louvain`
/// reaches its limit on passes.
///
/// A plain star, one hub joined to every other node with equal weights and no
/// other edge, is a sparse graph that at the default resolution also exhausts the budget once it is
/// large enough. Every merge into the hub pushes the hub's whole remaining neighbourhood onto the
/// heap again, so a star of `n` nodes needs about `n^2 / 2` pushes (derived here from the merge
/// loop). On such a graph use [`louvain`]. It answered stars of 19,000, 20,000, 30,000 and 50,000
/// nodes.
///
/// A network drawn at random gets communities too: see
/// [A method that picks always picks something](crate#a-method-that-picks-always-picks-something).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `resolution` is not finite,
///   non-positive, or exceeds `1e6`, or `graph` is empty or has zero total edge weight.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): heap pushes exceed `MAX_WORK`
///   (`10,000,000`) or `heap.len() >= 2 * MAX_EDGES`.
pub fn greedy(graph: &Graph, settings: GreedySettings) -> Result<Communities, Error> {
    check_resolution(settings.resolution)?;
    let work = Work::new(graph)?;
    let n = work.n;
    let mut adjacency = vec![BTreeMap::<usize, f64>::new(); n];
    let mut totals = work.half_degrees();
    let mut heap = BinaryHeap::new();
    let mut versions = vec![0; n];
    let mut parent: Vec<_> = (0..n).collect();
    let delta = |w: f64, a: f64, b: f64| w - (settings.resolution * a) * (2. * b);
    for &(u, v, w) in &work.edges {
        adjacency[u].insert(v, w);
        adjacency[v].insert(u, w);
        heap.push(Candidate {
            gain: delta(w, totals[u], totals[v]),
            u,
            v,
            vu: 0,
            vv: 0,
        });
    }
    let mut pushes = heap.len();
    while let Some(c) = heap.pop() {
        if versions[c.u] != c.vu || versions[c.v] != c.vv {
            continue;
        }
        if c.gain < 0. {
            break;
        }
        let (u, v) = (c.u, c.v);
        parent[v] = u;
        versions[u] += 1;
        versions[v] += 1;
        totals[u] += totals[v];
        totals[v] = 0.;
        adjacency[u].remove(&v);
        for (j, w) in std::mem::take(&mut adjacency[v]) {
            if j == u {
                continue;
            }
            adjacency[j].remove(&v);
            *adjacency[u].entry(j).or_default() += w;
            let merged = adjacency[u][&j];
            adjacency[j].insert(u, merged);
        }
        for (&j, &w) in &adjacency[u] {
            let (a, b) = (u.min(j), u.max(j));
            pushes += 1;
            if pushes > MAX_WORK || heap.len() >= 2 * super::MAX_EDGES {
                return Err(crate::Error::work_limit(
                    "greedy heap work budget exhausted",
                ));
            }
            heap.push(Candidate {
                gain: delta(w, totals[a], totals[b]),
                u: a,
                v: b,
                vu: versions[a],
                vv: versions[b],
            });
        }
    }
    for i in 0..n {
        let mut root = i;
        while parent[root] != root {
            root = parent[root];
        }
        let mut j = i;
        while parent[j] != j {
            let next = parent[j];
            parent[j] = root;
            j = next;
        }
    }
    let partition = canonical(graph.nodes(), &parent);
    let modularity = modularity(graph, &partition, settings.resolution)?;
    Ok(Communities {
        partition,
        modularity,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Node visit order used by each Louvain sweep.
#[non_exhaustive]
pub enum VisitOrder {
    /// Start each sweep with ascending current-level node IDs; consume no random draws.
    Ascending,
    /// Fresh ascending vector shuffled each sweep with MT19937 draws whose seeding and order match
    /// NumPy's legacy `RandomState`. MT19937 is the Mersenne Twister generator; for it this crate
    /// cites Matsumoto and Nishimura 1998, DOI 10.1145/272991.272995 (not opened).
    /// One continuous stream spans all sweeps and levels. This is not Python random.Random.
    Shuffled {
        /// Seed for the continuous MT19937 shuffle stream.
        seed: u32,
    },
}
#[derive(Debug, Clone, Copy)]
/// Resolution, convergence limits and node visit order.
///
/// The type may gain fields in a later release, so build it from its default:
///
/// ```
/// let mut settings = marketing::networks::LouvainSettings::default();
/// settings.resolution = 1.0;
/// ```
#[non_exhaustive]
pub struct LouvainSettings {
    /// Null-model penalty gamma, following Reichardt and Bornholdt (2006); see the module sources.
    pub resolution: f64,
    /// Stop after a converged level whose modularity gain is at most this value.
    pub threshold: f64,
    /// Maximum sweeps per level, from one through ten thousand.
    pub max_passes: usize,
    /// Maximum contraction levels, from one through one thousand.
    pub max_levels: usize,
    /// Ascending or seeded shuffled node visit order.
    pub order: VisitOrder,
}
impl Default for LouvainSettings {
    fn default() -> Self {
        Self {
            resolution: 1.,
            threshold: 1e-7,
            max_passes: 100,
            max_levels: 100,
            order: VisitOrder::Shuffled { seed: 42 },
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
/// A converged Louvain level and its work counts.
#[non_exhaustive]
pub struct Level {
    /// Partition of original node IDs, canonicalized at every level.
    pub partition: Partition,
    /// Weighted modularity of this partition at the declared resolution.
    pub modularity: f64,
    /// Number of supernodes entering this level.
    pub input_nodes: usize,
    /// Number of edges entering this level, including contracted self-loops.
    pub input_edges: usize,
    /// Number of complete local-move sweeps in this level.
    pub passes: usize,
    /// Number of accepted node moves in this level.
    pub moves: usize,
    /// Total weight of the edges, with internal self-loops once. The weights are normalized to one at graph
    /// admission, so that this is 1 but for the last digits.
    pub normalized_weight: f64,
    /// Q of singleton supernodes before local moves, including contracted loops.
    pub starting_modularity: f64,
}
#[derive(Debug, Clone, PartialEq)]
/// Final Louvain partition and the completed level history.
#[non_exhaustive]
pub struct LouvainResult {
    /// Communities with sorted members and lexicographically sorted groups.
    pub partition: Partition,
    /// Weighted modularity of this partition at the declared resolution.
    pub modularity: f64,
    /// Converged levels with partitions of original node IDs.
    pub levels: Vec<Level>,
}

#[derive(Clone)]
struct Work {
    n: usize,
    edges: Vec<(usize, usize, f64)>,
    gamma: f64,
}
impl Work {
    fn new(graph: &Graph) -> Result<Self, Error> {
        if graph.total_weight() == 0. {
            return Err(fail("modularity is undefined for zero total edge weight"));
        }
        // Dividing by an already rounded total can change exact gain ties when the
        // edge unit changes. Rescale by a power of two, keep the low part of the
        // total, then recover each quotient's residual with one fused operation.
        // The graph's ratio floor (1e-150) keeps the scaled products normal.
        let scale = f64::from_bits(
            graph.total_weight().max(f64::MIN_POSITIVE).to_bits() & 0x7ff0_0000_0000_0000,
        );
        let weights = ExactSum::from_finite(graph.edges().iter().map(|edge| edge.weight / scale));
        let total = weights.sum("scaled graph total overflowed")?;
        let mut rest = weights;
        rest.add(-total);
        let low = rest.sum("scaled graph remainder overflowed")?;
        let edges = graph
            .edges()
            .iter()
            .map(|e| {
                let w = e.weight / scale;
                let q = w / total;
                let residual = (-q).mul_add(total, w) - q * low;
                (
                    graph.nodes().binary_search(&e.u).unwrap(),
                    graph.nodes().binary_search(&e.v).unwrap(),
                    q + residual / total,
                )
            })
            .collect();
        Ok(Self {
            n: graph.nodes().len(),
            edges,
            gamma: 1.,
        })
    }
    fn half_degrees(&self) -> Vec<f64> {
        let mut totals = vec![0.; self.n];
        for &(u, v, w) in &self.edges {
            totals[u] += w * 0.5;
            totals[v] += w * 0.5;
        }
        totals
    }
    fn q(&self, labels: &[usize]) -> f64 {
        self.q_at(labels, self.gamma)
    }
    fn q_at(&self, labels: &[usize], gamma: f64) -> f64 {
        // Exact sums: with hundreds of thousands of edges, plain ones drift by more than `louvain`
        // accepts between two levels.
        let mut totals = vec![ExactSum::new(); self.n];
        let mut q = ExactSum::new();
        for &(u, v, w) in &self.edges {
            totals[labels[u]].add(w * 0.5);
            totals[labels[v]].add(w * 0.5);
            if labels[u] == labels[v] {
                q.add(w);
            }
        }
        // The weights are shares of one, so no sum can overflow. Gamma is at most a million.
        let finite = |sum: &ExactSum| sum.sum("modularity overflowed").unwrap_or(f64::NAN);
        for k in totals.iter().map(finite) {
            q.add(-((gamma * k) * k));
        }
        finite(&q)
    }
    fn contract(&self, labels: &[usize], n: usize) -> Self {
        let mut edges = BTreeMap::<(usize, usize), ExactSum>::new();
        for &(u, v, w) in &self.edges {
            let (a, b) = (labels[u], labels[v]);
            edges.entry((a.min(b), a.max(b))).or_default().add(w);
        }
        Self {
            n,
            edges: edges
                .into_iter()
                .map(|((u, v), w)| (u, v, w.sum("edge weight overflowed").unwrap_or(f64::NAN)))
                .collect(),
            gamma: self.gamma,
        }
    }
}

/// Multilevel Louvain with positive local moves and actual graph contraction.
/// Positive moves require delta > 1e-14. A node moves to the destination with the largest
/// computed score, the lowest community ID winning when computed scores are equal.
/// Mathematically equal scores can compute to different values.
/// Each level converges to a full sweep without a move, or returns an exhaustion error.
///
/// After the local moves of each level, `louvain` recomputes the modularity of the partition
/// on the input graph and refuses with
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) when it is
/// more than `1e-12` below the level's starting modularity, or differs by more than `1e-10`
/// from the same modularity computed on the contracted graph. Such a refusal does not mean that
/// anything is wrong with the graph. The weights between communities and the modularity
/// are added without rounding error, so that these two values stay close on large graphs. On some large graphs neither
/// `louvain` nor [`greedy`] answers: `louvain` can reach its limit on passes
/// ([`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit)).
///
/// A network drawn at random gets communities too: see
/// [A method that picks always picks something](crate#a-method-that-picks-always-picks-something).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `resolution`, `threshold`,
///   `max_passes`, or `max_levels` is out of range, or `graph` is empty or has zero total edge
///   weight.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): node visits exceed `MAX_WORK`
///   (`10,000,000`), or a pass/level limit is exhausted before convergence.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): the
///   modularity check after a level's local moves fails, as described above.
pub fn louvain(graph: &Graph, settings: LouvainSettings) -> Result<LouvainResult, Error> {
    check_resolution(settings.resolution)?;
    if !settings.threshold.is_finite()
        || !(0. ..=1.).contains(&settings.threshold)
        || settings.max_passes == 0
        || settings.max_passes > 10_000
        || settings.max_levels == 0
        || settings.max_levels > 1000
    {
        return Err(fail(
            "Louvain needs threshold in [0,1], 1..10000 passes and 1..1000 levels",
        ));
    }
    let mut work = Work::new(graph)?;
    work.gamma = settings.resolution;
    let mut rng = match settings.order {
        VisitOrder::Ascending => None,
        VisitOrder::Shuffled { seed } => Some(Mt::new(seed)),
    };
    let mut original: Vec<_> = (0..work.n).collect();
    let mut levels = Vec::new();
    let mut operations = 0;
    for _ in 0..settings.max_levels {
        let starting_modularity = work.q(&(0..work.n).collect::<Vec<_>>());
        let local = local_moves(&work, &settings, &mut rng, &mut operations)?;
        let groups = canonical(&(0..work.n as u32).collect::<Vec<_>>(), &local.labels);
        let mut compact = vec![0; work.n];
        for (c, group) in groups.iter().enumerate() {
            for &i in group {
                compact[i as usize] = c;
            }
        }
        for c in &mut original {
            *c = compact[*c];
        }
        let partition = canonical(graph.nodes(), &original);
        let q = modularity(graph, &partition, settings.resolution)?;
        if q + 1e-12 < starting_modularity || (q - work.q(&compact)).abs() > 1e-10 {
            return Err(crate::Error::precision(
                "Louvain arithmetic lost modularity during contraction or local moves",
            ));
        }
        levels.push(Level {
            partition: partition.clone(),
            modularity: q,
            input_nodes: work.n,
            input_edges: work.edges.len(),
            passes: local.passes,
            moves: local.moves,
            normalized_weight: crate::whole::total(
                &work.edges.iter().map(|e| e.2).collect::<Vec<_>>(),
            ),
            starting_modularity,
        });
        if groups.len() == work.n || q - starting_modularity <= settings.threshold {
            return Ok(LouvainResult {
                partition,
                modularity: q,
                levels,
            });
        }
        work = work.contract(&compact, groups.len());
    }
    Err(crate::Error::work_limit(
        "Louvain level limit exhausted before convergence",
    ))
}
struct Local {
    labels: Vec<usize>,
    passes: usize,
    moves: usize,
}
fn local_moves(
    work: &Work,
    settings: &LouvainSettings,
    rng: &mut Option<Mt>,
    operations: &mut usize,
) -> Result<Local, Error> {
    let n = work.n;
    let mut labels: Vec<_> = (0..n).collect();
    let degree = work.half_degrees();
    let mut totals = degree.clone();
    let mut count = vec![1_usize; n];
    let mut empty_ids = EmptyIds::new(n);
    let mut adjacency = vec![Vec::new(); n];
    for &(u, v, w) in &work.edges {
        if u != v {
            adjacency[u].push((v, w));
            adjacency[v].push((u, w));
        }
    }
    for neighbors in &mut adjacency {
        neighbors.sort_unstable_by_key(|e| e.0);
    }
    let mut connected = vec![0.; n];
    let mut touched = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut moves = 0;
    let mut order: Vec<_> = (0..n).collect();
    for pass in 1..=settings.max_passes {
        for (i, value) in order.iter_mut().enumerate() {
            *value = i;
        }
        if let Some(rng) = rng {
            rng.shuffle(&mut order);
        }
        let before = moves;
        for &i in &order {
            *operations += 1;
            if *operations > MAX_WORK {
                return Err(crate::Error::work_limit(
                    "Louvain node visit budget exhausted",
                ));
            }
            let old = labels[i];
            totals[old] -= degree[i];
            count[old] -= 1;
            if count[old] == 0 {
                empty_ids.set(old, true);
            }
            for &(j, w) in &adjacency[i] {
                let c = labels[j];
                if !seen[c] {
                    seen[c] = true;
                    touched.push(c);
                }
                connected[c] += w;
            }
            if !seen[old] {
                seen[old] = true;
                touched.push(old);
            }
            // Crate variant choice (beyond Blondel et al. 2008): allow moving into the lowest empty singleton.
            if let Some(empty) = empty_ids.first().filter(|&c| !seen[c]) {
                seen[empty] = true;
                touched.push(empty);
            }
            touched.sort_unstable();
            let score =
                |c: usize| connected[c] - (2. * settings.resolution * degree[i]) * totals[c];
            let old_score = score(old);
            let mut best = old;
            let mut best_score = old_score;
            for &c in &touched {
                let s = score(c);
                if s > best_score || (s == best_score && c < best) {
                    best = c;
                    best_score = s;
                }
            }
            if best != old && best_score - old_score > MOVE_EPSILON {
                labels[i] = best;
                moves += 1;
            }
            totals[labels[i]] += degree[i];
            count[labels[i]] += 1;
            empty_ids.set(labels[i], false);
            for c in touched.drain(..) {
                connected[c] = 0.;
                seen[c] = false;
            }
        }
        if moves == before {
            return Ok(Local {
                labels,
                passes: pass,
                moves,
            });
        }
    }
    Err(crate::Error::work_limit(
        "Louvain pass limit exhausted before convergence",
    ))
}

// A fixed two-level bit set keeps the smallest vacant label without per-move allocation.
// At MAX_NODES the top level has only 25 words.
struct EmptyIds {
    words: Vec<u64>,
    top: Vec<u64>,
}
impl EmptyIds {
    fn new(n: usize) -> Self {
        let words = vec![0; n.div_ceil(64)];
        let top = vec![0; words.len().div_ceil(64)];
        Self { words, top }
    }
    fn set(&mut self, i: usize, vacant: bool) {
        let word = i / 64;
        if vacant {
            self.words[word] |= 1 << (i % 64);
        } else {
            self.words[word] &= !(1 << (i % 64));
        }
        if self.words[word] == 0 {
            self.top[word / 64] &= !(1 << (word % 64));
        } else {
            self.top[word / 64] |= 1 << (word % 64);
        }
    }
    fn first(&self) -> Option<usize> {
        self.top
            .iter()
            .enumerate()
            .find(|(_, w)| **w != 0)
            .map(|(i, &w)| {
                let word = i * 64 + w.trailing_zeros() as usize;
                word * 64 + self.words[word].trailing_zeros() as usize
            })
    }
}
