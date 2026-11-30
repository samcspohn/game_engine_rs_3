//! A bounding volume tree, rebuilt from scratch rather than updated.

use glam::Vec3;

use crate::par::{self, Shared};

#[derive(Clone, Copy, Debug)]
pub(super) struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn around(center: Vec3, half: Vec3) -> Self {
        Self {
            min: center - half,
            max: center + half,
        }
    }

    pub fn grow(self, by: f32) -> Self {
        Self {
            min: self.min - by,
            max: self.max + by,
        }
    }

    fn union(self, o: Self) -> Self {
        Self {
            min: self.min.min(o.min),
            max: self.max.max(o.max),
        }
    }

    fn overlaps(&self, o: &Self) -> bool {
        self.min.cmple(o.max).all() && o.min.cmple(self.max).all()
    }

    fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
}

/// A leaf has `count > 0` and holds items `first..first + count`.
/// An internal node's children are the next node and node `first`.
#[derive(Clone, Copy)]
struct Node {
    aabb: Aabb,
    first: u32,
    count: u32,
}

const LEAF: usize = 4;
/// Subtrees with more items than this split at the middle of the curve order, and build their halves on separate threads.
const PARALLEL: usize = 2048;

type Item = (Aabb, u32);

#[derive(Default)]
pub(super) struct Bvh {
    nodes: Vec<Node>,
    items: Vec<Item>,
}

/// How many nodes a tree over `n` items has, since each split is at the median.
fn node_count(n: usize) -> usize {
    counts(n).0
}

/// `node_count` of `n` and `n + 1`. Both split into halves of `n / 2` or one more, so one level costs one step.
fn counts(n: usize) -> (usize, usize) {
    if n < LEAF {
        return (1, 1);
    }
    let (half, more) = counts(n / 2);
    let even = 1 + 2 * half;
    let odd = 1 + half + more;
    match n % 2 {
        _ if n == LEAF => (1, odd),
        0 => (even, odd),
        _ => (odd, 1 + 2 * more),
    }
}

impl Bvh {
    pub fn build(&mut self, items: Vec<Item>) {
        self.items = if items.len() > PARALLEL {
            curve_order(&items)
        } else {
            items
        };
        let empty = Node {
            aabb: Aabb::around(Vec3::ZERO, Vec3::ZERO),
            first: 0,
            count: 0,
        };
        // Note: the build writes every node, so last step's are kept rather than cleared.
        let count = if self.items.is_empty() {
            0
        } else {
            node_count(self.items.len())
        };
        self.nodes.resize(count, empty);
        if count > 0 {
            self.build_nodes();
        }
    }

    /// Builds every subtree of at most `PARALLEL` items in one dispatch, then bounds the nodes above them.
    fn build_nodes(&mut self) {
        let (mut tops, mut parts) = (Vec::new(), Vec::new());
        cut(
            &mut self.nodes,
            &mut self.items,
            0,
            0,
            &mut tops,
            &mut parts,
        );
        let n = parts.len();
        let shared = Shared::new(&mut parts);
        let one = par::Work {
            grain: 1,
            per_thread: 1,
        };
        par::split(n, one, |r| {
            for i in r {
                // SAFETY: the pool hands out each index once.
                let (nodes, items, node_base, item_base) = unsafe { shared.get(i) };
                split(nodes, items, *node_base, *item_base);
            }
        });
        drop(parts);
        // Note: `tops` lists parents before children, so in reverse each child is bounded first.
        for &(top, right) in tops.iter().rev() {
            let aabb = self.nodes[top + 1].aabb.union(self.nodes[right].aabb);
            self.nodes[top] = Node {
                aabb,
                first: right as u32,
                count: 0,
            };
        }
    }

    /// Note: in tree order, not the order they were built from.
    pub fn items(&self) -> &[Item] {
        &self.items
    }

    pub fn query(&self, aabb: &Aabb, mut f: impl FnMut(u32)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let at = stack[top];
            let n = self.nodes[at as usize];
            if !n.aabb.overlaps(aabb) {
                continue;
            }
            if n.count > 0 {
                let range = n.first as usize..(n.first + n.count) as usize;
                for (b, id) in &self.items[range] {
                    if b.overlaps(aabb) {
                        f(*id);
                    }
                }
            } else {
                stack[top] = n.first;
                stack[top + 1] = at + 1;
                top += 2;
            }
        }
    }

    /// `query` over only the items after position `at` in tree order, so a tree queried
    /// against itself finds each pair once. A subtree holding only earlier items is skipped.
    pub fn query_after(&self, at: usize, aabb: &Aabb, mut f: impl FnMut(u32)) {
        if self.nodes.is_empty() {
            return;
        }
        // Note: a node's items are `lo..lo + n`, and its left child holds the first half.
        let mut stack = [(0u32, 0u32, 0u32); 64];
        stack[0] = (0, 0, self.items.len() as u32);
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let (at_node, lo, n) = stack[top];
            if (lo + n) as usize <= at + 1 {
                continue;
            }
            let node = self.nodes[at_node as usize];
            if !node.aabb.overlaps(aabb) {
                continue;
            }
            if node.count > 0 {
                let range = (lo as usize).max(at + 1)..(lo + n) as usize;
                for (b, id) in &self.items[range] {
                    if b.overlaps(aabb) {
                        f(*id);
                    }
                }
            } else {
                let half = n / 2;
                stack[top] = (node.first, lo + half, n - half);
                stack[top + 1] = (at_node + 1, lo, half);
                top += 2;
            }
        }
    }
}

/// `items` sorted along a Z-order curve through their centers, by a parallel radix sort.
fn curve_order(items: &[Item]) -> Vec<Item> {
    const CHUNK: usize = 1024;
    let part = |c: usize| &items[c * CHUNK..((c + 1) * CHUNK).min(items.len())];
    let one = par::Work {
        grain: 1,
        per_thread: 4,
    };
    let bounds = par::fill(items.len().div_ceil(CHUNK), one, |c| {
        let centers = part(c).iter().map(|(b, _)| b.center());
        centers.fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(p), hi.max(p)))
    });
    let (lo, hi) = bounds.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), b| {
        (lo.min(b.0), hi.max(b.1))
    });
    let scale = Vec3::splat(1023.0) / (hi - lo).max(Vec3::splat(1e-6));
    let mut keys = par::fill(items.len(), par::BODIES, |i| {
        let q = ((items[i].0.center() - lo) * scale).as_uvec3();
        (spread(q.x) | spread(q.y) << 1 | spread(q.z) << 2, i as u32)
    });
    radix_sort(&mut keys);
    par::fill(items.len(), par::BODIES, |i| items[keys[i].1 as usize])
}

/// The low 10 bits of `x`, with two zero bits after each.
fn spread(x: u32) -> u32 {
    let x = (x | x << 16) & 0x0300_00ff;
    let x = (x | x << 8) & 0x0300_f00f;
    let x = (x | x << 4) & 0x030c_30c3;
    (x | x << 2) & 0x0924_9249
}

/// Sorts by the first field and keeps equal keys in order, so the result doesn't depend on the thread count.
fn radix_sort(keys: &mut Vec<(u32, u32)>) {
    const CHUNK: usize = 1024;
    let n = keys.len();
    let chunks = n.div_ceil(CHUNK);
    let one = par::Work {
        grain: 1,
        per_thread: 4,
    };
    let mut out = vec![(0u32, 0u32); n];
    for shift in [0, 8, 16, 24] {
        let digit = |k: &(u32, u32)| (k.0 >> shift & 0xff) as usize;
        let src = &*keys;
        let part = |c: usize| &src[c * CHUNK..((c + 1) * CHUNK).min(n)];
        let counts = par::fill(chunks, one, |c| {
            let mut h = [0u32; 256];
            part(c).iter().for_each(|k| h[digit(k)] += 1);
            h
        });
        // Note: each digit sums down the chunks on its own, and then adds the digits before it.
        let mut column = vec![0u32; chunks * 256];
        let col = Shared::new(&mut column);
        let totals = par::fill(256, one, |d| {
            (0..chunks).fold(0, |sum, c| {
                // SAFETY: each digit writes its own column.
                unsafe { col.write(c * 256 + d, sum) };
                sum + counts[c][d]
            })
        });
        drop(col);
        let base: Vec<u32> = totals
            .iter()
            .scan(0, |sum, &t| Some(std::mem::replace(sum, *sum + t)))
            .collect();
        let dst = Shared::new(&mut out);
        par::split(chunks, one, |r| {
            for c in r {
                let mut at: [u32; 256] = std::array::from_fn(|d| base[d] + column[c * 256 + d]);
                for k in part(c) {
                    // SAFETY: each chunk writes only the places its counts reserved.
                    unsafe { dst.write(at[digit(k)] as usize, *k) };
                    at[digit(k)] += 1;
                }
            }
        });
        std::mem::swap(keys, &mut out);
    }
}

/// Builds the subtree over `items` into `nodes`, whose first node is its root.
/// `node_base` and `item_base` are where both slices start in the whole tree.
fn split(nodes: &mut [Node], items: &mut [Item], node_base: usize, item_base: usize) {
    let aabb = items.iter().fold(items[0].0, |a, (b, _)| a.union(*b));
    if items.len() <= LEAF {
        let count = items.len() as u32;
        nodes[0] = Node {
            aabb,
            first: item_base as u32,
            count,
        };
        return;
    }
    let (lo, hi) = items
        .iter()
        .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), (b, _)| {
            (lo.min(b.center()), hi.max(b.center()))
        });
    let size = hi - lo;
    let axis = if size.x > size.y && size.x > size.z {
        0
    } else if size.y > size.z {
        1
    } else {
        2
    };
    let mid = items.len() / 2;
    items.select_nth_unstable_by(mid, |a, b| {
        a.0.center()[axis].total_cmp(&b.0.center()[axis])
    });
    let left_nodes = node_count(mid);
    let (root, rest) = nodes.split_first_mut().unwrap();
    *root = Node {
        aabb,
        first: (node_base + 1 + left_nodes) as u32,
        count: 0,
    };
    let (left, right) = rest.split_at_mut(left_nodes);
    let (li, ri) = items.split_at_mut(mid);
    split(left, li, node_base + 1, item_base);
    split(right, ri, node_base + 1 + left_nodes, item_base + mid);
}

/// A subtree left for one thread to build, as its nodes and items and where both start in the whole tree.
type Part<'a> = (&'a mut [Node], &'a mut [Item], usize, usize);

/// Splits items already in curve order at the middle until each part has at most `PARALLEL` items.
/// So the top of the tree takes no pass over its items. Each node split here goes in `tops` with its right child.
fn cut<'a>(
    nodes: &'a mut [Node],
    items: &'a mut [Item],
    node_base: usize,
    item_base: usize,
    tops: &mut Vec<(usize, usize)>,
    parts: &mut Vec<Part<'a>>,
) {
    if items.len() <= PARALLEL {
        parts.push((nodes, items, node_base, item_base));
        return;
    }
    let mid = items.len() / 2;
    let left_nodes = node_count(mid);
    let right_base = node_base + 1 + left_nodes;
    tops.push((node_base, right_base));
    let (left, right) = nodes[1..].split_at_mut(left_nodes);
    let (li, ri) = items.split_at_mut(mid);
    cut(left, li, node_base + 1, item_base, tops, parts);
    cut(right, ri, right_base, item_base + mid, tops, parts);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix_sort_matches_a_stable_sort() {
        let _pool = super::super::tests::lock();
        let mut seed = 7u32;
        let mut keys: Vec<(u32, u32)> = (0..50_000)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> (seed % 24), i)
            })
            .collect();
        let mut want = keys.clone();
        want.sort_by_key(|k| k.0);
        radix_sort(&mut keys);
        assert!(keys == want);
    }

    #[test]
    fn node_count_matches_splitting_at_the_median() {
        fn by_splitting(n: usize) -> usize {
            match n <= LEAF {
                true => 1,
                false => 1 + by_splitting(n / 2) + by_splitting(n - n / 2),
            }
        }
        for n in 1..5000 {
            assert_eq!(node_count(n), by_splitting(n), "{n} items");
        }
    }

    #[test]
    fn a_tree_built_in_parts_finds_the_same_items_as_a_scan() {
        let _pool = super::super::tests::lock();
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let mut point = || Vec3::new(next(), next(), next()) * 100.0;
        let items: Vec<Item> = (0..10_000)
            .map(|i| (Aabb::around(point(), Vec3::splat(0.5)), i))
            .collect();
        let mut tree = Bvh::default();
        tree.build(items.clone());
        for _ in 0..200 {
            let probe = Aabb::around(point(), Vec3::splat(3.0));
            let mut found = Vec::new();
            tree.query(&probe, |i| found.push(i));
            found.sort();
            let want: Vec<u32> = items
                .iter()
                .filter(|(b, _)| b.overlaps(&probe))
                .map(|(_, i)| *i)
                .collect();
            assert_eq!(found, want);
        }
    }
}
