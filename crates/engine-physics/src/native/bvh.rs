//! A bounding volume tree, rebuilt from scratch rather than updated.

use glam::Vec3;
use parking_lot::Mutex;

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
/// Forking stops this many levels down, which is 128 subtrees and under the pool's nesting limit of 8.
const FORKS: u32 = 7;

type Item = (Aabb, u32);

#[derive(Default)]
pub(super) struct Bvh {
    nodes: Vec<Node>,
    items: Vec<Item>,
}

/// How many nodes a tree over `n` items has, since each split is at the median.
fn node_count(n: usize) -> usize {
    if n <= LEAF {
        1
    } else {
        1 + node_count(n / 2) + node_count(n - n / 2)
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
        self.nodes.clear();
        if !self.items.is_empty() {
            self.nodes.resize(node_count(self.items.len()), empty);
            split(&mut self.nodes, &mut self.items, 0, 0, FORKS);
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
        let mut at = vec![[0u32; 256]; chunks];
        let mut sum = 0;
        for d in 0..256 {
            for c in 0..chunks {
                at[c][d] = sum;
                sum += counts[c][d];
            }
        }
        let dst = Shared::new(&mut out);
        par::split(chunks, one, |r| {
            for c in r {
                let mut at = at[c];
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
fn split(nodes: &mut [Node], items: &mut [Item], node_base: usize, item_base: usize, forks: u32) {
    if items.len() > PARALLEL && forks > 0 {
        return split_middle(nodes, items, node_base, item_base, forks - 1);
    }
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
    split(left, li, node_base + 1, item_base, 0);
    split(right, ri, node_base + 1 + left_nodes, item_base + mid, 0);
}

/// Splits items already in curve order at the middle, builds both halves on separate threads,
/// and bounds the node by its children. So the top of the tree takes no pass over its items.
fn split_middle(
    nodes: &mut [Node],
    items: &mut [Item],
    node_base: usize,
    item_base: usize,
    forks: u32,
) {
    let mid = items.len() / 2;
    let left_nodes = node_count(mid);
    let (root, rest) = nodes.split_first_mut().unwrap();
    let (left, right) = rest.split_at_mut(left_nodes);
    let (li, ri) = items.split_at_mut(mid);
    {
        let halves = [
            (&mut *left, li, node_base + 1, item_base),
            (&mut *right, ri, node_base + 1 + left_nodes, item_base + mid),
        ]
        .map(|h| Mutex::new(Some(h)));
        par::split(
            2,
            par::Work {
                grain: 1,
                per_thread: 1,
            },
            |r| {
                for i in r {
                    let (n, it, nb, ib) = halves[i].lock().take().unwrap();
                    split(n, it, nb, ib, forks);
                }
            },
        );
    }
    *root = Node {
        aabb: left[0].aabb.union(right[0].aabb),
        first: (node_base + 1 + left_nodes) as u32,
        count: 0,
    };
}
