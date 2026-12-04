//! A bounding volume tree, rebuilt from scratch rather than updated.

use std::sync::atomic::{AtomicBool, Ordering};

use glam::{Vec3, Vec4};

use crate::par::{self, Shared};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Aabb {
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

    pub fn union(self, o: Self) -> Self {
        Self {
            min: self.min.min(o.min),
            max: self.max.max(o.max),
        }
    }

    pub fn overlaps(&self, o: &Self) -> bool {
        self.min.cmple(o.max).all() && o.min.cmple(self.max).all()
    }

    /// How far along a ray from `origin` it enters the box, if before `max`. `inv` is one over its direction.
    pub fn enter(&self, origin: Vec3, inv: Vec3, max: f32) -> Option<f32> {
        let (a, b) = ((self.min - origin) * inv, (self.max - origin) * inv);
        let near = a.min(b).max_element().max(0.0);
        (near <= a.max(b).min_element().min(max)).then_some(near)
    }

    fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
}

/// Up to four boxes, laid out so one box is checked against all of them at once.
pub(super) struct Four {
    min: [Vec4; 3],
    max: [Vec4; 3],
}

impl Four {
    /// Note: a missing box is empty, so nothing overlaps it.
    pub fn new(boxes: impl Iterator<Item = Aabb>) -> Self {
        let (mut min, mut max) = ([Vec4::INFINITY; 3], [Vec4::NEG_INFINITY; 3]);
        for (k, b) in boxes.take(4).enumerate() {
            for a in 0..3 {
                (min[a][k], max[a][k]) = (b.min[a], b.max[a]);
            }
        }
        Self { min, max }
    }

    /// Bit `k` is set when box `k` overlaps `b`.
    pub fn hits(&self, b: &Aabb) -> u32 {
        let lanes = (0..3).map(|a| {
            self.min[a].cmple(Vec4::splat(b.max[a])) & Vec4::splat(b.min[a]).cmple(self.max[a])
        });
        lanes.reduce(|x, y| x & y).unwrap().bitmask()
    }
}

/// A leaf holds items `first..first + count`.
/// An internal node's children are the next node and node `first`, and `count` is `INTERNAL` plus its left child's items.
#[derive(Clone, Copy)]
struct Node {
    aabb: Aabb,
    first: u32,
    count: u32,
}

const LEAF: usize = 4;
const INTERNAL: u32 = 1 << 31;
/// Subtrees with more items than this go to separate threads.
const PARALLEL: usize = 2048;

type Item = (Aabb, u32);

/// Note: every buffer is kept from step to step, because fresh ones cost as much as the sort in page faults.
#[derive(Default)]
pub(crate) struct Bvh {
    nodes: Vec<Node>,
    items: Vec<Item>,
    unsorted: Vec<Item>,
    sort: Sort,
}

/// The radix sort's buffers.
#[derive(Default)]
pub(super) struct Sort {
    pub keys: Vec<(u32, u32)>,
    spare: Vec<(u32, u32)>,
    /// Where each chunk's run of each digit starts, before the digits below it are added.
    column: Vec<u32>,
}

/// The node slots a tree over `n` items gets. A part's splits fall where its curve keys do, so it gets room for any.
fn slots(n: usize) -> usize {
    match n <= PARALLEL {
        true => 2 * n.max(1) - 1,
        false => 1 + slots(n / 2) + slots(n - n / 2),
    }
}

impl Bvh {
    /// Builds over the items `fill` leaves in the buffer it is handed.
    pub fn build(&mut self, fill: impl FnOnce(&mut Vec<Item>)) {
        fill(&mut self.unsorted);
        curve_order(&self.unsorted, &mut self.sort, &mut self.items);
        let empty = Node {
            aabb: Aabb::around(Vec3::ZERO, Vec3::ZERO),
            first: 0,
            count: 0,
        };
        // Note: unused slots are never read, so last step's nodes are kept rather than cleared.
        let count = if self.items.is_empty() {
            0
        } else {
            slots(self.items.len())
        };
        self.nodes.resize(count, empty);
        if count > 0 {
            self.build_nodes();
        }
    }

    /// Bounds every part on its own thread, then climbs to the root.
    /// The second thread to reach a node above the parts bounds it and climbs on, and the first stops there.
    fn build_nodes(&mut self) {
        let (mut tops, mut parts) = (Vec::new(), Vec::new());
        cut(0, 0, self.items.len(), NO_PARENT, &mut tops, &mut parts);
        let reached: Vec<AtomicBool> = tops.iter().map(|_| AtomicBool::new(false)).collect();
        let nodes = Shared::new(&mut self.nodes);
        let (items, keys) = (&self.items, &self.sort.keys);
        let one = par::Work {
            grain: 1,
            per_thread: 1,
        };
        par::split(parts.len(), one, |r| {
            for &Part {
                node,
                item,
                len,
                parent,
            } in &parts[r]
            {
                let range = item..item + len;
                bound(&nodes, &items[range.clone()], &keys[range], node, item);
                let mut at = parent;
                while at != NO_PARENT && reached[at as usize].swap(true, Ordering::AcqRel) {
                    let Top {
                        node,
                        right,
                        mid,
                        parent,
                    } = tops[at as usize];
                    // SAFETY: both children are bounded, and only the second thread here writes the node.
                    unsafe {
                        let aabb = nodes.read(node + 1).aabb.union(nodes.read(right).aabb);
                        let (first, count) = (right as u32, INTERNAL | mid);
                        nodes.write(node, Node { aabb, first, count });
                    }
                    at = parent;
                }
            }
        });
    }

    /// Note: in tree order, not the order they were built from.
    pub fn items(&self) -> &[Item] {
        &self.items
    }

    pub fn query(&self, aabb: &Aabb, mut f: impl FnMut(&Aabb, u32)) {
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
            if n.count & INTERNAL == 0 {
                let range = n.first as usize..(n.first + n.count) as usize;
                for (b, id) in &self.items[range] {
                    if b.overlaps(aabb) {
                        f(b, *id);
                    }
                }
            } else {
                stack[top] = n.first;
                stack[top + 1] = at + 1;
                top += 2;
            }
        }
    }

    /// Calls `f` with each item whose box a ray enters before `max`, and `f` returns `max` lowered to its hit.
    pub fn ray(
        &self,
        origin: Vec3,
        direction: Vec3,
        mut max: f32,
        mut f: impl FnMut(u32, f32) -> f32,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let inv = direction.recip();
        let mut stack = [0u32; 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let at = stack[top];
            let n = self.nodes[at as usize];
            if n.aabb.enter(origin, inv, max).is_none() {
                continue;
            }
            if n.count & INTERNAL == 0 {
                for (b, id) in &self.items[n.first as usize..(n.first + n.count) as usize] {
                    if b.enter(origin, inv, max).is_some() {
                        max = f(*id, max);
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
    pub fn query_after(&self, at: usize, aabb: &Aabb, mut f: impl FnMut(&Aabb, u32)) {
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
            if node.count & INTERNAL == 0 {
                let range = (lo as usize).max(at + 1)..(lo + n) as usize;
                for (b, id) in &self.items[range] {
                    if b.overlaps(aabb) {
                        f(b, *id);
                    }
                }
            } else {
                let half = node.count & !INTERNAL;
                stack[top] = (node.first, lo + half, n - half);
                stack[top + 1] = (at_node + 1, lo, half);
                top += 2;
            }
        }
    }
}

/// `items` sorted along a Z-order curve through their centers into `out`, by a parallel radix sort.
fn curve_order(items: &[Item], sort: &mut Sort, out: &mut Vec<Item>) {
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
    par::fill_into(&mut sort.keys, items.len(), par::BODIES, |i| {
        let q = ((items[i].0.center() - lo) * scale).as_uvec3();
        (spread(q.x) | spread(q.y) << 1 | spread(q.z) << 2, i as u32)
    });
    radix_sort(sort, 30);
    par::fill_into(out, items.len(), par::BODIES, |i| {
        items[sort.keys[i].1 as usize]
    });
}

/// The low 10 bits of `x`, with two zero bits after each.
fn spread(x: u32) -> u32 {
    let x = (x | x << 16) & 0x0300_00ff;
    let x = (x | x << 8) & 0x0300_f00f;
    let x = (x | x << 4) & 0x030c_30c3;
    (x | x << 2) & 0x0924_9249
}

/// Bits sorted per pass, so the 30-bit curve keys take three passes.
const DIGIT: u32 = 10;

/// Sorts by the first field's low `bits`, at most 30, and keeps equal keys in order.
/// So the result doesn't depend on the thread count.
pub(super) fn radix_sort(sort: &mut Sort, bits: u32) {
    let Sort {
        keys,
        spare: out,
        column,
    } = sort;
    const CHUNK: usize = 8192;
    const DIGITS: usize = 1 << DIGIT;
    let n = keys.len();
    let chunks = n.div_ceil(CHUNK);
    let one = par::Work {
        grain: 1,
        per_thread: 1,
    };
    out.resize(n, (0, 0));
    assert!(bits <= 30, "a key of {bits} bits");
    for shift in (0..bits).step_by(DIGIT as usize) {
        let digit = |k: &(u32, u32)| (k.0 >> shift) as usize & (DIGITS - 1);
        let src = &*keys;
        let part = |c: usize| &src[c * CHUNK..((c + 1) * CHUNK).min(n)];
        let counts = par::fill(chunks, one, |c| {
            let mut h = vec![0u32; DIGITS];
            part(c).iter().for_each(|k| h[digit(k)] += 1);
            h
        });
        // Note: each digit sums down the chunks on its own, and then adds the digits before it.
        column.resize(chunks * DIGITS, 0);
        let col = Shared::new(column);
        let digits = par::Work {
            grain: 16,
            per_thread: 16,
        };
        let totals = par::fill(DIGITS, digits, |d| {
            (0..chunks).fold(0, |sum, c| {
                // SAFETY: each digit writes its own column.
                unsafe { col.write(c * DIGITS + d, sum) };
                sum + counts[c][d]
            })
        });
        drop(col);
        let base: Vec<u32> = totals
            .iter()
            .scan(0, |sum, &t| Some(std::mem::replace(sum, *sum + t)))
            .collect();
        let dst = Shared::new(out);
        par::split(chunks, one, |r| {
            for c in r {
                let mut at: Vec<u32> = (0..DIGITS)
                    .map(|d| base[d] + column[c * DIGITS + d])
                    .collect();
                for k in part(c) {
                    // SAFETY: each chunk writes only the places its counts reserved.
                    unsafe { dst.write(at[digit(k)] as usize, *k) };
                    at[digit(k)] += 1;
                }
            }
        });
        std::mem::swap(keys, out);
    }
}

/// Builds the subtree over `items` with its root at `node`, and returns its bounds and the slots it used.
/// It splits where the highest bit of the curve keys changes, so a split follows space rather than item count.
/// `item` is where `items` starts in the whole tree.
fn bound(
    nodes: &Shared<Node>,
    items: &[Item],
    keys: &[(u32, u32)],
    node: usize,
    item: usize,
) -> (Aabb, usize) {
    if items.len() <= LEAF {
        let aabb = items.iter().fold(items[0].0, |a, (b, _)| a.union(*b));
        let (first, count) = (item as u32, items.len() as u32);
        // SAFETY: each part writes only its own nodes.
        unsafe { nodes.write(node, Node { aabb, first, count }) };
        return (aabb, 1);
    }
    let mid = match keys[0].0 ^ keys[keys.len() - 1].0 {
        0 => items.len() / 2,
        diff => {
            let bit = 1 << (31 - diff.leading_zeros());
            keys.partition_point(|k| k.0 & bit == 0)
        }
    };
    let (left, used_left) = bound(nodes, &items[..mid], &keys[..mid], node + 1, item);
    let right = node + 1 + used_left;
    let (r, used_right) = bound(nodes, &items[mid..], &keys[mid..], right, item + mid);
    let aabb = left.union(r);
    let (first, count) = (right as u32, INTERNAL | mid as u32);
    // SAFETY: as above.
    unsafe { nodes.write(node, Node { aabb, first, count }) };
    (aabb, 1 + used_left + used_right)
}

const NO_PARENT: u32 = u32::MAX;

/// A node above the parts, with its right child, its left child's items and its parent's index among these.
#[derive(Clone, Copy)]
struct Top {
    node: usize,
    right: usize,
    mid: u32,
    parent: u32,
}

/// A subtree left for one thread, with its root node, its items and the `Top` above it.
#[derive(Clone, Copy)]
struct Part {
    node: usize,
    item: usize,
    len: usize,
    parent: u32,
}

/// Splits `len` items at `item` at the middle until each part has at most `PARALLEL` items.
fn cut(
    node: usize,
    item: usize,
    len: usize,
    parent: u32,
    tops: &mut Vec<Top>,
    parts: &mut Vec<Part>,
) {
    if len <= PARALLEL {
        parts.push(Part {
            node,
            item,
            len,
            parent,
        });
        return;
    }
    let mid = len / 2;
    let right = node + 1 + slots(mid);
    let at = tops.len() as u32;
    tops.push(Top {
        node,
        right,
        mid: mid as u32,
        parent,
    });
    cut(node + 1, item, mid, at, tops, parts);
    cut(right, item + mid, len - mid, at, tops, parts);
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
                (seed >> (seed % 24) & 0x3fff_ffff, i)
            })
            .collect();
        let mut want = keys.clone();
        want.sort_by_key(|k| k.0);
        let mut sort = Sort {
            keys,
            ..Sort::default()
        };
        radix_sort(&mut sort, 30);
        let keys = sort.keys;
        assert!(keys == want);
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
        tree.build(|v| v.clone_from(&items));
        for _ in 0..200 {
            let probe = Aabb::around(point(), Vec3::splat(3.0));
            let mut found = Vec::new();
            tree.query(&probe, |_, i| found.push(i));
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
