//! A bounding volume tree, rebuilt from scratch rather than updated.

use glam::Vec3;
use parking_lot::Mutex;

use super::par;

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
/// Subtrees with more items than this build their two halves on separate threads.
const PARALLEL: usize = 2048;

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
        self.items = items;
        let empty = Node {
            aabb: Aabb::around(Vec3::ZERO, Vec3::ZERO),
            first: 0,
            count: 0,
        };
        self.nodes.clear();
        if !self.items.is_empty() {
            self.nodes.resize(node_count(self.items.len()), empty);
            split(&mut self.nodes, &mut self.items, 0, 0);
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
    let parallel = items.len() > PARALLEL;
    let (root, rest) = nodes.split_first_mut().unwrap();
    *root = Node {
        aabb,
        first: (node_base + 1 + left_nodes) as u32,
        count: 0,
    };
    let (left, right) = rest.split_at_mut(left_nodes);
    let (li, ri) = items.split_at_mut(mid);
    let halves = [
        (left, li, node_base + 1, item_base),
        (right, ri, node_base + 1 + left_nodes, item_base + mid),
    ];
    if parallel {
        let halves = halves.map(|h| Mutex::new(Some(h)));
        par::split(
            2,
            par::Work {
                grain: 1,
                per_thread: 1,
            },
            |r| {
                for i in r {
                    let (n, it, nb, ib) = halves[i].lock().take().unwrap();
                    split(n, it, nb, ib);
                }
            },
        );
    } else {
        for (n, it, nb, ib) in halves {
            split(n, it, nb, ib);
        }
    }
}
