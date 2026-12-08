//! Binds per-entity arrays to the NUMA nodes of the threads that sweep them.
//! `ENGINE_NUMA_BIND` picks what is bound and `ENGINE_NUMA_TRACE=1` logs each binding.
//! See docs/notes/numa-placement.md.

use std::ops::Range;
use std::sync::LazyLock;
use std::time::Instant;

use super::numa_mem;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scope {
    Off,
    Components,
    /// Components and the transform arrays the staging reads.
    All,
}

pub fn scope() -> Scope {
    static SCOPE: LazyLock<Scope> =
        LazyLock::new(|| match std::env::var("ENGINE_NUMA_BIND").as_deref() {
            Ok("off") => Scope::Off,
            Ok("components") => Scope::Components,
            Ok("all") | Err(_) => Scope::All,
            Ok(other) => panic!("ENGINE_NUMA_BIND={other}: expected off, components or all"),
        });
    *SCOPE
}

fn trace() -> bool {
    static TRACE: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("ENGINE_NUMA_TRACE").is_some());
    *TRACE
}

/// Where one array was last bound.
#[derive(Default)]
pub struct Placed {
    at: usize,
    runs: Vec<(Range<usize>, u32)>,
}

impl Placed {
    /// Binds the allocation of `v` by `runs` of its element indices, unless it is bound close to that already.
    /// The first run is stretched to the start and the last to the capacity, so later pushes land where they are swept.
    pub fn place<T>(&mut self, name: &str, v: &Vec<T>, runs: &[(Range<usize>, u32)]) {
        if runs.is_empty() {
            return;
        }
        let cap = v.capacity();
        let mut runs: Vec<_> = runs
            .iter()
            .map(|(r, n)| (r.start.min(cap)..r.end.min(cap), *n))
            .collect();
        runs[0].0.start = 0;
        runs.last_mut().unwrap().0.end = cap;
        let at = v.as_ptr() as usize;
        // Note: a boundary that moved less than 1/32 of the array isn't worth moving pages for.
        let slack = cap / 32;
        let near = |(a, n): &(Range<usize>, u32), (b, m): &(Range<usize>, u32)| {
            n == m && a.start.abs_diff(b.start) <= slack && a.end.abs_diff(b.end) <= slack
        };
        let same =
            self.runs.len() == runs.len() && self.runs.iter().zip(&runs).all(|(a, b)| near(a, b));
        if (self.at == at && same) || size_of::<T>() == 0 {
            return;
        }
        let start = Instant::now();
        let size = size_of::<T>();
        for (r, node) in &runs {
            let ptr = (at + r.start * size) as *mut u8;
            numa_mem::mbind_to_node(ptr, r.len() * size, *node).unwrap_or_else(|e| {
                panic!("binding {name} to node {node} failed: {e}. ENGINE_NUMA_BIND=off turns binding off")
            });
        }
        if trace() {
            let took = start.elapsed();
            let resident = runs.iter().map(|(r, node)| {
                let ptr = (at + r.start * size) as *const u8;
                let (checked, wrong) =
                    numa_mem::verify_residency_single_node(ptr, r.len() * size, *node)
                        .expect("read page residency");
                format!(
                    "N{node} {}..{} {}/{checked} pages off",
                    r.start, r.end, wrong
                )
            });
            let resident: Vec<String> = resident.collect();
            eprintln!(
                "numa: bound {name} {:.1} MB in {:.2} ms: {}",
                (cap * size) as f64 / (1 << 20) as f64,
                took.as_secs_f64() * 1e3,
                resident.join(", ")
            );
        }
        (self.at, self.runs) = (at, runs);
    }
}

/// `runs` of entity indices as runs of the 32-entity words of a bitmap.
pub fn words(runs: &[(Range<usize>, u32)]) -> Vec<(Range<usize>, u32)> {
    runs.iter()
        .map(|(r, n)| (r.start / 32..r.end.div_ceil(32), *n))
        .collect()
}
