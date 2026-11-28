//! Spreads physics loops over the engine's thread pool.

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use engine_core::util::numa;
use engine_core::util::parallel::{Split, global};
use parking_lot::Mutex;

/// The most threads one dispatch may recruit, set by `ENGINE_PHYSICS_THREADS`.
/// Note: one per core by default, because a core's second thread made every pile slower.
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let set = std::env::var("ENGINE_PHYSICS_THREADS").ok();
        let cores = global::num_threads() / numa::threads_per_core();
        let n = set.map_or(cores, |n| {
            n.parse().expect("ENGINE_PHYSICS_THREADS must be a number")
        });
        n.clamp(1, global::num_threads())
    })
}

/// How a loop's items are shared out. A dispatch recruits one thread per `per_thread` items.
/// A thread that finishes early steals `grain` items at a time from the others.
#[derive(Clone, Copy)]
pub(super) struct Work {
    pub grain: usize,
    pub per_thread: usize,
}

/// Solver constraints, the heaviest items per pass.
pub(super) const CONSTRAINTS: Work = Work {
    grain: 8,
    per_thread: 32,
};
/// Passes over bodies, which are cheap per body.
pub(super) const BODIES: Work = Work {
    grain: 64,
    per_thread: 256,
};
/// Tree leaves, each queried against both trees for contacts.
pub(super) const LEAVES: Work = Work {
    grain: 16,
    per_thread: 32,
};

/// Runs `f` over `0..n` on the engine's pool, with one contiguous share per thread.
/// Note: a loop of one thread's worth runs on the calling thread, so small scenes skip the dispatch.
pub(super) fn split(n: usize, work: Work, f: impl Fn(Range<usize>) + Sync + Send) {
    let threads = threads().min(n.div_ceil(work.per_thread.max(1)));
    if threads <= 1 {
        if n > 0 {
            f(0..n);
        }
        return;
    }
    let split = Split {
        grain: work.grain,
        threads,
    };
    global::parallel_for_split(0..n, split, f);
}

/// Joins what each call of `f` returns, in the same order a single thread would.
pub(super) fn collect<T: Send>(
    n: usize,
    work: Work,
    f: impl Fn(Range<usize>) -> Vec<T> + Sync + Send,
) -> Vec<T> {
    let mut out = Vec::new();
    collect_into(&mut out, n, work, f);
    out
}

/// `collect`, into `out`'s allocation.
pub(super) fn collect_into<T: Send>(
    out: &mut Vec<T>,
    n: usize,
    work: Work,
    f: impl Fn(Range<usize>) -> Vec<T> + Sync + Send,
) {
    // Note: a mutex here put every thread to sleep several times a step at 128 threads.
    let mut parts = Vec::with_capacity(n);
    let count = AtomicUsize::new(0);
    {
        let spare = Shared::new(&mut parts.spare_capacity_mut()[..n]);
        split(n, work, |r| {
            let at = count.fetch_add(1, Ordering::Relaxed);
            // SAFETY: each call of `f` gets its own index, and there are at most `n` calls.
            unsafe { spare.get(at) }.write((r.start, f(r)));
        });
    }
    // SAFETY: the first `count` slots were written above.
    unsafe { parts.set_len(count.into_inner()) };
    parts.sort_unstable_by_key(|p| p.0);
    let mut starts = Vec::with_capacity(parts.len());
    let total = parts.iter().fold(0, |at, p| {
        starts.push(at);
        at + p.1.len()
    });
    let parts: Vec<Mutex<Vec<T>>> = parts.into_iter().map(|p| Mutex::new(p.1)).collect();
    out.clear();
    out.reserve(total);
    {
        let spare = Shared::new(&mut out.spare_capacity_mut()[..total]);
        split(
            parts.len(),
            Work {
                grain: 1,
                per_thread: 1,
            },
            |r| {
                for i in r {
                    let part = std::mem::take(&mut *parts[i].lock());
                    for (k, v) in part.into_iter().enumerate() {
                        // SAFETY: each part fills its own range of `out`.
                        unsafe { spare.get(starts[i] + k) }.write(v);
                    }
                }
            },
        );
    }
    // SAFETY: the parts cover `0..total` exactly.
    unsafe { out.set_len(total) };
}

/// Fills `0..n` with `f(i)`, in parallel.
pub(super) fn fill<T: Send>(n: usize, work: Work, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    let mut out = Vec::new();
    fill_into(&mut out, n, work, f);
    out
}

/// `fill`, into `out`'s allocation.
/// Note: a buffer this big would be unmapped and faulted back in every step.
pub(super) fn fill_into<T: Send>(
    out: &mut Vec<T>,
    n: usize,
    work: Work,
    f: impl Fn(usize) -> T + Sync + Send,
) {
    out.clear();
    out.reserve(n);
    {
        let spare = Shared::new(&mut out.spare_capacity_mut()[..n]);
        split(n, work, |r| {
            for i in r {
                // SAFETY: the pool hands out each index once.
                unsafe { spare.get(i) }.write(f(i));
            }
        });
    }
    // SAFETY: every slot in `0..n` was written above.
    unsafe { out.set_len(n) };
}

/// A slice that several threads write, each at indices no other thread touches.
pub(super) struct Shared<'a, T> {
    ptr: *mut T,
    len: usize,
    _life: PhantomData<&'a mut [T]>,
}

unsafe impl<T: Send> Send for Shared<'_, T> {}
unsafe impl<T: Send> Sync for Shared<'_, T> {}

impl<'a, T> Shared<'a, T> {
    pub fn new(s: &'a mut [T]) -> Self {
        Self {
            ptr: s.as_mut_ptr(),
            len: s.len(),
            _life: PhantomData,
        }
    }

    /// SAFETY: no other thread uses index `i` while the reference lives.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get(&self, i: usize) -> &mut T {
        assert!(i < self.len);
        unsafe { &mut *self.ptr.add(i) }
    }

    /// SAFETY: no other thread uses any index in `r` while the slice lives.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, r: Range<usize>) -> &mut [T] {
        assert!(r.start <= r.end && r.end <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(r.start), r.len()) }
    }

    /// SAFETY: no other thread writes index `i` at the same time.
    pub unsafe fn read(&self, i: usize) -> T
    where
        T: Copy,
    {
        assert!(i < self.len);
        unsafe { self.ptr.add(i).read() }
    }

    /// SAFETY: no other thread reads or writes index `i` at the same time.
    pub unsafe fn write(&self, i: usize, v: T) {
        assert!(i < self.len);
        unsafe { self.ptr.add(i).write(v) }
    }
}
