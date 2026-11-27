//! Spreads the backend's loops over the engine's thread pool.

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use engine_core::util::parallel::global;
use parking_lot::Mutex;

/// How many of the pool's threads one dispatch may use, set by `ENGINE_PHYSICS_THREADS`.
/// Note: every dispatch waits for each thread it takes, so one preempted thread stalls the step.
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let set = std::env::var("ENGINE_PHYSICS_THREADS").ok();
        let n = set.map_or(32, |n| {
            n.parse().expect("ENGINE_PHYSICS_THREADS must be a number")
        });
        n.clamp(1, global::num_threads())
    })
}

/// Runs `f` over `0..n` in blocks of `block` items on the engine's pool.
/// Note: a single block runs on the calling thread, so small scenes skip the dispatch.
pub(super) fn blocks(n: usize, block: usize, f: impl Fn(Range<usize>) + Sync + Send) {
    let count = n.div_ceil(block);
    if count <= 1 {
        if n > 0 {
            f(0..n);
        }
        return;
    }
    // Threads take the next block until none are left, so a slow block doesn't hold up the rest.
    let next = AtomicUsize::new(0);
    global::parallel_for(0..count.min(threads()), |_| {
        loop {
            let b = next.fetch_add(1, Ordering::Relaxed);
            if b >= count {
                break;
            }
            f(b * block..((b + 1) * block).min(n));
        }
    });
}

/// Joins what each block returns, in the same order a single thread would.
pub(super) fn collect<T: Send>(
    n: usize,
    block: usize,
    f: impl Fn(Range<usize>) -> Vec<T> + Sync + Send,
) -> Vec<T> {
    let parts = Mutex::new(Vec::new());
    blocks(n, block, |r| {
        let start = r.start;
        let out = f(r);
        parts.lock().push((start, out));
    });
    let mut parts = parts.into_inner();
    parts.sort_unstable_by_key(|p| p.0);
    let mut starts = Vec::with_capacity(parts.len());
    let total = parts.iter().fold(0, |at, p| {
        starts.push(at);
        at + p.1.len()
    });
    let parts: Vec<Mutex<Vec<T>>> = parts.into_iter().map(|p| Mutex::new(p.1)).collect();
    let mut out = Vec::with_capacity(total);
    {
        let spare = Shared::new(&mut out.spare_capacity_mut()[..total]);
        blocks(parts.len(), 1, |r| {
            for i in r {
                let part = std::mem::take(&mut *parts[i].lock());
                for (k, v) in part.into_iter().enumerate() {
                    // SAFETY: each part fills its own range of `out`.
                    unsafe { spare.get(starts[i] + k) }.write(v);
                }
            }
        });
    }
    // SAFETY: the parts cover `0..total` exactly.
    unsafe { out.set_len(total) };
    out
}

/// Fills `0..n` with `f(i)`, in parallel.
pub(super) fn fill<T: Send>(
    n: usize,
    block: usize,
    f: impl Fn(usize) -> T + Sync + Send,
) -> Vec<T> {
    let mut out = Vec::with_capacity(n);
    {
        let spare = Shared::new(&mut out.spare_capacity_mut()[..n]);
        blocks(n, block, |r| {
            for i in r {
                // SAFETY: each index is in exactly one block.
                unsafe { spare.get(i) }.write(f(i));
            }
        });
    }
    // SAFETY: every slot in `0..n` was written above.
    unsafe { out.set_len(n) };
    out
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
