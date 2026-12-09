//! Spreads physics loops over the engine's thread pool.

use std::cell::Cell;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use engine_core::util::numa_mem;
pub(super) use engine_core::util::parallel::global::Team;
use engine_core::util::parallel::{Split, global};
use parking_lot::Mutex;

/// The most threads one dispatch may recruit, set by `ENGINE_PHYSICS_THREADS`.
/// Note: the whole pool by default, which is one thread per core unless `ENGINE_NUM_THREADS` says more.
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let set = std::env::var("ENGINE_PHYSICS_THREADS").ok();
        let n = set.map_or(global::num_threads(), |n| {
            n.parse().expect("ENGINE_PHYSICS_THREADS must be a number")
        });
        n.clamp(1, global::num_threads())
    })
}

/// The frame keeps this fraction of the physics threads while a step runs.
const FRAME_SHARE: usize = 8;

/// The participants a step recruits from, above the frame's share.
pub(super) fn workers() -> Range<usize> {
    let end = threads();
    end / FRAME_SHARE..end
}

/// Runs `f` on the physics share of the pool, which the frame's dispatches leave alone meanwhile.
pub(crate) fn on_physics<R>(f: impl FnOnce() -> R) -> R {
    static RUNNING: Mutex<usize> = Mutex::new(0);
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            let mut running = RUNNING.lock();
            *running -= 1;
            if *running == 0 {
                global::reserve_from(usize::MAX);
            }
        }
    }
    let w = workers();
    {
        let mut running = RUNNING.lock();
        if *running == 0 {
            global::reserve_from(w.start);
        }
        *running += 1;
    }
    let _done = Done;
    let outer = TEAM.replace(Some((w.start, w.end)));
    let out = f();
    TEAM.set(outer);
    out
}

/// The physics threads cut into one team per NUMA node, in participant order.
pub(super) fn teams() -> &'static [Team] {
    static TEAMS: OnceLock<Vec<Team>> = OnceLock::new();
    TEAMS.get_or_init(find_teams)
}

#[cfg(not(test))]
fn find_teams() -> Vec<Team> {
    global::node_teams(workers())
}

/// Note: tests cut the threads in two, on two nodes where the machine has them, so the team paths run anywhere.
#[cfg(test)]
fn find_teams() -> Vec<Team> {
    let w = workers();
    let (start, end) = (w.start, w.end.max(w.start + 2));
    let mid = (start + end) / 2;
    let nodes = engine_core::util::numa::NumaTopology::detect().map_or(1, |t| t.num_nodes());
    let node = |i: u32| (nodes > 1).then_some(i);
    let team = |i: u32, threads: Range<usize>| Team {
        node: node(i),
        threads,
    };
    vec![team(0, start..mid), team(1, mid..end)]
}

thread_local! {
    /// The team this thread's splits recruit from, inside `on_teams`.
    static TEAM: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

/// Runs `f(t)` for every team `t` at once, each on a thread of that team.
/// A split inside `f` recruits only that team, so it stays on one node.
pub(super) fn on_teams(f: impl Fn(usize) + Sync) {
    spread(teams(), 0, &f);
}

fn spread(teams: &[Team], first: usize, f: &(impl Fn(usize) + Sync)) {
    if let [team] = teams {
        let outer = TEAM.replace(Some((team.threads.start, team.threads.end)));
        f(first);
        TEAM.set(outer);
        return;
    }
    let mid = teams.len() / 2;
    // Note: any idle thread of the other half leads it, because waiting on one thread stalled whole steps.
    let split = Split {
        grain: 1,
        threads: 2,
        workers: teams[mid].threads.clone(),
    };
    global::parallel_for_split(0..2, split, |r| {
        for half in r {
            match half {
                0 => spread(&teams[..mid], first, f),
                _ => spread(&teams[mid..], first + mid, f),
            }
        }
    });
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
    let (workers, cap) = recruits();
    let threads = cap.min(n.div_ceil(work.per_thread.max(1)));
    if threads <= 1 {
        if n > 0 {
            f(0..n);
        }
        return;
    }
    let split = Split {
        grain: work.grain,
        threads,
        workers,
    };
    global::parallel_for_split(0..n, split, f);
}

/// The participants a dispatch may recruit, and how many of them.
fn recruits() -> (Range<usize>, usize) {
    match TEAM.get() {
        Some((start, end)) => (start..end, end - start),
        None => (0..usize::MAX, threads()),
    }
}

/// The most blocks a thread's share of a phase is cut into, so threads that finish early can take some.
/// Note: a block is at least `Work::grain` items.
const BLOCKS: usize = 32;

/// Runs `f(p, r)` over `0..sizes[p]` for each phase `p` in order, all in one dispatch.
/// A phase starts once the one before has finished, so it sees that phase's writes.
/// Thread `s` takes share `s` of every phase, so it touches the same items each pass.
pub(super) fn split_phases(
    sizes: &[usize],
    work: Work,
    f: impl Fn(usize, Range<usize>) + Sync + Send,
) {
    let (workers, cap) = recruits();
    let most = sizes.iter().copied().max().unwrap_or(0);
    let shares = cap.min(most.div_ceil(work.per_thread.max(1)));
    if shares <= 1 {
        for (p, &n) in sizes.iter().enumerate().filter(|(_, n)| **n > 0) {
            f(p, 0..n);
        }
        return;
    }
    let ks: Vec<usize> = sizes
        .iter()
        .map(|n| (n / (shares * work.grain.max(1))).clamp(1, BLOCKS))
        .collect();
    let first: Vec<usize> = ks
        .iter()
        .scan(0, |at, k| {
            let f = *at;
            *at += k * shares;
            Some(f)
        })
        .collect();
    let started: Vec<AtomicBool> = (0..ks.iter().sum::<usize>() * shares)
        .map(|_| AtomicBool::new(false))
        .collect();
    let left: Vec<AtomicUsize> = ks.iter().map(|k| AtomicUsize::new(k * shares)).collect();
    let run = |p: usize, b: usize| {
        let flag = &started[first[p] + b];
        if !flag.load(Ordering::Relaxed) && !flag.swap(true, Ordering::Relaxed) {
            let blocks = ks[p] * shares;
            f(p, sizes[p] * b / blocks..sizes[p] * (b + 1) / blocks);
            left[p].fetch_sub(1, Ordering::Release);
        }
    };
    // Note: a thread takes others' blocks from the back, and their owners work from the front.
    let phase = |p: usize, s: usize| {
        let k = ks[p];
        (s * k..(s + 1) * k).for_each(|b| run(p, b));
        (1..shares)
            .flat_map(|v| ((s + v) % shares * k..((s + v) % shares + 1) * k).rev())
            .for_each(|b| run(p, b));
        while left[p].load(Ordering::Acquire) > 0 {
            std::hint::spin_loop();
        }
    };
    let split = Split {
        grain: 1,
        threads: shares,
        workers,
    };
    global::parallel_for_split(0..shares, split, |r| {
        for s in r {
            (0..sizes.len()).for_each(|p| phase(p, s));
        }
    });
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
    empty_with_room(out, total);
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
    empty_with_room(out, n);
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

/// A map of `len` entries holding `at(k)` at `list[k]`, and `rest` everywhere else.
/// Note: `list` must hold each index once.
pub(super) fn invert(
    len: usize,
    rest: u32,
    list: &[u32],
    at: impl Fn(usize) -> u32 + Sync,
) -> Vec<u32> {
    let mut out = fill(len, BODIES, |_| rest);
    let shared = Shared::new(&mut out);
    split(list.len(), BODIES, |r| {
        for k in r {
            // SAFETY: `list` holds each index once.
            unsafe { shared.write(list[k] as usize, at(k)) };
        }
    });
    out
}

/// One buffer per team, each bound to its team's NUMA node before anything touches it.
/// Note: kept from step to step, so a part is bound only when it grows.
pub(super) struct Placed<T> {
    parts: Vec<Vec<T>>,
}

impl<T> Default for Placed<T> {
    fn default() -> Self {
        Self { parts: Vec::new() }
    }
}

impl<T: Send + Sync> Placed<T> {
    /// Refills team `t`'s part with `f(t, j)` for `j` in `0..lens[t]`, every team at once on its own threads.
    pub fn fill(&mut self, lens: &[usize], work: Work, f: impl Fn(usize, usize) -> T + Sync) {
        assert_eq!(lens.len(), teams().len(), "one length per team");
        self.parts.resize_with(lens.len(), Vec::new);
        let parts = Shared::new(&mut self.parts);
        on_teams(|t| {
            // SAFETY: each team takes its own part.
            let part = unsafe { parts.get(t) };
            if empty_with_room(part, lens[t]) {
                place(part, t);
            }
            fill_into(part, lens[t], work, |j| f(t, j));
        });
    }

    /// Sizes team `t`'s part to `lens[t]` items and hands `write` each part's room, so nothing is written twice.
    /// SAFETY: `write` must write every item of every part.
    pub unsafe fn write_all(
        &mut self,
        lens: &[usize],
        write: impl FnOnce(&[Shared<'_, MaybeUninit<T>>]),
    ) {
        assert_eq!(lens.len(), teams().len(), "one length per team");
        self.parts.resize_with(lens.len(), Vec::new);
        for (t, part) in self.parts.iter_mut().enumerate() {
            if empty_with_room(part, lens[t]) {
                place(part, t);
            }
        }
        let room: Vec<_> = (self.parts.iter_mut().zip(lens))
            .map(|(p, &n)| Shared::new(&mut p.spare_capacity_mut()[..n]))
            .collect();
        write(&room);
        drop(room);
        for (part, &n) in self.parts.iter_mut().zip(lens) {
            // SAFETY: the caller wrote every item.
            unsafe { part.set_len(n) };
        }
    }

    pub fn part(&self, t: usize) -> &[T] {
        &self.parts[t]
    }

    /// How many resident pages were checked, and how many sit off their team's node.
    #[cfg(test)]
    pub fn misplaced(&self) -> (usize, usize) {
        let parts = self.parts.iter().zip(teams());
        let on_node = parts.filter_map(|(p, team)| Some((p, team.node?)));
        on_node.fold((0, 0), |(checked, wrong), (p, node)| {
            let bytes = p.capacity() * size_of::<T>();
            let (c, w) = numa_mem::verify_residency_single_node(p.as_ptr().cast(), bytes, node)
                .expect("read page residency");
            (checked + c, wrong + w)
        })
    }

    /// Each team's part, for writing from that team's threads.
    pub fn shared(&mut self) -> Vec<Shared<'_, T>> {
        self.parts.iter_mut().map(|p| Shared::new(p)).collect()
    }
}

/// Empties `v` with room for `n`, and says whether that took a new allocation.
/// Note: growing in place would copy the whole old allocation on one thread, and fault the new one in there too.
fn empty_with_room<T>(v: &mut Vec<T>, n: usize) -> bool {
    v.clear();
    if v.capacity() >= n {
        return false;
    }
    *v = Vec::with_capacity(n.max(2 * v.capacity()));
    let bytes = v.capacity() * size_of::<T>();
    // Note: the allocator maps a buffer this big on its own, so the advice touches nothing else.
    if bytes >= 32 << 20 {
        // Note: a kernel without huge pages runs on small ones, which only fault in slower.
        let _ = numa_mem::advise_huge_pages(v.as_mut_ptr().cast(), bytes);
    }
    true
}

/// Binds the whole allocation of team `t`'s part to the team's node, before anything touches it.
fn place<T>(part: &mut Vec<T>, t: usize) {
    let Some(node) = teams()[t].node else {
        return;
    };
    let bytes = part.capacity() * size_of::<T>();
    // Note: only Linux can move pages. Elsewhere a part's pages land where its team first writes them, on its node.
    if !cfg!(target_os = "linux") {
        return;
    }
    numa_mem::mbind_to_node(part.as_mut_ptr().cast(), bytes, node).unwrap_or_else(|e| {
        panic!(
            "binding a physics buffer to node {node} failed: {e}. ENGINE_NO_PIN=1 turns teams off"
        )
    });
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

    /// SAFETY: no other thread writes index `i` while the reference lives.
    pub unsafe fn peek(&self, i: usize) -> &T {
        assert!(i < self.len);
        unsafe { &*self.ptr.add(i) }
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
