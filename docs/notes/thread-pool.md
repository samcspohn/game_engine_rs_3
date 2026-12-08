# Work-stealing thread pool

The scheduler every `parallel_for` in the engine runs on, and what the two
older pools still in the tree are for.

**Simple work-stealing pool, initialised at startup.** `Window::run` calls
`init_pinned_thread_pool` before constructing the winit event loop.
`ENGINE_NUM_THREADS` (or `RAYON_NUM_THREADS`) sets the **total** participant
count including the external/main caller; the pool receives `(total - 1)`
worker threads. It defaults to one per core in the cpuset, because a core's
second thread made physics and staging slower (128 on a 2×64-core EPYC).
Workers and main are each pinned to one CPU, see [Pinning](#pinning), and
`ENGINE_NO_PIN=1` turns that off. Per project rules, bad configuration panics
rather than silently falling back.

The active scheduler is
[`engine_core::util::my_thread_pool`](../../crates/engine-core/src/util/my_thread_pool.rs):
a deliberately minimal work-stealing fork-join pool (~350 lines including
tests). Key properties:

* **`crossbeam_deque` per-worker LIFO + shared injector.** Each worker owns a
  `Worker<Task>` (LIFO) and exposes a `Stealer` to peers. External callers
  (including the main thread) push into a shared `Injector`. Worker threads
  run a tight loop: own deque → injector → rotate through peer stealers →
  spin/yield/park-with-timeout.
* **`parallel_for` splits into one contiguous chunk per worker.** The body is
  captured by reference, exposed to tasks as a thin `*const ()` plus a
  monomorphised `call_body::<F>` function pointer (no `dyn Trait`, no
  `'static` bound on `F`). The dispatching thread blocks in `help_until`
  (work-first — it pops/steals while waiting), guaranteeing the body outlives
  every dereference.
* **Nested parallelism.** A worker that calls `parallel_for` inside a task
  pushes the sub-tasks onto its own deque; `help_until` then pops LIFO
  (depth-first) so children run before peers steal them. Idle workers steal
  across deques to load-balance imbalance.
* **Background tasks.** `spawn_background(f)` enqueues a single long-running
  job onto the current worker's deque (or the injector); a worker picks it up
  and stays in it. Remaining workers continue to service `parallel_for`
  dispatches.
* **Panics propagate.** Each chunk task wraps the user closure in
  `catch_unwind`; the *first* panic payload is stored, `pending` is still
  decremented, and the dispatching thread re-raises with `resume_unwind` after
  the dispatch drains. No silent failures, no permanent deadlocks.
* **Lifecycle is explicit.** `my_thread_pool::global::init(n)` must be called
  once at startup. `pool()` panics if invoked before init (no auto-default).

The older `numa_pool` (NUMA-aware, pinning, epoch-directed slots) and
`thread_pool` (legacy static partitioner) source files are still in the tree
under `engine-core::util` but are no longer wired into the engine's
`parallel_for` callsites — they remain as references for the next iteration
that wants pinning + NUMA placement.


## Split

`parallel_for_split(range, Split { grain, threads, workers }, body)` is
`parallel_for` with three knobs, for work whose items are much heavier than
a transform's.

- **`grain`** is the smallest range an owner claims from its share, and so
  the finest a thief can take. The default is 256. A share smaller than the
  grain is claimed whole, so nothing in it can be stolen.
- **`threads`** caps the participants, the caller included.
- **`workers`** is the range of participants the dispatch may recruit,
  besides the caller. Only those may steal from it too. Otherwise a thread
  of another team scavenges the job and is busy when its own team calls,
  which took the physics solve from 284 to 545 ms.

Slice `k` still goes to the `k`-th lowest idle worker, so back-to-back
dispatches with the same split keep each worker on the same items. The
rayon and orx backends honour only `threads`. Physics uses it for its solver
passes ([physics](physics.md#threads)).

## Late workers

A dispatch used to wait for every worker it claimed, even after the work
was done. A claimed worker that the OS kept off its CPU then stalled the
whole dispatch for a time slice, about 3 ms. That happens whenever a
dispatch claims every CPU of the node, because the desktop's other
processes need some of them.

A worker now takes its assignment from its mailbox with a CAS. If the
dispatcher's own sweep found no work left and members still haven't
finished after `REVOKE_SPINS`, about 1 ms of spinning, it walks the wake
tree and CASes back each assignment not yet taken. It wakes that worker's
children in its place and runs the worker's slice itself. This only happens
with stealing on, because only then has the sweep drained every other
cursor.

Two first tries cost the 1M-shape scene about 10% of its frame rate.

- **Waiting 20 µs.** A parked worker often takes longer than that to wake.
  So the dispatcher took back workers that were about to start, and ran
  their whole subtrees on its own thread.
- **Reading the clock while waiting.** Calling `Instant::now()` in the
  barrier loop slowed `sim_update` from about 200 to 260–300 µs in most
  runs, even when nothing was ever taken back. Counting spins instead costs
  nothing.

**A real-time thread on a pool CPU.** kwin_wayland's main thread is
`SCHED_RR`. A real-time thread wakes on the CPU it last ran on and preempts
whatever normal thread is there, so it never moves to an idle sibling. On
whichever pool CPU it sits, it preempts that worker at every compositor wake.
That worker finishes its share late, and so does its subtree of the wake
tree, which it wakes only once it runs. At 1M shapes looking away, about 3.5%
of `sim_update`s ran 2 to 4 times their usual 150 to 250 µs for this reason.
In 5 s that worker was preempted 23,000 times and waited 1.2 s to run, while
the rest waited under 20 ms. The straggler moves from run to run with kwin.

**Filling behind the tree.** A parent in the wake tree seeds its children's
cursors as it wakes them, so a parent that kwin preempts before it gets there
hid its whole subtree's work from thieves. Now, after about 16 µs at the
barrier (`FILL_SPINS`), the dispatcher fills every member the tree hasn't,
from the last one back. Each worker's mailbox keeps the latest job id that
filled it, set with `fetch_max`, so one filler wins each member. A dispatch
takes its id after it claims its workers, so the ids a worker sees only grow,
and a late parent can't refill a worker that already finished and was
claimed by a later job. A cursor's tag can't do this, because that later job
overwrites it. Taking the id before the claim let a later job's fill hide an
earlier one, which then never woke its worker and hung.

The caller still runs slice 0. With an outside caller that only filled,
`avbd` stepped 25% slower at 80,000 boxes. A body that panics is caught where
it runs and raised again on the caller after the barrier. Before, only the
caller's own slice could panic safely, and a worker's panic hung the barrier.

A worker that kwin preempts once it has claimed its share still holds it,
because 253 tasks over 127 participants is a share under the 256 grain, so
each claims its share whole. Nice doesn't help, because any real-time thread
preempts any normal thread. Workers could only outrank kwin as real-time
threads themselves, which needs privileges a user doesn't have. Pinning each
worker to both threads of its core didn't help either. In 25 s runs no worker
ever moved to its idle sibling, because kwin's bursts are shorter than the 1
ms balancing tick.

Starting the engine with `taskset` set to leave out the cores of kwin's six
real-time threads confirmed it. A user can't move kwin itself, because it
runs with extra capabilities. In 25 s runs at 1M shapes looking away:

| | Slow `sim_update`s | `sim_update` avg / max |
|---|---|---|
| Every core | 2,110, 2,450 | 195 / 776, 197 / 862 µs |
| kwin's 6 cores left out | 129, 66 | 171 / 515, 171 / 369 µs |

Frame rate was the same, about 2,220 FPS.

Filling, in 25 s runs with every core in use:

| | 1M shapes, looking away | Fountain, 100k/s | `avbd`, 80k boxes |
|---|---|---|---|
| Tree only (before) | 2,250 FPS, 98–133 slow sims | 809–828 FPS | 34.4, 35.5 ms |
| Dispatcher fills behind the tree | 2,249 FPS, 76–140 slow sims | 832, 833 FPS | 32.5, 32.7 ms |
| Dispatcher fills from the back at once, runs no slice | no change | 670 FPS | |

Filling at once raced the tree. Both did their atomic marking on the same
lines, and the dispatcher's 126 serial stores to other cores' lines reached
many workers later than the tree would have. Filling every cursor before
publishing cost 2 to 3 µs on every dispatch, and `native` physics, which
dispatches often, stepped 3% slower. How many frames are slow depends mostly
on where kwin sits. Earlier runs of the same scene had 2,000 to 3,400 slow
frames with either build, and two runs of one build drawing 1M shapes had 9
and 2,345. A fountain run sometimes holds near 500 FPS with either build,
because one or two workers whose slices hold the most projectiles finish at
2 ms while the rest are long done.

**A grain of 1 for the sweep was 3 times slower.** It let a worker claim one
task at a time, so a preempted owner's second task could be stolen. But then
any owner a little behind lost its second task to a thief, whose cache then
held that task's data, so the owner was slower again the next frame. The
mapping of workers to ranges never settled, and `sim_update` went from 145
to 444 µs on every frame. The 256 grain is what keeps a share with its owner.

`ENGINE_POOL_TRACE=<us>` prints each dispatch from outside the pool that
takes longer than that. It shows when the caller's own part was done, the
three workers that started last and the three that finished last, and how
many never started because the dispatcher took their slice back.

## Pinning

`ThreadPool::pinned` pins worker `i` to `cpus[i + 1]`, and
`init_pinned_thread_pool` then pins main to `cpus[0]`. `cores_first` orders
the CPUs so every core's first thread comes before any core's second. A
dispatch recruits the lowest workers, so one of one thread per core lands on
separate cores. With both sockets on, that spreads it over both, where node
order put it on node 0's two threads per core. At 1M physics boxes on 128
threads that was 301 ms a step against 272 ms
([physics](physics.md#stalls-on-all-128-threads)). Threads the
engine spawns from main afterwards, like `sclk-monitor` and the poke
socket, call `unpin_current_thread` so they don't share main's CPU. Only
the mypool backend pins, so another backend needs `ENGINE_NO_PIN=1`.

**Cores left to real-time threads.** At startup `numa::realtime_cpus` reads
`/proc` for the CPUs other processes' real-time threads last ran on, such as
kwin's and PipeWire's, and `cores_without` leaves those whole cores out of
the pool. Such a thread wakes on its last CPU again, so with no worker on its
core it never preempts one. Leaving out only its hardware thread is not
enough. At 2,200 FPS kwin's main thread is busy with our own presents, and
the worker on the other thread of its core then ran every sweep about 95 µs
slower. Here it leaves out 11 of 128 cores. At 1M shapes looking away, three
of four runs had 61 to 82 slow `sim_update`s against 2,284 and 2,446, with
the floor 5 µs higher. The fourth held a 288 µs floor for the whole run with
no real-time thread on a pool core, for a reason not yet found.

**Linux and Windows.** `util::numa` reads the nodes, cores and allowed CPUs
from `/sys` on Linux and from `GetSystemCpuSetInformation` on Windows, so
the defaults, `cores_first` and node teams work the same on both. A Windows
CPU index is its processor group times 64 plus its place in the group, so
machines over 64 CPUs (several groups) get distinct indices. Windows pins
with `SetThreadGroupAffinity`, which binds within one group only. A set over
several groups falls back to a CPU set hint, used only to widen a helper
thread. Differences from Linux:

* A new Windows thread doesn't take its creator's CPUs. So narrowing main to
  spawn a node-local pool, as the GPU-node confinement does, would not work
  there. It doesn't arise yet, because Windows doesn't look for the GPU's
  node.
* Physics can't move pages to a node (no `mbind`). A team's buffer lands
  where its own threads first write it, which is the team's node unless the
  allocator hands back memory touched elsewhere.
* CPUs that Game Mode keeps for another process are left out. A `start
  /affinity` mask is honoured only within main's own group.

None of this has run on Windows yet, only `cargo check --target
x86_64-pc-windows-gnu` of engine-core and engine-physics.

`global::node_teams(n)` cuts participants `0..n` into runs on one NUMA
node each, from the CPUs the pool was pinned to. Physics gives each run its
own share of the solve and its own memory
([physics](physics.md#one-solver-per-socket)). An unpinned pool is one team
with no node.

`global::slot()` gives the calling thread a number no other thread holds
while it runs pool work. A mypool worker keeps its participant number for
life, a rayon thread is its index plus one, and every thread outside the
pool is 0. So a buffer per slot is written by one thread only, and on a
pinned pool it stays on that thread's node. Physics keeps its contacts that
way ([physics](physics.md#shared-phases-on-both-sockets)).

Unpinned, two of the pool's own threads could land on one CPU, a busy one
and one spinning while idle. They then took turns in 3 ms time slices.
That only hurts when a dispatch recruits every CPU, because then nothing is
spare. Physics on 128 threads showed it as bursts of 100–280 ms steps a few
times a minute, where 64 threads had none. Main was the last unpinned
participant, and it caused the same bursts by moving onto a worker's CPU.

At 80,000 boxes in `avbd` on 128 physics threads, over 60 s:

| | p50 step | p99 step | Steps over 80 ms |
|---|---|---|---|
| Unpinned | 27.0 ms | 35–133 ms | 3–24 |
| Workers and main pinned | 27.3 ms | 35.9 ms | 0 |

A pinned pool also leaves the kernel's automatic NUMA balancing.
`init_pinned` sets main's memory policy to `MPOL_LOCAL`, and every thread
started after it inherits that. Pages still land where they are first
touched. But the balancer skips a thread with its own policy, and so it stops
unmapping pages to find out who reads them. A pinned thread already reads
its own memory, so the balancer had nothing to fix. It still cost 80–95 ms
about once a run, when it unmapped the 1M-key buffer of the island sort
just before the sort wrote it. `MempolicyGuard` puts the thread back on
`MPOL_LOCAL` when it drops, not on the default.

Per-entity arrays are bound to the node that sweeps them instead, see
[numa-placement](numa-placement.md).

Pinning also sped up the scenes where nothing stalled. The 1M-shape scene
went from about 2,245 to 2,277 FPS, and 10,000 physics boxes from about
2,500 to 5,700 FPS.
