# NUMA placement of per-entity arrays

Every per-entity array is written first by the main thread at the frame
boundary, where spawns are built. Placement is first-touch and the pinned pool
is out of the kernel's NUMA balancing ([thread-pool](thread-pool.md#pinning)),
so before this change all of them sat on main's node. The workers on the other
socket then swept and staged their half of the entities from remote memory.

## How it binds

- **Who sweeps what.** `parallel_for` gives slice `v` of its tasks to
  participant `v` when every worker is idle, and participant `p` is pinned to
  `cpus[p]`. So `parallel::global::sweep_nodes(words, words_per_task)` works
  out the node that sweeps each run of entity indices without watching a
  dispatch. With one participant per core on two sockets that is two runs,
  the low half of the entities on node 0 and the high half on node 1.
- **Sweep and staging agree.** The component sweep and the TRS staging both
  split with `bitmap_task_layout` over the hierarchy's words, which is what
  lets a worker stage the transforms it just swept
  ([frame-loop](frame-loop.md#sharing-the-pool-with-physics)). Binding
  follows the same split, so both read their own node.
- **What is bound.** Each swept component storage's slots and active bitmap,
  and the hierarchy's positions, rotations, scales, metadata, locks and four
  dirty bitmaps. A storage with no `update` or `physics_update` is never
  swept, so it is left alone.
- **When.** `World::place` runs after `apply_pending` at the boundary. A
  `Placed` record per array remembers its allocation and runs. It binds again
  only when the allocation moved or a boundary shifted by more than 1/32 of
  the array, because binding moves pages on the main thread. The last run
  reaches to the capacity, so slots pushed later land where they will be
  swept.
- **Not followed.** While a physics step holds some participants, a frame's
  dispatch splits over fewer of them, so a run can be swept from the other
  node for that frame.

## Knobs

- `ENGINE_NUMA_BIND=off|components|all` picks what is bound. `all`, the
  default, also binds the transform arrays the staging reads. A failed bind
  panics and names this knob.
- `ENGINE_NUMA_TRACE=1` logs each binding with its size, time, and how many
  resident pages of each run sit off its node.

## What it measured

On the 2×64-core machine, the mean of the last 8 FPS lines of a 28 s run.
Pairs are two runs of the same build.

| Scene | Bind | FPS | `host_staging` | `sim_update` |
|---|---|---|---|---|
| `--shapes 1000000` | off | 880, 872 | 667, 667 µs | 232, 241 µs |
| | all | 880, 881 | 653, 662 µs | 237, 269 µs |
| `--shapes 4000000` | off | 317, 346 | 2136, 2138 µs | 921, 652 µs |
| | all | 350, 325 | 2119, 2091 µs | 647, 890 µs |
| `--shapes 1000000`, `ENGINE_CULL_AWAY=1` | off | 2168, 2145 | 92, 92 µs | 266, 283 µs |
| | all | 2136, 2211 | 93, 85 µs | 278, 168 µs |
| `--fountain 100000` | off | 757 | 184 µs | 938 µs |
| | components | 756 | 190 µs | 934 µs |
| | all | 750 | 198 µs | 924 µs |
| `--fountain 100000`, `ENGINE_CULL_AWAY=1` | off | 779 | 158 µs | 935 µs |
| | all | 783 | 172 µs | 904 µs |

At `--fountain 1000000`, about 6M projectiles, with 40 s runs:

| Bind | FPS | `sim_update` | Spawns a frame | `host_staging` | GPU scatter |
|---|---|---|---|---|---|
| off | 34, 31 | 11.8, 13.5 ms | 6.8, 8.0 ms | 2.7, 1.9 ms | 4.08, 4.35 ms |
| all | 37, 37 | 11.4, 11.5 ms | 6.0, 6.2 ms | 2.1, 2.3 ms | 4.08, 4.00 ms |

- **It pays once the sweep outgrows the caches.** 6M entities is about
  600 MB of swept data, and binding gave 10 to 15% more frames and steadier
  spawns. The staging and the GPU scatter didn't move.
- **Below that, no difference beyond run-to-run noise.** `sim_update` at 1M
  and 4M jumps between two levels from run to run with either setting.
- **A likely reason.** Each worker sweeps the same entities every frame, and
  its share of 1M entities is about 0.8 MB, which stays in its own caches.
  Where the pages live only matters when they miss cache.
- **What binding costs.** 42 ms once for the 1M-shape spawn. The fountain's
  climb to 600k projectiles rebinds each array about 40 times in its first
  5 s, 146 ms in all and at most 9 ms per array, then never again.
- **Every page landed.** The trace found no resident page off its node after
  any bind.
