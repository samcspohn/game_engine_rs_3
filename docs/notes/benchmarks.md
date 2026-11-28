# Stress benchmarks and measured frame times

How to reproduce the numbers, and what the numbers are.

## Running one

`test-game` accepts `--shapes N` to spawn an `N`-entity grid (and
`--static-scene` to skip the per-frame `Rotator` updates). `--glb <path>`
loads a glTF scene template and spawns one instance at the origin —
placeholder meshes appear immediately and each primitive streams in as its
background decode completes. Entities cycle round-robin through cube / sphere
/ cylinder `MeshRenderer`s (`crates/test-game/assets/{cube,sphere,cylinder}`),
exercising concurrent async mesh loads and a multi-slot
`MultiDrawIndexedIndirect` once they resolve. Use `ENGINE_NUM_THREADS=1` (or
its back-compat alias `RAYON_NUM_THREADS=1`) to compare single- vs
multi-threaded staging writes.

`editor` accepts `--stress N --worlds W`, which spawns `N` spinning cubes as
one grid cut into `W` worlds, all composited through a single camera — the
drawn set is identical at every `W`, so only the number of per-world scatter
dispatches changes. It is what measured the world-major → stage-major scatter
change
([`docs/notes/scatter-overlap-bench.md`](../notes/scatter-overlap-bench.md)):
at 16 worlds and 1M entities the scatter went 580 → 336 µs, and the per-world
cost 17 → 1.9 µs.

```sh
cargo run --release -p test-game -- --shapes 100000
ENGINE_NUM_THREADS=1 cargo run --release -p test-game -- --shapes 100000
```

## Editor UI, idle

What an editor frame costs with one document open and nothing being touched.
This is the number [ui-events](ui-events.md) exists for: the UI was
re-binding every visible row and re-formatting every inspector value on every
frame, and the equality gate only stopped the result reaching the GPU.

| | before | after |
|---|---|---|
| `sim_update` (FPS line, avg) | ~14 µs | **1.2 µs** |
| UI + taffy self time | ~8% of samples, ~20% of the main thread | **0.4% of samples** |
| frame | 0.135 ms (~7 400 FPS) | 0.132 ms (~7 580 FPS) |

The frame barely moved because it is bound by `acquire` (~29 µs) and
`host_staging` (~14 µs); what went away was CPU the editor was spending to
produce values nothing uploaded. What is left of the UI on the main thread is
`UiGpu::write_staging`, `run_layout` and one taffy entry, none above 0.21%.

To reproduce, build the editor the way `make editor` does (`-C
prefer-dynamic`, `CARGO_TARGET_DIR=target/editor`) and run the **binary**
rather than `cargo run`, so `perf` sees it:

```sh
R=$PWD
STD=$(dirname $(find ~/.rustup -name 'libstd-*.so' | head -1))
export LD_LIBRARY_PATH=$R/target/editor/editor:$R/target/editor/editor/deps:$STD
cd crates/test-game
perf record -F 999 -o /tmp/ui.data $R/target/editor/editor/editor --project .
perf report -i /tmp/ui.data --stdio --no-children | grep -E "::ui::|taffy"
```

`libstd-*.so` has to be found by hash — the `prefer-dynamic` build links the
nightly toolchain's, which is not the one `rustc --print sysroot` names.
Three counters make the claim testable rather than visual:
`UiCore::dispatched()` (handler calls), `Pointer::walks` (hit walks) and
`refits` (scrollbar re-fits), each asserted to stay flat over 100 idle
frames.

## Per-entity component cost

A component's `update` runs a million times a frame in `--shapes 1000000`, so
a few bytes or an inlined slow path shows up in FPS. When `Rotator` gained a
`Spin` resource, `sim_update` went from 205 to 320 µs and the culled-away
frame from ~2230 to ~1750 FPS. Measured 2026-11-27 with
`ENGINE_CULL_AWAY=1 ENGINE_NUM_THREADS=128`:

| change | `sim_update` | FPS |
|---|---|---|
| editor branch, 4-byte `Rotator` | 205 µs | ~2230 |
| `Spin` added, the resource read inlined | 320 µs | ~1750 |
| plain spin back on `from_rotation_y` | 295 µs | ~1850 |
| the `Res::with` branch `#[cold]`, out of line | 215 µs | ~2175 |
| `ResId` non-zero, so `Option<Res>` is 4 bytes | 215 µs | ~2200 |

Padding the old `Rotator` to 8, 12 and 16 bytes cost 0, 12 and 30 µs. Size
matters less than keeping the hot loop's code small. The resource read takes a
`RwLock`, and inlining it slowed every rotator, including those without a spin.

## Spawning and names

`cargo run -p engine-core --example spawn_bench --release [filter]` times
spawning, instantiating a scene, resolving a path by name, and despawning,
per entity, on fresh worlds. The filter picks cases whose label contains it.
Measured 2026-11-25 on an EPYC 7713. *Unindexed* is before names were
interned and indexed:

| case | first | unindexed | now |
|---|---|---|---|
| `new_entity`, unnamed | 38 | 32 | 31 |
| `new_entity`, 10k named `"ship"` under one parent | 56 | 48 | 100 |
| `new_entity` + 2 components, built in code | 91 | 55 | 58 |
| projectile scene, components on a node (2 entities) | 352 | 161 | 189 |
| projectile scene, components on the scene root (1 entity) | 243 | 84 | 87 |
| the same, `instantiate_template` on a held template | | 78 | 78 |
| 10k-node named scene, per node | 77 | 66 | 71–83 |
| resolve `g50/n50`, 100 × 100 | 805 | 879 | 82–99 |
| resolve `s5000`, 10k siblings | 32 125 | 34 360 | 58 |
| `world.get("/root/big/g50/n50")` | | | 146–160 |
| the same with a `Path` parsed once | | | 29 |
| `remove_entity`, 10k siblings, oldest first | 309 | 51 | 51–60 |
| `remove_entity`, 10k siblings, newest first | 1 625 | 51 | 50–60 |
| `remove_entity`, 100 siblings, 32 types | 171 | 52 | 51–60 |

Before the first column, a per-instance `println!` in `instantiate_into` was
75% of a projectile's 1.47 µs. Between the columns:

- a template's components are made once and cloned onto each instance
  (`scene_file::Prebuilt`), instead of read from JSON through reflection on
  every spawn;
- the component registry keys its storages by `TypeId` without rehashing it,
  which every `add_component` and `get_component` pays;
- `ComponentStorage::set` writes its bitmap and bounds plainly: it holds
  `&mut self`, so the three atomic read-modify-writes it did bought nothing;
- a prototype goes on through `World::add_component_with`, one storage lookup
  for "has it already" and the insert together;
- a template with no entity references skips setting up the file context
  that resolves them, and `instantiate_template` skips the registry lock and
  `Arc` count of looking the template up by id;
- children are linked through their siblings instead of held in a `Vec`: a
  removal was a search and an order-preserving shift of every later sibling,
  and a parent's first child allocated;
- the registry keeps a bitmask per slot of the storages it has a component
  in, so a removal deinits and drops what the entity has, in one pass, rather
  than visiting every storage twice. Setting the bit costs an add about 4 ns.

Indexing names ([names](names.md)) makes a lookup a probe per segment rather
than a walk of the siblings. A named entity pays about 15 ns to be indexed.
The `"ship"` row pays more because every spawn after the first collides and is
suffixed: about four probes. An anonymous entity pays nothing, so the
projectile with its components on the root is unchanged. A string path costs
about 28 ns a segment to parse and hash, which `Path` pays once. The index's
hasher is a multiply-rotate. It hashes a string's last few bytes as one word
rather than copying them into a buffer, and that took a path segment from
about 37 ns to 28 ns. Slot metadata is aligned to 32 bytes: at 28 it straddled
cache lines and an unnamed spawn cost 5 ns more.


## Frame times

Current measured frame times (release build, multi-threaded staging, animated
`Rotator` scene; **post ADR-0003 shared-staging refactor** — see [ADR-0003
§Measurements](../ADR-0003-shared-staging-with-compute-sync.md#measurements-post-path-a-landing)
for the full pre-/post-refactor comparison and the throughput trade-off at
very large N, plus [ADR-0004
§Measurements](../ADR-0004-instanced-indirect-draw.md#measurements-post-phase-1)
for the original per-instance-vs-indirect-draw comparison):

| Cubes     | Frame time | Notes |
|---|---|---|
| 1         | ~0.12 ms  (~8 100 FPS) | GPU floor; single mesh, single instance. |
| 10 000    | ~0.77 ms  (~1 300 FPS) | |
| 100 000   | **~1.25 ms (~800 FPS)** | |
| 1 000 000 | **~4.0 ms (~250 FPS)** | At parity with (slightly faster than) the pre-refactor per-slot-staging baseline (4.55 ms), with the ~144 MB VRAM saving still banked. The uniform staging→SoT paradigm (host writes only staging, mvp_build reads only stable SoT) is what made this work — see [ADR-0003](../ADR-0003-shared-staging-with-compute-sync.md). |

The N≥1∘K baseline wins came from moving the per-component staging buffers
into BAR / ReBAR memory (`MemoryTypeFilter::PREFER_DEVICE |
HOST_RANDOM_ACCESS`) so the GPU's scatter compute reads them at full VRAM
bandwidth instead of PCIe per cache line. The CPU staging-write loop runs in
parallel via the engine's work-stealing pool (256 dirty-words / 8192 entities
per task).

**ADR-0004 Phase 1 (instanced indirect draw) landed and was measured.** The
scene secondary now records exactly **one `vkCmdDrawIndexedIndirect` per
distinct mesh** instead of one `draw_indexed` per `RenderInstance`. Instances
are sorted by `mesh_index` on the CPU at topology-change time so each mesh's
MVP-buffer slice is contiguous; the indirect command's `instance_count` and
`first_instance` fields then drive HW instancing for the entire group in one
call. Required `multi_draw_indirect`, `draw_indirect_first_instance` and
`draw_indirect_count` device features are enabled at device creation. The
vertex / compute shaders are unchanged — `gl_InstanceIndex` still indexes the
same MVP buffer, just with a non-zero base from `first_instance`. Result: ~10×
speedup at N=100K (~10 ms → ~1 ms), and N=1M is now interactive at ~4.5 ms
(~220 FPS), previously not measurable. Full A/B in [ADR-0004
§Measurements](../ADR-0004-instanced-indirect-draw.md#measurements-post-phase-1).

**ADR-0003 (shared staging + uniform staging→SoT paradigm + split-submit)
landed.** Single shared host-staging buffers replace the 4× per-FrameSlot
duplication — ~144 MB saved at N=1M. The big realisation along the way:
`view_proj` had to follow the same staging→SoT pattern as TRS (host writes
staging, the primary `vkCmdCopyBuffer`s it into a stable device buffer,
mvp_build reads only that — that buffer has since moved from the world onto
the camera, ADR-0011 step 5). Without that, the host's wait on the previous
frame's compute had to cover mvp_build's read of `view_proj`, which serialised
them and cost ~4 ms / frame at N=1M. With it, the wait fires the moment
scatter+fill+copy are done (microseconds at any N), mvp_build runs in parallel
with the next frame's host prep, and we end up at parity with the pre-refactor
frame times at every N — still with the VRAM win. **GPU-driven frustum culling
(ADR-0004 roadmap) and dual-pass temporal Hi-Z occlusion culling
([ADR-0005](../ADR-0005-dual-pass-occlusion-culling.md)) have since landed** —
see the "fully GPU-driven (Design B)" section above.


- [staging balancer](staging-balancer.md)
- [scatter overlap bench](scatter-overlap-bench.md)
