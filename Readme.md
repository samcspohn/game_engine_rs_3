# Engine

A Rust game engine using Vulkan (via
[vulkano](https://github.com/vulkano-rs/vulkano)) for rendering. A Cargo
workspace with a strict separation between game-facing APIs, editor-only APIs,
and tooling.

This file is the map. It says what exists and where it lives; the *why* behind
each piece is an ADR or a note, linked from the row that mentions it. Public
signatures are generated — see [`docs/api/index.md`](docs/api/index.md).

## Architecture

```
crates/
├── engine-core/          # Core types and traits. Math/concurrency only — no GPU deps.
│   ├── transform/        # Hierarchical transform system (TransformHierarchy, Transform, …)
│   ├── component/        # ECS (Component, ComponentStorage, ComponentRegistry, Entity, World)
│   ├── mesh/             # CPU-side mesh data (Vertex, Mesh, Aabb) + primitive generators
│   ├── reflect.rs        # Value model behind #[derive(Export)] (ADR-0010 §3)
│   ├── script.rs         # Name-keyed component-type registry a project fills
│   └── util/             # Internal containers (Avail, Storage, SegStorage, Container)
├── engine-derive/        # Proc macros. Just #[derive(Export)] today.
├── engine-render/        # Vulkan renderer and windowing (vulkano + winit).
├── engine-physics/       # Rigid bodies behind a swappable backend (rapier, native).
├── engine-editor-api/    # Editor-only engine APIs. Not on the game's dep path.
├── engine/               # Umbrella crate. Public game-facing API surface.
├── editor/               # Editor application. chrome.rs is the shell, one file per panel.
├── packager/             # CLI tool that builds and bundles a game project.
└── test-game/            # Example game using the engine.
    └── scripts/          # Its own components, as a dylib the editor loads.
```

## engine-core

### Transform system (`engine_core::transform`)

`TransformHierarchy` is a flat SoA store of positions, rotations and scales,
one slot per entity.

- Parent/child with dirty-flag propagation, rooted at **slot 0**
  ([ADR-0009](docs/ADR-0009-hierarchy-root-entity.md)). `parent == None` *is*
  that root, so "never written" and "parented to the root" are one value and
  the GPU walk needs no sentinel.
- Deletion takes the whole subtree. `remove_transform` is crate-private:
  `World::remove_entity` is the only public delete, because a transform-only
  one would leak the entity's components. Freed slots are reused lowest
  first, and each carries a generation, so an `EntityRef` or `ComponentRef`
  to the old occupant answers `None` rather than reaching the new one.
  `len()` is the high-water mark the GPU arrays size to; `active_len()` is
  the live count ([refs](docs/notes/refs.md)).
- Children are linked through their siblings, so a child leaves or is
  appended in O(1) and keeps its order; `children(idx)` is an iterator. An
  index among siblings (`move_child`, `set_parent_at`) walks the list.
- Names are interned and unique among siblings, suffixed on collision
  (`ship`, `ship1`), and indexed by parent, so `world.get("/root/map/player")`
  is one probe per segment. An anonymous entity skips all of it
  ([names](docs/notes/names.md)).
- One `WorldId` per *hierarchy*, not per slot — `Transform::world()` is a
  field read. The editor's camera rig and the document it edits are two
  hierarchies ([editor/document split](docs/notes/editor-document-split.md)).
- Lock-free parallel reads via `SyncUnsafeCell`; per-slot `Mutex<()>` for
  writes; `Dirty` bitsets (one `AtomicU32` per 32 slots, per component) drive
  the GPU upload.

`_Transform` is the plain-data builder; `Transform<'a>` borrows, and `.lock()`
gives a `TransformGuard` that can mutate.

### ECS and worlds (`engine_core::component`)

A **world** is a `TransformHierarchy`, a `ComponentRegistry` over it, and a
`simulating` flag ([ADR-0010](docs/ADR-0010-scene-authoring-and-play.md) §5,
[ADR-0011](docs/ADR-0011-worlds.md)). Worlds are engine-owned and refcounted;
the frame sweeps the simulating ones.

```rust
let root = engine::new_world();               // lives while a handle does
root.spawn(_Transform::default(), |mut e| {   // queued to the boundary
    e.add_component(OrbitController::new())
     .add_component(CameraComponent::new());
});
Window::new("My Game").with_world(root).run();
```

A game makes one world and never has to know they exist. The editor makes two
per document — the scene (`simulating: false`) and its own rig — so edit mode
is *a registry nobody sweeps* rather than a per-entity bit tested every frame.

- **A world owns its graph outright.** Slot indices are dense and zero-based
  per world, so a GPU buffer is sized to one world rather than to the process
  ([ADR-0011](docs/ADR-0011-worlds.md) §1).
- **A world answers only for its own** (§2). An entity id is a slot index,
  meaningless without its container; the same index asked of the wrong world
  answers `false` rather than someone else's component.
- **Structural changes queue to the frame boundary** (§3). `spawn` /
  `duplicate` / `destroy` run in `worlds::apply_pending` between frames,
  because growing a hierarchy reallocates the SoA a running sweep is reading.
  That is what keeps the sweep lock-free on `&World`. Destroys run first, so
  the same boundary's spawns reuse their slots, and `spawn_many` and
  `duplicate_many` build a whole batch on the pool's threads
  ([spawn-many](docs/notes/spawn-many.md)).
- **A registry knows what each entity has.** Every slot keeps a bitmask of
  the storages it has a component in, so removing or inspecting an entity
  visits its own components and not every type registered.
- **Reaching another world is by handle** (§3), not by id — an id is not a way
  to keep a world alive.
- **Play mode is a world.** The editor loads the project's startup scene into
  a fresh one and runs it; stop drops the handle, and the renderer retires a
  world nothing else names, which is what makes the drop free anything. See
  [play-mode](docs/notes/play-mode.md).
- **Every world reaches the GPU through buffers of its own** (steps 3–4), and
  a camera owns its worlds, its box and its matrix (steps 4–5). A world minted
  mid-run gets those buffers the frame a camera names it, so opening a
  document is not something the window has to be told about up front. See
  [render-camera](docs/notes/render-camera.md) and
  [transform-gpu](docs/notes/transform-gpu.md).

`Component::update(&mut self, dt, &Transform, &World)` is the per-entity frame
hook. A per-world step such as physics is a `System` (`World::add_system`),
run after every component's `update`
([frame-loop](docs/notes/frame-loop.md#adding-a-step)). `deinit` runs while
the component is still there to react — `MeshRenderer::deinit` scatters
`NO_RENDERER` over its slot, so a deleted mesh stops drawing with no new GPU
code. There is no per-entity activation bit yet.

### Reflection (`engine_core::reflect` + `engine-derive`)

`#[derive(Export)]` gives a component a property list — name, type, get, set —
and a stable `TYPE_NAME`: one mechanism for the inspector, the save walk, the
file's component key and per-property deltas
([ADR-0010](docs/ADR-0010-scene-authoring-and-play.md) §3).

```rust
#[derive(Clone, Export)]
struct Rotator {
    #[export] speed: f32,
}
```

Two things are load-bearing (details in
[`docs/notes/reflection.md`](docs/notes/reflection.md)):

- **`#[export(get = f, set = g)]` routes through methods**, which is how
  `MeshRenderer::material` keeps the registry refcount and the GPU record in
  step. `Export::set` therefore takes the entity's `Transform`.
- **`PropertyInfo` carries the type without a value**, so an empty material
  slot still types its drop target and a texture dragged onto it is declined
  rather than dereferenced. That is the wrong-drop guard, implemented once
  instead of per widget.

The value set is closed — `f32 / i32 / bool / String / Vec3 / Quat / Color`,
`AssetRef`, `EntityRef` — so a non-`Exportable` field fails to compile rather
than degrading to a string.

### Scene files (`engine_core::scene_file`)

`save(world, root)` writes everything under `root` — the hierarchy's shape,
names and transforms, and each entity's components — and `load` reads it back
under any parent. The file is TOML, a section per node keyed by its path.

**What persists is what `#[export]` marks**: the save walk reads the same
reflection the inspector does, and a component implements nothing for the
file's sake. The value model grows by deriving rather than by editing an enum
— `#[derive(Export)]` emits `Exportable` too, so an exported type nests inside
another and a `Vec` of it works, which is how a project adds a saveable field
type. Enums and maps are the two shapes not covered yet.

Nothing in the file is a runtime id: each registry handle serialises as what
it can be requested by again (a mesh by path, a material by its data), and an
entity reference by its position in the file. A property equal to its
default is left out. A component type this process
cannot name is reported and skipped, so a project whose script dylib is
missing still opens its scenes. See
[scene-file](docs/notes/scene-file.md).

**Scene instances.** A scene can contain a `.glb` model or another scene by
path rather than a copy of it, storing only what it changed — a moved node, a
component, an added entity, a node removed — addressed by node path. An
instance resolves **flat**, so one path reaches any depth and every entity
from every level is real and selectable: a scene of shared modules can be
instanced into a character and re-tuned in the level that instances *that*,
with no file in the chain modified. A scene's own root carries components
too, and they land on whatever entity instances that scene — so a file means
the same thing opened as it does instanced. Contents are read again every
time, so a re-export or a base edit propagates; the stored edits are derived
by diffing against the base rather than by flagging what was touched; and an
edit whose path the base no longer has is reported and kept instead of
silently dropped. An instance's hierarchy is built whole within one frame
boundary, with its edits applied, and only meshes and textures stream in
afterwards. See [inherited-scenes](docs/notes/inherited-scenes.md).

**Resources.** An exported struct marked `#[export(resource = "ext")]` is a
file of its own, shared by every `Res<T>` handle to it — the definition a
particle emitter or a light points at, with per-instance overrides on the
component. The Browser creates them and the inspector edits them in place.
A material is one (`.mat`), feeding the material store it drops as. See
[resources](docs/notes/resources.md).

### Mesh system (`engine_core::mesh`)

CPU-side mesh data with no GPU dependencies: `Vertex` (`#[repr(C)]`, position
/ normal / uv / tangent in the glTF convention), `Mesh` (indexed triangle
list, CCW, with `generate_tangents()` for sources that authored none) and
`Aabb`. `mesh::primitives` generates unit-sized shapes centred at the origin.
The device buffers live in
[`GpuMeshStore`](crates/engine-render/src/assets/gpu_store.rs) —
see [gpu-driven rendering](docs/notes/gpu-driven-rendering.md).

## engine-physics

`RigidBody` and `BoxCollider` / `SphereCollider` / `CapsuleCollider` /
`MeshCollider` (a mesh asset's triangles, for fixed and kinematic bodies) are
components, stepped by a per-world `Physics` system through a batch-shaped
`PhysicsBackend` trait. `ENGINE_PHYSICS` picks `islands-async` (the default)
or `islands`, which run `avbd`'s solve block by block over islands, `avbd`,
the engine's own backend with an augmented vertex block descent solver,
`native`, the same backend with a Box2D-style solver, or rapier. The step is
1/30 s unless `project.json`'s `physics_step` or `set_step_size` sets it.
`physics::raycast` finds the nearest body a ray hits in the last finished
step, walking `native`'s own broadphase trees. Rapier has no queries.
test-game's `--fountain N` times them with N ray-casting cubes a second.
`Component::physics_update` runs once before each step, and `add_force`,
`add_impulse` and `set_velocity` act in that step, and `set_pose` teleports a
body. `--example bench` times
every registered one on the same scene. See [physics](docs/notes/physics.md).

## engine-render

| Subsystem | What it is | Detail |
|---|---|---|
| Shaders & pipeline | GLSL under [`crates/engine-render/shaders/`](crates/engine-render/shaders/), compiled to SPIR-V at build time; one `GraphicsPipeline` with dynamic rendering and an HDR `R16G16B16A16_SFLOAT` colour target. | [shaders](docs/notes/shaders.md) |
| GPU-driven draw | No CPU-sorted topology. The cull compute reads `GPURenderers[i] → mesh_id → redirect → slot`, frustum- and occlusion-tests it, and compacts survivors into the MVP buffer. One `vkCmdDrawIndexedIndirect` per distinct mesh. | [gpu-driven rendering](docs/notes/gpu-driven-rendering.md), [ADR-0004](docs/ADR-0004-instanced-indirect-draw.md), [ADR-0005](docs/ADR-0005-dual-pass-occlusion-culling.md) |
| Assets | `MeshId` / `MaterialId` / `TextureId` are stable handles into a **redirect map**; load completion is a single redirect write, so no renderer record is ever patched. Placeholder while loading, error mesh on failure. | [gpu-driven rendering](docs/notes/gpu-driven-rendering.md), [texture-update](docs/notes/texture-update.md) |
| Transform upload | A `WorldTransformGpu` per world owns the device-local SoT buffers; the host writes only staging and the GPU scatters into the SoT, gated by a busy-polled `gpu_signal`. | [transform-gpu](docs/notes/transform-gpu.md), [ADR-0003](docs/ADR-0003-shared-staging-with-compute-sync.md) |
| Staging balancer | The staging triple lives in system RAM or in ReBAR VRAM; which is faster depends on which side is bottlenecked, so it is measured and switched at runtime. | [staging-balancer](docs/notes/staging-balancer.md) |
| Frame loop | `about_to_wait` is the frame, one call per phase. A per-world GPU feature is a `GpuStep` (prepare / stage / record) plugged into `WorldRender`. Command buffers are recorded once and replayed: one `vkQueueSubmit2` + one `vkQueuePresentKHR` per frame. | [frame-loop](docs/notes/frame-loop.md), [ADR-0001](docs/ADR-0001-custom-swapchain.md), [ADR-0002](docs/ADR-0002-per-frame-cb-recording.md) |
| Cameras & viewports | A `RenderCamera` owns its attachments and Hi-Z pyramids; a `ui::Viewport` publishes the box that *sizes* them, so a scene renders at the size it is shown at. A camera switched off or shown by nothing drops out of the frame's work but keeps its target. `MAX_CAMERAS` is 8. | [render-camera](docs/notes/render-camera.md) |
| Editor overlay | A `begin_rendering` scope per camera after both scene passes: the world grid and the TRS gizmo, both drawn indirectly out of host-written buffers. | [gizmo](docs/notes/gizmo.md) |
| Retained-mode UI | Four device-local SoT arrays of primitive slots, each with its own dirty bitmask and scatter. Every write is gated by a compare, so an idle frame uploads nothing. | [ui-core](docs/notes/ui-core.md), [ADR-0006](docs/ADR-0006-retained-mode-ui.md) |
| UI event dispatch | Handlers registered per node and run once, between the input fold and the component sweep. A handler reaches its component by `(world, entity)` rather than by pointer, so an idle frame runs no UI code at all. Typed listeners (`on_click`, `on_change`, `on_drop::<P>`, …) take what the event carries, and widgets such as `Tree` and `DockSpace` keep their state on their node and drive themselves. | [ui-events](docs/notes/ui-events.md) |
| UI threading | Components on the parallel sweep read pointer and keyboard capture from an atomic snapshot, paint values such as a `Progress` bar lock-free through `ui::paint()`, and queue structural changes with `ui::defer`. The `ui()` lock is left to the main thread. | [ui-threading](docs/notes/ui-threading.md) |
| UI widgets | `label`, `image`, `button`, `checkbox`, `slider`, `progress`, `text_field`, `radio_group`, `tabs`, `scroll_area`, `scrollbar`, `popup` / `context_menu`, `MenuBar`, a `DockSpace` of draggable panels whose arrangement saves and restores by panel title, virtualized `RowList` / `TreeView` and the self-driving `Tree`, typed drag-and-drop, and a semantic `Theme`. | [ui-widgets](docs/notes/ui-widgets.md), [authoring](docs/notes/ui-widget-authoring.md), [API](docs/api/engine-render/ui/index.md) |
| Input, focus, capture | One hit walk resolves click / hover / drop / scroll / focus. Text arrives as an ordered `Keystroke` queue — `Text` for what the OS resolved, `Key(Key, Mods)` for what to do. `poke shot` copies the composited swapchain image inside the frame's own submit. | [`input.rs`](crates/engine-render/src/input.rs), [`capture.rs`](crates/engine-render/src/capture.rs) |
| Debug input socket | `ENGINE_DEBUG_INPUT=1` opens a unix socket that injects input into the same `Input` fields winit writes and answers queries about the live UI. Window coordinates, so it cannot race the compositor. Movement is swept, not teleported. | [`debug_input.rs`](crates/engine-render/src/debug_input.rs), [`tools/poke`](tools/poke) |
| Threading | A work-stealing fork-join pool with nested parallelism, background tasks and propagating panics. Each worker and main is pinned to one CPU, and `ENGINE_NUM_THREADS` sets the total participant count, one per core by default. Topology comes from `/sys` on Linux and CPU sets on Windows. | [thread-pool](docs/notes/thread-pool.md) |
| NUMA placement | Component storages and the transform arrays the TRS staging reads are bound, run by run, to the node of the worker that sweeps them. `ENGINE_NUMA_BIND` picks what is bound and `ENGINE_NUMA_TRACE=1` logs each binding. | [numa-placement](docs/notes/numa-placement.md) |

Every process-wide registry behind a `global()` locks a `parking_lot::Mutex`
rather than a `std` one: `std::sync::Mutex` poisons, so a panic under a
component's `update` while one was held would kill the editor on the *next*
frame instead of at the fault — and it is precisely a caught panic that
[ADR-0010](docs/ADR-0010-scene-authoring-and-play.md) §7 wants to survive.

### Dependency tree

```
engine-core    ──depends on──▶  engine-derive  (#[derive(Export)])

engine-render  ──depends on──▶  engine-core  (transform + ECS)
    │
    └── vulkano, winit, GPU resources

engine  ──depends on──▶  engine-core + engine-render
```


- Games depend on `engine` only — including for `#[derive(Export)]`, which
  resolves its generated paths through whichever of `engine-core` / `engine`
  the deriving crate actually has (`proc-macro-crate`), so an implementation
  crate never has to appear in a game's manifest.
- The editor depends on `engine` **and** `engine-editor-api`.
- `engine` does **not** depend on `engine-editor-api`.
- A project's `scripts/` crate depends on `engine` and builds as both an rlib
  and a dylib: the game binary links it statically, the editor `dlopen`s it.
  That is why the engine crates are dylibs too — one copy of every global
  registry across the boundary. See [scripts](docs/notes/scripts.md).

This is what gives the editor "privileged" access to the engine without
bloating shipped game binaries. Editor-only capabilities live in a crate the
game's dependency graph never touches, so the compiler enforces the boundary.

### Why crates, not cargo features?

Cargo features unify across a workspace build — if any crate in the graph
enables a feature, every crate sees it enabled for that build. Putting
editor-only APIs behind a feature would mean `cargo build --workspace`
silently enables them for shipped games. A dedicated crate cannot leak: if the
game doesn't depend on it, the symbols don't exist.

The world list (`engine_core::worlds`, [ADR-0011](docs/ADR-0011-worlds.md) §3)
used to be gated this way — re-exported by `engine-editor-api` and not by
`engine`. It no longer is: a facade-level export list was never the
dependency-graph guarantee above, and reaching another world turned out to be
game code's business too (a ghost overlay is a second world).
`engine-editor-api` is now genuinely editor-only again.

## Building and running

```sh
make editor   # editor + test-game's scripts, dynamically linked
make game     # cargo run -p test-game
make build    # cargo build --workspace
make test     # cargo test --workspace
make fmt      # cargo fmt --all
make clippy   # cargo clippy --workspace -- -D warnings
make api      # regenerate docs/api from the source
make hooks    # point git at .githooks (once per clone)
```

The packager runs standalone for CI builds:

```sh
make dist     # cargo run -p packager -- --project crates/test-game --out target/dist
```

### Driving a running app

Input in, UI state out — no screenshots, no window-manager games:

```sh
ENGINE_DEBUG_INPUT=1 cargo run -p editor &
tools/poke tree                     # every visible text node + its on-screen rect
tools/poke dblclick "cube"          # aim by text, not by pixel
tools/poke rclick "cube"            # secondary button -> context menu
tools/poke wait                     # block until the queue drains
tools/poke type hull; tools/poke key Enter
tools/poke focus                    # what holds the keyboard, and its text
tools/poke shot                     # PNG of the frame -> target/shots/, path printed
tools/poke rec 26 drag a --to b     # film a gesture, one PNG per frame
```

## Adding a new game project

**File > new project** in the editor does this: it scaffolds the crate with
`cargo new` / `cargo add --path`, builds its scripts dylib and reopens itself
on the result. A bare name lands beside the open project. It must land inside
this workspace — a scripts crate built from another one links an engine of
its own that the editor cannot load, so anywhere else is refused. See
[scripts](docs/notes/scripts.md).

By hand it is six steps:

1. Create a new binary crate (e.g. `crates/my-game/`).
2. Add `engine = { path = "../engine" }` to its `Cargo.toml`.
3. Add the crate to `members` in the workspace `Cargo.toml`.
4. Call `engine::project::enter(env!("CARGO_MANIFEST_DIR"))` first thing in
   `main`, and write asset paths relative to the crate
   (`assets/cube/cube.obj`). A bundle enters its own directory instead, so the
   same binary finds its assets from either.
5. Add a `project.json` naming a `startup_scene`, call your scripts crate's
   generated `register()`, and load that scene into the world — four lines
   that make `cargo run` and a packaged bundle open the same thing the
   editor's play button does.
6. Run with `cargo run -p my-game`.

## Adding editor-only APIs

If you need an API that only the editor should call — asset import,
hot-reload, scene serialization in editor format, runtime introspection — put
it in `engine-editor-api`. It will be unreachable from any game crate by
construction.

## Packaging a game

`packager` is the export tool — independent of the editor binary, so headless
CI builds work without a display.

```sh
cargo run -p packager -- --project crates/test-game --out target/dist
```

It builds the crate with `--release --target <triple>`, copies the executable
plus `assets/`, `scenes/` and `project.json` into the output, and writes
`game.json`. That file's presence is what makes the directory a bundle: the
engine then roots itself there instead of at the working directory, which is
what lets a scene authored in the editor load unchanged from a player's
install. Its fields — engine revision, triple, binary — are what a bug report
needs; what the *game* is stays in `project.json`, staged as authored so the
two cannot disagree. Assets are staged verbatim; cooking is a size and
load-time concern, not a portability one. See
[packaging](docs/notes/packaging.md).

## Documentation

Generated:

- [`docs/api/index.md`](docs/api/index.md) — every public signature in
  `crates/`, one digest per module, with a symbol table that routes to the
  right one. `make api`; the pre-commit hook keeps it current. Read this
  instead of the source when you only need to know what exists.
- [`tools/wrap`](tools/wrap) — rewrap a note's prose to 78 columns:
  `tools/wrap docs/notes/foo.md`. Only paragraphs a line overruns are
  touched, so editing one sentence does not reflow the file.

Decisions:

- [`docs/ADR-INDEX.md`](docs/ADR-INDEX.md) — Architecture Decision Records.
  Start here for the *why* behind structural choices.

Notes, by area:

| Area | Note |
|---|---|
| UI primitives | [ui-core](docs/notes/ui-core.md) |
| UI events | [ui-events](docs/notes/ui-events.md) |
| UI threading | [ui-threading](docs/notes/ui-threading.md) |
| UI widgets | [ui-widgets](docs/notes/ui-widgets.md), [ui-widget-authoring](docs/notes/ui-widget-authoring.md) |
| Editor | [editor](docs/notes/editor.md), [editor-document-split](docs/notes/editor-document-split.md), [play-mode](docs/notes/play-mode.md), [undo](docs/notes/undo.md) |
| Rendering | [gpu-driven-rendering](docs/notes/gpu-driven-rendering.md), [shaders](docs/notes/shaders.md), [render-camera](docs/notes/render-camera.md), [gizmo](docs/notes/gizmo.md) |
| GPU data path | [transform-gpu](docs/notes/transform-gpu.md), [frame-loop](docs/notes/frame-loop.md), [staging-balancer](docs/notes/staging-balancer.md), [texture-update](docs/notes/texture-update.md) |
| Physics | [physics](docs/notes/physics.md), [physics-million-awake](docs/notes/physics-million-awake.md) |
| Core | [reflection](docs/notes/reflection.md), [scene-file](docs/notes/scene-file.md), [inherited-scenes](docs/notes/inherited-scenes.md), [resources](docs/notes/resources.md), [packaging](docs/notes/packaging.md), [thread-pool](docs/notes/thread-pool.md), [numa-placement](docs/notes/numa-placement.md), [spawn-many](docs/notes/spawn-many.md) |
| Performance | [benchmarks](docs/notes/benchmarks.md), [scatter-overlap-bench](docs/notes/scatter-overlap-bench.md) |

## Status

The renderer draws lit, metallic-roughness-shaded meshes whose transforms live
in a `TransformHierarchy` owned by a `World`, swept once per frame in parallel
across the engine's thread pool. Orbit / pan / zoom are wired through the
built-in `OrbitController`.

The editor opens a project and, in it, the scenes its `editor.json` left open,
arranged as that file left them — one empty document when it names none. Its
UI is a `DockSpace` of documents, each its own `DockSpace` of Hierarchy /
Scene / Inspector, with a menu bar (*File > new project* generates and opens a
whole cargo project; *new scene* opens an empty document beside the one in
front; *save scene* / *reload scene* round-trip the one in front through
`<project>/scenes/`), a close box on each document tab that drops the world,
the camera and the rig entity behind it — replacing the last one rather than
leaving the editor with no document — context menus, drag-to-reparent, a TRS
gizmo and a reflection-driven inspector. The *Browser* is a tree of the
project directory; double-clicking a scene file in it opens that scene as a
document of its own, and dragging an asset out of it onto an inspector row
sets that property — the row accepts on the kind `engine-core::asset_type`
maps the extension to, a trait a game registers its own formats with. See
[reflection](docs/notes/reflection.md). See [editor](docs/notes/editor.md).
**Play** runs the project's startup scene through that scene's own camera —
the game, not the panel — so a scene with no camera draws nothing, exactly as
a packaged build would. See [play-mode](docs/notes/play-mode.md). Undo is one
timeline across every open document and resource: Ctrl+Z undoes the newest
edit wherever it was, a deleted subtree included, and brings that asset to the
front. Changes are unsaved, marked `*`, until *save all* (Ctrl+S). See
[undo](docs/notes/undo.md).

The packager produces a runnable bundle: the release binary, the project's
`assets/`, `scenes/` and `project.json`, and a `game.json` the engine uses to
root every asset path at the install directory rather than the working
directory. The bundle opens `project.json`'s `startup_scene`, which is the
same file and the same scene the editor's play button reads. There is no asset
cooking and no stock player binary for a scenes-only project — see
[packaging](docs/notes/packaging.md).

Measured frame times and how to reproduce them are in
[benchmarks](docs/notes/benchmarks.md): ~800 FPS at 100k entities, ~250 FPS at
1M.
