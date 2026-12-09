//! Example game binary that uses the engine's public API.
//!
//! Demonstrates the ECS paradigm:
//!
//! ```ignore
//! root.spawn(t, |mut e| { e.add_component(Rotator::default()); });
//! ```
//!
//! A `Rotator` component spins each entity each frame via `Component::update`.
//! The window owns the `root` world; the renderer sweeps it once
//! per frame, which fans out to every registered component in parallel.
//!
//! ## Stress benchmark
//!
//! Pass `--shapes N` to spawn a grid of `N` entities and stress the
//! transform / scatter / mvp_build pipelines. The grid is auto-sized to be
//! roughly cubic, centred at the origin, with a fixed spacing of `10` units.
//! Entities cycle round-robin through cube / sphere / cylinder meshes, which
//! exercises multiple concurrent async mesh loads and a multi-slot
//! `MultiDrawIndexedIndirect` once they resolve.
//!
//! ```sh
//! cargo run -p test-game --release -- --shapes 10000
//! ```
//!
//! `--shapes 1` (the default) reproduces the original single-cube scene.
//!
//! This crate intentionally depends only on `engine` —
//! `engine-editor-api` is unreachable by design.

mod dock_demo;
mod grab;
mod ui_demo;

use clap::{Parser, ValueEnum};
use engine::{
    CameraComponent, Component, Export, MeshRenderer, OrbitController, Window, WorldHandle,
    glam::{Quat, Vec3},
    transform::{_Transform, Transform},
};

use test_game_scripts::Rotator;

use dock_demo::DockDemo;
use grab::Grabber;
use ui_demo::UiDemo;

// ─── CLI ────────────────────────────────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(about = "Test-game / renderer stress benchmark")]
struct Args {
    /// Number of shapes to spawn in a grid. `1` keeps the legacy single-cube
    /// scene; larger values lay out a roughly cubic grid centred at origin,
    /// cycling round-robin through cube / sphere / cylinder meshes.
    #[arg(long, default_value_t = 1)]
    shapes: usize,

    /// Skip the per-frame `Rotator` component update, so transforms stay
    /// static after creation. Useful for isolating CPU sweep cost
    /// from staging-write / GPU cost during benchmarking.
    #[arg(long, default_value_t = false)]
    static_scene: bool,

    /// Additionally load a `.glb` file as a subscene and spawn one instance
    /// of it at the origin. The hierarchy appears as soon as the file
    /// parses (placeholder meshes), and each primitive streams in as its
    /// background decode completes.
    #[arg(long)]
    glb: Option<String>,

    /// Drop this many physics cubes onto a ground plane instead.
    #[arg(long)]
    physics: Option<u32>,

    /// Splits the physics cubes into this many separate piles on a square grid.
    #[arg(long, default_value_t = 1)]
    piles: u32,

    /// What the physics bodies are.
    #[arg(long, value_enum, default_value_t = PhysicsShape::Box)]
    physics_shape: PhysicsShape,

    /// Drops the physics bodies onto generated hills instead of a flat ground.
    #[arg(long, default_value_t = false)]
    terrain: bool,

    /// Every physics body's and the ground's restitution, so the piles bounce as they land.
    #[arg(long, default_value_t = 0.0)]
    restitution: f32,

    /// Loads the fountain scene and launches this many ray-casting cubes a second.
    #[arg(long)]
    fountain: Option<f32>,

    /// Stops the fountain timing its ray casts.
    #[arg(long, default_value_t = false)]
    untimed_rays: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PhysicsShape {
    Box,
    Ball,
    Capsule,
    /// Boxes, balls and capsules in turn.
    Mixed,
}

// ─── Scene construction ─────────────────────────────────────────────────────

/// Mesh asset paths cycled round-robin across spawned entities, so a
/// multi-shape stress run exercises several concurrent async loads and a
/// multi-slot draw plan once they resolve.
const CAPSULE_PATH: &str = "assets/capsule/capsule.obj";
const SHAPE_PATHS: [&str; 3] = [
    "assets/cube/cube.obj",
    "assets/sphere/sphere.obj",
    "assets/cylinder/cylinder.obj",
];

/// Build a scene of `n` shapes laid out in a roughly cubic grid centred at
/// the origin. Each entity gets a `MeshRenderer` (placeholder mesh until its
/// loader lands), cycling round-robin through `SHAPE_PATHS`, plus a
/// `Rotator` unless `static_scene` is true.
///
/// Layout: `side = ceil(n^(1/3))`, spacing = 10 world units. For `n = 1`
/// the shape ends up at the origin (unchanged from the old default scene).
fn build_grid_scene(n: usize, static_scene: bool, root: &WorldHandle) {
    // assert!(n >= 1, "shape count must be ≥ 1");
    if n == 0 {
        return;
    }

    let mut spawned = 0usize;

    // Cube root of n, rounded up — produces the smallest grid edge that
    // still fits all `n` entities.
    let side = ((n as f64).cbrt().ceil() as usize).max(1);
    let spacing = 10_f32;
    // Centre the grid on origin so the orbit camera frames it sensibly.
    let offset = -((side as f32) - 1.0) * 0.5 * spacing;

    'outer: for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                if spawned >= n {
                    break 'outer;
                }
                let pos = Vec3::new(
                    offset + (x as f32) * spacing,
                    offset + (y as f32) * spacing,
                    offset + (z as f32) * spacing,
                );
                let t = _Transform {
                    position: pos,
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                    name: Default::default(),
                    parent: None,
                };
                let path = SHAPE_PATHS[spawned % SHAPE_PATHS.len()];
                root.spawn(t, move |mut e| {
                    if !static_scene {
                        e.add_component(Rotator::default());
                    }
                    e.add_component(MeshRenderer::new(path));
                });
                spawned += 1;
            }
        }
    }

    // root
}

/// How high the generated hills rise above and dip below 0.
const HILLS: f32 = 4.0;

fn height(x: f32, z: f32) -> f32 {
    let rolling = (x / 24.0).sin() * (z / 24.0).cos();
    let ridges = ((x + z) / 11.0 + 1.3).sin();
    HILLS * (0.6 * rolling + 0.4 * ridges)
}

/// A square of hills `2 * reach` wide, centred on the origin, as a mesh asset of its own.
fn terrain(reach: f32) -> engine::MeshId {
    use engine::{Mesh, Vertex};
    let cells = ((2.0 * reach / 4.0) as u32).clamp(16, 640);
    let size = 2.0 * reach / cells as f32;
    let at = |i: u32| i as f32 * size - reach;
    let vertex = |i: u32, j: u32| {
        let (x, z) = (at(i), at(j));
        let slope = |dx: f32, dz: f32| height(x + dx, z + dz) - height(x - dx, z - dz);
        let normal = Vec3::new(-slope(0.1, 0.0), 0.2, -slope(0.0, 0.1)).normalize();
        Vertex::new([x, height(x, z), z], normal.into(), [x / 8.0, z / 8.0])
    };
    let vertices = (0..=cells)
        .flat_map(|i| (0..=cells).map(move |j| vertex(i, j)))
        .collect();
    let corner = |i: u32, j: u32| i * (cells + 1) + j;
    let square = |(i, j): (u32, u32)| {
        let (a, b) = (corner(i, j), corner(i + 1, j));
        let (c, d) = (corner(i + 1, j + 1), corner(i, j + 1));
        [a, d, c, a, c, b]
    };
    let squares = (0..cells).flat_map(|i| (0..cells).map(move |j| (i, j)));
    let mut mesh = Mesh::new(vertices, squares.flat_map(square).collect());
    mesh.generate_tangents();
    let mut reg = engine::asset::global().lock();
    let (id, _) = reg.request(std::path::Path::new("generated/terrain"));
    reg.resolve(id, std::sync::Arc::new(mesh));
    id
}

/// The ground is walled in so balls cannot roll off it.
fn build_physics_scene(args: &Args, n: u32, root: &WorldHandle) {
    use engine::physics::{
        BoxCollider, CapsuleCollider, MeshCollider, RigidBody, SphereCollider, Surface,
    };
    let (piles, shape, hills) = (args.piles, args.physics_shape, args.terrain);
    let surface = Surface {
        restitution: args.restitution,
        ..Surface::default()
    };
    let per = n.div_ceil(piles);
    let side = (per as f32).cbrt().ceil() as u32;
    let grid = (piles as f32).sqrt().ceil() as u32;
    // Note: a pile spreads as it collapses, so piles sit two widths apart to stay separate.
    let gap = side as f32 * 3.0 * 2.0;
    let reach = (grid * side) as f32 * 4.0;
    let slab = |position: Vec3, scale: Vec3| {
        let t = _Transform {
            position,
            scale,
            .._Transform::default()
        };
        let surface = surface.clone();
        root.spawn(t, move |mut e| {
            e.add_component(MeshRenderer::new(SHAPE_PATHS[0]))
                .add_component(BoxCollider {
                    surface,
                    ..BoxCollider::default()
                });
        });
    };
    let rise = if hills { HILLS } else { 0.0 };
    if hills {
        let id = terrain(reach);
        let mut ground = MeshCollider::new(id);
        ground.surface = surface.clone();
        root.spawn(_Transform::default(), move |mut e| {
            e.add_component(MeshRenderer::from_id(id))
                .add_component(ground);
        });
    } else {
        slab(Vec3::new(0.0, -1.0, 0.0), Vec3::new(reach, 1.0, reach));
    }
    for side in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
        let along = Vec3::splat(reach) - side.abs() * (reach - 1.0);
        slab(
            side * (reach + 1.0) + Vec3::Y * 2.0,
            Vec3::new(along.x, 2.0 + rise, along.z),
        );
    }
    let distance = (grid * side) as f32 * 8.0;
    root.spawn(_Transform::default(), move |mut e| {
        let mut orbit = OrbitController::new();
        (orbit.target, orbit.distance) = (Vec3::new(0.0, side as f32, 0.0), distance);
        e.add_component(Grabber::default())
            .add_component(orbit)
            .add_component(CameraComponent::new());
    });
    for i in 0..n {
        let (pile, j) = (i / per, i % per);
        let centre = |c: u32| (c as f32 - (grid - 1) as f32 * 0.5) * gap;
        let (x, y, z) = (j % side, j / side / side, (j / side) % side);
        let at = |c: u32| (c as f32 - side as f32 * 0.5) * 3.0;
        let t = _Transform {
            position: Vec3::new(
                centre(pile % grid) + at(x),
                2.0 + rise + y as f32 * 3.0,
                centre(pile / grid) + at(z),
            ),
            rotation: Quat::from_rotation_y(i as f32 * 0.37) * Quat::from_rotation_x(0.2),
            scale: Vec3::splat(0.5),
            .._Transform::default()
        };
        let pick = match (shape, i % 3) {
            (PhysicsShape::Box, _) | (PhysicsShape::Mixed, 0) => PhysicsShape::Box,
            (PhysicsShape::Ball, _) | (PhysicsShape::Mixed, 1) => PhysicsShape::Ball,
            _ => PhysicsShape::Capsule,
        };
        // Note: a ball isn't toppled by the tilt, so it is set off centre or the pile stands as columns.
        // The capsule mesh is twice as long as it is wide, so it is scaled to a 0.35 radius.
        let off_centre = Vec3::new((i as f32).sin(), 0.0, (i as f32).cos()) * 0.15;
        let t = match pick {
            PhysicsShape::Ball => _Transform {
                position: t.position + off_centre,
                ..t
            },
            PhysicsShape::Capsule => _Transform {
                scale: Vec3::splat(0.7),
                ..t
            },
            _ => t,
        };
        let surface = surface.clone();
        root.spawn(t, move |mut e| {
            e.add_component(RigidBody::default());
            match pick {
                PhysicsShape::Ball => e
                    .add_component(MeshRenderer::new(SHAPE_PATHS[1]))
                    .add_component(SphereCollider {
                        surface,
                        ..SphereCollider::default()
                    }),
                PhysicsShape::Capsule => e
                    .add_component(MeshRenderer::new(CAPSULE_PATH))
                    .add_component(CapsuleCollider {
                        surface,
                        ..CapsuleCollider::default()
                    }),
                _ => e
                    .add_component(MeshRenderer::new(SHAPE_PATHS[0]))
                    .add_component(BoxCollider {
                        surface,
                        ..BoxCollider::default()
                    }),
            };
        });
    }
}

/// Spawn the scene's camera entity: an `OrbitController` (mouse-driven
/// movement, reading the global `Input` accumulator) plus a `CameraComponent`
/// (turns that entity's position/rotation into view+proj matrices) on the
/// same entity, framing the origin.
/// Load what `project.json` says the game opens with. A project that names
/// no scene, or one that will not load, leaves an empty world — and a world
/// with no camera in it draws nothing, which is the honest thing for it to
/// do.
fn load_startup(root: &WorldHandle) {
    let Some(path) = engine::project::settings().startup_scene.as_ref() else {
        eprintln!("no startup_scene in {}", engine::project::PROJECT);
        return;
    };
    load_scene(path, root);
}

fn load_fountain(rate: f32, time_rays: bool, root: &WorldHandle) {
    load_scene(std::path::Path::new("scenes/fountain.scene"), root);
    // SAFETY: the window has not started, so nothing is reading this world.
    let world = unsafe { root.get_mut() };
    for (_, f) in world.get_all_components::<test_game_scripts::Fountain>() {
        let mut f = f.lock();
        (f.rate, f.time_rays) = (rate, time_rays);
    }
}

fn load_scene(path: &std::path::Path, root: &WorldHandle) {
    // SAFETY: the window has not started, so nothing is reading this world.
    let world = unsafe { root.get_mut() };
    match engine::scene_file::load_from(path, world, engine::transform::ROOT) {
        Ok(ids) => println!("loaded {} entities from {}", ids.len(), path.display()),
        Err(e) => eprintln!("{}: {e}", path.display()),
    }
}

fn spawn_camera(root: &WorldHandle) {
    root.spawn(_Transform::default(), |mut e| {
        e.add_component(OrbitController::new())
            .add_component(CameraComponent::new());
    });
}

/// Attach the overlay (F4). Its entity carries no transform meaning — the UI
/// tree is not the scene tree (ADR-0008), so the component exists only to
/// give the demo a per-frame `update`.
fn spawn_ui(root: &WorldHandle) {
    root.spawn(_Transform::default(), |mut e| {
        e.add_component(UiDemo::new());
    });
    // After `UiDemo`, which is what calls `set_theme` — the dock's default
    // style resolves the palette when it is constructed, not later, and
    // queued spawns are built in the order they were asked for.
    root.spawn(_Transform::default(), |mut e| {
        e.add_component(DockDemo::new());
    });
}

// ─── Entry point ────────────────────────────────────────────────────────────

fn main() {
    let args = Args::parse();

    let glb = args.glb.as_deref().map(engine::project::pin);
    // A bundle enters its own directory instead, so the same binary finds
    // its assets from the workspace and from `target/dist`.
    engine::project::enter(env!("CARGO_MANIFEST_DIR")).expect("enter project directory");
    println!(
        "Test-game: spawning {} shape(s){}",
        args.shapes,
        if args.static_scene {
            " (static, no Rotator)"
        } else {
            ""
        },
    );

    // This project's own components, which a scene file names like any
    // other. The editor gets them through the script dylib; a game binary
    // links the same crate and says so itself.
    test_game_scripts::register();

    let root = engine::new_world();
    // The project's own scene, camera and all, unless a benchmark grid was
    // asked for — which is what makes the editor's play button and this
    // binary show the same thing.
    match args.shapes {
        _ if let Some(n) = args.physics => build_physics_scene(&args, n, &root),
        _ if let Some(rate) = args.fountain => load_fountain(rate, !args.untimed_rays, &root),
        1 => load_startup(&root),
        n => {
            build_grid_scene(n, args.static_scene, &root);
            spawn_camera(&root);
        }
    }
    spawn_ui(&root);

    if let Some(glb) = &glb {
        // The hierarchy is built at the first frame boundary; its meshes
        // stream in from placeholder as decodes complete.
        let scene_id = engine::scene_asset::request_scene(glb);
        engine::scene_asset::spawn_subscene(scene_id, root.id(), _Transform::default());
        println!("Requested GLB subscene: {}", glb.display());
    }

    Window::new("Test Game").with_world(root).run();
}
