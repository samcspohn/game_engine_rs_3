//! Runs the same scene in every backend and prints how long each step takes.
//!
//! `cargo run -r -p engine-physics --example bench -- --bodies 10000`

use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use engine_core::util::numa;
use engine_core::util::parallel::{BackendKind, global};
use engine_physics::{
    BodyDesc, BodyKind, PhysicsBackend, STEP, Shape, ShapeDesc, TriMesh, backends,
};
use glam::{Quat, Vec3};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 4096)]
    bodies: u32,
    #[arg(long, default_value_t = 600)]
    steps: u32,
    /// Splits the bodies into this many separate piles on a square grid.
    #[arg(long, default_value_t = 1)]
    piles: u32,
    /// Only this backend. Every registered one by default.
    #[arg(long)]
    backend: Option<String>,
    #[arg(long, value_enum, default_value_t = Bodies::Box)]
    shape: Bodies,
    /// Drops the bodies onto a triangle mesh of hills instead of a flat ground, as test-game's `--terrain` does.
    #[arg(long, default_value_t = false)]
    terrain: bool,
    /// Every body's and the ground's restitution, so piles bounce as they land.
    #[arg(long, default_value_t = 0.0)]
    restitution: f32,
}

#[derive(Clone, Copy, ValueEnum)]
enum Bodies {
    Box,
    Ball,
    Capsule,
    /// Boxes, balls and capsules in turn.
    Mixed,
}

impl Bodies {
    fn shape(self, i: u32) -> Shape {
        match (self, i % 3) {
            (Bodies::Box, _) | (Bodies::Mixed, 0) => Shape::Cuboid {
                half_extents: Vec3::splat(0.5),
            },
            (Bodies::Ball, _) | (Bodies::Mixed, 1) => Shape::Ball { radius: 0.5 },
            _ => Shape::Capsule {
                half_height: 0.35,
                radius: 0.35,
            },
        }
    }
}

fn body(kind: BodyKind, position: Vec3, shape: Shape) -> BodyDesc {
    BodyDesc {
        kind,
        position,
        rotation: Quat::IDENTITY,
        linear_damping: 0.0,
        angular_damping: 0.05,
        shapes: vec![ShapeDesc {
            shape,
            friction: 0.5,
            restitution: 0.0,
            density: 1.0,
            rolling_resistance: 0.05,
        }],
    }
}

/// How high the hills rise above and dip below 0.
const HILLS: f32 = 4.0;

/// A square of hills `2 * reach` wide, centred on the origin.
fn hills(reach: f32) -> Shape {
    let height = |x: f32, z: f32| {
        let rolling = (x / 24.0).sin() * (z / 24.0).cos();
        HILLS * (0.6 * rolling + 0.4 * ((x + z) / 11.0 + 1.3).sin())
    };
    let cells = ((2.0 * reach / 4.0) as u32).clamp(16, 640);
    let at = |i: u32| i as f32 * 2.0 * reach / cells as f32 - reach;
    let vertex = |i: u32, j: u32| Vec3::new(at(i), height(at(i), at(j)), at(j));
    let vertices = (0..=cells).flat_map(|i| (0..=cells).map(move |j| vertex(i, j)));
    let corner = |i: u32, j: u32| i * (cells + 1) + j;
    let square = |(i, j): (u32, u32)| {
        let (a, b) = (corner(i, j), corner(i + 1, j));
        let (c, d) = (corner(i + 1, j + 1), corner(i, j + 1));
        [[a, d, c], [a, c, b]]
    };
    let squares = (0..cells).flat_map(|i| (0..cells).map(move |j| (i, j)));
    Shape::Mesh(std::sync::Arc::new(TriMesh {
        vertices: vertices.collect(),
        triangles: squares.flat_map(square).collect(),
    }))
}

/// Cubes of bodies on a square grid, a little apart and slightly rotated so they do not land flat.
/// The ground is walled in so balls cannot roll off it.
fn build(b: &mut dyn PhysicsBackend, args: &Args) {
    let (n, piles, bodies, terrain) = (args.bodies, args.piles, args.shape, args.terrain);
    let bouncy = |mut d: BodyDesc| {
        d.shapes[0].restitution = args.restitution;
        d
    };
    let per = n.div_ceil(piles);
    let side = (per as f32).cbrt().ceil() as u32;
    let grid = (piles as f32).sqrt().ceil() as u32;
    // Note: a pile spreads as it collapses, so piles sit two widths apart to stay separate.
    let gap = side as f32 * 2.5 * 2.0;
    let reach = (grid * side) as f32 * 4.0;
    let slab =
        |at: Vec3, half_extents: Vec3| body(BodyKind::Fixed, at, Shape::Cuboid { half_extents });
    let rise = if terrain { HILLS } else { 0.0 };
    let ground = match terrain {
        true => body(BodyKind::Fixed, Vec3::ZERO, hills(reach)),
        false => slab(Vec3::new(0.0, -1.0, 0.0), Vec3::new(reach, 1.0, reach)),
    };
    b.insert(n, &bouncy(ground));
    for (k, side) in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z]
        .into_iter()
        .enumerate()
    {
        let along = Vec3::splat(reach) - side.abs() * (reach - 1.0);
        let at = side * (reach + 1.0) + Vec3::Y * 2.0;
        b.insert(
            n + 1 + k as u32,
            &slab(at, Vec3::new(along.x, 2.0 + rise, along.z)),
        );
    }
    for i in 0..n {
        let (pile, j) = (i / per, i % per);
        let centre = |c: u32| (c as f32 - (grid - 1) as f32 * 0.5) * gap;
        let (x, y, z) = (j % side, j / side / side, (j / side) % side);
        let at = |c: u32| (c as f32 - side as f32 * 0.5) * 2.5;
        let position = Vec3::new(
            centre(pile % grid) + at(x),
            2.0 + rise + y as f32 * 2.5,
            centre(pile / grid) + at(z),
        );
        let shape = bodies.shape(i);
        // Note: a ball isn't toppled by the tilt, so it is set off centre or the pile stands as columns.
        let off_centre = Vec3::new((i as f32).sin(), 0.0, (i as f32).cos()) * 0.15;
        let position = position + off_centre * f32::from(matches!(shape, Shape::Ball { .. }));
        let mut desc = body(BodyKind::Dynamic, position, shape);
        desc.rotation = Quat::from_rotation_y(i as f32 * 0.37) * Quat::from_rotation_x(0.2);
        b.insert(i, &bouncy(desc));
    }
}

/// Prints each phase's mean time over the last `steps` steps.
fn print_phases(phases: Vec<(&'static str, Duration)>, steps: u32) {
    let each = phases
        .iter()
        .map(|&(p, d)| format!("{p} {:.2}", ms(d) / steps as f64));
    eprintln!("PHASES ms/step: {}", each.collect::<Vec<_>>().join(" | "));
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn main() {
    let args = Args::parse();
    // Note: pinned like the engine's pool, so the numbers match the game.
    let cpus = numa::current_affinity().expect("read the cpu affinity");
    let mut cpus = numa::cores_without(&cpus, &numa::realtime_cpus());
    // Note: counts the calling thread and defaults to one per core, as `ENGINE_NUM_THREADS` does in the engine.
    let threads = match std::env::var("ENGINE_NUM_THREADS") {
        Ok(n) => n
            .parse()
            .expect("ENGINE_NUM_THREADS must be a positive integer"),
        Err(_) => numa::cores(&cpus),
    };
    numa::cores_first(&mut cpus);
    global::init_pinned(BackendKind::from_env(), threads.max(2) - 1, &cpus);
    println!("engine pool: {} threads", global::num_threads());
    println!(
        "{} bodies in {} piles, {} steps of {:.4} s",
        args.bodies, args.piles, args.steps, STEP
    );
    println!(
        "{:<12} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "backend", "insert", "mean", "settled", "p50", "p95", "max", "moved"
    );
    for backend in backends() {
        if args.backend.as_deref().is_some_and(|n| n != backend.name) {
            continue;
        }
        let mut b = (backend.make)();
        let t = Instant::now();
        build(b.as_mut(), &args);
        let insert = t.elapsed();
        let mut steps = Vec::with_capacity(args.steps as usize);
        let mut moved = Duration::ZERO;
        let (mut sink, mut poses) = (0.0, Vec::new());
        let mut heights: Vec<f32> = Vec::new();
        let dt: f32 = std::env::var("DT").map_or(STEP, |v| 1.0 / v.parse::<f32>().unwrap());
        let mut window = Duration::ZERO;
        for k in 0..args.steps {
            if k % 100 == 0 && k > 0 {
                eprintln!(
                    "AWAKE step {k} t={:.1}s awake={} step={:.1}ms",
                    k as f32 * dt,
                    poses.len(),
                    ms(window) / 100.0
                );
                print_phases(b.phases(), 100);
                window = Duration::ZERO;
            }
            let t = Instant::now();
            b.step(dt);
            window += t.elapsed();
            steps.push(t.elapsed());
            let t = Instant::now();
            b.moved(&mut poses);
            sink += poses.iter().map(|p| p.1.y).sum::<f32>();
            moved += t.elapsed();
            for &(key, at, _) in &poses {
                if heights.len() <= key as usize {
                    heights.resize(key as usize + 1, f32::NAN);
                }
                heights[key as usize] = at.y;
            }
        }
        std::hint::black_box(sink);
        print_phases(
            b.phases(),
            args.steps - args.steps.saturating_sub(1) / 100 * 100,
        );
        let mean = steps.iter().sum::<Duration>() / args.steps;
        // Note: the last quarter, once the pile has landed and contacts peak.
        let last = &steps[steps.len() * 3 / 4..];
        let settled = last.iter().sum::<Duration>() / last.len().max(1) as u32;
        steps.sort();
        let at = |q: f32| ms(steps[((steps.len() - 1) as f32 * q) as usize]);
        println!(
            "{:<12} {:>7.1}ms {:>7.3}ms {:>7.3}ms {:>7.3}ms {:>7.3}ms {:>7.3}ms {:>7.3}ms",
            backend.name,
            ms(insert),
            ms(mean),
            ms(settled),
            at(0.5),
            at(0.95),
            at(1.0),
            ms(moved / args.steps)
        );
        let seen = heights.iter().filter(|y| !y.is_nan());
        let highest = seen.clone().fold(f32::MIN, |a, &y| a.max(y));
        println!(
            "{:<12} above 1.2 m {}, highest {highest:.1} m, below the floor {}",
            "",
            seen.clone().filter(|&&y| y > 1.2).count(),
            seen.filter(|&&y| y < 0.0).count(),
        );
    }
}
