//! Runs the same scene in every backend and prints how long each step takes.
//!
//! `cargo run -r -p engine-physics --example bench -- --bodies 10000`

use std::time::{Duration, Instant};

use clap::Parser;
use engine_core::util::parallel::{BackendKind, global};
use engine_physics::{BodyDesc, BodyKind, PhysicsBackend, STEP, Shape, ShapeDesc, backends};
use glam::{Quat, Vec3};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 4096)]
    bodies: u32,
    #[arg(long, default_value_t = 600)]
    steps: u32,
    /// Only this backend. Every registered one by default.
    #[arg(long)]
    backend: Option<String>,
}

fn body(kind: BodyKind, position: Vec3, half_extents: Vec3) -> BodyDesc {
    let shape = Shape::Cuboid { half_extents };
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
        }],
    }
}

/// A cube of boxes, a little apart and slightly rotated so it does not land flat.
fn build(b: &mut dyn PhysicsBackend, n: u32) {
    let side = (n as f32).cbrt().ceil() as u32;
    let ground = Vec3::new(side as f32 * 4.0, 1.0, side as f32 * 4.0);
    b.insert(n, &body(BodyKind::Fixed, Vec3::new(0.0, -1.0, 0.0), ground));
    for i in 0..n {
        let (x, y, z) = (i % side, i / side / side, (i / side) % side);
        let at = |c: u32| (c as f32 - side as f32 * 0.5) * 2.5;
        let mut desc = body(
            BodyKind::Dynamic,
            Vec3::new(at(x), 2.0 + y as f32 * 2.5, at(z)),
            Vec3::splat(0.5),
        );
        desc.rotation = Quat::from_rotation_y(i as f32 * 0.37) * Quat::from_rotation_x(0.2);
        b.insert(i, &desc);
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn main() {
    let args = Args::parse();
    // Note: counts the calling thread, as `ENGINE_NUM_THREADS` does in the engine.
    let threads = match std::env::var("ENGINE_NUM_THREADS") {
        Ok(n) => n
            .parse()
            .expect("ENGINE_NUM_THREADS must be a positive integer"),
        Err(_) => std::thread::available_parallelism().map_or(1, |n| n.get()),
    };
    global::init(BackendKind::from_env(), threads.max(2) - 1);
    println!("engine pool: {} threads", global::num_threads());
    println!(
        "{} bodies, {} steps of {:.4} s",
        args.bodies, args.steps, STEP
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
        build(b.as_mut(), args.bodies);
        let insert = t.elapsed();
        let mut steps = Vec::with_capacity(args.steps as usize);
        let mut moved = Duration::ZERO;
        let (mut sink, mut poses) = (0.0, Vec::new());
        for _ in 0..args.steps {
            let t = Instant::now();
            b.step(STEP);
            steps.push(t.elapsed());
            let t = Instant::now();
            b.moved(&mut poses);
            sink += poses.iter().map(|p| p.1.y).sum::<f32>();
            moved += t.elapsed();
        }
        std::hint::black_box(sink);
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
    }
}
