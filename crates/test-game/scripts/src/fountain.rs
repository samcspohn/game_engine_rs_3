//! A fountain of cubes on ballistic paths, for timing ray casts.
//! Each frame a projectile casts from where it is to where it will be, and bounces off what it meets.
//! The fountain prints the projectile count and what the casts and spawns cost once a second.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use engine::glam::{Quat, Vec3};
use engine::physics::{self, GRAVITY};
use engine::transform::{_Transform, Transform};
use engine::{Component, Entity, Export, MeshRenderer, World};

const CUBE: &str = "assets/cube/cube.obj";
/// A bounce slower than this ends the projectile.
const REST: f32 = 1.0;
const RESTITUTION: f32 = 0.5;

static ALIVE: AtomicU64 = AtomicU64::new(0);

/// Each thread counts into its own line, so the counting doesn't slow the casts it measures.
#[repr(align(128))]
struct Tally {
    rays: AtomicU64,
    hits: AtomicU64,
    ns: AtomicU64,
    spawns: AtomicU64,
    spawn_ns: AtomicU64,
}

const SHARDS: usize = 256;
static TALLIES: [Tally; SHARDS] = [const {
    Tally {
        rays: AtomicU64::new(0),
        hits: AtomicU64::new(0),
        ns: AtomicU64::new(0),
        spawns: AtomicU64::new(0),
        spawn_ns: AtomicU64::new(0),
    }
}; SHARDS];

fn tally() -> &'static Tally {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local!(static SHARD: usize = NEXT.fetch_add(1, Relaxed) % SHARDS);
    &TALLIES[SHARD.with(|s| *s)]
}

fn take(field: impl Fn(&Tally) -> &AtomicU64) -> u64 {
    TALLIES.iter().map(|t| field(t).swap(0, Relaxed)).sum()
}

/// Launches `rate` cubes a second up a cone `spread` radians wide.
#[derive(Clone, Export)]
pub struct Fountain {
    #[export]
    pub rate: f32,
    #[export]
    pub speed: f32,
    #[export]
    pub spread: f32,
    /// Seconds a projectile lives.
    #[export]
    pub life: f32,
    #[export]
    pub size: f32,
    owed: f32,
    seed: u64,
    since: f32,
    frames: u32,
}

impl Default for Fountain {
    fn default() -> Self {
        Self {
            rate: 2000.0,
            speed: 25.0,
            spread: 0.35,
            life: 6.0,
            size: 0.25,
            owed: 0.0,
            seed: 0x9e37_79b9_7f4a_7c15,
            since: 0.0,
            frames: 0,
        }
    }
}

impl Fountain {
    /// Note: splitmix64, mapped to [0, 1).
    fn random(&mut self) -> f32 {
        self.seed = self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn launch(&mut self, at: Vec3, world: &World) {
        let tilt = self.spread * self.random().sqrt();
        let turn = std::f32::consts::TAU * self.random();
        let aim = Quat::from_rotation_y(turn) * Quat::from_rotation_x(tilt);
        let speed = self.speed * (0.8 + 0.4 * self.random());
        let projectile = Projectile {
            velocity: aim * Vec3::Y * speed,
            life: self.life,
        };
        let t = _Transform {
            position: at,
            rotation: aim,
            scale: Vec3::splat(self.size),
            .._Transform::default()
        };
        // Note: instantiating is queueing here plus building at the frame boundary.
        let start = Instant::now();
        world.spawn(t, move |mut e| {
            let start = Instant::now();
            e.add_component(MeshRenderer::new(CUBE))
                .add_component(projectile);
            let tally = tally();
            tally
                .spawn_ns
                .fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
            tally.spawns.fetch_add(1, Relaxed);
        });
        let queued = start.elapsed().as_nanos() as u64;
        tally().spawn_ns.fetch_add(queued, Relaxed);
        ALIVE.fetch_add(1, Relaxed);
    }

    fn report(&mut self, dt: f32) {
        (self.since, self.frames) = (self.since + dt, self.frames + 1);
        if self.since < 1.0 {
            return;
        }
        let (rays, hits) = (take(|t| &t.rays), take(|t| &t.hits));
        let ns = take(|t| &t.ns) as f64;
        let threads = engine::engine_core::util::parallel::global::num_threads();
        let (spawns, spawn_ns) = (take(|t| &t.spawns), take(|t| &t.spawn_ns) as f64);
        println!(
            "fountain: {} alive, {:.0} rays/s, {:.0} hits/s, {:.0} ns/ray, {:.3} ms of casts/frame on {} threads, \
             {:.0} ns/spawn, {:.3} ms of spawns/frame",
            ALIVE.load(Relaxed),
            rays as f32 / self.since,
            hits as f32 / self.since,
            ns / rays.max(1) as f64,
            // Note: casts run on every pool thread, so the summed time is split over them.
            ns / 1e6 / self.frames as f64 / threads as f64,
            threads,
            spawn_ns / spawns.max(1) as f64,
            spawn_ns / 1e6 / self.frames as f64,
        );
        (self.since, self.frames) = (0.0, 0);
    }
}

impl Component for Fountain {
    fn update(&mut self, dt: f32, transform: &Transform, world: &World) {
        self.owed += self.rate * dt;
        let at = transform.lock().get_global_position();
        while self.owed >= 1.0 {
            self.owed -= 1.0;
            self.launch(at, world);
        }
        self.report(dt);
    }
}

/// A cube on a ballistic path, spawned by a `Fountain`.
#[derive(Clone, Default)]
pub struct Projectile {
    pub velocity: Vec3,
    pub life: f32,
}

impl Export for Projectile {}

impl Projectile {
    fn end(&self, transform: &Transform, world: &World) {
        world.destroy(Entity::new(transform.get_idx()));
        ALIVE.fetch_sub(1, Relaxed);
    }
}

impl Component for Projectile {
    fn update(&mut self, dt: f32, transform: &Transform, world: &World) {
        self.life -= dt;
        if self.life < 0.0 {
            return self.end(transform, world);
        }
        let from = transform.lock().get_position();
        let velocity = self.velocity + GRAVITY * dt;
        let step = (self.velocity + velocity) * 0.5 * dt;
        let start = Instant::now();
        let hit = physics::raycast(world, from, step, step.length());
        let tally = tally();
        tally
            .ns
            .fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        tally.rays.fetch_add(1, Relaxed);
        let Some(hit) = hit else {
            self.velocity = velocity;
            return transform.lock().set_position(from + step);
        };
        tally.hits.fetch_add(1, Relaxed);
        self.velocity = velocity.reflect(hit.normal) * RESTITUTION;
        if self.velocity.length() < REST {
            return self.end(transform, world);
        }
        transform.lock().set_position(hit.point + hit.normal * 0.01);
    }
}
