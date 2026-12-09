//! A fountain of cubes on ballistic paths, for timing ray casts.
//! Each frame a projectile casts from where it is to where it will be, and bounces off what it meets.
//! The fountain prints the projectile count and what the casts cost once a second.
//! Each frame's projectiles are one `spawn_many` batch, built on the pool's threads.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use engine::glam::{Quat, Vec3};
use engine::physics::{self, GRAVITY};
use engine::transform::{_Transform, Transform};
use engine::{Component, Entity, Export, MeshId, MeshRenderer, World};

const CUBE: &str = "assets/cube/cube.obj";
/// A bounce slower than this ends the projectile.
const REST: f32 = 1.0;
const RESTITUTION: f32 = 0.5;

static ALIVE: AtomicU64 = AtomicU64::new(0);
/// The fountain's `time_rays`, where every projectile can read it.
static TIME_RAYS: AtomicBool = AtomicBool::new(true);
/// One projectile slot in this many times its ray, because two clock reads cost about as much as a cast.
const SAMPLE: u32 = 64;

/// Each thread counts into its own line, so the counting doesn't slow the casts it measures.
#[repr(align(128))]
struct Tally {
    rays: AtomicU64,
    hits: AtomicU64,
    timed: AtomicU64,
    ns: AtomicU64,
}

const SHARDS: usize = 256;
static TALLIES: [Tally; SHARDS] = [const {
    Tally {
        rays: AtomicU64::new(0),
        hits: AtomicU64::new(0),
        timed: AtomicU64::new(0),
        ns: AtomicU64::new(0),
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
    #[export]
    pub time_rays: bool,
    owed: f32,
    seed: u64,
    since: f32,
    frames: u32,
    launched: u64,
    cube: Option<MeshId>,
}

impl Default for Fountain {
    fn default() -> Self {
        Self {
            rate: 2000.0,
            speed: 25.0,
            spread: 0.35,
            life: 6.0,
            size: 0.25,
            time_rays: true,
            owed: 0.0,
            seed: 0x9e37_79b9_7f4a_7c15,
            since: 0.0,
            frames: 0,
            launched: 0,
            cube: None,
        }
    }
}

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// Note: splitmix64's finaliser, mapped to [0, 1).
fn unit(mut z: u64) -> f32 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

/// What a frame's batch shares, so each projectile's launch depends only on its place in the batch.
#[derive(Clone, Copy)]
struct Volley {
    seed: u64,
    at: Vec3,
    speed: f32,
    spread: f32,
    life: f32,
    size: f32,
}

impl Volley {
    fn aim(&self, k: usize) -> (Quat, f32) {
        let r = |j: u64| {
            unit(
                self.seed
                    .wrapping_add((3 * k as u64 + j + 1).wrapping_mul(GOLDEN)),
            )
        };
        let (tilt, turn) = (self.spread * r(0).sqrt(), std::f32::consts::TAU * r(1));
        let aim = Quat::from_rotation_y(turn) * Quat::from_rotation_x(tilt);
        (aim, self.speed * (0.8 + 0.4 * r(2)))
    }

    fn transform(&self, k: usize) -> _Transform {
        let (rotation, scale) = (self.aim(k).0, Vec3::splat(self.size));
        _Transform {
            position: self.at,
            rotation,
            scale,
            .._Transform::default()
        }
    }

    fn projectile(&self, k: usize) -> Projectile {
        let (aim, speed) = self.aim(k);
        Projectile {
            velocity: aim * Vec3::Y * speed,
            life: self.life,
        }
    }
}

impl Fountain {
    fn launch(&mut self, n: usize, at: Vec3, world: &World) {
        let cube = *self
            .cube
            .get_or_insert_with(|| MeshRenderer::new(CUBE).mesh_id());
        let (speed, spread, life, size) = (self.speed, self.spread, self.life, self.size);
        let v = Volley {
            seed: self.seed,
            at,
            speed,
            spread,
            life,
            size,
        };
        self.seed = self.seed.wrapping_add((3 * n as u64).wrapping_mul(GOLDEN));
        world
            .spawn_many(n)
            .with_transform(move |k| v.transform(k))
            .with(move |k| v.projectile(k))
            .with(MeshRenderer::many(cube, n))
            .build();
        ALIVE.fetch_add(n as u64, Relaxed);
        self.launched += n as u64;
    }

    fn report(&mut self, dt: f32) {
        (self.since, self.frames) = (self.since + dt, self.frames + 1);
        if self.since < 1.0 {
            return;
        }
        let (rays, hits) = (take(|t| &t.rays), take(|t| &t.hits));
        let (timed, ns) = (take(|t| &t.timed), take(|t| &t.ns) as f64);
        let threads = engine::engine_core::util::parallel::global::num_threads();
        let casts = match timed {
            0 => "casts untimed".to_string(),
            // Note: casts run on every pool thread, so the summed time is split over them.
            _ => format!(
                "{:.0} ns/ray, {:.3} ms of casts/frame on {threads} threads",
                ns / timed as f64,
                ns / timed as f64 * rays as f64 / 1e6 / self.frames as f64 / threads as f64,
            ),
        };
        println!(
            "fountain: {} alive, {:.0} rays/s, {:.0} hits/s, {casts}, {:.0} launched/s",
            ALIVE.load(Relaxed),
            rays as f32 / self.since,
            hits as f32 / self.since,
            self.launched as f32 / self.since,
        );
        (self.since, self.frames, self.launched) = (0.0, 0, 0);
    }
}

impl Component for Fountain {
    fn update(&mut self, dt: f32, transform: &Transform, world: &World) {
        TIME_RAYS.store(self.time_rays, Relaxed);
        self.owed += self.rate * dt;
        let n = self.owed as usize;
        if n > 0 {
            self.owed -= n as f32;
            self.launch(n, transform.lock().get_global_position(), world);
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
        let timed = TIME_RAYS.load(Relaxed) && transform.get_idx() % SAMPLE == 0;
        let start = timed.then(Instant::now);
        let hit = physics::raycast(world, from, step, step.length());
        let tally = tally();
        if let Some(start) = start {
            tally
                .ns
                .fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
            tally.timed.fetch_add(1, Relaxed);
        }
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
