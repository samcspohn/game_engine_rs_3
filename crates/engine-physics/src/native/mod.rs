//! The engine's own rigid-body backend, selected with `ENGINE_PHYSICS=native`.
//!
//! Each step finds contacts for the awake bodies, solves them, and puts
//! islands that have come to rest to sleep. See docs/notes/physics.md.

mod bvh;
mod collide;
mod par;
mod shape;
mod solver;

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use glam::{Quat, Vec3};

use crate::backend::{BodyDesc, BodyKind, PhysicsBackend};
use bvh::{Aabb, Bvh};
use collide::Placed;
use shape::Collider;

const NONE: u32 = u32::MAX;
/// Overlap allowed at rest, which keeps resting contacts from flickering.
const SLOP: f32 = 0.005;
/// Contacts are made this far apart, so a body stops at a surface instead of passing into it.
const SPECULATIVE: f32 = 4.0 * SLOP;
/// In m/s, counting the speed of a body's far edge from its spin.
const SLEEP_SPEED: f32 = 0.05;
const TIME_TO_SLEEP: f32 = 0.5;

pub(crate) fn make() -> Box<dyn PhysicsBackend> {
    Box::<Native>::default()
}

struct Body {
    key: u32,
    /// Unique for the backend's lifetime, so a reused key never inherits old contacts.
    serial: u32,
    kind: BodyKind,
    position: Vec3,
    rotation: Quat,
    velocity: Vec3,
    spin: Vec3,
    inv_mass: f32,
    inv_inertia: Vec3,
    linear_damping: f32,
    angular_damping: f32,
    shapes: Vec<Collider>,
    extent: f32,
    awake: bool,
    sleep_time: f32,
    /// The sleeping island it belongs to, when asleep.
    island: u32,
    target: Option<(Vec3, Quat)>,
}

impl Body {
    fn placed(&self, sub: usize) -> Placed {
        Placed {
            shape: self.shapes[sub].shape,
            center: self.position,
            rotation: self.rotation,
        }
    }

    /// How far any point of the body can travel in `dt`. Zero for a body at rest.
    fn reach(&self, dt: f32) -> f32 {
        (self.velocity.length() + self.spin.length() * self.extent) * dt
    }

    fn asleep(&self) -> bool {
        self.kind == BodyKind::Dynamic && !self.awake
    }
}

#[derive(Clone, Copy, Default)]
struct ContactPoint {
    position: Vec3,
    separation: f32,
    /// In body `a`'s frame, to match the point next step.
    local: Vec3,
    normal_impulse: f32,
    tangent_impulse: Vec3,
}

struct Contact {
    key: u128,
    a: u32,
    b: u32,
    normal: Vec3,
    friction: f32,
    restitution: f32,
    points: [ContactPoint; 4],
    count: usize,
}

/// The impulses a contact ended its last step with, used to start the next.
#[derive(Clone, Copy, Default)]
struct Warm {
    local: [Vec3; 4],
    normal: [f32; 4],
    tangent: [Vec3; 4],
    count: usize,
}

impl Warm {
    fn of(c: &Contact) -> Self {
        let mut w = Warm {
            count: c.count,
            ..Warm::default()
        };
        for (i, p) in c.points[..c.count].iter().enumerate() {
            (w.local[i], w.normal[i], w.tangent[i]) =
                (p.local, p.normal_impulse, p.tangent_impulse);
        }
        w
    }
}

/// Bodies that fell asleep together, and their contacts' impulses for when they wake.
struct Island {
    keys: Vec<u32>,
    warm: Vec<(u128, Warm)>,
}

#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_u128(&mut self, n: u128) {
        self.write_u64(n as u64);
        self.write_u64((n >> 64) as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

type WarmMap = HashMap<u128, Warm, BuildHasherDefault<Fx>>;
const SHARDS: usize = 64;

/// Last step's impulses by contact key, split in shards so they rebuild in parallel.
struct WarmCache(Vec<WarmMap>);

impl Default for WarmCache {
    fn default() -> Self {
        Self((0..SHARDS).map(|_| WarmMap::default()).collect())
    }
}

/// Note: a different mix from `Fx`, so each shard's map still spreads its keys.
fn shard(key: u128) -> usize {
    let k = key as u64 ^ (key >> 64) as u64;
    (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
}

impl WarmCache {
    fn get(&self, key: u128) -> Option<&Warm> {
        self.0[shard(key)].get(&key)
    }

    fn insert(&mut self, key: u128, w: Warm) {
        self.0[shard(key)].insert(key, w);
    }

    /// Keeps the contacts that stayed awake, which `island` marks with `NONE`.
    fn rebuild(&mut self, contacts: &[Contact], island: &[u32]) {
        let of = par::fill(
            contacts.len(),
            par::Work {
                grain: 1024,
                per_thread: 4096,
            },
            |i| match island[i] {
                NONE => shard(contacts[i].key) as u8,
                _ => u8::MAX,
            },
        );
        let maps = par::Shared::new(&mut self.0);
        let per_thread = if contacts.len() < 4096 { SHARDS } else { 1 };
        par::split(
            SHARDS,
            par::Work {
                grain: 1,
                per_thread,
            },
            |r| {
                for s in r {
                    // SAFETY: the pool hands out each shard once.
                    let map = unsafe { maps.get(s) };
                    map.clear();
                    let mine = contacts.iter().zip(&of).filter(|(_, o)| **o as usize == s);
                    map.extend(mine.map(|(c, _)| (c.key, Warm::of(c))));
                }
            },
        );
    }
}

/// Note: a root is always linked under a smaller one, so each root is its set's smallest member.
fn find(parent: &[AtomicU32], mut x: u32) -> u32 {
    loop {
        let up = parent[x as usize].load(Ordering::Relaxed);
        if up == x {
            return x;
        }
        let next = parent[up as usize].load(Ordering::Relaxed);
        if next != up {
            let _ = parent[x as usize].compare_exchange_weak(
                up,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        x = next;
    }
}

fn union(parent: &[AtomicU32], a: u32, b: u32) {
    loop {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra == rb {
            return;
        }
        let (hi, lo) = (ra.max(rb), ra.min(rb));
        let linked =
            parent[hi as usize].compare_exchange(hi, lo, Ordering::Relaxed, Ordering::Relaxed);
        if linked.is_ok() {
            return;
        }
    }
}

#[derive(Default)]
struct Native {
    bodies: Vec<Body>,
    /// Key to index in `bodies`.
    index: Vec<u32>,
    serial: u32,
    /// Fixed and sleeping bodies, rebuilt only when that set changes.
    rest: Bvh,
    rest_dirty: bool,
    awake_tree: Bvh,
    warm: WarmCache,
    islands: Vec<Option<Island>>,
    free_islands: Vec<u32>,
    /// Space a removed or fixed body changed, where sleepers must wake.
    disturbed: Vec<Aabb>,
    moved: Vec<u32>,
    /// Last step's contacts, kept for their allocation.
    contacts: Vec<Contact>,
    scratch: solver::Scratch,
}

/// A tree item is a body index and which of its shapes.
fn leaf(body: usize, sub: usize) -> u32 {
    (body as u32) << 2 | sub as u32
}

fn unleaf(id: u32) -> (usize, usize) {
    ((id >> 2) as usize, (id & 3) as usize)
}

fn pair_key(a: &Body, sa: usize, b: &Body, sb: usize) -> u128 {
    (a.serial as u128) << 48 | (b.serial as u128) << 16 | (sa as u128) << 8 | sb as u128
}

impl Native {
    fn index_of(&self, key: u32) -> Option<usize> {
        let i = *self.index.get(key as usize)?;
        (i != NONE).then_some(i as usize)
    }

    fn any_asleep(&self) -> bool {
        self.free_islands.len() < self.islands.len()
    }

    fn mark(&mut self, i: usize) {
        if self.any_asleep() {
            let b = &self.bodies[i];
            let aabbs = b.shapes.iter().map(|c| c.aabb(b.position, b.rotation));
            self.disturbed.extend(aabbs);
        }
    }

    fn wake(&mut self, i: usize) {
        if !self.bodies[i].asleep() {
            return;
        }
        let id = self.bodies[i].island;
        let island = self.islands[id as usize]
            .take()
            .expect("a sleeping body has an island");
        self.free_islands.push(id);
        for key in island.keys {
            let j = self
                .index_of(key)
                .expect("sleeping bodies are woken before removal");
            let b = &mut self.bodies[j];
            (b.awake, b.sleep_time) = (true, 0.0);
        }
        for (key, w) in island.warm {
            self.warm.insert(key, w);
        }
        self.rest_dirty = true;
    }

    fn rebuild_rest(&mut self) {
        let mut items = Vec::new();
        for (i, b) in self.bodies.iter().enumerate() {
            if b.kind == BodyKind::Fixed || b.asleep() {
                for (s, c) in b.shapes.iter().enumerate() {
                    let aabb = c.aabb(b.position, b.rotation).grow(0.5 * SPECULATIVE);
                    items.push((aabb, leaf(i, s)));
                }
            }
        }
        self.rest.build(items);
        self.rest_dirty = false;
    }

    fn wake_disturbed(&mut self) {
        if self.disturbed.is_empty() {
            return;
        }
        if self.rest_dirty {
            self.rebuild_rest();
        }
        let mut hit = Vec::new();
        for aabb in self.disturbed.drain(..) {
            self.rest
                .query(&aabb.grow(SPECULATIVE), |id| hit.push(unleaf(id).0));
        }
        for i in hit {
            self.wake(i);
        }
    }

    fn new_island(&mut self) -> u32 {
        let island = Island {
            keys: Vec::new(),
            warm: Vec::new(),
        };
        if let Some(id) = self.free_islands.pop() {
            self.islands[id as usize] = Some(island);
            return id;
        }
        self.islands.push(Some(island));
        self.islands.len() as u32 - 1
    }

    fn find_contacts(&mut self, awake: &[u32], dt: f32) -> (Vec<Contact>, Vec<usize>) {
        let bodies = &self.bodies;
        let items = par::collect(awake.len(), par::BODIES, |r| {
            let mut out = Vec::new();
            for &i in &awake[r] {
                let b = &bodies[i as usize];
                let grow = b.reach(dt) + 0.5 * SPECULATIVE;
                for (s, c) in b.shapes.iter().enumerate() {
                    out.push((
                        c.aabb(b.position, b.rotation).grow(grow),
                        leaf(i as usize, s),
                    ));
                }
            }
            out
        });
        self.awake_tree.build(items);
        if self.rest_dirty {
            self.rebuild_rest();
        }
        let mut contacts = std::mem::take(&mut self.contacts);
        let this = &*self;
        let leaves = this.awake_tree.items();
        par::collect_into(&mut contacts, leaves.len(), par::LEAVES, |r| {
            let (mut out, mut near) = (Vec::new(), Vec::new());
            for &(aabb, id) in &leaves[r] {
                near.clear();
                this.awake_tree.query(&aabb, |o| {
                    if o > id {
                        near.push(o);
                    }
                });
                this.rest.query(&aabb, |o| near.push(o));
                out.extend(near.iter().filter_map(|&o| this.contact(id, o, dt)));
            }
            out
        });
        let bodies = &self.bodies;
        let wake = par::collect(contacts.len(), par::BODIES, |r| {
            let ends = contacts[r]
                .iter()
                .flat_map(|c| [c.a as usize, c.b as usize]);
            ends.filter(|&i| bodies[i].asleep()).collect()
        });
        (contacts, wake)
    }

    /// `awake` in the order the awake tree holds it, so nearby bodies sit together.
    /// Contacts come out in that order too, so a thread's share of bodies matches its share of contacts.
    fn tree_order(&self, awake: &[u32]) -> Vec<u32> {
        let mut seen = vec![false; self.bodies.len()];
        let mut out = Vec::with_capacity(awake.len());
        for &(_, id) in self.awake_tree.items() {
            let i = unleaf(id).0;
            if !std::mem::replace(&mut seen[i], true) {
                out.push(i as u32);
            }
        }
        // Note: a body with no shapes isn't in the tree.
        out.extend(awake.iter().filter(|&&i| !seen[i as usize]));
        out
    }

    /// The contact between two tree items, if their shapes are close enough to touch this step.
    fn contact(&self, x: u32, y: u32, dt: f32) -> Option<Contact> {
        let ((mut ia, mut sa), (mut ib, mut sb)) = (unleaf(x), unleaf(y));
        let (a, b) = (&self.bodies[ia], &self.bodies[ib]);
        if ia == ib || (a.kind != BodyKind::Dynamic && b.kind != BodyKind::Dynamic) {
            return None;
        }
        // A fixed order, so the same pair has the same key and normal every step.
        if (a.serial, sa) > (b.serial, sb) {
            (ia, sa, ib, sb) = (ib, sb, ia, sa);
        }
        let (a, b) = (&self.bodies[ia], &self.bodies[ib]);
        let speculative = SPECULATIVE + a.reach(dt) + b.reach(dt);
        let m = collide::collide(&a.placed(sa), &b.placed(sb), speculative);
        if m.count == 0 {
            return None;
        }
        let key = pair_key(a, sa, b, sb);
        let (ca, cb) = (&a.shapes[sa], &b.shapes[sb]);
        let mut c = Contact {
            key,
            a: ia as u32,
            b: ib as u32,
            normal: m.normal,
            friction: 0.5 * (ca.friction + cb.friction),
            restitution: 0.5 * (ca.restitution + cb.restitution),
            points: [ContactPoint::default(); 4],
            count: m.count,
        };
        let to_local = a.rotation.inverse();
        let near = (0.1 * a.extent).max(0.01).powi(2);
        let warm = self.warm.get(key);
        for (p, &(position, separation)) in c.points.iter_mut().zip(m.points()) {
            let local = to_local * (position - a.position);
            *p = ContactPoint {
                position,
                separation,
                local,
                ..ContactPoint::default()
            };
            let Some(w) = warm else { continue };
            if let Some(j) = (0..w.count).find(|&j| (w.local[j] - local).length_squared() < near) {
                (p.normal_impulse, p.tangent_impulse) = (w.normal[j], w.tangent[j]);
            }
        }
        Some(c)
    }

    /// Puts islands at rest to sleep and returns the island each contact went to sleep with.
    fn sleep(&mut self, awake: &[u32], contacts: &[Contact], dt: f32) -> Vec<u32> {
        let bodies = &self.bodies;
        let dynamic = par::fill(awake.len(), par::BODIES, |s| {
            bodies[awake[s] as usize].kind == BodyKind::Dynamic
        });
        let mut slot = vec![NONE; self.bodies.len()];
        let ss = par::Shared::new(&mut slot);
        par::split(awake.len(), par::BODIES, |r| {
            for s in r.filter(|&s| dynamic[s]) {
                // SAFETY: `awake` lists each body once.
                unsafe { ss.write(awake[s] as usize, s as u32) };
            }
        });
        let parent: Vec<AtomicU32> = (0..awake.len() as u32).map(AtomicU32::new).collect();
        let keep: Vec<AtomicBool> = (0..awake.len()).map(|_| AtomicBool::new(false)).collect();
        par::split(contacts.len(), par::BODIES, |r| {
            for c in &contacts[r] {
                let (sa, sb) = (slot[c.a as usize], slot[c.b as usize]);
                if sa != NONE && sb != NONE {
                    union(&parent, sa, sb);
                    continue;
                }
                // A moving kinematic body keeps what it touches awake.
                for (s, other) in [(sa, c.b), (sb, c.a)] {
                    let o = &bodies[other as usize];
                    let moving = o.velocity != Vec3::ZERO || o.spin != Vec3::ZERO;
                    if s != NONE && o.kind == BodyKind::Kinematic && moving {
                        keep[s as usize].store(true, Ordering::Relaxed);
                    }
                }
            }
        });
        let root = par::fill(awake.len(), par::BODIES, |s| find(&parent, s as u32));
        let bs = par::Shared::new(&mut self.bodies);
        let times = par::fill(awake.len(), par::BODIES, |s| {
            if !dynamic[s] {
                return f32::MAX;
            }
            // SAFETY: `awake` lists each body once.
            let b = unsafe { bs.get(awake[s] as usize) };
            let speed = b.velocity.length() + b.extent * b.spin.length();
            b.sleep_time = if speed > SLEEP_SPEED || keep[s].load(Ordering::Relaxed) {
                0.0
            } else {
                b.sleep_time + dt
            };
            b.sleep_time
        });
        // Note: a time is never negative, so its bits sort the same way it does.
        let rest: Vec<AtomicU32> = (0..awake.len())
            .map(|_| AtomicU32::new(f32::MAX.to_bits()))
            .collect();
        par::split(awake.len(), par::BODIES, |r| {
            for s in r.filter(|&s| dynamic[s]) {
                rest[root[s] as usize].fetch_min(times[s].to_bits(), Ordering::Relaxed);
            }
        });
        let mut island = vec![NONE; awake.len()];
        for (s, &i) in awake.iter().enumerate() {
            if !dynamic[s] {
                continue;
            }
            let r = root[s] as usize;
            if f32::from_bits(rest[r].load(Ordering::Relaxed)) < TIME_TO_SLEEP {
                continue;
            }
            if island[r] == NONE {
                island[r] = self.new_island();
            }
            let b = &mut self.bodies[i as usize];
            (b.awake, b.velocity, b.spin, b.island) = (false, Vec3::ZERO, Vec3::ZERO, island[r]);
            let key = b.key;
            self.islands[island[r] as usize]
                .as_mut()
                .unwrap()
                .keys
                .push(key);
            self.rest_dirty = true;
        }
        let of = |c: &Contact| {
            let s = [slot[c.a as usize], slot[c.b as usize]]
                .into_iter()
                .find(|&s| s != NONE)?;
            Some(island[root[s as usize] as usize])
        };
        par::fill(contacts.len(), par::BODIES, |k| {
            of(&contacts[k]).unwrap_or(NONE)
        })
    }
}

impl PhysicsBackend for Native {
    fn insert(&mut self, key: u32, desc: &BodyDesc) {
        self.remove(key);
        assert!(desc.shapes.len() <= 4, "a body has at most 4 shapes");
        let shapes: Vec<Collider> = desc.shapes.iter().map(Collider::new).collect();
        let (mass, inertia) = shapes
            .iter()
            .map(Collider::mass)
            .fold((0.0, Vec3::ZERO), |a, b| (a.0 + b.0, a.1 + b.1));
        let dynamic = desc.kind == BodyKind::Dynamic;
        let recip = |x: f32| if dynamic && x > 0.0 { 1.0 / x } else { 0.0 };
        let body = Body {
            key,
            serial: self.serial,
            kind: desc.kind,
            position: desc.position,
            rotation: desc.rotation.normalize(),
            velocity: Vec3::ZERO,
            spin: Vec3::ZERO,
            inv_mass: recip(mass),
            inv_inertia: Vec3::new(recip(inertia.x), recip(inertia.y), recip(inertia.z)),
            linear_damping: desc.linear_damping,
            angular_damping: desc.angular_damping,
            extent: shapes.iter().map(Collider::extent).fold(0.0, f32::max),
            shapes,
            awake: true,
            sleep_time: 0.0,
            island: NONE,
            target: None,
        };
        self.serial = self.serial.wrapping_add(1);
        let i = self.bodies.len();
        self.bodies.push(body);
        if key as usize >= self.index.len() {
            self.index.resize(key as usize + 1, NONE);
        }
        self.index[key as usize] = i as u32;
        if desc.kind == BodyKind::Fixed {
            self.rest_dirty = true;
            self.mark(i);
        }
    }

    fn remove(&mut self, key: u32) {
        let Some(i) = self.index_of(key) else { return };
        self.wake(i);
        self.mark(i);
        self.bodies.swap_remove(i);
        if let Some(b) = self.bodies.get(i) {
            self.index[b.key as usize] = i as u32;
        }
        self.index[key as usize] = NONE;
        self.rest_dirty = true;
    }

    fn set_kinematic_pose(&mut self, key: u32, position: Vec3, rotation: Quat) {
        let Some(i) = self.index_of(key) else { return };
        let b = &mut self.bodies[i];
        if b.kind == BodyKind::Kinematic {
            b.target = Some((position, rotation));
        }
    }

    fn step(&mut self, dt: f32) {
        self.wake_disturbed();

        let mut awake = Vec::new();
        let mut targets = Vec::new();
        for (i, b) in self.bodies.iter_mut().enumerate() {
            match b.kind {
                BodyKind::Dynamic if b.awake => awake.push(i as u32),
                BodyKind::Kinematic => {
                    awake.push(i as u32);
                    (b.velocity, b.spin) = (Vec3::ZERO, Vec3::ZERO);
                    if let Some((p, q)) = b.target.take() {
                        b.velocity = (p - b.position) / dt;
                        let turn = q * b.rotation.inverse();
                        let turn = if turn.w < 0.0 { -turn } else { turn };
                        let (axis, angle) = turn.to_axis_angle();
                        b.spin = axis * (angle / dt);
                        targets.push((i, p, q));
                    }
                }
                _ => {}
            }
        }
        let (mut contacts, wake) = self.find_contacts(&awake, dt);
        let awake = self.tree_order(&awake);
        let scratch = &mut self.scratch;
        solver::solve(
            scratch,
            &mut self.bodies,
            &awake,
            &mut contacts,
            crate::GRAVITY,
            dt,
        );

        for (i, p, q) in targets {
            (self.bodies[i].position, self.bodies[i].rotation) = (p, q);
        }
        let bodies = &self.bodies;
        par::collect_into(&mut self.moved, awake.len(), par::BODIES, |r| {
            let dynamic = awake[r].iter().map(|&i| &bodies[i as usize]);
            dynamic
                .filter(|b| b.kind == BodyKind::Dynamic)
                .map(|b| b.key)
                .collect()
        });
        let slept = self.sleep(&awake, &contacts, dt);
        self.warm.rebuild(&contacts, &slept);

        for (c, &id) in contacts.iter().zip(&slept).filter(|(_, id)| **id != NONE) {
            let island = self.islands[id as usize].as_mut().unwrap();
            island.warm.push((c.key, Warm::of(c)));
        }
        for i in wake {
            self.wake(i);
        }
        self.contacts = contacts;
    }

    fn moved(&self, f: &mut dyn FnMut(u32, Vec3, Quat)) {
        for &key in &self.moved {
            if let Some(i) = self.index_of(key) {
                let b = &self.bodies[i];
                f(key, b.position, b.rotation);
            }
        }
    }

    fn len(&self) -> usize {
        self.bodies.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Shape, ShapeDesc};
    use engine_core::util::parallel::{BackendKind, global};

    fn desc(kind: BodyKind, position: Vec3, shape: Shape) -> BodyDesc {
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

    fn cube(h: f32) -> Shape {
        Shape::Cuboid {
            half_extents: Vec3::splat(h),
        }
    }

    /// Note: holds a lock, because the pool takes one outside thread at a time.
    fn world() -> (parking_lot::MutexGuard<'static, ()>, Native) {
        static ONE: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        let lock = ONE.lock();
        let _ = global::init(BackendKind::MyPool, 4);
        (lock, Native::default())
    }

    fn ground(w: &mut Native) {
        let slab = Shape::Cuboid {
            half_extents: Vec3::new(20.0, 1.0, 20.0),
        };
        w.insert(100, &desc(BodyKind::Fixed, Vec3::new(0.0, -1.0, 0.0), slab));
    }

    fn pose(w: &Native, key: u32) -> (Vec3, Quat) {
        let b = &w.bodies[w.index_of(key).unwrap()];
        (b.position, b.rotation)
    }

    fn run(w: &mut Native, steps: u32) {
        for _ in 0..steps {
            w.step(crate::STEP);
        }
    }

    #[test]
    fn a_stack_of_boxes_stands_and_falls_asleep() {
        let (_lock, mut w) = world();
        ground(&mut w);
        for k in 0..8 {
            let at = Vec3::new(0.0, 0.5 + k as f32 * 1.0, 0.0);
            w.insert(k, &desc(BodyKind::Dynamic, at, cube(0.5)));
        }
        run(&mut w, 600);
        for k in 0..8 {
            let (p, _) = pose(&w, k);
            let want = 0.5 + k as f32;
            assert!(
                Vec3::new(p.x, 0.0, p.z).length() < 0.02,
                "box {k} drifted to {p}"
            );
            // Note: each contact sinks by about SLOP, more under more weight.
            let sag = want - p.y;
            assert!(
                sag > 0.0 && sag < 0.01 * (k + 1) as f32,
                "box {k} at {} not {want}",
                p.y
            );
        }
        assert!(
            w.bodies
                .iter()
                .all(|b| b.asleep() || b.kind == BodyKind::Fixed)
        );
        assert!(w.moved.is_empty());
    }

    #[test]
    fn a_pile_split_across_threads_comes_out_the_same_every_run() {
        let (_lock, _) = world();
        let drop = || {
            let mut w = Native::default();
            ground(&mut w);
            for k in 0..512u32 {
                let (x, y, z) = (k % 8, k / 64, (k / 8) % 8);
                let at = Vec3::new(x as f32 * 1.1, 1.0 + y as f32 * 1.1, z as f32 * 1.1);
                let mut d = desc(BodyKind::Dynamic, at, cube(0.5));
                d.rotation = Quat::from_rotation_y(k as f32 * 0.37);
                w.insert(k, &d);
            }
            run(&mut w, 90);
            (0..512).map(|k| pose(&w, k)).collect::<Vec<_>>()
        };
        assert!(drop() == drop());
    }

    #[test]
    fn spheres_and_capsules_rest_on_the_ground() {
        let (_lock, mut w) = world();
        ground(&mut w);
        let lying = Shape::Capsule {
            half_height: 0.5,
            radius: 0.25,
        };
        let mut capsule = desc(BodyKind::Dynamic, Vec3::new(3.0, 1.0, 0.0), lying);
        capsule.rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        w.insert(1, &capsule);
        w.insert(
            2,
            &desc(
                BodyKind::Dynamic,
                Vec3::new(-3.0, 2.0, 0.0),
                Shape::Ball { radius: 0.5 },
            ),
        );
        run(&mut w, 300);
        assert!(
            (pose(&w, 1).0.y - 0.25).abs() < 0.02,
            "capsule at {}",
            pose(&w, 1).0
        );
        assert!(
            (pose(&w, 2).0.y - 0.5).abs() < 0.02,
            "ball at {}",
            pose(&w, 2).0
        );
    }

    #[test]
    fn removing_the_ground_wakes_what_slept_on_it() {
        let (_lock, mut w) = world();
        ground(&mut w);
        w.insert(
            1,
            &desc(BodyKind::Dynamic, Vec3::new(0.0, 0.5, 0.0), cube(0.5)),
        );
        run(&mut w, 120);
        assert!(!w.bodies[w.index_of(1).unwrap()].awake);
        w.remove(100);
        run(&mut w, 30);
        assert!(
            pose(&w, 1).0.y < 0.0,
            "the box falls once its ground is gone"
        );
    }

    #[test]
    fn a_kinematic_paddle_pushes_a_box() {
        let (_lock, mut w) = world();
        ground(&mut w);
        w.insert(
            1,
            &desc(BodyKind::Dynamic, Vec3::new(0.0, 0.5, 0.0), cube(0.5)),
        );
        w.insert(
            2,
            &desc(BodyKind::Kinematic, Vec3::new(-2.0, 0.5, 0.0), cube(0.5)),
        );
        for i in 0..120 {
            let x = -2.0 + i as f32 * 0.02;
            w.set_kinematic_pose(2, Vec3::new(x, 0.5, 0.0), Quat::IDENTITY);
            w.step(crate::STEP);
        }
        assert!(pose(&w, 1).0.x > 0.3, "pushed to {}", pose(&w, 1).0);
    }
}
