//! The engine's own rigid-body backend, selected with `ENGINE_PHYSICS=native`.
//!
//! Each step finds contacts for the awake bodies, solves them, and puts
//! islands that have come to rest to sleep. See docs/notes/physics.md.

mod avbd;
mod bvh;
mod collide;
mod contacts;
mod islands;
mod mesh;
mod separate;
use crate::par;
mod shape;
mod solver;

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use glam::{Quat, Vec3};

use crate::backend::{BodyDesc, BodyKind, PhysicsBackend, Pushed, Shape};
use crate::query::{Poses, Snapshot, State};
use bvh::Four;
pub(crate) use bvh::{Aabb, Bvh};
use collide::{BoxPair, Manifold, Placed};
use contacts::Contacts;
pub(crate) use shape::Collider;

const NONE: u32 = u32::MAX;
/// Marks a kinematic body with a target in the awake list, until the target is taken.
const AIMED: u32 = 1 << 31;
/// Overlap allowed at rest, which keeps resting contacts from flickering.
const SLOP: f32 = 0.005;
/// Contacts are made this far apart, so a body stops at a surface instead of passing into it.
const SPECULATIVE: f32 = 4.0 * SLOP;
/// How many neighbouring leaves in tree order share one walk of the trees in the pair search.
/// Note: it matches the four lanes of `Four`.
const GROUP: usize = 4;
/// How many times its largest leaf a group's box may be before each leaf walks the trees alone.
const SPREAD: f32 = 8.0;
/// In m/s, counting the speed of a body's far edge from its spin.
const SLEEP_SPEED: f32 = 0.05;
/// How far a resting body may creep or turn from where it came to rest, counting its far edge.
const REST_DRIFT: f32 = SLEEP_SPEED * TIME_TO_SLEEP;
const TIME_TO_SLEEP: f32 = 0.5;

pub(crate) fn make() -> Box<dyn PhysicsBackend> {
    Box::<Native>::default()
}

pub(crate) fn make_avbd() -> Box<dyn PhysicsBackend> {
    Box::new(Native::avbd())
}

pub(crate) fn make_islands() -> Box<dyn PhysicsBackend> {
    Box::new(Native::islands(true, islands::block_size()))
}

pub(crate) fn make_islands_async() -> Box<dyn PhysicsBackend> {
    Box::new(Native::islands(false, islands::block_size()))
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
    /// Where its sleep time started counting.
    rest_pose: (Vec3, Quat),
    /// Whether it went past the sleep speed or drift last step, which wakes a sleeper it touches.
    moving: bool,
    /// Which of `Resting`'s trees holds its leaves, `BIG` or `SMALL`, or 0 for neither.
    resting_in: u8,
    /// The sleeping island it belongs to, when asleep.
    island: u32,
    /// Its color in `avbd`'s last step, where the next coloring starts.
    color: u32,
    target: Option<(Vec3, Quat)>,
}

impl Body {
    fn placed(&self, sub: usize) -> Placed {
        Placed {
            shape: self.shapes[sub].shape.clone(),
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

    fn wakes_sleepers(&self) -> bool {
        match self.kind {
            BodyKind::Dynamic => self.moving,
            BodyKind::Kinematic => self.velocity != Vec3::ZERO || self.spin != Vec3::ZERO,
            BodyKind::Fixed => false,
        }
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
    /// The normal's and friction's stiffness, kept only by `avbd`.
    penalty: [f32; 2],
}

struct Contact {
    key: u128,
    /// The tree leaf whose query found it.
    finder: u32,
    a: u32,
    b: u32,
    normal: Vec3,
    friction: f32,
    restitution: f32,
    points: [ContactPoint; 4],
    count: usize,
    /// The most torque against rolling per unit of normal force.
    rolling: f32,
    /// The rolling rows' carried impulse, about the tangents, and `avbd`'s stiffness for them.
    rolling_impulse: Vec3,
    rolling_penalty: f32,
}

fn bouncy(b: &Body) -> bool {
    b.shapes.iter().any(|s| s.restitution > 0.0)
}

/// Whether leaves neighbouring in tree order are near enough to walk the trees as one box.
fn compact(group: &[(Aabb, u32)]) -> bool {
    let around = group.iter().fold(group[0].0, |a, (b, _)| a.union(*b));
    let largest = group
        .iter()
        .map(|(b, _)| (b.max - b.min).max_element())
        .fold(0.0, f32::max);
    (around.max - around.min).max_element() <= SPREAD * largest
}

/// Two tree items that may touch, as bodies and shape indices in their contact's order.
#[derive(Clone, Copy)]
struct Pair {
    finder: u32,
    other: u32,
    a: usize,
    sa: usize,
    b: usize,
    sb: usize,
    speculative: f32,
}

impl Pair {
    /// The pair's box test input, when both shapes are boxes.
    fn boxes(&self, bodies: &[Body]) -> Option<BoxPair> {
        let (a, b) = (&bodies[self.a], &bodies[self.b]);
        let (&Shape::Cuboid { half_extents: ha }, &Shape::Cuboid { half_extents: hb }) =
            (&a.shapes[self.sa].shape, &b.shapes[self.sb].shape)
        else {
            return None;
        };
        let (qa, qb, d) = (a.rotation, b.rotation, b.position - a.position);
        Some(BoxPair {
            qa,
            qb,
            d,
            ha,
            hb,
            speculative: self.speculative,
        })
    }
}

/// The impulses a contact ended its last step with, used to start the next.
#[derive(Clone, Copy, Default)]
struct Warm {
    local: [Vec3; 4],
    normal: [f32; 4],
    tangent: [Vec3; 4],
    penalty: [[f32; 2]; 4],
    count: usize,
    rolling: (Vec3, f32),
}

impl Warm {
    fn of(c: &Contact) -> Self {
        let mut w = Warm {
            count: c.count,
            rolling: (c.rolling_impulse, c.rolling_penalty),
            ..Warm::default()
        };
        for (i, p) in c.points[..c.count].iter().enumerate() {
            (w.local[i], w.normal[i], w.tangent[i], w.penalty[i]) =
                (p.local, p.normal_impulse, p.tangent_impulse, p.penalty);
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
    /// Note: a product's low bits see only the input's low bits, so the mixed high bits are rotated down.
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

type WarmMap = HashMap<u128, Warm, BuildHasherDefault<Fx>>;

/// Last step's contacts, and the run of them each tree leaf found.
/// Note: contacts come out in nearly the same order every step, so a lookup reads near the last one.
#[derive(Default)]
struct WarmCache {
    last: Contacts,
    /// By leaf, its run in `last` as the part, where it starts there and its length.
    /// Note: a leaf that found nothing last step keeps an older run, which `get` skips.
    runs: Vec<[u32; 3]>,
    /// Impulses of islands that woke since the last rebuild.
    woken: WarmMap,
}

impl WarmCache {
    /// Looks in the runs of both leaves, because the other one may have found the pair last step.
    fn get(&self, key: u128, finder: u32, other: u32) -> Option<Warm> {
        for leaf in [finder, other] {
            let Some(&[part, at, len]) = self.runs.get(leaf as usize) else {
                continue;
            };
            let found = (part as usize) < self.last.parts();
            let run = found.then(|| self.last.part(part as usize));
            let run = run.and_then(|p| p.get(at as usize..(at + len) as usize));
            let run = run.filter(|run| run.first().is_some_and(|c| c.finder == leaf));
            if let Some(c) = run.unwrap_or_default().iter().find(|c| c.key == key) {
                return Some(Warm::of(c));
            }
        }
        self.woken.get(&key).copied()
    }

    fn insert(&mut self, key: u128, w: Warm) {
        self.woken.insert(key, w);
    }

    /// Returns the step before last's contacts, to reuse their allocation.
    /// Note: contacts that went to sleep stay too, because their leaves aren't queried until they wake.
    fn rebuild(&mut self, contacts: Contacts, leaves: usize) -> Contacts {
        if self.runs.len() < leaves {
            par::fill_into(&mut self.runs, leaves, par::BODIES, |_| [0; 3]);
        }
        let runs = par::Shared::new(&mut self.runs);
        let one = par::Work {
            grain: 1,
            per_thread: 1,
        };
        // Note: a search call covers whole leaves, so each leaf's run sits in one part.
        par::split(contacts.parts(), one, |r| {
            for p in r {
                let part = contacts.part(p);
                let finder = |j: usize| part[j].finder;
                for j in (0..part.len()).filter(|&j| j == 0 || finder(j) != finder(j - 1)) {
                    let len = part[j..]
                        .iter()
                        .take_while(|c| c.finder == finder(j))
                        .count();
                    let run = [p as u32, j as u32, len as u32];
                    // SAFETY: a leaf's contacts are one run, so one start writes each leaf.
                    unsafe { runs.write(finder(j) as usize, run) };
                }
            }
        });
        self.woken.clear();
        std::mem::replace(&mut self.last, contacts)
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

enum Solver {
    Soft(solver::Scratch),
    Avbd(avbd::Scratch),
    Islands(islands::Scratch),
}

impl Default for Solver {
    fn default() -> Self {
        Self::Soft(solver::Scratch::default())
    }
}

#[derive(Default)]
struct Native {
    bodies: Vec<Body>,
    /// Key to index in `bodies`.
    index: Vec<u32>,
    serial: u32,
    rest: Resting,
    /// Shared with queries once handed out, so each is built in buffers no query holds.
    awake_tree: Arc<Bvh>,
    awake_spare: Arc<Bvh>,
    /// The awake list and kinematic targets that `prepare` made for the next step.
    /// Note: a change to the bodies clears it, so the step prepares again.
    prepared: Option<(Vec<u32>, Vec<(usize, Vec3, Quat)>, f32)>,
    poses: Poses,
    /// Each body index's key, for queries. Empty after a body comes or goes, until the next snapshot.
    keys: Arc<Vec<u32>>,
    warm: WarmCache,
    islands: Vec<Option<Island>>,
    free_islands: Vec<u32>,
    /// Space a removed or fixed body changed, where sleepers must wake.
    disturbed: Vec<Aabb>,
    /// The keys of the bodies the last step moved, kinematic ones too, until a snapshot takes them.
    moved: Vec<u32>,
    /// The step before last's contacts, kept for their buffers.
    contacts: Contacts,
    /// Last step's awake bodies in tree order, the order each thread last wrote them in.
    order: Vec<u32>,
    /// Bodies woken or added since last step.
    joined: Vec<u32>,
    /// Set when a removal moved a body, so `order` no longer holds the right indices.
    order_dirty: bool,
    solver: Solver,
    /// How many bodies have a shape with restitution, so `avbd` skips looking for bounces without one.
    bouncy: usize,
    laps: Laps,
}

/// Time spent in each phase of a step, added up over steps.
#[derive(Default)]
pub(super) struct Laps {
    at: Option<Instant>,
    times: Vec<(&'static str, Duration)>,
}

impl Laps {
    fn start(&mut self) {
        self.at = Some(Instant::now());
    }

    /// Adds the time since the last lap to phase `name`.
    pub(super) fn lap(&mut self, name: &'static str) {
        let now = Instant::now();
        let took = now - self.at.replace(now).unwrap_or(now);
        match self.times.iter_mut().find(|t| t.0 == name) {
            Some(t) => t.1 += took,
            None => self.times.push((name, took)),
        }
    }
}

/// A tree item is a body index and which of its shapes.
const BIG: u8 = 1;
const SMALL: u8 = 2;

/// Fixed and sleeping bodies. Those that fell asleep since the last full build sit in a small second tree.
/// A body that woke keeps its leaves until the next full build, and `query` skips them.
#[derive(Default)]
struct Resting {
    trees: [Arc<Bvh>; 2],
    spares: [Arc<Bvh>; 2],
    /// Bodies put in the small tree, some of which may have woken since.
    recent: Vec<u32>,
    /// Bodies in the big tree, and how many of them woke since.
    big: usize,
    stale: usize,
    /// A full build is due, because a fixed body came or a body went and moved another's index.
    full: bool,
    /// The small tree is due.
    grown: bool,
}

impl Resting {
    fn query(&self, bodies: &[Body], aabb: &Aabb, mut f: impl FnMut(&Aabb, u32)) {
        for (tree, holds) in self.trees.iter().zip([BIG, SMALL]) {
            tree.query(aabb, |b, o| {
                if bodies[unleaf(o).0].resting_in == holds {
                    f(b, o)
                }
            });
        }
    }
}

/// Grown by half the margin, because the awake leaves that meet them are grown by the other half.
fn resting_leaves(b: &Body, i: usize) -> impl Iterator<Item = (Aabb, u32)> + '_ {
    let shapes = b.shapes.iter().enumerate();
    shapes.map(move |(s, c)| {
        (
            c.aabb(b.position, b.rotation).grow(0.5 * SPECULATIVE),
            leaf(i, s),
        )
    })
}

/// Starts loading `v` into cache.
fn prefetch<T>(v: &T) {
    #[cfg(target_arch = "x86_64")]
    for line in (0..size_of::<T>()).step_by(64) {
        let at = (v as *const T as *const i8).wrapping_add(line);
        // SAFETY: a prefetch never faults.
        unsafe { std::arch::x86_64::_mm_prefetch(at, std::arch::x86_64::_MM_HINT_T0) };
    }
}

/// Builds `tree` in buffers no query holds, its own or `spare`'s, or new ones when both are held.
fn rebuild(tree: &mut Arc<Bvh>, spare: &mut Arc<Bvh>, fill: impl FnOnce(&mut Vec<(Aabb, u32)>)) {
    if Arc::get_mut(tree).is_none() {
        std::mem::swap(tree, spare);
    }
    if Arc::get_mut(tree).is_none() {
        *tree = Arc::default();
    }
    Arc::get_mut(tree).unwrap().build(fill);
}

fn leaf(body: usize, sub: usize) -> u32 {
    (body as u32) << 2 | sub as u32
}

pub(crate) fn unleaf(id: u32) -> (usize, usize) {
    ((id >> 2) as usize, (id & 3) as usize)
}

fn pair_key(a: &Body, sa: usize, b: &Body, sb: usize) -> u128 {
    (a.serial as u128) << 48 | (b.serial as u128) << 16 | (sa as u128) << 8 | sb as u128
}

impl Native {
    fn avbd() -> Self {
        Self {
            solver: Solver::Avbd(avbd::Scratch::default()),
            ..Self::default()
        }
    }

    fn islands(exact: bool, block: usize) -> Self {
        Self {
            solver: Solver::Islands(islands::Scratch::new(exact, block)),
            ..Self::default()
        }
    }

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
            (b.awake, b.sleep_time, b.rest_pose) = (true, 0.0, (b.position, b.rotation));
            self.rest.stale += (b.resting_in == BIG) as usize;
            b.resting_in = 0;
            self.joined.push(j as u32);
        }
        for (key, w) in island.warm {
            self.warm.insert(key, w);
        }
    }

    /// Builds the small tree, or both once it or the woken leaves outgrow a fraction of the big one.
    fn update_rest(&mut self) {
        let rest = &mut self.rest;
        if !rest.full && rest.grown {
            let bodies = &self.bodies;
            rest.recent
                .retain(|&i| bodies[i as usize].resting_in == SMALL);
            rest.full = 8 * rest.recent.len() > rest.big || 2 * rest.stale > rest.big;
        }
        if rest.full {
            self.build_rest();
        } else if rest.grown {
            let (bodies, recent) = (&self.bodies, &rest.recent);
            rebuild(&mut rest.trees[1], &mut rest.spares[1], |items| {
                par::collect_into(items, recent.len(), par::BODIES, |r| {
                    let at = recent[r].iter().map(|&i| i as usize);
                    at.flat_map(|i| resting_leaves(&bodies[i], i)).collect()
                })
            });
            rest.grown = false;
        }
    }

    fn build_rest(&mut self) {
        let n = self.bodies.len();
        let bs = par::Shared::new(&mut self.bodies);
        let items = par::collect(n, par::BODIES, |r| {
            let mut out = Vec::new();
            for i in r {
                // SAFETY: the pool hands out each body once.
                let b = unsafe { bs.get(i) };
                if b.kind == BodyKind::Fixed || b.asleep() {
                    b.resting_in = BIG;
                    out.extend(resting_leaves(b, i));
                }
            }
            out
        });
        let rest = &mut self.rest;
        rest.big = self.bodies.iter().filter(|b| b.resting_in == BIG).count();
        rebuild(&mut rest.trees[0], &mut rest.spares[0], |v| *v = items);
        rebuild(&mut rest.trees[1], &mut rest.spares[1], Vec::clear);
        rest.recent.clear();
        (rest.stale, rest.full, rest.grown) = (0, false, false);
    }

    fn wake_disturbed(&mut self) {
        if self.disturbed.is_empty() {
            return;
        }
        self.update_rest();
        let mut hit = Vec::new();
        for aabb in self.disturbed.drain(..) {
            let grown = aabb.grow(SPECULATIVE);
            self.rest
                .query(&self.bodies, &grown, |_, id| hit.push(unleaf(id).0));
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

    /// Builds the next step's awake list and trees on the poses as they are now, which queries share.
    /// Note: a step of another length still uses the margins made for `dt`.
    fn prepare(&mut self, dt: f32) {
        self.laps.start();
        self.wake_disturbed();
        self.laps.lap("wake");
        let (awake, targets) = self.awake_list(dt);
        self.laps.lap("awake list");
        let bodies = &self.bodies;
        rebuild(&mut self.awake_tree, &mut self.awake_spare, |items| {
            par::collect_into(items, awake.len(), par::BODIES, |r| {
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
            })
        });
        self.laps.lap("awake tree");
        self.update_rest();
        self.laps.lap("resting trees");
        let awake = self.tree_order(&awake);
        self.laps.lap("tree order");
        self.prepared = Some((awake, targets, dt));
    }

    fn find_contacts(&mut self, dt: f32) -> (Contacts, Vec<usize>) {
        let mut contacts = std::mem::take(&mut self.contacts);
        let this = &*self;
        let leaves = this.awake_tree.items();
        contacts.search(leaves.len(), par::LEAVES, |r, out| {
            let (mut near, mut touching) = (Vec::new(), <[Vec<u32>; GROUP]>::default());
            let (mut pairs, mut boxes, mut sats) = (Vec::new(), Vec::new(), Vec::new());
            let chunks = r.clone().step_by(GROUP).map(|s| s..(s + GROUP).min(r.end));
            let groups = chunks.flat_map(|g| {
                let split = !compact(&leaves[g.clone()]);
                let n = if split { g.len() } else { 1 };
                (0..n).map(move |k| {
                    if split {
                        g.start + k..g.start + k + 1
                    } else {
                        g.clone()
                    }
                })
            });
            for g in groups {
                let group = &leaves[g.clone()];
                let around = group.iter().fold(group[0].0, |a, (b, _)| a.union(*b));
                near.clear();
                this.awake_tree
                    .query_after(g.end - 1, &around, |b, o| near.push((*b, o)));
                this.rest
                    .query(&this.bodies, &around, |b, o| near.push((*b, o)));
                let four = Four::new(group.iter().map(|(b, _)| *b));
                touching.iter_mut().for_each(Vec::clear);
                // Note: a leaf of the group pairs only with the group's leaves after it.
                let later = group
                    .iter()
                    .enumerate()
                    .map(|(j, &(b, o))| (b, o, (1 << j) - 1));
                for (b, o, lanes) in later.chain(near.iter().map(|&(b, o)| (b, o, 0xf))) {
                    let mut hits = four.hits(&b) & lanes;
                    while hits != 0 {
                        touching[hits.trailing_zeros() as usize].push(o);
                        hits &= hits - 1;
                    }
                }
                // Note: the bodies and warm runs are loaded together, so their cache misses overlap.
                for &o in touching.iter().flatten() {
                    prefetch(&this.bodies[unleaf(o).0]);
                }
                for (_, id) in group {
                    this.warm.runs.get(*id as usize).map(prefetch);
                }
                pairs.clear();
                boxes.clear();
                for ((_, id), found) in group.iter().zip(&touching) {
                    pairs.extend(found.iter().filter_map(|&o| this.pair(*id, o, dt)));
                }
                boxes.extend(pairs.iter().filter_map(|p| p.boxes(&this.bodies)));
                separate::separate(&boxes, &mut sats);
                let mut sats = sats.iter();
                for p in &pairs {
                    if this.mesh_contacts(p, out) {
                        continue;
                    }
                    let (a, b) = (this.bodies[p.a].placed(p.sa), this.bodies[p.b].placed(p.sb));
                    let m = match p.boxes(&this.bodies) {
                        Some(q) => collide::box_contact(
                            &a,
                            q.ha,
                            &b,
                            q.hb,
                            q.speculative,
                            *sats.next().unwrap(),
                        ),
                        None => collide::collide(&a, &b, p.speculative),
                    };
                    out.extend(this.contact_of(p, 0, &m));
                }
            }
        });
        self.laps.lap("pair search");
        let bodies = &self.bodies;
        let wake = par::collect(contacts.len(), par::BODIES, |r| {
            let ends = contacts
                .range(r)
                .flat_map(|(_, c)| [(c.a as usize, c.b), (c.b as usize, c.a)]);
            let stirred =
                |&(i, o): &(usize, u32)| bodies[i].asleep() && bodies[o as usize].wakes_sleepers();
            ends.filter(stirred).map(|(i, _)| i).collect()
        });
        (contacts, wake)
    }

    /// `awake` in the order the awake tree holds it, so nearby bodies sit together.
    /// Contacts come out in that order too, so a thread's share of bodies matches its share of contacts.
    fn tree_order(&self, awake: &[u32]) -> Vec<u32> {
        let items = self.awake_tree.items();
        let first = par::fill(self.bodies.len(), par::BODIES, |_| AtomicU32::new(NONE));
        par::split(items.len(), par::BODIES, |r| {
            for at in r {
                first[unleaf(items[at].1).0].fetch_min(at as u32, Ordering::Relaxed);
            }
        });
        let first = |i: usize| first[i].load(Ordering::Relaxed);
        let mut out = par::collect(items.len(), par::BODIES, |r| {
            let firsts = r.filter_map(|at| {
                let i = unleaf(items[at].1).0;
                (first(i) == at as u32).then_some(i as u32)
            });
            firsts.collect()
        });
        // Note: a body with no shapes isn't in the tree.
        let shapeless = par::collect(awake.len(), par::BODIES, |r| {
            awake[r]
                .iter()
                .copied()
                .filter(|&i| first(i as usize) == NONE)
                .collect()
        });
        out.extend(shapeless);
        out
    }

    /// Two tree items in the order their contact uses, if either body can move.
    fn pair(&self, x: u32, y: u32, dt: f32) -> Option<Pair> {
        let ((mut ia, mut sa), (mut ib, mut sb)) = (unleaf(x), unleaf(y));
        let (a, b) = (&self.bodies[ia], &self.bodies[ib]);
        if ia == ib || (a.kind != BodyKind::Dynamic && b.kind != BodyKind::Dynamic) {
            return None;
        }
        // A fixed order, so the same pair has the same key and normal every step.
        if (a.serial, sa) > (b.serial, sb) {
            (ia, sa, ib, sb) = (ib, sb, ia, sa);
        }
        let speculative = SPECULATIVE + self.bodies[ia].reach(dt) + self.bodies[ib].reach(dt);
        Some(Pair {
            finder: x,
            other: y,
            a: ia,
            sa,
            b: ib,
            sb,
            speculative,
        })
    }

    /// Each touching triangle's contact when one of the pair's shapes is a mesh. False when neither is.
    fn mesh_contacts(&self, p: &Pair, out: &mut Vec<Contact>) -> bool {
        let (a, b) = (&self.bodies[p.a], &self.bodies[p.b]);
        let (mesh, body, (other, s), flip) = match (&a.shapes[p.sa].mesh, &b.shapes[p.sb].mesh) {
            (Some(m), _) => (m, a, (b, p.sb), false),
            (_, Some(m)) => (m, b, (a, p.sa), true),
            _ => return false,
        };
        let near = other.shapes[s].aabb(other.position, other.rotation);
        let pose = (body.position, body.rotation);
        mesh.touch(
            pose,
            &other.placed(s),
            near,
            p.speculative,
            |triangle, m| {
                let m = if flip { m.flip() } else { m };
                out.extend(self.contact_of(p, triangle, &m));
            },
        );
        true
    }

    /// The contact of a pair whose shapes were tested into `m`, if they touch.
    /// `part` is the mesh triangle it is with, or 0.
    fn contact_of(&self, p: &Pair, part: u32, m: &Manifold) -> Option<Contact> {
        if m.count == 0 {
            return None;
        }
        let Pair {
            finder: x,
            other: y,
            a: ia,
            sa,
            b: ib,
            sb,
            ..
        } = *p;
        let (a, b) = (&self.bodies[ia], &self.bodies[ib]);
        let key = pair_key(a, sa, b, sb) | (part as u128) << 80;
        let (ca, cb) = (&a.shapes[sa], &b.shapes[sb]);
        let mut c = Contact {
            key,
            finder: x,
            a: ia as u32,
            b: ib as u32,
            normal: m.normal,
            friction: 0.5 * (ca.friction + cb.friction),
            restitution: 0.5 * (ca.restitution + cb.restitution),
            points: [ContactPoint::default(); 4],
            count: m.count,
            rolling: ca.rolling.max(cb.rolling),
            rolling_impulse: Vec3::ZERO,
            rolling_penalty: 0.0,
        };
        let to_local = a.rotation.inverse();
        // Note: the smaller body sets it, or every point of a box on a wide ground matches the first.
        let near = (0.1 * a.extent.min(b.extent)).max(0.01).powi(2);
        let warm = self.warm.get(key, x, y);
        if let Some(w) = warm {
            (c.rolling_impulse, c.rolling_penalty) = w.rolling;
        }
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
                (p.normal_impulse, p.tangent_impulse, p.penalty) =
                    (w.normal[j], w.tangent[j], w.penalty[j]);
            }
        }
        Some(c)
    }

    /// The awake and kinematic bodies, in last step's tree order so each thread meets the bodies it last wrote.
    /// Also turns each kinematic target into the velocity that reaches it, and returns the targets.
    /// Note: reads the last step's list and the bodies woken since without using them up, so it can run again.
    fn awake_list(&mut self, dt: f32) -> (Vec<u32>, Vec<(usize, Vec3, Quat)>) {
        let merged: Vec<u32>;
        let from: &[u32] = if self.order_dirty {
            merged = (0..self.bodies.len() as u32).collect();
            &merged
        } else if !self.joined.is_empty() {
            // Note: a body that slept and woke within one step is in both lists.
            let mut listed = vec![false; self.bodies.len()];
            for &i in &self.order {
                listed[i as usize] = true;
            }
            let joined = self.joined.iter().copied();
            let joined = joined.filter(|&i| !std::mem::replace(&mut listed[i as usize], true));
            merged = self.order.iter().copied().chain(joined).collect();
            &merged
        } else {
            &self.order
        };
        let bs = par::Shared::new(&mut self.bodies);
        let mut awake = par::collect(from.len(), par::BODIES, |r| {
            let pick = |&i: &u32| {
                // SAFETY: `from` lists each body once.
                let b = unsafe { bs.get(i as usize) };
                match b.kind {
                    BodyKind::Dynamic if b.awake => Some(i),
                    BodyKind::Kinematic => {
                        (b.velocity, b.spin) = (Vec3::ZERO, Vec3::ZERO);
                        let Some((p, q)) = b.target else {
                            return Some(i);
                        };
                        b.velocity = (p - b.position) / dt;
                        let turn = q * b.rotation.inverse();
                        let turn = if turn.w < 0.0 { -turn } else { turn };
                        let (axis, angle) = turn.to_axis_angle();
                        b.spin = axis * (angle / dt);
                        Some(i | AIMED)
                    }
                    _ => None,
                }
            };
            from[r].iter().filter_map(pick).collect()
        });
        let aimed = par::collect(awake.len(), par::BODIES, |r| {
            r.filter(|&k| awake[k] & AIMED != 0).collect::<Vec<_>>()
        });
        let targets = aimed.into_iter().map(|k| {
            awake[k] &= !AIMED;
            let i = awake[k] as usize;
            let (p, q) = self.bodies[i].target.unwrap();
            (i, p, q)
        });
        let targets = targets.collect();
        (awake, targets)
    }

    /// Puts bodies to sleep that rested and touch only rested or still bodies, in islands of touching sleepers.
    /// Returns the island each contact went to sleep with.
    fn sleep(&mut self, awake: &[u32], contacts: &Contacts, dt: f32) -> Vec<u32> {
        let bodies = &self.bodies;
        let dynamic = par::fill(awake.len(), par::BODIES, |s| {
            bodies[awake[s] as usize].kind == BodyKind::Dynamic
        });
        let at = |s: usize| if dynamic[s] { s as u32 } else { NONE };
        let slot = par::invert(self.bodies.len(), NONE, awake, at);
        let n = awake.len();
        let bs = par::Shared::new(&mut self.bodies);
        let rested = par::fill(n, par::BODIES, |s| {
            if !dynamic[s] {
                return true;
            }
            // SAFETY: `awake` lists each body once.
            let b = unsafe { bs.get(awake[s] as usize) };
            let speed = b.velocity.length() + b.extent * b.spin.length();
            let (moved, turned) = (
                b.position.distance(b.rest_pose.0),
                b.rotation.angle_between(b.rest_pose.1),
            );
            b.moving = speed > SLEEP_SPEED || moved + b.extent * turned > REST_DRIFT;
            if b.moving {
                (b.rest_pose, b.sleep_time) = ((b.position, b.rotation), 0.0);
            } else {
                b.sleep_time += dt;
            }
            b.sleep_time >= TIME_TO_SLEEP
        });
        let bodies = &self.bodies;
        // Note: a body touching one that hasn't rested stays awake, so a jittering body can't wake it.
        let held = par::fill(n, par::BODIES, |_| AtomicBool::new(false));
        par::split(contacts.len(), par::BODIES, |r| {
            for (_, c) in contacts.range(r) {
                let (sa, sb) = (slot[c.a as usize], slot[c.b as usize]);
                for (s, o, so) in [(sa, c.b, sb), (sb, c.a, sa)] {
                    let stirred = match so {
                        NONE => bodies[o as usize].wakes_sleepers(),
                        so => !rested[so as usize],
                    };
                    if s != NONE && stirred {
                        held[s as usize].store(true, Ordering::Relaxed);
                    }
                }
            }
        });
        let sleepy =
            |s: u32| s != NONE && rested[s as usize] && !held[s as usize].load(Ordering::Relaxed);
        let parent = par::fill(n, par::BODIES, |s| AtomicU32::new(s as u32));
        par::split(contacts.len(), par::BODIES, |r| {
            for (_, c) in contacts.range(r) {
                let (sa, sb) = (slot[c.a as usize], slot[c.b as usize]);
                if sleepy(sa) && sleepy(sb) {
                    union(&parent, sa, sb);
                }
            }
        });
        let root = par::fill(n, par::BODIES, |s| find(&parent, s as u32));
        let sleepers = par::collect(n, par::BODIES, |r| {
            r.filter(|&s| dynamic[s] && sleepy(s as u32))
                .collect::<Vec<_>>()
        });
        let mut island = par::fill(n, par::BODIES, |_| NONE);
        for s in sleepers {
            let (i, r) = (awake[s], root[s] as usize);
            if island[r] == NONE {
                island[r] = self.new_island();
            }
            let b = &mut self.bodies[i as usize];
            (b.awake, b.velocity, b.spin, b.island) = (false, Vec3::ZERO, Vec3::ZERO, island[r]);
            (b.moving, b.resting_in) = (false, SMALL);
            let key = b.key;
            self.islands[island[r] as usize]
                .as_mut()
                .unwrap()
                .keys
                .push(key);
            self.rest.recent.push(i);
            self.rest.grown = true;
        }
        // Note: a contact with a body that stays awake stays with the awake contacts.
        let of = |c: &Contact| {
            let ends = [slot[c.a as usize], slot[c.b as usize]];
            if ends.iter().any(|&s| s != NONE && !sleepy(s)) {
                return None;
            }
            let s = ends.into_iter().find(|&s| s != NONE)?;
            Some(island[root[s as usize] as usize])
        };
        par::collect(contacts.len(), par::BODIES, |r| {
            contacts
                .range(r)
                .map(|(_, c)| of(c).unwrap_or(NONE))
                .collect()
        })
    }
}

impl PhysicsBackend for Native {
    fn insert(&mut self, key: u32, desc: &BodyDesc) {
        let was = self.index_of(key).map(|i| &self.bodies[i]);
        let (velocity, spin) = was.map_or((Vec3::ZERO, Vec3::ZERO), |b| (b.velocity, b.spin));
        self.remove(key);
        assert!(desc.shapes.len() <= 4, "a body has at most 4 shapes");
        let mesh = desc
            .shapes
            .iter()
            .any(|s| matches!(s.shape, Shape::Mesh(_)));
        assert!(
            !mesh || desc.kind != BodyKind::Dynamic,
            "a dynamic body can't have a mesh"
        );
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
            velocity,
            spin,
            inv_mass: recip(mass),
            inv_inertia: Vec3::new(recip(inertia.x), recip(inertia.y), recip(inertia.z)),
            linear_damping: desc.linear_damping,
            angular_damping: desc.angular_damping,
            extent: shapes.iter().map(Collider::extent).fold(0.0, f32::max),
            shapes,
            awake: true,
            sleep_time: 0.0,
            rest_pose: (desc.position, desc.rotation),
            moving: true,
            resting_in: 0,
            island: NONE,
            color: 0,
            target: None,
        };
        self.serial = self.serial.wrapping_add(1);
        self.bouncy += bouncy(&body) as usize;
        let (position, rotation) = (body.position, body.rotation);
        self.poses.write(
            key,
            State {
                position,
                rotation,
                ..State::default()
            },
        );
        (self.prepared, self.keys) = (None, Arc::default());
        let i = self.bodies.len();
        self.bodies.push(body);
        if key as usize >= self.index.len() {
            self.index.resize(key as usize + 1, NONE);
        }
        self.index[key as usize] = i as u32;
        if desc.kind != BodyKind::Fixed {
            self.joined.push(i as u32);
        }
        if desc.kind == BodyKind::Fixed {
            self.rest.full = true;
        }
        if desc.kind != BodyKind::Dynamic {
            self.mark(i);
        }
    }

    fn remove(&mut self, key: u32) {
        let Some(i) = self.index_of(key) else { return };
        self.wake(i);
        self.mark(i);
        self.bouncy -= bouncy(&self.bodies[i]) as usize;
        self.bodies.swap_remove(i);
        if let Some(b) = self.bodies.get(i) {
            self.index[b.key as usize] = i as u32;
        }
        self.index[key as usize] = NONE;
        self.rest.full = true;
        self.order_dirty = true;
        (self.prepared, self.keys) = (None, Arc::default());
    }

    fn set_kinematic_pose(&mut self, key: u32, position: Vec3, rotation: Quat) {
        let Some(i) = self.index_of(key) else { return };
        let b = &mut self.bodies[i];
        if b.kind == BodyKind::Kinematic {
            b.target = Some((position, rotation));
            self.prepared = None;
        }
    }

    /// Note: a push that wakes a body, or speeds it up more than gravity does in a step, outgrows the prepared trees.
    fn push(&mut self, key: u32, pushed: Pushed) {
        let Some(i) = self.index_of(key) else { return };
        if self.bodies[i].kind != BodyKind::Dynamic {
            return;
        }
        if self.bodies[i].asleep() {
            self.wake(i);
            self.prepared = None;
        }
        let b = &mut self.bodies[i];
        let before = b.reach(1.0);
        if let Some((v, s)) = pushed.velocity {
            (b.velocity, b.spin) = (v, s);
        }
        b.velocity += pushed.impulse.0 * b.inv_mass;
        let local = b.rotation.inverse() * pushed.impulse.1;
        b.spin += b.rotation * (b.inv_inertia * local);
        let slack = |dt: f32| crate::GRAVITY.length() * dt;
        let grew = b.reach(1.0) - before;
        if self.prepared.as_ref().is_some_and(|p| grew > slack(p.2)) {
            self.prepared = None;
        }
    }

    fn step(&mut self, dt: f32) {
        let (awake, targets, _) = match self.prepared.take() {
            Some(p) => {
                self.laps.start();
                p
            }
            None => {
                self.prepare(dt);
                self.prepared.take().unwrap()
            }
        };
        // Note: the step uses up what `prepare` only read, so a dropped prepare loses nothing.
        self.joined.clear();
        self.order_dirty = false;
        let (mut contacts, wake) = self.find_contacts(dt);
        self.laps.lap("sleepers hit");
        let (bodies, g) = (&mut self.bodies, crate::GRAVITY);
        // Note: `native`'s own solver bounces inside its solve.
        let bounces = match (&self.solver, self.bouncy) {
            (Solver::Soft(_), _) | (_, 0) => Vec::new(),
            _ => {
                let found = avbd::bounces(bodies, &contacts);
                self.laps.lap("bounces found");
                found
            }
        };
        match &mut self.solver {
            Solver::Soft(s) => {
                solver::solve(s, bodies, &awake, &mut contacts, g, dt);
                self.laps.lap("solve");
            }
            Solver::Avbd(s) => avbd::solve(s, bodies, &awake, &mut contacts, g, dt, &mut self.laps),
            Solver::Islands(s) => {
                islands::solve(s, bodies, &awake, &mut contacts, g, dt, &mut self.laps)
            }
        }
        if !bounces.is_empty() {
            avbd::bounce(bodies, &contacts, &bounces);
            self.laps.lap("bounce");
        }

        for (i, p, q) in targets {
            let b = &mut self.bodies[i];
            (b.position, b.rotation, b.target) = (p, q, None);
        }
        let bodies = &self.bodies;
        let poses = self.poses.writer();
        par::collect_into(&mut self.moved, awake.len(), par::BODIES, |r| {
            let each = awake[r].iter().map(|&i| &bodies[i as usize]);
            let each = each.map(|b| {
                let (position, rotation) = (b.position, b.rotation);
                let (velocity, spin) = (b.velocity, b.spin);
                let state = State {
                    position,
                    rotation,
                    velocity,
                    spin,
                };
                // SAFETY: the awake list holds each body once.
                unsafe { poses.write(b.key, state) };
                b.key
            });
            each.collect()
        });
        self.laps.lap("moved");
        let slept = self.sleep(&awake, &contacts, dt);
        let asleep = par::collect(contacts.len(), par::BODIES, |r| {
            r.filter(|&k| slept[k] != NONE).collect::<Vec<_>>()
        });
        for k in asleep {
            let island = self.islands[slept[k] as usize].as_mut().unwrap();
            let c = contacts.get(k);
            island.warm.push((c.key, Warm::of(c)));
        }
        self.laps.lap("sleep");
        self.contacts = self.warm.rebuild(contacts, 4 * self.bodies.len());
        self.order = awake;
        for i in wake {
            self.wake(i);
        }
        self.laps.lap("warm cache");
    }

    fn prepare(&mut self, dt: f32) {
        Native::prepare(self, dt);
    }

    fn snapshot(&mut self) -> Option<Snapshot> {
        self.laps.start();
        if self.keys.len() != self.bodies.len() {
            let bodies = &self.bodies;
            self.keys = Arc::new(par::fill(bodies.len(), par::BODIES, |i| bodies[i].key));
        }
        let rest = &self.rest.trees;
        let snapshot = Snapshot {
            poses: self.poses.hand_out(&mut self.moved),
            trees: [self.awake_tree.clone(), rest[0].clone(), rest[1].clone()],
            keys: self.keys.clone(),
        };
        self.laps.lap("snapshot");
        Some(snapshot)
    }

    fn moved(&self, out: &mut Vec<(u32, Vec3, Quat)>) {
        par::collect_into(out, self.moved.len(), par::BODIES, |r| {
            let found = self.moved[r]
                .iter()
                .filter_map(|&k| Some((k, self.index_of(k)?)));
            let found = found.filter(|&(_, i)| self.bodies[i].kind == BodyKind::Dynamic);
            let pose = |(k, i): (u32, usize)| (k, self.bodies[i].position, self.bodies[i].rotation);
            found.map(pose).collect()
        });
    }

    fn len(&self) -> usize {
        self.bodies.len()
    }

    fn phases(&mut self) -> Vec<(&'static str, Duration)> {
        std::mem::take(&mut self.laps.times)
    }
}

#[cfg(test)]
pub(crate) mod tests {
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
                rolling_resistance: 0.05,
            }],
        }
    }

    fn cube(h: f32) -> Shape {
        Shape::Cuboid {
            half_extents: Vec3::splat(h),
        }
    }

    /// Note: holds a lock, because the pool takes one outside thread at a time.
    pub(crate) fn lock() -> parking_lot::MutexGuard<'static, ()> {
        static ONE: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        let lock = ONE.lock();
        let _ = global::init(BackendKind::MyPool, 4);
        lock
    }

    const SOLVERS: [&str; 5] = [
        "native",
        "avbd",
        "islands",
        "islands-async",
        "islands-seams",
    ];

    /// `islands-seams` cuts every pile into blocks of 4 bodies, so its seams and block colors get tested.
    fn solver(name: &str) -> Native {
        match name {
            "native" => Native::default(),
            "avbd" => Native::avbd(),
            "islands" => Native::islands(true, 512),
            "islands-async" => Native::islands(false, 512),
            "islands-seams" => Native::islands(true, 4),
            _ => unreachable!("{name} isn't a solver"),
        }
    }

    /// Every solver, each in an empty world.
    fn solvers() -> impl Iterator<Item = (&'static str, Native)> {
        SOLVERS.into_iter().map(|n| (n, solver(n)))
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
    fn a_push_past_gravity_s_slack_prepares_the_step_again_and_a_smaller_one_keeps_it() {
        let _l = lock();
        for (name, mut w) in solvers() {
            w.insert(1, &desc(BodyKind::Dynamic, Vec3::Y * 50.0, cube(0.5)));
            w.insert(
                2,
                &desc(BodyKind::Dynamic, Vec3::new(10.0, 50.0, 0.0), cube(0.5)),
            );
            // Note: one step first, so the next prepare starts from that step's awake list.
            run(&mut w, 1);
            let slack = crate::GRAVITY.length() * crate::STEP;
            let by = |v: f32| Pushed {
                impulse: (Vec3::NEG_Y * v, Vec3::ZERO),
                ..Pushed::default()
            };
            let falling = w.bodies[w.index_of(1).unwrap()].velocity.y;
            w.prepare(crate::STEP);
            w.push(1, by(0.9 * slack));
            assert!(
                w.prepared.is_some(),
                "{name}: a small push dropped the step"
            );
            w.push(1, by(1.5 * slack));
            assert!(w.prepared.is_none(), "{name}: a big push kept the step");
            let v = w.bodies[w.index_of(1).unwrap()].velocity.y - falling;
            assert!((v + 2.4 * slack).abs() < 1e-5, "{name}: velocity {v}");
            let (before, other) = (pose(&w, 1).0, pose(&w, 2).0);
            w.step(crate::STEP);
            assert!(
                pose(&w, 1).0.y < before.y,
                "{name}: the pushed body didn't move"
            );
            assert!(
                pose(&w, 2).0.y < other.y,
                "{name}: the other body stopped falling"
            );
        }
    }

    #[test]
    fn a_dropped_ball_bounces_back_to_restitution_squared_of_its_height() {
        let _lock = lock();
        for (name, mut w) in solvers() {
            ground(&mut w);
            w.bodies[0].shapes[0].restitution = 0.8;
            let mut d = desc(
                BodyKind::Dynamic,
                Vec3::new(0.0, 5.5, 0.0),
                Shape::Ball { radius: 0.5 },
            );
            d.shapes[0].restitution = 0.8;
            w.insert(0, &d);
            let (mut landed, mut top) = (false, 0.0f32);
            for _ in 0..90 {
                w.step(crate::STEP);
                let b = &w.bodies[w.index_of(0).unwrap()];
                landed |= b.velocity.y > 0.0;
                if landed {
                    top = top.max(b.position.y - 0.5);
                }
            }
            // Note: 0.8² of the 5 m drop is 3.2 m, less about v·dt/2 that a step loses on the way up.
            assert!((2.6..3.6).contains(&top), "{name}: rebounded to {top} m");
            run(&mut w, 600);
            let b = &w.bodies[w.index_of(0).unwrap()];
            assert!(b.asleep(), "{name}: still bouncing at {}", b.position);
        }
    }

    #[test]
    fn a_rolling_ball_slows_to_a_stop() {
        let _lock = lock();
        for (name, mut w) in solvers() {
            ground(&mut w);
            let ball = Shape::Ball { radius: 0.5 };
            w.insert(
                0,
                &desc(BodyKind::Dynamic, Vec3::new(-10.0, 0.5, 0.0), ball),
            );
            let i = w.index_of(0).unwrap();
            (w.bodies[i].velocity, w.bodies[i].spin) = (Vec3::X * 3.0, Vec3::NEG_Z * 6.0);
            run(&mut w, 600);
            let b = &w.bodies[w.index_of(0).unwrap()];
            assert!(b.asleep(), "{name}: still rolling at {}", b.velocity);
            // Note: 0.05 rolling resistance slows it at about 0.35 m/s², so it rolls about 13 m.
            let x = b.position.x;
            assert!(x > 0.0 && x < 6.0, "{name}: stopped at x = {x}");
        }
    }

    #[test]
    fn a_sliding_box_stops_where_friction_says() {
        let _lock = lock();
        for (name, mut w) in solvers() {
            ground(&mut w);
            w.insert(
                0,
                &desc(BodyKind::Dynamic, Vec3::new(-15.0, 0.5, 0.0), cube(0.5)),
            );
            let i = w.index_of(0).unwrap();
            w.bodies[i].velocity = Vec3::X * 7.6;
            run(&mut w, 120);
            // Note: friction 0.5 stops it after v² / 2μg.
            let (slid, want) = (pose(&w, 0).0.x + 15.0, 7.6f32.powi(2) / (2.0 * 0.5 * 9.81));
            assert!(
                (slid / want - 0.975).abs() < 0.075,
                "{name}: slid {slid} m, not {want}"
            );
        }
    }

    #[test]
    fn a_stack_of_boxes_stands_and_falls_asleep() {
        let _lock = lock();
        for (name, mut w) in solvers() {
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
                    "{name}: box {k} drifted to {p}"
                );
                // Note: each contact sinks by about SLOP, more under more weight.
                let sag = want - p.y;
                assert!(
                    sag > 0.0 && sag < 0.01 * (k + 1) as f32,
                    "{name}: box {k} at {} not {want}",
                    p.y
                );
            }
            let asleep = w
                .bodies
                .iter()
                .all(|b| b.asleep() || b.kind == BodyKind::Fixed);
            assert!(
                asleep && w.moved.is_empty(),
                "{name}: the stack stays awake"
            );
        }
    }

    #[test]
    fn a_pile_split_across_threads_comes_out_the_same_every_run() {
        let _lock = lock();
        for name in SOLVERS.into_iter().filter(|&n| n != "islands-async") {
            let drop = || {
                let mut w = solver(name);
                ground(&mut w);
                for k in 0..512u32 {
                    let (x, y, z) = (k % 8, k / 64, (k / 8) % 8);
                    let at = Vec3::new(x as f32 * 1.1, 1.0 + y as f32 * 1.1, z as f32 * 1.1);
                    let mut d = desc(BodyKind::Dynamic, at, cube(0.5));
                    d.rotation = Quat::from_rotation_y(k as f32 * 0.37);
                    // Note: bouncy, so the bounce groups run on several threads too.
                    d.shapes[0].restitution = 0.5;
                    w.insert(k, &d);
                }
                run(&mut w, 90);
                (0..512).map(|k| pose(&w, k)).collect::<Vec<_>>()
            };
            assert!(drop() == drop(), "{name}: two runs differ");
        }
    }

    #[test]
    fn avbd_keeps_each_teams_buffers_on_its_node() {
        let _lock = lock();
        let mut w = Native::avbd();
        ground(&mut w);
        for k in 0..512u32 {
            let (x, y, z) = (k % 8, k / 64, (k / 8) % 8);
            let at = Vec3::new(x as f32 * 1.1, 1.0 + y as f32 * 1.1, z as f32 * 1.1);
            w.insert(k, &desc(BodyKind::Dynamic, at, cube(0.5)));
        }
        run(&mut w, 60);
        let Solver::Avbd(scratch) = &w.solver else {
            unreachable!("built as avbd")
        };
        let (checked, wrong) = scratch.misplaced();
        assert_eq!(
            wrong, 0,
            "{wrong} of {checked} pages sit off their team's node"
        );
        let nodes = engine_core::util::numa::NumaTopology::detect().map_or(1, |t| t.num_nodes());
        assert!(nodes < 2 || checked > 0, "no pages were checked");
    }

    #[test]
    fn spheres_and_capsules_rest_on_the_ground() {
        let _lock = lock();
        for (name, mut w) in solvers() {
            ground(&mut w);
            let lying = Shape::Capsule {
                half_height: 0.5,
                radius: 0.25,
            };
            let mut capsule = desc(BodyKind::Dynamic, Vec3::new(3.0, 1.0, 0.0), lying);
            capsule.rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
            w.insert(1, &capsule);
            let ball = Shape::Ball { radius: 0.5 };
            w.insert(2, &desc(BodyKind::Dynamic, Vec3::new(-3.0, 2.0, 0.0), ball));
            run(&mut w, 300);
            let (c, b) = (pose(&w, 1).0, pose(&w, 2).0);
            assert!((c.y - 0.25).abs() < 0.02, "{name}: capsule at {c}");
            assert!((b.y - 0.5).abs() < 0.02, "{name}: ball at {b}");
        }
    }

    /// A flat grid of `n` by `n` squares, 2 m wide, each cut in two triangles.
    fn grid(n: u32) -> Shape {
        let at = |i: u32, j: u32| {
            Vec3::new(i as f32 - n as f32 * 0.5, 0.0, j as f32 - n as f32 * 0.5) * 2.0
        };
        let vertices = (0..=n)
            .flat_map(|i| (0..=n).map(move |j| at(i, j)))
            .collect();
        let corner = |i: u32, j: u32| i * (n + 1) + j;
        let square = |(i, j): (u32, u32)| {
            let (a, b, c, d) = (
                corner(i, j),
                corner(i + 1, j),
                corner(i + 1, j + 1),
                corner(i, j + 1),
            );
            [[a, d, c], [a, c, b]]
        };
        let squares = (0..n).flat_map(|i| (0..n).map(move |j| (i, j)));
        let triangles = squares.flat_map(square).collect();
        Shape::Mesh(std::sync::Arc::new(crate::backend::TriMesh {
            vertices,
            triangles,
        }))
    }

    #[test]
    fn shapes_rest_on_a_mesh_and_roll_down_a_tilted_one() {
        let _lock = lock();
        for (name, mut w) in solvers() {
            w.insert(100, &desc(BodyKind::Fixed, Vec3::ZERO, grid(10)));
            let mut tilted = desc(BodyKind::Fixed, Vec3::new(40.0, 0.0, 0.0), grid(10));
            tilted.rotation = Quat::from_rotation_z(0.2);
            w.insert(101, &tilted);
            let mut b = desc(BodyKind::Dynamic, Vec3::new(1.0, 2.0, 1.0), cube(0.5));
            b.rotation = Quat::from_rotation_x(0.4) * Quat::from_rotation_y(0.3);
            w.insert(1, &b);
            let lying = Shape::Capsule {
                half_height: 0.5,
                radius: 0.25,
            };
            let mut capsule = desc(BodyKind::Dynamic, Vec3::new(-3.0, 1.0, 0.0), lying);
            capsule.rotation = Quat::from_rotation_y(0.5) * Quat::from_rotation_z(1.5);
            w.insert(2, &capsule);
            let ball = Shape::Ball { radius: 0.5 };
            w.insert(
                3,
                &desc(BodyKind::Dynamic, Vec3::new(0.0, 2.0, -3.0), ball.clone()),
            );
            w.insert(4, &desc(BodyKind::Dynamic, Vec3::new(40.0, 0.6, 0.0), ball));
            run(&mut w, 60);
            let rolled = pose(&w, 4).0;
            let above = (Quat::from_rotation_z(-0.2) * (rolled - Vec3::new(40.0, 0.0, 0.0))).y;
            assert!(
                rolled.x < 38.0 && (above - 0.5).abs() < 0.02,
                "{name}: ball on the slope at {rolled}"
            );
            run(&mut w, 240);
            for (k, want) in [(1, 0.5), (2, 0.25), (3, 0.5)] {
                let p = pose(&w, k).0;
                assert!((p.y - want).abs() < 0.02, "{name}: body {k} at {p}");
                assert!(
                    w.bodies[w.index_of(k).unwrap()].asleep(),
                    "{name}: body {k} stays awake"
                );
            }
        }
    }

    #[test]
    fn shapes_slide_and_roll_over_a_mesh_without_catching_on_its_seams() {
        let _lock = lock();
        for (name, mut w) in solvers() {
            w.insert(100, &desc(BodyKind::Fixed, Vec3::ZERO, grid(16)));
            let lying = Shape::Capsule {
                half_height: 0.5,
                radius: 0.25,
            };
            let turn = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
            let ball = Shape::Ball { radius: 0.5 };
            let start = [
                (cube(0.5), Quat::from_rotation_y(0.3), -10.0, 0.5),
                (lying, turn, -4.0, 0.25),
                (ball, Quat::IDENTITY, 2.0, 0.5),
            ];
            // Note: diagonal, so they cross the grid's edges and its squares' diagonals.
            let v = Vec3::new(7.0, 0.0, 3.0);
            for (k, (shape, rotation, z, h)) in start.iter().cloned().enumerate() {
                let mut d = desc(BodyKind::Dynamic, Vec3::new(-12.0, h, z), shape);
                d.rotation = rotation;
                w.insert(k as u32, &d);
                let i = w.index_of(k as u32).unwrap();
                let b = &mut w.bodies[i];
                b.velocity = if k == 2 { v * 0.45 } else { v };
                b.spin = Vec3::Y.cross(b.velocity) / h * f32::from(k == 2);
            }
            let mut hop = [0.0f32; 3];
            for _ in 0..240 {
                run(&mut w, 1);
                for (k, (.., h)) in start.iter().enumerate() {
                    hop[k] = hop[k].max((pose(&w, k as u32).0.y - h).abs());
                }
            }
            assert!(hop.iter().all(|&y| y < 0.02), "{name}: hopped {hop:?}");
            // Note: friction alone stops a slide no sooner than v² / 2μg.
            let least = 0.9 * v.length_squared() / (2.0 * 0.5 * 9.81);
            for k in 0..2 {
                let (moved, z) = (pose(&w, k).0, start[k as usize].2);
                let slid = (moved - Vec3::new(-12.0, moved.y, z)).length();
                assert!(slid > least, "{name}: body {k} caught after {slid} m");
            }
        }
    }

    #[test]
    fn removing_the_ground_wakes_what_slept_on_it() {
        let _lock = lock();
        for (name, mut w) in solvers() {
            ground(&mut w);
            let at = Vec3::new(0.0, 0.5, 0.0);
            w.insert(1, &desc(BodyKind::Dynamic, at, cube(0.5)));
            run(&mut w, 120);
            assert!(
                !w.bodies[w.index_of(1).unwrap()].awake,
                "{name}: the box stays awake"
            );
            w.remove(100);
            run(&mut w, 30);
            let p = pose(&w, 1).0;
            assert!(
                p.y < 0.0,
                "{name}: the box at {p} doesn't fall once its ground is gone"
            );
        }
    }

    #[test]
    fn a_box_landing_on_a_sleeper_wakes_it() {
        let _lock = lock();
        for (name, mut w) in solvers() {
            ground(&mut w);
            let at = Vec3::new(0.0, 0.5, 0.0);
            w.insert(1, &desc(BodyKind::Dynamic, at, cube(0.5)));
            run(&mut w, 120);
            let asleep = |w: &Native| w.bodies[w.index_of(1).unwrap()].asleep();
            assert!(asleep(&w), "{name}: the box stays awake");
            let above = Vec3::new(0.0, 3.0, 0.0);
            w.insert(2, &desc(BodyKind::Dynamic, above, cube(0.5)));
            let woke = (0..60).any(|_| {
                w.step(crate::STEP);
                !asleep(&w)
            });
            assert!(woke, "{name}: the box slept through a landing");
        }
    }

    #[test]
    fn a_kinematic_paddle_pushes_a_box() {
        let _lock = lock();
        for (name, mut w) in solvers() {
            ground(&mut w);
            let at = Vec3::new(0.0, 0.5, 0.0);
            w.insert(1, &desc(BodyKind::Dynamic, at, cube(0.5)));
            let paddle = Vec3::new(-2.0, 0.5, 0.0);
            w.insert(2, &desc(BodyKind::Kinematic, paddle, cube(0.5)));
            for i in 0..120 {
                let x = -2.0 + i as f32 * 0.02;
                w.set_kinematic_pose(2, Vec3::new(x, 0.5, 0.0), Quat::IDENTITY);
                w.step(crate::STEP);
            }
            let p = pose(&w, 1).0;
            assert!(p.x > 0.3, "{name}: pushed to {p}");
        }
    }

    #[test]
    fn a_falling_box_lands_without_bouncing_through() {
        let _lock = lock();
        for (name, mut w) in solvers() {
            ground(&mut w);
            let mut d = desc(BodyKind::Dynamic, Vec3::new(0.0, 4.0, 0.0), cube(0.5));
            d.rotation = Quat::from_rotation_x(0.4) * Quat::from_rotation_z(0.3);
            w.insert(1, &d);
            run(&mut w, 240);
            let (p, q) = pose(&w, 1);
            assert!((p.y - 0.5).abs() < 0.02, "{name}: box at {p}");
            let up = (q * Vec3::Y).abs().max_element();
            assert!(up > 0.999, "{name}: box rests tilted, {q}");
        }
    }
}
