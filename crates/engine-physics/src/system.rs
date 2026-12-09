//! The per-world [`System`] that steps a backend in a background task and writes poses back.
//! See docs/notes/physics.md#time.

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use engine_core::asset::{self, MeshSlot};
use engine_core::transform::{TransformHierarchy, WorldId};
use engine_core::util::parallel::global;
use engine_core::{Entity, MeshId, System, World};
use glam::{Quat, Vec3};

use crate::backend::{self, BodyDesc, BodyKind, PhysicsBackend, Pushed, ShapeDesc};
use crate::components::{
    BoxCollider, CapsuleCollider, Collider, MeshCollider, RigidBody, SphereCollider, Triangles,
};
use crate::par;
use crate::push;
use crate::query::{self, Bodies, Snapshot};

/// The step when neither the project's `physics_step` nor [`set_step_size`] sets one.
pub const STEP: f32 = 1.0 / 30.0;
/// A key's generation before any body was built for it.
const NONE: u32 = u32::MAX;
/// The bits of the step every world takes, 0 until it is first read or set.
static STEP_SIZE: AtomicU32 = AtomicU32::new(0);

/// The step every world takes, in seconds.
pub fn step_size() -> f32 {
    if STEP_SIZE.load(Ordering::Relaxed) == 0 {
        let s = engine_core::project::settings().physics_step;
        let bits = s.filter(|s| *s > 0.0).unwrap_or_else(|| {
            if let Some(bad) = s {
                eprintln!(
                    "{}: physics_step {bad} isn't a positive number of seconds, so it is {STEP}",
                    engine_core::project::PROJECT
                );
            }
            STEP
        });
        // Note: a step set in code before the first read wins.
        let _ = STEP_SIZE.compare_exchange(0, bits.to_bits(), Ordering::Relaxed, Ordering::Relaxed);
    }
    f32::from_bits(STEP_SIZE.load(Ordering::Relaxed))
}

/// Sets the step every world takes from its next job on, over the project's `physics_step`.
pub fn set_step_size(seconds: f32) {
    assert!(
        seconds > 0.0,
        "a physics step must be a positive number of seconds, got {seconds}"
    );
    STEP_SIZE.store(seconds.to_bits(), Ordering::Relaxed);
}
const TRACE_EVERY: Duration = Duration::from_secs(2);

/// When each step of the last second was written back, and how long a step it was.
static STEPS: parking_lot::Mutex<VecDeque<(Instant, f32)>> =
    parking_lot::Mutex::new(VecDeque::new());

/// The steps written back over the last second of real time, and the time they simulated.
/// Note: counts every world's steps, so it reads for one world only when one world has physics.
fn last_second() -> (usize, f32) {
    let mut steps = STEPS.lock();
    let now = Instant::now();
    while steps
        .front()
        .is_some_and(|&(t, _)| now - t > Duration::from_secs(1))
    {
        steps.pop_front();
    }
    (steps.len(), steps.iter().map(|s| s.1).sum())
}

pub fn steps_per_second() -> f32 {
    last_second().0 as f32
}

/// Simulated seconds per real second over the last second, so 1 is real time.
pub fn speed() -> f32 {
    last_second().1
}

pub struct Physics {
    name: &'static str,
    world: WorldId,
    /// Locked by the running job for as long as it steps.
    job: Arc<Mutex<Job>>,
    running: Arc<AtomicBool>,
    /// Body changes since the running job started, applied by the next one before it steps.
    changes: Vec<Change>,
    /// Keys removed since the running job started, whose poses in its results belong to no body now.
    gone: BTreeSet<u32>,
    /// Keys the running job removes after its step, so its results still hold their poses.
    going: BTreeSet<u32>,
    /// Fixed and kinematic bodies by key, as last described.
    placed: Vec<Placed>,
    /// By key, the slot generation its body was built for, so a new entity in a reused slot starts at rest.
    born: Vec<u32>,
    /// Bodies built without their `MeshCollider`'s mesh, which is still loading.
    loading: Vec<(u32, MeshId)>,
    /// Keys to rebuild at the boundary, where a queued `sync` takes them.
    dirty: Vec<u32>,
    pending: f32,
    /// The newest finished poses, and where each body was before them.
    to: Vec<(u32, Vec3, Quat)>,
    from: Vec<(Vec3, Quat)>,
    /// By key, the body's pose in the newest results it was in.
    last: Vec<Last>,
    /// Counts the results written, so a key's `Last::epoch` says whether the newest held it.
    epoch: u32,
    /// Time since the newest results came, and the time they blend over.
    since: f32,
    span: f32,
    /// Off with `ENGINE_PHYSICS_INTERPOLATE=0`, so frames write each finished step once as it comes.
    interpolate: bool,
    trace: Option<Trace>,
}

/// A fixed or kinematic body's global transform when it was built, so a move or rescale rebuilds it.
struct Placed {
    key: u32,
    kinematic: bool,
    pose: (Vec3, Quat),
    scale: Vec3,
}

#[derive(Clone, Copy, Default)]
struct Last {
    pose: (Vec3, Quat),
    /// 0 for a key whose body changed since, so it starts from its next pose instead of blending in.
    epoch: u32,
}

struct Job {
    backend: Box<dyn PhysicsBackend>,
    /// Each body's shapes for queries.
    bodies: Bodies,
    /// What the job made for queries, not yet handed to them.
    snapshot: Option<Option<Snapshot>>,
    poses: Vec<(u32, Vec3, Quat)>,
    /// Whether `poses` holds a step not written back yet.
    fresh: bool,
    steps: u32,
    dt: f32,
    took: Duration,
    phases: Vec<(&'static str, Duration)>,
}

enum Change {
    Insert(u32, BodyDesc),
    Remove(u32),
    Kinematic(u32, Vec3, Quat),
}

/// Clears `running` even when the job panics, so the next frame finds the poisoned lock and panics too.
struct Finished(Arc<AtomicBool>);

impl Drop for Finished {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[derive(Default)]
struct Trace {
    since: Option<Instant>,
    steps: u32,
    frames: u32,
    step: Duration,
    write: Duration,
    phases: Vec<(&'static str, Duration)>,
}

/// Adds each of `from`'s phase times to the same phase in `into`.
fn add_phases(into: &mut Vec<(&'static str, Duration)>, from: Vec<(&'static str, Duration)>) {
    for (name, took) in from {
        match into.iter_mut().find(|p| p.0 == name) {
            Some(p) => p.1 += took,
            None => into.push((name, took)),
        }
    }
}

impl Physics {
    pub fn new(backend: backend::Backend, world: WorldId) -> Self {
        let trace = std::env::var_os("ENGINE_PHYSICS_TRACE").map(|_| Trace::default());
        let interpolate =
            std::env::var("ENGINE_PHYSICS_INTERPOLATE").map_or(true, |v| match v.as_str() {
                "1" => true,
                "0" => false,
                _ => panic!("ENGINE_PHYSICS_INTERPOLATE must be 0 or 1, got {v:?}"),
            });
        let job = Job {
            backend: (backend.make)(),
            bodies: Bodies::default(),
            snapshot: None,
            poses: Vec::new(),
            fresh: false,
            steps: 0,
            dt: STEP,
            took: Duration::ZERO,
            phases: Vec::new(),
        };
        Self {
            name: backend.name,
            world,
            job: Arc::new(Mutex::new(job)),
            running: Arc::new(AtomicBool::new(false)),
            changes: Vec::new(),
            gone: BTreeSet::new(),
            going: BTreeSet::new(),
            placed: Vec::new(),
            born: Vec::new(),
            loading: Vec::new(),
            dirty: Vec::new(),
            pending: 0.0,
            to: Vec::new(),
            from: Vec::new(),
            last: Vec::new(),
            epoch: 0,
            since: 0.0,
            span: 0.0,
            interpolate,
            trace,
        }
    }

    fn forget(&mut self, key: u32) {
        if let Some(l) = self.last.get_mut(key as usize) {
            l.epoch = 0;
        }
    }

    /// Takes the finished job's poses as the newest, and finishes the bodies they no longer hold.
    fn take(&mut self, h: &TransformHierarchy, job: &mut Job) {
        std::mem::swap(&mut job.poses, &mut self.to);
        let (gone, going) = (&self.gone, &self.going);
        self.to
            .retain(|(k, _, _)| !gone.contains(k) && !going.contains(k));
        let (was, epoch) = (self.epoch, self.epoch + 1);
        let keys = self.to.iter().map(|&(k, _, _)| k as usize + 1);
        let len = keys.max().unwrap_or(0).max(self.last.len());
        self.last.resize(len, Last::default());
        let last = par::Shared::new(&mut self.last);
        let to = &self.to;
        par::fill_into(&mut self.from, to.len(), par::BODIES, |i| {
            let (k, p, q) = to[i];
            // SAFETY: a key is in the results once.
            let l = unsafe { last.get(k as usize) };
            let from = if l.epoch == 0 { (p, q) } else { l.pose };
            *l = Last {
                pose: (p, q),
                epoch,
            };
            from
        });
        // Note: a body the old results moved and the new ones don't went to sleep, so it ends where it was headed.
        let last = &self.last;
        let old = &job.poses;
        write_back(h, old.len(), |i| {
            let (k, p, q) = old[i];
            (last[k as usize].epoch == was).then_some((k, p, q))
        });
        (self.epoch, self.since) = (epoch, 0.0);
        self.span = (job.dt * job.steps as f32).max(job.took.as_secs_f32());
    }

    /// Writes each body's pose blended between its last two, by the time since the newest came.
    fn blend(&mut self, h: &TransformHierarchy, dt: f32) {
        // Note: the last frame already wrote the newest poses whole.
        let written = match self.interpolate {
            true => self.since - dt >= self.span,
            false => self.since > 0.0,
        };
        if written {
            return;
        }
        let a = match self.interpolate {
            true => (self.since / self.span).min(1.0),
            false => 1.0,
        };
        let (to, from, last, epoch) = (&self.to, &self.from, &self.last, self.epoch);
        write_back(h, to.len(), |i| {
            let (k, p, q) = to[i];
            let (fp, fq) = from[i];
            // Note: a body changed since has a new pose coming, so nothing is written for it.
            (last[k as usize].epoch == epoch).then(|| (k, fp.lerp(p, a), fq.lerp(q, a)))
        });
    }

    pub fn backend_name(&self) -> &'static str {
        self.name
    }

    /// Runs `steps` steps of `dt` in the background, after this frame's body changes.
    fn spawn(&mut self, steps: u32, dt: f32, pushes: Vec<(u32, Pushed)>) {
        let changes = std::mem::take(&mut self.changes);
        let (job, running) = (self.job.clone(), self.running.clone());
        self.going = std::mem::take(&mut self.gone);
        self.running.store(true, Ordering::Release);
        global::spawn_background(move || {
            let _finished = Finished(running);
            let mut job = job.lock().unwrap();
            let job = &mut *job;
            par::on_physics(|| {
                let start = Instant::now();
                let mut inserted: Vec<u32> = changes
                    .iter()
                    .filter_map(|c| match c {
                        Change::Insert(k, _) => Some(*k),
                        _ => None,
                    })
                    .collect();
                inserted.sort_unstable();
                let new = |k: &u32| inserted.binary_search(k).is_ok();
                // Note: a body this job inserts gets its pushes after its insert, and the body it replaces gets none.
                let (later, now): (Vec<_>, Vec<_>) = pushes.into_iter().partition(|p| new(&p.0));
                for (key, p) in now {
                    job.backend.push(key, p);
                }
                for _ in 0..steps {
                    job.backend.step(dt);
                }
                if steps > 0 {
                    job.backend.moved(&mut job.poses);
                    job.fresh = true;
                }
                // Note: changes come after the step, because the step used trees prepared before them.
                for change in changes {
                    match change {
                        Change::Insert(key, body) => {
                            job.backend.insert(key, &body);
                            job.bodies.insert(key, &body);
                        }
                        Change::Remove(key) => {
                            job.backend.remove(key);
                            job.bodies.remove(key);
                        }
                        Change::Kinematic(key, p, q) => job.backend.set_kinematic_pose(key, p, q),
                    }
                }
                for (key, p) in later {
                    job.backend.push(key, p);
                }
                job.backend.prepare(step_size());
                job.snapshot = Some(job.backend.snapshot());
                add_phases(&mut job.phases, job.backend.phases());
                (job.steps, job.dt, job.took) = (steps, dt, start.elapsed());
            });
        });
    }

    #[cfg(test)]
    fn wait(&self) {
        while self.running.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    }
}

/// Moves `entity` and its body to a global pose at the next boundary, keeping its velocity.
/// Note: the body is rebuilt there, so a teleport costs about what a spawn does.
pub fn set_pose(world: &World, entity: Entity, position: Vec3, rotation: Quat) {
    let Some(g) = world.hierarchy().generation(entity.id) else {
        return;
    };
    world.mutate(move |w| {
        if w.hierarchy().generation(entity.id) == Some(g) {
            write_global(w.hierarchy(), entity.id, position, rotation, &mut None);
            resync(w, &[entity.id]);
        }
    });
}

/// Queues the bodies of `ids` to be rebuilt from their components, once at this boundary's next pass.
pub(crate) fn resync(world: &mut World, ids: &[u32]) {
    let Some(b) = backend::selected().filter(|_| world.simulating()) else {
        return;
    };
    if world.system_mut::<Physics>().is_none() {
        world.add_system(Physics::new(b, world.id()));
    }
    let physics = world.system_mut::<Physics>().unwrap();
    let idle = physics.dirty.is_empty();
    physics.dirty.extend_from_slice(ids);
    if idle {
        world.mutate(sync);
    }
}

/// Rebuilds each queued body from its current components, or removes it if it has none.
fn sync(world: &mut World) {
    let Some(physics) = world.system_mut::<Physics>() else {
        return;
    };
    let mut ids = std::mem::take(&mut physics.dirty);
    ids.sort_unstable();
    ids.dedup();
    let w = &*world;
    let found = global::parallel_map(ids.len(), 64, |k| describe(w, Entity::new(ids[k])));
    let h = world.hierarchy();
    let generation: Vec<u32> = ids
        .iter()
        .map(|&e| h.generation(e).unwrap_or(NONE))
        .collect();
    let scale = |e: u32| {
        h.get_transform(e)
            .map_or(Vec3::ONE, |t| t.lock().get_global_scale())
    };
    let placed: Vec<Placed> = (ids.iter().zip(&found))
        .filter_map(|(&key, (body, _))| {
            let b = body.as_ref().filter(|b| b.kind != BodyKind::Dynamic)?;
            let kinematic = b.kind == BodyKind::Kinematic;
            let (pose, scale) = ((b.position, b.rotation), scale(key));
            Some(Placed {
                key,
                kinematic,
                pose,
                scale,
            })
        })
        .collect();
    let id = world.id();
    let physics = world.system_mut::<Physics>().unwrap();
    physics.loading.retain(|l| ids.binary_search(&l.0).is_err());
    physics
        .placed
        .retain(|p| ids.binary_search(&p.key).is_err());
    physics.placed.extend(placed);
    physics.placed.sort_unstable_by_key(|p| p.key);
    if let Some(&last) = ids.last() {
        physics
            .born
            .resize(physics.born.len().max(last as usize + 1), NONE);
    }
    for ((&e, found), g) in ids.iter().zip(found).zip(generation) {
        let (body, loading) = found;
        physics.loading.extend(loading.map(|m| (e, m)));
        // Note: a backend keeps a rebuilt body's motion, so another entity's body goes first.
        let born = std::mem::replace(&mut physics.born[e as usize], g);
        if born != g || body.is_none() {
            physics.changes.push(Change::Remove(e));
        }
        // Note: poses the old body is still getting would undo a teleport.
        physics.gone.insert(e);
        if let Some(body) = body {
            physics.changes.push(Change::Insert(e, body));
        }
        physics.forget(e);
    }
    query::forget(id, &ids);
}

/// Also returns the mesh of a `MeshCollider` still loading, which the body is built without.
fn describe(world: &World, e: Entity) -> (Option<BodyDesc>, Option<MeshId>) {
    let Some(t) = world.hierarchy().get_transform(e.id) else {
        return (None, None);
    };
    let g = t.lock();
    let scale = g.get_global_scale();
    let mut shapes = Vec::new();
    shape::<BoxCollider>(world, e, scale, &mut shapes);
    shape::<SphereCollider>(world, e, scale, &mut shapes);
    shape::<CapsuleCollider>(world, e, scale, &mut shapes);
    let rb = world
        .get_component::<RigidBody>(e)
        .map(|r| r.lock().clone());
    let rb_kind = |r: &RigidBody| match r.kinematic {
        true => BodyKind::Kinematic,
        false => BodyKind::Dynamic,
    };
    let kind = rb.as_ref().map_or(BodyKind::Fixed, rb_kind);
    let mut loading = None;
    if let Some(c) = world.get_component::<MeshCollider>(e) {
        let c = c.lock();
        match kind {
            BodyKind::Dynamic => {
                eprintln!("MeshCollider: a dynamic body can't have one, so it is left out")
            }
            _ => match c.triangles(scale) {
                Triangles::Ready(s) => shapes.push(s),
                Triangles::Loading => loading = Some(c.mesh),
                Triangles::Missing => {}
            },
        }
    }
    if rb.is_none() && shapes.is_empty() && loading.is_none() {
        return (None, None);
    }
    let body = BodyDesc {
        kind,
        position: g.get_global_position(),
        rotation: g.get_global_rotation(),
        linear_damping: rb.as_ref().map_or(0.0, |r| r.linear_damping),
        angular_damping: rb.as_ref().map_or(0.0, |r| r.angular_damping),
        shapes,
    };
    (Some(body), loading)
}

fn shape<C: Collider>(world: &World, e: Entity, scale: Vec3, out: &mut Vec<ShapeDesc>) {
    if let Some(c) = world.get_component::<C>(e) {
        out.push(c.lock().shape(scale));
    }
}

/// A parent's global pose, read once and reused while the next bodies share that parent.
struct ParentPose {
    idx: u32,
    inv: Quat,
    position: Vec3,
    scale: Vec3,
}

/// Note: a body with a parent gets its pose written back relative to that parent.
fn write_global(
    h: &TransformHierarchy,
    key: u32,
    position: Vec3,
    rotation: Quat,
    parent: &mut Option<ParentPose>,
) {
    let Some(t) = h.get_transform(key) else {
        return;
    };
    let g = t.lock();
    let (position, rotation) = match g.get_parent() {
        Some(p) => {
            if parent.as_ref().is_none_or(|c| c.idx != p) {
                let Some(pt) = h.get_transform(p) else { return };
                let pg = pt.lock();
                *parent = Some(ParentPose {
                    idx: p,
                    inv: pg.get_global_rotation().inverse(),
                    position: pg.get_global_position(),
                    scale: pg.get_global_scale(),
                });
            }
            let c = parent.as_ref().unwrap();
            let local = c.inv * (position - c.position) / c.scale;
            (local, c.inv * rotation)
        }
        None => (position, rotation),
    };
    g.set_position(position);
    g.set_rotation(rotation);
}

fn write_back(
    h: &TransformHierarchy,
    n: usize,
    pose: impl Fn(usize) -> Option<(u32, Vec3, Quat)> + Sync,
) {
    par::split(n, WRITES, |r| {
        // Every body of one parent would otherwise queue on that parent's lock.
        let mut parent = None;
        for (k, p, q) in r.filter_map(&pose) {
            write_global(h, k, p, q, &mut parent);
        }
    });
}

const WRITES: par::Work = par::Work {
    grain: 256,
    per_thread: 2048,
};

impl Drop for Physics {
    fn drop(&mut self) {
        query::clear(self.world);
        push::take(self.world, 0.0, |_, _| false);
    }
}

impl System for Physics {
    /// Blends between the two newest finished steps, and starts the next job once the last one is done.
    fn step(&mut self, world: &World, dt: f32) {
        if !self.loading.is_empty() {
            let reg = asset::global().lock();
            let done = |l: &mut (u32, MeshId)| reg.redirect_of(l.1) != MeshSlot::PLACEHOLDER;
            let loaded: Vec<_> = self.loading.extract_if(.., done).collect();
            drop(reg);
            if self.dirty.is_empty() && !loaded.is_empty() {
                world.mutate(sync);
            }
            self.dirty.extend(loaded.into_iter().map(|(e, _)| e));
        }
        // Note: a job takes one step, so time owed past two is dropped rather than caught up.
        // Capping at one step dropped each frame's remainder, so 40 fps frames stepped 20 times a second.
        let step = step_size();
        self.pending = (self.pending + dt).min(2.0 * step);
        self.since += dt;
        let h = world.hierarchy();
        let start = Instant::now();
        let idle = !self.running.load(Ordering::Acquire);
        let job = self.job.clone();
        let mut job = idle.then(|| job.lock().unwrap());
        if let Some(j) = job.as_deref_mut()
            && let Some(snapshot) = j.snapshot.take()
        {
            let stale = self.changes.iter().filter_map(|c| match c {
                Change::Insert(k, _) | Change::Remove(k) => Some(*k),
                Change::Kinematic(..) => None,
            });
            j.bodies.publish(self.world, snapshot, self.name, stale);
        }
        let fresh = job.as_deref_mut().filter(|j| j.fresh);
        let taken = fresh.map(|j| {
            j.fresh = false;
            self.take(h, j);
            let phases = std::mem::take(&mut j.phases);
            (j.backend.len(), j.steps, j.dt, j.took, phases)
        });
        drop(job);
        if let Some(&(_, steps, dt, ..)) = taken.as_ref() {
            STEPS
                .lock()
                .extend(std::iter::repeat_n((start, dt), steps as usize));
        }
        self.blend(h, dt);
        if let (Some(trace), Some((bodies, steps, _, took, phases))) = (&mut self.trace, taken) {
            add_phases(&mut trace.phases, phases);
            trace.record(self.name, bodies, steps, took, start.elapsed());
        }
        let steps = (self.pending >= step) as u32;
        if !idle || (steps == 0 && self.changes.is_empty()) {
            return;
        }
        self.pending -= steps as f32 * step;
        if steps > 0 {
            world.physics_update(step);
        }
        let placed = &self.placed;
        let now = global::parallel_map(placed.len(), 1024, |i| {
            let t = h.get_transform(placed[i].key)?;
            let g = t.lock();
            Some((
                (g.get_global_position(), g.get_global_rotation()),
                g.get_global_scale(),
            ))
        });
        for (p, now) in placed.iter().zip(now) {
            let Some((pose, scale)) = now else { continue };
            if scale != p.scale || (!p.kinematic && pose != p.pose) {
                if self.dirty.is_empty() {
                    world.mutate(sync);
                }
                self.dirty.push(p.key);
            } else if p.kinematic {
                self.changes.push(Change::Kinematic(p.key, pose.0, pose.1));
            }
        }
        let pushes = match steps {
            0 => Vec::new(),
            _ => push::take(self.world, step, |k, g| {
                h.generation(k) == Some(g) && h.is_active(k)
            }),
        };
        self.spawn(steps, step, pushes);
    }
}

impl Trace {
    fn record(&mut self, name: &str, bodies: usize, steps: u32, took: Duration, write: Duration) {
        self.steps += steps;
        self.frames += 1;
        self.step += took;
        self.write += write;
        let since = *self.since.get_or_insert_with(Instant::now);
        if since.elapsed() < TRACE_EVERY {
            return;
        }
        let per = |d: Duration, n: u32| d.as_secs_f64() * 1e3 / n as f64;
        let (step, write) = (per(self.step, self.steps), per(self.write, self.frames));
        let steps = self.steps as f64 / self.frames as f64;
        println!(
            "physics[{name}] {bodies} bodies: step {step:.3} ms x {steps:.2}/frame, write-back {write:.3} ms/frame"
        );
        if !self.phases.is_empty() {
            let each = self.phases.iter();
            let each = each.map(|&(p, d)| format!("{p} {:.2}", per(d, self.steps)));
            println!("  per step, ms: {}", each.collect::<Vec<_>>().join(" | "));
        }
        *self = Trace::default();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use engine_core::transform::_Transform;
    use engine_core::util::parallel::{BackendKind, global};
    use engine_core::{Component, Export, WorldHandle, worlds};

    use super::*;

    fn frame(w: &WorldHandle) {
        frame_of(w, STEP);
    }

    /// Waits for the frame's physics job, so each frame steps the same as one without a background.
    fn frame_of(w: &WorldHandle, dt: f32) {
        unsafe { worlds::apply_pending(std::slice::from_ref(w)) };
        worlds::sweep_all(std::slice::from_ref(w), dt);
        if let Some(p) = unsafe { w.get_mut() }.system_mut::<Physics>() {
            p.wait();
        }
    }

    #[test]
    fn a_box_comes_to_rest_on_a_fixed_ground_and_leaves_with_its_entity() {
        let _ = global::init(BackendKind::MyPool, 4);
        let w = engine_core::new_world();
        let ground = _Transform {
            position: Vec3::new(0.0, -1.0, 0.0),
            scale: Vec3::new(10.0, 1.0, 10.0),
            .._Transform::default()
        };
        w.spawn(ground, |mut e| {
            e.add_component(BoxCollider::default());
        });
        let id = Arc::new(AtomicU32::new(0));
        let seen = id.clone();
        let falling = _Transform {
            position: Vec3::new(0.0, 4.0, 0.0),
            .._Transform::default()
        };
        w.spawn(falling, move |mut e| {
            seen.store(e.id().id, Ordering::Relaxed);
            e.add_component(RigidBody::default())
                .add_component(BoxCollider::default());
        });
        for _ in 0..240 {
            frame(&w);
        }
        let e = Entity::new(id.load(Ordering::Relaxed));
        let y = w.entity(e).transform().lock().get_position().y;
        assert!((y - 1.0).abs() < 0.05, "resting at {y}");
        let down = |w: &WorldHandle, from: f32| {
            let hit = query::raycast(unsafe { w.get_mut() }, Vec3::Y * from, -Vec3::Y, 100.0);
            hit.map(|h| (h.entity, h.point.y))
        };
        let (hit, top) = down(&w, 10.0).expect("the box is hit");
        assert!(hit == e && (top - 2.0).abs() < 0.05, "hit {hit:?} at {top}");
        let (hit, top) = down(&w, 1.0).expect("the ground is hit from inside the box");
        assert!(hit != e && top.abs() < 1e-4, "hit {hit:?} at {top}");

        w.destroy(e);
        unsafe { worlds::apply_pending(std::slice::from_ref(&w)) };
        assert_ne!(
            down(&w, 10.0).map(|h| h.0),
            Some(e),
            "a destroyed box is hit"
        );
        frame(&w);
        let physics = unsafe { w.get_mut() }.system_mut::<Physics>().unwrap();
        assert_eq!(physics.job.lock().unwrap().backend.len(), 1);
    }

    /// A ground slab under the origin with its top at 0, and a ball of radius 1 at `y`. Returns both.
    fn ball_over_ground(w: &WorldHandle, y: f32) -> (Entity, Entity) {
        let ids = Arc::new([AtomicU32::new(0), AtomicU32::new(0)]);
        let ground = _Transform {
            position: Vec3::new(0.0, -1.0, 0.0),
            scale: Vec3::new(10.0, 1.0, 10.0),
            .._Transform::default()
        };
        let seen = ids.clone();
        w.spawn(ground, move |mut e| {
            seen[0].store(e.id().id, Ordering::Relaxed);
            e.add_component(BoxCollider::default());
        });
        let seen = ids.clone();
        w.spawn(
            _Transform {
                position: Vec3::Y * y,
                .._Transform::default()
            },
            move |mut e| {
                seen[1].store(e.id().id, Ordering::Relaxed);
                e.add_component(RigidBody::default())
                    .add_component(SphereCollider::default());
            },
        );
        frame(w);
        let id = |i: usize| Entity::new(ids[i].load(Ordering::Relaxed));
        (id(0), id(1))
    }

    #[test]
    fn an_edit_and_a_moved_fixed_body_rebuild_their_bodies() {
        let _ = global::init(BackendKind::MyPool, 4);
        let w = engine_core::new_world();
        let (ground, ball) = ball_over_ground(&w, 3.0);
        let y = |w: &WorldHandle| w.entity(ball).transform().lock().get_position().y;
        (0..120).for_each(|_| frame(&w));
        assert!((y(&w) - 1.0).abs() < 0.05, "resting at {}", y(&w));

        let radius = engine_core::Value::F32(2.0);
        assert!(w.set_property(ball, "SphereCollider", "radius", &radius));
        (0..120).for_each(|_| frame(&w));
        assert!(
            (y(&w) - 2.0).abs() < 0.05,
            "a grown ball rests at {}",
            y(&w)
        );

        w.entity(ground)
            .transform()
            .lock()
            .set_position(Vec3::new(0.0, -11.0, 0.0));
        (0..120).for_each(|_| frame(&w));
        assert!(
            (y(&w) + 8.0).abs() < 0.05,
            "a ball on a lowered ground rests at {}",
            y(&w)
        );
    }

    #[test]
    fn a_teleported_body_lands_where_it_was_sent_and_keeps_falling() {
        let _ = global::init(BackendKind::MyPool, 4);
        let w = engine_core::new_world();
        let (_, ball) = ball_over_ground(&w, 100.0);
        (0..30).for_each(|_| frame(&w));
        set_pose(
            unsafe { w.get_mut() },
            ball,
            Vec3::new(3.0, 50.0, 0.0),
            Quat::IDENTITY,
        );
        (0..3).for_each(|_| frame(&w));
        let p = w.entity(ball).transform().lock().get_position();
        assert!(p.x == 3.0 && p.y < 50.0 && p.y > 45.0, "sent to {p}");
        let v = query::body(unsafe { w.get_mut() }, ball)
            .expect("the ball has a body")
            .velocity;
        assert!(v.y < -9.0, "falling at {v} after its teleport");
        (0..240).for_each(|_| frame(&w));
        let p = w.entity(ball).transform().lock().get_position();
        assert!(
            (p - Vec3::new(3.0, 1.0, 0.0)).length() < 0.05,
            "landed at {p}"
        );
    }

    #[test]
    fn an_edit_keeps_a_falling_body_s_speed() {
        let _ = global::init(BackendKind::MyPool, 4);
        let w = engine_core::new_world();
        let (_, ball) = ball_over_ground(&w, 100.0);
        (0..30).for_each(|_| frame(&w));
        let radius = engine_core::Value::F32(0.5);
        assert!(w.set_property(ball, "SphereCollider", "radius", &radius));
        (0..3).for_each(|_| frame(&w));
        let v = query::body(unsafe { w.get_mut() }, ball)
            .expect("the ball has a body")
            .velocity;
        assert!(v.y < -9.0, "falling at {v} after its edit");
    }

    #[test]
    fn a_falling_box_moves_every_frame_between_steps() {
        let _ = global::init(BackendKind::MyPool, 4);
        let w = engine_core::new_world();
        let id = Arc::new(AtomicU32::new(0));
        let seen = id.clone();
        let high = _Transform {
            position: Vec3::new(0.0, 100.0, 0.0),
            .._Transform::default()
        };
        w.spawn(high, move |mut e| {
            seen.store(e.id().id, Ordering::Relaxed);
            e.add_component(RigidBody::default())
                .add_component(BoxCollider::default());
        });
        frame_of(&w, STEP / 2.0);
        unsafe { w.get_mut() }
            .system_mut::<Physics>()
            .unwrap()
            .interpolate = true;
        let e = Entity::new(id.load(Ordering::Relaxed));
        let y = |w: &WorldHandle| w.entity(e).transform().lock().get_position().y;
        let mut heights = Vec::new();
        for _ in 0..40 {
            frame_of(&w, STEP / 2.0);
            heights.push(y(&w));
        }
        let still = heights[10..].windows(2).filter(|h| h[1] >= h[0]).count();
        assert_eq!(still, 0, "frames without motion in {heights:?}");
    }

    /// Sets its body moving up at its `at`th step, and keeps the velocity the next step sees.
    #[derive(Clone, Default, Export)]
    struct Kick {
        at: u32,
        calls: u32,
        seen: Option<(Vec3, Vec3)>,
    }

    impl Component for Kick {
        const HAS_UPDATE: bool = false;
        const HAS_PHYSICS_UPDATE: bool = true;
        fn physics_update(&mut self, dt: f32, t: &engine_core::Transform, world: &World) {
            assert_eq!(dt, step_size());
            let e = Entity::new(t.get_idx());
            self.calls += 1;
            if self.calls == self.at {
                push::set_velocity(world, e, Vec3::Y * 5.0, Vec3::ZERO);
            } else if self.calls == self.at + 1 {
                self.seen = query::body(world, e).map(|b| (b.velocity, b.spin));
            }
        }
    }

    /// Spawns a box with `kick` at `y`, over a ground when `ground` is set, and runs `frames` frames.
    /// Returns the highest the box got and its `Kick`.
    fn kicked(y: f32, ground: bool, kick: Kick, frames: u32) -> (f32, Kick) {
        let _ = global::init(BackendKind::MyPool, 4);
        let w = engine_core::new_world();
        let slab = _Transform {
            position: Vec3::new(0.0, -1.0, 0.0),
            scale: Vec3::new(10.0, 1.0, 10.0),
            .._Transform::default()
        };
        if ground {
            w.spawn(slab, |mut e| {
                e.add_component(BoxCollider::default());
            });
        }
        let id = Arc::new(AtomicU32::new(0));
        let seen = id.clone();
        let start = _Transform {
            position: Vec3::Y * y,
            .._Transform::default()
        };
        w.spawn(start, move |mut e| {
            seen.store(e.id().id, Ordering::Relaxed);
            e.add_component(RigidBody::default())
                .add_component(BoxCollider::default())
                .add_component(kick);
        });
        let mut top = f32::MIN;
        for _ in 0..frames {
            frame(&w);
            let e = Entity::new(id.load(Ordering::Relaxed));
            top = top.max(w.entity(e).transform().lock().get_position().y);
        }
        let e = Entity::new(id.load(Ordering::Relaxed));
        let world = unsafe { w.get_mut() };
        let kick = world.get_component::<Kick>(e).unwrap().lock().clone();
        (top, kick)
    }

    #[test]
    fn physics_update_runs_once_a_step_and_its_push_wakes_a_resting_box() {
        let at = Kick {
            at: 100,
            ..Kick::default()
        };
        let (top, kick) = kicked(1.0, true, at, 140);
        assert_eq!(kick.calls, 140, "one physics_update a step");
        let (v, _) = kick.seen.expect("the kicked box has a velocity");
        assert!(v.y > 3.5 && v.y < 5.0, "velocity after the kick {v}");
        assert!(top > 1.5, "the kicked box only reached {top}");
    }

    #[test]
    fn a_body_pushed_in_the_frame_it_spawns_gets_the_push() {
        let (top, _) = kicked(
            10.0,
            false,
            Kick {
                at: 1,
                ..Kick::default()
            },
            8,
        );
        assert!(top > 10.5, "the box only reached {top}");
    }

    #[test]
    fn a_slot_reused_after_its_body_is_removed_keeps_its_own_pose() {
        let _ = global::init(BackendKind::MyPool, 4);
        let w = engine_core::new_world();
        let id = Arc::new(AtomicU32::new(0));
        let seen = id.clone();
        let high = _Transform {
            position: Vec3::Y * 100.0,
            .._Transform::default()
        };
        w.spawn(high, move |mut e| {
            seen.store(e.id().id, Ordering::Relaxed);
            e.add_component(RigidBody::default())
                .add_component(BoxCollider::default());
        });
        for _ in 0..5 {
            frame(&w);
        }
        let old = Entity::new(id.load(Ordering::Relaxed));
        w.destroy(old);
        let again = Arc::new(AtomicU32::new(u32::MAX));
        let seen = again.clone();
        let far = _Transform {
            position: Vec3::X * 50.0,
            .._Transform::default()
        };
        w.spawn(far, move |e| seen.store(e.id().id, Ordering::Relaxed));
        let mut at = Vec::new();
        for _ in 0..4 {
            frame(&w);
            let e = Entity::new(again.load(Ordering::Relaxed));
            at.push(w.entity(e).transform().lock().get_position());
        }
        assert_eq!(old.id, again.load(Ordering::Relaxed), "the slot is reused");
        assert!(at.iter().all(|p| *p == Vec3::X * 50.0), "{at:?}");
    }

    #[test]
    fn a_push_for_a_destroyed_entity_misses_the_body_that_reuses_its_slot() {
        let _ = global::init(BackendKind::MyPool, 4);
        let w = engine_core::new_world();
        let id = Arc::new(AtomicU32::new(0));
        let seen = id.clone();
        let body = |mut e: engine_core::EntityMut| {
            e.add_component(RigidBody::default())
                .add_component(BoxCollider::default());
        };
        let high = || _Transform {
            position: Vec3::Y * 100.0,
            .._Transform::default()
        };
        w.spawn(high(), move |e| {
            seen.store(e.id().id, Ordering::Relaxed);
            body(e);
        });
        frame(&w);
        let old = Entity::new(id.load(Ordering::Relaxed));
        push::add_impulse(unsafe { w.get_mut() }, old, Vec3::Y * 1000.0);
        w.destroy(old);
        let seen = id.clone();
        w.spawn(high(), move |e| {
            seen.store(e.id().id, Ordering::Relaxed);
            body(e);
        });
        for _ in 0..4 {
            frame(&w);
        }
        let new = Entity::new(id.load(Ordering::Relaxed));
        assert_eq!(new, old, "the slot is reused");
        let y = w.entity(new).transform().lock().get_position().y;
        assert!(y < 100.0, "the new body took the old one's push, at {y}");
    }
}
