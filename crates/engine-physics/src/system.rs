//! The per-world [`System`] that steps a backend and writes poses back.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use engine_core::transform::TransformHierarchy;
use engine_core::{Entity, System, World};
use glam::{Quat, Vec3};

use crate::backend::{self, BodyDesc, BodyKind, PhysicsBackend, ShapeDesc};
use crate::components::{BoxCollider, CapsuleCollider, Collider, RigidBody, SphereCollider};
use crate::par;

pub const STEP: f32 = 1.0 / 60.0;
/// Note: time past this many steps is dropped, so a slow frame can't make physics fall further behind.
const MAX_STEPS: f32 = 4.0;
const TRACE_EVERY: Duration = Duration::from_secs(2);

pub struct Physics {
    name: &'static str,
    backend: Box<dyn PhysicsBackend>,
    kinematic: BTreeSet<u32>,
    pending: f32,
    /// Note: while a step costs more than the time it covers, catching up only makes the next frame later.
    slow: bool,
    poses: Vec<(u32, Vec3, Quat)>,
    trace: Option<Trace>,
}

#[derive(Default)]
struct Trace {
    since: Option<Instant>,
    steps: u32,
    frames: u32,
    step: Duration,
    write: Duration,
}

impl Physics {
    pub fn new(backend: backend::Backend) -> Self {
        let trace = std::env::var_os("ENGINE_PHYSICS_TRACE").map(|_| Trace::default());
        Self {
            name: backend.name,
            backend: (backend.make)(),
            kinematic: BTreeSet::new(),
            pending: 0.0,
            slow: false,
            poses: Vec::new(),
            trace,
        }
    }

    pub fn backend_name(&self) -> &'static str {
        self.name
    }
}

/// Rebuilds `e`'s body from its current components, or removes it if it has none.
pub(crate) fn sync(world: &mut World, e: Entity) {
    if !world.simulating() {
        return;
    }
    let body = describe(world, e);
    if world.system_mut::<Physics>().is_none() {
        let Some(b) = body.as_ref().and(backend::selected()) else {
            return;
        };
        world.add_system(Physics::new(b));
    }
    let physics = world.system_mut::<Physics>().unwrap();
    physics.kinematic.remove(&e.id);
    match body {
        Some(body) => {
            if body.kind == BodyKind::Kinematic {
                physics.kinematic.insert(e.id);
            }
            physics.backend.insert(e.id, &body);
        }
        None => physics.backend.remove(e.id),
    }
}

fn describe(world: &World, e: Entity) -> Option<BodyDesc> {
    let t = world.hierarchy().get_transform(e.id)?;
    let g = t.lock();
    let scale = g.get_global_scale();
    let mut shapes = Vec::new();
    shape::<BoxCollider>(world, e, scale, &mut shapes);
    shape::<SphereCollider>(world, e, scale, &mut shapes);
    shape::<CapsuleCollider>(world, e, scale, &mut shapes);
    let rb = world
        .get_component::<RigidBody>(e)
        .map(|r| r.lock().clone());
    if rb.is_none() && shapes.is_empty() {
        return None;
    }
    let rb_kind = |r: &RigidBody| match r.kinematic {
        true => BodyKind::Kinematic,
        false => BodyKind::Dynamic,
    };
    Some(BodyDesc {
        kind: rb.as_ref().map_or(BodyKind::Fixed, rb_kind),
        position: g.get_global_position(),
        rotation: g.get_global_rotation(),
        linear_damping: rb.as_ref().map_or(0.0, |r| r.linear_damping),
        angular_damping: rb.as_ref().map_or(0.0, |r| r.angular_damping),
        shapes,
    })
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

fn write_back(h: &TransformHierarchy, poses: &[(u32, Vec3, Quat)]) {
    par::split(poses.len(), WRITES, |r| {
        // Every body of one parent would otherwise queue on that parent's lock.
        let mut parent = None;
        for &(k, p, q) in &poses[r] {
            write_global(h, k, p, q, &mut parent);
        }
    });
}

const WRITES: par::Work = par::Work {
    grain: 256,
    per_thread: 2048,
};

impl System for Physics {
    fn step(&mut self, world: &World, dt: f32) {
        let most = if self.slow { 1.0 } else { MAX_STEPS };
        self.pending = (self.pending + dt).min(STEP * most);
        if self.pending < STEP {
            return;
        }
        let h = world.hierarchy();
        for &k in &self.kinematic {
            if let Some(t) = h.get_transform(k) {
                let g = t.lock();
                let pose = (g.get_global_position(), g.get_global_rotation());
                self.backend.set_kinematic_pose(k, pose.0, pose.1);
            }
        }
        let start = Instant::now();
        let mut steps = 0;
        while self.pending >= STEP {
            self.backend.step(STEP);
            self.pending -= STEP;
            steps += 1;
        }
        let stepped = Instant::now();
        self.slow = stepped - start > Duration::from_secs_f32(STEP * steps as f32);
        self.backend.moved(&mut self.poses);
        write_back(h, &self.poses);
        if let Some(trace) = &mut self.trace {
            trace.record(self.name, self.backend.len(), steps, start, stepped);
        }
    }
}

impl Trace {
    fn record(&mut self, name: &str, bodies: usize, steps: u32, start: Instant, stepped: Instant) {
        self.steps += steps;
        self.frames += 1;
        self.step += stepped - start;
        self.write += stepped.elapsed();
        let since = *self.since.get_or_insert(start);
        if since.elapsed() < TRACE_EVERY {
            return;
        }
        let per = |d: Duration, n: u32| d.as_secs_f64() * 1e3 / n as f64;
        let (step, write) = (per(self.step, self.steps), per(self.write, self.frames));
        let steps = self.steps as f64 / self.frames as f64;
        println!(
            "physics[{name}] {bodies} bodies: step {step:.3} ms x {steps:.2}/frame, write-back {write:.3} ms/frame"
        );
        *self = Trace::default();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use engine_core::transform::_Transform;
    use engine_core::util::parallel::{BackendKind, global};
    use engine_core::{WorldHandle, worlds};

    use super::*;

    fn frame(w: &WorldHandle) {
        unsafe { worlds::apply_pending(std::slice::from_ref(w)) };
        worlds::sweep_all(std::slice::from_ref(w), STEP);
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

        w.destroy(e);
        frame(&w);
        let physics = unsafe { w.get_mut() }.system_mut::<Physics>().unwrap();
        assert_eq!(physics.backend.len(), 1);
    }
}
