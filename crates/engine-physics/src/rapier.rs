//! [`PhysicsBackend`] over rapier3d.

use glam::{Quat, Vec3};
use rapier3d::math::{Pose, Rotation, Vector};
use rapier3d::prelude::*;

use crate::backend::{BodyDesc, BodyKind, PhysicsBackend, Pushed, Shape};

pub(crate) fn make() -> Box<dyn PhysicsBackend> {
    let mut world = PhysicsWorld::new();
    world.gravity = vector(crate::GRAVITY);
    #[cfg(feature = "rapier-parallel")]
    world.set_thread_pool(Some(pool()));
    Box::new(Rapier {
        world,
        handles: Vec::new(),
    })
}

/// One pool for every world. Note: rayon's default of a thread per core is much slower.
#[cfg(feature = "rapier-parallel")]
fn pool() -> std::sync::Arc<rapier3d::rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<std::sync::Arc<rapier3d::rayon::ThreadPool>> =
        std::sync::OnceLock::new();
    let threads = std::env::var("ENGINE_PHYSICS_THREADS").ok();
    let threads = threads.and_then(|n| n.parse().ok()).unwrap_or(32);
    let build = || {
        rapier3d::rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
    };
    POOL.get_or_init(|| std::sync::Arc::new(build().expect("physics thread pool")))
        .clone()
}

struct Rapier {
    world: PhysicsWorld,
    /// Indexed by key.
    handles: Vec<Option<RigidBodyHandle>>,
}

// Note: rapier uses a newer glam than the engine, so values are converted through arrays.
fn vector(v: Vec3) -> Vector {
    Vector::from_array(v.to_array())
}

fn pose(position: Vec3, rotation: Quat) -> Pose {
    Pose::from_parts(vector(position), Rotation::from_array(rotation.to_array()))
}

impl PhysicsBackend for Rapier {
    fn insert(&mut self, key: u32, body: &BodyDesc) {
        let was = self.handles.get(key as usize).copied().flatten();
        let was = was.and_then(|h| self.world.bodies.get(h));
        let (velocity, spin) = was.map_or(Default::default(), |rb| (rb.linvel(), rb.angvel()));
        self.remove(key);
        let builder = match body.kind {
            BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
            BodyKind::Kinematic => RigidBodyBuilder::kinematic_position_based(),
            BodyKind::Fixed => RigidBodyBuilder::fixed(),
        };
        let rb = builder
            .pose(pose(body.position, body.rotation))
            .linear_damping(body.linear_damping)
            .angular_damping(body.angular_damping)
            .linvel(velocity)
            .angvel(spin)
            .user_data(key as u128);
        let handle = self.world.insert_body(rb);
        for s in &body.shapes {
            let collider = match &s.shape {
                &Shape::Cuboid { half_extents: h } => ColliderBuilder::cuboid(h.x, h.y, h.z),
                &Shape::Ball { radius } => ColliderBuilder::ball(radius),
                &Shape::Capsule {
                    half_height,
                    radius,
                } => ColliderBuilder::capsule_y(half_height, radius),
                Shape::Mesh(t) => {
                    let vertices = t.vertices.iter().map(|&v| vector(v)).collect();
                    let flags = TriMeshFlags::FIX_INTERNAL_EDGES_TWO_SIDED;
                    match ColliderBuilder::trimesh_with_flags(vertices, t.triangles.clone(), flags)
                    {
                        Ok(c) => c,
                        Err(e) => {
                            eprintln!(
                                "rapier: a mesh of {} triangles is left out: {e}",
                                t.triangles.len()
                            );
                            continue;
                        }
                    }
                }
            };
            let collider = collider
                .friction(s.friction)
                .restitution(s.restitution)
                .density(s.density);
            self.world.insert_collider(collider, Some(handle));
        }
        let key = key as usize;
        if key >= self.handles.len() {
            self.handles.resize(key + 1, None);
        }
        self.handles[key] = Some(handle);
    }

    fn remove(&mut self, key: u32) {
        if let Some(h) = self.handles.get_mut(key as usize).and_then(Option::take) {
            self.world.remove_body(h);
        }
    }

    fn set_kinematic_pose(&mut self, key: u32, position: Vec3, rotation: Quat) {
        let Some(Some(h)) = self.handles.get(key as usize) else {
            return;
        };
        if let Some(rb) = self.world.bodies.get_mut(*h) {
            rb.set_next_kinematic_position(pose(position, rotation));
        }
    }

    fn push(&mut self, key: u32, pushed: Pushed) {
        let Some(Some(h)) = self.handles.get(key as usize) else {
            return;
        };
        let Some(rb) = self.world.bodies.get_mut(*h).filter(|rb| rb.is_dynamic()) else {
            return;
        };
        if let Some((l, a)) = pushed.velocity {
            rb.set_linvel(vector(l), true);
            rb.set_angvel(vector(a), true);
        }
        rb.apply_impulse(vector(pushed.impulse.0), true);
        rb.apply_torque_impulse(vector(pushed.impulse.1), true);
    }

    fn step(&mut self, dt: f32) {
        self.world.integration_parameters.dt = dt;
        self.world.step();
    }

    fn moved(&self, out: &mut Vec<(u32, Vec3, Quat)>) {
        out.clear();
        for (_, rb) in self.world.active_bodies() {
            if rb.is_dynamic() {
                let p = rb.position();
                let t = Vec3::from_array(p.translation.to_array());
                out.push((
                    rb.user_data as u32,
                    t,
                    Quat::from_array(p.rotation.to_array()),
                ));
            }
        }
    }

    fn len(&self) -> usize {
        self.world.bodies.len()
    }
}
