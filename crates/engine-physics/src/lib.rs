//! Rigid-body physics behind a swappable [`PhysicsBackend`].
//!
//! Each world with physics components gets a [`Physics`] system that owns one
//! backend. `ENGINE_PHYSICS` picks the backend. See docs/notes/physics.md.

#![feature(portable_simd)]

pub mod backend;
mod components;
mod native;
mod par;
mod push;
mod query;
#[cfg(feature = "rapier")]
mod rapier;
mod read_mostly;
mod system;

pub use backend::{
    BodyDesc, BodyKind, GRAVITY, PhysicsBackend, Pushed, Shape, ShapeDesc, TriMesh, backends,
    register,
};
pub use components::{
    BoxCollider, CapsuleCollider, MeshCollider, RigidBody, SphereCollider, Surface,
};
pub use push::{add_force, add_impulse, add_torque, set_velocity};
pub use query::{BodyState, Hit, body, raycast};
pub use system::{Physics, STEP, set_pose, set_step_size, speed, step_size, steps_per_second};

pub fn register_components() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        engine_core::script::register(&[
            engine_core::ComponentType::of::<RigidBody>(),
            engine_core::ComponentType::of::<BoxCollider>(),
            engine_core::ComponentType::of::<SphereCollider>(),
            engine_core::ComponentType::of::<CapsuleCollider>(),
            engine_core::ComponentType::of::<MeshCollider>(),
        ]);
    });
}
