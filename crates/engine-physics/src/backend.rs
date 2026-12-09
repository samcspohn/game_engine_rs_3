//! The trait a physics engine implements, and the list of engines to choose from.
//!
//! The trait works on the whole world at once, so its own cost stays out of
//! engine comparisons. See
//! docs/notes/physics.md.

use std::sync::Arc;
use std::time::Duration;

use glam::{Quat, Vec3};
use parking_lot::Mutex;

pub const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BodyKind {
    Dynamic,
    /// Follows its transform and pushes dynamic bodies out of the way.
    Kinematic,
    Fixed,
}

/// Sizes are world-space, with the entity's scale already applied.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Cuboid {
        half_extents: Vec3,
    },
    Ball {
        radius: f32,
    },
    /// Along local Y.
    Capsule {
        half_height: f32,
        radius: f32,
    },
    /// Only a fixed or kinematic body may have one.
    Mesh(Arc<TriMesh>),
}

/// Triangles in the body's frame. Both sides of each collide.
#[derive(Debug, PartialEq)]
pub struct TriMesh {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShapeDesc {
    pub shape: Shape,
    pub friction: f32,
    pub restitution: f32,
    pub density: f32,
    /// Slows a ball or capsule rolling while it touches something. Rapier ignores it.
    pub rolling_resistance: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BodyDesc {
    pub kind: BodyKind,
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub shapes: Vec<ShapeDesc>,
}

/// A physics engine's world. `key` is the entity's slot index.
pub trait PhysicsBackend: Send {
    /// Replaces any body already at `key`, keeping its velocity and spin.
    fn insert(&mut self, key: u32, body: &BodyDesc);
    /// Note: a key with no body is ignored.
    fn remove(&mut self, key: u32);
    fn set_kinematic_pose(&mut self, key: u32, position: Vec3, rotation: Quat);
    /// Note: only a dynamic body is pushed, and a key with no body is ignored.
    fn push(&mut self, key: u32, pushed: Pushed);
    /// Note: a step prepares itself when `prepare` wasn't called since the last change.
    fn step(&mut self, dt: f32);
    /// Readies the next step of `dt` after this step's body changes, and what `snapshot` hands out.
    fn prepare(&mut self, _dt: f32) {}
    /// What queries read until the next snapshot. The one before must be dropped by then.
    /// Note: a backend without queries makes none.
    fn snapshot(&mut self) -> Option<crate::query::Snapshot> {
        None
    }
    /// Fills `out` with the key and pose of each dynamic body the last step may have moved.
    fn moved(&self, out: &mut Vec<(u32, Vec3, Quat)>);
    fn len(&self) -> usize;
    /// Each phase's time over the steps since the last call, in step order.
    /// Note: a backend that doesn't time its phases returns none.
    fn phases(&mut self) -> Vec<(&'static str, Duration)> {
        Vec::new()
    }
}

/// One body's pushes since its last step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pushed {
    /// The velocity and spin set before the impulse is added.
    pub velocity: Option<(Vec3, Vec3)>,
    /// Linear and angular, with each force already multiplied by the step.
    pub impulse: (Vec3, Vec3),
}

#[derive(Clone, Copy)]
pub struct Backend {
    pub name: &'static str,
    pub make: fn() -> Box<dyn PhysicsBackend>,
}

const BUILTIN: &[Backend] = &[
    Backend {
        name: "islands-async",
        make: crate::native::make_islands_async,
    },
    Backend {
        name: "avbd",
        make: crate::native::make_avbd,
    },
    Backend {
        name: "native",
        make: crate::native::make,
    },
    Backend {
        name: "islands",
        make: crate::native::make_islands,
    },
    #[cfg(feature = "rapier")]
    Backend {
        name: "rapier",
        make: crate::rapier::make,
    },
];

static REGISTERED: Mutex<Vec<Backend>> = Mutex::new(Vec::new());

/// Adds a backend that `ENGINE_PHYSICS=<name>` can select.
pub fn register(name: &'static str, make: fn() -> Box<dyn PhysicsBackend>) {
    REGISTERED.lock().push(Backend { name, make });
}

/// Built-in backends come first. The first one is the default.
pub fn backends() -> Vec<Backend> {
    BUILTIN
        .iter()
        .chain(REGISTERED.lock().iter())
        .copied()
        .collect()
}

pub fn find(name: &str) -> Option<Backend> {
    backends().into_iter().find(|b| b.name == name)
}

/// The backend set by `ENGINE_PHYSICS`, or the default if it is unset.
/// Note: an unknown name panics rather than running some other backend.
pub fn selected() -> Option<Backend> {
    let all = backends();
    let Ok(want) = std::env::var("ENGINE_PHYSICS") else {
        return all.first().copied();
    };
    let found = all.iter().find(|b| b.name == want).copied();
    let names: Vec<_> = all.iter().map(|b| b.name).collect();
    Some(found.unwrap_or_else(|| panic!("ENGINE_PHYSICS={want} is not one of {names:?}")))
}
