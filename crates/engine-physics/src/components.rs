//! Physics components. A collider with no `RigidBody` is a fixed body.

use engine_core::transform::Transform;
use engine_core::{Component, Entity, Export, worlds};
use glam::Vec3;

use crate::backend::{Shape, ShapeDesc};

#[derive(Clone, Export)]
pub struct RigidBody {
    /// Follows its transform instead of being simulated.
    #[export]
    pub kinematic: bool,
    #[export]
    pub linear_damping: f32,
    #[export]
    pub angular_damping: f32,
}

impl Default for RigidBody {
    fn default() -> Self {
        Self {
            kinematic: false,
            linear_damping: 0.0,
            angular_damping: 0.05,
        }
    }
}

#[derive(Clone, Export)]
pub struct Surface {
    #[export]
    pub friction: f32,
    #[export]
    pub restitution: f32,
    #[export]
    pub density: f32,
    #[export]
    pub rolling_resistance: f32,
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            friction: 0.5,
            restitution: 0.0,
            density: 1.0,
            rolling_resistance: 0.05,
        }
    }
}

/// Defaults match the ±1 cube mesh.
#[derive(Clone, Export)]
pub struct BoxCollider {
    #[export]
    pub half_extents: Vec3,
    #[export]
    pub surface: Surface,
}

impl Default for BoxCollider {
    fn default() -> Self {
        Self {
            half_extents: Vec3::ONE,
            surface: Surface::default(),
        }
    }
}

#[derive(Clone, Export)]
pub struct SphereCollider {
    #[export]
    pub radius: f32,
    #[export]
    pub surface: Surface,
}

impl Default for SphereCollider {
    fn default() -> Self {
        Self {
            radius: 1.0,
            surface: Surface::default(),
        }
    }
}

#[derive(Clone, Export)]
pub struct CapsuleCollider {
    /// Of the straight part, along local Y.
    #[export]
    pub half_height: f32,
    #[export]
    pub radius: f32,
    #[export]
    pub surface: Surface,
}

impl Default for CapsuleCollider {
    fn default() -> Self {
        Self {
            half_height: 0.5,
            radius: 0.5,
            surface: Surface::default(),
        }
    }
}

pub(crate) trait Collider: Component + Send + Sync + 'static {
    fn shape(&self, scale: Vec3) -> ShapeDesc;
}

fn desc(shape: Shape, s: &Surface) -> ShapeDesc {
    ShapeDesc {
        shape,
        friction: s.friction,
        restitution: s.restitution,
        density: s.density,
        rolling_resistance: s.rolling_resistance,
    }
}

impl Collider for BoxCollider {
    fn shape(&self, scale: Vec3) -> ShapeDesc {
        let half_extents = self.half_extents * scale.abs();
        desc(Shape::Cuboid { half_extents }, &self.surface)
    }
}

impl Collider for SphereCollider {
    fn shape(&self, scale: Vec3) -> ShapeDesc {
        let radius = self.radius * scale.abs().max_element();
        desc(Shape::Ball { radius }, &self.surface)
    }
}

impl Collider for CapsuleCollider {
    fn shape(&self, scale: Vec3) -> ShapeDesc {
        let s = scale.abs();
        let (half_height, radius) = (self.half_height * s.y, self.radius * s.x.max(s.z));
        desc(
            Shape::Capsule {
                half_height,
                radius,
            },
            &self.surface,
        )
    }
}

/// Adding or removing a component rebuilds the entity's body at the next frame boundary.
fn resync(t: &Transform) {
    let e = Entity::new(t.get_idx());
    if let Some(w) = worlds::world(t.world()) {
        w.mutate(move |w| crate::system::sync(w, e));
    }
}

macro_rules! physics_component {
    ($($t:ty),*) => {$(
        impl Component for $t {
            const HAS_UPDATE: bool = false;
            const INIT_IN_EDIT: bool = false;
            fn init(&mut self, t: &Transform) {
                resync(t);
            }
            fn deinit(&mut self, t: &Transform) {
                resync(t);
            }
        }
    )*};
}

physics_component!(RigidBody, BoxCollider, SphereCollider, CapsuleCollider);
