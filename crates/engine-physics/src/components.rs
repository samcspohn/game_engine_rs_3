//! Physics components. A collider with no `RigidBody` is a fixed body.

use std::sync::Arc;

use engine_core::asset::{self, MeshSlot};
use engine_core::transform::Transform;
use engine_core::{Component, Entity, Export, MeshId, worlds};
use glam::Vec3;

use crate::backend::{Shape, ShapeDesc, TriMesh};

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

/// The triangles of a mesh asset, for a body with no `RigidBody` or a kinematic one.
#[derive(Export)]
pub struct MeshCollider {
    #[export]
    pub mesh: MeshId,
    #[export]
    pub surface: Surface,
}

impl MeshCollider {
    pub fn new(mesh: MeshId) -> Self {
        asset::global().lock().retain(mesh);
        Self {
            mesh,
            surface: Surface::default(),
        }
    }
}

impl Default for MeshCollider {
    fn default() -> Self {
        Self {
            mesh: asset::global().lock().empty(),
            surface: Surface::default(),
        }
    }
}

impl Clone for MeshCollider {
    fn clone(&self) -> Self {
        Self {
            surface: self.surface.clone(),
            ..Self::new(self.mesh)
        }
    }
}

/// What a `MeshCollider`'s mesh asset holds now.
pub(crate) enum Triangles {
    Ready(ShapeDesc),
    /// Still loading, so the body is built again once it has loaded.
    Loading,
    /// No mesh chosen, or it failed to load, which is reported.
    Missing,
}

impl MeshCollider {
    pub(crate) fn triangles(&self, scale: Vec3) -> Triangles {
        let reg = asset::global().lock();
        let slot = reg.redirect_of(self.mesh);
        let loading = slot == MeshSlot::PLACEHOLDER && reg.path_of(self.mesh).is_some();
        match slot {
            _ if loading => Triangles::Loading,
            MeshSlot::PLACEHOLDER => Triangles::Missing,
            MeshSlot::ERROR => {
                let path = reg.path_of(self.mesh);
                eprintln!("MeshCollider: {path:?} failed to load, so it has no triangles");
                Triangles::Missing
            }
            slot => {
                let mesh = reg.mesh(slot);
                let vertices = mesh.vertices.iter().map(|v| v.position * scale).collect();
                let corners = mesh.indices.chunks_exact(3);
                let triangles = corners.map(|t| [t[0], t[1], t[2]]).collect();
                let shape = Shape::Mesh(Arc::new(TriMesh {
                    vertices,
                    triangles,
                }));
                Triangles::Ready(desc(shape, &self.surface))
            }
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

physics_component!(
    RigidBody,
    BoxCollider,
    SphereCollider,
    CapsuleCollider,
    MeshCollider
);
