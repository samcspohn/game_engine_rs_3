//! A body's shapes, with their bounds and mass. Every shape is centered on its body.

use std::f32::consts::PI;

use glam::{Mat3, Quat, Vec3};

use super::bvh::Aabb;
use super::mesh::Mesh;
use crate::backend::{Shape, ShapeDesc};

pub(crate) struct Collider {
    pub shape: Shape,
    pub mesh: Option<Box<Mesh>>,
    pub friction: f32,
    pub restitution: f32,
    /// The rolling resistance times the radius it rolls on, as the most torque per unit of normal force.
    pub rolling: f32,
    density: f32,
}

/// How far the shape's surface is rounded, which a box isn't.
fn round(shape: &Shape) -> f32 {
    match shape {
        &Shape::Ball { radius } | &Shape::Capsule { radius, .. } => radius,
        Shape::Cuboid { .. } | Shape::Mesh(_) => 0.0,
    }
}

impl Collider {
    pub fn new(d: &ShapeDesc) -> Self {
        let mesh = match &d.shape {
            Shape::Mesh(t) => Some(Box::new(Mesh::new(t))),
            _ => None,
        };
        Self {
            shape: d.shape.clone(),
            mesh,
            friction: d.friction,
            restitution: d.restitution,
            rolling: d.rolling_resistance * round(&d.shape),
            density: d.density,
        }
    }

    pub fn aabb(&self, position: Vec3, rotation: Quat) -> Aabb {
        let half = match &self.shape {
            Shape::Mesh(_) => return self.mesh.as_ref().unwrap().aabb(position, rotation),
            &Shape::Ball { radius } => Vec3::splat(radius),
            &Shape::Capsule {
                half_height,
                radius,
            } => (rotation * Vec3::Y * half_height).abs() + radius,
            &Shape::Cuboid { half_extents: h } => turned(rotation, h),
        };
        Aabb::around(position, half)
    }

    /// The radius of a sphere around the body's center that holds the shape.
    pub fn extent(&self) -> f32 {
        match self.shape {
            Shape::Ball { radius } => radius,
            Shape::Capsule {
                half_height,
                radius,
            } => half_height + radius,
            Shape::Cuboid { half_extents } => half_extents.length(),
            Shape::Mesh(_) => self.mesh.as_ref().unwrap().extent(),
        }
    }

    /// Mass, and the diagonal of the inertia tensor in the body's frame.
    pub fn mass(&self) -> (f32, Vec3) {
        match self.shape {
            Shape::Ball { radius: r } => {
                let m = self.density * 4.0 / 3.0 * PI * r.powi(3);
                (m, Vec3::splat(0.4 * m * r * r))
            }
            Shape::Capsule {
                half_height,
                radius: r,
            } => {
                let height = 2.0 * half_height;
                let cylinder = self.density * PI * r * r * height;
                let cap = self.density * 2.0 / 3.0 * PI * r.powi(3);
                let along = cylinder * r * r / 2.0 + 2.0 * cap * 0.4 * r * r;
                let across = cylinder * (height * height / 12.0 + r * r / 4.0)
                    + 2.0 * cap * (0.4 * r * r + height * height / 4.0 + 3.0 * height * r / 8.0);
                (cylinder + 2.0 * cap, Vec3::new(across, along, across))
            }
            Shape::Cuboid { half_extents: h } => {
                let m = self.density * 8.0 * h.x * h.y * h.z;
                let sq = h * h;
                let i = Vec3::new(sq.y + sq.z, sq.x + sq.z, sq.x + sq.y) * (m / 3.0);
                (m, i)
            }
            Shape::Mesh(_) => (0.0, Vec3::ZERO),
        }
    }
}

/// The half size of the box around a box of half size `h` turned by `rotation`.
pub(super) fn turned(rotation: Quat, h: Vec3) -> Vec3 {
    let m = Mat3::from_quat(rotation);
    m.x_axis.abs() * h.x + m.y_axis.abs() * h.y + m.z_axis.abs() * h.z
}
