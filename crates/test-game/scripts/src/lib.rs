//! test-game's scripts: the components this project defines, as against the
//! ones the engine ships.

mod fountain;

pub use fountain::{Fountain, Projectile};

use engine::{
    Component, Export, Res, World,
    glam::{Quat, Vec3},
    transform::Transform,
};

/// How a spin goes, shared by every `Rotator` that names it: a resource, so
/// editing the file turns all of them at once.
#[derive(Clone, Export)]
#[export(resource = "spin")]
pub struct Spin {
    #[export]
    pub axis: Vec3,
    /// Radians per second.
    #[export]
    pub speed: f32,
}

impl Default for Spin {
    fn default() -> Self {
        Self {
            axis: Vec3::Y,
            speed: std::f32::consts::FRAC_PI_4,
        }
    }
}

/// Spins the entity around its local Y axis at `speed` radians per second —
/// or, given a `spin`, the way that says, at `rate` times its speed.
#[derive(Clone, Export)]
pub struct Rotator {
    #[export]
    pub speed: f32,
    #[export]
    pub spin: Option<Res<Spin>>,
    #[export]
    pub rate: f32,
}

impl Default for Rotator {
    fn default() -> Self {
        // ~45°/sec — matches the previous hard-coded test-game animation.
        Self {
            speed: std::f32::consts::FRAC_PI_4,
            spin: None,
            rate: 1.0,
        }
    }
}

impl Component for Rotator {
    fn update(&mut self, dt: f32, transform: &Transform, _w: &World) {
        let by = match self.spin {
            None => Quat::from_rotation_y(self.speed * dt),
            Some(spin) => spun(spin, self.rate * dt),
        };
        transform.lock().rotate_by(by);
    }
}

// Note: inlined, the resource read slowed every plain Rotator too (see benchmarks.md).
#[cold]
#[inline(never)]
fn spun(spin: Res<Spin>, by: f32) -> Quat {
    spin.with(|s| Quat::from_axis_angle(s.axis.normalize_or_zero(), s.speed * by))
}

engine::declare_scripts!(Rotator, Fountain, Projectile; resources: Spin);
