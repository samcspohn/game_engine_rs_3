//! Drags a physics body with the left button. A spring pulls the grabbed point to the cursor.
//! Note: the camera doesn't orbit while a body is held, because orbiting uses the left button too.

use engine::glam::Vec3;
use engine::input::{self, MouseButton};
use engine::physics::{self, RigidBody};
use engine::transform::Transform;
use engine::{CameraComponent, Component, Entity, EntityRef, Export, OrbitController, World};

/// How fast the spring pulls, in radians per second. It is critically damped.
const STIFFNESS: f32 = 8.0;
/// The most the spring accelerates a body, so a far cursor doesn't fling it.
const MAX_PULL: f32 = 60.0;
const REACH: f32 = 10_000.0;

#[derive(Clone, Copy)]
struct Held {
    body: EntityRef,
    /// The grabbed point, in the body's frame.
    anchor: Vec3,
    /// How far from the camera the point is held.
    distance: f32,
    target: Vec3,
    /// The orbit's sensitivity before the grab.
    orbit: f32,
}

/// Goes on the entity with the `CameraComponent` it casts from.
#[derive(Clone, Default)]
pub struct Grabber {
    held: Option<Held>,
}

impl Export for Grabber {}

impl Grabber {
    fn grab(&mut self, world: &World, me: Entity, ray: Option<(Vec3, Vec3)>) {
        let Some((origin, direction)) = ray else {
            return;
        };
        let Some(hit) = physics::raycast(world, origin, direction, REACH) else {
            return;
        };
        let rb = world.get_component::<RigidBody>(hit.entity);
        let dynamic = rb.is_some_and(|r| !r.lock().kinematic);
        let state = physics::body(world, hit.entity).filter(|_| dynamic);
        let (Some(state), Some(body)) = (state, EntityRef::new(world, hit.entity)) else {
            return;
        };
        let orbit = world.get_component::<OrbitController>(me);
        let orbit = orbit.map_or(0.0, |o| std::mem::take(&mut o.lock().orbit_sensitivity));
        self.held = Some(Held {
            body,
            anchor: state.rotation.inverse() * (hit.point - state.position),
            distance: hit.distance,
            target: hit.point,
            orbit,
        });
    }

    fn release(&mut self, world: &World, me: Entity) {
        if let Some(h) = self.held.take()
            && let Some(o) = world.get_component::<OrbitController>(me)
        {
            o.lock().orbit_sensitivity = h.orbit;
        }
    }
}

impl Component for Grabber {
    const HAS_PHYSICS_UPDATE: bool = true;

    fn update(&mut self, _dt: f32, transform: &Transform, world: &World) {
        let me = Entity::new(transform.get_idx());
        let Some(camera) = world.get_component::<CameraComponent>(me) else {
            return;
        };
        let ray = camera.lock().ray(input::cursor_position());
        let gone = self
            .held
            .is_some_and(|h| EntityRef::new(world, h.body.entity()) != Some(h.body));
        if gone || !input::mouse_down(MouseButton::Left) {
            self.release(world, me);
        }
        let free = !engine::ui::pointer_captured();
        if free && input::mouse_pressed(MouseButton::Left) && self.held.is_none() {
            self.grab(world, me, ray);
        }
        if let (Some(h), Some((origin, direction))) = (&mut self.held, ray) {
            h.target = origin + direction * h.distance;
        }
    }

    fn physics_update(&mut self, _dt: f32, _transform: &Transform, world: &World) {
        let Some(h) = self.held else { return };
        let e = h.body.entity();
        // Note: a body changed since the last step has no state, so it isn't pulled this step.
        let Some(s) = physics::body(world, e) else {
            return;
        };
        let r = s.rotation * h.anchor;
        let at = s.position + r;
        let velocity = s.velocity + s.spin.cross(r);
        let w = STIFFNESS;
        let pull = (w * w * (h.target - at) - 2.0 * w * velocity).clamp_length_max(MAX_PULL);
        let force = (pull - physics::GRAVITY) * s.mass;
        physics::add_force(world, e, force);
        physics::add_torque(world, e, r.cross(force));
    }
}
