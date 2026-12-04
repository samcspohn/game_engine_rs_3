//! Forces, impulses and velocities game code gives bodies, kept per thread until the world's next step.
//! See docs/notes/physics.md#pushes.

use std::sync::Arc;

use engine_core::transform::WorldId;
use engine_core::{Entity, World};
use glam::Vec3;
use parking_lot::Mutex;

use crate::backend::Pushed;

#[derive(Clone, Copy, Debug)]
enum Push {
    Force(Vec3, Vec3),
    Impulse(Vec3, Vec3),
    Velocity(Vec3, Vec3),
}

/// By world id, the pushes one thread made since that world last stepped, with each slot's generation then.
type Queue = Mutex<Vec<Vec<(u32, u32, Push)>>>;

/// Every thread's queue, so a step can take them all.
static QUEUES: Mutex<Vec<Arc<Queue>>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: Arc<Queue> = {
        let q = Arc::new(Queue::default());
        QUEUES.lock().push(q.clone());
        q
    };
}

/// Note: a push for a dead slot is dropped.
fn push(world: &World, entity: Entity, p: Push) {
    let h = world.hierarchy();
    let Some(g) = h.generation(entity.id).filter(|_| h.is_active(entity.id)) else {
        return;
    };
    let w = world.id() as usize;
    MINE.with(|q| {
        let mut q = q.lock();
        if q.len() <= w {
            q.resize_with(w + 1, Vec::new);
        }
        q[w].push((entity.id, g, p));
    });
}

/// Pushes `entity`'s body through its center during the next step.
/// Note: forces add up until that step, so one added every frame grows with the frame rate.
pub fn add_force(world: &World, entity: Entity, force: Vec3) {
    push(world, entity, Push::Force(force, Vec3::ZERO));
}

/// Note: torques add up until the next step, like forces.
pub fn add_torque(world: &World, entity: Entity, torque: Vec3) {
    push(world, entity, Push::Force(Vec3::ZERO, torque));
}

/// Changes `entity`'s momentum at once, so unlike a force it doesn't depend on the step's length.
pub fn add_impulse(world: &World, entity: Entity, impulse: Vec3) {
    push(world, entity, Push::Impulse(impulse, Vec3::ZERO));
}

/// Replaces the body's velocity and spin, and every push made before this one on the same thread.
pub fn set_velocity(world: &World, entity: Entity, linear: Vec3, angular: Vec3) {
    push(world, entity, Push::Velocity(linear, angular));
}

/// Every thread's pushes for `world`, merged into one per body for a step of `dt`.
/// Note: `alive(key, generation)` drops a push made for an entity that has left its slot since.
pub(crate) fn take(
    world: WorldId,
    dt: f32,
    alive: impl Fn(u32, u32) -> bool,
) -> Vec<(u32, Pushed)> {
    let mut all = Vec::new();
    QUEUES.lock().retain(|q| {
        if let Some(w) = q.lock().get_mut(world as usize) {
            all.append(w);
        }
        // Note: only the list holds the queue of a thread that has ended.
        Arc::strong_count(q) > 1
    });
    // Note: a stable sort keeps each thread's pushes to one body in the order they were made.
    all.retain(|&(k, g, _)| alive(k, g));
    all.sort_by_key(|p| p.0);
    let mut out: Vec<(u32, Pushed)> = Vec::new();
    for (key, _, p) in all {
        if out.last().is_none_or(|o| o.0 != key) {
            out.push((key, Pushed::default()));
        }
        let m = &mut out.last_mut().unwrap().1;
        match p {
            Push::Force(l, a) => m.impulse = (m.impulse.0 + l * dt, m.impulse.1 + a * dt),
            Push::Impulse(l, a) => m.impulse = (m.impulse.0 + l, m.impulse.1 + a),
            Push::Velocity(l, a) => {
                *m = Pushed {
                    velocity: Some((l, a)),
                    ..Pushed::default()
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_body_s_pushes_merge_in_order_and_a_velocity_drops_those_before_it() {
        let w = engine_core::new_world();
        let w = unsafe { w.get_mut() };
        let t = engine_core::transform::_Transform::default;
        let (b, a) = (w.new_entity(t()), w.new_entity(t()));
        add_impulse(w, a, Vec3::X);
        set_velocity(w, a, Vec3::Y, Vec3::Z);
        add_force(w, a, Vec3::X * 10.0);
        add_torque(w, b, Vec3::Y * 4.0);
        std::thread::scope(|s| {
            s.spawn(|| add_impulse(w, b, Vec3::Z));
        });
        let got = take(w.id(), 0.5, |_, _| true);
        let want = vec![
            (
                b.id,
                Pushed {
                    velocity: None,
                    impulse: (Vec3::Z, Vec3::Y * 2.0),
                },
            ),
            (
                a.id,
                Pushed {
                    velocity: Some((Vec3::Y, Vec3::Z)),
                    impulse: (Vec3::X * 5.0, Vec3::ZERO),
                },
            ),
        ];
        assert_eq!(got, want);
        assert!(
            take(w.id(), 0.5, |_, _| true).is_empty(),
            "pushes are taken once"
        );
    }
}
