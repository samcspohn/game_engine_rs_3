//! Ray casts against each world's bodies as its last finished physics step left them.
//! A query walks the broadphase trees the job built for its next step, over the poses they were built on.
//! See docs/notes/physics.md#queries.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::backend::{BodyDesc, Shape};
use crate::native::{Bvh, Collider, unleaf};
use crate::par;
use crate::read_mostly::ReadMostly;
use engine_core::transform::WorldId;
use engine_core::{Entity, World};
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub entity: Entity,
    pub point: Vec3,
    /// Faces back along the ray.
    pub normal: Vec3,
    pub distance: f32,
}

/// A backend's broadphase trees after it prepared a step, and the poses they were built on.
/// Note: only `native` and `avbd` make one.
pub struct Snapshot {
    /// By key.
    pub(crate) poses: Arc<Vec<State>>,
    /// Each leaf is a body index and one of its shapes.
    pub(crate) trees: [Arc<Bvh>; 3],
    /// By body index.
    pub(crate) keys: Arc<Vec<u32>>,
}

/// A body as its last finished step left it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct State {
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub spin: Vec3,
}

/// What queries read of each world, by world id.
static WORLDS: ReadMostly<Vec<Published>> = ReadMostly::new(Vec::new());

/// The nearest body a ray from `origin` hits within `max`, in `world`'s last finished step.
/// Note: a ray passes through a shape it starts inside, and a body changed since that step.
pub fn raycast(world: &World, origin: Vec3, direction: Vec3, max: f32) -> Option<Hit> {
    let d = direction.normalize_or_zero();
    let worlds = WORLDS.read();
    let p = worlds.get(world.id() as usize)?;
    if let Some(name) = p.without {
        static TOLD: AtomicBool = AtomicBool::new(false);
        if !TOLD.swap(true, Ordering::Relaxed) {
            eprintln!("raycast: the {name} physics backend has no queries, so nothing is hit");
        }
    }
    (d != Vec3::ZERO).then(|| p.raycast(origin, d, max))?
}

/// A body as its world's last finished step left it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyState {
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub spin: Vec3,
    /// Note: what the body would weigh if it were dynamic.
    pub mass: f32,
}

/// `entity`'s body in `world`'s last finished step.
/// Note: none for a body changed since that step, or on a backend without queries.
pub fn body(world: &World, entity: Entity) -> Option<BodyState> {
    let worlds = WORLDS.read();
    let p = worlds.get(world.id() as usize)?;
    let k = entity.id as usize;
    let shapes = p.shapes(k)?;
    let s = p.snapshot.as_ref()?.poses.get(k)?;
    Some(BodyState {
        position: s.position,
        rotation: s.rotation,
        velocity: s.velocity,
        spin: s.spin,
        mass: shapes.iter().map(|c| c.mass().0).sum(),
    })
}

/// Leaves changed or removed bodies out of queries until a snapshot made after the change.
pub(crate) fn forget(world: WorldId, keys: &[u32]) {
    if let Some(p) = WORLDS.read().get(world as usize) {
        keys.iter().for_each(|&k| p.forget(k));
    }
}

pub(crate) fn clear(world: WorldId) {
    if let Some(p) = WORLDS.write().get_mut(world as usize) {
        *p = Published::default();
    }
}

type Shapes = Option<Arc<[Collider]>>;

#[derive(Default)]
struct Published {
    snapshot: Option<Snapshot>,
    /// The backend's name when it makes no snapshot.
    without: Option<&'static str>,
    /// By key.
    shapes: Vec<Shapes>,
    /// By key, set for a body changed since the snapshot, so it is never met where it was.
    /// Note: a flag rather than clearing `shapes`, so forgetting needs only a read lock.
    stale: Vec<AtomicBool>,
}

impl Published {
    fn forget(&self, key: u32) {
        if let Some(s) = self.stale.get(key as usize) {
            s.store(true, Ordering::Relaxed);
        }
    }

    fn shapes(&self, key: usize) -> Option<&Arc<[Collider]>> {
        let stale = self.stale.get(key)?.load(Ordering::Relaxed);
        self.shapes[key].as_ref().filter(|_| !stale)
    }

    fn raycast(&self, origin: Vec3, direction: Vec3, mut max: f32) -> Option<Hit> {
        let snap = self.snapshot.as_ref()?;
        let mut hit = None;
        // Note: a body woken since the resting trees were built is in two trees, which only adds a test.
        for tree in &snap.trees {
            tree.ray(origin, direction, max, |leaf, max| {
                let (i, s) = unleaf(leaf);
                let key = snap.keys[i] as usize;
                let Some(c) = self.shapes(key).map(|c| &c[s]) else {
                    return max;
                };
                let State {
                    position: p,
                    rotation: q,
                    ..
                } = snap.poses[key];
                let (o, d) = (q.inverse() * (origin - p), q.inverse() * direction);
                let Some((t, n)) = meet(c, o, d, max) else {
                    return max;
                };
                hit = Some(Hit {
                    entity: Entity::new(key as u32),
                    point: origin + direction * t,
                    normal: q * n,
                    distance: t,
                });
                t
            });
            max = hit.map_or(max, |h| h.distance);
        }
        hit
    }
}

/// Each body's shapes by key, handed to queries with each snapshot.
/// Note: kept apart from the snapshot, because cloning every body's shapes cost 20 to 30 ms a step at 1M bodies.
#[derive(Default)]
pub(crate) struct Bodies {
    /// Shape changes since the last snapshot was published.
    swaps: Vec<(u32, Shapes)>,
}

impl Bodies {
    pub fn insert(&mut self, key: u32, d: &BodyDesc) {
        self.swaps
            .push((key, Some(d.shapes.iter().map(Collider::new).collect())));
    }

    pub fn remove(&mut self, key: u32) {
        self.swaps.push((key, None));
    }

    /// Hands `snapshot` to queries, without the bodies in `stale`.
    /// `name` is the backend's, told to a query when it makes no snapshot.
    pub fn publish(
        &mut self,
        world: WorldId,
        snapshot: Option<Snapshot>,
        name: &'static str,
        stale: impl Iterator<Item = u32>,
    ) {
        let mut worlds = WORLDS.write();
        if worlds.len() <= world as usize {
            worlds.resize_with(world as usize + 1, Published::default);
        }
        let p = &mut worlds[world as usize];
        p.without = snapshot.is_none().then_some(name);
        p.snapshot = snapshot;
        for (k, s) in self.swaps.drain(..) {
            let k = k as usize;
            if p.shapes.len() <= k {
                p.shapes.resize(k + 1, None);
                p.stale.resize_with(k + 1, AtomicBool::default);
            }
            (p.shapes[k], p.stale[k]) = (s, AtomicBool::new(false));
        }
        stale.for_each(|k| p.forget(k));
    }
}

/// Writing a pose is cheap, so a few thousand stay on one thread rather than wake others.
const WRITES: par::Work = par::Work {
    grain: 1024,
    per_thread: 16384,
};

/// Two pose buffers by key. Queries read the front one while the job writes the back one.
/// A pose written for one snapshot is copied into the other buffer for the next, unless written again.
/// So a body at rest is written twice and then never again.
#[derive(Default)]
pub(crate) struct Poses {
    front: Arc<Vec<State>>,
    back: Arc<Vec<State>>,
    /// By key, the snapshot each pose was last written for, counted from 1.
    marks: Vec<u32>,
    /// Snapshots handed out so far.
    handed: u32,
    /// Keys `write` wrote for this snapshot, each once.
    inserted: Vec<u32>,
    /// The keys written for the last snapshot.
    last: Vec<u32>,
}

/// Writes poses from many threads at once.
pub(crate) struct Writer<'a> {
    back: par::Shared<'a, State>,
    marks: par::Shared<'a, u32>,
    now: u32,
}

impl Writer<'_> {
    /// SAFETY: no other thread writes `key` at the same time.
    pub unsafe fn write(&self, key: u32, pose: State) {
        unsafe {
            self.back.write(key as usize, pose);
            self.marks.write(key as usize, self.now);
        }
    }
}

impl Poses {
    /// Note: the back buffer was the front one, which may be shorter than the keys written since.
    fn back(&mut self, len: usize) -> &mut Vec<State> {
        let len = len.max(self.marks.len());
        self.marks.resize(len, 0);
        let back = Arc::get_mut(&mut self.back).expect("a snapshot is released before the next");
        back.resize(len, State::default());
        back
    }

    pub fn write(&mut self, key: u32, pose: State) {
        let (k, now) = (key as usize, self.handed + 1);
        self.back(k + 1)[k] = pose;
        if std::mem::replace(&mut self.marks[k], now) != now {
            self.inserted.push(key);
        }
    }

    /// For keys that already have a pose. Each written key goes in `hand_out`'s list too.
    pub fn writer(&mut self) -> Writer<'_> {
        self.back(0);
        Writer {
            back: par::Shared::new(Arc::get_mut(&mut self.back).unwrap()),
            marks: par::Shared::new(&mut self.marks),
            now: self.handed + 1,
        }
    }

    /// The poses written so far, with any written only for the last snapshot copied in.
    /// `written` holds each key a `Writer` wrote, once, and is left empty.
    pub fn hand_out(&mut self, written: &mut Vec<u32>) -> Arc<Vec<State>> {
        let now = self.handed + 1;
        self.back(0);
        let back = par::Shared::new(Arc::get_mut(&mut self.back).unwrap());
        let (front, marks, last) = (&self.front, &self.marks, &self.last);
        par::split(last.len(), WRITES, |r| {
            for &k in &last[r] {
                if marks[k as usize] != now {
                    // SAFETY: `last` holds each key once.
                    unsafe { back.write(k as usize, front[k as usize]) };
                }
            }
        });
        std::mem::swap(&mut self.front, &mut self.back);
        std::mem::swap(&mut self.last, written);
        written.clear();
        self.last.append(&mut self.inserted);
        self.handed = now;
        self.front.clone()
    }
}

/// How far along a ray in the shape's frame it first meets the shape, and the normal there.
fn meet(c: &Collider, o: Vec3, d: Vec3, max: f32) -> Option<(f32, Vec3)> {
    let hit = match c.shape {
        Shape::Cuboid { half_extents } => ray_box(half_extents, o, d),
        Shape::Ball { radius } => ray_ball(radius, o, d),
        Shape::Capsule {
            half_height,
            radius,
        } => ray_capsule(half_height, radius, o, d),
        Shape::Mesh(_) => c.mesh.as_ref().unwrap().ray(o, d, max),
    };
    hit.filter(|h| h.0 <= max)
}

fn ray_box(h: Vec3, o: Vec3, d: Vec3) -> Option<(f32, Vec3)> {
    let inv = d.recip();
    let (a, b) = ((-h - o) * inv, (h - o) * inv);
    let (near, far) = (a.min(b), a.max(b));
    let t = near.max_element();
    if t < 0.0 || t > far.min_element() {
        return None;
    }
    let n = Vec3::select(near.cmpeq(Vec3::splat(t)), -d.signum(), Vec3::ZERO);
    Some((t, n.normalize()))
}

/// Note: `d` is unit length.
fn ray_ball(r: f32, o: Vec3, d: Vec3) -> Option<(f32, Vec3)> {
    let (b, c) = (o.dot(d), o.length_squared() - r * r);
    let disc = b * b - c;
    if c < 0.0 || disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    (t >= 0.0).then(|| (t, (o + d * t) / r))
}

/// The nearest of where the ray meets the side and either end.
fn ray_capsule(hh: f32, r: f32, o: Vec3, d: Vec3) -> Option<(f32, Vec3)> {
    if o.distance_squared(Vec3::Y * o.y.clamp(-hh, hh)) < r * r {
        return None;
    }
    let ends = [-hh, hh].map(|y| ray_ball(r, o - Vec3::Y * y, d));
    let (a, b, c) = (
        d.x * d.x + d.z * d.z,
        o.x * d.x + o.z * d.z,
        o.x * o.x + o.z * o.z - r * r,
    );
    let disc = b * b - a * c;
    let t = (-b - disc.max(0.0).sqrt()) / a;
    let side = (a > 0.0 && disc >= 0.0 && t >= 0.0 && (o.y + t * d.y).abs() <= hh).then(|| {
        let p = o + d * t;
        (t, Vec3::new(p.x, 0.0, p.z) / r)
    });
    let each = ends.into_iter().chain([side]).flatten();
    each.min_by(|x, y| x.0.total_cmp(&y.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{ShapeDesc, TriMesh};

    fn collider(shape: Shape) -> Collider {
        Collider::new(&ShapeDesc {
            shape,
            friction: 0.5,
            restitution: 0.0,
            density: 1.0,
            rolling_resistance: 0.0,
        })
    }

    fn close(a: Option<(f32, Vec3)>, t: f32, n: Vec3) {
        let (at, an) = a.expect("a hit");
        assert!(
            (at - t).abs() < 1e-4 && an.abs_diff_eq(n, 1e-4),
            "{at} {an} against {t} {n}"
        );
    }

    #[test]
    fn a_ray_meets_each_body_where_the_snapshot_holds_it() {
        let _pool = crate::native::tests::lock();
        let mut physics = crate::native::make_avbd();
        let mut bodies = Bodies::default();
        let shape = |shape| ShapeDesc {
            shape,
            friction: 0.5,
            restitution: 0.0,
            density: 1.0,
            rolling_resistance: 0.0,
        };
        let ground = BodyDesc {
            kind: crate::backend::BodyKind::Fixed,
            position: Vec3::new(0.0, -1.0, 0.0),
            rotation: Quat::IDENTITY,
            linear_damping: 0.0,
            angular_damping: 0.0,
            shapes: vec![shape(Shape::Cuboid {
                half_extents: Vec3::new(10.0, 1.0, 10.0),
            })],
        };
        let ball = BodyDesc {
            kind: crate::backend::BodyKind::Dynamic,
            position: Vec3::new(0.0, 3.0, 0.0),
            shapes: vec![shape(Shape::Ball { radius: 0.5 })],
            ..ground.clone()
        };
        for (k, d) in [(0, &ground), (1, &ball)] {
            physics.insert(k, d);
            bodies.insert(k, d);
        }
        let (world, mut moved) = (901, Vec::new());
        let mut at = 3.0;
        let mut last: Option<(Snapshot, f32)> = None;
        for _ in 0..200 {
            physics.step(1.0 / 60.0);
            physics.moved(&mut moved);
            at = moved.iter().find(|m| m.0 == 1).map_or(at, |m| m.1.y);
            physics.prepare(1.0 / 60.0);
            let snap = physics.snapshot().expect("avbd makes snapshots");
            // Note: the snapshot before stays as it was while the next is written.
            if let Some((before, y)) = &last {
                assert_eq!(before.poses[1].position.y, *y);
            }
            assert_eq!(
                snap.poses[1].position.y, at,
                "the ball's pose in the snapshot"
            );
            let kept = Snapshot {
                poses: snap.poses.clone(),
                trees: snap.trees.clone(),
                keys: snap.keys.clone(),
            };
            bodies.publish(world, Some(snap), "avbd", std::iter::empty());
            let worlds = WORLDS.read();
            let hit = worlds[world as usize].raycast(Vec3::new(0.0, 10.0, 0.0), -Vec3::Y, 100.0);
            let hit = hit.expect("the ball is hit");
            assert!(
                hit.entity.id == 1 && (hit.point.y - (at + 0.5)).abs() < 1e-4,
                "{hit:?} at {at}"
            );
            let side = worlds[world as usize].raycast(Vec3::new(3.0, 10.0, 0.0), -Vec3::Y, 100.0);
            assert_eq!(side.map(|h| (h.entity.id, h.point.y)), Some((0, 0.0)));
            drop(worlds);
            last = Some((kept, at));
        }
        assert!(moved.is_empty(), "the ball fell asleep");
        clear(world);
    }

    #[test]
    fn a_mesh_is_met_from_either_side() {
        let _pool = crate::native::tests::lock();
        let quad = TriMesh {
            vertices: vec![
                Vec3::new(-1.0, 0.0, -1.0),
                Vec3::new(1.0, 0.0, -1.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(-1.0, 0.0, 1.0),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        };
        let mesh = collider(Shape::Mesh(Arc::new(quad)));
        let (o, d) = (Vec3::new(0.3, 5.0, 0.2), -Vec3::Y);
        close(meet(&mesh, o, d, 100.0), 5.0, Vec3::Y);
        close(meet(&mesh, -o, -d, 100.0), 5.0, -Vec3::Y);
        assert_eq!(meet(&mesh, o + Vec3::X * 2.0, d, 100.0), None);
    }
}
