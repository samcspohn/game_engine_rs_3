//! Triangle meshes, which only fixed and kinematic bodies have, and the contacts of a shape with their triangles.
//! A shape over several triangles gets one contact from each. See docs/notes/physics.md.

use std::collections::HashMap;

use glam::{Quat, Vec3};

use super::bvh::{Aabb, Bvh};
use super::collide::{
    Manifold, Placed, Poly, axes, closest_segments, max_axis, reach, reduce, segment,
};
use super::shape::turned;
use super::{NONE, SLOP};
use crate::backend::{Shape, TriMesh};

type Triangle = [Vec3; 3];

pub(crate) struct Mesh {
    /// In the body's frame.
    triangles: Vec<Triangle>,
    /// For each triangle edge, the far corner of the triangle across it, as `triangle * 3 + corner`.
    /// `NONE` where no triangle or more than one shares the edge.
    far: Vec<[u32; 3]>,
    tree: Bvh,
    bounds: Aabb,
    extent: f32,
}

/// Möller and Trumbore's test, from either side.
fn ray_triangle(&[a, b, c]: &Triangle, origin: Vec3, d: Vec3) -> Option<(f32, Vec3)> {
    let (e1, e2) = (b - a, c - a);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det == 0.0 {
        return None;
    }
    let s = origin - a;
    let u = s.dot(p) / det;
    let q = s.cross(e1);
    let v = d.dot(q) / det;
    let t = e2.dot(q) / det;
    if u < 0.0 || v < 0.0 || u + v > 1.0 || t < 0.0 {
        return None;
    }
    let n = e1.cross(e2).normalize();
    Some((t, if n.dot(d) > 0.0 { -n } else { n }))
}

fn bounds(points: impl Iterator<Item = Vec3>) -> Aabb {
    let (min, max) = points.fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(p), hi.max(p)));
    Aabb { min, max }
}

impl Mesh {
    pub fn new(t: &TriMesh) -> Self {
        let corners = |c: &[u32; 3]| c.map(|i| t.vertices[i as usize]);
        let triangles: Vec<Triangle> = t.triangles.iter().map(corners).collect();
        let mut tree = Bvh::default();
        tree.build(|items| {
            items.clear();
            let each = triangles.iter().zip(0..);
            items.extend(each.map(|(t, i)| (bounds(t.iter().copied()), i)));
        });
        let points = || triangles.iter().flatten().copied();
        Self {
            bounds: match triangles.is_empty() {
                true => Aabb::around(Vec3::ZERO, Vec3::ZERO),
                false => bounds(points()),
            },
            extent: points().map(Vec3::length).fold(0.0, f32::max),
            far: far(t),
            triangles,
            tree,
        }
    }

    pub fn aabb(&self, position: Vec3, rotation: Quat) -> Aabb {
        let (center, half) = (
            (self.bounds.min + self.bounds.max) * 0.5,
            (self.bounds.max - self.bounds.min) * 0.5,
        );
        Aabb::around(position + rotation * center, turned(rotation, half))
    }

    pub fn extent(&self) -> f32 {
        self.extent
    }

    /// How far along a ray in the body's frame it first meets a triangle, and that triangle's normal facing the ray.
    pub fn ray(&self, origin: Vec3, direction: Vec3, max: f32) -> Option<(f32, Vec3)> {
        let mut hit = None;
        self.tree.ray(origin, direction, max, |i, max| {
            match ray_triangle(&self.triangles[i as usize], origin, direction) {
                Some(h) if h.0 <= max => {
                    hit = Some(h);
                    h.0
                }
                _ => max,
            }
        });
        hit
    }

    /// Calls `f` with each triangle `other` touches and their manifold, whose normal points away from the triangle.
    /// `near` is the box around `other`.
    pub(super) fn touch(
        &self,
        (position, rotation): (Vec3, Quat),
        other: &Placed,
        near: Aabb,
        speculative: f32,
        mut f: impl FnMut(u32, Manifold),
    ) {
        let (inv, near) = (rotation.inverse(), near.grow(speculative));
        let (center, half) = ((near.min + near.max) * 0.5, (near.max - near.min) * 0.5);
        let local = Aabb::around(inv * (center - position), turned(inv, half));
        self.tree.query(&local, |_, i| {
            let t = self.triangles[i as usize].map(|v| position + rotation * v);
            let far = |e: usize| {
                let c = self.far[i as usize][e] as usize;
                let corner = || position + rotation * self.triangles[c / 3][c % 3];
                (c != NONE as usize).then(corner)
            };
            let m = triangle(&t, far, other, speculative);
            if m.count > 0 {
                f(i, m);
            }
        });
    }
}

fn far(t: &TriMesh) -> Vec<[u32; 3]> {
    // Note: vertices at the same spot are one, so a mesh split for its UVs still joins up.
    let mut weld = HashMap::new();
    let id: Vec<u32> = (t.vertices.iter())
        .map(|v| {
            let next = weld.len() as u32;
            *weld.entry(v.to_array().map(f32::to_bits)).or_insert(next)
        })
        .collect();
    let id = &id;
    let edge = |(k, &c): (usize, &[u32; 3])| {
        (0..3).map(move |i| {
            let (a, b) = (id[c[i] as usize], id[c[(i + 1) % 3] as usize]);
            (
                (a.min(b) as u64) << 32 | a.max(b) as u64,
                (k * 3 + i) as u32,
            )
        })
    };
    let mut edges = Vec::with_capacity(t.triangles.len() * 3);
    edges.extend(t.triangles.iter().enumerate().flat_map(edge));
    edges.sort_unstable();
    let mut far = vec![[NONE; 3]; t.triangles.len()];
    // Note: the corner after edge `i`'s two is the one off it.
    let corner = |e: u32| e - e % 3 + (e % 3 + 2) % 3;
    for run in edges.chunk_by(|x, y| x.0 == y.0) {
        if let &[(_, x), (_, y)] = run {
            far[x as usize / 3][x as usize % 3] = corner(y);
            far[y as usize / 3][y as usize % 3] = corner(x);
        }
    }
    far
}

/// `far(i)` is the far corner of the triangle across edge `i`, if one is.
fn triangle(
    t: &Triangle,
    far: impl Fn(usize) -> Option<Vec3>,
    other: &Placed,
    speculative: f32,
) -> Manifold {
    let face = (t[1] - t[0]).cross(t[2] - t[0]);
    if face.length_squared() < 1e-12 {
        return Manifold::default();
    }
    let face = face.normalize();
    let m = match other.shape {
        Shape::Ball { radius } => ball(t, other.center, radius, speculative),
        Shape::Capsule {
            half_height,
            radius,
        } => capsule(t, face, segment(other, half_height), radius, speculative),
        Shape::Cuboid { half_extents } => cuboid(t, face, other, half_extents, speculative),
        Shape::Mesh(_) => unreachable!("two meshes never meet, because neither is dynamic"),
    };
    match m.count == 0 || allowed(t, face, far, m.normal) {
        true => m,
        false => face_only(
            t,
            face,
            m.normal.dot(face).signum() * face,
            other,
            speculative,
        ),
    }
}

/// Whether normal `n` may lean over each edge it leans over. It may past the mesh's rim.
/// Across a shared edge it may only where the surface bends away, and no further than the neighbour's normal.
fn allowed(t: &Triangle, face: Vec3, far: impl Fn(usize) -> Option<Vec3>, n: Vec3) -> bool {
    let side = n.dot(face).signum() * face;
    // Note: within 1 degree of the face normal.
    if n.dot(side) > 0.99985 {
        return true;
    }
    (0..3).all(|i| {
        let leans = n.dot(outward(t, face, i).normalize()) > 1e-3;
        let along = (t[(i + 1) % 3] - t[i]).normalize();
        let bends = |v: Vec3| {
            let v = v - t[i];
            let into = (v - along * v.dot(along)).normalize_or_zero();
            into.dot(side) < 0.0 && n.dot(into) <= 1e-3
        };
        !leans || far(i).is_none_or(bends)
    })
}

/// The contact with the face alone, where the other shape is over the triangle.
/// Used in place of a normal that would push across an edge another triangle carries on from.
fn face_only(t: &Triangle, face: Vec3, n: Vec3, other: &Placed, speculative: f32) -> Manifold {
    match other.shape {
        Shape::Ball { radius } => capsule_face(
            t,
            face,
            n,
            (other.center, other.center),
            radius,
            speculative,
        ),
        Shape::Capsule {
            half_height,
            radius,
        } => capsule_face(t, face, n, segment(other, half_height), radius, speculative),
        Shape::Cuboid { half_extents } => cuboid_face(t, face, n, other, half_extents, speculative),
        Shape::Mesh(_) => unreachable!("two meshes never meet, because neither is dynamic"),
    }
}

/// Edge `i`'s normal in the triangle's plane, pointing out of the triangle. Not unit length.
fn outward(t: &Triangle, face: Vec3, i: usize) -> Vec3 {
    (t[(i + 1) % 3] - t[i]).cross(face)
}

/// Whether `x`, in the triangle's plane, is inside it.
fn inside(t: &Triangle, face: Vec3, x: Vec3) -> bool {
    (0..3).all(|i| outward(t, face, i).dot(x - t[i]) <= 0.0)
}

/// From Ericson's Real-Time Collision Detection, 5.1.5.
fn closest_on_triangle(x: Vec3, [a, b, c]: &Triangle) -> Vec3 {
    let (ab, ac, ax) = (*b - *a, *c - *a, x - *a);
    let (d1, d2) = (ab.dot(ax), ac.dot(ax));
    if d1 <= 0.0 && d2 <= 0.0 {
        return *a;
    }
    let bx = x - *b;
    let (d3, d4) = (ab.dot(bx), ac.dot(bx));
    if d3 >= 0.0 && d4 <= d3 {
        return *b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return *a + ab * (d1 / (d1 - d3));
    }
    let cx = x - *c;
    let (d5, d6) = (ab.dot(cx), ac.dot(cx));
    if d6 >= 0.0 && d5 <= d6 {
        return *c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return *a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return *b + (*c - *b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let scale = 1.0 / (va + vb + vc);
    *a + ab * (vb * scale) + ac * (vc * scale)
}

fn ball(t: &Triangle, c: Vec3, r: f32, speculative: f32) -> Manifold {
    let y = closest_on_triangle(c, t);
    let len = (c - y).length();
    let n = if len > 1e-6 { (c - y) / len } else { Vec3::Y };
    let s = len - r;
    let mut m = Manifold::new(n);
    if s < speculative {
        m.push(y + n * 0.5 * s, s);
    }
    m
}

fn capsule(t: &Triangle, face: Vec3, (p, q): (Vec3, Vec3), r: f32, speculative: f32) -> Manifold {
    let (hp, hq) = ((p - t[0]).dot(face), (q - t[0]).dot(face));
    let side = if hp + hq >= 0.0 { face } else { -face };
    let pierces = hp * hq < 0.0 && inside(t, face, p + (q - p) * (hp / (hp - hq)));
    let mut best = (f32::MAX, Vec3::ZERO, Vec3::ZERO);
    let mut keep = |x: Vec3, y: Vec3| {
        let d = (x - y).length_squared();
        if d < best.0 {
            best = (d, x, y);
        }
    };
    for x in [p, q] {
        keep(x, closest_on_triangle(x, t));
    }
    for i in 0..3 {
        let (y, x) = closest_segments(t[i], t[(i + 1) % 3], p, q);
        keep(x, y);
    }
    let (dist, x, y) = (best.0.sqrt(), best.1, best.2);
    if !pierces && dist - r >= speculative {
        return Manifold::default();
    }
    let n = if pierces || dist < 1e-4 {
        side
    } else {
        (x - y) / dist
    };
    if n.dot(side) > 0.95 {
        let m = capsule_face(t, face, side, (p, q), r, speculative);
        if m.count > 0 {
            return m;
        }
    }
    let s = dist - r;
    let mut m = Manifold::new(n);
    m.push(y + n * 0.5 * s, s);
    m
}

/// Clips the capsule's segment to the triangle's face, giving up to two points.
fn capsule_face(
    t: &Triangle,
    face: Vec3,
    n: Vec3,
    (p, q): (Vec3, Vec3),
    r: f32,
    speculative: f32,
) -> Manifold {
    let d = q - p;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for i in 0..3 {
        let o = outward(t, face, i);
        let (at, along) = ((p - t[i]).dot(o), d.dot(o));
        if along.abs() < 1e-9 {
            if at > 0.0 {
                return Manifold::default();
            }
            continue;
        }
        match along > 0.0 {
            true => t1 = t1.min(-at / along),
            false => t0 = t0.max(-at / along),
        }
    }
    if t0 > t1 {
        return Manifold::default();
    }
    let mut m = Manifold::new(n);
    let ends: &[f32] = if (t1 - t0) * d.length() < 1e-4 {
        &[t0]
    } else {
        &[t0, t1]
    };
    for &k in ends {
        let x = p + d * k;
        let height = (x - t[0]).dot(n);
        let s = height - r;
        if s < speculative {
            m.push(x - n * (height - 0.5 * s), s);
        }
    }
    m
}

/// Separating axis test over the triangle's face, the box's 3 faces and the 9 edge pairs, as `boxes` does.
fn cuboid(t: &Triangle, face: Vec3, b: &Placed, h: Vec3, speculative: f32) -> Manifold {
    let u = axes(b.rotation);
    // How far the box is from the triangle along `l`, and `l` turned to point at the box.
    let gap = |l: Vec3| {
        let (c, rb) = (b.center.dot(l), reach(&u, h, l));
        let (lo, hi) = t.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| {
            (lo.min(v.dot(l)), hi.max(v.dot(l)))
        });
        let (up, down) = (c - rb - hi, lo - c - rb);
        if up >= down { (up, l) } else { (down, -l) }
    };
    let tf = gap(face);
    if tf.0 > speculative {
        return Manifold::default();
    }
    let mut bf = (f32::MIN, Vec3::ZERO, 0);
    for (k, &axis) in u.iter().enumerate() {
        let (s, n) = gap(axis);
        if s > speculative {
            return Manifold::default();
        }
        if s > bf.0 {
            bf = (s, n, k);
        }
    }
    let edges = [0, 1, 2].map(|j| t[(j + 1) % 3] - t[j]);
    let mut edge = (f32::MIN, Vec3::ZERO, 0, 0);
    for i in 0..3 {
        for (j, e) in edges.iter().enumerate() {
            let l = u[i].cross(*e);
            let len = l.length();
            if len < 1e-5 * e.length() {
                continue;
            }
            let (s, n) = gap(l / len);
            if s > speculative {
                return Manifold::default();
            }
            if s > edge.0 {
                edge = (s, n, i, j);
            }
        }
    }
    let box_face = bf.0 > 0.98 * tf.0 + 0.5 * SLOP;
    let best = if box_face { bf.0 } else { tf.0 };
    if edge.0 > 0.9 * best + 0.5 * SLOP {
        let (_, n, i, j) = edge;
        let others = (0..3).filter(|&m| m != i);
        let mid = others.fold(b.center, |c, m| c - u[m] * (h[m] * u[m].dot(n).signum()));
        let along = u[i] * h[i];
        let (pt, pb) = closest_segments(t[j], t[(j + 1) % 3], mid - along, mid + along);
        let mut m = Manifold::new(n);
        m.push((pt + pb) * 0.5, (pb - pt).dot(n));
        return m;
    }
    if box_face {
        let (_, n, k) = bf;
        let r = -n;
        let mut poly = Poly::default();
        t.iter().for_each(|&v| poly.push(v));
        for m in [(k + 1) % 3, (k + 2) % 3] {
            let off = b.center.dot(u[m]);
            poly = poly.clip(u[m], off + h[m]).clip(-u[m], h[m] - off);
        }
        return touching(&poly, r, b.center.dot(r) + h[k], speculative).flip();
    }
    cuboid_face(t, face, tf.1, b, h, speculative)
}

/// The points of `poly` within `speculative` above height `top` along `n`, cut to 4.
fn touching(poly: &Poly, n: Vec3, top: f32, speculative: f32) -> Manifold {
    let mut found = [(Vec3::ZERO, 0.0); 8];
    let mut count = 0;
    for &x in &poly.points[..poly.len] {
        let s = x.dot(n) - top;
        if s < speculative {
            found[count] = (x - n * 0.5 * s, s);
            count += 1;
        }
    }
    reduce(&found[..count], n)
}

/// Clips the box face that most faces the triangle to the triangle's edges.
fn cuboid_face(
    t: &Triangle,
    face: Vec3,
    n: Vec3,
    b: &Placed,
    h: Vec3,
    speculative: f32,
) -> Manifold {
    let u = axes(b.rotation);
    let j = max_axis(Vec3::from_array(u.map(|x| x.dot(n).abs())));
    let center = b.center - u[j] * (h[j] * u[j].dot(n).signum());
    let (e1, e2) = (
        u[(j + 1) % 3] * h[(j + 1) % 3],
        u[(j + 2) % 3] * h[(j + 2) % 3],
    );
    let mut poly = Poly::default();
    for x in [
        center + e1 + e2,
        center - e1 + e2,
        center - e1 - e2,
        center + e1 - e2,
    ] {
        poly.push(x);
    }
    for i in 0..3 {
        let o = outward(t, face, i);
        poly = poly.clip(o, o.dot(t[i]));
    }
    touching(&poly, n, t[0].dot(n), speculative)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No neighbours, so any normal is allowed.
    const RIM: fn(usize) -> Option<Vec3> = |_| None;

    /// A square of two triangles, `half` wide, at height 0.
    fn square(half: f32) -> [Triangle; 2] {
        let (a, b) = (Vec3::new(-half, 0.0, -half), Vec3::new(half, 0.0, -half));
        let (c, d) = (Vec3::new(half, 0.0, half), Vec3::new(-half, 0.0, half));
        [[a, d, c], [a, c, b]]
    }

    fn placed(shape: Shape, center: Vec3, rotation: Quat) -> Placed {
        Placed {
            shape,
            center,
            rotation,
        }
    }

    #[test]
    fn a_box_over_a_seam_touches_at_four_corners_in_all() {
        let cube = Shape::Cuboid {
            half_extents: Vec3::splat(0.5),
        };
        let b = placed(cube, Vec3::new(0.0, 0.49, 0.0), Quat::from_rotation_y(0.3));
        let ms = square(2.0).map(|t| triangle(&t, RIM, &b, 0.02));
        let points: Vec<_> = ms.iter().flat_map(|m| m.points().to_vec()).collect();
        // Note: the seam cuts the box's face, so each triangle clips its own part of it.
        assert!(points.len() >= 4, "{} points", points.len());
        for m in &ms {
            assert!((m.normal - Vec3::Y).length() < 1e-4 || m.count == 0);
        }
        for (at, s) in points {
            assert!((s + 0.01).abs() < 1e-4, "separation {s}");
            assert!(at.y.abs() < 0.01 && at.x.abs() < 0.75 && at.z.abs() < 0.75);
        }
    }

    #[test]
    fn a_ball_and_a_lying_capsule_rest_on_a_triangle() {
        let [t, _] = square(2.0);
        let ball = placed(
            Shape::Ball { radius: 0.5 },
            Vec3::new(-0.5, 0.45, 0.5),
            Quat::IDENTITY,
        );
        let m = triangle(&t, RIM, &ball, 0.02);
        assert_eq!(m.count, 1);
        assert!((m.normal - Vec3::Y).length() < 1e-5 && (m.points[0].1 + 0.05).abs() < 1e-5);
        let lying = Shape::Capsule {
            half_height: 0.3,
            radius: 0.25,
        };
        let turn = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let capsule = placed(lying, Vec3::new(-0.8, 0.24, 1.0), turn);
        let m = triangle(&t, RIM, &capsule, 0.02);
        assert_eq!(m.count, 2);
        assert!(m.points().iter().all(|p| (p.1 + 0.01).abs() < 1e-4));
        // Note: the triangle is beneath the capsule from either side.
        let below = placed(capsule.shape.clone(), Vec3::new(-0.8, -0.24, 1.0), turn);
        assert!((triangle(&t, RIM, &below, 0.02).normal + Vec3::Y).length() < 1e-5);
    }

    #[test]
    fn a_box_balanced_on_an_edge_touches_along_it() {
        let [t, _] = square(2.0);
        let cube = Shape::Cuboid {
            half_extents: Vec3::splat(0.5),
        };
        let tilt = Quat::from_rotation_y(0.4) * Quat::from_rotation_x(std::f32::consts::FRAC_PI_4);
        let height = 0.5 * std::f32::consts::SQRT_2 - 0.01;
        let b = placed(cube, Vec3::new(-1.0, height, 1.0), tilt);
        let m = triangle(&t, RIM, &b, 0.02);
        assert!(
            m.count >= 1 && m.normal.y > 0.99,
            "{} {}",
            m.count,
            m.normal
        );
        assert!(m.points().iter().all(|p| (p.1 + 0.01).abs() < 1e-3));
    }
}
