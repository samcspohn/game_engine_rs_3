//! Contact points between two placed shapes.

use glam::{Mat3, Quat, Vec3};

use super::SLOP;
use crate::backend::Shape;

#[derive(Clone)]
pub(super) struct Placed {
    pub shape: Shape,
    pub center: Vec3,
    pub rotation: Quat,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Manifold {
    /// Points from the first shape to the second.
    pub normal: Vec3,
    /// Each point is midway between the surfaces, with the gap between them. Overlap is a negative gap.
    pub points: [(Vec3, f32); 4],
    pub count: usize,
}

impl Manifold {
    pub fn new(normal: Vec3) -> Self {
        Self {
            normal,
            ..Self::default()
        }
    }

    pub fn push(&mut self, at: Vec3, separation: f32) {
        if self.count < 4 {
            self.points[self.count] = (at, separation);
            self.count += 1;
        }
    }

    pub fn flip(mut self) -> Self {
        self.normal = -self.normal;
        self
    }

    pub fn points(&self) -> &[(Vec3, f32)] {
        &self.points[..self.count]
    }
}

fn rank(s: &Shape) -> u8 {
    match s {
        Shape::Ball { .. } => 0,
        Shape::Capsule { .. } => 1,
        Shape::Cuboid { .. } => 2,
        Shape::Mesh(_) => unreachable!("a mesh is tested one triangle at a time"),
    }
}

/// Note: only points with a gap under `speculative` are kept.
pub(super) fn collide(a: &Placed, b: &Placed, speculative: f32) -> Manifold {
    use Shape::*;
    if rank(&a.shape) > rank(&b.shape) {
        return collide(b, a, speculative).flip();
    }
    match (&a.shape, &b.shape) {
        (&Ball { radius: ra }, &Ball { radius: rb }) => {
            spheres(a.center, ra, b.center, rb, speculative)
        }
        (
            &Ball { radius: ra },
            &Capsule {
                half_height,
                radius: rb,
            },
        ) => {
            let (p, q) = segment(b, half_height);
            spheres(
                a.center,
                ra,
                closest_on_segment(p, q, a.center),
                rb,
                speculative,
            )
        }
        (&Ball { radius }, &Cuboid { half_extents }) => {
            ball_box(a.center, radius, b, half_extents, speculative)
        }
        (
            &Capsule {
                half_height: ha,
                radius: ra,
            },
            &Capsule {
                half_height: hb,
                radius: rb,
            },
        ) => capsules(segment(a, ha), ra, segment(b, hb), rb, speculative),
        (
            &Capsule {
                half_height,
                radius,
            },
            &Cuboid { half_extents },
        ) => capsule_box(
            segment(a, half_height),
            radius,
            b,
            half_extents,
            speculative,
        ),
        (&Cuboid { half_extents: ha }, &Cuboid { half_extents: hb }) => {
            boxes(a, ha, b, hb, speculative)
        }
        _ => unreachable!("pairs are sorted by rank"),
    }
}

pub(super) fn segment(p: &Placed, half_height: f32) -> (Vec3, Vec3) {
    let axis = p.rotation * Vec3::Y * half_height;
    (p.center - axis, p.center + axis)
}

fn closest_on_segment(p: Vec3, q: Vec3, x: Vec3) -> Vec3 {
    let d = q - p;
    let len = d.length_squared();
    if len < 1e-12 {
        return p;
    }
    p + d * ((x - p).dot(d) / len).clamp(0.0, 1.0)
}

/// The closest pair of points between segments `p1 q1` and `p2 q2`.
pub(super) fn closest_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    const EPS: f32 = 1e-12;
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (a, e, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    let (s, t) = if a <= EPS && e <= EPS {
        (0.0, 0.0)
    } else if a <= EPS {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= EPS {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let s = if denom > EPS {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t = (b * s + f) / e;
            if t < 0.0 {
                ((-c / a).clamp(0.0, 1.0), 0.0)
            } else if t > 1.0 {
                (((b - c) / a).clamp(0.0, 1.0), 1.0)
            } else {
                (s, t)
            }
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

pub(super) fn max_axis(v: Vec3) -> usize {
    if v.x >= v.y && v.x >= v.z {
        0
    } else if v.y >= v.z {
        1
    } else {
        2
    }
}

fn unit(k: usize, sign: f32) -> Vec3 {
    let mut v = Vec3::ZERO;
    v[k] = sign;
    v
}

fn spheres(ca: Vec3, ra: f32, cb: Vec3, rb: f32, speculative: f32) -> Manifold {
    let d = cb - ca;
    let len = d.length();
    let separation = len - ra - rb;
    let normal = if len > 1e-6 { d / len } else { Vec3::Y };
    let mut m = Manifold::new(normal);
    if separation < speculative {
        m.push(ca + normal * (ra + 0.5 * separation), separation);
    }
    m
}

/// Note: side-by-side capsules get two points so they don't rock.
fn capsules(
    (p1, q1): (Vec3, Vec3),
    ra: f32,
    (p2, q2): (Vec3, Vec3),
    rb: f32,
    speculative: f32,
) -> Manifold {
    let (d1, d2) = (q1 - p1, q2 - p2);
    let len = d1.length_squared();
    let parallel = d1.cross(d2).length_squared() < 1e-4 * len * d2.length_squared();
    if parallel && len > 1e-12 {
        let along = |x: Vec3| (x - p1).dot(d1) / len;
        let (t0, t1) = (along(p2), along(q2));
        let (lo, hi) = (t0.min(t1).max(0.0), t0.max(t1).min(1.0));
        if lo < hi {
            let mid = p1 + d1 * (0.5 * (lo + hi));
            let mut m = Manifold::new(
                spheres(mid, ra, closest_on_segment(p2, q2, mid), rb, f32::MAX).normal,
            );
            for t in [lo, hi] {
                let pa = p1 + d1 * t;
                let one = spheres(pa, ra, closest_on_segment(p2, q2, pa), rb, speculative);
                if let Some(&(at, s)) = one.points().first() {
                    m.push(at, s);
                }
            }
            return m;
        }
    }
    let (pa, pb) = closest_segments(p1, q1, p2, q2);
    spheres(pa, ra, pb, rb, speculative)
}

fn ball_box(c: Vec3, r: f32, b: &Placed, h: Vec3, speculative: f32) -> Manifold {
    let q = b.rotation.inverse() * (c - b.center);
    let clamped = q.clamp(-h, h);
    let (n, surface, separation) = if q != clamped {
        let d = q - clamped;
        let len = d.length();
        (d / len, clamped, len - r)
    } else {
        let gap = h - q.abs();
        let k = max_axis(-gap);
        let n = unit(k, 1f32.copysign(q[k]));
        let mut surface = q;
        surface[k] = h[k] * n[k];
        (n, surface, -gap[k] - r)
    };
    let mut m = Manifold::new(-(b.rotation * n));
    if separation < speculative {
        m.push(
            b.center + b.rotation * (surface + n * 0.5 * separation),
            separation,
        );
    }
    m
}

fn capsule_box(seg: (Vec3, Vec3), r: f32, b: &Placed, h: Vec3, speculative: f32) -> Manifold {
    let inv = b.rotation.inverse();
    let (p, q) = (inv * (seg.0 - b.center), inv * (seg.1 - b.center));
    let local = capsule_box_local(p, q, r, h, speculative);
    let mut m = Manifold::new(-(b.rotation * local.normal));
    for &(at, s) in local.points() {
        m.push(b.center + b.rotation * at, s);
    }
    m
}

/// The minimum of a convex function on `[0, 1]`.
fn golden_min(f: impl Fn(f32) -> f32) -> f32 {
    const G: f32 = 0.618_034;
    let (mut a, mut b) = (0.0f32, 1.0f32);
    let (mut c, mut d) = (b - G * (b - a), a + G * (b - a));
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..24 {
        if fc < fd {
            (b, d, fd) = (d, c, fc);
            c = b - G * (b - a);
            fc = f(c);
        } else {
            (a, c, fc) = (c, d, fd);
            d = a + G * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

/// In the box's frame, with the normal pointing from the box to the capsule.
fn capsule_box_local(p: Vec3, q: Vec3, r: f32, h: Vec3, speculative: f32) -> Manifold {
    let gap = |t: f32| {
        let x = p.lerp(q, t);
        (x - x.clamp(-h, h)).length_squared()
    };
    let x = p.lerp(q, golden_min(gap));
    let y = x.clamp(-h, h);
    let dist = (x - y).length();
    if dist > 1e-4 {
        if dist - r >= speculative {
            return Manifold::default();
        }
        let n = (x - y) / dist;
        let k = max_axis(n.abs());
        if n[k].abs() > 0.95 {
            let m = capsule_face(p, q, r, h, k, n[k].signum(), speculative);
            if m.count > 0 {
                return m;
            }
        }
        let mut m = Manifold::new(n);
        let s = dist - r;
        m.push(y + n * 0.5 * s, s);
        return m;
    }
    // The segment itself is inside the box, so the separating axes give the shallowest way out.
    let d = q - p;
    let mut face = (f32::MIN, 0, 1.0);
    for k in 0..3 {
        let above = p[k].min(q[k]) - h[k];
        let below = -h[k] - p[k].max(q[k]);
        let (s, sign) = if above >= below {
            (above, 1.0)
        } else {
            (below, -1.0)
        };
        if s - r > face.0 {
            face = (s - r, k, sign);
        }
    }
    let mut edge = (f32::MIN, 0, Vec3::ZERO);
    for k in 0..3 {
        let n = d.cross(unit(k, 1.0));
        if n.length_squared() < 1e-6 * d.length_squared() {
            continue;
        }
        let n = n.normalize();
        let s = p.dot(n);
        let sep = s.abs() - h.dot(n.abs()) - r;
        if sep > edge.0 {
            edge = (sep, k, n * s.signum());
        }
    }
    if edge.0 > 0.9 * face.0 + 0.5 * SLOP {
        let (_, k, n) = edge;
        let mut center = h * n.signum();
        center[k] = 0.0;
        let along = unit(k, h[k]);
        let (a, b) = closest_segments(p, q, center - along, center + along);
        let s = (a - b).dot(n) - r;
        let mut m = Manifold::new(n);
        m.push(b + n * 0.5 * s, s);
        return m;
    }
    let (s, k, sign) = face;
    let m = capsule_face(p, q, r, h, k, sign, speculative);
    if m.count > 0 {
        return m;
    }
    let mut m = Manifold::new(unit(k, sign));
    m.push(x, s);
    m
}

/// Clips the capsule's segment to face `k` of the box, giving up to two points.
fn capsule_face(
    p: Vec3,
    q: Vec3,
    r: f32,
    h: Vec3,
    k: usize,
    sign: f32,
    speculative: f32,
) -> Manifold {
    let d = q - p;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for m in (0..3).filter(|&m| m != k) {
        if d[m].abs() < 1e-9 {
            if p[m].abs() > h[m] {
                return Manifold::default();
            }
            continue;
        }
        let (a, b) = ((-h[m] - p[m]) / d[m], (h[m] - p[m]) / d[m]);
        (t0, t1) = (t0.max(a.min(b)), t1.min(a.max(b)));
    }
    if t0 > t1 {
        return Manifold::default();
    }
    let n = unit(k, sign);
    let mut m = Manifold::new(n);
    let ends: &[f32] = if t1 - t0 < 1e-4 { &[t0] } else { &[t0, t1] };
    for &t in ends {
        let x = p + d * t;
        let s = sign * x[k] - h[k] - r;
        if s < speculative {
            let mut at = x;
            at[k] = sign * h[k];
            m.push(at + n * 0.5 * s, s);
        }
    }
    m
}

pub(super) type Axes = [Vec3; 3];

pub(super) fn axes(q: Quat) -> Axes {
    let m = Mat3::from_quat(q);
    [m.x_axis, m.y_axis, m.z_axis]
}

/// How far a box reaches along `n` from its center.
pub(super) fn reach(u: &Axes, h: Vec3, n: Vec3) -> f32 {
    h.x * u[0].dot(n).abs() + h.y * u[1].dot(n).abs() + h.z * u[2].dot(n).abs()
}

/// Separating axis test over the 15 axes, then a face clip or an edge pair.
fn boxes(a: &Placed, ha: Vec3, b: &Placed, hb: Vec3, speculative: f32) -> Manifold {
    let pair = BoxPair {
        qa: a.rotation,
        qb: b.rotation,
        d: b.center - a.center,
        ha,
        hb,
        speculative,
    };
    box_contact(a, ha, b, hb, speculative, box_sat(&pair))
}

/// Two boxes' turns, the offset from A's center to B's, their half sizes and the speculative gap.
#[derive(Clone, Copy)]
pub(super) struct BoxPair {
    pub qa: Quat,
    pub qb: Quat,
    pub d: Vec3,
    pub ha: Vec3,
    pub hb: Vec3,
    pub speculative: f32,
}

/// Whether an axis keeps two boxes apart, and if not each box's deepest face and the deepest edge pair.
/// Each comes with its separation.
#[derive(Clone, Copy)]
pub(super) struct Sat {
    pub apart: bool,
    pub fa: (f32, usize),
    pub fb: (f32, usize),
    pub edge: (f32, usize, usize),
}

impl Sat {
    const APART: Sat = Sat {
        apart: true,
        fa: (0.0, 0),
        fb: (0.0, 0),
        edge: (0.0, 0, 0),
    };
}

/// The separating axis test of one box pair. `separate` runs the same test on many at once.
/// Note: the axes are tested in A's frame from one relative rotation, as in Gottschalk's OBB test.
pub(super) fn box_sat(p: &BoxPair) -> Sat {
    let (ua, ub, ha, hb, speculative) = (axes(p.qa), axes(p.qb), p.ha, p.hb, p.speculative);
    let r: [Vec3; 3] = ua.map(|u| Vec3::new(u.dot(ub[0]), u.dot(ub[1]), u.dot(ub[2])));
    let abs = r.map(Vec3::abs);
    let t = Vec3::from_array(ua.map(|u| u.dot(p.d)));
    let column = |j: usize| Vec3::new(r[0][j], r[1][j], r[2][j]);
    let abs_column = |j: usize| Vec3::new(abs[0][j], abs[1][j], abs[2][j]);
    let mut fa = (f32::MIN, 0);
    let mut fb = (f32::MIN, 0);
    for i in 0..3 {
        let s = t[i].abs() - ha[i] - hb.dot(abs[i]);
        if s > speculative {
            return Sat::APART;
        }
        if s > fa.0 {
            fa = (s, i);
        }
        let s = t.dot(column(i)).abs() - hb[i] - ha.dot(abs_column(i));
        if s > speculative {
            return Sat::APART;
        }
        if s > fb.0 {
            fb = (s, i);
        }
    }
    let mut edge = (f32::MIN, 0, 0);
    for i in 0..3 {
        let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
        for j in 0..3 {
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
            // Note: not from 1 - r², which cancels to noise when the edges are near parallel.
            let len = (r[i1][j] * r[i1][j] + r[i2][j] * r[i2][j]).sqrt();
            if len < 1e-5 {
                continue;
            }
            let along = (t[i2] * r[i1][j] - t[i1] * r[i2][j]).abs();
            let reach_a = ha[i1] * abs[i2][j] + ha[i2] * abs[i1][j];
            let reach_b = hb[j1] * abs[i][j2] + hb[j2] * abs[i][j1];
            let s = (along - reach_a - reach_b) / len;
            if s > speculative {
                return Sat::APART;
            }
            if s > edge.0 {
                edge = (s, i, j);
            }
        }
    }
    Sat {
        apart: false,
        fa,
        fb,
        edge,
    }
}

/// The points of two boxes after their separating axis test.
pub(super) fn box_contact(
    a: &Placed,
    ha: Vec3,
    b: &Placed,
    hb: Vec3,
    speculative: f32,
    Sat {
        apart,
        fa,
        fb,
        edge,
    }: Sat,
) -> Manifold {
    if apart {
        return Manifold::default();
    }
    let (ua, ub) = (axes(a.rotation), axes(b.rotation));
    // Faces win near-ties, so a resting box keeps the same contact type from step to step.
    let b_face = fb.0 > 0.98 * fa.0 + 0.5 * SLOP;
    let face = if b_face { fb.0 } else { fa.0 };
    if edge.0 > 0.9 * face + 0.5 * SLOP {
        let (_, i, j) = edge;
        let n = ua[i].cross(ub[j]).normalize();
        return box_edges(a, &ua, ha, i, b, &ub, hb, j, n);
    }
    if b_face {
        box_face(b, &ub, hb, fb.1, a, &ua, ha, speculative).flip()
    } else {
        box_face(a, &ua, ha, fa.1, b, &ub, hb, speculative)
    }
}

#[allow(clippy::too_many_arguments)]
fn box_edges(
    a: &Placed,
    ua: &Axes,
    ha: Vec3,
    i: usize,
    b: &Placed,
    ub: &Axes,
    hb: Vec3,
    j: usize,
    n: Vec3,
) -> Manifold {
    let n = if (b.center - a.center).dot(n) < 0.0 {
        -n
    } else {
        n
    };
    let support = |c: Vec3, u: &Axes, h: Vec3, skip: usize, dir: Vec3| {
        (0..3)
            .filter(|&m| m != skip)
            .fold(c, |p, m| p + u[m] * (h[m] * u[m].dot(dir).signum()))
    };
    let ca = support(a.center, ua, ha, i, n);
    let cb = support(b.center, ub, hb, j, -n);
    let (ea, eb) = (ua[i] * ha[i], ub[j] * hb[j]);
    let (pa, pb) = closest_segments(ca - ea, ca + ea, cb - eb, cb + eb);
    let mut m = Manifold::new(n);
    m.push((pa + pb) * 0.5, (pb - pa).dot(n));
    m
}

/// Up to 8 points, which is what clipping a quad by 4 planes can give.
#[derive(Clone, Copy, Default)]
pub(super) struct Poly {
    pub points: [Vec3; 8],
    pub len: usize,
}

impl Poly {
    pub fn push(&mut self, p: Vec3) {
        if self.len < 8 {
            self.points[self.len] = p;
            self.len += 1;
        }
    }

    /// Keeps the part where `x · u <= offset`.
    pub fn clip(&self, u: Vec3, offset: f32) -> Poly {
        let mut out = Poly::default();
        for i in 0..self.len {
            let (a, b) = (self.points[i], self.points[(i + 1) % self.len]);
            let (da, db) = (a.dot(u) - offset, b.dot(u) - offset);
            if da <= 0.0 {
                out.push(a);
            }
            if (da <= 0.0) != (db <= 0.0) {
                out.push(a + (b - a) * (da / (da - db)));
            }
        }
        out
    }
}

/// Clips the incident box's face to reference face `k`. The normal points from the reference box.
#[allow(clippy::too_many_arguments)]
fn box_face(
    rp: &Placed,
    ur: &Axes,
    hr: Vec3,
    k: usize,
    ip: &Placed,
    ui: &Axes,
    hi: Vec3,
    speculative: f32,
) -> Manifold {
    let n = if (ip.center - rp.center).dot(ur[k]) < 0.0 {
        -ur[k]
    } else {
        ur[k]
    };
    let j = max_axis(Vec3::from_array(ui.map(|u| u.dot(n).abs())));
    let face = ip.center - ui[j] * (hi[j] * ui[j].dot(n).signum());
    let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
    let (e1, e2) = (ui[j1] * hi[j1], ui[j2] * hi[j2]);
    let mut poly = Poly::default();
    for p in [
        face + e1 + e2,
        face - e1 + e2,
        face - e1 - e2,
        face + e1 - e2,
    ] {
        poly.push(p);
    }
    for m in [(k + 1) % 3, (k + 2) % 3] {
        let off = rp.center.dot(ur[m]);
        poly = poly.clip(ur[m], off + hr[m]).clip(-ur[m], hr[m] - off);
    }
    let top = rp.center.dot(n) + hr[k];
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

/// Keeps the deepest point and the three that span the largest area with it.
pub(super) fn reduce(found: &[(Vec3, f32)], n: Vec3) -> Manifold {
    let mut m = Manifold::new(n);
    if found.len() <= 4 {
        for &(at, s) in found {
            m.push(at, s);
        }
        return m;
    }
    let best = |score: &dyn Fn(Vec3) -> f32| {
        let i = (0..found.len()).max_by(|&x, &y| score(found[x].0).total_cmp(&score(found[y].0)));
        i.unwrap()
    };
    let i0 = (0..found.len())
        .min_by(|&x, &y| found[x].1.total_cmp(&found[y].1))
        .unwrap();
    let p0 = found[i0].0;
    let i1 = best(&|x| (x - p0).length_squared());
    let p1 = found[i1].0;
    let area = |x: Vec3| (p1 - p0).cross(x - p0).dot(n);
    let i2 = best(&|x| area(x).abs());
    let side = area(found[i2].0).signum();
    let i3 = best(&|x| -side * area(x));
    for i in [i0, i1, i2] {
        m.push(found[i].0, found[i].1);
    }
    if -side * area(found[i3].0) > 0.0 {
        m.push(found[i3].0, found[i3].1);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(center: Vec3, rotation: Quat, h: f32) -> Placed {
        let shape = Shape::Cuboid {
            half_extents: Vec3::splat(h),
        };
        Placed {
            shape,
            center,
            rotation,
        }
    }

    #[test]
    fn a_box_resting_on_a_box_touches_at_four_corners() {
        let ground = cube(Vec3::ZERO, Quat::IDENTITY, 1.0);
        let top = cube(Vec3::new(0.0, 1.49, 0.0), Quat::IDENTITY, 0.5);
        let m = collide(&ground, &top, 0.02);
        assert_eq!(m.count, 4);
        assert!((m.normal - Vec3::Y).length() < 1e-5);
        for &(at, s) in m.points() {
            assert!((s + 0.01).abs() < 1e-4, "separation {s}");
            assert!((at.y - 0.995).abs() < 1e-4);
        }
    }

    #[test]
    fn turned_boxes_resting_on_each_other_touch_at_four_corners() {
        for k in 0..200 {
            let axis = Vec3::new(1.0, 2.0 + k as f32 * 0.01, 3.0).normalize();
            let turn = Quat::from_axis_angle(axis, 0.1 + k as f32 * 0.03);
            let ground = cube(Vec3::ZERO, turn, 0.5);
            let top = cube(turn * Vec3::new(0.0, 0.99, 0.0), turn, 0.5);
            let m = collide(&ground, &top, 0.02);
            assert_eq!(m.count, 4, "turn {k}");
            assert!((m.normal - turn * Vec3::Y).length() < 1e-3, "turn {k}");
        }
    }

    #[test]
    fn crossed_edges_touch_at_one_point() {
        let tilt = Quat::from_rotation_x(std::f32::consts::FRAC_PI_4);
        let a = cube(Vec3::ZERO, tilt, 0.5);
        let b = cube(
            Vec3::new(0.0, 1.4, 0.0),
            Quat::from_rotation_y(1.0) * tilt,
            0.5,
        );
        let m = collide(&a, &b, 0.02);
        assert_eq!(m.count, 1);
        assert!(m.normal.y > 0.9);
        let expected = 1.4 - 2.0 * 0.5 * std::f32::consts::SQRT_2;
        assert!((m.points[0].1 - expected).abs() < 1e-3);
    }

    #[test]
    fn a_capsule_lying_on_a_box_gets_two_points_and_spheres_get_one() {
        let ground = cube(Vec3::ZERO, Quat::IDENTITY, 1.0);
        let lying = Placed {
            shape: Shape::Capsule {
                half_height: 0.5,
                radius: 0.25,
            },
            center: Vec3::new(0.0, 1.24, 0.0),
            rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
        };
        let m = collide(&lying, &ground, 0.02);
        assert_eq!(m.count, 2);
        assert!((m.normal + Vec3::Y).length() < 1e-4);
        assert!(m.points().iter().all(|p| (p.1 + 0.01).abs() < 1e-4));
        let ball = |y| Placed {
            shape: Shape::Ball { radius: 0.5 },
            center: Vec3::new(0.0, y, 0.0),
            rotation: Quat::IDENTITY,
        };
        let m = collide(&ball(0.0), &ball(0.9), 0.02);
        assert_eq!(m.count, 1);
        assert!((m.points[0].1 + 0.1).abs() < 1e-5);
        assert_eq!(collide(&ball(0.0), &ball(1.1), 0.02).count, 0);
    }
}
