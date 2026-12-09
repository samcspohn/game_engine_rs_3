//! Soft contacts solved over substeps, after Box2D v3. See docs/notes/physics.md.

use std::f32::consts::PI;
use std::ops::Range;

use glam::{Mat3, Quat, Vec3};

use super::contacts::Contacts;
use super::{Body, Contact, SLOP};
use crate::backend::BodyKind;
use crate::par::{self, Shared};

const SUBSTEPS: u32 = 4;
const CONTACT_HERTZ: f32 = 30.0;
const DAMPING_RATIO: f32 = 10.0;
/// The fastest an overlap is pushed apart, in m/s.
const PUSH_OUT: f32 = 3.0;
pub(super) const RESTITUTION_THRESHOLD: f32 = 1.0;
const MAX_ROTATION: f32 = 0.25 * PI;
/// Constraints that didn't get one of these colors are solved on one thread.
const MAX_COLORS: usize = 64;

#[derive(Clone, Copy)]
struct Soft {
    bias_rate: f32,
    mass_scale: f32,
    impulse_scale: f32,
}

impl Soft {
    fn new(hertz: f32, zeta: f32, h: f32) -> Self {
        let omega = 2.0 * PI * hertz;
        let a1 = 2.0 * zeta + h * omega;
        let a2 = h * omega * a1;
        let a3 = 1.0 / (1.0 + a2);
        Self {
            bias_rate: omega / a1,
            mass_scale: a2 * a3,
            impulse_scale: a3,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Vel {
    v: Vec3,
    w: Vec3,
}

/// Note: `dp` and `dq` are the motion since the step began.
#[derive(Clone, Copy)]
struct Motion {
    dp: Vec3,
    dq: Quat,
    gravity: bool,
    moves: bool,
    linear_damping: f32,
    angular_damping: f32,
}

/// One direction of one contact point, with its Jacobian and inertia terms worked out once per step.
#[derive(Clone, Copy, Default)]
struct Row {
    ja: Vec3,
    jb: Vec3,
    ka: Vec3,
    kb: Vec3,
    mass: f32,
    impulse: f32,
}

impl Row {
    fn new(
        ra: Vec3,
        rb: Vec3,
        dir: Vec3,
        ends: &Ends,
        inertia: (Mat3, Mat3),
        impulse: f32,
    ) -> Self {
        let (ja, jb) = (ra.cross(dir), rb.cross(dir));
        let (ka, kb) = (inertia.0 * ja, inertia.1 * jb);
        let k = ends.ma + ends.mb + ja.dot(ka) + jb.dot(kb);
        let mass = if k > 0.0 { 1.0 / k } else { 0.0 };
        Self {
            ja,
            jb,
            ka,
            kb,
            mass,
            impulse,
        }
    }

    /// A row on the bodies' turning about `dir` alone. It is solved with a zero direction.
    fn turning(dir: Vec3, inertia: (Mat3, Mat3), impulse: f32) -> Self {
        let (ka, kb) = (inertia.0 * dir, inertia.1 * dir);
        let k = dir.dot(ka + kb);
        let mass = if k > 0.0 { 1.0 / k } else { 0.0 };
        Self {
            ja: dir,
            jb: dir,
            ka,
            kb,
            mass,
            impulse,
        }
    }

    fn speed(&self, dir: Vec3, a: &Vel, b: &Vel) -> f32 {
        dir.dot(b.v - a.v) + self.jb.dot(b.w) - self.ja.dot(a.w)
    }

    fn apply(&self, dir: Vec3, impulse: f32, ends: &Ends, a: &mut Vel, b: &mut Vel) {
        a.v -= dir * (impulse * ends.ma);
        a.w -= self.ka * impulse;
        b.v += dir * (impulse * ends.mb);
        b.w += self.kb * impulse;
    }
}

struct Ends {
    ma: f32,
    mb: f32,
}

#[derive(Clone, Copy, Default)]
struct Point {
    ra: Vec3,
    rb: Vec3,
    /// The gap at the start of the step, less the anchors' part of it.
    adjusted: f32,
    normal: Row,
    tangent: [Row; 2],
    max_normal_impulse: f32,
    relative_velocity: f32,
}

struct Constraint {
    a: usize,
    b: usize,
    ma: f32,
    mb: f32,
    normal: Vec3,
    tangents: [Vec3; 2],
    friction: f32,
    restitution: f32,
    rolling: f32,
    /// Against the bodies turning about each tangent.
    roll: [Row; 2],
    soft: Soft,
    points: [Point; 4],
    count: usize,
}

impl Constraint {
    fn load(&self, vel: &Shared<Vel>) -> (Vel, Vel) {
        // SAFETY: only this constraint writes its moving ends during a color.
        unsafe { (vel.read(self.a), vel.read(self.b)) }
    }

    /// Note: a fixed end is skipped, because every thread reads it.
    fn store(&self, vel: &Shared<Vel>, a: Vel, b: Vel) {
        // SAFETY: a color never holds two constraints on the same moving body.
        unsafe {
            if self.ma > 0.0 {
                vel.write(self.a, a);
            }
            if self.mb > 0.0 {
                vel.write(self.b, b);
            }
        }
    }

    fn ends(&self) -> Ends {
        Ends {
            ma: self.ma,
            mb: self.mb,
        }
    }
}

/// Moves every body in `awake` through one step of `dt`, and stores each contact's impulses for the next.
/// Buffers kept from step to step so they aren't reallocated.
#[derive(Default)]
pub(super) struct Scratch {
    constraints: Vec<Constraint>,
}

pub(super) fn solve(
    scratch: &mut Scratch,
    bodies: &mut [Body],
    awake: &[u32],
    contacts: &mut Contacts,
    gravity: Vec3,
    dt: f32,
) {
    let h = dt / SUBSTEPS as f32;
    // Index 0 stands in for every body that doesn't move this step.
    let mut slot = vec![0usize; bodies.len()];
    for (k, &i) in awake.iter().enumerate() {
        slot[i as usize] = k + 1;
    }
    let n = awake.len() + 1;
    let still = Motion {
        dp: Vec3::ZERO,
        dq: Quat::IDENTITY,
        gravity: false,
        moves: false,
        linear_damping: 1.0,
        angular_damping: 1.0,
    };
    let body = |k: usize| (k > 0).then(|| &bodies[awake[k - 1] as usize]);
    let mut vel = par::fill(n, par::BODIES, |k| {
        body(k).map_or(Vel::default(), |b| Vel {
            v: b.velocity,
            w: b.spin,
        })
    });
    let mut motion = par::fill(n, par::BODIES, |k| {
        body(k).map_or(still, |b| Motion {
            gravity: b.kind == BodyKind::Dynamic && b.inv_mass > 0.0,
            moves: true,
            linear_damping: 1.0 / (1.0 + h * b.linear_damping),
            angular_damping: 1.0 / (1.0 + h * b.angular_damping),
            ..still
        })
    });
    let inv_mass = par::fill(n, par::BODIES, |k| body(k).map_or(0.0, |b| b.inv_mass));
    let inv_i = par::fill(n, par::BODIES, |k| {
        body(k).map_or(Mat3::ZERO, |b| {
            let r = Mat3::from_quat(b.rotation);
            r * Mat3::from_diagonal(b.inv_inertia) * r.transpose()
        })
    });
    let hertz = CONTACT_HERTZ.min(0.25 / h);
    let soft = Soft::new(hertz, DAMPING_RATIO, h);
    let fixed_soft = Soft::new(2.0 * hertz, DAMPING_RATIO, h);
    let (order, colors) = color(contacts, &slot, &inv_mass);
    let cs = &mut scratch.constraints;
    par::fill_into(cs, order.len(), par::CONSTRAINTS, |k| {
        let c = contacts.get(order[k] as usize);
        let (a, b) = (slot[c.a as usize], slot[c.b as usize]);
        let ends = Ends {
            ma: inv_mass[a],
            mb: inv_mass[b],
        };
        let one_moves = ends.ma == 0.0 || ends.mb == 0.0;
        let at = (bodies[c.a as usize].position, bodies[c.b as usize].position);
        let soft = if one_moves { fixed_soft } else { soft };
        prepare(c, a, b, at, &ends, (inv_i[a], inv_i[b]), &vel, soft)
    });
    let inv_h = 1.0 / h;
    let vs = Shared::new(&mut vel);
    for _ in 0..SUBSTEPS {
        par::split(n, par::BODIES, |r| {
            for k in r.filter(|&k| motion[k].gravity) {
                let m = &motion[k];
                // SAFETY: the pool hands out each body once.
                let v = unsafe { vs.get(k) };
                v.v = v.v * m.linear_damping + gravity * h;
                v.w *= m.angular_damping;
                let turn = v.w.length() * h;
                if turn > MAX_ROTATION {
                    v.w *= MAX_ROTATION / turn;
                }
            }
        });
        each_color(cs, &colors, |c| warm_start(c, &vs));
        each_color(cs, &colors, |c| solve_contact(c, &vs, &motion, inv_h, true));
        let ms = Shared::new(&mut motion);
        par::split(n, par::BODIES, |r| {
            for k in r {
                // SAFETY: the pool hands out each body once.
                let (m, v) = unsafe { (ms.get(k), vs.read(k)) };
                if m.moves {
                    m.dp += v.v * h;
                    let spin = Quat::from_xyzw(v.w.x, v.w.y, v.w.z, 0.0);
                    m.dq = (m.dq + spin * m.dq * (0.5 * h)).normalize();
                }
            }
        });
        each_color(cs, &colors, |c| {
            solve_contact(c, &vs, &motion, inv_h, false)
        });
    }
    each_color(cs, &colors, |c| restitution(c, &vs));
    let out = contacts.shared();
    par::split(cs.len(), par::CONSTRAINTS, |r| {
        for k in r {
            let c = &cs[k];
            // SAFETY: `order` lists each contact once.
            let contact = unsafe { out.get(order[k] as usize) };
            for (p, q) in contact.points[..c.count].iter_mut().zip(&c.points) {
                p.normal_impulse = q.normal.impulse;
                p.tangent_impulse =
                    c.tangents[0] * q.tangent[0].impulse + c.tangents[1] * q.tangent[1].impulse;
            }
            contact.rolling_impulse =
                c.tangents[0] * c.roll[0].impulse + c.tangents[1] * c.roll[1].impulse;
        }
    });
    let bs = Shared::new(bodies);
    par::split(awake.len(), par::BODIES, |r| {
        for k in r {
            // SAFETY: `awake` lists each body once.
            let b = unsafe { bs.get(awake[k] as usize) };
            let (v, m) = (vel[k + 1], motion[k + 1]);
            (b.velocity, b.spin) = (v.v, v.w);
            b.position += m.dp;
            b.rotation = (m.dq * b.rotation).normalize();
        }
    });
}

/// Orders contacts by color, so that no two of one color share a moving body.
/// Returns the order and each color's range. The last range holds what didn't fit.
fn color(contacts: &Contacts, slot: &[usize], inv_mass: &[f32]) -> (Vec<u32>, Vec<Range<usize>>) {
    let mut used = vec![0u64; inv_mass.len()];
    let mut count = [0usize; MAX_COLORS + 1];
    let colors: Vec<u8> = contacts
        .iter()
        .map(|c| {
            let (a, b) = (slot[c.a as usize], slot[c.b as usize]);
            let (ma, mb) = (inv_mass[a] > 0.0, inv_mass[b] > 0.0);
            let taken = (if ma { used[a] } else { 0 }) | (if mb { used[b] } else { 0 });
            let k = ((!taken).trailing_zeros() as usize).min(MAX_COLORS);
            if k < MAX_COLORS {
                let bit = 1u64 << k;
                if ma {
                    used[a] |= bit;
                }
                if mb {
                    used[b] |= bit;
                }
            }
            count[k] += 1;
            k as u8
        })
        .collect();
    let mut start = [0usize; MAX_COLORS + 2];
    for k in 0..=MAX_COLORS {
        start[k + 1] = start[k] + count[k];
    }
    let mut next = start;
    let mut order = vec![0u32; contacts.len()];
    for (i, &k) in colors.iter().enumerate() {
        order[next[k as usize]] = i as u32;
        next[k as usize] += 1;
    }
    (
        order,
        (0..=MAX_COLORS).map(|k| start[k]..start[k + 1]).collect(),
    )
}

/// Runs `f` on every constraint, one color at a time, each color across threads.
fn each_color(
    cs: &mut [Constraint],
    colors: &[Range<usize>],
    f: impl Fn(&mut Constraint) + Sync + Send,
) {
    let shared = Shared::new(cs);
    for (k, r) in colors.iter().enumerate() {
        let base = r.start;
        let run = |b: Range<usize>| {
            for i in b {
                // SAFETY: the pool hands out each constraint once.
                f(unsafe { shared.get(base + i) });
            }
        };
        if k == MAX_COLORS {
            run(0..r.len());
        } else {
            par::split(r.len(), par::CONSTRAINTS, run);
        }
    }
}

fn prepare(
    c: &Contact,
    a: usize,
    b: usize,
    (pa, pb): (Vec3, Vec3),
    ends: &Ends,
    inertia: (Mat3, Mat3),
    vel: &[Vel],
    soft: Soft,
) -> Constraint {
    let n = c.normal;
    let tangents: [Vec3; 2] = n.any_orthonormal_pair().into();
    let mut points = [Point::default(); 4];
    for (p, src) in points.iter_mut().zip(&c.points[..c.count]) {
        let (ra, rb) = (src.position - pa, src.position - pb);
        let normal = Row::new(ra, rb, n, ends, inertia, src.normal_impulse);
        let tangent =
            tangents.map(|t| Row::new(ra, rb, t, ends, inertia, src.tangent_impulse.dot(t)));
        *p = Point {
            ra,
            rb,
            adjusted: src.separation - (rb - ra).dot(n),
            relative_velocity: normal.speed(n, &vel[a], &vel[b]),
            normal,
            tangent,
            max_normal_impulse: 0.0,
        };
    }
    Constraint {
        a,
        b,
        ma: ends.ma,
        mb: ends.mb,
        normal: n,
        tangents,
        friction: c.friction,
        restitution: c.restitution,
        rolling: c.rolling,
        roll: tangents.map(|t| Row::turning(t, inertia, c.rolling_impulse.dot(t))),
        soft,
        points,
        count: c.count,
    }
}

fn warm_start(c: &Constraint, vel: &Shared<Vel>) {
    let ends = c.ends();
    let (mut a, mut b) = c.load(vel);
    for p in &c.points[..c.count] {
        p.normal
            .apply(c.normal, p.normal.impulse, &ends, &mut a, &mut b);
        for (r, t) in p.tangent.iter().zip(c.tangents) {
            r.apply(t, r.impulse, &ends, &mut a, &mut b);
        }
    }
    for r in &c.roll {
        r.apply(Vec3::ZERO, r.impulse, &ends, &mut a, &mut b);
    }
    c.store(vel, a, b);
}

fn solve_contact(
    c: &mut Constraint,
    vel: &Shared<Vel>,
    motion: &[Motion],
    inv_h: f32,
    use_bias: bool,
) {
    let ends = c.ends();
    let (ma, mb) = (&motion[c.a], &motion[c.b]);
    let (mut a, mut b) = c.load(vel);
    let n = c.normal;
    // Note: friction solved after the normal rows turned their uneven corner
    // impulses into a sideways creep.
    for p in &mut c.points[..c.count] {
        let max = c.friction * p.normal.impulse;
        clamped(&mut p.tangent, c.tangents, max, &ends, &mut a, &mut b);
    }
    for p in &mut c.points[..c.count] {
        let d = (mb.dp - ma.dp) + (mb.dq * p.rb - ma.dq * p.ra);
        let s = d.dot(n) + p.adjusted;
        let (bias, mass_scale, impulse_scale) = if s > 0.0 {
            // Speculative, so the bodies may close the gap but not pass it.
            (s * inv_h, 1.0, 0.0)
        } else if use_bias {
            let bias = (c.soft.bias_rate * (s + SLOP).min(0.0)).max(-PUSH_OUT);
            (bias, c.soft.mass_scale, c.soft.impulse_scale)
        } else {
            (0.0, 1.0, 0.0)
        };
        let row = &mut p.normal;
        let vn = row.speed(n, &a, &b);
        let impulse = -row.mass * mass_scale * (vn + bias) - impulse_scale * row.impulse;
        let total = (row.impulse + impulse).max(0.0);
        let impulse = total - row.impulse;
        row.impulse = total;
        p.max_normal_impulse = p.max_normal_impulse.max(impulse);
        row.apply(n, impulse, &ends, &mut a, &mut b);
    }
    if c.rolling > 0.0 {
        let normal: f32 = c.points[..c.count].iter().map(|p| p.normal.impulse).sum();
        let max = c.rolling * normal;
        clamped(&mut c.roll, [Vec3::ZERO; 2], max, &ends, &mut a, &mut b);
    }
    c.store(vel, a, b);
}

/// Solves two rows together, keeping their combined impulse within `max`.
fn clamped(rows: &mut [Row; 2], dirs: [Vec3; 2], max: f32, ends: &Ends, a: &mut Vel, b: &mut Vel) {
    let [r0, r1] = rows;
    let [t0, t1] = dirs;
    let mut total = [
        r0.impulse - r0.mass * r0.speed(t0, a, b),
        r1.impulse - r1.mass * r1.speed(t1, a, b),
    ];
    let len = (total[0] * total[0] + total[1] * total[1]).sqrt();
    if len > max {
        total = total.map(|t| t * max / len);
    }
    r0.apply(t0, total[0] - r0.impulse, ends, a, b);
    r1.apply(t1, total[1] - r1.impulse, ends, a, b);
    (r0.impulse, r1.impulse) = (total[0], total[1]);
}

fn restitution(c: &mut Constraint, vel: &Shared<Vel>) {
    if c.restitution == 0.0 {
        return;
    }
    let ends = c.ends();
    let (mut a, mut b) = c.load(vel);
    for p in &mut c.points[..c.count] {
        if p.relative_velocity > -RESTITUTION_THRESHOLD || p.max_normal_impulse == 0.0 {
            continue;
        }
        let row = &mut p.normal;
        let vn = row.speed(c.normal, &a, &b);
        let impulse = -row.mass * (vn + c.restitution * p.relative_velocity);
        let total = (row.impulse + impulse).max(0.0);
        row.apply(c.normal, total - row.impulse, &ends, &mut a, &mut b);
        row.impulse = total;
    }
    c.store(vel, a, b);
}
