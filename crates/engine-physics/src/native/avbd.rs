//! Augmented vertex block descent, after Giles, Diaz and Yuksel 2025, selected with `ENGINE_PHYSICS=avbd`.
//!
//! Each body takes a Newton step on its own pose, one color of bodies at a
//! time, and then each contact raises its force and stiffness toward what
//! holds it. See docs/notes/physics.md.

use std::f32::consts::PI;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use glam::{Mat3, Quat, Vec3};

use super::{Body, Contact, SLOP};
use crate::backend::BodyKind;
use crate::par::{self, Shared};

const ITERATIONS: u32 = 6;
/// The share of an overlap left over from last step that this step ignores.
/// So a deep overlap is pushed out over several steps instead of all at once.
const ALPHA: f32 = 0.95;
/// How much of last step's forces and stiffness a contact starts from.
const GAMMA: f32 = 0.999;
/// How fast a contact stiffens, per meter of error per iteration.
const BETA: f32 = 1.0e4;
const K_MIN: f32 = 1.0;
const K_MAX: f32 = 1.0e10;
const MAX_ROTATION: f32 = 0.25 * PI;

/// Motion since the step began, with the turn as a rotation vector.
#[derive(Clone, Copy, Default)]
struct Delta {
    p: Vec3,
    r: Vec3,
}

/// Note: a body with no mass isn't solved, and keeps the motion it started with.
#[derive(Clone, Copy)]
struct Mover {
    /// Where the body coasts to with no contacts.
    target: Delta,
    mass: f32,
    inertia: Mat3,
}

const STILL: Mover = Mover {
    target: Delta {
        p: Vec3::ZERO,
        r: Vec3::ZERO,
    },
    mass: 0.0,
    inertia: Mat3::ZERO,
};

/// Rows are the normal and two tangents.
#[derive(Clone, Copy, Default)]
struct Point {
    ra: Vec3,
    rb: Vec3,
    /// The error at the start of the step.
    c0: Vec3,
    lambda: Vec3,
    k: Vec3,
}

struct Constraint {
    a: u32,
    b: u32,
    basis: [Vec3; 3],
    friction: f32,
    points: [Point; 4],
    count: usize,
}

impl Constraint {
    /// Note: linear in the bodies' motion, so each iteration skips the collision test.
    fn error(&self, p: &Point, a: Delta, b: Delta) -> Vec3 {
        let d = (b.p + b.r.cross(p.rb)) - (a.p + a.r.cross(p.ra));
        p.c0 + Vec3::from_array(self.basis.map(|dir| dir.dot(d)))
    }

    /// The force at error `c`, and whether friction held without reaching its limit.
    /// The normal only pushes, and friction stays inside its cone.
    fn force(&self, p: &Point, c: Vec3) -> (Vec3, bool) {
        let mut f = p.k * c + p.lambda;
        f.x = f.x.min(0.0);
        let bound = -f.x * self.friction;
        let len = (f.y * f.y + f.z * f.z).sqrt();
        if len <= bound {
            return (f, true);
        }
        let scale = if len > 0.0 { bound / len } else { 0.0 };
        (Vec3::new(f.x, f.y * scale, f.z * scale), false)
    }
}

/// Buffers kept from step to step so they aren't reallocated.
#[derive(Default)]
pub(super) struct Scratch {
    constraints: Vec<Constraint>,
    adjacent: Vec<Edge>,
}

/// Moves every body in `awake` through one step of `dt`, and stores each contact's forces for the next.
/// Note: the forces are kept in the contact's impulse fields.
pub(super) fn solve(
    scratch: &mut Scratch,
    bodies: &mut [Body],
    awake: &[u32],
    contacts: &mut [Contact],
    gravity: Vec3,
    dt: f32,
) {
    // Index 0 stands in for every body that doesn't move this step.
    let mut slot = vec![0u32; bodies.len()];
    for (k, &i) in awake.iter().enumerate() {
        slot[i as usize] = k as u32 + 1;
    }
    let n = awake.len() + 1;
    let body = |k: usize| (k > 0).then(|| &bodies[awake[k - 1] as usize]);
    let solved = |b: &Body| b.kind == BodyKind::Dynamic && b.inv_mass > 0.0;
    let coast = |b: &Body| {
        if !solved(b) {
            return Delta {
                p: b.velocity * dt,
                r: b.spin * dt,
            };
        }
        let w = b.spin / (1.0 + dt * b.angular_damping);
        let turn = w.length() * dt;
        Delta {
            p: b.velocity * dt / (1.0 + dt * b.linear_damping),
            r: w * dt
                * if turn > MAX_ROTATION {
                    MAX_ROTATION / turn
                } else {
                    1.0
                },
        }
    };
    let movers = par::fill(n, par::BODIES, |k| {
        body(k).map_or(STILL, |b| {
            if !solved(b) {
                return Mover {
                    target: coast(b),
                    ..STILL
                };
            }
            let c = coast(b);
            let rot = Mat3::from_quat(b.rotation);
            let inertia = b.inv_inertia.map(|i| if i > 0.0 { 1.0 / i } else { 0.0 });
            Mover {
                target: Delta {
                    p: c.p + gravity * (dt * dt),
                    r: c.r,
                },
                mass: 1.0 / b.inv_mass,
                inertia: rot * Mat3::from_diagonal(inertia) * rot.transpose(),
            }
        })
    });
    let mut x = par::fill(n, par::BODIES, |k| body(k).map_or(Delta::default(), coast));

    let cs = &mut scratch.constraints;
    par::fill_into(cs, contacts.len(), par::CONSTRAINTS, |i| {
        let c = &contacts[i];
        let (a, b) = (slot[c.a as usize], slot[c.b as usize]);
        let at = (bodies[c.a as usize].position, bodies[c.b as usize].position);
        prepare(c, a, b, at)
    });
    let starts = adjacency(&mut scratch.adjacent, cs, &movers);
    let adj = &scratch.adjacent;
    let edges = |k: usize| &adj[starts[k] as usize..starts[k + 1] as usize];
    // Note: a hashed serial keeps chains of rank short, and 0 marks a body that isn't solved.
    let rank = par::fill(n, par::BODIES, |k| match body(k) {
        Some(b) if movers[k].mass > 0.0 => {
            (b.serial.wrapping_mul(0x9e37_79b9) as u64) << 32 | k as u64
        }
        _ => 0,
    });
    let mut col = par::fill(n, par::BODIES, |k| body(k).map_or(0, |b| b.color));
    let (order, colors) = color(&mut col, &rank, &edges);

    let inv_h2 = 1.0 / (dt * dt);
    for _ in 0..ITERATIONS {
        for r in &colors {
            let xs = Shared::new(&mut x);
            par::split(r.len(), par::CONSTRAINTS, |s| {
                for &k in &order[r.start + s.start..r.start + s.end] {
                    let k = k as usize;
                    let next = step_body(&movers[k], k, &xs, cs, edges(k), inv_h2);
                    // SAFETY: no two bodies of one color touch, so no one else reads `k` now.
                    unsafe { xs.write(k, next) };
                }
            });
        }
        let m = cs.len();
        let shared = Shared::new(cs);
        par::split(m, par::CONSTRAINTS, |r| {
            for i in r {
                // SAFETY: the pool hands out each constraint once.
                update_dual(unsafe { shared.get(i) }, &x);
            }
        });
    }

    let out = Shared::new(contacts);
    par::split(cs.len(), par::CONSTRAINTS, |r| {
        for i in r {
            let c = &cs[i];
            // SAFETY: constraint `i` was made from contact `i`.
            let contact = unsafe { out.get(i) };
            for (p, q) in contact.points[..c.count].iter_mut().zip(&c.points) {
                p.normal_impulse = q.lambda.x;
                p.tangent_impulse = c.basis[1] * q.lambda.y + c.basis[2] * q.lambda.z;
                p.penalty = [q.k.x, q.k.y.max(q.k.z)];
            }
        }
    });
    let bs = Shared::new(bodies);
    par::split(awake.len(), par::BODIES, |r| {
        for k in r {
            // SAFETY: `awake` lists each body once.
            let b = unsafe { bs.get(awake[k] as usize) };
            let d = x[k + 1];
            (b.velocity, b.spin, b.color) = (d.p / dt, d.r / dt, col[k + 1]);
            b.position += d.p;
            b.rotation = (Quat::from_scaled_axis(d.r) * b.rotation).normalize();
        }
    });
}

fn prepare(c: &Contact, a: u32, b: u32, (pa, pb): (Vec3, Vec3)) -> Constraint {
    let n = c.normal;
    let (t1, t2) = n.any_orthonormal_pair();
    let mut points = [Point::default(); 4];
    for (p, src) in points.iter_mut().zip(&c.points[..c.count]) {
        let gap = src.separation + SLOP;
        // Note: only an overlap is eased out, so a gap still closes in one step.
        let c0 = if gap < 0.0 { gap * (1.0 - ALPHA) } else { gap };
        let [kn, kt] = src.penalty.map(|k| (GAMMA * k).clamp(K_MIN, K_MAX));
        let lambda = Vec3::new(
            src.normal_impulse,
            src.tangent_impulse.dot(t1),
            src.tangent_impulse.dot(t2),
        );
        *p = Point {
            ra: src.position - pa,
            rb: src.position - pb,
            c0: Vec3::new(c0, 0.0, 0.0),
            lambda: lambda * (ALPHA * GAMMA),
            k: Vec3::new(kn, kt, kt),
        };
    }
    Constraint {
        a,
        b,
        basis: [n, t1, t2],
        friction: c.friction,
        points,
        count: c.count,
    }
}

/// One of a body's constraints, and the body at its other end.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Edge {
    /// The constraint index shifted left, and 1 for the `b` end.
    end: u32,
    other: u32,
}

/// Lists each solved body's constraints, and returns where each body's list starts.
/// Lists are sorted, so sums come out the same on any thread count.
fn adjacency(adj: &mut Vec<Edge>, cs: &[Constraint], movers: &[Mover]) -> Vec<u32> {
    let n = movers.len();
    let count: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    let ends = |c: &Constraint| {
        [(c.a, 0, c.b), (c.b, 1, c.a)]
            .into_iter()
            .filter(|e| movers[e.0 as usize].mass > 0.0)
    };
    par::split(cs.len(), par::BODIES, |r| {
        for c in &cs[r] {
            for (k, _, _) in ends(c) {
                count[k as usize].fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    let mut starts = Vec::with_capacity(n + 1);
    let total = count.iter().fold(0, |at, c| {
        starts.push(at);
        at + c.load(Ordering::Relaxed)
    });
    starts.push(total);
    let cursor: Vec<AtomicU32> = starts[..n].iter().map(|&s| AtomicU32::new(s)).collect();
    adj.clear();
    adj.resize(total as usize, Edge::default());
    let out = Shared::new(adj);
    par::split(cs.len(), par::BODIES, |r| {
        for i in r {
            for (k, side, other) in ends(&cs[i]) {
                let at = cursor[k as usize].fetch_add(1, Ordering::Relaxed);
                let end = (i as u32) << 1 | side;
                // SAFETY: each cursor hands out its own places once.
                unsafe { out.write(at as usize, Edge { end, other }) };
            }
        }
    });
    par::split(n, par::BODIES, |r| {
        for k in r {
            // SAFETY: each body's list is its own range.
            unsafe { out.slice(starts[k] as usize..starts[k + 1] as usize) }.sort_unstable();
        }
    });
    starts
}

/// Colors the solved bodies so that no two of one color touch, and lists them by color.
/// Each round, a body takes the lowest color its higher-ranked neighbours don't have, until no color changes.
/// Note: `col` starts as last step's colors, so a pile that kept its contacts settles in one round.
fn color<'a>(
    col: &mut Vec<u32>,
    rank: &[u64],
    edges: &(impl Fn(usize) -> &'a [Edge] + Sync),
) -> (Vec<u32>, Vec<Range<usize>>) {
    let n = rank.len();
    let mut next = vec![0u32; n];
    loop {
        let changed = AtomicBool::new(false);
        let out = Shared::new(&mut next);
        let now = &*col;
        par::split(n, par::BODIES, |r| {
            let mut seen = Vec::new();
            for k in r {
                seen.clear();
                let above = edges(k).iter().filter(|e| rank[e.other as usize] > rank[k]);
                seen.extend(above.map(|e| now[e.other as usize]));
                seen.sort_unstable();
                let mut c = 0;
                for &s in &seen {
                    if s == c {
                        c += 1;
                    } else if s > c {
                        break;
                    }
                }
                if c != now[k] {
                    changed.store(true, Ordering::Relaxed);
                }
                // SAFETY: the pool hands out each body once.
                unsafe { out.write(k, c) };
            }
        });
        std::mem::swap(col, &mut next);
        if !changed.into_inner() {
            break;
        }
    }
    let solved = |k: &usize| rank[*k] > 0;
    let colors = col.iter().max().map_or(0, |&c| c as usize + 1);
    let mut start = vec![0usize; colors + 1];
    for k in (0..n).filter(solved) {
        start[col[k] as usize + 1] += 1;
    }
    for c in 0..colors {
        start[c + 1] += start[c];
    }
    let mut at = start.clone();
    let mut order = vec![0u32; start[colors]];
    for k in (0..n).filter(solved) {
        order[at[col[k] as usize]] = k as u32;
        at[col[k] as usize] += 1;
    }
    (order, (0..colors).map(|c| start[c]..start[c + 1]).collect())
}

fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// One Newton step on body `k`'s pose, with every other body held where it is.
fn step_body(
    m: &Mover,
    k: usize,
    x: &Shared<Delta>,
    cs: &[Constraint],
    edges: &[Edge],
    inv_h2: f32,
) -> Delta {
    // SAFETY: a neighbour never has this body's color, so no one writes these now.
    let read = |i: u32| unsafe { x.read(i as usize) };
    let xk = read(k as u32);
    let mut lin = Mat3::from_diagonal(Vec3::splat(m.mass * inv_h2));
    let mut ang = m.inertia * inv_h2;
    let mut cross = Mat3::ZERO;
    let mut g_lin = (xk.p - m.target.p) * (m.mass * inv_h2);
    let mut g_ang = ang * (xk.r - m.target.r);
    for &Edge { end: e, .. } in edges {
        let c = &cs[(e >> 1) as usize];
        let (xa, xb) = (read(c.a), read(c.b));
        for p in &c.points[..c.count] {
            let err = c.error(p, xa, xb);
            let (f, _) = c.force(p, err);
            let mut k = p.k;
            // Note: an open contact is only as stiff as it takes to cancel its force.
            if f.x == 0.0 && err.x > 0.0 {
                k.x = (-p.lambda.x / err.x).min(k.x);
            }
            let (sign, r) = if e & 1 == 1 {
                (1.0, p.rb)
            } else {
                (-1.0, p.ra)
            };
            for (i, &dir) in c.basis.iter().enumerate() {
                let (jl, ja) = (dir * sign, r.cross(dir) * sign);
                let kj = jl * k[i];
                (lin, ang, cross) = (
                    lin + outer(jl, kj),
                    ang + outer(ja, ja * k[i]),
                    cross + outer(ja, kj),
                );
                g_lin += jl * f[i];
                g_ang += ja * f[i];
            }
        }
    }
    let lin_inv = lin.inverse();
    let b = cross * lin_inv;
    let dr = (ang - b * cross.transpose()).inverse() * (g_ang - b * g_lin);
    let dp = lin_inv * (g_lin - cross.transpose() * dr);
    Delta {
        p: xk.p - dp,
        r: xk.r - dr,
    }
}

fn update_dual(c: &mut Constraint, x: &[Delta]) {
    let (xa, xb) = (x[c.a as usize], x[c.b as usize]);
    for i in 0..c.count {
        let err = c.error(&c.points[i], xa, xb);
        let (f, held) = c.force(&c.points[i], err);
        let p = &mut c.points[i];
        p.lambda = f;
        if f.x < 0.0 {
            p.k.x = (p.k.x + BETA * err.x.abs()).min(K_MAX);
            if held {
                p.k.y = (p.k.y + BETA * err.y.abs()).min(K_MAX);
                p.k.z = (p.k.z + BETA * err.z.abs()).min(K_MAX);
            }
        }
    }
}
