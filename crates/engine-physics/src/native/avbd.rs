//! Augmented vertex block descent, after Giles, Diaz and Yuksel 2025, selected with `ENGINE_PHYSICS=avbd`.
//!
//! Each body takes a Newton step on its own pose, one color of bodies at a
//! time, and then each contact raises its force and stiffness toward what
//! holds it. See docs/notes/physics.md.

use std::f32::consts::PI;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

use glam::{Mat3, Mat3A, Quat, Vec2, Vec3, Vec3A};

use super::contacts::Contacts;
use super::solver::RESTITUTION_THRESHOLD;
use super::{Body, Contact, Laps, NONE, SLOP, find, prefetch, union};
use crate::backend::BodyKind;
use crate::par::{self, Placed, Shared};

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
/// The farthest a force carried over from last step can push two bodies apart.
/// Note: uncapped, a force left from an impact burst a resting stack and drove boxes through the floor.
const CARRY_GAP: f32 = 2.0 * SLOP;

/// How many bodies ahead a color's loop starts loading constraints.
/// Note: a body's constraints are scattered, and waiting on them was a fifth of its step.
const AHEAD: usize = 2;

/// Motion since the step began, with the turn as a rotation vector.
#[derive(Clone, Copy, Default)]
pub(super) struct Delta {
    pub p: Vec3,
    pub r: Vec3,
}

/// Note: a body with no mass isn't solved, and keeps the motion it started with.
#[derive(Clone, Copy)]
pub(super) struct Mover {
    /// Where the body coasts to with no contacts.
    target: Delta,
    pub mass: f32,
    inertia: Mat3,
}

pub(super) const STILL: Mover = Mover {
    target: Delta {
        p: Vec3::ZERO,
        r: Vec3::ZERO,
    },
    mass: 0.0,
    inertia: Mat3::ZERO,
};

/// Rows are the normal and two tangents.
#[derive(Clone, Copy, Default)]
pub(super) struct Point {
    ra: Vec3,
    rb: Vec3,
    /// The normal's error at the start of the step. The tangents' start at zero.
    c0: f32,
    lambda: Vec3,
    k: Vec3,
    /// The normal force friction is bounded by, fixed for the step.
    /// Note: friction that followed the overshooting mid-solve force braked too hard.
    grip: f32,
}

/// Against the bodies turning about the two tangents, from zero at the start of the step.
#[derive(Clone, Copy, Default)]
struct Roll {
    lambda: Vec2,
    k: f32,
}

/// Note: its points are kept apart, so a contact with fewer than 4 takes no room for the rest.
pub(super) struct Constraint {
    pub a: u32,
    pub b: u32,
    /// The contact it was made from, which gets its forces back at the end.
    pub contact: u32,
    friction: f32,
    /// Where its points start in its team's part of the points.
    first: u32,
    count: u32,
    rolling: f32,
    roll: Roll,
    basis: [Vec3; 3],
}

impl Constraint {
    /// Note: linear in the bodies' motion, so each iteration skips the collision test.
    fn error(&self, p: &Point, a: Delta, b: Delta) -> Vec3A {
        let (ra, rb) = (Vec3A::from(p.ra), Vec3A::from(p.rb));
        let at_b = Vec3A::from(b.p) + Vec3A::from(b.r).cross(rb);
        let d = at_b - (Vec3A::from(a.p) + Vec3A::from(a.r).cross(ra));
        let mut e = self.basis().transpose() * d;
        e.x += p.c0;
        e
    }

    pub fn points(&self) -> Range<usize> {
        self.first as usize..(self.first + self.count) as usize
    }

    fn basis(&self) -> Mat3A {
        Mat3A::from_cols(
            self.basis[0].into(),
            self.basis[1].into(),
            self.basis[2].into(),
        )
    }

    /// How far B has turned against A about each tangent.
    fn turn(&self, a: Delta, b: Delta) -> Vec2 {
        let d = b.r - a.r;
        Vec2::new(d.dot(self.basis[1]), d.dot(self.basis[2]))
    }

    /// The torque against turn `e` under `normal` force, and whether it held without reaching its limit.
    fn roll_force(&self, e: Vec2, normal: f32) -> (Vec2, bool) {
        let f = self.roll.lambda + e * self.roll.k;
        let (bound, len) = (self.rolling * normal, f.length());
        match len <= bound {
            true => (f, true),
            false if len > 0.0 => (f * (bound / len), false),
            false => (Vec2::ZERO, false),
        }
    }

    /// The force at error `c`, and whether friction held without reaching its limit.
    /// The normal only pushes, and friction stays inside its cone.
    fn force(&self, p: &Point, c: Vec3A) -> (Vec3A, bool) {
        let mut f = Vec3A::from(p.k) * c + Vec3A::from(p.lambda);
        f.x = f.x.min(0.0);
        // Note: a resting contact opens in some iterations, so friction ends only past a slop.
        let grip = if c.x < 2.0 * SLOP { p.grip } else { 0.0 };
        let bound = grip * self.friction;
        let len = (f.y * f.y + f.z * f.z).sqrt();
        if len <= bound {
            return (f, true);
        }
        let scale = if len > 0.0 { bound / len } else { 0.0 };
        (Vec3A::new(f.x, f.y * scale, f.z * scale), false)
    }
}

/// Buffers kept from step to step, one part per team on the team's node.
/// Note: a body's part is its team's, and so is a constraint's, the team of its first solved body.
#[derive(Default)]
pub(super) struct Scratch {
    movers: Placed<Mover>,
    x: Placed<Delta>,
    constraints: Placed<Constraint>,
    /// Each constraint's 4 places, filled or not.
    points: Placed<Point>,
    edges: Placed<Edge>,
    /// Where each body's edges start in its team's part, and one more for the end.
    offsets: Placed<u32>,
}

impl Scratch {
    /// How many resident pages were checked, and how many sit off their team's node.
    #[cfg(test)]
    pub(super) fn misplaced(&self) -> (usize, usize) {
        let all = [
            self.movers.misplaced(),
            self.x.misplaced(),
            self.constraints.misplaced(),
            self.points.misplaced(),
            self.edges.misplaced(),
            self.offsets.misplaced(),
        ];
        all.into_iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    }
}

/// Where each team's part of a whole array starts, and the whole length at the end.
pub(super) struct Cut(pub Vec<usize>);

impl Cut {
    fn team(&self, i: usize) -> usize {
        self.0[1..self.0.len() - 1].partition_point(|&s| s <= i)
    }

    /// The team holding item `i`, and where it sits in that team's part.
    pub fn at(&self, i: usize) -> (usize, usize) {
        let t = self.team(i);
        (t, i - self.0[t])
    }

    fn range(&self, t: usize) -> Range<usize> {
        self.0[t]..self.0[t + 1]
    }

    pub fn lens(&self) -> Vec<usize> {
        self.0.windows(2).map(|w| w[1] - w[0]).collect()
    }
}

/// Teams are packed into an edge's constraint reference, so there can be at most this many.
pub(super) const TEAM_BITS: u32 = 3;

/// Moves every body in `awake` through one step of `dt`, and stores each contact's forces for the next.
/// Note: the forces are kept in the contact's impulse fields.
pub(super) fn solve(
    scratch: &mut Scratch,
    bodies: &mut [Body],
    awake: &[u32],
    contacts: &mut Contacts,
    gravity: Vec3,
    dt: f32,
    laps: &mut Laps,
) {
    // Index 0 stands in for every body that doesn't move this step.
    let slot = par::invert(bodies.len(), 0, awake, |k| k as u32 + 1);
    let n = awake.len() + 1;
    let body = |k: usize| (k > 0).then(|| &bodies[awake[k - 1] as usize]);
    // Note: body 0 stands in for the unsolved, and team 0 holds it.
    let teams = par::teams().len();
    assert!(
        teams <= 1 << TEAM_BITS,
        "{teams} teams, but an edge packs {TEAM_BITS} bits of team"
    );
    let mut starts = vec![0];
    starts.extend((1..teams).map(|t| 1 + team_part(n - 1, t).start));
    starts.push(n);
    let cut = Cut(starts);
    let lens = cut.lens();
    let Scratch {
        movers,
        x,
        constraints,
        points,
        edges: edge_parts,
        offsets,
    } = scratch;
    movers.fill(&lens, par::BODIES, |t, j| {
        body(cut.0[t] + j).map_or(STILL, |b| mover_for(b, gravity, dt))
    });
    let movers = &*movers;
    let mover = |k: usize| {
        let (t, j) = cut.at(k);
        &movers.part(t)[j]
    };
    let solved = |k: u32| mover(k as usize).mass > 0.0;
    x.fill(&lens, par::BODIES, |t, j| {
        body(cut.0[t] + j).map_or(Delta::default(), |b| coast(b, dt))
    });

    // Note: a contact goes to the team of its first solved body, so most of a team's contacts stay home.
    let owner: Vec<u8> = par::collect(contacts.len(), par::BODIES, |r| {
        let team = |c: &Contact| {
            let (a, b) = (slot[c.a as usize], slot[c.b as usize]);
            cut.team(if solved(a) { a } else { b } as usize) as u8
        };
        contacts.range(r).map(|(_, c)| team(c)).collect()
    });
    let points_on = par::fill(n, par::BODIES, |_| AtomicU32::new(0));
    par::split(contacts.len(), par::BODIES, |r| {
        for (_, c) in contacts.range(r) {
            for end in [c.a, c.b] {
                points_on[slot[end as usize] as usize].fetch_add(c.count as u32, Ordering::Relaxed);
            }
        }
    });
    let contacts_now = &*contacts;
    let mut picks: Vec<Vec<(u32, &Contact)>> = vec![Vec::new(); teams];
    {
        let out = Shared::new(&mut picks);
        par::on_teams(|t| {
            let mine = par::collect(owner.len(), par::BODIES, |r| {
                let all = contacts_now.range(r);
                let mine = all.filter(|(i, _)| owner[*i] as usize == t);
                mine.map(|(i, c)| (i as u32, c)).collect()
            });
            // SAFETY: each team writes its own list.
            unsafe { *out.get(t) = mine };
        });
    }
    let picked: Vec<usize> = picks.iter().map(Vec::len).collect();
    let places: Vec<usize> = picked.iter().map(|n| 4 * n).collect();
    let fill = |ps: &[Shared<'_, MaybeUninit<Point>>]| {
        constraints.fill(&picked, par::CONSTRAINTS, |t, j| {
            let (i, c) = picks[t][j];
            let (a, b) = (slot[c.a as usize], slot[c.b as usize]);
            let at = (bodies[c.a as usize].position, bodies[c.b as usize].position);
            let end = |k: u32| {
                let points = points_on[k as usize].load(Ordering::Relaxed);
                (mover(k as usize).mass, points)
            };
            let floors = floors(end(a), end(b), gravity, dt);
            // SAFETY: each constraint writes its own 4 places.
            let out = unsafe { ps[t].slice(4 * j..4 * j + 4) };
            prepare(c, i, a, b, at, &floors, 4 * j as u32, out)
        });
    };
    // SAFETY: `prepare` writes all 4 places of every constraint.
    unsafe { points.write_all(&places, fill) };
    adjacency(edge_parts, offsets, constraints, &cut, &solved);
    laps.lap("avbd prepare");
    let (edge_parts, offsets) = (&*edge_parts, &*offsets);
    let edges = |k: usize| {
        let (t, j) = cut.at(k);
        let off = offsets.part(t);
        &edge_parts.part(t)[off[j] as usize..off[j + 1] as usize]
    };
    // Note: a hashed serial keeps chains of rank short, and 0 marks a body that isn't solved.
    let rank = par::fill(n, par::BODIES, |k| match body(k) {
        Some(b) if solved(k as u32) => (b.serial.wrapping_mul(0x9e37_79b9) as u64) << 32 | k as u64,
        _ => 0,
    });
    let mut col = par::fill(n, par::BODIES, |k| body(k).map_or(0, |b| b.color));
    let (order, colors) = color(&mut col, &rank, &edges);

    let on_edge = match teams {
        1 => Vec::new(),
        _ => par::fill(n, par::BODIES, |k| {
            let other_team =
                |e: &Edge| solved(e.other) && cut.team(e.other as usize) != cut.team(k);
            solved(k as u32) && edges(k).iter().any(other_team)
        }),
    };
    let edge_colors: Vec<Vec<u32>> = match teams {
        1 => Vec::new(),
        _ => colors
            .iter()
            .map(|r| {
                let list = &order[r.clone()];
                par::collect(list.len(), par::BODIES, |s| {
                    list[s]
                        .iter()
                        .copied()
                        .filter(|&k| on_edge[k as usize])
                        .collect()
                })
            })
            .collect(),
    };
    laps.lap("avbd color");
    let inv_h2 = 1.0 / (dt * dt);
    for _ in 0..iterations() {
        {
            let xs = x.shared();
            // SAFETY: a neighbour never has this body's color, so no one writes these now.
            let read = |k: u32| {
                let (t, j) = cut.at(k as usize);
                unsafe { xs[t].read(j) }
            };
            let (cs, ps) = (&*constraints, &*points);
            let constraint = |end: u32| constraint(cs, ps, end);
            let solve = |list: &[u32], skip_edge: bool| {
                for (i, &k) in list.iter().enumerate() {
                    if let Some(&ahead) = list.get(i + AHEAD) {
                        for e in edges(ahead as usize) {
                            let (team, j) = place(e.end);
                            prefetch(&cs.part(team)[j]);
                            let four: &[Point; 4] =
                                ps.part(team)[4 * j..4 * j + 4].try_into().unwrap();
                            prefetch(four);
                        }
                    }
                    if skip_edge && on_edge[k as usize] {
                        continue;
                    }
                    let next = step_body(
                        mover(k as usize),
                        k,
                        &read,
                        &constraint,
                        edges(k as usize),
                        inv_h2,
                    );
                    let (t, j) = cut.at(k as usize);
                    // SAFETY: no two bodies of one color touch, so no one else reads `k` now.
                    unsafe { xs[t].write(j, next) };
                }
            };
            let solve_colors = |lists: &[&[u32]], skip_edge: bool| {
                let sizes: Vec<usize> = lists.iter().map(|l| l.len()).collect();
                par::split_phases(&sizes, par::CONSTRAINTS, |c, r| {
                    solve(&lists[c][r], skip_edge)
                });
            };
            // Note: a team's bodies away from its edge touch no other team's, so the teams run their colors apart.
            par::on_teams(|t| {
                let lists: Vec<&[u32]> = colors
                    .iter()
                    .map(|r| {
                        let list = &order[r.clone()];
                        let from = list.partition_point(|&k| (k as usize) < cut.0[t]);
                        let to = list.partition_point(|&k| (k as usize) < cut.0[t + 1]);
                        &list[from..to]
                    })
                    .collect();
                solve_colors(&lists, teams > 1);
            });
            laps.lap("avbd bodies");
            let lists: Vec<&[u32]> = edge_colors.iter().map(Vec::as_slice).collect();
            solve_colors(&lists, false);
            laps.lap("avbd team edge");
        }
        let read = |k: u32| {
            let (t, j) = cut.at(k as usize);
            x.part(t)[j]
        };
        let counts: Vec<usize> = (0..teams).map(|t| constraints.part(t).len()).collect();
        let (cs, ps) = (constraints.shared(), points.shared());
        par::on_teams(|t| {
            par::split(counts[t], par::CONSTRAINTS, |r| {
                for i in r {
                    // SAFETY: each team updates its own part, and the pool hands out each constraint once.
                    let c = unsafe { cs[t].get(i) };
                    update_dual(c, unsafe { ps[t].slice(c.points()) }, &read);
                }
            });
        });
    }

    laps.lap("avbd dual");
    drop(picks);
    let out = contacts.shared();
    par::on_teams(|t| {
        let (cs, ps) = (constraints.part(t), points.part(t));
        par::split(cs.len(), par::CONSTRAINTS, |r| {
            for c in &cs[r] {
                // SAFETY: each contact made one constraint.
                give_back(c, &ps[c.points()], unsafe { out.get(c.contact as usize) });
            }
        });
    });
    let bs = Shared::new(bodies);
    par::split(awake.len(), par::BODIES, |r| {
        for k in r {
            // SAFETY: `awake` lists each body once.
            let b = unsafe { bs.get(awake[k] as usize) };
            let (t, j) = cut.at(k + 1);
            let d = x.part(t)[j];
            (b.velocity, b.spin, b.color) = (d.p / dt, d.r / dt, col[k + 1]);
            b.position += d.p;
            b.rotation = (Quat::from_scaled_axis(d.r) * b.rotation).normalize();
        }
    });
    laps.lap("avbd finish");
}

/// A point of a bouncy contact that was closing faster than `RESTITUTION_THRESHOLD` when the step began.
pub(super) struct Bounce {
    a: u32,
    b: u32,
    contact: u32,
    point: u8,
    normal: Vec3,
    ra: Vec3,
    rb: Vec3,
    /// The normal speed the step began with, times the contact's restitution.
    rebound: f32,
}

/// Note: reads the velocities the step begins with, so call it before the solve.
pub(super) fn bounces(bodies: &[Body], contacts: &Contacts) -> Vec<Bounce> {
    par::collect(contacts.len(), par::BODIES, |r| {
        let bouncy = contacts.range(r).filter(|(_, c)| c.restitution > 0.0);
        let mut out = Vec::new();
        for (i, c) in bouncy {
            let (a, b) = (&bodies[c.a as usize], &bodies[c.b as usize]);
            for (j, p) in c.points[..c.count].iter().enumerate() {
                let (ra, rb) = (p.position - a.position, p.position - b.position);
                let v = b.velocity + b.spin.cross(rb) - a.velocity - a.spin.cross(ra);
                let speed = c.normal.dot(v);
                if speed < -RESTITUTION_THRESHOLD {
                    out.push(Bounce {
                        a: c.a,
                        b: c.b,
                        contact: i as u32,
                        point: j as u8,
                        normal: c.normal,
                        ra,
                        rb,
                        rebound: -c.restitution * speed,
                    });
                }
            }
        }
        out
    })
}

/// Sends each bounce apart at its rebound, if its contact pushed during the solve.
/// Note: one pass in order, as Box2D does. Bounces joined by moving bodies form a group, and groups run apart.
pub(super) fn bounce(bodies: &mut [Body], contacts: &Contacts, bounces: &[Bounce]) {
    if bounces.is_empty() {
        return;
    }
    let moves = |k: u32| solved(&bodies[k as usize]) && bodies[k as usize].awake;
    let parent = par::fill(bodies.len(), par::BODIES, |k| AtomicU32::new(k as u32));
    par::split(bounces.len(), par::BODIES, |r| {
        let both = bounces[r].iter().filter(|x| moves(x.a) && moves(x.b));
        both.for_each(|x| union(&parent, x.a, x.b));
    });
    // Note: each group's bounces are chained from its root, and the first bounce chained reports the group.
    let head = par::fill(bodies.len(), par::BODIES, |_| AtomicU32::new(NONE));
    let next = par::fill(bounces.len(), par::BODIES, |_| AtomicU32::new(NONE));
    let groups: Vec<u32> = par::collect(bounces.len(), par::BODIES, |r| {
        let each = r.filter_map(|i| {
            let x = &bounces[i];
            let end = [x.a, x.b].into_iter().find(|&k| moves(k))?;
            let g = find(&parent, end);
            let was = head[g as usize].swap(i as u32, Ordering::Relaxed);
            next[i].store(was, Ordering::Relaxed);
            (was == NONE).then_some(g)
        });
        each.collect()
    });
    let bs = Shared::new(bodies);
    par::split(groups.len(), GROUPS, |r| {
        let mut list = Vec::new();
        for &g in &groups[r] {
            list.clear();
            let mut i = head[g as usize].load(Ordering::Relaxed);
            while i != NONE {
                list.push(i);
                i = next[i as usize].load(Ordering::Relaxed);
            }
            list.sort_unstable();
            for &i in &list {
                // SAFETY: a group's moving bodies are its own, and nothing writes a body that doesn't move.
                unsafe { send_apart(&bs, contacts, &bounces[i as usize]) };
            }
        }
    });
}

const GROUPS: par::Work = par::Work {
    grain: 1,
    per_thread: 16,
};

/// SAFETY: no other thread uses `x`'s moving bodies, or writes its other ends.
unsafe fn send_apart(bs: &Shared<'_, Body>, contacts: &Contacts, x: &Bounce) {
    let pushed = contacts.get(x.contact as usize).points[x.point as usize].normal_impulse < 0.0;
    let inverse = |b: &Body| match solved(b) && b.awake {
        true => {
            let r = Mat3::from_quat(b.rotation);
            let i = r * Mat3::from_diagonal(b.inv_inertia) * r.transpose();
            (b.inv_mass, i)
        }
        false => (0.0, Mat3::ZERO),
    };
    let (a, b) = unsafe { (bs.peek(x.a as usize), bs.peek(x.b as usize)) };
    let ((ma, ia), (mb, ib)) = (inverse(a), inverse(b));
    let n = x.normal;
    let (ca, cb) = (x.ra.cross(n), x.rb.cross(n));
    let w = ma + mb + ca.dot(ia * ca) + cb.dot(ib * cb);
    let v = b.velocity + b.spin.cross(x.rb) - a.velocity - a.spin.cross(x.ra);
    let impulse = (x.rebound - n.dot(v)) / w;
    if !pushed || w == 0.0 || impulse <= 0.0 {
        return;
    }
    if ma > 0.0 {
        let a = unsafe { bs.get(x.a as usize) };
        (a.velocity, a.spin) = (a.velocity - n * (ma * impulse), a.spin - ia * ca * impulse);
    }
    if mb > 0.0 {
        let b = unsafe { bs.get(x.b as usize) };
        (b.velocity, b.spin) = (b.velocity + n * (mb * impulse), b.spin + ib * cb * impulse);
    }
}

pub(super) fn iterations() -> u32 {
    std::env::var("ITERS").map_or(ITERATIONS, |v| v.parse().unwrap())
}

pub(super) fn solved(b: &Body) -> bool {
    b.kind == BodyKind::Dynamic && b.inv_mass > 0.0
}

/// Where `b` moves this step with no contacts.
pub(super) fn coast(b: &Body, dt: f32) -> Delta {
    if !solved(b) {
        return Delta {
            p: b.velocity * dt,
            r: b.spin * dt,
        };
    }
    let w = b.spin / (1.0 + dt * b.angular_damping);
    let turn = w.length() * dt;
    let limit = if turn > MAX_ROTATION {
        MAX_ROTATION / turn
    } else {
        1.0
    };
    Delta {
        p: b.velocity * dt / (1.0 + dt * b.linear_damping),
        r: w * dt * limit,
    }
}

pub(super) fn mover_for(b: &Body, gravity: Vec3, dt: f32) -> Mover {
    let c = coast(b, dt);
    if !solved(b) {
        return Mover { target: c, ..STILL };
    }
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
}

/// What a contact starts from, given each end's mass and its count of contact points.
pub(super) fn floors((ma, pa): (f32, u32), (mb, pb): (f32, u32), gravity: Vec3, dt: f32) -> Floors {
    let (lighter, points) = if mb > 0.0 && (ma == 0.0 || mb < ma) {
        (mb, pb)
    } else {
        (ma, pa)
    };
    let share = 1.0 / points.max(1) as f32;
    let least = (lighter / (dt * dt)).max(K_MIN);
    Floors {
        normal: least,
        tangent: (least * share).max(K_MIN),
        grip: lighter * gravity.length() * share,
    }
}

/// Stores `c`'s forces and stiffness in `contact`, for the next step's warm start.
pub(super) fn give_back(c: &Constraint, points: &[Point], contact: &mut Contact) {
    for (p, q) in contact.points.iter_mut().zip(points) {
        p.normal_impulse = q.lambda.x;
        p.tangent_impulse = c.basis[1] * q.lambda.y + c.basis[2] * q.lambda.z;
        p.penalty = [q.k.x, q.k.y.max(q.k.z)];
    }
    contact.rolling_impulse = c.basis[1] * c.roll.lambda.x + c.basis[2] * c.roll.lambda.y;
    contact.rolling_penalty = c.roll.k;
}

/// What a contact starts from, set by the lighter body and shared over its contact points.
pub(super) struct Floors {
    /// The lighter body's mass over the step squared.
    /// Note: from `K_MIN` a new contact took most of the iterations to stiffen, so a box landing on a column skidded off.
    normal: f32,
    /// Note: at the normal's floor on each point, a Newton step applied a fifth of the friction.
    tangent: f32,
    /// The weight the contact's friction is bounded by when it carries no normal force.
    grip: f32,
}

/// The constraint for contact `c`, whose points go in `out` from place `first` on.
/// Note: places in `out` past the contact's points get empty ones.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare(
    c: &Contact,
    contact: u32,
    a: u32,
    b: u32,
    (pa, pb): (Vec3, Vec3),
    floors: &Floors,
    first: u32,
    out: &mut [MaybeUninit<Point>],
) -> Constraint {
    let n = c.normal;
    let (t1, t2) = n.any_orthonormal_pair();
    for (p, src) in out.iter_mut().zip(&c.points[..c.count]) {
        let gap = src.separation + SLOP;
        // Note: only an overlap is eased out, so a gap still closes in one step.
        let c0 = if gap < 0.0 { gap * (1.0 - ALPHA) } else { gap };
        let kn = (GAMMA * src.penalty[0]).clamp(floors.normal, K_MAX);
        let kt = (GAMMA * src.penalty[1]).clamp(floors.tangent, K_MAX);
        let mut lambda = Vec3::new(
            src.normal_impulse,
            src.tangent_impulse.dot(t1),
            src.tangent_impulse.dot(t2),
        ) * (ALPHA * GAMMA);
        lambda.x = lambda.x.max(-kn * CARRY_GAP);
        p.write(Point {
            ra: src.position - pa,
            rb: src.position - pb,
            c0,
            lambda,
            k: Vec3::new(kn, kt, kt),
            grip: if src.normal_impulse < 0.0 {
                -src.normal_impulse
            } else {
                floors.grip
            },
        });
    }
    for p in out.iter_mut().skip(c.count) {
        p.write(Point::default());
    }
    let roll = Roll {
        lambda: Vec2::new(c.rolling_impulse.dot(t1), c.rolling_impulse.dot(t2)) * (ALPHA * GAMMA),
        k: (GAMMA * c.rolling_penalty).clamp(K_MIN, K_MAX),
    };
    Constraint {
        a,
        b,
        contact,
        basis: [n, t1, t2],
        friction: c.friction,
        rolling: c.rolling,
        roll,
        first,
        count: c.count as u32,
    }
}

/// One of a body's constraints, and the body at its other end.
#[derive(Clone, Copy, Default)]
pub(super) struct Edge {
    /// The constraint's place in its team's part, then its team, then 1 for the `b` end.
    pub end: u32,
    pub other: u32,
}

/// The constraint at an edge's end.
fn constraint<'a>(
    cs: &'a Placed<Constraint>,
    ps: &'a Placed<Point>,
    end: u32,
) -> (&'a Constraint, &'a [Point]) {
    let (team, j) = place(end);
    let c = &cs.part(team)[j];
    (c, &ps.part(team)[c.points()])
}

/// The team and place of the constraint at an edge's end.
fn place(end: u32) -> (usize, usize) {
    let team = (end >> 1) & ((1 << TEAM_BITS) - 1);
    (team as usize, (end >> (TEAM_BITS + 1)) as usize)
}

/// Lists each solved body's constraints in its team's part of `edges`, and where each list starts in `offsets`.
/// Lists are sorted by contact, so sums come out the same on any thread count.
fn adjacency(
    edges: &mut Placed<Edge>,
    offsets: &mut Placed<u32>,
    cs: &Placed<Constraint>,
    cut: &Cut,
    solved: &(impl Fn(u32) -> bool + Sync),
) {
    let teams = cut.0.len() - 1;
    let ends = |t: usize, i: usize| {
        let c = &cs.part(t)[i];
        let end = |side: u32| (i as u32) << (TEAM_BITS + 1) | (t as u32) << 1 | side;
        [(c.a, end(0), c.b), (c.b, end(1), c.a)]
            .into_iter()
            .filter(|e| solved(e.0))
            .map(|(k, end, other)| (k as usize, Edge { end, other }))
    };
    // Note: a constraint on a team's edge lists one end with another team, so those ends travel apart.
    let mut away: Vec<Vec<(usize, Edge)>> = vec![Vec::new(); teams];
    let mut counts: Vec<Vec<AtomicU32>> = (0..teams).map(|_| Vec::new()).collect();
    {
        let (away_out, counts_out) = (Shared::new(&mut away), Shared::new(&mut counts));
        par::on_teams(|t| {
            let range = cut.range(t);
            let count: Vec<AtomicU32> = range.clone().map(|_| AtomicU32::new(0)).collect();
            let gone = par::collect(cs.part(t).len(), par::BODIES, |r| {
                let mut gone = Vec::new();
                for (k, e) in r.flat_map(|i| ends(t, i)) {
                    match range.contains(&k) {
                        true => _ = count[k - range.start].fetch_add(1, Ordering::Relaxed),
                        false => gone.push((k, e)),
                    }
                }
                gone
            });
            // SAFETY: each team writes its own lists.
            unsafe { (*away_out.get(t), *counts_out.get(t)) = (gone, count) };
        });
    }
    let incoming = |t: usize| {
        let range = cut.range(t);
        let from = away.iter().flatten();
        from.filter(move |(k, _)| range.contains(k)).copied()
    };
    let mut starts: Vec<Vec<u32>> = vec![Vec::new(); teams];
    {
        let out = Shared::new(&mut starts);
        par::on_teams(|t| {
            let start = cut.0[t];
            for (k, _) in incoming(t) {
                counts[t][k - start].fetch_add(1, Ordering::Relaxed);
            }
            let mut at = Vec::with_capacity(counts[t].len() + 1);
            let total = counts[t].iter().fold(0, |sum, c| {
                at.push(sum);
                sum + c.load(Ordering::Relaxed)
            });
            at.push(total);
            // SAFETY: each team writes its own list.
            unsafe { *out.get(t) = at };
        });
    }
    let lens: Vec<usize> = starts.iter().map(Vec::len).collect();
    offsets.fill(&lens, par::BODIES, |t, j| starts[t][j]);
    let totals: Vec<usize> = starts.iter().map(|s| *s.last().unwrap() as usize).collect();
    edges.fill(&totals, par::BODIES, |_, _| Edge::default());
    let out = edges.shared();
    par::on_teams(|t| {
        let (range, off) = (cut.range(t), offsets.part(t));
        let cursor: Vec<AtomicU32> = off[..range.len()]
            .iter()
            .map(|&o| AtomicU32::new(o))
            .collect();
        let put = |k: usize, e: Edge| {
            let at = cursor[k - range.start].fetch_add(1, Ordering::Relaxed);
            // SAFETY: each cursor hands out its own places once.
            unsafe { out[t].write(at as usize, e) };
        };
        par::split(cs.part(t).len(), par::BODIES, |r| {
            for (k, e) in r.flat_map(|i| ends(t, i)) {
                if range.contains(&k) {
                    put(k, e);
                }
            }
        });
        incoming(t).for_each(|(k, e)| put(k, e));
        par::split(range.len(), par::BODIES, |r| {
            for j in r {
                // SAFETY: each body's list is its own range.
                unsafe { out[t].slice(off[j] as usize..off[j + 1] as usize) }.sort_unstable_by_key(
                    |e| {
                        let (team, j) = place(e.end);
                        (cs.part(team)[j].contact, e.end & 1)
                    },
                );
            }
        });
    });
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
    let lowest = |k: usize, now: &[u32], seen: &mut Vec<u32>| {
        seen.clear();
        let above = edges(k).iter().filter(|e| rank[e.other as usize] > rank[k]);
        seen.extend(above.map(|e| now[e.other as usize]));
        seen.sort_unstable();
        seen.iter().fold(0, |c, &s| if s == c { c + 1 } else { c })
    };
    // Note: only a body ranked below one that changed can change next, so later rounds look at those alone.
    let mut todo = par::fill(n, par::BODIES, |k| k as u32);
    let queued = par::fill(n, par::BODIES, |_| AtomicU32::new(0));
    for round in 1.. {
        let now = &*col;
        let changes: Vec<(u32, u32)> = par::collect(todo.len(), par::BODIES, |r| {
            let mut seen = Vec::new();
            let mut new = |&k: &u32| Some((k, lowest(k as usize, now, &mut seen)));
            todo[r]
                .iter()
                .filter_map(|k| new(k).filter(|&(k, c)| c != now[k as usize]))
                .collect()
        });
        if changes.is_empty() {
            break;
        }
        let out = Shared::new(col);
        par::split(changes.len(), par::BODIES, |r| {
            for &(k, c) in &changes[r] {
                // SAFETY: a body changes at most once a round.
                unsafe { out.write(k as usize, c) };
            }
        });
        todo = par::collect(changes.len(), par::BODIES, |r| {
            let below = changes[r].iter().flat_map(|&(k, _)| {
                let lower = edges(k as usize)
                    .iter()
                    .filter(move |e| rank[e.other as usize] < rank[k as usize]);
                lower.map(|e| e.other)
            });
            below
                .filter(|&j| queued[j as usize].swap(round, Ordering::Relaxed) != round)
                .collect()
        });
    }
    // Note: a counting sort over chunks, so each color keeps its bodies in order.
    const CHUNK: usize = 1024;
    let one = par::Work {
        grain: 1,
        per_thread: 4,
    };
    let part = |c: usize| (c * CHUNK..((c + 1) * CHUNK).min(n)).filter(|&k| rank[k] > 0);
    let col = &*col;
    let counts = par::fill(n.div_ceil(CHUNK), one, |c| {
        let mut h = Vec::new();
        for k in part(c) {
            let color = col[k] as usize;
            if h.len() <= color {
                h.resize(color + 1, 0);
            }
            h[color] += 1;
        }
        h
    });
    let colors = counts.iter().map(Vec::len).max().unwrap_or(0);
    let (mut at, mut start, mut sum) = (vec![vec![0u32; colors]; counts.len()], Vec::new(), 0);
    for color in 0..colors {
        start.push(sum as usize);
        for (at, h) in at.iter_mut().zip(&counts) {
            at[color] = sum;
            sum += h.get(color).copied().unwrap_or(0);
        }
    }
    start.push(sum as usize);
    let mut order = vec![0u32; sum as usize];
    let out = Shared::new(&mut order);
    par::split(counts.len(), one, |r| {
        for c in r {
            let mut at = at[c].clone();
            for k in part(c) {
                let color = col[k] as usize;
                // SAFETY: each chunk writes only the places its counts reserved.
                unsafe { out.write(at[color] as usize, k as u32) };
                at[color] += 1;
            }
        }
    });
    drop(out);
    let ranges = start.windows(2).map(|w| w[0]..w[1]).collect();
    (order, ranges)
}

/// The part of `0..n` team `t` takes, sized to its share of the threads.
pub(super) fn team_part(n: usize, t: usize) -> Range<usize> {
    let teams = par::teams();
    let size = |t: &par::Team| t.threads.len();
    let total: usize = teams.iter().map(size).sum();
    let before: usize = teams[..t].iter().map(size).sum();
    n * before / total..n * (before + size(&teams[t])) / total
}

fn outer(a: Vec3A, b: Vec3A) -> Mat3A {
    Mat3A::from_cols(a * b.x, a * b.y, a * b.z)
}

/// One Newton step on body `k`'s pose, with every other body held where it is.
pub(super) fn step_body<'a>(
    m: &Mover,
    k: u32,
    read: &impl Fn(u32) -> Delta,
    constraint: &impl Fn(u32) -> (&'a Constraint, &'a [Point]),
    edges: &[Edge],
    inv_h2: f32,
) -> Delta {
    let xk = read(k);
    let mh = m.mass * inv_h2;
    let mut lin = Mat3A::from_diagonal(Vec3::splat(mh));
    let mut ang = Mat3A::from(m.inertia) * inv_h2;
    let mut cross = Mat3A::ZERO;
    let mut g_lin = Vec3A::from(xk.p - m.target.p) * mh;
    let mut g_ang = ang * Vec3A::from(xk.r - m.target.r);
    for &Edge { end: e, other } in edges {
        let (c, points) = constraint(e);
        let is_b = e & 1 == 1;
        let xo = read(other);
        let (xa, xb) = if is_b { (xo, xk) } else { (xk, xo) };
        let sign = if is_b { 1.0 } else { -1.0 };
        let basis = c.basis();
        let dirs = [basis.x_axis, basis.y_axis, basis.z_axis];
        // Note: the linear and cross blocks are linear in each point's stiffness and arm, so they sum per row first.
        let (mut ks, mut kr, mut fs, mut torque) =
            (Vec3A::ZERO, [Vec3A::ZERO; 3], Vec3A::ZERO, Vec3A::ZERO);
        for p in points {
            let err = c.error(p, xa, xb);
            let (f, _) = c.force(p, err);
            let mut k = Vec3A::from(p.k);
            // Note: an open contact is only as stiff as it takes to cancel its force.
            if f.x == 0.0 && err.x > 0.0 {
                k.x = (-p.lambda.x / err.x).min(k.x);
            }
            let r = Vec3A::from(if is_b { p.rb } else { p.ra });
            for i in 0..3 {
                let ja = r.cross(dirs[i]);
                ang += outer(ja, ja * k[i]);
                kr[i] += r * k[i];
            }
            ks += k;
            fs += f;
            torque += r.cross(basis * f);
        }
        for i in 0..3 {
            lin += outer(dirs[i], dirs[i] * ks[i]);
            cross += outer(kr[i].cross(dirs[i]), dirs[i]);
        }
        g_lin += basis * fs * sign;
        g_ang += torque * sign;
        if c.rolling > 0.0 {
            let (f, _) = c.roll_force(c.turn(xa, xb), -fs.x);
            let (t1, t2) = (dirs[1], dirs[2]);
            ang += (outer(t1, t1) + outer(t2, t2)) * c.roll.k;
            g_ang += (t1 * f.x + t2 * f.y) * sign;
        }
    }
    let lin_inv = lin.inverse();
    let b = cross * lin_inv;
    let dr = (ang - b * cross.transpose()).inverse() * (g_ang - b * g_lin);
    let dp = lin_inv * (g_lin - cross.transpose() * dr);
    Delta {
        p: xk.p - Vec3::from(dp),
        r: xk.r - Vec3::from(dr),
    }
}

pub(super) fn update_dual(c: &mut Constraint, points: &mut [Point], read: &impl Fn(u32) -> Delta) {
    let (xa, xb) = (read(c.a), read(c.b));
    let mut normal = 0.0;
    for p in points {
        let err = c.error(p, xa, xb);
        let (f, held) = c.force(p, err);
        normal -= f.x;
        p.lambda = f.into();
        if f.x < 0.0 {
            p.k.x = (p.k.x + BETA * err.x.abs()).min(K_MAX);
            if held {
                p.k.y = (p.k.y + BETA * err.y.abs()).min(K_MAX);
                p.k.z = (p.k.z + BETA * err.z.abs()).min(K_MAX);
            }
        }
    }
    if c.rolling > 0.0 {
        let e = c.turn(xa, xb);
        let (f, held) = c.roll_force(e, normal);
        c.roll.lambda = f;
        if normal > 0.0 && held {
            c.roll.k = (c.roll.k + BETA * e.length()).min(K_MAX);
        }
    }
}
