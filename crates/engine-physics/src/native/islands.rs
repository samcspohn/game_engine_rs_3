//! `avbd`'s solve run block by block, selected with `ENGINE_PHYSICS=islands` or `islands-async`.
//!
//! A block is a run of whole small islands, or a piece of a big one. One
//! thread solves a block's bodies in order, so a block needs no coloring.
//! `islands` colors the blocks so two that touch never run at once, and
//! `islands-async` lets them run and read each other's bodies as they go.
//! See docs/notes/physics-million-awake.md.

use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use glam::{Quat, Vec3};

use super::avbd::{self, Constraint, Cut, Delta, Edge, Mover, Point, TEAM_BITS};
use super::bvh::{Sort, radix_sort};
use super::contacts::Contacts;
use super::{Body, Laps, NONE, find, union};
use crate::par::{self, Placed, Shared, Work};

/// The bits a key below `n` needs.
fn bits(n: usize) -> u32 {
    usize::BITS - n.leading_zeros()
}

/// How many pieces' worth of bodies an island may hold and still stay whole.
const WHOLE: usize = 4;

const ONE: Work = Work {
    grain: 1,
    per_thread: 1,
};

/// How many bodies a piece of a big island holds, from `ENGINE_ISLAND_BLOCK`.
/// Note: smaller pieces give each block color more blocks to run at once, but more seams.
pub(super) fn block_size() -> usize {
    static SIZE: OnceLock<usize> = OnceLock::new();
    *SIZE.get_or_init(|| {
        let set = std::env::var("ENGINE_ISLAND_BLOCK").ok();
        set.map_or(512, |n| {
            n.parse().expect("ENGINE_ISLAND_BLOCK must be a number")
        })
    })
}

/// A body's motion, which a block reads across a seam while its own block writes it.
#[derive(Default)]
struct Pose([AtomicU32; 6]);

impl Pose {
    fn new(d: Delta) -> Self {
        let p = Self::default();
        p.store(d);
        p
    }

    fn load(&self) -> Delta {
        let f = |i: usize| f32::from_bits(self.0[i].load(Ordering::Relaxed));
        Delta {
            p: Vec3::new(f(0), f(1), f(2)),
            r: Vec3::new(f(3), f(4), f(5)),
        }
    }

    fn store(&self, d: Delta) {
        let v = [d.p.x, d.p.y, d.p.z, d.r.x, d.r.y, d.r.z];
        for (a, v) in self.0.iter().zip(v) {
            a.store(v.to_bits(), Ordering::Relaxed);
        }
    }
}

/// Buffers kept from step to step, one part per team on the team's node.
pub(super) struct Scratch {
    /// Blocks that touch take turns, so the result is the same on any thread count.
    exact: bool,
    block: usize,
    members: Sort,
    entries: Sort,
    movers: Placed<Mover>,
    x: Placed<Pose>,
    positions: Placed<Vec3>,
    constraints: Placed<Constraint>,
    points: Placed<Point>,
    edges: Placed<Edge>,
    offsets: Placed<u32>,
}

impl Scratch {
    pub(super) fn new(exact: bool, block: usize) -> Self {
        Self {
            exact,
            block: block.max(1),
            members: Sort::default(),
            entries: Sort::default(),
            movers: Placed::default(),
            x: Placed::default(),
            positions: Placed::default(),
            constraints: Placed::default(),
            points: Placed::default(),
            edges: Placed::default(),
            offsets: Placed::default(),
        }
    }
}

/// What the step needs of an awake body, read once from it.
struct Start {
    mover: Mover,
    coast: Delta,
    position: Vec3,
}

/// Slots and constraints are places in `team`'s parts.
#[derive(Clone)]
struct Block {
    team: usize,
    bodies: Range<u32>,
    constraints: Range<u32>,
    /// Where its points and its bodies' edges start.
    points: u32,
    edges: u32,
}

/// A contact's copy in a block: the contact, its point count, whether both ends are in the block, and which end's block it is.
#[derive(Clone, Copy)]
struct Entry(u32);

impl Entry {
    fn pack(contact: usize, count: usize, both: bool, side: u32) -> u32 {
        (contact as u32) << 5 | (count as u32) << 2 | (both as u32) << 1 | side
    }

    fn contact(self) -> usize {
        (self.0 >> 5) as usize
    }

    fn count(self) -> u32 {
        self.0 >> 2 & 7
    }

    fn both(self) -> bool {
        self.0 >> 1 & 1 == 1
    }

    fn side(self) -> u32 {
        self.0 & 1
    }
}

/// Moves every body in `awake` through one step of `dt`, and stores each contact's forces for the next.
pub(super) fn solve(
    scratch: &mut Scratch,
    bodies: &mut [Body],
    awake: &[u32],
    contacts: &mut Contacts,
    gravity: Vec3,
    dt: f32,
    laps: &mut Laps,
) {
    let Scratch {
        exact,
        block,
        members,
        entries,
        movers,
        x,
        positions,
        constraints,
        points,
        edges,
        offsets,
    } = scratch;
    let (exact, size) = (*exact, *block);
    let n = awake.len();
    assert!(n < 1 << 30, "the radix sort keys islands by 30 bits");
    let all = &*bodies;
    // Note: the only pass that reads the bodies, because each one is a few cache lines at a random place.
    let start = par::fill(n, par::BODIES, |k| {
        let b = &all[awake[k] as usize];
        Start {
            mover: avbd::mover_for(b, gravity, dt),
            coast: avbd::coast(b, dt),
            position: b.position,
        }
    });
    let solved = |k: usize| start[k].mover.mass > 0.0;
    let at = par::invert(all.len(), NONE, awake, |k| k as u32);

    // Islands, in tree order of their first body, each listing its bodies in tree order.
    let parent = par::fill(n, par::BODIES, |k| AtomicU32::new(k as u32));
    par::split(contacts.len(), par::BODIES, |r| {
        for (_, c) in contacts.range(r) {
            let (a, b) = (at[c.a as usize], at[c.b as usize]);
            if a != NONE && b != NONE && solved(a as usize) && solved(b as usize) {
                union(&parent, a, b);
            }
        }
    });
    par::collect_into(&mut members.keys, n, par::BODIES, |r| {
        let mine = r.filter(|&k| solved(k));
        mine.map(|k| (find(&parent, k as u32), k as u32)).collect()
    });
    radix_sort(members, bits(n));
    let members = &members.keys;
    let m = members.len();
    let unsolved: Vec<u32> = par::collect(n, par::BODIES, |r| {
        r.filter(|&k| !solved(k)).map(|k| k as u32).collect()
    });
    let slots = 1 + m + unsolved.len();
    // Note: slot 0 stands in for every body that doesn't move, then come the solved, then the rest.
    let mut slot_of = par::fill(n, par::BODIES, |_| 0u32);
    {
        let out = Shared::new(&mut slot_of);
        par::split(m, par::BODIES, |r| {
            for i in r {
                // SAFETY: each body is listed once.
                unsafe { out.write(members[i].1 as usize, i as u32 + 1) };
            }
        });
        par::split(unsolved.len(), par::BODIES, |r| {
            for j in r {
                // SAFETY: as above.
                unsafe { out.write(unsolved[j] as usize, (1 + m + j) as u32) };
            }
        });
    }
    let slot_by_body = par::invert(all.len(), 0, awake, |k| slot_of[k]);
    let begun = |s: usize| match s {
        0 => None,
        s if s <= m => Some(&start[members[s - 1].1 as usize]),
        s => Some(&start[unsolved[s - 1 - m] as usize]),
    };
    let is_solved = |s: u32| s >= 1 && s as usize <= m;

    // An island up to `WHOLE` pieces stays whole, in a block with the islands after it in tree order,
    // until the block passes a multiple of `WHOLE` pieces. A bigger island is cut every `size` bodies.
    let heads: Vec<u32> = par::collect(m, par::BODIES, |r| {
        let head = r.filter(|&i| i == 0 || members[i - 1].0 != members[i].0);
        head.map(|i| i as u32).collect()
    });
    let island = |h: usize| heads[h] as usize..heads.get(h + 1).map_or(m, |&e| e as usize);
    let keep = WHOLE * size;
    let big = |h: usize| island(h).len() > keep;
    let firsts: Vec<u32> = par::collect(heads.len(), par::BODIES, |r| {
        let mut out = Vec::new();
        for h in r {
            let i = island(h);
            if h == 0 || big(h) || big(h - 1) || i.start / keep != island(h - 1).start / keep {
                out.push(i.start as u32);
            }
            if big(h) {
                out.extend((i.start + size..i.end).step_by(size).map(|s| s as u32));
            }
        }
        out
    });
    let nb = firsts.len();
    let first_slot = |b: usize| 1 + firsts.get(b).map_or(m, |&f| f as usize);
    let block_of = |s: u32| firsts.partition_point(|&f| f < s) - 1;

    // Teams take whole blocks, about their share of the bodies each.
    let teams = par::teams().len();
    let mut cuts = vec![0];
    for t in 1..teams {
        let target = avbd::team_part(m, t).start as u32;
        cuts.push(firsts.partition_point(|&f| f < target));
    }
    cuts.push(nb);
    let mut team_slots = vec![0];
    team_slots.extend((1..teams).map(|t| first_slot(cuts[t])));
    team_slots.push(slots);
    let cut = Cut(team_slots);
    let lens = cut.lens();
    laps.lap("islands group");

    movers.fill(&lens, par::BODIES, |t, j| {
        begun(cut.0[t] + j).map_or(avbd::STILL, |b| b.mover)
    });
    x.fill(&lens, par::BODIES, |t, j| {
        Pose::new(begun(cut.0[t] + j).map_or(Delta::default(), |b| b.coast))
    });
    positions.fill(&lens, par::BODIES, |t, j| {
        begun(cut.0[t] + j).map_or(Vec3::ZERO, |b| b.position)
    });
    laps.lap("islands movers");

    // Note: a contact on a seam has a copy in both blocks, and the copy in its first solved body's block gives its forces back.
    assert!(
        contacts.len() < 1 << 27,
        "an entry packs a contact in 27 bits"
    );
    let points_on = par::fill(slots, par::BODIES, |_| AtomicU32::new(0));
    par::collect_into(&mut entries.keys, contacts.len(), par::BODIES, |r| {
        let mut out = Vec::new();
        for (i, c) in contacts.range(r) {
            let (a, b) = (slot_by_body[c.a as usize], slot_by_body[c.b as usize]);
            for s in [a, b] {
                points_on[s as usize].fetch_add(c.count as u32, Ordering::Relaxed);
            }
            let ba = is_solved(a).then(|| block_of(a));
            let bb = is_solved(b).then(|| block_of(b));
            let entry = |both: bool, side: u32| Entry::pack(i, c.count, both, side);
            if let Some(ba) = ba {
                out.push((ba as u32, entry(bb == Some(ba), 0)));
            }
            if let Some(bb) = bb.filter(|&bb| Some(bb) != ba) {
                out.push((bb as u32, entry(false, 1)));
            }
        }
        out
    });
    radix_sort(entries, bits(nb));
    let entries = &entries.keys;
    let con_first = par::fill(nb + 1, par::BODIES, |b| {
        entries.partition_point(|e| (e.0 as usize) < b)
    });
    let team_cons = |t: usize| con_first[cuts[t]]..con_first[cuts[t + 1]];
    // Each block's points and edges, then where they start in its team's parts.
    let sizes: Vec<(u32, u32)> = par::fill(nb, ONE, |b| {
        let mine = entries[con_first[b]..con_first[b + 1]].iter();
        mine.fold((0, 0), |(p, e), &(_, x)| {
            let x = Entry(x);
            (p + x.count(), e + 1 + x.both() as u32)
        })
    });
    let (mut firsts_in, mut point_lens, mut edge_lens) =
        (vec![(0, 0); nb], vec![0; teams], vec![0; teams]);
    for t in 0..teams {
        let (mut p, mut e) = (0, 0);
        for b in cuts[t]..cuts[t + 1] {
            firsts_in[b] = (p, e);
            (p, e) = (p + sizes[b].0, e + sizes[b].1);
        }
        (point_lens[t], edge_lens[t]) = (p as usize, e as usize);
    }
    let blocks: Vec<Block> = (0..teams)
        .flat_map(|t| (cuts[t]..cuts[t + 1]).map(move |b| (t, b)))
        .map(|(t, b)| {
            let base = team_cons(t).start;
            Block {
                team: t,
                bodies: first_slot(b) as u32..first_slot(b + 1) as u32,
                constraints: (con_first[b] - base) as u32..(con_first[b + 1] - base) as u32,
                points: firsts_in[b].0,
                edges: firsts_in[b].1,
            }
        })
        .collect();
    laps.lap("islands entries");

    let mover = |k: u32| {
        let (t, j) = cut.at(k as usize);
        &movers.part(t)[j]
    };
    let position = |k: u32| {
        let (t, j) = cut.at(k as usize);
        positions.part(t)[j]
    };
    let off_lens: Vec<usize> = lens.iter().map(|l| l + 1).collect();
    offsets.fill(&off_lens, par::BODIES, |t, j| match (t, j) {
        (0, 0) => 0,
        _ => edge_lens[t] as u32,
    });
    let con_lens: Vec<usize> = (0..teams).map(|t| team_cons(t).len()).collect();
    let mut neighbours: Vec<Vec<u32>> = vec![Vec::new(); nb];
    let (off_out, near_out) = (offsets.shared(), Shared::new(&mut neighbours));
    // Note: one pass per block writes its constraints, points, edges and offsets, on its team's node.
    let build = |cs: &[Shared<'_, MaybeUninit<Constraint>>],
                 ps: &[Shared<'_, MaybeUninit<Point>>],
                 es: &[Shared<'_, MaybeUninit<Edge>>]| {
        let block = |b: usize| {
            let bl = &blocks[b];
            let (t, own) = (bl.team, bl.bodies.clone());
            let base = team_cons(t).start;
            let mut count = vec![0u32; own.len()];
            let mut made_ends = Vec::with_capacity(bl.constraints.len());
            let mut at = bl.points as usize;
            for j in bl.constraints.clone() {
                let x = Entry(entries[base + j as usize].1);
                let c = contacts.get(x.contact());
                let (a, b) = (slot_by_body[c.a as usize], slot_by_body[c.b as usize]);
                // Note: a body that doesn't move is read from its own place, as slot 0 holds no position.
                let place = |s: u32, body: u32| match s {
                    0 => all[body as usize].position,
                    s => position(s),
                };
                let end = |k: u32| (mover(k).mass, points_on[k as usize].load(Ordering::Relaxed));
                let floors = avbd::floors(end(a), end(b), gravity, dt);
                let gives_back = x.side() == 0 || !is_solved(a);
                let contact = if gives_back { x.contact() as u32 } else { NONE };
                // SAFETY: a block writes its own constraints, points, edges and offsets.
                let out = unsafe { ps[t].slice(at..at + c.count) };
                let made = avbd::prepare(
                    c,
                    contact,
                    a,
                    b,
                    (place(a, c.a), place(b, c.b)),
                    &floors,
                    at as u32,
                    out,
                );
                at += c.count;
                for k in [a, b].into_iter().filter(|k| own.contains(k)) {
                    count[(k - own.start) as usize] += 1;
                }
                unsafe { cs[t].get(j as usize).write(made) };
                made_ends.push((j, a, b));
            }
            let mut at = bl.edges;
            for (i, slot) in count.iter_mut().enumerate() {
                unsafe { off_out[t].write(own.start as usize - cut.0[t] + i, at) };
                at += std::mem::replace(slot, at);
            }
            let mut near = Vec::new();
            for (j, a, b) in made_ends {
                for (side, k, other) in [(0, a, b), (1, b, a)] {
                    if !own.contains(&k) {
                        continue;
                    }
                    let end = j << (TEAM_BITS + 1) | (t as u32) << 1 | side;
                    let i = (k - own.start) as usize;
                    unsafe { es[t].get(count[i] as usize).write(Edge { end, other }) };
                    count[i] += 1;
                    if is_solved(other) && !own.contains(&other) {
                        near.push(block_of(other) as u32);
                    }
                }
            }
            near.sort_unstable();
            near.dedup();
            unsafe { near_out.write(b, near) };
        };
        par::on_teams(|t| {
            par::split(cuts[t + 1] - cuts[t], ONE, |r| {
                r.for_each(|b| block(cuts[t] + b))
            });
        });
    };
    // SAFETY: the blocks cover every constraint, point and edge, and each writes all of its own.
    unsafe {
        constraints.write_all(&con_lens, |cs| {
            points.write_all(&point_lens, |ps| {
                edges.write_all(&edge_lens, |es| build(cs, ps, es))
            })
        })
    };
    drop((off_out, near_out));
    laps.lap("islands build");

    let inv_h2 = 1.0 / (dt * dt);
    let iterations = avbd::iterations();
    let pose = |k: u32| {
        let (t, j) = cut.at(k as usize);
        &x.part(t)[j]
    };
    let read = |k: u32| pose(k).load();
    let edges_of = |k: u32| {
        let (t, j) = cut.at(k as usize);
        let off = offsets.part(t);
        &edges.part(t)[off[j] as usize..off[j + 1] as usize]
    };
    let (cs, ps) = (constraints.shared(), points.shared());
    let sweep = |b: usize| {
        let bl = &blocks[b];
        let (cs, ps) = (&cs[bl.team], &ps[bl.team]);
        // SAFETY: a block's constraints and points are its own, and one thread runs a block at a time.
        let constraint = |end: u32| unsafe {
            let c = &*cs.get((end >> (TEAM_BITS + 1)) as usize);
            (c, &*ps.slice(c.points()))
        };
        for k in bl.bodies.clone() {
            let next = avbd::step_body(mover(k), k, &read, &constraint, edges_of(k), inv_h2);
            pose(k).store(next);
        }
        for j in bl.constraints.clone() {
            // SAFETY: as above.
            let c = unsafe { cs.get(j as usize) };
            avbd::update_dual(c, unsafe { ps.slice(c.points()) }, &read);
        }
    };
    if exact {
        // Note: a block that touches no other runs all its iterations at once, while its data is in cache.
        let lone: Vec<usize> = (0..nb).filter(|&b| neighbours[b].is_empty()).collect();
        par::split(lone.len(), ONE, |r| {
            for &b in &lone[r] {
                (0..iterations).for_each(|_| sweep(b));
            }
        });
        // Note: blocks that touch get different colors, and a color's blocks run while the others wait.
        let mut color = vec![0u32; nb];
        let mut seen = Vec::new();
        for b in 0..nb {
            seen.clear();
            let before = neighbours[b].iter().filter(|&&o| (o as usize) < b);
            seen.extend(before.map(|&o| color[o as usize]));
            seen.sort_unstable();
            color[b] = seen.iter().fold(0, |c, &s| if s == c { c + 1 } else { c });
        }
        let colors = color.iter().max().map_or(0, |c| *c as usize + 1);
        let mut lists = vec![Vec::new(); colors];
        let seamed = (0..nb).filter(|&b| !neighbours[b].is_empty());
        seamed.for_each(|b| lists[color[b] as usize].push(b));
        let sizes: Vec<usize> = (0..iterations as usize * colors)
            .map(|p| lists[p % colors].len())
            .collect();
        par::split_phases(&sizes, ONE, |p, r| {
            lists[p % colors][r].iter().for_each(|&b| sweep(b))
        });
    } else {
        par::split(nb, ONE, |r| {
            for b in r {
                (0..iterations).for_each(|_| sweep(b));
            }
        });
    }
    drop((cs, ps));
    laps.lap("islands solve");

    let out = contacts.shared();
    par::on_teams(|t| {
        let (cs, ps) = (constraints.part(t), points.part(t));
        par::split(cs.len(), par::CONSTRAINTS, |r| {
            for c in cs[r].iter().filter(|c| c.contact != NONE) {
                // SAFETY: only one copy of each contact gives its forces back.
                avbd::give_back(c, &ps[c.points()], unsafe { out.get(c.contact as usize) });
            }
        });
    });
    let bs = Shared::new(bodies);
    par::split(n, par::BODIES, |r| {
        for k in r {
            // SAFETY: `awake` lists each body once.
            let b = unsafe { bs.get(awake[k] as usize) };
            let d = read(slot_of[k]);
            (b.velocity, b.spin) = (d.p / dt, d.r / dt);
            b.position += d.p;
            b.rotation = (Quat::from_scaled_axis(d.r) * b.rotation).normalize();
        }
    });
    laps.lap("islands finish");
}
