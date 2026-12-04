//! `avbd`'s solve run block by block, selected with `ENGINE_PHYSICS=islands` or `islands-async`.
//!
//! A block is a run of whole small islands, or a piece of a big one. One
//! thread solves a block's bodies in order, so a block needs no coloring.
//! `islands` colors the blocks so two that touch never run at once, and
//! `islands-async` lets them run and read each other's bodies as they go.
//! See docs/notes/physics-million-awake.md.

use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use glam::{Quat, Vec3};

use super::avbd::{self, Constraint, Cut, Delta, Edge, Mover, TEAM_BITS};
use super::bvh::{Sort, radix_sort};
use super::contacts::Contacts;
use super::{Body, Laps, NONE, find, union};
use crate::par::{self, Placed, Shared, Work};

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
    constraints: Placed<Constraint>,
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
            constraints: Placed::default(),
            edges: Placed::default(),
            offsets: Placed::default(),
        }
    }
}

/// Slots and constraints are places in `team`'s parts.
#[derive(Clone)]
struct Block {
    team: usize,
    bodies: Range<u32>,
    constraints: Range<u32>,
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
        constraints,
        edges,
        offsets,
    } = scratch;
    let (exact, size) = (*exact, *block);
    let n = awake.len();
    assert!(n < 1 << 30, "the radix sort keys islands by 30 bits");
    let all = &*bodies;
    let solved = par::fill(n, par::BODIES, |k| avbd::solved(&all[awake[k] as usize]));
    let at = par::invert(all.len(), NONE, awake, |k| k as u32);

    // Islands, in tree order of their first body, each listing its bodies in tree order.
    let parent = par::fill(n, par::BODIES, |k| AtomicU32::new(k as u32));
    par::split(contacts.len(), par::BODIES, |r| {
        for (_, c) in contacts.range(r) {
            let (a, b) = (at[c.a as usize], at[c.b as usize]);
            if a != NONE && b != NONE && solved[a as usize] && solved[b as usize] {
                union(&parent, a, b);
            }
        }
    });
    par::collect_into(&mut members.keys, n, par::BODIES, |r| {
        let mine = r.filter(|&k| solved[k]);
        mine.map(|k| (find(&parent, k as u32), k as u32)).collect()
    });
    radix_sort(members);
    let members = &members.keys;
    let m = members.len();
    let unsolved: Vec<u32> = par::collect(n, par::BODIES, |r| {
        r.filter(|&k| !solved[k]).map(|k| k as u32).collect()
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
    let body = |s: usize| {
        let k = match s {
            0 => return None,
            s if s <= m => members[s - 1].1,
            s => unsolved[s - 1 - m],
        };
        Some(&all[awake[k as usize] as usize])
    };
    let is_solved = |s: u32| s >= 1 && s as usize <= m;

    // An island up to `WHOLE` pieces stays whole, in a block with its neighbours in tree order.
    // A bigger one is cut every `size` bodies. A block is a run of members with one key.
    let mut starts = par::fill(n, par::BODIES, |_| 0u32);
    let mut ends = par::fill(n, par::BODIES, |_| 0u32);
    {
        let (s_out, e_out) = (Shared::new(&mut starts), Shared::new(&mut ends));
        par::split(m, par::BODIES, |r| {
            for i in r {
                let root = members[i].0 as usize;
                // SAFETY: only an island's first and last members write its root's entries.
                if i == 0 || members[i - 1].0 != members[i].0 {
                    unsafe { s_out.write(root, i as u32) };
                }
                if i + 1 == m || members[i + 1].0 != members[i].0 {
                    unsafe { e_out.write(root, i as u32 + 1) };
                }
            }
        });
    }
    let keep = WHOLE * size;
    let piece = |i: usize| {
        let root = members[i].0 as usize;
        let (s, e) = (starts[root] as usize, ends[root] as usize);
        let cut = if e - s <= keep { 0 } else { 1 + (i - s) / size };
        ((s / keep) as u64) << 32 | cut as u64
    };
    let firsts: Vec<u32> = par::collect(m, par::BODIES, |r| {
        let first = r.filter(|&i| i == 0 || piece(i) != piece(i - 1));
        first.map(|i| i as u32).collect()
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
        body(cut.0[t] + j).map_or(avbd::STILL, |b| avbd::mover_for(b, gravity, dt))
    });
    x.fill(&lens, par::BODIES, |t, j| {
        Pose::new(body(cut.0[t] + j).map_or(Delta::default(), |b| avbd::coast(b, dt)))
    });

    // Note: a contact on a seam has a copy in both blocks, and the copy in its first solved body's block gives its forces back.
    par::collect_into(&mut entries.keys, contacts.len(), par::BODIES, |r| {
        let mut out = Vec::new();
        for (i, c) in contacts.range(r) {
            let (a, b) = (slot_by_body[c.a as usize], slot_by_body[c.b as usize]);
            let ba = is_solved(a).then(|| block_of(a));
            if let Some(ba) = ba {
                out.push((ba as u32, 2 * i as u32));
            }
            let bb = is_solved(b).then(|| block_of(b));
            if let Some(bb) = bb.filter(|&bb| Some(bb) != ba) {
                out.push((bb as u32, 2 * i as u32 + 1));
            }
        }
        out
    });
    radix_sort(entries);
    let entries = &entries.keys;
    let con_first = par::fill(nb + 1, par::BODIES, |b| {
        entries.partition_point(|e| (e.0 as usize) < b)
    });
    let team_cons = |t: usize| con_first[cuts[t]]..con_first[cuts[t + 1]];
    let blocks: Vec<Block> = (0..teams)
        .flat_map(|t| (cuts[t]..cuts[t + 1]).map(move |b| (t, b)))
        .map(|(t, b)| {
            let base = team_cons(t).start;
            Block {
                team: t,
                bodies: first_slot(b) as u32..first_slot(b + 1) as u32,
                constraints: (con_first[b] - base) as u32..(con_first[b + 1] - base) as u32,
            }
        })
        .collect();

    let points_on = par::fill(slots, par::BODIES, |_| AtomicU32::new(0));
    par::split(contacts.len(), par::BODIES, |r| {
        for (_, c) in contacts.range(r) {
            for end in [c.a, c.b] {
                let s = slot_by_body[end as usize] as usize;
                points_on[s].fetch_add(c.count as u32, Ordering::Relaxed);
            }
        }
    });
    let mover = |k: u32| {
        let (t, j) = cut.at(k as usize);
        &movers.part(t)[j]
    };
    let con_lens: Vec<usize> = (0..teams).map(|t| team_cons(t).len()).collect();
    constraints.fill(&con_lens, par::CONSTRAINTS, |t, j| {
        let (_, e) = entries[team_cons(t).start + j];
        let i = (e >> 1) as usize;
        let c = contacts.get(i);
        let (a, b) = (slot_by_body[c.a as usize], slot_by_body[c.b as usize]);
        let positions = (all[c.a as usize].position, all[c.b as usize].position);
        let end = |k: u32| (mover(k).mass, points_on[k as usize].load(Ordering::Relaxed));
        let floors = avbd::floors(end(a), end(b), gravity, dt);
        let gives_back = e & 1 == 0 || !is_solved(a);
        let contact = if gives_back { i as u32 } else { NONE };
        avbd::prepare(c, contact, a, b, positions, &floors)
    });

    // Each body's edges, in its block's constraint order, so sums come out the same on any thread count.
    let ends_in = |bl: &Block| {
        let cs =
            &constraints.part(bl.team)[bl.constraints.start as usize..bl.constraints.end as usize];
        let own = |k: u32| bl.bodies.contains(&k) as u32;
        cs.iter().map(|c| own(c.a) + own(c.b)).sum::<u32>()
    };
    let counts = par::fill(nb, ONE, |b| ends_in(&blocks[b]));
    let mut edge_first = vec![0u32; nb];
    let mut totals = vec![0usize; teams];
    for t in 0..teams {
        let mut sum = 0;
        for b in cuts[t]..cuts[t + 1] {
            edge_first[b] = sum;
            sum += counts[b];
        }
        totals[t] = sum as usize;
    }
    let off_lens: Vec<usize> = lens.iter().map(|l| l + 1).collect();
    offsets.fill(&off_lens, par::BODIES, |t, j| match (t, j) {
        (0, 0) => 0,
        _ => totals[t] as u32,
    });
    edges.fill(&totals, par::BODIES, |_, _| Edge::default());
    let neighbours: Vec<Vec<u32>> = {
        let (edge_out, off_out) = (edges.shared(), offsets.shared());
        par::fill(nb, ONE, |b| {
            let bl = &blocks[b];
            let t = bl.team;
            let own = bl.bodies.clone();
            let mut cursor = vec![0u32; own.len()];
            let cs = &constraints.part(t);
            let mine = bl.constraints.clone();
            for c in mine.clone().map(|j| &cs[j as usize]) {
                for k in [c.a, c.b].into_iter().filter(|k| own.contains(k)) {
                    cursor[(k - own.start) as usize] += 1;
                }
            }
            let mut at = edge_first[b];
            for (i, slot) in cursor.iter_mut().enumerate() {
                // SAFETY: a block writes the offsets of its own bodies.
                unsafe { off_out[t].write(own.start as usize - cut.0[t] + i, at) };
                at += std::mem::replace(slot, at);
            }
            let mut near = Vec::new();
            for j in mine {
                let c = &cs[j as usize];
                for (side, k, other) in [(0, c.a, c.b), (1, c.b, c.a)] {
                    if !own.contains(&k) {
                        continue;
                    }
                    let end = j << (TEAM_BITS + 1) | (t as u32) << 1 | side;
                    let i = (k - own.start) as usize;
                    // SAFETY: a block writes the edges of its own bodies.
                    unsafe { edge_out[t].write(cursor[i] as usize, Edge { end, other }) };
                    cursor[i] += 1;
                    if is_solved(other) && !own.contains(&other) {
                        near.push(block_of(other) as u32);
                    }
                }
            }
            near.sort_unstable();
            near.dedup();
            near
        })
    };
    laps.lap("islands prepare");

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
    let cs = constraints.shared();
    let sweep = |b: usize| {
        let bl = &blocks[b];
        let cs = &cs[bl.team];
        // SAFETY: a block's constraints are its own, and one thread runs a block at a time.
        let constraint = |end: u32| unsafe { &*cs.get((end >> (TEAM_BITS + 1)) as usize) };
        for k in bl.bodies.clone() {
            let next = avbd::step_body(mover(k), k, &read, &constraint, edges_of(k), inv_h2);
            pose(k).store(next);
        }
        for j in bl.constraints.clone() {
            // SAFETY: as above.
            avbd::update_dual(unsafe { cs.get(j as usize) }, &read);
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
    drop(cs);
    laps.lap("islands solve");

    let out = contacts.shared();
    par::on_teams(|t| {
        let cs = constraints.part(t);
        par::split(cs.len(), par::CONSTRAINTS, |r| {
            for c in cs[r].iter().filter(|c| c.contact != NONE) {
                // SAFETY: only one copy of each contact gives its forces back.
                avbd::give_back(c, unsafe { out.get(c.contact as usize) });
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
