//! Contacts in the order the tree's leaves found them, each kept in the buffer of the thread that found it.
//! Nothing is copied into one list, and a pinned thread's buffer sits on its own node.

use std::ops::Range;

use engine_core::util::parallel::global;

use super::Contact;
use crate::par::{self, Shared, Work};

#[derive(Default)]
pub(super) struct Contacts {
    /// One per pool slot, written only by the thread that holds the slot.
    buffers: Vec<Vec<Contact>>,
    /// Each search call's run in leaf order.
    parts: Vec<Part>,
    len: usize,
}

/// A run of contacts in one buffer, starting at `at` there and at `first` in the whole list.
#[derive(Clone, Copy)]
struct Part {
    buffer: u32,
    at: u32,
    first: u32,
}

impl Contacts {
    /// Refills with what `f` appends for each range of `0..n`, in the order of the ranges.
    pub fn search(
        &mut self,
        n: usize,
        work: Work,
        f: impl Fn(Range<usize>, &mut Vec<Contact>) + Sync,
    ) {
        self.buffers
            .resize_with(global::num_threads() + 1, Vec::new);
        self.buffers.iter_mut().for_each(Vec::clear);
        let buffers = Shared::new(&mut self.buffers);
        let runs = par::collect(n, work, |r| {
            let slot = global::slot();
            // SAFETY: only the thread holding a slot uses it, and it runs one call at a time.
            let buffer = unsafe { buffers.get(slot) };
            let at = buffer.len();
            f(r, buffer);
            let len = buffer.len() - at;
            match len {
                0 => Vec::new(),
                _ => vec![(slot as u32, at as u32, len as u32)],
            }
        });
        let mut first = 0;
        self.parts = runs
            .into_iter()
            .map(|(buffer, at, len)| {
                let part = Part { buffer, at, first };
                first += len;
                part
            })
            .collect();
        self.len = first as usize;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn parts(&self) -> usize {
        self.parts.len()
    }

    pub fn part(&self, p: usize) -> &[Contact] {
        let Part { buffer, at, first } = self.parts[p];
        let end = self.parts.get(p + 1).map_or(self.len, |n| n.first as usize);
        &self.buffers[buffer as usize][at as usize..][..end - first as usize]
    }

    /// Where part `p` starts in the whole list.
    pub fn first(&self, p: usize) -> usize {
        self.parts[p].first as usize
    }

    pub fn get(&self, i: usize) -> &Contact {
        let p = part_of(&self.parts, i);
        &self.part(p)[i - self.first(p)]
    }

    /// Contacts `r`, each with its index.
    pub fn range(&self, r: Range<usize>) -> impl Iterator<Item = (usize, &Contact)> {
        let from = match r.is_empty() {
            true => self.parts.len(),
            false => part_of(&self.parts, r.start),
        };
        let all = (from..self.parts.len()).flat_map(move |p| {
            let first = self.first(p);
            self.part(p)
                .iter()
                .enumerate()
                .map(move |(j, c)| (first + j, c))
        });
        all.skip_while(move |(i, _)| *i < r.start)
            .take_while(move |(i, _)| *i < r.end)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Contact> {
        self.range(0..self.len).map(|(_, c)| c)
    }

    /// For writing from several threads, each at indices no other thread touches.
    pub fn shared(&mut self) -> Writer<'_> {
        Writer {
            buffers: self.buffers.iter_mut().map(|b| Shared::new(b)).collect(),
            parts: &self.parts,
        }
    }
}

fn part_of(parts: &[Part], i: usize) -> usize {
    parts.partition_point(|p| p.first as usize <= i) - 1
}

pub(super) struct Writer<'a> {
    buffers: Vec<Shared<'a, Contact>>,
    parts: &'a [Part],
}

impl Writer<'_> {
    /// SAFETY: no other thread uses contact `i` while the reference lives.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get(&self, i: usize) -> &mut Contact {
        let part = self.parts[part_of(self.parts, i)];
        let at = part.at as usize + i - part.first as usize;
        unsafe { self.buffers[part.buffer as usize].get(at) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn contacts_keep_the_order_of_the_ranges_that_found_them() {
        let _pool = super::super::tests::lock();
        let made = |i: usize, j: usize| Contact {
            key: (i * 4 + j) as u128,
            finder: i as u32,
            a: 0,
            b: 0,
            normal: Vec3::Y,
            friction: 0.0,
            restitution: 0.0,
            points: Default::default(),
            count: 0,
            rolling: 0.0,
            rolling_impulse: Vec3::ZERO,
            rolling_penalty: 0.0,
        };
        let mut found = Contacts::default();
        let work = Work {
            grain: 4,
            per_thread: 16,
        };
        found.search(10_000, work, |r, out| {
            out.extend(
                r.flat_map(|i| (0..i % 3).map(move |j| (i, j)))
                    .map(|(i, j)| made(i, j)),
            );
        });
        let want: Vec<u128> = (0..10_000usize)
            .flat_map(|i| (0..i % 3).map(move |j| (i * 4 + j) as u128))
            .collect();
        let keys = |it: &mut dyn Iterator<Item = &Contact>| it.map(|c| c.key).collect::<Vec<_>>();
        assert_eq!(found.len(), want.len());
        assert!(keys(&mut found.iter()) == want);
        assert!(found.parts() > 1, "the search ran as one call");
        for k in [0, 1, 777, want.len() - 1] {
            assert_eq!(found.get(k).key, want[k]);
        }
        let some: Vec<(usize, u128)> = found.range(500..2_500).map(|(i, c)| (i, c.key)).collect();
        assert!(some == (500..2_500).map(|i| (i, want[i])).collect::<Vec<_>>());
        let out = found.shared();
        // SAFETY: one thread writes here.
        unsafe { out.get(777) }.count = 3;
        assert_eq!(found.get(777).count, 3);
    }
}
