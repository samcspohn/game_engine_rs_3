use std::cmp::Reverse;

use dary_heap::DaryHeap;
use parking_lot::Mutex;

pub struct Avail {
    pub data: DaryHeap<Reverse<u32>, 4>,
    new_ids: Mutex<Vec<Reverse<u32>>>,
}
impl Avail {
    pub fn new() -> Self {
        Self {
            data: DaryHeap::new(),
            new_ids: Mutex::new(Vec::new()),
        }
    }
    pub fn commit(&mut self) {
        let mut a = self.new_ids.lock();
        for i in a.drain(..) {
            self.data.push(i);
        }
    }
    pub fn push(&self, i: u32) {
        self.new_ids.lock().push(Reverse(i));
        // self.data.push(Reverse(i));
    }
    pub fn pop(&mut self) -> Option<u32> {
        match self.data.pop() {
            Some(Reverse(a)) => Some(a),
            None => None,
        }
    }
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Frees every slot of `ids` at once, with no lock.
    pub fn extend(&mut self, ids: &[u32]) {
        self.new_ids
            .get_mut()
            .extend(ids.iter().map(|&i| Reverse(i)));
    }

    /// The `n` lowest free slots in ascending order, or every free slot if there are fewer.
    /// Note: a large take selects instead of popping, so it costs one pass over the free list.
    pub fn take(&mut self, n: usize) -> Vec<u32> {
        if n * 16 < self.data.len() + self.new_ids.get_mut().len() {
            self.commit();
            return (0..n).map_while(|_| self.pop()).collect();
        }
        let mut free = std::mem::take(&mut self.data).into_vec();
        free.append(self.new_ids.get_mut());
        if n < free.len() {
            free.select_nth_unstable_by_key(n, |r| r.0);
            self.data = DaryHeap::from(free.split_off(n));
        }
        let mut ids: Vec<u32> = free.into_iter().map(|r| r.0).collect();
        ids.sort_unstable();
        ids
    }
}
