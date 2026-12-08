//! A reader-writer lock where each thread counts its reads on its own cache line.
//! A shared reader count costs a ray cast 3 µs at 128 threads, because every core writes the same line.
//! A write waits for every thread's count to drain, so writes should be rare.

use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};

use parking_lot::{Mutex, MutexGuard};

const SLOTS: usize = 128;

#[repr(align(128))]
struct Slot(AtomicU32);

pub(crate) struct ReadMostly<T> {
    writing: AtomicBool,
    writer: Mutex<()>,
    readers: [Slot; SLOTS],
    value: UnsafeCell<T>,
}

// SAFETY: readers share `&T` and a writer has `&mut T` alone, like `RwLock`.
unsafe impl<T: Send + Sync> Sync for ReadMostly<T> {}

fn slot() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local!(static SLOT: usize = NEXT.fetch_add(1, Relaxed) % SLOTS);
    SLOT.with(|s| *s)
}

impl<T> ReadMostly<T> {
    pub const fn new(value: T) -> Self {
        Self {
            writing: AtomicBool::new(false),
            writer: Mutex::new(()),
            readers: [const { Slot(AtomicU32::new(0)) }; SLOTS],
            value: UnsafeCell::new(value),
        }
    }

    /// Note: a thread that reads again while it holds a read can deadlock with a writer.
    pub fn read(&self) -> Read<'_, T> {
        let count = &self.readers[slot()].0;
        loop {
            // Note: SeqCst here and in `write` means either the reader sees the writer or the writer sees the reader.
            count.fetch_add(1, SeqCst);
            if !self.writing.load(SeqCst) {
                return Read { lock: self, count };
            }
            count.fetch_sub(1, Release);
            while self.writing.load(Relaxed) {
                std::thread::yield_now();
            }
        }
    }

    pub fn write(&self) -> Write<'_, T> {
        let held = self.writer.lock();
        self.writing.store(true, SeqCst);
        for r in &self.readers {
            while r.0.load(SeqCst) != 0 {
                std::hint::spin_loop();
            }
        }
        Write {
            lock: self,
            _held: held,
        }
    }
}

pub(crate) struct Read<'a, T> {
    lock: &'a ReadMostly<T>,
    count: &'a AtomicU32,
}

impl<T> Deref for Read<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: no writer runs while this read is counted.
        unsafe { &*self.lock.value.get() }
    }
}

impl<T> Drop for Read<'_, T> {
    fn drop(&mut self) {
        self.count.fetch_sub(1, Release);
    }
}

pub(crate) struct Write<'a, T> {
    lock: &'a ReadMostly<T>,
    _held: MutexGuard<'a, ()>,
}

impl<T> Deref for Write<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: every read drained before this write began.
        unsafe { &*self.lock.value.get() }
    }
}

impl<T> DerefMut for Write<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: every read drained before this write began.
        unsafe { &mut *self.lock.value.get() }
    }
}

impl<T> Drop for Write<'_, T> {
    fn drop(&mut self) {
        self.lock.writing.store(false, Release);
    }
}
