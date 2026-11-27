//! Per-frame stats published for game and editor code.
//!
//! The renderer knows the frame time and the swapchain extent; a component
//! reached through [`Component::update`](engine_core::Component::update)
//! knows neither — it receives `(dt, &Transform)` and nothing else. Same
//! global-static pattern as `asset::global` and `input`, for the same
//! reason: a component can reach a static but not `RenderContext`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

static DT: AtomicU32 = AtomicU32::new(0);
static FPS: AtomicU32 = AtomicU32::new(0);
static SCREEN_W: AtomicU32 = AtomicU32::new(0);
static SCREEN_H: AtomicU32 = AtomicU32::new(0);

/// When each recent frame started, reaching back just past `FPS_WINDOW`.
static FRAMES: Mutex<VecDeque<Instant>> = Mutex::new(VecDeque::new());
const FPS_WINDOW: Duration = Duration::from_secs(1);

/// Publish this frame's measurements. Called once per frame by the renderer,
/// before `worlds::sweep_all`, so a component's [`dt()`] agrees with the `dt` it
/// was handed.
pub(crate) fn publish(frame_start: Instant, dt: f32, extent: [u32; 2]) {
    DT.store(dt.to_bits(), Ordering::Relaxed);

    let mut frames = FRAMES.lock();
    frames.push_back(frame_start);
    while frames.len() > 2 && frame_start - frames[1] >= FPS_WINDOW {
        frames.pop_front();
    }
    let span = (frame_start - frames[0]).as_secs_f32();
    let fps = if span > 0.0 {
        (frames.len() - 1) as f32 / span
    } else {
        0.0
    };
    FPS.store(fps.to_bits(), Ordering::Relaxed);

    SCREEN_W.store(extent[0], Ordering::Relaxed);
    SCREEN_H.store(extent[1], Ordering::Relaxed);
}

/// Last frame's duration in seconds, clamped to 100 ms across stalls.
pub fn dt() -> f32 {
    f32::from_bits(DT.load(Ordering::Relaxed))
}

/// Frames per second over the last second of real time.
/// Note: not `1/dt()`, because `dt` is clamped and one frame's rate is too noisy to read.
pub fn fps() -> f32 {
    f32::from_bits(FPS.load(Ordering::Relaxed))
}

/// Swapchain extent in physical pixels — the UI's coordinate space.
pub fn screen() -> [f32; 2] {
    [
        SCREEN_W.load(Ordering::Relaxed) as f32,
        SCREEN_H.load(Ordering::Relaxed) as f32,
    ]
}
