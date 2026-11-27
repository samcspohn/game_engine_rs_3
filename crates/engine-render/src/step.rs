//! The plug-in point for per-world GPU features. See
//! [frame-loop](../../../docs/notes/frame-loop.md#adding-a-step).

use engine_core::component::World;
use vulkano::command_buffer::{AutoCommandBufferBuilder, PrimaryAutoCommandBuffer};

use crate::transform_gpu::WorldTransformGpu;

pub(crate) type Primary = AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>;

/// A higher level includes the ones below it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub(crate) enum Rebuild {
    #[default]
    None,
    /// Plan bases moved, rewritten in place.
    Plans,
    /// A recorded secondary changed.
    FrameSlots,
    /// A camera-bound buffer was reallocated.
    Cameras,
}

/// Points in the frame primary where a step can record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum At {
    /// Upload recording is done before staging returns to the host.
    Upload,
    /// Compute recording is after uploads and before any cull.
    Compute,
}

/// Transforms are included so per-world data can be indexed by slot.
pub(crate) struct StepCx<'a> {
    pub world: &'a World,
    pub transforms: &'a WorldTransformGpu,
}

pub(crate) trait GpuStep: Send + Sync {
    /// Buffer growth is done here, before the host wait.
    fn prepare(&mut self, _cx: &StepCx) -> Rebuild {
        Rebuild::None
    }
    /// Staging writes are done here, after the host wait.
    fn stage(&mut self, _cx: &StepCx, _slot: usize) {}
    /// Recording is limited to frame-slot rebuilds.
    fn record(&self, _at: At, _slot: usize, _b: &mut Primary) {}
}
