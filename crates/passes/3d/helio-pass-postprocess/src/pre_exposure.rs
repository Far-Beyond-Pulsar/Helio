//! The exposure back on the CPU, for the pre-exposure of the frames to come
//! (`helio_frame_api::color::PreExposure`). The settings that decide it may be
//! blended on the GPU, so it is the shader's own (`cs_pre_exposure`), read back
//! without waiting and so some frames late.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use helio_core::gpu_cache::{PooledBuffer, ReadbackPool};
use helio_core::CommandRecorder;
use helio_frame_api::color::PreExposure;

/// Where `cs_pre_exposure` leaves the exposure in the pass's `avg_luminance`.
const EXPOSURE_OFFSET: u64 = 16;

struct Pending {
    buffer: PooledBuffer,
    ready: Arc<AtomicBool>,
    /// Asked to map: once the frame that recorded the copy is submitted.
    mapping: bool,
}

pub(crate) struct ExposureReadback {
    pub(crate) pre_exposure: PreExposure,
    readbacks: ReadbackPool,
    pending: Option<Pending>,
}

impl ExposureReadback {
    pub(crate) fn new() -> Self {
        let pre_exposure = PreExposure::default();
        // Held at 1 until the temporal resolve scales its history from one
        // pre-exposure to the next: what it kept would be too bright or too
        // dark by the difference.
        pre_exposure.hold(Some(0));
        Self {
            pre_exposure,
            readbacks: ReadbackPool::new("PostProcess Exposure Readback"),
            pending: None,
        }
    }

    /// Takes the exposure last asked for, if it has come back.
    pub(crate) fn receive(&mut self) {
        let Some(pending) = &mut self.pending else {
            return;
        };
        if !pending.mapping {
            pending.buffer.map_read(Arc::clone(&pending.ready));
            pending.mapping = true;
            return;
        }
        if !pending.ready.load(Ordering::Acquire) {
            return;
        }
        // Unreadable: the pre-exposure stays until a readback reads.
        if let Ok(bytes) = pending.buffer.slice(..4).get_mapped_range() {
            self.pre_exposure
                .follow(bytemuck::pod_read_unaligned(&bytes[..4]));
        }
        pending.buffer.unmap();
        self.pending = None;
    }

    /// Asks for the exposure of the frame `cmds` records, unless an earlier
    /// one is still on its way.
    pub(crate) fn request(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut CommandRecorder<'_>,
        avg_luminance: &wgpu::Buffer,
    ) {
        if self.pending.is_some() {
            return;
        }
        let buffer = self.readbacks.get(device, 4);
        cmds.copy_buffer_to_buffer(avg_luminance, EXPOSURE_OFFSET, &buffer, 0, 4);
        self.pending = Some(Pending {
            buffer,
            ready: Arc::default(),
            mapping: false,
        });
    }
}
