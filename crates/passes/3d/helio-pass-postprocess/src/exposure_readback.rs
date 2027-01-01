//! The exposure back on the CPU, read without waiting and so some frames late:
//! whether eye adaptation has reached the metered view, so that a host that
//! renders on demand draws until it has (`RenderPass::needs_frame`) and no
//! longer, and what the pre-exposure of the frames to come follows
//! (`helio_frame_api::color::PreExposure`). The settings that decide the
//! exposure may be blended on the GPU, so it is the shader's own
//! (`cs_pre_exposure`).

use std::sync::{Arc, Mutex};

use helio_frame_api::color::PreExposure;

/// The adapted exposure is there once it is this close to the metered one, in
/// EV: about 1 % of linear light, under one step of an 8-bit display.
const SETTLED_EV: f32 = 1.0 / 64.0;

/// The frames a host draws after the last change for the reading of that view
/// to arrive: two turns of copy, map and read at three frames in flight.
pub(crate) const READBACK_FRAMES: u32 = 8;

/// `avg_luminance[0..5]`: the metered and the adapted log2 luminance, then the
/// adaptation's inputs, then the exposure's log2.
const BYTES: u64 = 20;

type Mapped = Arc<Mutex<Option<bool>>>;

enum State {
    Free,
    /// Copied by this frame's commands, not yet submitted.
    Copied(u64),
    Mapping(Mapped),
}

pub(crate) struct ExposureReadback {
    staging: wgpu::Buffer,
    state: State,
    /// The last reading was still short of its target.
    adapting: bool,
    pub(crate) pre_exposure: PreExposure,
}

/// A target that is not a number is not one to wait for.
fn short_of(measured: f32, adapted: f32) -> bool {
    (measured - adapted).abs() >= SETTLED_EV
}

impl ExposureReadback {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            staging: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("PostProcess Exposure Readback"),
                size: BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            state: State::Free,
            adapting: false,
            pre_exposure: PreExposure::default(),
        }
    }

    pub(crate) fn adapting(&self) -> bool {
        self.adapting
    }

    /// Before `frame` records: asks for an earlier frame's copy, which has been
    /// submitted by now, and takes a reading that has arrived.
    pub(crate) fn collect(&mut self, frame: u64) {
        match &self.state {
            State::Copied(at) if frame > *at => {
                let mapped: Mapped = Default::default();
                let slot = Arc::clone(&mapped);
                self.staging
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(result.is_ok());
                    });
                self.state = State::Mapping(mapped);
            }
            State::Mapping(mapped) => {
                let Some(ok) = mapped.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                    return;
                };
                if ok {
                    if let Ok(view) = self.staging.slice(..).get_mapped_range() {
                        let [measured, adapted, _, _, exposure]: [f32; 5] =
                            bytemuck::pod_read_unaligned(&view);
                        self.adapting = short_of(measured, adapted);
                        self.pre_exposure.follow(exposure);
                    }
                    self.staging.unmap();
                }
                self.state = State::Free;
            }
            _ => {}
        }
    }

    /// Copies what `frame` adapted and exposes by, unless a copy is still on
    /// its way.
    pub(crate) fn record(
        &mut self,
        cmds: &mut helio_core::CommandRecorder<'_>,
        luminance: &wgpu::Buffer,
        frame: u64,
    ) {
        if matches!(self.state, State::Free) {
            cmds.copy_buffer_to_buffer(luminance, 0, &self.staging, 0, BYTES);
            self.state = State::Copied(frame);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reading_arrives_without_waiting_and_says_whether_the_eye_is_there() {
        if crate::test_gpu::no_adapter("a_reading_arrives_without_waiting") {
            return;
        }
        let (device, queue) = pollster::block_on(async {
            let instance = wgpu::Instance::default();
            let adapter = instance.request_adapter(&Default::default()).await.unwrap();
            adapter.request_device(&Default::default()).await.unwrap()
        });
        let luminance = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 32,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut readback = ExposureReadback::new(&device);
        let mut frame = 0;
        for (metered, adapted, short) in [
            (2.0f32, -1.0f32, true),
            (2.0, 1.999, false),
            (-3.0, -2.5, true),
            (f32::NAN, 0.0, false),
        ] {
            queue.write_buffer(&luminance, 0, bytemuck::cast_slice(&[metered, adapted]));
            let mut encoder = device.create_command_encoder(&Default::default());
            readback.record(
                &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
                &luminance,
                frame,
            );
            // The copy is not submitted: its frame must not map it.
            readback.collect(frame);
            queue.submit([encoder.finish()]);
            frame += 1;
            readback.collect(frame);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            readback.collect(frame);
            assert_eq!(readback.adapting(), short, "{metered} {adapted}");
        }
    }
}
