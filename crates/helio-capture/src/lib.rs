//! What a standalone Helio host needs to take part in a render regression
//! case (Pulsar-Native `tools/render_regress`, `docs/public/docs/engine-dev/rendering/render-regression.md`):
//!
//! - [`SurfaceCapture`]: `HELIO_CAPTURE=<png>` saves frames of a windowed
//!   host at a fixed step of 1/60 s, counted from the first frame that drew
//!   with every pipeline it asked for, with the passes' GPU times and the frame
//!   statistics of the run;
//! - [`reference_settings`]: a run's choices of the reference path tracer's
//!   settings (`HELIO_REFERENCE_<KEY>`, `max_depth` 1 for direct light only).
//!
//! One owner for every plugin's examples: before, each examples crate kept its
//! own copy of the capture.

/// The reference path tracer's settings `settings` with a run's choices over
/// them: `HELIO_REFERENCE_<KEY>`, the `reference` group's setting in capitals
/// (`HELIO_REFERENCE_MAX_DEPTH=1`: direct light only, against a lighting
/// model's direct view; `HELIO_REFERENCE_PATHS_PER_FRAME`).
pub fn reference_settings(
    settings: helio_pass_reference::ReferenceSettings,
) -> helio_pass_reference::ReferenceSettings {
    settings.with_choices(|key| {
        std::env::var(format!("HELIO_REFERENCE_{}", key.to_ascii_uppercase())).ok()
    })
}

/// Each pass's GPU times, the last GPU frame read, and the frame
/// statistics last read back.
type PassTimes = (
    Vec<(&'static str, Vec<f32>)>,
    Option<u64>,
    Option<std::sync::Arc<helio_core::StatsSnapshot>>,
);

/// `HELIO_CAPTURE=<png>`: a windowed example saves its frame number
/// `HELIO_CAPTURE_FRAME` (default 240: probes, shadows and temporal
/// effects settled; counted from the first frame that drew with every
/// pipeline it asked for) and exits; with `HELIO_CAPTURE_FRAMES=<n>` (default 1)
/// the `n` frames from there, as `<png>` with `_<k>` before its extension
/// (frames to average, and their per-frame noise: one frame of a stochastic
/// estimate is noisy), every `HELIO_CAPTURE_EVERY`-th frame (default 1: a
/// longer window averages a slow drift of the estimate). The surface needs
/// [`Self::usage`]. With
/// `HELIO_CAPTURE_TIMINGS` set it also prints each pass's median GPU time
/// over the frames from 60 to the capture (the renderer's timing snapshot,
/// [`Self::timings`]): frames run as the host runs them, pipelined; and the
/// frame statistics last read back then (rays per signal, the radiance
/// cache's cells).
pub struct SurfaceCapture {
    path: Option<String>,
    at: u32,
    frames: u32,
    every: u32,
    frame: u32,
    settling: Settling,
    timings: Option<PassTimes>,
}

/// Finds the first frame drawn with every pipeline it asked for, the one a
/// capture counts from.
struct Settling {
    /// Compiles started in the process when the frame looked at next began.
    started: usize,
}

impl Settling {
    fn from_now() -> Self {
        Self {
            started: helio_core::compile::started(),
        }
    }

    /// Whether the frame just rendered is that one, with `started` compiles
    /// started by now and `in_flight` of them unfinished. A frame that started
    /// one is not, even when the compile ended before the frame did: whether it
    /// does is the machine's luck, and runs would count from different frames.
    fn settled(&mut self, started: usize, in_flight: usize) -> bool {
        let asked = started != self.started;
        self.started = started;
        !asked && in_flight == 0
    }
}

impl SurfaceCapture {
    pub fn from_env() -> Self {
        let at = std::env::var("HELIO_CAPTURE_FRAME")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(240);
        Self {
            path: std::env::var("HELIO_CAPTURE").ok(),
            at,
            frames: std::env::var("HELIO_CAPTURE_FRAMES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1u32)
                .max(1),
            every: std::env::var("HELIO_CAPTURE_EVERY")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1u32)
                .max(1),
            frame: 0,
            settling: Settling::from_now(),
            timings: std::env::var_os("HELIO_CAPTURE_TIMINGS").map(|_| (Vec::new(), None, None)),
        }
    }

    /// Takes this frame's pass timings (`Renderer::timing_snapshot`), once
    /// per GPU frame that came back.
    pub fn timings(&mut self, snapshot: &helio::RenderTimingSnapshot) {
        let frame = self.frame;
        let Some((passes, last, _)) = &mut self.timings else {
            return;
        };
        if frame < 60 || snapshot.gpu_frame_index.is_none() || snapshot.gpu_frame_index == *last {
            return;
        }
        *last = snapshot.gpu_frame_index;
        for pass in &snapshot.passes {
            let Some(ms) = pass.gpu_ms else { continue };
            match passes.iter_mut().find(|(name, _)| *name == pass.name) {
                Some((_, times)) => times.push(ms),
                None => passes.push((pass.name, vec![ms])),
            }
        }
    }

    /// Keeps the frame statistics last read back (`Renderer::frame_stats`).
    pub fn stats(&mut self, stats: &helio_core::FrameStats) {
        if let Some((_, _, latest)) = &mut self.timings {
            *latest = Some(stats.latest());
        }
    }

    fn print_timings(&mut self) {
        let Some((passes, _, stats)) = &mut self.timings else {
            return;
        };
        for (name, times) in passes.iter_mut() {
            times.sort_by(f32::total_cmp);
            let median = times[times.len() / 2];
            println!("[timings] {name} {median:.4} ms ({} frames)", times.len());
        }
        for (name, value) in stats.iter().flat_map(|s| s.iter()) {
            println!("[stats] {name} {value}");
        }
    }

    /// A capture renders at a fixed step of 1/60 s
    /// (`Renderer::set_frame_delta_override`): its temporal filters and
    /// its frame clock advance by the frame, not by wall time, so two runs
    /// render the same frames (the render regression suite's captures).
    ///
    /// The editor's ground grid and line layers stay out of it: a capture
    /// measures the scene's light, and the grid lies on world y = 0, so over a
    /// floor at that height the depth test between two equal surfaces draws it
    /// on one GPU and not on another.
    pub fn configure(&self, renderer: &mut helio::Renderer) {
        if self.path.is_some() {
            renderer.set_frame_delta_override(Some(1.0 / 60.0));
            renderer.set_editor_overlay_visibility(false, false);
        }
    }

    /// The number of the frame rendered next (from 1).
    pub fn upcoming(&self) -> u32 {
        self.frame + 1
    }

    /// The frame captured (`HELIO_CAPTURE_FRAME`).
    pub fn at(&self) -> u32 {
        self.at
    }

    /// The surface's usage: a capture copies from it.
    pub fn usage(&self) -> wgpu::TextureUsages {
        let copy = if self.path.is_some() {
            wgpu::TextureUsages::COPY_SRC
        } else {
            wgpu::TextureUsages::empty()
        };
        wgpu::TextureUsages::RENDER_ATTACHMENT | copy
    }

    /// Renders and presents a window frame. With a capture asked for, the
    /// frame is rendered into the surface texture itself so [`Self::frame`]
    /// can copy it; the process exits once the frame is saved.
    pub fn render_window_frame(
        &mut self,
        renderer: &mut helio::Renderer,
        camera: &helio::Camera,
        surface: &wgpu::Surface<'_>,
    ) -> helio_core::Result<()> {
        if self.path.is_none() {
            return renderer.render_window_frame(camera, surface);
        }
        // Do not advance the renderer while deferred pipeline compiles are in
        // flight: otherwise a busy machine runs extra frames before frame 1
        // and shifts temporal/GI state relative to an idle machine.
        if helio_core::compile::in_flight() > 0 {
            std::thread::yield_now();
            return Ok(());
        }
        let output = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            _ => return Ok(()),
        };
        if self.frame == 0 {
            self.settling = Settling::from_now();
        }
        let result = renderer.render(camera, &output.texture.create_view(&Default::default()));
        self.timings(renderer.timing_snapshot());
        self.stats(renderer.frame_stats());
        let (device, queue) = (renderer.device().clone(), renderer.queue().clone());
        if self.frame(&device, &queue, &output.texture) {
            std::process::exit(0);
        }
        queue.present(output);
        result
    }

    /// After a frame is rendered into `texture`: on the frames asked for,
    /// saves it (RGBA8 or BGRA8); returns true after the last (the example
    /// then exits).
    pub fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
    ) -> bool {
        // Frames count from the first one that asked for no pipeline and had
        // none in flight: a run whose compiles took longer starts later, and
        // every run captures the same frames of the same state.
        if self.frame == 0
            && !self.settling.settled(
                helio_core::compile::started(),
                helio_core::compile::in_flight(),
            )
        {
            return false;
        }
        self.frame += 1;
        let k = self.frame.wrapping_sub(self.at) / self.every;
        let Some(path) = self.path.clone().filter(|_| {
            self.frame >= self.at
                && (self.frame - self.at).is_multiple_of(self.every)
                && k < self.frames
        }) else {
            return false;
        };
        let last = k + 1 == self.frames;
        let path = if self.frames > 1 {
            match path.rsplit_once('.') {
                Some((stem, ext)) => format!("{stem}_{k}.{ext}"),
                None => format!("{path}_{k}"),
            }
        } else {
            path
        };
        let (width, height) = (texture.width(), texture.height());
        let row = (width * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Capture readback"),
            size: u64::from(row * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bgra = matches!(
            texture.format(),
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mapped = readback.slice(..).get_mapped_range().unwrap();
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for p in mapped[(y * row) as usize..][..(width * 4) as usize]
                .as_chunks::<4>()
                .0
            {
                pixels.extend_from_slice(&if bgra {
                    [p[2], p[1], p[0], 255]
                } else {
                    [p[0], p[1], p[2], 255]
                });
            }
        }
        image::save_buffer(&path, &pixels, width, height, image::ColorType::Rgba8).unwrap();
        println!("[capture] frame {} -> {path}", self.frame);
        if last {
            self.print_timings();
        }
        last
    }
}

/// The frames in a row [`settle`] wants drawn with everything they asked for.
/// What a scene needs drawn can reach the frame a few frames late (the GPU
/// reads back which material pipelines the objects want), so one quiet frame
/// says nothing.
const SETTLED_IN_A_ROW: u32 = 4;

/// How long [`settle`] waits before it calls the renderer stuck: a software
/// driver on a loaded machine takes minutes for its first pipelines.
const SETTLE_PATIENCE: std::time::Duration = std::time::Duration::from_secs(600);

/// Draws with `draw` until the picture has everything it shows, for a host
/// that renders offscreen and judges a picture: a pipeline compiles off the
/// frame, and until it is ready what it draws is left out, which on a first
/// run (an empty driver cache) is the whole scene for as long as the compiles
/// take. A fixed number of frames measures the machine, not the scene.
///
/// Waits for the compiles and for the GPU around every frame, and returns
/// after [`SETTLED_IN_A_ROW`] frames in a row that started no compile, left
/// none in flight and asked for no further frame
/// (`Renderer::needs_frame`). The frames a temporal filter needs after that
/// are the caller's to draw.
pub fn settle(
    renderer: &mut helio::Renderer,
    mut draw: impl FnMut(&mut helio::Renderer) -> helio_core::Result<()>,
) -> Result<(), String> {
    let begun = std::time::Instant::now();
    let stuck = |what: &str| {
        (begun.elapsed() > SETTLE_PATIENCE)
            .then(|| format!("{what} after {} s", SETTLE_PATIENCE.as_secs()))
    };
    let mut in_a_row = 0;
    while in_a_row < SETTLED_IN_A_ROW {
        while helio_core::compile::in_flight() > 0 {
            if let Some(stuck) = stuck("pipelines still compile") {
                return Err(stuck);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let mut settling = Settling::from_now();
        draw(renderer).map_err(|error| format!("a frame did not render: {error}"))?;
        renderer
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| format!("the GPU stopped answering: {error}"))?;
        match renderer.pipeline_status() {
            helio::PipelineStatus::Invalid { reason, .. } => {
                return Err(format!("the pipeline did not build: {reason}"));
            }
            helio::PipelineStatus::None => return Err("the renderer has no pipeline".into()),
            _ => {}
        }
        let quiet = settling.settled(
            helio_core::compile::started(),
            helio_core::compile::in_flight(),
        ) && !renderer.needs_frame();
        in_a_row = if quiet { in_a_row + 1 } else { 0 };
        if let Some(stuck) = stuck("frames still ask for more") {
            return Err(stuck);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Settling;

    /// The frame that starts a compile is never the first one counted, whether
    /// the compile ends within the frame or after it: both runs count from the
    /// frame after.
    #[test]
    fn a_fast_compile_and_a_slow_one_count_from_the_same_frame() {
        for in_flight_after_the_first in [0, 1] {
            let mut settling = Settling { started: 3 };
            assert!(!settling.settled(4, in_flight_after_the_first));
            assert!(settling.settled(4, 0));
        }
    }

    #[test]
    fn a_frame_waits_for_compiles_started_before_it() {
        let mut settling = Settling { started: 3 };
        assert!(!settling.settled(3, 1));
        assert!(settling.settled(3, 0));
    }
}
