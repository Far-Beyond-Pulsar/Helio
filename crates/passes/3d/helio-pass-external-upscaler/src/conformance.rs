//! Whether a library upscales: a drawn picture comes out closer to the truth
//! than it went in, still and moving, and only with the jitter, the motion and
//! the pre-exposure [`Frame`] says.
//!
//! For the tests of the plugins that bring one (the feature `conformance`),
//! on a card that runs it.

use half::f16;

use crate::{Engine, Frame, SAMPLING};

const RENDER: [u32; 2] = [640, 360];
const OUTPUT: [u32; 2] = [1280, 720];
const FRAMES: u32 = 64;

/// What `frame`'s colour holds light times: a night's, then a noon's from two
/// frames before the picture is judged.
fn pre_exposure(frame: u32) -> f32 {
    if frame + 2 < FRAMES {
        16.0
    } else {
        0.25
    }
}

/// Edges and lines at `x`, `y` in output pixels, linear and past white.
fn scene(x: f32, y: f32) -> [f32; 3] {
    let (dx, dy) = (x - 640.0, y - 360.0);
    let radius = dx.hypot(dy);
    let spokes = (dy.atan2(dx) * 24.0).sin() > 0.0;
    let ring = (radius / 14.0).fract() < 0.35;
    let line = (x * 0.31 + y * 0.95).rem_euclid(23.0) < 1.5;
    let lit = if spokes { 1.5 } else { 0.08 };
    [
        if ring { 0.9 } else { lit },
        if line { 1.0 } else { lit * 0.6 },
        if ring && line { 2.0 } else { 0.2 },
    ]
}

/// `size` texels of `scene` moved by `offset` output pixels, at the texels'
/// centres moved by `jitter` texels.
fn draw(size: [u32; 2], offset: [f32; 2], jitter: [f32; 2]) -> Vec<[f32; 3]> {
    let scale = OUTPUT[0] as f32 / size[0] as f32;
    let at = |texel: u32, axis: usize| (texel as f32 + 0.5 - jitter[axis]) * scale - offset[axis];
    (0..size[1])
        .flat_map(|y| (0..size[0]).map(move |x| scene(at(x, 0), at(y, 1))))
        .collect()
}

/// What the output should be: 16 samples a pixel.
fn truth(offset: [f32; 2]) -> Vec<[f32; 3]> {
    let mut sum = vec![[0.0; 3]; (OUTPUT[0] * OUTPUT[1]) as usize];
    for sample in 0..16 {
        let place = |i: u32| (i as f32 + 0.5) / 4.0 - 0.5;
        let part = draw(OUTPUT, offset, [place(sample % 4), place(sample / 4)]);
        for (sum, part) in sum.iter_mut().zip(part) {
            for (sum, part) in sum.iter_mut().zip(part) {
                *sum += part / 16.0;
            }
        }
    }
    sum
}

/// `render` stretched to the output's size.
fn bilinear(render: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let texel = |x: i32, y: i32| {
        let x = x.clamp(0, RENDER[0] as i32 - 1) as u32;
        let y = y.clamp(0, RENDER[1] as i32 - 1) as u32;
        render[(y * RENDER[0] + x) as usize]
    };
    let place = |at: u32| {
        let at = (at as f32 + 0.5) / 2.0 - 0.5;
        (at.floor() as i32, at - at.floor())
    };
    let mut out = Vec::with_capacity((OUTPUT[0] * OUTPUT[1]) as usize);
    for y in 0..OUTPUT[1] {
        for x in 0..OUTPUT[0] {
            let ((x, fx), (y, fy)) = (place(x), place(y));
            out.push(std::array::from_fn(|i| {
                let row = |y| texel(x, y)[i] * (1.0 - fx) + texel(x + 1, y)[i] * fx;
                row(y) * (1.0 - fy) + row(y + 1) * fy
            }));
        }
    }
    out
}

/// Mean differences from the truth, as displayed, away from the borders.
struct Error {
    brightness: f32,
    /// What is left of each channel's difference without the brightness's.
    colour: f32,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:.4} (colour {:.4})", self.brightness, self.colour)
    }
}

fn error(picture: &[[f32; 3]], truth: &[[f32; 3]]) -> Error {
    let shown = |value: f32| (value / (1.0 + value)).max(0.0).sqrt();
    let (mut brightness, mut colour, mut count) = (0.0f64, 0.0f64, 0u32);
    for y in 64..OUTPUT[1] - 64 {
        for x in 64..OUTPUT[0] - 64 {
            let at = (y * OUTPUT[0] + x) as usize;
            let off: [f32; 3] =
                std::array::from_fn(|i| shown(picture[at][i]) - shown(truth[at][i]));
            let luma = 0.2126 * off[0] + 0.7152 * off[1] + 0.0722 * off[2];
            brightness += f64::from(luma.abs());
            colour += f64::from(off.iter().map(|off| (off - luma).abs()).sum::<f32>() / 3.0);
            count += 1;
        }
    }
    Error {
        brightness: (brightness / f64::from(count)) as f32,
        colour: (colour / f64::from(count)) as f32,
    }
}

struct Bench<'a> {
    engine: &'a dyn Engine,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    color: wgpu::Texture,
    depth: wgpu::Texture,
    motion: wgpu::Texture,
    output: wgpu::Texture,
}

impl<'a> Bench<'a> {
    fn new(engine: &'a dyn Engine, device: &'a wgpu::Device, queue: &'a wgpu::Queue) -> Self {
        use wgpu::{TextureFormat as Format, TextureUsages as Usage};
        let texture = |size: [u32; 2], format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | Usage::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        Self {
            color: texture(RENDER, Format::Rgba16Float, Usage::COPY_DST),
            depth: texture(RENDER, Format::Depth32Float, Usage::RENDER_ATTACHMENT),
            motion: texture(RENDER, Format::Rg16Float, Usage::COPY_DST),
            output: texture(
                OUTPUT,
                Format::Rgba16Float,
                Usage::STORAGE_BINDING | Usage::COPY_SRC,
            ),
            engine,
            device,
            queue,
        }
    }

    fn write(&self, texture: &wgpu::Texture, texels: impl Iterator<Item = f32>) {
        let bytes: Vec<u8> = texels
            .flat_map(|value| f16::from_f32(value).to_le_bytes())
            .collect();
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes.len() as u32 / texture.height()),
            rows_per_image: None,
        };
        self.queue
            .write_texture(texture.as_image_copy(), &bytes, layout, texture.size());
    }

    fn fill_depth(&self) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth.create_view(&Default::default()),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.02),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        self.queue.submit([encoder.finish()]);
    }

    fn read(&self) -> Vec<[f32; 3]> {
        let stride = OUTPUT[0] * 8;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(stride * OUTPUT[1]),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: None,
                },
            },
            self.output.size(),
        );
        self.queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let bytes = buffer.slice(..).get_mapped_range().unwrap();
        bytes
            .chunks(8)
            .map(|texel| {
                std::array::from_fn(|i| {
                    f16::from_le_bytes([texel[2 * i], texel[2 * i + 1]]).to_f32()
                })
            })
            .collect()
    }

    /// The error after [`FRAMES`] frames of the scene moving by `pan` output
    /// pixels a frame, and the last frame's on its own. `jitter_scale` and
    /// `motion_scale` are 1 for what [`Frame`] says, and `told` whether it says
    /// the pre-exposure.
    fn run(
        &self,
        pan: [f32; 2],
        jitter_scale: f32,
        motion_scale: f32,
        told: bool,
    ) -> Result<(Error, Error), String> {
        let mut view = self.engine.evaluator(self.device, self.queue)?;
        let motion = pan.map(|pan| -pan / 2.0 * motion_scale);
        let texels = (RENDER[0] * RENDER[1]) as usize;
        self.write(&self.motion, std::iter::repeat_n(motion, texels).flatten());
        self.fill_depth();
        let all = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let [color, depth, moved, output] =
            [&self.color, &self.depth, &self.motion, &self.output].map(all);
        let offset = |frame: u32| pan.map(|pan| pan * frame as f32);
        for frame in 0..FRAMES {
            let jitter = (SAMPLING.jitter)(frame.into(), 0.5);
            let picture = draw(RENDER, offset(frame), jitter);
            let scale = pre_exposure(frame);
            self.write(
                &self.color,
                picture
                    .iter()
                    .flat_map(|&[r, g, b]| [r * scale, g * scale, b * scale, 1.0]),
            );
            let commands = view.evaluate(&Frame {
                device: self.device,
                queue: self.queue,
                color: &color,
                pre_exposure: if told { scale } else { 1.0 },
                depth: &depth,
                motion: &moved,
                reactive: None,
                output: &output,
                render_size: RENDER,
                output_size: OUTPUT,
                follows_budget: false,
                jitter: jitter.map(|jitter| jitter * jitter_scale),
                reset: frame == 0,
                seconds: 1.0 / 60.0,
                near: 0.1,
                fov_y: 1.0,
            })?;
            self.queue.submit(commands);
        }
        let truth = truth(offset(FRAMES - 1));
        let alone = bilinear(&draw(RENDER, offset(FRAMES - 1), [0.0; 2]));
        let light = self.read().into_iter();
        let light: Vec<_> = light
            .map(|texel| texel.map(|value| value / pre_exposure(FRAMES - 1)))
            .collect();
        Ok((error(&light, &truth), error(&alone, &truth)))
    }
}

/// Runs `engine` on `device`, prints what it measured and says all that is
/// wrong.
///
/// The brightness is judged, the colour only printed: a library may rebuild
/// colour more coarsely, which this picture's saturated lines exaggerate, and
/// a wrong input shows in either.
///
/// A still picture has to come out well ahead of a stretched one. A moving one
/// only has to come out ahead: how much detail survives motion is the
/// library's own trade (FSR 3.1 gives the frames before little weight then).
/// That it is told the right motion shows in what any other motion costs.
pub fn check(
    engine: &dyn Engine,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<(), String> {
    const JITTER: (&str, f32, f32, bool) = ("jitter turned around", -1.0, 1.0, true);
    const UNTOLD: (&str, f32, f32, bool) = ("the pre-exposure untold", 1.0, 1.0, false);
    let bench = Bench::new(engine, device, queue);
    let mut wrong = Vec::new();
    for (pan, bar, others) in [
        ([0.0, 0.0], 0.8, &[JITTER, UNTOLD][..]),
        (
            [2.6, 1.4],
            1.0,
            &[
                JITTER,
                ("motion turned around", 1.0, -1.0, true),
                ("half the motion", 1.0, 0.5, true),
                ("twice the motion", 1.0, 2.0, true),
            ],
        ),
    ] {
        let (upscaled, alone) = bench.run(pan, 1.0, 1.0, true)?;
        println!("pan {pan:?}: upscaled {upscaled}, stretched {alone}");
        if upscaled.brightness >= alone.brightness * bar {
            wrong.push(format!(
                "pan {pan:?}: {upscaled} is not under {bar} of the stretched {alone}"
            ));
        }
        for &(what, jitter, motion, told) in others {
            let (other, _) = bench.run(pan, jitter, motion, told)?;
            println!("pan {pan:?}: {what} {other}");
            if upscaled.brightness >= other.brightness * 0.9 {
                wrong.push(format!("pan {pan:?}: no worse with {what} ({other})"));
            }
        }
    }
    match wrong.is_empty() {
        true => Ok(()),
        false => Err(wrong.join("; ")),
    }
}
