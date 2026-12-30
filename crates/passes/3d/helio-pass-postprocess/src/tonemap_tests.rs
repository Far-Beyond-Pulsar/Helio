use super::PostProcessPass;

/// `tonemap_agx` (its punchy look when `punchy`) on scene-linear `inputs`,
/// read back display-linear.
fn agx(inputs: &[[f32; 3]], punchy: bool) -> Vec<[f32; 3]> {
    curve(inputs, &format!("tonemap_agx(x, {punchy})"))
}

/// The pass's WGSL expression `call` of the colour `x` on scene-linear `inputs`,
/// read back display-linear.
fn curve(inputs: &[[f32; 3]], call: &str) -> Vec<[f32; 3]> {
    curve_with(&crate::PostProcessSettings::default(), inputs, call)
}

/// [`curve`] with the pass's uniforms made from `settings`.
pub(crate) fn curve_with(
    settings: &crate::PostProcessSettings,
    inputs: &[[f32; 3]],
    call: &str,
) -> Vec<[f32; 3]> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .unwrap();
        let probe = format!(
            "{}\n@group(1) @binding(0) var<storage, read_write> probe: array<vec4<f32>>;\n\
             @compute @workgroup_size(1) fn probe_curve(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
                 let x = probe[id.x].rgb;\n\
                 probe[id.x] = vec4<f32>({call}, 1.0);\n\
             }}",
            helio_core::shader::resolve(&PostProcessPass::build_shader_source(&[])),
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Curve probe"),
            source: wgpu::ShaderSource::Wgsl(probe.into()),
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Curve probe linear"),
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let agx_lut_tex = crate::create_agx_lut_texture(&device, &queue);
        let agx_lut_view = agx_lut_tex.create_view(&Default::default());
        let group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Curve probe g0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 27,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let group1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Curve probe g1"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Curve probe pl"),
            bind_group_layouts: &[Some(&group0_layout), Some(&group1_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Curve probe"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("probe_curve"),
            compilation_options: Default::default(),
            cache: None,
        });
        let words: Vec<[f32; 4]> = inputs.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect();
        let size = (words.len() * 16) as u64;
        let data = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&data, 0, bytemuck::cast_slice(&words));
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniforms = settings.to_gpu();
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: std::mem::size_of_val(&uniforms) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        let group0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &group0_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 27,
                    resource: wgpu::BindingResource::TextureView(&agx_lut_view),
                },
            ],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &group1_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: data.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group0, &[]);
            pass.set_bind_group(1, &group, &[]);
            pass.dispatch_workgroups(words.len() as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&data, 0, &readback, 0, size);
        queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let out: Vec<[f32; 4]> =
            bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
        out.iter().map(|v| [v[0], v[1], v[2]]).collect()
    })
}

/// Hue in degrees of display-linear `c`, measured on its gamma-encoded
/// value as a viewer sees it.
fn hue(c: [f32; 3]) -> f32 {
    let [r, g, b] = c.map(|v| v.max(0.0).powf(1.0 / 2.2));
    let (max, min) = (r.max(g).max(b), r.min(g).min(b));
    let d = max - min;
    let h = if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h * 60.0
}

/// AgX keeps middle grey near middle grey, rises monotonically to white,
/// and a sunlit saturated green brightening 64 times stays green (hue
/// within 25 degrees) while it rolls toward white, where ACES turns it
/// lime.
#[test]
#[ignore = "requires a GPU"]
fn agx_keeps_grey_and_the_hue_of_bright_colours() {
    let greys = [0.0f32, 0.01, 0.05, 0.18, 0.5, 1.0, 4.0, 16.0, 64.0];
    let green = [0.2f32, 1.0, 0.05];
    let scales = [0.25f32, 1.0, 4.0, 16.0];
    let inputs: Vec<[f32; 3]> = greys
        .iter()
        .map(|&v| [v; 3])
        .chain(scales.iter().map(|&k| green.map(|c| c * k)))
        .collect();
    let out = agx(&inputs, false);
    let grey: Vec<f32> = out[..greys.len()].iter().map(|c| c[1]).collect();
    assert!(
        grey.windows(2).all(|w| w[1] > w[0] || w[1] >= 0.99),
        "{grey:?}"
    );
    assert!(
        grey[0] < 1e-3 && (0.15..0.25).contains(&grey[3]) && grey[8] > 0.99,
        "{grey:?}"
    );
    for c in &out[..greys.len()] {
        assert!(
            (c[0] - c[1]).abs() < 2e-3 && (c[2] - c[1]).abs() < 2e-3,
            "grey stays neutral: {c:?}"
        );
    }
    let source = hue(green.map(|c| c.powf(2.2)));
    for (k, c) in scales.iter().zip(&out[greys.len()..]) {
        assert!(
            (hue(*c) - source).abs() < 25.0,
            "x{k}: {c:?} hue {} vs {source}",
            hue(*c)
        );
    }
}

/// AgX's punchy look keeps greys neutral and rising, and gives a sky blue
/// and a green more saturation than base AgX (by 0.07 to 0.09 in the
/// reference-matched tables, so at least 0.05).
#[test]
#[ignore = "requires a GPU"]
fn agx_punchy_saturates_and_keeps_grey() {
    let saturation = |c: [f32; 3]| {
        let [r, g, b] = c.map(|v| v.max(0.0).powf(1.0 / 2.2));
        let (max, min) = (r.max(g).max(b), r.min(g).min(b));
        if max > 0.0 {
            (max - min) / max
        } else {
            0.0
        }
    };
    let inputs = [
        [0.05f32; 3],
        [0.18; 3],
        [1.0; 3],
        [0.18, 0.32, 0.62],
        [0.2, 0.4, 0.09],
    ];
    let (base, punchy) = (agx(&inputs, false), agx(&inputs, true));
    for c in &punchy[..3] {
        assert!(
            (c[0] - c[1]).abs() < 2e-3 && (c[2] - c[1]).abs() < 2e-3,
            "grey stays neutral: {c:?}"
        );
    }
    assert!(
        punchy[0][1] < punchy[1][1] && punchy[1][1] < punchy[2][1],
        "{punchy:?}"
    );
    for n in 3..5 {
        assert!(
            saturation(punchy[n]) > saturation(base[n]) + 0.05,
            "{:?} vs {:?}",
            punchy[n],
            base[n]
        );
    }
}

/// AgX punchy keeps a dark colour's hue: grass under sky light from one to
/// five EV under middle grey (shade) keeps the hue it has at one EV under,
/// never clips a channel to zero, still darkens monotonically, and two
/// grass tiles stay as far apart in hue as at the reference.
#[test]
#[ignore = "requires a GPU"]
fn agx_punchy_keeps_the_hue_of_dark_colours() {
    let sky = [0.45f32, 0.58, 0.8];
    let tiles = [[0.34f32, 0.45, 0.07], [0.24, 0.47, 0.08]];
    let evs = [-1.0f32, -2.0, -3.0, -4.0, -5.0];
    let at = |tile: [f32; 3], ev: f32| {
        let c = [tile[0] * sky[0], tile[1] * sky[1], tile[2] * sky[2]];
        let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        c.map(|v| v / y * 0.18 * ev.exp2())
    };
    let inputs: Vec<[f32; 3]> = tiles
        .iter()
        .flat_map(|&t| evs.iter().map(move |&ev| at(t, ev)))
        .collect();
    let out = agx(&inputs, true);
    let luma = |c: &[f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    for (t, row) in out.chunks(evs.len()).enumerate() {
        let reference = hue(row[0]);
        for (ev, c) in evs.iter().zip(row) {
            assert!(
                c.iter().all(|&v| v > 0.0),
                "tile {t} at {ev} EV clipped a channel: {c:?}"
            );
            assert!(
                (hue(*c) - reference).abs() < 2.0,
                "tile {t} at {ev} EV: hue {} vs {reference}",
                hue(*c)
            );
        }
        assert!(
            row.windows(2).all(|w| luma(&w[1]) < luma(&w[0])),
            "tile {t} darkens: {row:?}"
        );
    }
    let apart = |i: usize| (hue(out[i]) - hue(out[evs.len() + i])).abs();
    assert!(
        apart(3) > 0.9 * apart(0),
        "tiles at -4 EV {} degrees apart, at -1 EV {}",
        apart(3),
        apart(0)
    );
}

/// Lottes keeps black black, rises to white at 16, and puts middle grey near
/// middle grey (0.267).
#[test]
#[ignore = "requires a GPU"]
fn lottes_keeps_black_black_and_rises() {
    let inputs = [0.0f32, 0.001, 0.01, 0.05, 0.18, 0.5, 1.0, 4.0, 16.0, 64.0].map(|v| [v; 3]);
    let out: Vec<f32> = curve(&inputs, "tonemap_lottes(x)")
        .iter()
        .map(|c| c[1])
        .collect();
    assert!(out[0].abs() < 1e-6, "black: {out:?}");
    assert!(out[..9].windows(2).all(|w| w[1] > w[0]), "rising: {out:?}");
    assert!((out[4] - 0.267).abs() < 2e-3, "middle grey: {out:?}");
    assert!(
        (out[8] - 1.0).abs() < 2e-3 && (out[9] - 1.0).abs() < 2e-3,
        "white: {out:?}"
    );
}

/// The wide-gamut film operator at its defaults, against values worked out
/// from the same formulas apart from the shader: grey stays grey, a dark blue
/// is not made bluer than a curve per Rec.709 channel would make it.
#[test]
#[ignore = "requires a GPU"]
fn the_wide_gamut_film_follows_its_formula() {
    let inputs = [
        [0.0f32, 0.0, 0.0],
        [0.01, 0.02, 0.04],
        [0.18, 0.18, 0.18],
        [0.4, 0.1, 0.05],
        [0.05, 0.2, 0.05],
        [2.0, 1.5, 0.8],
    ];
    let out = curve(&inputs, "tonemap_film_wide(x, 0.88, 0.55, 0.26, 0.04)");
    let want = [
        [0.0f32, 0.0, 0.0],
        [0.00155, 0.00535, 0.0164],
        [0.18, 0.18, 0.18],
        [0.39155, 0.08551, 0.03324],
        [0.02347, 0.19901, 0.03136],
        [0.86414, 0.81776, 0.69432],
    ];
    for (got, want) in out.iter().zip(want) {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 2e-3, "{out:?}");
        }
    }
    let narrow = curve(&inputs[1..2], "tonemap_film(x, 0.88, 0.55, 0.26, 0.04)")[0];
    assert!(
        out[1][2] / out[1][1] < narrow[2] / narrow[1],
        "{out:?} {narrow:?}"
    );
}

/// The film curve at its defaults, against values worked out from its formula
/// apart from the shader; and at the corners of the settings' ranges it keeps
/// black black, never falls, ends near white and holds middle grey.
#[test]
#[ignore = "requires a GPU"]
fn the_film_curve_follows_its_formula_and_rises_everywhere() {
    let grey = |v: &[f32]| v.iter().map(|&v| [v; 3]).collect::<Vec<_>>();
    let film = |inputs: &[f32], [slope, toe, shoulder, clip]: [f32; 4]| -> Vec<f32> {
        let call = format!("tonemap_film(x, {slope:?}, {toe:?}, {shoulder:?}, {clip:?})");
        curve(&grey(inputs), &call).iter().map(|c| c[1]).collect()
    };
    let defaults = crate::PostProcessSettings::default();
    let parts = [
        defaults.film_slope,
        defaults.film_toe,
        defaults.film_shoulder,
        defaults.film_white_clip,
    ];
    let out = film(&[0.0, 0.01, 0.05, 0.18, 0.5, 1.0, 4.0, 16.0], parts);
    for (got, want) in out
        .iter()
        .zip([0.0, 0.0017, 0.0248, 0.18, 0.5184, 0.7234, 0.9442, 1.0])
    {
        assert!((got - want).abs() < 1e-3, "{out:?}");
    }
    let ramp: Vec<f32> = std::iter::once(0.0)
        .chain((0..80).map(|i| 1e-3 * 2f32.powf(i as f32 * 0.2)))
        .chain([0.18])
        .collect();
    for parts in [
        [0.4f32, 0.0f32, 0.0f32, 0.0f32],
        [0.4, 0.8, 0.9, 0.2],
        [1.5, 0.0, 0.9, 0.0],
        [1.5, 0.8, 0.0, 0.2],
        [1.5, 0.8, 0.9, 0.0],
    ] {
        let out = film(&ramp, parts);
        assert!(out[0] < 1e-3, "{parts:?}: black {}", out[0]);
        assert!(
            out[..81].windows(2).all(|w| w[1] >= w[0] - 1e-4),
            "{parts:?} falls: {out:?}"
        );
        assert!(
            (0.165..=0.181).contains(&out[81]),
            "{parts:?}: middle grey {}",
            out[81]
        );
    }
}

/// The natural vignette passes all light at the centre, falls with the lens
/// angle by the cosine-fourth law, and does nothing at strength 0.
#[test]
#[ignore = "requires a GPU"]
fn the_natural_vignette_follows_the_cosine_fourth_law() {
    // A 90 degree vertical and 90 degree horizontal view: at the right edge's
    // middle the ray is 45 degrees off the axis, at a corner tan^2 is 2.
    let proj = "mat4x4<f32>(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.1, 0.0)";
    let at = [
        [0.5f32, 0.5, 1.0],
        [1.0, 0.5, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
    ];
    let out = curve(
        &at,
        &format!("vec3<f32>(vignette_natural({proj}, x.xy, x.z))"),
    );
    for (got, want) in out.iter().zip([1.0f32, 0.25, 1.0 / 9.0, 1.0]) {
        assert!((got[0] - want).abs() < 1e-5, "{out:?}");
    }
}

/// Scattering keeps black black, leaves a flat picture as it is, and moves
/// light without adding any: what a bright pixel loses its blur holds.
#[test]
#[ignore = "requires a GPU"]
fn scattered_bloom_adds_no_light() {
    let out = curve(&[[0.0; 3], [3.0; 3]], "bloom_scatter(x, x, 0.3)");
    assert_eq!(out[0], [0.0; 3]);
    assert!((out[1][0] - 3.0).abs() < 1e-6, "{out:?}");
    // One pixel of 8 among seven black ones, and its blur: the mean, 1.
    let image: Vec<[f32; 3]> = (0..8)
        .map(|i| [if i == 0 { 8.0 } else { 0.0 }; 3])
        .collect();
    for fraction in [0.0f32, 0.09, 0.675, 1.0, 4.0] {
        let out = curve(
            &image,
            &format!("bloom_scatter(x, vec3<f32>(1.0), {fraction:?})"),
        );
        let total: f32 = out.iter().map(|c| c[0]).sum();
        assert!((total - 8.0).abs() < 1e-5, "{fraction}: {out:?}");
    }
}

/// Tonal gains: black stays black, unit gains change nothing, each range takes
/// its own gain, and no luminance gives a NaN.
#[test]
#[ignore = "requires a GPU"]
fn tonal_gains_act_on_their_own_ranges() {
    let call = "x * tonal_gain(x.g, vec3<f32>(2.0), vec3<f32>(3.0), vec3<f32>(4.0), 0.09, 0.5)";
    let greys = [0.0f32, 1e-6, 0.3, 1.0, 100.0].map(|v| [v; 3]);
    let out: Vec<f32> = curve(&greys, call).iter().map(|c| c[1]).collect();
    assert_eq!(out[0], 0.0);
    for (got, want) in out[1..].iter().zip([2e-6f32, 0.9, 4.0, 400.0]) {
        assert!((got - want).abs() <= want * 1e-4, "{out:?}");
    }
    let unit = "x * tonal_gain(x.g, vec3<f32>(1.0), vec3<f32>(1.0), vec3<f32>(1.0), 0.0, 1.0)";
    assert_eq!(curve(&greys, unit), greys.to_vec());
}

/// Grain counts output pixels, unless it follows the picture's height.
#[test]
#[ignore = "requires a GPU"]
fn grain_can_follow_the_output_height() {
    let heights = [[1080.0f32; 3], [1440.0; 3], [2160.0; 3]];
    let sizes = |follows: bool| -> Vec<f32> {
        let call = format!("vec3<f32>(grain_pixels(1.5, {follows}, x.x))");
        curve(&heights, &call).iter().map(|c| c[0]).collect()
    };
    assert_eq!(sizes(false), [1.5; 3]);
    for (got, want) in sizes(true).iter().zip([1.5f32, 2.0, 3.0]) {
        assert!((got - want).abs() < 1e-5);
    }
}
