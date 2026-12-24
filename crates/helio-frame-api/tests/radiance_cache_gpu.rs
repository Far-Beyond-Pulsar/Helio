//! The radiance cache's WGSL against its Rust mirror on a real device: keys,
//! levels, buckets and checksums bit for bit (near the world's zero, at an
//! Earth's radius and past 2^32 cells of the finest level); a mark claims a
//! cell with the hit's point and normal; a read finds a value a publisher
//! wrote and nothing where its cell has none, goes to a finer cell past an
//! occluder or its reach (at most `DESCENT` levels, as the mark claims them),
//! keeps sides and spaces apart, and finds nothing in the stand-in; two
//! parallel surfaces in one cell's footprint are two cells of the surface's
//! level, and stepped relief claims a cell a layer it spans, no finer ones;
//! a wide reader reads its footprint's level.
//! Skipped without a device.

use helio_frame_api::rays::radiance_cache::{
    self, RadianceCacheEntry, RadianceCacheFrame, RadianceCacheKey, RadianceCacheSlot, DESCENT,
    LAYERS, PHASE, SNIPPET,
};
use helio_frame_api::rays::stream::{self, SNIPPET as STREAM};

const KERNEL: &str = r#"//!use frame_ray_stream
//!use frame_radiance_cache
//!use frame_surface_stops
// p: the point and in w the reader's footprint; n: the side and in w the
// space, 1000 more on a leaf.
struct Query {
    p: vec4<f32>,
    n: vec4<f32>,
}
@group(0) @binding(0) var<uniform> radiance_cache_frame: RadianceCacheFrame;
@group(0) @binding(1) var<storage, read_write> radiance_cache_slots: array<RadianceCacheSlot>;
@group(0) @binding(2) var<storage, read_write> radiance_cache_entries: array<RadianceCacheEntry>;
@group(0) @binding(3) var<storage, read> queries: array<Query>;
@group(0) @binding(4) var<storage, read_write> out: array<u32>;
@group(0) @binding(5) var<uniform> count: vec4<u32>;

@compute @workgroup_size(64)
fn keys(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= count.x { return; }
    let q = queries[id.x];
    let level = radiance_cache_level(q.p.xyz);
    let k = radiance_cache_key(q.p.xyz, q.n.xyz, level, u32(q.n.w));
    let at = id.x * 12u;
    out[at] = level;
    out[at + 1u] = k.tag;
    out[at + 2u] = k.x_lo;
    out[at + 3u] = k.x_hi;
    out[at + 4u] = k.y_lo;
    out[at + 5u] = k.y_hi;
    out[at + 6u] = k.z_lo;
    out[at + 7u] = k.z_hi;
    out[at + 8u] = radiance_cache_bucket(k);
    out[at + 9u] = radiance_cache_checksum(k);
    out[at + 10u] = radiance_cache_pack_point(q.p.xyz, level, radiance_cache_side(q.n.xyz)).x;
}

@compute @workgroup_size(64)
fn mark_hits(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= count.x { return; }
    let q = queries[id.x];
    radiance_cache_mark(q.p.xyz, q.n.xyz, u32(q.n.w) % 1000u, q.p.w, q.n.w >= 1000.0);
}

@compute @workgroup_size(64)
fn read_hits(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= count.x { return; }
    let q = queries[id.x];
    let e = radiance_cache_read(q.p.xyz, q.n.xyz, u32(q.n.w) % 1000u, q.p.w, q.n.w >= 1000.0);
    let at = id.x * 12u;
    out[at] = select(0u, 1u, e.found);
    out[at + 1u] = e.level;
    out[at + 2u] = bitcast<u32>(e.direct.x);
    out[at + 3u] = bitcast<u32>(e.indirect.y);
    out[at + 4u] = e.miss;
}

// `radiance_cache_read_mark`: as `read_hits`, marking as it reads.
@compute @workgroup_size(64)
fn read_mark_hits(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= count.x { return; }
    let q = queries[id.x];
    let e = radiance_cache_read_mark(q.p.xyz, q.n.xyz, u32(q.n.w) % 1000u, q.p.w, q.n.w >= 1000.0);
    let at = id.x * 12u;
    out[at] = select(0u, 1u, e.found);
    out[at + 1u] = e.level;
    out[at + 2u] = bitcast<u32>(e.direct.x);
    out[at + 3u] = bitcast<u32>(e.indirect.y);
    out[at + 4u] = e.miss;
}

// Each slot's entry's point back in the frame's space.
@compute @workgroup_size(64)
fn points(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&radiance_cache_entries) { return; }
    let p = radiance_cache_entry_point(radiance_cache_entries[id.x]);
    out[id.x * 3u] = bitcast<u32>(p.x);
    out[id.x * 3u + 1u] = bitcast<u32>(p.y);
    out[id.x * 3u + 2u] = bitcast<u32>(p.z);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Query {
    p: [f32; 4],
    n: [f32; 4],
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 5],
}

fn gpu() -> Option<Gpu> {
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })?;
    let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let uniform = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            uniform(0),
            storage(1, false),
            storage(2, false),
            storage(3, true),
            storage(4, false),
            uniform(5),
        ],
    });
    let source = helio_core::shader::resolve_with(
        KERNEL,
        &[
            STREAM,
            SNIPPET,
            helio_frame_api::history::SURFACE_STOPS_SNIPPET,
        ],
    );
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipelines = ["keys", "mark_hits", "read_hits", "points", "read_mark_hits"].map(|entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    Some(Gpu {
        device,
        queue,
        layout,
        pipelines,
    })
}

/// A cache of `slots` slots (0: the stand-in's frame) on the GPU.
struct Cache {
    frame: wgpu::Buffer,
    slots: wgpu::Buffer,
    entries: wgpu::Buffer,
}

impl Gpu {
    fn buffer(&self, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn cache(&self, frame: &RadianceCacheFrame) -> Cache {
        let slots = u64::from(frame.slots().max(1));
        let cache = Cache {
            frame: self.buffer(RadianceCacheFrame::BYTES, wgpu::BufferUsages::UNIFORM),
            // The hash's slots and the new cells' queue after them.
            slots: self.buffer(
                radiance_cache::slot_rows(frame.slots()).max(1) * RadianceCacheSlot::BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
            entries: self.buffer(
                slots * RadianceCacheEntry::BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
        };
        self.queue
            .write_buffer(&cache.frame, 0, bytemuck::bytes_of(frame));
        cache
    }

    /// Runs entry `which` (0 keys, 1 mark, 2 read, 3 points, 4 read and
    /// mark) over `queries`;
    /// the output words.
    fn run(&self, cache: &Cache, which: usize, queries: &[Query], groups: u32) -> Vec<u32> {
        let input = self.buffer(
            (std::mem::size_of_val(queries) as u64).max(32),
            wgpu::BufferUsages::STORAGE,
        );
        self.queue
            .write_buffer(&input, 0, bytemuck::cast_slice(queries));
        let out_size = (queries.len() as u64 * 12 * 4).max(cache.entries.size() / 64 * 12);
        let out = self.buffer(out_size, wgpu::BufferUsages::STORAGE);
        let count = self.buffer(16, wgpu::BufferUsages::UNIFORM);
        self.queue.write_buffer(
            &count,
            0,
            bytemuck::cast_slice(&[queries.len() as u32, 0, 0, 0]),
        );
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                entry(0, &cache.frame),
                entry(1, &cache.slots),
                entry(2, &cache.entries),
                entry(3, &input),
                entry(4, &out),
                entry(5, &count),
            ],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipelines[which]);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        self.read(&out)
    }

    fn read(&self, buffer: &wgpu::Buffer) -> Vec<u32> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let words = bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec();
        words
    }
}

fn h(x: u32) -> f32 {
    helio_frame_api::sampling::hash(x) as f32 / u32::MAX as f32
}

/// Points about the eye within `within` metres (frame space), every side,
/// spaces 0 to 3.
fn queries(count: u32, within: f32) -> Vec<Query> {
    (0..count)
        .map(|i| {
            let r = i * 16;
            let p = [0, 1, 2].map(|k| (h(r + k) * 2.0 - 1.0) * within);
            let axis = (h(r + 4) * 3.0) as usize % 3;
            let mut n = [0.2, -0.3, 0.1];
            n[axis] = if h(r + 5) < 0.5 { -1.0 } else { 1.0 };
            let l = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            let n = n.map(|c: f32| c / l.sqrt());
            let space = (h(r + 6) * 4.0) as u32 % 4;
            Query {
                p: [p[0], p[1], p[2], 0.0],
                n: [n[0], n[1], n[2], space as f32],
            }
        })
        .collect()
}

/// Whether the level of `q` sits off a rounding boundary, so the CPU's and
/// the GPU's log2 agree on it.
fn clear_of_rounding(frame: &RadianceCacheFrame, q: &Query) -> bool {
    let p = [q.p[0], q.p[1], q.p[2]];
    let d = (0..3)
        .map(|k| (p[k] - frame.eye[k]).powi(2))
        .sum::<f32>()
        .sqrt();
    let l = (frame.offset[3] * d).log2();
    (l - l.floor() - 0.5).abs() > 1e-3
}

/// Keys from the WGSL are the Rust mirror's, bit for bit, wherever the
/// frame's origin is: the world's zero, an Earth radius away in every
/// axis's sign, and 10^12 m (past 2^32 finest cells, so the high words
/// carry), and with an origin off the 1024 m step.
#[test]
fn keys_match_the_rust_mirror_at_every_scale() {
    let Some(gpu) = gpu() else { return };
    for origin in [
        [0.0f64, 0.0, 0.0],
        [
            6_371_000.0 - 6_371_000.0 % 1024.0,
            -1024.0 * 3.0,
            -6_370_304.0,
        ],
        [1.0e12 - 1.0e12 % 1024.0, 2048.0, -1.0e12 + 1.0e12 % 1024.0],
        [1000.0, 2.0, -500.0],
    ] {
        let frame = RadianceCacheFrame::new(origin, [1.5, -0.25, 3.0], 0.04, 1 << 12, 9);
        let cache = gpu.cache(&frame);
        let qs = queries(4096, 900.0);
        let out = gpu.run(&cache, 0, &qs, 64);
        let mut checked = 0;
        for (i, q) in qs.iter().enumerate() {
            if !clear_of_rounding(&frame, q) {
                continue;
            }
            let w = &out[i * 12..i * 12 + 12];
            let p = [q.p[0], q.p[1], q.p[2]];
            let level = frame.level(p);
            let key = frame.key(p, [q.n[0], q.n[1], q.n[2]], level, q.n[3] as u32);
            let gpu_key = RadianceCacheKey {
                tag: w[1],
                x_lo: w[2],
                x_hi: w[3],
                y_lo: w[4],
                y_hi: w[5],
                z_lo: w[6],
                z_hi: w[7],
            };
            assert_eq!(w[0], level, "{origin:?} query {i}: level");
            assert_eq!(gpu_key, key, "{origin:?} query {i}");
            assert_eq!(
                w[8],
                key.bucket(frame.slots()),
                "{origin:?} query {i}: bucket"
            );
            assert_eq!(w[9], key.checksum(), "{origin:?} query {i}: checksum");
            // The world cell holds the world point (f64), at the key's level:
            // its cells across the key's side, its layers along the side's
            // axis.
            let world: [f64; 3] = std::array::from_fn(|k| origin[k] + f64::from(p[k]));
            let cell = key.cell();
            for k in 0..3 {
                let mut size = f64::from(radiance_cache::cell_size(level));
                let mut lo = cell[k] as f64 * size;
                if k as u32 == key.side() / 2 {
                    size /= f64::from(LAYERS);
                    lo = (cell[k] as f64 - f64::from(PHASE)) * size;
                }
                assert!(
                    world[k] >= lo - 1e-3 * size.max(1.0)
                        && world[k] < lo + size + 1e-3 * size.max(1.0),
                    "{origin:?} query {i}: axis {k} {} not in [{lo}, {})",
                    world[k],
                    lo + size
                );
            }
            checked += 1;
        }
        assert!(checked > 4000, "{checked} queries clear of rounding");
    }
}

/// Marks claim each cell once, with the hit's point and normal; a mark of a
/// cell in use only marks it. A read finds no value until a publisher writes
/// one, then finds it; a cell without a value finds nothing (no coarser cell
/// answers); a point a third of a cell from a cell's point reads it while its
/// ways are open, and nothing once the ways are blocked, until the mark
/// claims the finer
/// cell there and it holds a value; marks go finer at most `DESCENT` levels;
/// sides and spaces are apart; the stand-in finds nothing and writes nothing.
#[test]
fn marks_claim_cells_and_reads_find_what_a_publisher_wrote() {
    let Some(gpu) = gpu() else { return };
    let origin = [6_371_000.0 - 6_371_000.0 % 1024.0, 0.0, -1024.0 * 7.0];
    // An eye angle that puts every floor point below in quarter-metre cells
    // (1 to 1.9 m away).
    let frame = RadianceCacheFrame::new(origin, [0.0; 3], 0.18, 1 << 12, 5);
    let cache = gpu.cache(&frame);
    // A floor's worth of hits seen from above, a metre down, in space 1.
    let up = [0.0, 1.0, 0.0, 1.0];
    let floor: Vec<Query> = (0..40)
        .map(|i| Query {
            p: [
                (i % 8) as f32 * 0.37 - 1.3,
                -1.0,
                (i / 8) as f32 * 0.41 - 1.0,
                0.0,
            ],
            n: up,
        })
        .collect();
    let fine_level = frame.level([0.0, -1.0, 0.0]);
    assert!(
        floor
            .iter()
            .all(|q| frame.level([q.p[0], q.p[1], q.p[2]]) == fine_level),
        "one level for the floor"
    );
    assert!(fine_level > DESCENT, "{fine_level}");
    let groups = 1;
    gpu.run(&cache, 1, &floor, groups);
    // Twice: the second marks only.
    gpu.run(&cache, 1, &floor, groups);
    let slots: Vec<RadianceCacheSlot> = bytemuck::cast_slice(&gpu.read(&cache.slots)).to_vec();
    let mut entries: Vec<RadianceCacheEntry> =
        bytemuck::cast_slice(&gpu.read(&cache.entries)).to_vec();
    let n = frame.slots() as usize;
    let occupied: Vec<usize> = (0..n).filter(|&s| slots[s].state != 0).collect();
    // The new cells' queue after the slots: each cell claimed once, a place
    // each; a place whose mark claimed nothing holds none.
    let queued = slots[n].state as usize;
    let mut placed: Vec<usize> = slots[n + 1..n + 1 + queued]
        .iter()
        .filter(|q| q.state != u32::MAX)
        .map(|q| q.state as usize)
        .collect();
    placed.sort_unstable();
    assert_eq!(placed, occupied, "the queue holds the cells claimed");
    let key_of =
        |q: &Query, level: u32| frame.key([q.p[0], q.p[1], q.p[2]], [0.0, 1.0, 0.0], level, 1);
    let want: std::collections::HashSet<_> = floor.iter().map(|q| key_of(q, fine_level)).collect();
    assert_eq!(occupied.len(), want.len(), "one slot a cell, one level");
    for &s in &occupied {
        let e = entries[s];
        assert!(want.contains(&e.key), "slot {s}: {:?}", e.key);
        assert_eq!(slots[s].state, e.key.checksum());
        assert_eq!(slots[s].used, 5);
        assert!(!e.has_value());
        // In its bucket or the next.
        let bucket = e.key.bucket(frame.slots());
        let from = (s as u32).wrapping_sub(bucket) % frame.slots();
        assert!(
            from < 2 * radiance_cache::BUCKET,
            "slot {s} from bucket {bucket}"
        );
        let n = stream::unpack_unit(e.normal);
        assert!((n[1] - 1.0).abs() < 1e-4, "{n:?}");
    }
    // Every claimed point is one of the hits, back in the frame within a
    // 32768th of its cell (and f32's rounding there).
    let points = gpu.run(&cache, 3, &floor, frame.slots() / 64);
    for &s in &occupied {
        let p = [0, 1, 2].map(|k| f32::from_bits(points[s * 3 + k]));
        let size = radiance_cache::cell_size(entries[s].key.level());
        let near = floor
            .iter()
            .any(|q| (0..3).all(|k| (q.p[k] - p[k]).abs() <= size / 32768.0 + 1e-5));
        assert!(near, "slot {s}: {p:?}");
    }
    // Nothing found before a value.
    let out = gpu.run(&cache, 2, &floor, groups);
    assert!(out.chunks(12).take(floor.len()).all(|w| w[0] == 0));
    // A publisher's values, the first half of the cells only: direct 1 + the
    // slot, indirect 6.5 and bounced 0.5 (a read's indirect light is their
    // sum, 7), every way open (f16 65504, RADIANCE_CACHE_FAR, each half).
    let mut sorted = occupied.clone();
    sorted.sort_unstable();
    let lit: std::collections::HashSet<usize> =
        sorted[..sorted.len() / 2].iter().copied().collect();
    let light = |e: &mut RadianceCacheEntry, s: usize| {
        e.history = (e.history & 0xffff_0000) | 0x0101;
        e.direct = [1.0 + s as f32, 0.0, 0.0];
        e.indirect = [0.0, 6.5, 0.0];
        e.bounced = [0.0, 0.5, 0.0];
        e.clear = [0x7bff_7bff; 4];
    };
    for &s in &lit {
        light(&mut entries[s], s);
    }
    gpu.queue
        .write_buffer(&cache.entries, 0, bytemuck::cast_slice(&entries));
    let slot_of = |entries: &[RadianceCacheEntry], key: RadianceCacheKey| {
        (0..n).find(|&s| slots[s].state != 0 && entries[s].key == key)
    };
    let out = gpu.run(&cache, 2, &floor, groups);
    for (i, q) in floor.iter().enumerate() {
        let w = &out[i * 12..i * 12 + 4];
        let slot = slot_of(&entries, key_of(q, fine_level)).unwrap();
        if lit.contains(&slot) {
            assert_eq!(
                (w[0], w[1], f32::from_bits(w[2]), f32::from_bits(w[3])),
                (1, fine_level, 1.0 + slot as f32, 7.0),
                "query {i}"
            );
        } else {
            // Its cell has no value: nothing (no coarser cell answers).
            assert_eq!(w[0], 0, "query {i}");
        }
    }
    // A point a third of a cell along x from a lit cell's point, in the cell.
    let (i, q) = floor
        .iter()
        .enumerate()
        .find(|(_, q)| lit.contains(&slot_of(&entries, key_of(q, fine_level)).unwrap()))
        .unwrap();
    let s = slot_of(&entries, key_of(q, fine_level)).unwrap();
    let size = radiance_cache::cell_size(fine_level);
    let point = entries[s].point_in_cell();
    let dx = if point[0] < 0.5 {
        size / 3.0
    } else {
        -size / 3.0
    };
    let aside = Query {
        p: [q.p[0] + dx, q.p[1], q.p[2], 0.0],
        n: q.n,
    };
    let read = |query: Query| {
        let out = gpu.run(&cache, 2, &[query], 1);
        (out[0], out[1], f32::from_bits(out[2]))
    };
    assert_eq!(
        read(aside),
        (1, fine_level, 1.0 + s as f32),
        "query {i}: open ways"
    );
    // Something a millimetre away every way (f16 0.001, 0x1419, each half):
    // the cell's light is its point's side's, nothing for the aside point.
    entries[s].clear = [0x1419_1419; 4];
    gpu.queue
        .write_buffer(&cache.entries, 0, bytemuck::cast_slice(&entries));
    assert_eq!(read(aside).0, 0, "query {i}: blocked ways");
    // Marks of the aside point claim the finer cells one level at a time (a
    // new cell holds where it was seated), each blocked in turn, down to
    // DESCENT levels and no finer.
    let p = [q.p[0] + dx, q.p[1], q.p[2]];
    for k in 1..=DESCENT + 1 {
        gpu.run(&cache, 1, &[aside], 1);
        let slots_now: Vec<RadianceCacheSlot> =
            bytemuck::cast_slice(&gpu.read(&cache.slots)).to_vec();
        let mut now: Vec<RadianceCacheEntry> =
            bytemuck::cast_slice(&gpu.read(&cache.entries)).to_vec();
        let finer = frame.key(p, [0.0, 1.0, 0.0], fine_level - k, 1);
        let claimed = (0..n).find(|&t| slots_now[t].state != 0 && now[t].key == finer);
        if k > DESCENT {
            assert!(claimed.is_none(), "a mark {k} levels finer");
            break;
        }
        let t = claimed.unwrap_or_else(|| panic!("no cell {k} levels finer"));
        // Lit with its ways open: the aside point reads it.
        light(&mut now[t], t);
        gpu.queue
            .write_buffer(&cache.entries, 0, bytemuck::cast_slice(&now));
        assert_eq!(
            read(aside),
            (1, fine_level - k, 1.0 + t as f32),
            "{k} finer"
        );
        // Blocked too, for the next level's mark.
        now[t].clear = [0x1419_1419; 4];
        // Its point a little off the aside point, so the block holds there.
        now[t].point ^= 1 << 9;
        gpu.queue
            .write_buffer(&cache.entries, 0, bytemuck::cast_slice(&now));
        assert_eq!(read(aside).0, 0, "{k} finer, blocked");
    }
    let mut entries: Vec<RadianceCacheEntry> =
        bytemuck::cast_slice(&gpu.read(&cache.entries)).to_vec();
    entries[s].clear = [0x7bff_7bff; 4];
    gpu.queue
        .write_buffer(&cache.entries, 0, bytemuck::cast_slice(&entries));
    // The other side, another space: other cells, nothing found.
    let flipped: Vec<Query> = floor
        .iter()
        .map(|q| Query {
            p: q.p,
            n: [0.0, -1.0, 0.0, 1.0],
        })
        .chain(floor.iter().map(|q| Query {
            p: q.p,
            n: [0.0, 1.0, 0.0, 2.0],
        }))
        .collect();
    let out = gpu.run(&cache, 2, &flipped, 2);
    assert!(out.chunks(12).take(flipped.len()).all(|w| w[0] == 0));
    // The stand-in finds nothing; a frame without slots writes nothing.
    let stand_in = radiance_cache::stand_in(&gpu.device);
    let none = Cache {
        frame: stand_in.frame,
        slots: stand_in.slots,
        entries: stand_in.entries,
    };
    gpu.run(&none, 1, &floor, groups);
    let out = gpu.run(&none, 2, &floor, groups);
    assert!(out.chunks(12).take(floor.len()).all(|w| w[0] == 0));
    let empty = gpu.cache(&RadianceCacheFrame::default());
    gpu.run(&empty, 1, &floor, groups);
    assert!(gpu.read(&empty.slots).iter().all(|&w| w == 0));
    assert!(gpu.read(&empty.entries).iter().all(|&w| w == 0));
}

/// 4,000 leaves of every orientation in one cube claim its six directions and
/// nothing finer, whose light then holds for all of them: the mean of their
/// reads is the six cells' light by the square of the normals' components
/// (a third an axis over all orientations). As surfaces they claim hundreds.
#[test]
fn a_crown_s_leaves_share_six_cells() {
    let Some(gpu) = gpu() else { return };
    let frame = RadianceCacheFrame::new([0.0; 3], [0.0; 3], 0.18, 1 << 12, 5);
    let leaf = |i: u32| {
        // In [4, 4.9] m along x, inside the 2 m cell there.
        let u = |k: u32| h(i * 5 + k);
        let (z, turn) = (2.0 * u(3) - 1.0, std::f32::consts::TAU * u(4));
        let r = (1.0 - z * z).sqrt();
        (
            [4.1 + 0.8 * u(0), 0.1 + 0.8 * u(1), 0.1 + 0.8 * u(2), 0.0],
            [r * turn.cos(), r * turn.sin(), z],
        )
    };
    let queries = |space: f32| -> Vec<Query> {
        (0..4000)
            .map(|i| {
                let (p, n) = leaf(i);
                Query {
                    p,
                    n: [n[0], n[1], n[2], space],
                }
            })
            .collect()
    };
    let level = frame.level([4.5, 0.5, 0.5]) + radiance_cache::LEAF_LEVELS;
    let cache = gpu.cache(&frame);
    let leaves = queries(1001.0);
    gpu.run(&cache, 1, &leaves, 63);
    let (slots, mut entries) = occupied(&gpu, &cache, frame.slots());
    let mut sides: Vec<u32> = slots.iter().map(|&s| entries[s].key.side()).collect();
    sides.sort_unstable();
    assert_eq!(sides, (8..14).collect::<Vec<_>>());
    for &s in &slots {
        assert_eq!(entries[s].key.level(), level);
        let side = entries[s].key.side() - radiance_cache::LEAF_SIDE;
        lit(&mut entries[s], 1.0 + side as f32);
    }
    gpu.queue
        .write_buffer(&cache.entries, 0, bytemuck::cast_slice(&entries));
    let out = gpu.run(&cache, 4, &leaves, 63);
    let mut mean = 0.0;
    for (i, w) in out.chunks(12).take(leaves.len()).enumerate() {
        assert_eq!((w[0], w[1]), (1, level), "leaf {i}");
        mean += f32::from_bits(w[2]) / leaves.len() as f32;
        // Never the light of the direction it turns away from.
        let side = f32::from_bits(w[2]) as usize - 1;
        let along = leaves[i].n[side / 2];
        assert_eq!(side % 2 == 1, along < 0.0, "leaf {i}: side {side}");
    }
    // Sides 1 to 6 alike: 3.5, within 4 standard errors (1.708 / sqrt(4000)).
    assert!((mean - 3.5).abs() < 0.11, "{mean}");
    let (now, _) = occupied(&gpu, &cache, frame.slots());
    assert_eq!(now.len(), 6, "reads that mark claim no more");

    let cache = gpu.cache(&frame);
    gpu.run(&cache, 1, &queries(1.0), 63);
    let (surfaces, _) = occupied(&gpu, &cache, frame.slots());
    println!("as surfaces: {} cells before any descent", surfaces.len());
    assert!(surfaces.len() > 6);
}

/// The queue's `used` word turns that share of claims away, another draw each
/// frame, and never a mark of a cell that is there.
#[test]
fn a_share_of_the_claims_is_turned_away() {
    let Some(gpu) = gpu() else { return };
    let slots = 1u32 << 14;
    let at = |i: u32| {
        [
            (i % 64) as f32 * 2.0 - 64.0,
            -1.0,
            (i / 64) as f32 * 2.0 - 64.0,
            0.0,
        ]
    };
    let hits: Vec<Query> = (0..2048)
        .map(|i| Query {
            p: at(i),
            n: [0.0, 1.0, 0.0, 1.0],
        })
        .collect();
    let frame = RadianceCacheFrame::new([0.0; 3], [0.0; 3], 0.01, slots, 5);
    let cache = gpu.cache(&frame);
    let header = u64::from(slots) * RadianceCacheSlot::BYTES;
    let share = (0.9 * 4_294_967_296.0_f64) as u32;
    gpu.queue
        .write_buffer(&cache.slots, header + 4, bytemuck::bytes_of(&share));
    gpu.run(&cache, 1, &hits, 32);
    let first = occupied(&gpu, &cache, slots).0.len();
    // 2048 / 10, 4 standard deviations of 13.6.
    assert!(first.abs_diff(205) < 55, "{first} let in");
    gpu.run(&cache, 1, &hits, 32);
    assert_eq!(
        occupied(&gpu, &cache, slots).0.len(),
        first,
        "one draw a frame"
    );
    let next = RadianceCacheFrame::new([0.0; 3], [0.0; 3], 0.01, slots, 6);
    gpu.queue
        .write_buffer(&cache.frame, 0, bytemuck::bytes_of(&next));
    gpu.run(&cache, 1, &hits, 32);
    let both = occupied(&gpu, &cache, slots).0;
    assert!(
        both.len() > first + 100,
        "{} after the next frame",
        both.len()
    );
    let rows: Vec<RadianceCacheSlot> = bytemuck::cast_slice(&gpu.read(&cache.slots)).to_vec();
    assert!(both.iter().all(|&s| rows[s].used == 6), "all marked");
}

/// The slots holding a cell, and their entries.
fn occupied(gpu: &Gpu, cache: &Cache, slots: u32) -> (Vec<usize>, Vec<RadianceCacheEntry>) {
    let rows: Vec<RadianceCacheSlot> = bytemuck::cast_slice(&gpu.read(&cache.slots)).to_vec();
    let entries: Vec<RadianceCacheEntry> = bytemuck::cast_slice(&gpu.read(&cache.entries)).to_vec();
    let used = (0..slots as usize)
        .filter(|&s| rows[s].state != 0)
        .collect();
    (used, entries)
}

/// A publisher's value in cell `e`: direct `direct`, indirect 0, every way
/// open.
fn lit(e: &mut RadianceCacheEntry, direct: f32) {
    e.history = (e.history & 0xffff_0000) | 0x0101;
    e.direct = [direct, 0.0, 0.0];
    e.indirect = [0.0; 3];
    e.bounced = [0.0; 3];
    e.clear = [0x7bff_7bff; 4];
}

/// Hits facing up on a grid of `x` by `z` within one quarter-metre cell's
/// footprint (x and z in [0, 1/4) m), at heights `y(x)`.
fn footprint(y: impl Fn(f32) -> f32) -> Vec<Query> {
    (0..10)
        .flat_map(|i| (0..4).map(move |j| (i, j)))
        .map(|(i, j)| {
            let x = 0.0125 + 0.025 * i as f32;
            Query {
                p: [x, y(x), 0.03 + 0.06 * j as f32, 0.0],
                n: [0.0, 1.0, 0.0, 1.0],
            }
        })
        .collect()
}

/// Two parallel surfaces inside one cell's footprint, 8 cm apart (a slab's
/// top over the floor beside it: one cube of the quarter-metre level holds
/// both), are two cells of the surface's level, each read with its own
/// light, none finer; stepped relief claims one cell a layer it spans at the
/// surface's level (at most `floor(relief / thickness) + 2`), and reads it
/// there once lit, claiming nothing finer: steps of 1 cm (under a layer's
/// 1/32 m) and of 5 cm (over it), 4 cm and 20 cm of relief.
#[test]
fn relief_shares_a_level_and_parallel_surfaces_keep_their_light() {
    let Some(gpu) = gpu() else { return };
    let origin = [6_371_000.0 - 6_371_000.0 % 1024.0, 0.0, -1024.0 * 7.0];
    // Quarter-metre cells for every hit below (1.2 to 1.5 m away).
    let frame = RadianceCacheFrame::new(origin, [0.0; 3], 0.18, 1 << 12, 5);
    let level = frame.level([0.0, -1.48, 0.0]);
    assert_eq!(radiance_cache::cell_size(level), 0.25);
    let thickness = 0.25 / LAYERS as f32;
    let reads = |cache: &Cache, qs: &[Query], which: usize| {
        let out = gpu.run(cache, which, qs, 1);
        (0..qs.len())
            .map(|i| {
                (
                    out[i * 12],
                    out[i * 12 + 1],
                    f32::from_bits(out[i * 12 + 2]),
                )
            })
            .collect::<Vec<_>>()
    };
    // The floor at -1.48 m under x < 1/8 m, the slab's top at -1.40 m past it.
    let floor_at = -1.48;
    let top_at = -1.40;
    let both = footprint(|x| if x < 0.125 { floor_at } else { top_at });
    for q in &both {
        assert_eq!(frame.level([q.p[0], q.p[1], q.p[2]]), level);
    }
    let cache = gpu.cache(&frame);
    // Read and marked: new cells, nothing found.
    assert!(reads(&cache, &both, 4).iter().all(|r| r.0 == 0));
    let (used, mut entries) = occupied(&gpu, &cache, frame.slots());
    assert_eq!(used.len(), 2, "a cell a surface");
    for &s in &used {
        assert_eq!(entries[s].key.level(), level);
        let on_top = (radiance_cache_point_y(&frame, &entries[s]) - top_at).abs() < 0.01;
        lit(&mut entries[s], if on_top { 5.0 } else { 1.0 });
    }
    gpu.queue
        .write_buffer(&cache.entries, 0, bytemuck::cast_slice(&entries));
    for (q, r) in both.iter().zip(reads(&cache, &both, 4)) {
        let want = if q.p[1] == top_at { 5.0 } else { 1.0 };
        assert_eq!(r, (1, level, want), "{:?}", q.p);
    }
    assert_eq!(
        occupied(&gpu, &cache, frame.slots()).0.len(),
        2,
        "nothing finer"
    );
    // Stepped relief across the footprint.
    for step in [0.01f32, 0.05] {
        let stairs = footprint(|x| floor_at + step * (x / 0.05).floor());
        let relief = step * 4.0;
        let cache = gpu.cache(&frame);
        gpu.run(&cache, 1, &stairs, 1);
        let (used, mut entries) = occupied(&gpu, &cache, frame.slots());
        let bound = (relief / thickness).floor() as usize + 2;
        println!("steps of {step} m: {} cells (bound {bound})", used.len());
        assert!(
            !used.is_empty() && used.len() <= bound,
            "steps of {step} m: {} cells, bound {bound}",
            used.len()
        );
        for &s in &used {
            assert_eq!(entries[s].key.level(), level, "steps of {step} m");
            lit(&mut entries[s], 2.0);
        }
        gpu.queue
            .write_buffer(&cache.entries, 0, bytemuck::cast_slice(&entries));
        for (q, r) in stairs.iter().zip(reads(&cache, &stairs, 4)) {
            assert_eq!(r, (1, level, 2.0), "steps of {step} m at {:?}", q.p);
        }
        assert_eq!(
            occupied(&gpu, &cache, frame.slots()).0.len(),
            used.len(),
            "steps of {step} m: nothing finer"
        );
    }
}

/// Entry `e`'s point's height, frame space (its layer and its place in it).
fn radiance_cache_point_y(frame: &RadianceCacheFrame, e: &RadianceCacheEntry) -> f32 {
    let level = e.key.level();
    let o = frame.origin_cell(level, e.key.side());
    let size = radiance_cache::cell_size(level) / LAYERS as f32;
    let layer = (e.key.cell()[1] - o[1]) as f32 + e.point_in_cell()[1] - PHASE;
    layer * size - frame.offset[1]
}
