use helio_core::profiling::{FINISH_SCOPE, SUBMIT_SCOPE, UPLOADS_SCOPE};
use helio_core::{PassContext, PassIo, Profiler, RenderGraph, RenderPass, Result};
use std::sync::Arc;
mod support;

/// An outer timing scope must include work submitted on the graphics encoder
/// after the nested compute scope. This is a scope/ordering regression, not a
/// benchmark or a hardware performance threshold.
#[test]
fn whole_frame_timestamp_spans_both_encoders_and_nested_scopes() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Ok(adapter) = instance.request_adapter(&Default::default()).await else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: whole frame timing");
            return;
        };
        let features =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        assert!(
            adapter.features().contains(features),
            "timestamp-capable GPU required"
        );
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: features,
                ..Default::default()
            })
            .await
            .unwrap();
        let mut profiler = Profiler::new(&device, &queue);
        let scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timed graphics-encoder work"),
            size: 8 * 1024 * 1024,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut compute = device.create_command_encoder(&Default::default());
        let mut graphics = device.create_command_encoder(&Default::default());
        profiler.begin_gpu_pass(&mut compute, "__graph_frame");
        profiler.begin_gpu_pass(&mut compute, "inner");
        profiler.end_gpu_pass(&mut compute, "inner");
        graphics.clear_buffer(&scratch, 0, None);
        profiler.end_gpu_pass(&mut graphics, "__graph_frame");
        profiler.resolve_gpu_queries(&mut graphics, 17);
        queue.submit([compute.finish(), graphics.finish()]);
        let timings = profiler.read_gpu_timestamps_blocking(&device);
        assert_eq!(timings.len(), 2, "both nested scopes must complete");
        let outer = timings
            .iter()
            .find(|s| s.name == "__graph_frame")
            .unwrap()
            .duration_ns;
        let inner = timings
            .iter()
            .find(|s| s.name == "inner")
            .unwrap()
            .duration_ns;
        assert!(
            outer > inner,
            "outer scope must include graphics-encoder work: {outer} <= {inner}"
        );
        profiler.update_snapshot(17, ["inner"].into_iter());
        let snapshot = profiler.timing_snapshot();
        assert_eq!(snapshot.gpu_frame_index, Some(17));
        assert_eq!(snapshot.query_overflows, 0);
        assert_eq!(profiler.gpu_frame_ms(), Some(outer as f32 / 1_000_000.0));
        assert_eq!(snapshot.total_gpu_ms, profiler.gpu_frame_ms());
        // The envelope is kept in the snapshot (it explains queue
        // backpressure), but as a GPU-only scope after the graph's passes,
        // not as a pass with CPU time.
        let names: Vec<&str> = snapshot.passes.iter().map(|p| p.name).collect();
        assert_eq!(names, ["inner", "__graph_frame"]);
        assert_eq!(snapshot.passes[0].gpu_ms, Some(inner as f32 / 1_000_000.0));
        assert_eq!(
            snapshot.passes[1].cpu_ms, None,
            "the outer scope is not a render pass"
        );
        assert_eq!(snapshot.passes[1].gpu_ms, Some(outer as f32 / 1_000_000.0));
    });
}

/// A device that takes timestamps at the start and end of passes only, as
/// Apple's: each pass counts for every scope open on its own encoder.
#[test]
fn passes_time_their_scopes_without_timestamps_between_commands() {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Ok(adapter) = instance.request_adapter(&Default::default()).await else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: pass timing");
            return;
        };
        let features = wgpu::Features::TIMESTAMP_QUERY;
        assert!(adapter.features().contains(features));
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: features,
                ..Default::default()
            })
            .await
            .unwrap();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage, read_write> sum: array<u32, 64>;
                 @compute @workgroup_size(64)
                 fn main(@builtin(local_invocation_index) i: u32) {
                     for (var n = 0u; n < 20000u; n++) { sum[i] = sum[i] * 1664525u + n; }
                 }"
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        let work = |encoder: &mut wgpu::CommandEncoder, profiler: &Profiler| {
            let mut cmds = helio_core::CommandRecorder::from_encoder(encoder).timed_by(profiler);
            let mut pass = cmds.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(8, 1, 1);
        };

        let mut profiler = Profiler::new(&device, &queue);
        profiler.set_enabled(true);
        let mut compute = device.create_command_encoder(&Default::default());
        let mut graphics = device.create_command_encoder(&Default::default());
        profiler.begin_gpu_pass(&mut compute, "__graph_compute");
        profiler.begin_gpu_pass(&mut graphics, "__graph_graphics");
        for name in ["one", "two"] {
            profiler.begin_gpu_pass(&mut graphics, name);
            profiler.begin_gpu_pass(&mut compute, name);
            work(&mut graphics, &profiler);
            if name == "two" {
                work(&mut compute, &profiler);
            }
            profiler.end_gpu_pass(&mut compute, name);
            profiler.end_gpu_pass(&mut graphics, name);
        }
        profiler.end_gpu_pass(&mut graphics, "__graph_graphics");
        profiler.end_gpu_pass(&mut compute, "__graph_compute");
        profiler.resolve_gpu_queries(&mut graphics, 3);
        queue.submit([compute.finish(), graphics.finish()]);
        let timings = profiler.read_gpu_timestamps_blocking(&device).to_vec();
        let ns = |name: &str| {
            let timing = timings.iter().find(|t| t.name == name);
            timing
                .unwrap_or_else(|| panic!("{name}: {timings:?}"))
                .duration_ns
        };
        assert_eq!(timings.len(), 4, "{timings:?}");
        assert!(timings.iter().all(|t| t.duration_ns > 0), "{timings:?}");
        // One pass of the three was on the compute stream.
        assert!(ns("two") >= ns("__graph_compute"), "{timings:?}");
        assert!(ns("__graph_graphics") >= ns("one"), "{timings:?}");
        profiler.update_snapshot(3, ["one", "two"].into_iter());
        assert!(profiler.gpu_frame_ms().is_some_and(|ms| ms > 0.0));
    });
}

/// Copies and queue work have their own entries: the deferred uploads' GPU
/// time, and the CPU time of finishing the encoders and of submitting.
#[test]
fn a_graph_frame_times_its_uploads_finish_and_submit() {
    struct Upload(wgpu::Buffer);
    impl RenderPass for Upload {
        fn name(&self) -> &'static str {
            "upload"
        }
        fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
            ctx.write_buffer(&self.0, 0, &vec![7; 4 * 1024 * 1024]);
            Ok(())
        }
        fn publish(&self, _ports: &mut PassIo<'_>) {}
    }
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Ok(adapter) = instance.request_adapter(&Default::default()).await else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: upload timing");
            return;
        };
        let features =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        assert!(
            adapter.features().contains(features),
            "timestamp-capable GPU required"
        );
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: features,
                ..Default::default()
            })
            .await
            .unwrap();
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uploaded"),
            size: 4 * 1024 * 1024,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = target.create_view(&Default::default());
        let mut graph = RenderGraph::new(&device, &queue);
        graph.add_pass(Box::new(Upload(buffer)));
        graph.lock(1, 1);
        let scene = support::SceneInputAdapter::new(device.clone(), queue.clone());
        // The second frame reads the first's timestamps.
        for _ in 0..2 {
            graph.execute(&scene, &view, &view).unwrap();
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        let snapshot = graph.profiler().timing_snapshot();
        let entry = |name: &str| {
            let pass = snapshot.passes.iter().find(|p| p.name == name);
            *pass.unwrap_or_else(|| panic!("{name}: {:?}", snapshot.passes))
        };
        assert!(entry(UPLOADS_SCOPE).gpu_ms.is_some_and(|ms| ms > 0.0));
        assert!(entry(FINISH_SCOPE).cpu_ms.is_some());
        assert!(entry(SUBMIT_SCOPE).cpu_ms.is_some());
        let passes_cpu = entry("upload").cpu_ms.unwrap();
        assert_eq!(snapshot.total_cpu_ms, Some(passes_cpu));
    });
}
