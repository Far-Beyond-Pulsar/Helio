use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use helio_core::Result as HelioResult;

use crate::camera::Camera;

use super::debug::DebugCameraUniform;
use super::renderer_impl::Renderer;

/// R1/R2 low-discrepancy jitter — matches the sequence used by TSR passes.
use helio_core::temporal::r1_r2_jitter;

impl Renderer {
    /// Render and present one app window frame. When an XR session is active,
    /// Helio renders both eyes, submits them to the headset, and mirrors the
    /// stereo pair into the app's ordinary window surface.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_window_frame(
        &mut self,
        camera: &Camera,
        surface: &wgpu::Surface<'_>,
    ) -> HelioResult<()> {
        if self.xr.is_some() {
            self.set_xr_camera(camera.clone());
            return self.render_xr_to_surface(Some(surface));
        }

        let output = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            _ => return Ok(()),
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.render(camera, &view)?;
        self.queue.present(output);
        Ok(())
    }

    pub fn render(&mut self, camera: &Camera, target: &wgpu::TextureView) -> HelioResult<()> {
        // What the renderer allocates here (its targets, uploads, the profiler) is
        // Helio's; its passes and derivations open their own owners (`helio_core::vram`).
        let _vram_owner = helio_core::vram::helio();
        helio_core::cpu_scope!("Helio::Renderer::render");
        // Treat the caller's ordinary output texture as the PC mirror when
        // this renderer was created by HelioGraphicsContext with XR active.
        // The application keeps its usual one-camera/one-output frame call;
        // Helio owns stereo submission and the mirror composition.
        #[cfg(not(target_arch = "wasm32"))]
        if self.xr.is_some() {
            self.set_xr_camera(camera.clone());
            return self.render_xr(Some(target));
        }
        // Drive wgpu's callback and deferred-destruction queues every frame
        // when Helio owns the device. On a device shared with the host
        // (`owns_device = false`) don't: polling takes wgpu's device-wide
        // locks and waits behind the host's submits and presents, and wgpu
        // already maintains the device on every `Queue::submit` (the host's
        // and Helio's own), which delivers map callbacks and frees resources.
        if self.owns_device {
            helio_core::cpu_scope!("Helio: device.poll");
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
        {
            helio_core::cpu_scope!("Helio: apply_coordinate_spaces");
            self.apply_coordinate_spaces();
        }
        // Before the rebuild drain: a pending rebuild builds from the latest
        // shader sources anyway, so a reload on the same frame costs nothing.
        #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
        self.poll_shader_reload();

        if let Some((w, h)) = self.pending_resize.take() {
            helio_core::cpu_scope!("Helio: apply_resize_now");
            self.apply_resize_now(w, h);
        }
        // After the resize (the pipeline builds at the new size), before the
        // rebuild (a new pipeline is a rebuild already).
        self.advance_pipeline();
        // A rebuild waits for a pipeline still building: that pipeline is
        // built from the configuration as it was asked for, and installs
        // before the next one starts (`begin_rebuild` defers the same way).
        if self.pending_rebuild && self.pipeline_build.is_some() && self.supersede_build() {
            self.pending_rebuild = false;
        }
        if self.pipeline_build.is_none() && std::mem::take(&mut self.pending_rebuild) {
            helio_core::cpu_scope!("Helio: rebuild graph");
            self.begin_rebuild();
            if self.blocking_builds {
                self.finish_pipeline_build(true);
            }
        }

        let now = Instant::now();
        let dt = now
            .duration_since(self.last_render_time)
            .as_secs_f32()
            .min(0.1);
        self.last_render_time = now;
        self.delta_time = self.frame_delta_override.unwrap_or(dt);
        self.frame_times[self.frame_times_cursor] = dt;
        self.frame_times_cursor = (self.frame_times_cursor + 1) % self.frame_times.len();
        self.graph.set_delta_time(self.delta_time);
        self.advance_frame_clock(self.delta_time);

        let internal_w = (((self.output_width as f32) * self.render_scale).ceil() as u32).max(1);
        let internal_h = (((self.output_height as f32) * self.render_scale).ceil() as u32).max(1);

        // Frame sequencing is renderer scheduling state; scene identity comes
        // from the SceneDB projection below.
        let frame_idx = self.frame_times_cursor as u64;
        let (jitter_mat, jx, jy) = if self.enable_jitter || self.camera_jitter_override.is_some() {
            // Use R1/R2 plastic-ratio jitter to match TAA and TSR passes.
            let jitter = self
                .camera_jitter_override
                .unwrap_or_else(|| r1_r2_jitter(frame_idx));
            let jx = jitter[0] * 2.0 / (internal_w as f32);
            let jy = jitter[1] * 2.0 / (internal_h as f32);
            let jitter_mat = glam::Mat4::from_translation(glam::Vec3::new(jx, jy, 0.0));
            (jitter_mat, jx, jy)
        } else {
            (glam::Mat4::IDENTITY, 0.0, 0.0)
        };
        let origin = self.origin_for(camera.eye);
        // Output-resolution editor handles must align with unjittered pointer rays.
        let col = camera.view_proj_in(origin).to_cols_array();
        let debug_camera_uniform = DebugCameraUniform {
            view_proj: [
                [col[0], col[1], col[2], col[3]],
                [col[4], col[5], col[6], col[7]],
                [col[8], col[9], col[10], col[11]],
                [col[12], col[13], col[14], col[15]],
            ],
        };
        {
            helio_core::cpu_scope!("Helio: upload camera");
            self.queue.write_buffer(
                &self.debug_camera_buffer,
                0,
                bytemuck::bytes_of(&debug_camera_uniform),
            );

            // Generation first, from the camera as supplied: jitter moves
            // the uploaded projection every frame and is not a camera change.
            self.note_camera(camera);
            let mut jittered_camera = camera.clone();
            jittered_camera.proj = jitter_mat * camera.proj;
            jittered_camera.jitter = [jx, jy];
            self.upload_camera(&jittered_camera);
        }

        // Target clear + per-frame uploads + graph execution + cull-stats
        // readback, all shared with the XR path.
        self.submit_frame(target, false)?;
        Ok(())
    }

    /// Upload every per-frame scene buffer (billboards, water, post-process
    /// volumes, material bindings, baked resources), assemble
    /// [`helio_core::ResourceRegistry`], clear `target`, execute the graph and kick
    /// off the cull-stats readback. Shared by the mono and XR render paths.
    ///
    /// The camera must have been uploaded already (`upload_camera` /
    /// `upload_stereo_camera`) and the frontend's SceneDB flushed.
    ///
    /// `multiview` selects a `multiview_mask = 0b11` clear pass, required when
    /// `target` is a two-layer array view (the OpenXR swapchain image). In
    /// multiview mode the graph's render passes and `depth_texture` resource get
    /// the renderer's two-layer XR depth target; otherwise they get the
    /// single-layer desktop target. Sampling passes use `depth_sampler_view`,
    /// which exposes layer 0 as a plain D2 view in XR.
    fn submit_frame(&mut self, target: &wgpu::TextureView, multiview: bool) -> HelioResult<()> {
        let finisher = Arc::clone(self.finisher());
        // The frame's ray-traced scene, if its builder published one for this
        // frame (`helio_frame_api::rays`): good for this frame only.
        let rays = self.scene_payloads.take(&helio_frame_api::rays::SCENE_RAYS);
        helio_core::cpu_scope!("Helio::Renderer::submit_frame");
        self.last_submission = None;
        let upscale = self.upscale_options;
        if let Some(tsr) = self.find_pass_mut::<helio_pass_tsr::TsrPass>() {
            tsr.set_tuning(
                upscale.history_frames,
                upscale.moving_history_frames,
                upscale.filter_sigma,
                upscale.sharpening,
            );
        }
        #[cfg(not(target_arch = "wasm32"))]
        let depth: &wgpu::TextureView = if multiview {
            self.xr_depth_view.as_ref().ok_or_else(|| {
                invalid_xr(
                    "render_xr() called but the renderer has no multiview depth view \
                     (was RendererConfig built with enable_xr?)",
                )
            })?
        } else {
            &self.depth_view
        };
        #[cfg(target_arch = "wasm32")]
        let depth: &wgpu::TextureView = &self.depth_view;

        // Keep every pass's `RenderPass::set_editor_mode` in sync every
        // frame — not just once at graph construction — because a rebuild
        // (a configuration change, shader reload) replaces the graph via
        // `graph_rebuilder`, producing fresh pass instances that default
        // back to game mode. Cheap: a no-op virtual call per pass for the
        // (overwhelming) majority that don't override it.
        self.graph.set_editor_mode(self.editor_mode);

        let mut editor_guides = helio_core::resource_keys::EditorGuides::of(false, true, true, 0.0);
        if let Ok(mut state) = self.debug_state.lock() {
            state.world_origin = self.world_origin;
            editor_guides = helio_core::resource_keys::EditorGuides::of(
                self.editor_mode,
                state.editor_grid_shown,
                state.editor_grid_visible,
                state.editor_grid_step,
            );
        }
        // Frame inputs features supply (the materials' texture table):
        // refreshed before anything is published.
        self.graph
            .update_frame_inputs(&helio_core::FrameInputContext {
                device: &self.device,
                queue: &self.queue,
                camera: &self.camera_data,
                frame_num: self.frame_count,
            })?;
        let mut resource_registry = helio_core::ResourceRegistry::empty();
        // Pass-owned buffers are published through the graph before any pass
        // executes. The renderer only consumes the generic contracts and no
        // longer downcasts into GBufferPass to discover its storage.
        self.graph
            .publish_frame_inputs(&self.camera_data, &mut resource_registry);
        // The frame's coordinate-space table (the renderer's: every kind
        // places content by space through it).
        self.coordinate_space_table
            .upload(&self.queue, &self.coordinate_spaces);
        let coordinate_spaces = self.coordinate_space_table.frame_data();
        let clear_color = self.clear_color;
        let ambient = self
            .graph_config
            .features
            .get_or_default::<helio_frame_api::lighting::AmbientLight>();
        resource_registry.write(
            helio_core::resource_keys::render_environment(),
            helio_core::RenderEnvironment {
                clear_color,
                ambient_color: ambient.color,
                ambient_intensity: ambient.intensity,
                tlas: rays.as_deref().map(|rays| &*rays.tlas),
            },
            "Renderer",
        );
        resource_registry.write(
            helio_core::resource_keys::editor_guides(),
            editor_guides,
            "Renderer",
        );
        for (key, buffer) in rays.iter().flat_map(|rays| rays.buffers.iter()) {
            resource_registry.write(helio_core::ResourceKey::new(*key), buffer, "Renderer");
        }
        // Content without a coordinate space of its own uses `space_id = 0`
        // (identity). Passes that place content by space (an object kind's
        // culling and drawers, the portals) hard-require this resource and
        // would never dispatch without it.
        resource_registry.write(
            helio_core::resource_keys::coordinate_spaces(),
            coordinate_spaces,
            "Renderer",
        );
        // Geometry, materials, lights, shadows, and transforms are SceneDB
        // component buffers. Passes resolve them by BufferKey from the
        // read-only SceneInput projection; Renderer owns none of those rows.
        #[cfg(not(target_arch = "wasm32"))]
        let depth_texture: &wgpu::Texture = if multiview {
            self.xr_depth_texture.as_ref().ok_or_else(|| {
                invalid_xr(
                    "render_xr() called but the renderer has no multiview depth texture \
                     (was RendererConfig built with enable_xr?)",
                )
            })?
        } else {
            &self.depth_texture
        };
        #[cfg(target_arch = "wasm32")]
        let depth_texture: &wgpu::Texture = &self.depth_texture;
        resource_registry.write(
            helio_core::ResourceKey::new(helio_core::resource_keys::DEPTH_TEXTURE),
            depth_texture,
            "Renderer",
        );
        #[cfg(not(target_arch = "wasm32"))]
        let depth_sampler_view: &wgpu::TextureView = if multiview {
            self.xr_depth_view_layer0
                .as_ref()
                .map(|v| v as &wgpu::TextureView)
                .unwrap_or(&self.depth_view)
        } else {
            &self.depth_view
        };
        #[cfg(target_arch = "wasm32")]
        let depth_sampler_view: &wgpu::TextureView = &self.depth_view;
        resource_registry.write(
            helio_core::ResourceKey::new("depth_sampler_view"),
            depth_sampler_view,
            "Renderer",
        );
        if let Some(v) = self
            .full_res_depth_view
            .as_ref()
            .map(|v| v as &wgpu::TextureView)
        {
            resource_registry.write(
                helio_core::ResourceKey::new(helio_frame_api::depth::FULL_RES_DEPTH),
                v,
                "Renderer",
            );
        }
        if let Some(t) = self
            .full_res_depth_texture
            .as_ref()
            .map(|t| t as &wgpu::Texture)
        {
            resource_registry.write(
                helio_core::ResourceKey::new("full_res_depth_texture"),
                t,
                "Renderer",
            );
        }

        // What the host recorded for this frame runs first
        // ([`Renderer::submit_with_frame`]).
        for work in self.host_work.drain(..) {
            self.graph.submit_with_next_frame(work);
        }
        self.graph.set_finisher(Arc::clone(&finisher));
        self.graph
            .set_finish_segment_budget(self.cpu_options.finish_segment_budget);

        // Target clear + cull-stats clear are batched into a single command
        // buffer/submit. Each `queue.submit()` is a real driver sync point
        // (validation, fence work) — issuing two of them back-to-back for a
        // full-screen clear and a 32-byte buffer clear was pure overhead.
        let clear = wgpu::Color {
            r: clear_color[0] as f64,
            g: clear_color[1] as f64,
            b: clear_color[2] as f64,
            a: clear_color[3] as f64,
        };
        let mut clear_encoder =
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Renderer Target Clear"),
                });
        self.graph
            .profiler_mut()
            .begin_gpu_pass(&mut clear_encoder, "__renderer_target_clear");
        // Skipped when a pass overwrites the whole target before anything
        // reads it (see `RenderPass::initializes_target`): the clear would be a
        // full output-resolution write that nothing ever observes.
        if !self.graph.initializes_target() {
            let _pass = clear_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Renderer Target Clear Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: if multiview {
                    Some(std::num::NonZeroU32::new(0b11).unwrap())
                } else {
                    None
                },
            });
        }
        // The last frame's stats out, this frame's counters cleared: in this
        // submission, so they cost no submit of their own.
        self.stats.cycle(&mut clear_encoder);
        self.graph
            .profiler_mut()
            .end_gpu_pass(&mut clear_encoder, "__renderer_target_clear");
        // It goes out in the graph's first submission.
        self.graph
            .submit_with_next_frame(finisher.finish(clear_encoder));

        let _graph_start = Instant::now();
        let scene_input = {
            helio_core::cpu_scope!("Helio: SceneInputAdapter::from_scene_db");
            let mut scene_input = crate::renderer::input::SceneInputAdapter::from_scene_db(
                &self.scene_db,
                &self.camera_buffer,
                &self.camera_data,
                self.camera_generation,
                self.frame_count,
                self.world_origin,
            );
            scene_input.set_payloads(self.scene_payloads.clone());
            // The scene's derived buffers are for a pipeline's passes; the status
            // screen reads none.
            if self.pipeline_status.is_ready() {
                helio_core::cpu_scope!("Helio: scene derivations");
                scene_input.run_derivations(&mut self.scene_derivations);
            }
            scene_input
        };
        // A host that keeps drawing while pipelines build does so while view
        // graphs build too.
        self.graph.set_blocking_view_builds(self.blocking_builds);
        let executed = {
            helio_core::cpu_scope!("Helio: RenderGraph execute");
            self.graph
                .execute_with_registry(&scene_input, target, depth, &mut resource_registry)
        };
        // A frame that failed before submitting still owes the host's work.
        self.graph.submit_host_work(&self.queue);
        self.stats.submitted();
        self.last_submission = executed?;
        drop(resource_registry);
        self.graph_time_ms = _graph_start.elapsed().as_secs_f64() as f32 * 1000.0;

        self.frame_count = self.frame_count.wrapping_add(1);
        Ok(())
    }

    /// OpenXR frame: poll session events, wait/begin the compositor frame,
    /// locate the per-eye views, then render each eye in order through the
    /// standard renderer into its corresponding swapchain layer. This keeps
    /// the existing non-XR pass behavior and eye submission order intact.
    ///
    /// # Prerequisites
    /// - A session/swapchain installed via [`Renderer::set_xr_session`] and a
    ///   renderer configured with `config.enable_xr == true`. The OpenXR
    ///   swapchain is layered, while the graph runs one eye at a time using the
    ///   same single-layer attachments as the desktop path.
    /// - The headset's stage origin is mapped 1:1 onto the engine world origin
    ///   (`world_from_stage` is identity). Scene content should be authored
    ///   around the world origin at head height.
    ///
    /// When the session is idle/not visible or the compositor says not to
    /// render, this returns `Ok(())` without doing any GPU work.
    ///
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn render_xr(&mut self, mirror: Option<&wgpu::TextureView>) -> HelioResult<()> {
        self.render_xr_inner(mirror, None).map(|_| ())
    }

    /// Shared XR frame implementation. For a window surface, acquire its
    /// image only after OpenXR has paced the frame; holding a swapchain image
    /// across `xrWaitFrame` can make the desktop mirror miss its present
    /// deadline even while headset rendering remains healthy.
    #[cfg(not(target_arch = "wasm32"))]
    fn render_xr_inner(
        &mut self,
        mirror_target: Option<&wgpu::TextureView>,
        mirror_surface: Option<&wgpu::Surface<'_>>,
    ) -> HelioResult<Option<wgpu::SurfaceTexture>> {
        if self.graph.requires_ray_tracing() {
            return Err(helio_core::Error::InvalidPassConfig(
                "stereo rendering of a graph that traces rays is not implemented".into(),
            ));
        }
        if self.owns_device {
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
        // The last frame's stats out, this frame's counters cleared, ahead of
        // the eyes' graphs.
        {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Helio Frame Stats"),
                });
            self.stats.cycle(&mut encoder);
            self.queue.submit(std::iter::once(encoder.finish()));
            self.stats.submitted();
        }
        self.advance_pipeline();

        let now = Instant::now();
        let dt = now
            .duration_since(self.last_render_time)
            .as_secs_f32()
            .min(0.1);
        self.last_render_time = now;
        self.delta_time = dt;
        self.frame_times[self.frame_times_cursor] = dt;
        self.frame_times_cursor = (self.frame_times_cursor + 1) % self.frame_times.len();
        self.graph.set_delta_time(dt);
        self.advance_frame_clock(dt);

        // ── 1. Pump session events, drive the state machine, and run the frame
        // ──    lifecycle. Per the OpenXR frame-submission rules, EVERY
        // ──    xrWaitFrame must be paired with xrBeginFrame, and every frame
        // ──    (render or not) must be ended with xrEndFrame. Skipping
        // ──    xrBeginFrame causes the next xrWaitFrame to block forever.
        let (display_time, should_render) = {
            let session = self.xr.as_mut().ok_or_else(|| {
                invalid_xr("render_xr() called with no XR session (call Renderer::set_xr_session)")
            })?;
            let mut exit = false;
            while let Some(event) = session.poll_events().map_err(xr_error)? {
                match event {
                    helio_xr::SessionEvent::Exit | helio_xr::SessionEvent::LossPending => {
                        log::warn!("[XR] session requested exit / loss pending");
                        exit = true;
                    }
                    helio_xr::SessionEvent::Ready | helio_xr::SessionEvent::Focused => {
                        log::debug!("[XR] session state change: {event:?}");
                    }
                    helio_xr::SessionEvent::Idle => {}
                }
            }
            if exit {
                return Ok(None);
            }
            if !session.session_begun {
                // xrBeginSession not yet accepted; keep polling events.
                self.xr_idle_skips = self.xr_idle_skips.wrapping_add(1);
                if self.xr_idle_skips % 60 == 0 {
                    log::info!(
                        "[XR] session not begun yet (state = {:?})",
                        session.session_state
                    );
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
                return Ok(None);
            }
            let frame_state = session.wait_frame().map_err(xr_error)?;
            session.begin_frame().map_err(xr_error)?;
            (
                frame_state.predicted_display_time,
                frame_state.should_render,
            )
        };

        // ── 2. Not rendering this frame (runtime in SYNCHRONIZED or similar):
        // ──    still END the frame with an empty layer list so the compositor
        // ──    advances and the session can transition to VISIBLE/FOCUSED.
        if !should_render {
            {
                let session = self.xr.as_mut().ok_or_else(|| {
                    invalid_xr(
                        "render_xr() called with no XR session (call Renderer::set_xr_session)",
                    )
                })?;
                let swapchain = self.xr_swapchain.as_ref().ok_or_else(|| {
                    invalid_xr(
                        "render_xr() called with no XR swapchain (call Renderer::set_xr_session)",
                    )
                })?;
                session
                    .end_frame(display_time, swapchain, &[])
                    .map_err(xr_error)?;
            }
            self.xr_idle_skips = self.xr_idle_skips.wrapping_add(1);
            if self.xr_idle_skips % 60 == 0 {
                log::info!(
                    "[XR] submitted empty frame (should_render = false, state = {:?})",
                    self.xr.as_ref().map(|s| s.session_state)
                );
            }
            return Ok(None);
        }
        self.xr_idle_skips = 0;

        // ── 3. Locate the per-eye views. `world_from_stage` is identity: the
        // ──    headset's stage origin maps 1:1 onto the engine world origin.
        let stage_transform = self.xr_stage_transform;
        let located = {
            let session = self.xr.as_ref().ok_or_else(|| {
                invalid_xr("render_xr() called with no XR session (call Renderer::set_xr_session)")
            })?;
            session
                .locate_views(display_time, &stage_transform)
                .map_err(xr_error)?
        };
        let near_far = self
            .xr_camera
            .as_ref()
            .map(|c| (c.near, c.far))
            .unwrap_or((0.05, 200.0));

        // ── 4. Acquire one swapchain image; both eyes write to different array
        // ──    layers of it. Then render each eye separately (dual-pass stereo)
        // ──    through the exact same forward pipeline as desktop mode — no
        // ──    multiview, so every existing pass/sampler works unchanged.
        let image_index = {
            let swapchain = self.xr_swapchain.as_mut().ok_or_else(|| {
                invalid_xr(
                    "render_xr() called with no XR swapchain (call Renderer::set_xr_session)",
                )
            })?;
            swapchain.acquire_image().map_err(xr_error)?
        };

        for (eye, pose) in located.view_poses.iter().enumerate() {
            // This eye's camera. The stage (`xr_stage_transform`) is placed
            // relative to the frame's world origin, which the host chose with
            // `origin_for` before placing it: the poses are in the frame's
            // space, and the eye's world position is the origin plus its own.
            let mut eye_camera = Camera::from_matrices(
                pose.view_matrix(),
                pose.projection(near_far.0),
                pose.eye_position,
                near_far.0,
                near_far.1,
            );
            eye_camera.eye += self.world_origin;
            // Each eye its own view (`upload_stereo_camera` keeps each eye's
            // history).
            eye_camera.view_id = eye as u32 + 1;
            let origin = self.world_origin;
            let mut eye_uniform = helio_core::GpuCameraUniforms::new(
                eye_camera.view_in(origin),
                eye_camera.proj,
                eye_camera.position_in(origin),
                near_far.0,
                near_far.1,
                0,
                [0.0, 0.0],
                eye_camera.view_proj_in(origin),
            )
            .with_view_id(eye_camera.view_id)
            .with_coordinate_space(eye_camera.coordinate_space);
            eye_uniform.view_info[0] = self.texture_lod_bias_bits();

            // `cameras[0]` (the slot every shader samples) is this eye's camera.
            // Writing both slots to the same value keeps the storage buffer
            // valid even though only index 0 is read in this mode.
            self.upload_stereo_camera(&eye_uniform, &eye_uniform);

            // Both of these are per-eye. They used to be computed only for eye 0, which
            // left the right eye drawing with the left eye's camera:
            //
            // - the uploaded camera, so a left-only value culls the right eye
            //   against the wrong frustum.
            // - `debug_camera_buffer` is what `DebugDrawPass` projects with. It is a
            //   *separate* uniform from the scene camera, so updating the stereo cameras
            //   above does not update it, and every debug line in the right eye was
            //   projected through the left eye's view-projection. Because the error is a
            //   fixed inter-eye offset applied to a moving camera, it presents as debug
            //   geometry sliding and shearing against the world as you move — while the
            //   left eye looks perfect.
            let col = eye_uniform.view_proj;
            let debug_camera_uniform = DebugCameraUniform {
                view_proj: [
                    [col[0], col[1], col[2], col[3]],
                    [col[4], col[5], col[6], col[7]],
                    [col[8], col[9], col[10], col[11]],
                    [col[12], col[13], col[14], col[15]],
                ],
            };
            self.queue.write_buffer(
                &self.debug_camera_buffer,
                0,
                bytemuck::bytes_of(&debug_camera_uniform),
            );

            let layer_view = {
                let swapchain = self.xr_swapchain.as_ref().ok_or_else(|| {
                    invalid_xr(
                        "render_xr() called with no XR swapchain (call Renderer::set_xr_session)",
                    )
                })?;
                swapchain
                    .layer_view(image_index, eye as u32)
                    .map_err(xr_error)?
                    .clone()
            };
            self.submit_frame(&layer_view, false)?;
        }

        // ── 5. Optional PC mirror: render both eyes before acquiring the
        // ──    short-lived window image, then composite before releasing the
        // ──    headset swapchain image back to OpenXR.
        let mirror_output =
            mirror_surface.and_then(|surface| match surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(texture)
                | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => Some(texture),
                _ => {
                    log::debug!(
                        "XR mirror surface did not provide a frame; presenting headset only"
                    );
                    None
                }
            });
        if let Some(output) = &mirror_output {
            let size = output.texture.size();
            self.xr_mirror_size = [size.width, size.height];
        }
        let mirror_surface_view = mirror_output.as_ref().map(|texture| {
            texture
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let mirror = mirror_target.or(mirror_surface_view.as_ref());
        if let Some(mirror_view) = mirror {
            self.blit_xr_to_mirror(image_index, mirror_view)?;
        }

        // ── 6. Present the rendered image and end the OpenXR frame.
        // ──    `located.views` are the raw stage-space views `end_frame` needs
        // ──    to anchor the projection layer.
        {
            let swapchain = self.xr_swapchain.as_mut().ok_or_else(|| {
                invalid_xr(
                    "render_xr() called with no XR swapchain (call Renderer::set_xr_session)",
                )
            })?;
            swapchain.present().map_err(xr_error)?;
        }
        {
            let session = self.xr.as_mut().ok_or_else(|| {
                invalid_xr("render_xr() called with no XR session (call Renderer::set_xr_session)")
            })?;
            let swapchain = self.xr_swapchain.as_ref().ok_or_else(|| {
                invalid_xr(
                    "render_xr() called with no XR swapchain (call Renderer::set_xr_session)",
                )
            })?;
            session
                .end_frame(display_time, swapchain, &located.views)
                .map_err(xr_error)?;
        }
        Ok(mirror_output)
    }

    /// Render one headset frame and, when a mirror surface is supplied,
    /// automatically blit the two eye images side-by-side and present the PC
    /// window. A temporarily unavailable mirror image never prevents the XR
    /// frame from being submitted to the headset.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn render_xr_to_surface(
        &mut self,
        mirror_surface: Option<&wgpu::Surface<'_>>,
    ) -> HelioResult<()> {
        let output = self.render_xr_inner(None, mirror_surface)?;
        if let Some(output) = output {
            self.queue.present(output);
        }
        Ok(())
    }

    /// Blit the last acquired XR swapchain image (a 2-layer array: eye 0 left,
    /// eye 1 right) into `mirror`, both eyes side by side, each in half the
    /// width. Used to mirror the headset view into the desktop window.
    #[cfg(not(target_arch = "wasm32"))]
    fn blit_xr_to_mirror(
        &mut self,
        image_index: u32,
        mirror_target: &wgpu::TextureView,
    ) -> HelioResult<()> {
        if self.xr_mirror.is_none() {
            let mirror = {
                let swapchain = self.xr_swapchain.as_ref().ok_or_else(|| {
                    invalid_xr(
                        "render_xr() called with no XR swapchain (call Renderer::set_xr_session)",
                    )
                })?;
                super::stereo_mirror::StereoMirror::new(
                    &self.device,
                    self.xr_mirror_format.unwrap_or(self.surface_format),
                    &swapchain.views,
                )
            };
            self.xr_mirror = Some(mirror);
        }

        let swapchain = self.xr_swapchain.as_ref().ok_or_else(|| {
            invalid_xr("render_xr() called with no XR swapchain (call Renderer::set_xr_session)")
        })?;
        let (frame_count, elapsed) = self
            .frame_times
            .iter()
            .copied()
            .filter(|delta| delta.is_finite() && *delta > 0.0)
            .fold((0_u32, 0.0_f32), |(count, total), delta| {
                (count + 1, total + delta)
            });
        let fps = (frame_count > 0).then(|| frame_count as f32 / elapsed.max(f32::EPSILON));
        let stats = super::stereo_mirror::XrMirrorStats {
            fps,
            display_hz: self.xr_display_refresh_rate_hz(),
            gpu_ms: self.gpu_frame_ms(),
        };
        self.xr_mirror.as_mut().unwrap().draw(
            &self.device,
            &self.queue,
            image_index,
            mirror_target,
            self.xr_mirror_size,
            [swapchain.width, swapchain.height],
            stats,
        );
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn xr_error(e: helio_xr::XrError) -> helio_core::Error {
    helio_core::Error::InvalidPassConfig(format!("OpenXR: {e}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn invalid_xr(msg: &str) -> helio_core::Error {
    helio_core::Error::InvalidPassConfig(msg.to_string())
}
