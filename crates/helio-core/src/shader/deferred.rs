//! Pipelines created in batches: queued as they are named, compiled side by side.
//!
//! A pass constructor names its pipelines one after another and each
//! `create_*_pipeline` ran the backend's shader compiler before the next line:
//! on Direct3D 12 that is DXC and the driver, hundreds of milliseconds for a
//! long kernel, and a render pipeline of fifty nodes held its build for the
//! sum of them. The device's pipeline cache makes a later build cheap; the first
//! one has only not compiling them in a row.
//!
//! [`create_compute_pipeline_deferred`] and [`create_render_pipeline_deferred`]
//! take the same descriptors as the immediate ones and answer a
//! [`Deferred`] at once. Inside [`batched`] (a build's scope) the descriptor is
//! queued, and the queue compiles side by side on the host's compute pool
//! ([`helio_tasks::compute`]) from then on, while the build goes on; when the
//! build ends, or at the first use of a pipeline whose compile was not started
//! yet, the caller joins it ([`helio_tasks::parallel`]). Outside a batch the
//! pipeline compiles on the spot, so a caller that is not part of a build
//! behaves as before. This is the parallel PSO precompile and Unity's
//! asynchronous shader compilation, with a deterministic end: [`batched`] returns
//! when every queued pipeline is built or has failed.
//!
//! A [`Deferred`] dereferences to the pipeline. After [`batched`] returned it
//! costs one atomic load; before, the first use compiles what is queued. A
//! pipeline the backend rejects fails the batch with the backend's reason
//! (`batched` panics with it, as a rejected immediate pipeline would, and the
//! build job reports a panic as the pipeline's failure). A build that is
//! abandoned (its token set) does not fail on the pipelines that never
//! started: they are dropped with the build, and [`batched`] returns its
//! result quietly (Pulsar-Native#2351).
//!
//! Builds under way together share what they compile ([`in_flight`](super::in_flight)):
//! a batch leaves a pipeline another one is compiling for later, when the
//! driver cache has it.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};

use super::in_flight::{self, Claim, Key};
use super::progress::BuildCounts;

/// Names a pipeline a build used before it was built: that use waited for the
/// compile, and a constructor that does so holds its build for it.
struct UsedEarly<'a> {
    label: &'a str,
    since: std::time::Instant,
}

impl Drop for UsedEarly<'_> {
    fn drop(&mut self) {
        let waited = self.since.elapsed();
        if waited >= std::time::Duration::from_millis(30) {
            log::info!(
                target: "helio::pipeline",
                "pipeline `{}` was used at build time and waited {:.0} ms for its compile",
                self.label,
                waited.as_secs_f64() * 1000.0
            );
        }
    }
}

/// A pipeline compiled in a batch, once it is built.
pub struct Deferred<T> {
    cell: Arc<Cell<T>>,
}

/// A compute pipeline made by [`create_compute_pipeline_deferred`].
pub type DeferredCompute = Deferred<wgpu::ComputePipeline>;
/// A render pipeline made by [`create_render_pipeline_deferred`].
pub type DeferredRender = Deferred<wgpu::RenderPipeline>;

impl<T> Clone for Deferred<T> {
    fn clone(&self) -> Self {
        Self {
            cell: Arc::clone(&self.cell),
        }
    }
}

type Job<T> = Box<dyn FnOnce() -> Result<T, String> + Send>;

struct Cell<T> {
    job: Mutex<Option<Job<T>>>,
    value: OnceLock<Result<T, String>>,
    done: Mutex<()>,
    wake: Condvar,
    batch: Weak<Batch>,
    /// The build's abandon flag: a pipeline not started when it is set never is.
    cancel: Option<Arc<AtomicBool>>,
    label: String,
    /// What it is compiled from, where another build may be compiling the same.
    key: Option<u64>,
}

trait Queued: Send + Sync {
    /// Runs the compile if nobody started it.
    fn run(&self);
    fn failure(&self) -> Option<String>;
    /// Whether the compile ended (built or failed).
    fn finished(&self) -> bool;
    fn key(&self) -> Option<u64>;
}

impl<T: Send + Sync> Queued for Cell<T> {
    fn run(&self) {
        let job = self.job.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(job) = job {
            let cancelled = self
                .cancel
                .as_ref()
                .is_some_and(|token| token.load(Ordering::Acquire));
            let built = if cancelled {
                Err("the build was abandoned".to_owned())
            } else {
                // A job on the compute pool: a panic is this pipeline's
                // failure, never the pool's, and nobody waits for a value
                // that will not come.
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(job))
                    .unwrap_or_else(|_| Err("its compile panicked".to_owned()))
            };
            let _ = self.value.set(built);
            let _guard = self.done.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.notify_all();
        }
    }

    fn failure(&self) -> Option<String> {
        match self.value.get() {
            Some(Err(reason)) => Some(format!("{}: {reason}", self.label)),
            _ => None,
        }
    }

    fn finished(&self) -> bool {
        self.value.get().is_some()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }
}

impl<T: Send + Sync> Cell<T> {
    fn get(&self) -> &T {
        loop {
            match self.value.get() {
                Some(Ok(pipeline)) => return pipeline,
                Some(Err(reason)) => panic!("pipeline `{}` did not build: {reason}", self.label),
                None => {}
            }
            // The first use of a pipeline nobody started compiles everything
            // queued, together; one another thread is compiling is waited for.
            let waited = std::time::Instant::now();
            let _used = UsedEarly {
                label: &self.label,
                since: waited,
            };
            if let Some(batch) = self.batch.upgrade() {
                batch.flush();
            }
            self.run();
            let mut guard = self.done.lock().unwrap_or_else(|e| e.into_inner());
            while self.value.get().is_none() {
                guard = self
                    .wake
                    .wait_timeout(guard, std::time::Duration::from_millis(50))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
        }
    }
}

impl<T: Send + Sync> Deref for Deferred<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.cell.get()
    }
}

impl<T: Send + Sync> Deferred<T> {
    /// Whether the pipeline is built (or failed): a use would not wait.
    pub fn is_ready(&self) -> bool {
        self.cell.value.get().is_some()
    }

    /// Whether the pipeline is built and did not fail.
    #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
    pub(super) fn is_built(&self) -> bool {
        matches!(self.cell.value.get(), Some(Ok(_)))
    }

    /// The pipeline's own handle, once it is built.
    #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
    pub(super) fn clone_built(&self) -> T
    where
        T: Clone,
    {
        T::clone(self)
    }

    /// A pipeline that is already built (made outside any batch).
    pub fn ready(pipeline: T) -> Self {
        let cell = Cell {
            job: Mutex::new(None),
            value: OnceLock::new(),
            done: Mutex::new(()),
            wake: Condvar::new(),
            batch: Weak::new(),
            cancel: None,
            label: String::new(),
            key: None,
        };
        let _ = cell.value.set(Ok(pipeline));
        Self {
            cell: Arc::new(cell),
        }
    }
}

/// The pipelines queued in one build, compiled on the host's compute pool
/// from the moment each is named.
struct Batch {
    queue: Mutex<VecDeque<Arc<dyn Queued>>>,
    /// Jobs of [`helio_tasks::compute`] taking from the queue.
    active: AtomicUsize,
    everything: Mutex<Vec<Arc<dyn Queued>>>,
    cancel: Option<Arc<AtomicBool>>,
}

impl Batch {
    fn queue(&self) -> MutexGuard<'_, VecDeque<Arc<dyn Queued>>> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn is_abandoned(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|token| token.load(Ordering::Acquire))
    }

    /// What `item` shares with other builds. Nothing once this one is
    /// abandoned: its pipelines end without a compile, so none is waited for.
    fn shared_key(&self, item: &dyn Queued) -> Option<u64> {
        item.key().filter(|_| !self.is_abandoned())
    }

    /// Compiles the first queued pipeline that no other build is compiling.
    /// `false` when there is none.
    fn run_next(&self) -> bool {
        let taken: Option<(Arc<dyn Queued>, Option<Claim>)> = {
            let mut queue = self.queue();
            let free = queue.iter().enumerate().find_map(|(at, item)| {
                match self.shared_key(item.as_ref()) {
                    None => Some((at, None)),
                    Some(key) => in_flight::claim(key).map(|claim| (at, Some(claim))),
                }
            });
            free.and_then(|(at, claim)| Some((queue.remove(at)?, claim)))
        };
        let Some((item, _claim)) = taken else {
            return false;
        };
        item.run();
        true
    }

    /// How many queued pipelines no other build is compiling.
    fn free(&self) -> usize {
        self.queue()
            .iter()
            .filter(|item| {
                !self
                    .shared_key(item.as_ref())
                    .is_some_and(in_flight::is_claimed)
            })
            .count()
    }

    /// Takes one of the places for a compile job, if one is free.
    fn take_place(&self) -> bool {
        let places = places_while_building();
        self.active
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                (n < places).then_some(n + 1)
            })
            .is_ok()
    }

    /// Starts one more compile job when there is a place for it. A job ends
    /// when it finds nothing to compile, so none ever waits on a compute
    /// thread for the build to name more, or for another build's compile.
    fn start_job(self: &Arc<Self>) {
        if !self.take_place() {
            return;
        }
        let batch = Arc::clone(self);
        helio_tasks::compute(move || {
            loop {
                while batch.run_next() {}
                batch.active.fetch_sub(1, Ordering::SeqCst);
                // One queued after the last look, by a caller that found every
                // place taken, is still this job's.
                if batch.free() == 0 || !batch.take_place() {
                    return;
                }
            }
        });
    }

    /// Compiles what is queued side by side, the caller one of the lanes. Only
    /// the caller waits for what another build is compiling.
    fn flush(&self) {
        loop {
            let ended = in_flight::ended();
            let lanes = lanes().min(self.free());
            let work = |_lane: usize| while self.run_next() {};
            if lanes <= 1 {
                work(0);
            } else {
                helio_tasks::parallel(lanes, &work);
            }
            if self.queue().is_empty() {
                return;
            }
            in_flight::wait_past(ended);
        }
    }
}

/// The compile lanes a batch uses when its build ends: most of the host's
/// compute threads, two kept for the frame and the rest of the editor.
fn lanes() -> usize {
    helio_tasks::parallelism().saturating_sub(2).clamp(2, 24)
}

/// The compile jobs while the build still runs: half the compute threads,
/// which leaves the other half to the build itself and to the level's load.
fn places_while_building() -> usize {
    (helio_tasks::parallelism() / 2).clamp(2, 16)
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<Batch>>> = const { RefCell::new(None) };
    static BUILD: RefCell<ThisBuild> = const { RefCell::new(ThisBuild { cancel: None, counts: None }) };
}

/// What the build on this thread was given: its abandon flag and its progress
/// counters.
struct ThisBuild {
    cancel: Option<Arc<AtomicBool>>,
    counts: Option<Arc<BuildCounts>>,
}

/// Marks this thread's build as abandoned when `token` is set: pipelines not
/// started compile no more and node builds stop at the next node
/// ([`build_cancelled`]). `None` clears it.
pub fn set_build_cancel(token: Option<Arc<AtomicBool>>) {
    BUILD.with(|cell| cell.borrow_mut().cancel = token);
}

/// Has this thread's build count its progress into `counts`. `None` clears it.
pub fn set_build_counts(counts: Option<Arc<BuildCounts>>) {
    BUILD.with(|cell| cell.borrow_mut().counts = counts);
}

/// Says `done` of the `total` graph nodes of this thread's build are built.
pub fn report_build_nodes(done: usize, total: usize) {
    if let Some(counts) = build_counts() {
        counts.set_nodes(done, total);
    }
}

fn build_counts() -> Option<Arc<BuildCounts>> {
    BUILD.with(|cell| cell.borrow().counts.clone())
}

/// Whether the build running on this thread was abandoned.
pub fn build_cancelled() -> bool {
    BUILD.with(|cell| {
        cell.borrow()
            .cancel
            .as_ref()
            .is_some_and(|token| token.load(Ordering::Acquire))
    })
}

/// Runs `build` with this thread's deferred pipelines queued, then compiles
/// them side by side before returning. Panics with the first failure's
/// reason, unless the build was abandoned: an abandoned build's pipelines
/// that never started are not failures, and it returns its result quietly.
pub fn batched<R>(build: impl FnOnce() -> R) -> R {
    let cancel = BUILD.with(|cell| cell.borrow().cancel.clone());
    let batch = Arc::new(Batch {
        queue: Mutex::new(VecDeque::new()),
        active: AtomicUsize::new(0),
        everything: Mutex::new(Vec::new()),
        cancel,
    });
    let previous = CURRENT.with(|current| current.borrow_mut().replace(Arc::clone(&batch)));
    let finished = std::panic::catch_unwind(std::panic::AssertUnwindSafe(build));
    let outermost = previous.is_none();
    CURRENT.with(|current| *current.borrow_mut() = previous);
    // The build has named its last pipeline: their total is final.
    if let (true, Some(counts)) = (outermost, build_counts()) {
        counts.close_pipelines();
    }
    // Whatever the build did, nothing may compile after it returns: every lane
    // takes what is left, and the pipelines a job still holds are waited for.
    let started = std::time::Instant::now();
    let total = batch
        .everything
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .len();
    let left = batch.queue().len();
    batch.flush();
    let everything =
        std::mem::take(&mut *batch.everything.lock().unwrap_or_else(|e| e.into_inner()));
    for item in &everything {
        while !item.finished() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    if total > 0 {
        log::info!(
            target: "helio::pipeline",
            "{total} pipeline(s) queued by the build ({left} still waiting when it ended, compiled side by side on {} lane(s) in {:.0} ms)",
            lanes().min(left.max(1)),
            started.elapsed().as_secs_f64() * 1000.0
        );
    }
    if outermost && total > 0 {
        crate::graph::PipelineFormatCache::save_all();
    }
    let result = match finished {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(panic),
    };
    if let Some(reason) = everything.iter().find_map(|item| item.failure()) {
        // An abandoned build's pipelines that never started end as failures
        // nobody reads: the build was replaced and its graph is dropped with
        // it, so the abandonment is news at debug level, not a failure. Only
        // a build that was not abandoned fails on its pipelines (Pulsar-Native#2351).
        if batch.is_abandoned() {
            log::debug!(
                target: "helio::pipeline",
                "the build was abandoned; its pipelines compiled no further (first: {reason})"
            );
        } else {
            panic!("{reason}");
        }
    }
    result
}

/// Queues `job` in this thread's batch. `key`: what it compiles, where another
/// build may be compiling the same.
fn defer<T: Send + Sync + 'static>(label: String, key: Option<u64>, job: Job<T>) -> Deferred<T> {
    // A failure names whose pipeline it is (`crate::vram`'s owner: the graph
    // node or derivation being built), which the worker that compiles it does
    // not know.
    let label = match crate::vram::current() {
        Some(owner) => format!("{label} [{owner}]"),
        None => label,
    };
    let batch = CURRENT.with(|current| current.borrow().clone());
    let Some(batch) = batch else {
        // Not in a build: compile now, as the immediate helpers do.
        return match job() {
            Ok(pipeline) => Deferred::ready(pipeline),
            Err(reason) => panic!("pipeline `{label}` did not build: {reason}"),
        };
    };
    let job: Job<T> = match build_counts() {
        Some(counts) => {
            counts.pipeline_queued();
            Box::new(move || {
                let built = job();
                counts.pipeline_done();
                built
            })
        }
        None => job,
    };
    let cell = Arc::new(Cell {
        job: Mutex::new(Some(job)),
        value: OnceLock::new(),
        done: Mutex::new(()),
        wake: Condvar::new(),
        batch: Arc::downgrade(&batch),
        cancel: batch.cancel.clone(),
        label,
        key,
    });
    batch.queue().push_back(cell.clone());
    batch
        .everything
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(cell.clone());
    batch.start_job();
    Deferred { cell }
}

/// Runs `create` inside a validation error scope of the thread it runs on, so
/// what the backend rejects in it is its failure, not a later frame's.
pub fn checked<T>(device: &wgpu::Device, create: impl FnOnce() -> T) -> Result<T, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let created = create();
    #[cfg(not(target_arch = "wasm32"))]
    let error = crate::compile::ready(scope.pop());
    #[cfg(target_arch = "wasm32")]
    let error: Option<wgpu::Error> = {
        let _ = device;
        None
    };
    match error {
        None => Ok(created),
        Some(error) => Err(error.to_string()),
    }
}

/// [`create_compute_pipeline`](super::create_compute_pipeline), queued in the
/// current [`batched`] build and compiled with the others.
pub fn create_compute_pipeline_deferred(
    device: &wgpu::Device,
    descriptor: wgpu::ComputePipelineDescriptor<'_>,
) -> DeferredCompute {
    #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
    {
        super::reuse::compute(descriptor, |descriptor| queue_compute(device, descriptor))
    }
    #[cfg(not(all(feature = "shader-hot-reload", not(target_arch = "wasm32"))))]
    {
        queue_compute(device, descriptor)
    }
}

fn queue_compute(
    device: &wgpu::Device,
    descriptor: wgpu::ComputePipelineDescriptor<'_>,
) -> DeferredCompute {
    let label = descriptor.label.unwrap_or("compute pipeline").to_owned();
    let owned = OwnedCompute::capture(&descriptor);
    let key = Key::new(device, format_args!("compute"))
        .stage(
            descriptor.module,
            descriptor.entry_point,
            &descriptor.compilation_options,
        )
        .finish();
    let device = device.clone();
    defer(
        label,
        key,
        Box::new(move || {
            let started = std::time::Instant::now();
            let pipeline = checked(&device, || {
                owned.with_descriptor(|descriptor| {
                    super::compile_compute_pipeline(&device, descriptor)
                })
            });
            note(owned.label.as_deref(), started.elapsed());
            pipeline
        }),
    )
}

/// [`create_render_pipeline`](super::create_render_pipeline), queued in the
/// current [`batched`] build and compiled with the others.
pub fn create_render_pipeline_deferred(
    device: &wgpu::Device,
    descriptor: wgpu::RenderPipelineDescriptor<'_>,
) -> DeferredRender {
    #[cfg(all(feature = "shader-hot-reload", not(target_arch = "wasm32")))]
    {
        super::reuse::render(descriptor, |descriptor| queue_render(device, descriptor))
    }
    #[cfg(not(all(feature = "shader-hot-reload", not(target_arch = "wasm32"))))]
    {
        queue_render(device, descriptor)
    }
}

fn queue_render(
    device: &wgpu::Device,
    descriptor: wgpu::RenderPipelineDescriptor<'_>,
) -> DeferredRender {
    let label = descriptor.label.unwrap_or("render pipeline").to_owned();
    let owned = OwnedRender::capture(&descriptor);
    let key = render_key(device, &descriptor);
    let device = device.clone();
    defer(
        label,
        key,
        Box::new(move || {
            let started = std::time::Instant::now();
            let pipeline = checked(&device, || {
                owned.with_descriptor(|descriptor| {
                    super::compile_render_pipeline(&device, descriptor)
                })
            });
            note(owned.label.as_deref(), started.elapsed());
            pipeline
        }),
    )
}

fn render_key(
    device: &wgpu::Device,
    descriptor: &wgpu::RenderPipelineDescriptor<'_>,
) -> Option<u64> {
    let vertex = &descriptor.vertex;
    let fragment = descriptor.fragment.as_ref();
    let mut key = Key::new(
        device,
        format_args!(
            "render {:?} {:?} {:?} {:?} {:?} {:?}",
            descriptor.primitive,
            descriptor.depth_stencil,
            descriptor.multisample,
            descriptor.multiview_mask,
            vertex.buffers,
            fragment.map(|fragment| fragment.targets),
        ),
    )
    .stage(
        vertex.module,
        vertex.entry_point,
        &vertex.compilation_options,
    );
    if let Some(fragment) = fragment {
        key = key.stage(
            fragment.module,
            fragment.entry_point,
            &fragment.compilation_options,
        );
    }
    key.finish()
}

fn note(label: Option<&str>, took: std::time::Duration) {
    if took >= std::time::Duration::from_millis(250) {
        log::info!(
            target: "helio::pipeline",
            "pipeline `{}` took {:.0} ms",
            label.unwrap_or("unlabelled"),
            took.as_secs_f64() * 1000.0
        );
    }
}

/// A compute descriptor with every borrow owned (a handle is a reference count).
struct OwnedCompute {
    label: Option<String>,
    layout: Option<wgpu::PipelineLayout>,
    module: wgpu::ShaderModule,
    entry_point: Option<String>,
    constants: Vec<(String, f64)>,
    zero_initialize_workgroup_memory: bool,
    cache: Option<wgpu::PipelineCache>,
}

impl OwnedCompute {
    fn capture(descriptor: &wgpu::ComputePipelineDescriptor<'_>) -> Self {
        Self {
            label: descriptor.label.map(str::to_owned),
            layout: descriptor.layout.cloned(),
            module: descriptor.module.clone(),
            entry_point: descriptor.entry_point.map(str::to_owned),
            constants: owned_constants(descriptor.compilation_options.constants),
            zero_initialize_workgroup_memory: descriptor
                .compilation_options
                .zero_initialize_workgroup_memory,
            cache: descriptor.cache.cloned(),
        }
    }

    fn with_descriptor<R>(
        &self,
        create: impl FnOnce(wgpu::ComputePipelineDescriptor<'_>) -> R,
    ) -> R {
        let constants: Vec<(&str, f64)> = self
            .constants
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect();
        create(wgpu::ComputePipelineDescriptor {
            label: self.label.as_deref(),
            layout: self.layout.as_ref(),
            module: &self.module,
            entry_point: self.entry_point.as_deref(),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                zero_initialize_workgroup_memory: self.zero_initialize_workgroup_memory,
            },
            cache: self.cache.as_ref(),
        })
    }
}

fn owned_constants(constants: &[(&str, f64)]) -> Vec<(String, f64)> {
    constants
        .iter()
        .map(|(name, value)| ((*name).to_owned(), *value))
        .collect()
}

struct OwnedBuffer {
    array_stride: wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode,
    attributes: Vec<wgpu::VertexAttribute>,
}

/// A render descriptor with every borrow owned.
struct OwnedRender {
    label: Option<String>,
    layout: Option<wgpu::PipelineLayout>,
    vertex_module: wgpu::ShaderModule,
    vertex_entry: Option<String>,
    vertex_constants: Vec<(String, f64)>,
    vertex_zero_init: bool,
    buffers: Vec<Option<OwnedBuffer>>,
    primitive: wgpu::PrimitiveState,
    depth_stencil: Option<wgpu::DepthStencilState>,
    multisample: wgpu::MultisampleState,
    fragment: Option<OwnedFragment>,
    multiview_mask: Option<std::num::NonZeroU32>,
    cache: Option<wgpu::PipelineCache>,
}

struct OwnedFragment {
    module: wgpu::ShaderModule,
    entry: Option<String>,
    constants: Vec<(String, f64)>,
    zero_init: bool,
    targets: Vec<Option<wgpu::ColorTargetState>>,
}

impl OwnedRender {
    fn capture(descriptor: &wgpu::RenderPipelineDescriptor<'_>) -> Self {
        let vertex = &descriptor.vertex;
        Self {
            label: descriptor.label.map(str::to_owned),
            layout: descriptor.layout.cloned(),
            vertex_module: vertex.module.clone(),
            vertex_entry: vertex.entry_point.map(str::to_owned),
            vertex_constants: owned_constants(vertex.compilation_options.constants),
            vertex_zero_init: vertex.compilation_options.zero_initialize_workgroup_memory,
            buffers: vertex
                .buffers
                .iter()
                .map(|buffer| {
                    buffer.as_ref().map(|buffer| OwnedBuffer {
                        array_stride: buffer.array_stride,
                        step_mode: buffer.step_mode,
                        attributes: buffer.attributes.to_vec(),
                    })
                })
                .collect(),
            primitive: descriptor.primitive,
            depth_stencil: descriptor.depth_stencil.clone(),
            multisample: descriptor.multisample,
            fragment: descriptor.fragment.as_ref().map(|fragment| OwnedFragment {
                module: fragment.module.clone(),
                entry: fragment.entry_point.map(str::to_owned),
                constants: owned_constants(fragment.compilation_options.constants),
                zero_init: fragment
                    .compilation_options
                    .zero_initialize_workgroup_memory,
                targets: fragment.targets.to_vec(),
            }),
            multiview_mask: descriptor.multiview_mask,
            cache: descriptor.cache.cloned(),
        }
    }

    fn with_descriptor<R>(
        &self,
        create: impl FnOnce(wgpu::RenderPipelineDescriptor<'_>) -> R,
    ) -> R {
        let buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = self
            .buffers
            .iter()
            .map(|buffer| {
                buffer.as_ref().map(|buffer| wgpu::VertexBufferLayout {
                    array_stride: buffer.array_stride,
                    step_mode: buffer.step_mode,
                    attributes: &buffer.attributes,
                })
            })
            .collect();
        let vertex_constants: Vec<(&str, f64)> = self
            .vertex_constants
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect();
        let fragment_constants: Vec<(&str, f64)> = self
            .fragment
            .as_ref()
            .map(|fragment| {
                fragment
                    .constants
                    .iter()
                    .map(|(name, value)| (name.as_str(), *value))
                    .collect()
            })
            .unwrap_or_default();
        create(wgpu::RenderPipelineDescriptor {
            label: self.label.as_deref(),
            layout: self.layout.as_ref(),
            vertex: wgpu::VertexState {
                module: &self.vertex_module,
                entry_point: self.vertex_entry.as_deref(),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &vertex_constants,
                    zero_initialize_workgroup_memory: self.vertex_zero_init,
                },
                buffers: &buffers,
            },
            primitive: self.primitive,
            depth_stencil: self.depth_stencil.clone(),
            multisample: self.multisample,
            fragment: self.fragment.as_ref().map(|fragment| wgpu::FragmentState {
                module: &fragment.module,
                entry_point: fragment.entry.as_deref(),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &fragment_constants,
                    zero_initialize_workgroup_memory: fragment.zero_init,
                },
                targets: &fragment.targets,
            }),
            multiview_mask: self.multiview_mask,
            cache: self.cache.as_ref(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device_with(required_features: wgpu::Features) -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(crate::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features,
            ..Default::default()
        }))
        .ok()
    }

    fn device() -> Option<wgpu::Device> {
        device_with(wgpu::Features::empty()).map(|(device, _)| device)
    }

    fn module(device: &wgpu::Device, source: &str) -> wgpu::ShaderModule {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("deferred test"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    }

    const KERNEL: &str = "@compute @workgroup_size(1) fn main() {}";

    fn pipeline(device: &wgpu::Device, module: &wgpu::ShaderModule) -> DeferredCompute {
        create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("deferred test"),
                layout: None,
                module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        )
    }

    /// Outside a build a pipeline compiles on the spot, as the immediate
    /// helpers do: nothing is queued and nothing waits.
    #[test]
    fn outside_a_batch_a_pipeline_is_built_at_once() {
        let Some(device) = device() else { return };
        let module = module(&device, KERNEL);
        assert!(pipeline(&device, &module).is_ready());
    }

    /// Queued compiles run while the build goes on, as many as there are
    /// places: not one queue behind a few workers, where three long kernels
    /// held every other one until the build ended.
    #[test]
    fn queued_compiles_run_side_by_side_while_the_build_goes_on() {
        let jobs = places_while_building();
        let started = Arc::new(AtomicUsize::new(0));
        let met = batched(|| {
            let made: Vec<Deferred<bool>> = (0..jobs)
                .map(|_| {
                    let started = Arc::clone(&started);
                    defer(
                        "meets the others".to_owned(),
                        None,
                        Box::new(move || {
                            started.fetch_add(1, Ordering::SeqCst);
                            let asked = std::time::Instant::now();
                            while started.load(Ordering::SeqCst) < jobs {
                                if asked.elapsed().as_secs() >= 30 {
                                    return Ok(false);
                                }
                                std::thread::sleep(std::time::Duration::from_millis(1));
                            }
                            Ok(true)
                        }),
                    )
                })
                .collect();
            // The build asks for none of them until all have met.
            while !made.iter().all(Deferred::is_ready) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            made.iter().all(|met| **met)
        });
        assert!(met, "{jobs} compiles at once");
    }

    /// Two builds under way together that name one pipeline compile it one
    /// after the other (the second finds it in the driver cache), and the second
    /// goes on with what is its own meanwhile.
    #[test]
    fn two_builds_do_not_compile_one_pipeline_side_by_side() {
        const SHARED: u64 = 0x5ead_0001;
        let (started, first_runs) = std::sync::mpsc::channel();
        let (own_done, wait_for_own) = std::sync::mpsc::channel();
        let first_ended = Arc::new(AtomicBool::new(false));
        let ended = Arc::clone(&first_ended);
        let first = std::thread::spawn(move || {
            batched(|| {
                defer(
                    "shared".to_owned(),
                    Some(SHARED),
                    Box::new(move || {
                        started.send(()).map_err(|e| e.to_string())?;
                        // The second build's own pipeline is built while this one is not.
                        let own = wait_for_own.recv_timeout(std::time::Duration::from_secs(30));
                        ended.store(true, Ordering::SeqCst);
                        own.map_err(|e| e.to_string())
                    }),
                )
            })
        });
        first_runs.recv().expect("the first build compiles");
        let second = batched(|| {
            let shared = defer(
                "shared".to_owned(),
                Some(SHARED),
                Box::new(move || Ok(first_ended.load(Ordering::SeqCst))),
            );
            let _own = defer(
                "its own".to_owned(),
                Some(SHARED + 1),
                Box::new(move || own_done.send(()).map_err(|e| e.to_string())),
            );
            shared
        });
        assert!(*second, "the second compile began after the first ended");
        first.join().expect("the first build ends");
    }

    /// A pipeline has the same key in every build that makes it, and another
    /// one as soon as its text or a constant differs.
    #[test]
    fn a_key_is_what_the_pipeline_is_compiled_from() {
        let Some((device, _)) = device_with(wgpu::Features::PIPELINE_CACHE) else {
            return;
        };
        let make = |text: &str| crate::shader::module(&device, "key test", text);
        let key = |module: &wgpu::ShaderModule, constants: &[(&str, f64)]| {
            Key::new(&device, format_args!("compute"))
                .stage(
                    module,
                    Some("main"),
                    &wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                )
                .finish()
        };
        let one = key(&make(KERNEL), &[]);
        assert!(one.is_some());
        assert_eq!(one, key(&make(KERNEL), &[]));
        assert_ne!(one, key(&make(KERNEL), &[("steps", 2.0)]));
        let other = make("@compute @workgroup_size(2) fn main() {}");
        assert_ne!(one, key(&other, &[]));
    }

    /// Every queued pipeline is built when `batched` returns.
    #[test]
    fn a_batch_queues_and_builds_every_pipeline_by_its_end() {
        let Some(device) = device() else { return };
        let module = module(&device, KERNEL);
        let (queued, outcome) = {
            let mut made = Vec::new();
            let outcome = batched(|| {
                for _ in 0..12 {
                    made.push(pipeline(&device, &module));
                }
                // Queued, not compiled: the workers may have started some,
                // but the build thread has not asked for any.
                made.len()
            });
            (made, outcome)
        };
        assert_eq!(outcome, 12);
        assert!(
            queued.iter().all(Deferred::is_ready),
            "all built at the end"
        );
    }

    /// Using a queued pipeline before the build ends compiles it (and what
    /// is queued with it) rather than failing or waiting forever.
    #[test]
    fn using_a_pipeline_early_builds_it() {
        let Some(device) = device() else { return };
        let module = module(&device, KERNEL);
        batched(|| {
            let a = pipeline(&device, &module);
            let b = pipeline(&device, &module);
            // Deref compiles on demand: its bind group layout is readable.
            let _ = a.get_bind_group_layout(0);
            assert!(a.is_ready());
            drop(b);
        });
    }

    /// A build that is abandoned ends quietly: its pipelines that never
    /// started compile no more and are not a failure the batch reports, and
    /// the build's own result passes through (Pulsar-Native#2351).
    #[test]
    fn an_abandoned_build_ends_quietly() {
        let Some(device) = device() else { return };
        let module = module(&device, KERNEL);
        let token = Arc::new(AtomicBool::new(true));
        set_build_cancel(Some(token));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            batched(|| {
                for _ in 0..4 {
                    drop(pipeline(&device, &module));
                }
                7
            })
        }));
        set_build_cancel(None);
        // No panic: the abandoned pipelines are not the batch's failure, and
        // the build's result is what it made.
        assert_eq!(
            result.expect("an abandoned build does not panic"),
            7,
            "the build's result passes through"
        );
    }

    /// A pipeline the backend rejects fails the batch with the reason.
    #[test]
    fn a_rejected_pipeline_fails_the_batch_with_the_backends_reason() {
        let Some(device) = device() else { return };
        let module = module(&device, KERNEL);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            batched(|| {
                drop(create_compute_pipeline_deferred(
                    &device,
                    wgpu::ComputePipelineDescriptor {
                        label: Some("no such entry point"),
                        layout: None,
                        module: &module,
                        entry_point: Some("does_not_exist"),
                        compilation_options: Default::default(),
                        cache: None,
                    },
                ));
            })
        }));
        let reason = result.expect_err("the batch fails");
        let reason = reason.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(reason.contains("no such entry point"), "{reason}");
    }

    /// A node's rejected pipeline names the node, whichever thread compiles it.
    #[test]
    fn a_rejected_pipeline_names_its_owner() {
        let Some(device) = device() else { return };
        let module = module(&device, KERNEL);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            batched(|| {
                let _owner = crate::vram::node("the.node");
                drop(create_compute_pipeline_deferred(
                    &device,
                    wgpu::ComputePipelineDescriptor {
                        label: Some("no such entry point"),
                        layout: None,
                        module: &module,
                        entry_point: Some("does_not_exist"),
                        compilation_options: Default::default(),
                        cache: None,
                    },
                ));
            })
        }));
        let reason = result.expect_err("the batch fails");
        let reason = reason.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(reason.contains("[Helio/the.node]"), "{reason}");
    }
}
