//! Finishing command encoders on threads of their own.
//!
//! `CommandEncoder::finish` is where wgpu validates and encodes a recorded
//! stream, and it costs several times what recording it did
//! (Pulsar-Native#813). Whoever records for a frame (the graph's segments, the
//! scene derivations, a host's uploads and acceleration structures) hands its
//! encoder to the frame's one [`EncoderFinisher`] as soon as it is recorded and
//! goes on; the graph waits for the buffers where it submits them. Work that
//! nothing of the frame reads the result of can be recorded there as well
//! ([`EncoderFinisher::record`]).

#[cfg(not(target_arch = "wasm32"))]
use std::sync::{mpsc, Arc, Mutex};

/// A command buffer that is finished, or is being finished on a thread of an
/// [`EncoderFinisher`].
pub struct FinishedCommands(State);

enum State {
    Ready(wgpu::CommandBuffer),
    #[cfg(not(target_arch = "wasm32"))]
    Finishing(mpsc::Receiver<std::thread::Result<wgpu::CommandBuffer>>),
}

impl From<wgpu::CommandBuffer> for FinishedCommands {
    fn from(buffer: wgpu::CommandBuffer) -> Self {
        Self(State::Ready(buffer))
    }
}

impl FinishedCommands {
    /// The buffer, waited for if it is still being finished.
    ///
    /// # Panics
    ///
    /// With what finishing panicked with: a validation error panics through
    /// wgpu's default error handler, and surfaces here as it would have where
    /// the encoder was recorded.
    pub fn wait(self) -> wgpu::CommandBuffer {
        match self.0 {
            State::Ready(buffer) => buffer,
            #[cfg(not(target_arch = "wasm32"))]
            State::Finishing(reply) => match reply.recv() {
                Ok(Ok(buffer)) => buffer,
                Ok(Err(payload)) => std::panic::resume_unwind(payload),
                Err(_) => panic!("helio encoder-finish thread exited mid-frame"),
            },
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct Job {
    record: Box<dyn FnOnce() -> wgpu::CommandEncoder + Send>,
    /// The buffer's own channel: a frame that ends early (a pass error) drops
    /// its receivers, so its late results reach nobody.
    reply: mpsc::Sender<std::thread::Result<wgpu::CommandBuffer>>,
}

/// Resident threads that finish command encoders while the render thread keeps
/// recording. Persistent rather than per-frame spawns, so a flamegraph shows a
/// fixed set of thread ids. On the web it finishes at once, on the caller.
pub struct EncoderFinisher {
    #[cfg(not(target_arch = "wasm32"))]
    jobs: Option<mpsc::Sender<Job>>,
    #[cfg(not(target_arch = "wasm32"))]
    threads: Vec<helio_tasks::Service>,
    workers: usize,
}

impl EncoderFinisher {
    /// At most `workers` threads, and one at least: a core is left to the
    /// render thread, which records meanwhile.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(workers: usize) -> Self {
        let workers = workers.max(1);
        let count = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(1))
            .unwrap_or(2)
            .clamp(1, workers);
        let (jobs, queue) = mpsc::channel::<Job>();
        let queue = Arc::new(Mutex::new(queue));
        let threads = (0..count)
            .map(|i| {
                let queue = Arc::clone(&queue);
                helio_tasks::spawn_service(
                    helio_tasks::ServiceSpec::new(
                        format!("Helio encoder finish {i}"),
                        format!("helio-encoder-finish-{i}"),
                    )
                    .owner("helio")
                    .role(helio_tasks::Role::Compute)
                    .pool("helio-encoder-finish"),
                    move |ctx| loop {
                        // One worker waits on the queue and the others on its
                        // lock: both are waiting for work, so both are idle.
                        let job = ctx.wait(|| queue.lock().ok()?.recv().ok());
                        let Some(job) = job else { break };
                        let finished =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                let encoder = (job.record)();
                                profiling::profile_scope!("RenderGraph: encoder.finish (segment)");
                                encoder.finish()
                            }));
                        let _ = job.reply.send(finished);
                    },
                )
                .expect("failed to spawn helio encoder-finish thread")
            })
            .collect();
        Self {
            jobs: Some(jobs),
            threads,
            workers,
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn new(workers: usize) -> Self {
        Self { workers }
    }

    /// The count asked for in [`Self::new`].
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Finishes `encoder` on the next free thread.
    pub fn finish(&self, encoder: wgpu::CommandEncoder) -> FinishedCommands {
        self.record(move || encoder)
    }

    /// Records an encoder with `record` on the next free thread, and finishes
    /// it there.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn record(
        &self,
        record: impl FnOnce() -> wgpu::CommandEncoder + Send + 'static,
    ) -> FinishedCommands {
        let (reply, finished) = mpsc::channel();
        let record = Box::new(record);
        let job = Job { record, reply };
        let refused = match &self.jobs {
            Some(jobs) => jobs.send(job).err().map(|refused| refused.0),
            None => Some(job),
        };
        match refused {
            // Every thread is gone: the caller finishes it.
            Some(job) => (job.record)().finish().into(),
            None => FinishedCommands(State::Finishing(finished)),
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn record(
        &self,
        record: impl FnOnce() -> wgpu::CommandEncoder + 'static,
    ) -> FinishedCommands {
        record().finish().into()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for EncoderFinisher {
    fn drop(&mut self) {
        self.jobs = None;
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
