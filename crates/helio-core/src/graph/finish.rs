//! Finishing command encoders on threads of their own.
//!
//! `CommandEncoder::finish` is where wgpu validates and encodes a recorded
//! stream, and it costs several times what recording it did
//! (Pulsar-Native#813). Whoever records for a frame (the graph's segments, the
//! scene derivations, a host's uploads and acceleration structures) hands its
//! encoder to the frame's one [`EncoderFinisher`] as soon as it is recorded and
//! goes on; the graph waits for the buffers where it submits them. Work that
//! nothing of the frame reads the result of can be recorded there as well
//! ([`EncoderFinisher::record`]). The other end of a command buffer's life runs
//! here too ([`EncoderFinisher::retire`]).

#[cfg(not(target_arch = "wasm32"))]
use super::work_queue::WorkQueue;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{mpsc, Arc};

/// A command buffer that is finished, or is being finished on a thread of an
/// [`EncoderFinisher`].
pub struct FinishedCommands(State);

enum State {
    Ready(wgpu::CommandBuffer),
    #[cfg(not(target_arch = "wasm32"))]
    Finishing {
        reply: mpsc::Receiver<std::thread::Result<wgpu::CommandBuffer>>,
        jobs: Arc<WorkQueue<Job>>,
    },
}

impl From<wgpu::CommandBuffer> for FinishedCommands {
    fn from(buffer: wgpu::CommandBuffer) -> Self {
        Self(State::Ready(buffer))
    }
}

impl FinishedCommands {
    /// The buffer, waited for if it is still being finished. Encoders that
    /// still wait for a thread are finished here meanwhile.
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
            State::Finishing { reply, jobs } => {
                let finished = loop {
                    match reply.try_recv() {
                        Err(mpsc::TryRecvError::Empty) => {}
                        finished => break finished.ok(),
                    }
                    match jobs.try_take(|job| matches!(job, Job::Finish { .. })) {
                        Some(job) => job.run(),
                        None => break reply.recv().ok(),
                    }
                };
                match finished {
                    Some(Ok(buffer)) => buffer,
                    Some(Err(payload)) => std::panic::resume_unwind(payload),
                    None => panic!("helio encoder-finish thread exited mid-frame"),
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum Job {
    Finish {
        encoder: wgpu::CommandEncoder,
        /// Whose work a rejection while finishing is ([`finish_owned`]).
        ///
        /// [`finish_owned`]: EncoderFinisher::finish_owned
        owner: Option<&'static str>,
        reply: Reply,
    },
    /// See [`EncoderFinisher::record`]. It may take long, so a thread that
    /// waits for another buffer leaves it to the finish threads.
    Record {
        record: Box<dyn FnOnce() -> wgpu::CommandEncoder + Send>,
        reply: Reply,
    },
    /// See [`EncoderFinisher::retire`].
    Retire(wgpu::Device),
}

/// A buffer's own channel: a frame that ends early (a pass error) drops its
/// receivers, so its late results reach nobody.
#[cfg(not(target_arch = "wasm32"))]
type Reply = mpsc::Sender<std::thread::Result<wgpu::CommandBuffer>>;

#[cfg(not(target_arch = "wasm32"))]
impl Job {
    fn run(self) {
        match self {
            Self::Finish {
                encoder,
                owner,
                reply,
            } => finish(move || encoder, owner, &reply),
            Self::Record { record, reply } => finish(record, None, &reply),
            Self::Retire(device) => {
                profiling::profile_scope!("RenderGraph: retire finished frames");
                let _ = device.poll(wgpu::PollType::Poll);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn finish(
    record: impl FnOnce() -> wgpu::CommandEncoder,
    owner: Option<&'static str>,
    reply: &Reply,
) {
    let finished = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let encoder = record();
        // The error handler runs inside `finish`, while the scope lives.
        let _owner = owner.map(crate::vram::root_scope);
        profiling::profile_scope!("RenderGraph: encoder.finish (segment)");
        encoder.finish()
    }));
    let _ = reply.send(finished);
}

/// Resident threads that finish command encoders while the render thread keeps
/// recording. Persistent rather than per-frame spawns, so a flamegraph shows a
/// fixed set of thread ids. On the web it finishes at once, on the caller.
pub struct EncoderFinisher {
    #[cfg(not(target_arch = "wasm32"))]
    jobs: Arc<WorkQueue<Job>>,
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
        let jobs = Arc::new(WorkQueue::<Job>::new());
        let threads = (0..count)
            .map(|i| {
                let jobs = Arc::clone(&jobs);
                helio_tasks::spawn_service(
                    helio_tasks::ServiceSpec::new(
                        format!("Helio encoder finish {i}"),
                        format!("helio-encoder-finish-{i}"),
                    )
                    .owner("helio")
                    .role(helio_tasks::Role::Compute)
                    .pool("helio-encoder-finish"),
                    move |ctx| {
                        while let Some(job) = ctx.wait(|| jobs.take()) {
                            job.run();
                        }
                    },
                )
                .expect("failed to spawn helio encoder-finish thread")
            })
            .collect();
        Self {
            jobs,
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
    #[cfg(not(target_arch = "wasm32"))]
    pub fn finish(&self, encoder: wgpu::CommandEncoder) -> FinishedCommands {
        self.push(|reply| Job::Finish {
            encoder,
            owner: None,
            reply,
        })
    }

    /// [`Self::finish`], with `owner` as the thread's owner
    /// ([`crate::vram::current`]) meanwhile. A binding, draw or dispatch that
    /// wgpu rejects is reported by `finish`, not where it was recorded, so the
    /// error handler learns from this whose it was.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn finish_owned(
        &self,
        encoder: wgpu::CommandEncoder,
        owner: &'static str,
    ) -> FinishedCommands {
        self.push(|reply| Job::Finish {
            encoder,
            owner: Some(owner),
            reply,
        })
    }

    /// Records an encoder with `record` on the next free thread, and finishes
    /// it there.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn record(
        &self,
        record: impl FnOnce() -> wgpu::CommandEncoder + Send + 'static,
    ) -> FinishedCommands {
        let record = Box::new(record);
        self.push(|reply| Job::Record { record, reply })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn push(&self, job: impl FnOnce(Reply) -> Job) -> FinishedCommands {
        let (reply, finished) = mpsc::channel();
        self.jobs.push(job(reply));
        FinishedCommands(State::Finishing {
            reply: finished,
            jobs: Arc::clone(&self.jobs),
        })
    }

    /// Frees what the GPU is done with on `device`, on the next free thread:
    /// the command buffers of the frames it finished are reset and let go of
    /// all they used, and the callbacks waiting on them run. wgpu does that
    /// for whoever calls it next, which was the render thread inside its
    /// `Queue::submit`, a quarter of its time. Asked at the start of a frame,
    /// it is over by that frame's submit.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn retire(&self, device: &wgpu::Device) {
        self.jobs.push(Job::Retire(device.clone()));
    }

    #[cfg(target_arch = "wasm32")]
    pub fn finish(&self, encoder: wgpu::CommandEncoder) -> FinishedCommands {
        encoder.finish().into()
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn finish_owned(
        &self,
        encoder: wgpu::CommandEncoder,
        owner: &'static str,
    ) -> FinishedCommands {
        let _owner = crate::vram::root_scope(owner);
        encoder.finish().into()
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
        self.jobs.close();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
