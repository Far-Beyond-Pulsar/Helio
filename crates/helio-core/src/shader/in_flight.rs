//! The compiles running now, so that builds under way together compile a
//! pipeline they share once.
//!
//! Two views of one pipeline (two level tabs, a split viewport, a preview) are
//! two builds that name the same pipelines. The device's driver cache answers
//! the second one at once, but only when the first has ended: started side by
//! side, both compile it whole. So a build [`claim`]s each queued pipeline
//! before it compiles it, takes another while a claim is held elsewhere, and
//! finds that one in the driver cache afterwards.
//!
//! Two pipelines are the same here when the texts of their shaders, their entry
//! points, constants and state are ([`Key`]). Layouts cannot be compared, and
//! need not be: a mistaken match only waits, each build still makes its own
//! pipeline.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::hash::{Hash, Hasher};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// The process's compiles in flight ([`crate::runtime::Shared`]).
#[derive(Default)]
pub(crate) struct InFlight {
    running: Mutex<Running>,
    ended: Condvar,
    /// The hash of each module's text, by the module's own.
    texts: Mutex<HashMap<u64, u64>>,
}

#[derive(Default)]
struct Running {
    keys: HashSet<u64>,
    /// How many claims have ended.
    ended: u64,
}

/// The modules whose text is remembered. Past it all are forgotten, and a
/// pipeline of a forgotten one is compiled without a claim.
const MAX_TEXTS: usize = 1 << 16;

/// The longest a waiter sleeps before it looks again by itself.
const LOOK_AGAIN: Duration = Duration::from_millis(50);

fn in_flight() -> &'static InFlight {
    &crate::runtime::shared().in_flight
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn hash_of(value: &(impl Hash + ?Sized)) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Remembers what `module` was made of.
pub(super) fn note_module(module: &wgpu::ShaderModule, text: &str) {
    let mut texts = lock(&in_flight().texts);
    if texts.len() >= MAX_TEXTS {
        texts.clear();
    }
    texts.insert(hash_of(module), hash_of(text));
}

/// What a pipeline is compiled from, put together stage by stage.
pub(super) struct Key(Option<String>);

impl Key {
    /// Of a pipeline of `device` with this fixed state. Without a driver cache
    /// a second compile gains nothing by waiting, so there is no key.
    pub(super) fn new(device: &wgpu::Device, state: std::fmt::Arguments<'_>) -> Self {
        Self(
            device
                .features()
                .contains(wgpu::Features::PIPELINE_CACHE)
                .then(|| format!("{:x} {state} ", hash_of(device))),
        )
    }

    pub(super) fn stage(
        mut self,
        module: &wgpu::ShaderModule,
        entry_point: Option<&str>,
        options: &wgpu::PipelineCompilationOptions<'_>,
    ) -> Self {
        let text = lock(&in_flight().texts).get(&hash_of(module)).copied();
        self.0 = self.0.zip(text).map(|(mut key, text)| {
            let _ = write!(
                key,
                "{text:x} {entry_point:?} {:?} {} ",
                options.constants, options.zero_initialize_workgroup_memory
            );
            key
        });
        self
    }

    pub(super) fn finish(self) -> Option<u64> {
        self.0.map(|key| hash_of(&key))
    }
}

/// A pipeline this thread compiles; dropped when it is done, whatever came of it.
pub(super) struct Claim(u64);

/// Takes `key` for the caller to compile. `None` while another compiles it.
pub(super) fn claim(key: u64) -> Option<Claim> {
    let free = lock(&in_flight().running).keys.insert(key);
    // A `Claim` lets go of its key when dropped: none is made for a key held elsewhere.
    free.then(|| Claim(key))
}

/// Whether `key` is being compiled.
pub(super) fn is_claimed(key: u64) -> bool {
    lock(&in_flight().running).keys.contains(&key)
}

impl Drop for Claim {
    fn drop(&mut self) {
        let shared = in_flight();
        let mut running = lock(&shared.running);
        running.keys.remove(&self.0);
        running.ended += 1;
        drop(running);
        shared.ended.notify_all();
    }
}

/// How many claims have ended, for [`wait_past`].
pub(super) fn ended() -> u64 {
    lock(&in_flight().running).ended
}

/// Waits until a claim has ended since [`ended`] answered `seen`.
pub(super) fn wait_past(seen: u64) {
    let shared = in_flight();
    let mut running = lock(&shared.running);
    while running.ended == seen {
        running = shared
            .ended
            .wait_timeout(running, LOOK_AGAIN)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}
