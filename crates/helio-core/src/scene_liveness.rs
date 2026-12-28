//! Whether a SceneDB row buffer holds any live row, without a per-frame CPU
//! scan.
//!
//! Hosts register component columns up front (Pulsar-Native's editor
//! registers water volumes, decals and billboards before any row exists), so
//! a buffer's presence says nothing about its contents, and passes that size
//! work to the buffer's capacity pay for it in scenes with no such content.
//! Dead rows are all-zero (`Zeroable`; SceneDB clears rows on removal), so a
//! pass reads the rows back whenever SceneDB reports new contents
//! (`content_generation`) or a reallocation (`epoch`) and records whether any
//! byte is non-zero.
//!
//! The readback is asynchronous and happens only when the rows change. Until
//! the answer for the current contents has arrived, the buffer is treated as
//! live, which is exactly a pass's behaviour without this check, so newly
//! added content is never skipped.
//!
//! The same readback says whether the rows' bytes changed at all
//! ([`SceneBufferLiveness::keyed`]): a row join rewrites its rows whenever
//! an input may have moved them (any object's transform, for rows placed by
//! their owner), so in a game `content_generation` moves every frame over
//! rows that stay the same.
//!
//! A reader that only asks about the current contents
//! ([`SceneBufferLiveness::current_only`]) gets nothing from a readback of
//! contents that are replaced before it arrives: it is treated as live either
//! way. Such a reader starts one only for contents that have held still for as
//! long as its last readback took, so rows rewritten every frame cost no copy,
//! submit or scan.

use std::hash::Hasher;
use std::sync::{Arc, Mutex};

use crate::BufferHandle;

type MapSlot = Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>>;

/// Buffers larger than this are not read back and are treated as live. The
/// copy only happens when SceneDB reports new contents, so a few MiB (e.g. a
/// 4096-row camera settings column at ~2.4 MiB) is a rare, bounded cost.
const MAX_READBACK_BYTES: u64 = 16 << 20;

/// `(epoch, content_generation)` of the buffer contents a result describes.
type ContentKey = (u64, u64);

pub struct SceneBufferLiveness {
    staging: Option<wgpu::Buffer>,
    slot: MapSlot,
    /// Contents copied into `staging` and waiting on `map_async`, with the
    /// row stride they were copied with.
    in_flight: Option<(ContentKey, u64)>,
    /// Latest harvested answer: whether those contents hold a live row.
    known: Option<(ContentKey, bool)>,
    /// Whether contents are compared ([`Self::keyed`]), the latest harvested
    /// ones hashed, and how often they were other than the ones before.
    keyed: bool,
    bytes: Option<u64>,
    revision: u64,
    /// When a readback is worth starting, for a reader that only asks about
    /// the current contents ([`Self::current_only`]).
    settle: Option<Settle>,
    /// Whether one row counts as live.
    row_is_live: fn(&[u8]) -> bool,
}

/// How long contents have held still, against how long a readback takes, in
/// calls of [`SceneBufferLiveness::update`].
#[derive(Default)]
struct Settle {
    seen: Option<ContentKey>,
    held: u32,
    /// Calls since the last readback started.
    age: u32,
    /// Calls the last harvested readback took.
    latency: u32,
}

impl Settle {
    fn observe(&mut self, key: ContentKey) {
        self.age = self.age.saturating_add(1);
        if self.seen.replace(key) == Some(key) {
            self.held = self.held.saturating_add(1);
        } else {
            self.held = 0;
        }
    }

    /// Whether contents that held this long are likely to still be current
    /// when their readback arrives.
    fn worth_reading(&self) -> bool {
        self.held >= self.latency.max(1)
    }

    fn started(&mut self) {
        self.age = 0;
    }

    fn harvested(&mut self) {
        // The harvesting call's `observe` has not run yet.
        self.latency = self.age.saturating_add(1);
    }
}

impl Default for SceneBufferLiveness {
    /// A row is live when any of its bytes is non-zero.
    fn default() -> Self {
        Self::with_row_predicate(|row| row.iter().any(|&byte| byte != 0))
    }
}

impl SceneBufferLiveness {
    /// Uses `row_is_live` instead of "any non-zero byte" to decide whether a
    /// row counts, so a pass can ask a narrower question of its rows (for
    /// example, whether any row enables a particular effect). Rows are
    /// `BufferHandle::row_bytes` long; a buffer without a row stride is
    /// passed as one slice.
    pub fn with_row_predicate(row_is_live: fn(&[u8]) -> bool) -> Self {
        Self {
            staging: None,
            slot: MapSlot::default(),
            in_flight: None,
            known: None,
            keyed: false,
            bytes: None,
            revision: 0,
            settle: None,
            row_is_live,
        }
    }

    /// For a reader that only asks about the current contents
    /// ([`Self::maybe_live`], [`Self::answer`]): contents that keep changing
    /// are not read back. Not for [`Self::last_answer`] or
    /// [`Self::revision`], which need the readbacks of replaced contents.
    pub fn current_only(mut self) -> Self {
        debug_assert!(!self.keyed);
        self.settle = Some(Settle::default());
        self
    }

    /// Also tells contents apart, for [`Self::revision`].
    pub fn keyed(mut self) -> Self {
        debug_assert!(self.settle.is_none());
        self.keyed = true;
        self
    }

    /// Harvests a finished readback and starts one for new contents. Never
    /// waits on the GPU; the host's regular device polling completes maps.
    /// Call once per frame (from `prepare`) with the buffer's current handle.
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        handle: Option<&BufferHandle>,
    ) {
        if let Some((copied, row_bytes)) = self.in_flight {
            let result = self
                .slot
                .lock()
                .expect("scene liveness slot poisoned")
                .take();
            if let Some(result) = result {
                self.in_flight = None;
                if let Some(settle) = &mut self.settle {
                    settle.harvested();
                }
                if result.is_ok() {
                    let staging = self
                        .staging
                        .as_ref()
                        .expect("in-flight readback has staging");
                    let live = {
                        let bytes = staging
                            .slice(..)
                            .get_mapped_range()
                            .expect("mapped staging");
                        if self.keyed {
                            let mut hasher = std::collections::hash_map::DefaultHasher::new();
                            hasher.write(&bytes);
                            let hash = hasher.finish();
                            if self.bytes.replace(hash).is_some_and(|was| was != hash) {
                                self.revision += 1;
                            }
                        }
                        if row_bytes == 0 {
                            (self.row_is_live)(&bytes)
                        } else {
                            bytes.chunks(row_bytes as usize).any(self.row_is_live)
                        }
                    };
                    staging.unmap();
                    self.known = Some((copied, live));
                }
            }
        }

        let Some(handle) = handle else {
            return;
        };
        let key = (handle.epoch, handle.content_generation);
        let size = handle.buffer.size();
        if let Some(settle) = &mut self.settle {
            settle.observe(key);
            if !settle.worth_reading() {
                return;
            }
        }
        if self.in_flight.is_some()
            || self.known.is_some_and(|(known, _)| known == key)
            || size > MAX_READBACK_BYTES
            || size == 0
        {
            return;
        }

        if self
            .staging
            .as_ref()
            .is_none_or(|staging| staging.size() != size)
        {
            self.staging = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("SceneDB Liveness Readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        }
        let staging = self.staging.as_ref().expect("created above");
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("SceneDB Liveness Readback"),
        });
        encoder.copy_buffer_to_buffer(&handle.buffer, 0, staging, 0, size);
        queue.submit([encoder.finish()]);
        let slot = Arc::clone(&self.slot);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                *slot.lock().expect("scene liveness slot poisoned") = Some(result);
            });
        self.in_flight = Some((key, handle.row_bytes));
        if let Some(settle) = &mut self.settle {
            settle.started();
        }
    }

    /// False only when the current contents are known to hold no live row
    /// (per the row predicate).
    pub fn maybe_live(&self, handle: &BufferHandle) -> bool {
        self.answer(handle).unwrap_or(true)
    }

    /// Whether the current contents hold a live row, once their readback has
    /// arrived; `None` until then. A buffer too large to read back counts as
    /// live, an empty one as not.
    pub fn answer(&self, handle: &BufferHandle) -> Option<bool> {
        match handle.buffer.size() {
            0 => return Some(false),
            size if size > MAX_READBACK_BYTES => return Some(true),
            _ => {}
        }
        let key = (handle.epoch, handle.content_generation);
        match self.known {
            Some((known, live)) if known == key => Some(live),
            _ => None,
        }
    }

    /// A number that moves when the rows' bytes do, a few frames after them,
    /// and not when the same rows are written again ([`Self::keyed`] only):
    /// what a cache made from the rows is keyed by, where making it again
    /// each frame an object moves would never end. A buffer too large to
    /// read back moves it with every write.
    pub fn revision(&self, handle: &BufferHandle) -> u64 {
        debug_assert!(self.keyed);
        if handle.buffer.size() > MAX_READBACK_BYTES {
            return handle.epoch ^ handle.content_generation.rotate_left(32);
        }
        self.revision
    }

    /// The latest answer for any contents, current or not; `None` before the
    /// first readback has arrived.
    pub fn last_answer(&self) -> Option<bool> {
        self.known.map(|(_, live)| live)
    }
}

#[cfg(test)]
mod settle_tests {
    use super::Settle;

    /// One `update` with the contents `generation`: whether it would read.
    fn update(settle: &mut Settle, generation: u64) -> bool {
        settle.observe((0, generation));
        settle.worth_reading()
    }

    #[test]
    fn contents_that_change_every_update_are_never_read() {
        let mut settle = Settle::default();
        assert!((0..100).all(|generation| !update(&mut settle, generation)));
    }

    #[test]
    fn still_contents_are_read_on_the_second_update() {
        let mut settle = Settle::default();
        assert!(!update(&mut settle, 1));
        assert!(update(&mut settle, 1));
    }

    #[test]
    fn a_slow_readback_asks_for_contents_that_hold_longer() {
        let mut settle = Settle::default();
        update(&mut settle, 1);
        assert!(update(&mut settle, 1));
        settle.started();
        // It arrives at the third call after the one that started it.
        update(&mut settle, 1);
        update(&mut settle, 1);
        settle.harvested();
        assert_eq!(settle.latency, 3);
        // Contents replaced every second or third update are now skipped.
        for generation in 2..20 {
            assert!(!update(&mut settle, generation));
            assert!(!update(&mut settle, generation));
            assert!(!update(&mut settle, generation));
        }
        // Held for as long as a readback takes, they are read.
        assert!(update(&mut settle, 19));
    }
}
