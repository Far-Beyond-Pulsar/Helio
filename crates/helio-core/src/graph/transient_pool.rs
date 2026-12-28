//! Frame-graph transient buffer aliasing pool (Frostbite FrameGraph / UE5 RDG).
//!
//! Disjoint stages in the same frame (ray streams `v1`/`v2`, exact-emission
//! scratch, `DirectInfinite` stream/meta) do not overlap in lifetime. Instead of
//! each pass owning permanent dedicated buffers, stages call
//! [`TransientBufferPool::acquire`] with a logical key and
//! [`TransientBufferPool::release`] when the last consumer of that stage has
//! recorded its commands. Subsequent stages reuse the released physical
//! `wgpu::Buffer`s directly (best-fit by size and usage flags).
//!
//! A buffer one pass writes and other passes read is a graph resource, and the
//! graph knows who reads it: [`TransientBufferPool::lease`] takes it under its
//! column, and the executor gives it back after the last scheduled pass
//! bound to the column ([`TransientBufferPool::end_pass`]). A leased buffer holds
//! whatever its last user left: its writer clears or writes every row that is
//! read.
//!
//! At the start of each frame [`TransientBufferPool::begin_frame`] returns any
//! still-held keys to the free list (so a skipped or errored pass never leaks a
//! lease) and drops backing buffers unused for [`IDLE_FRAMES`] frames so VRAM
//! shrinks cleanly after resizes or scene switches. A column keeps what it was
//! last given for as long as no pass writes it, so the graph takes the dropped
//! ones out of its columns too: the passes that would have written them may
//! have left with the content they drew.

use std::collections::HashMap;
use std::sync::Mutex;

/// Frames an unused backing buffer stays pooled before being freed.
pub const IDLE_FRAMES: u64 = 120;

/// Description of a transient GPU buffer requested for a frame stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransientBufferDesc {
    pub label: &'static str,
    pub size: u64,
    pub usage: wgpu::BufferUsages,
}

/// The usage of every [`TransientBufferPool::lease`]: one for all of them, so
/// any stage can take any other's buffer.
pub const LEASE_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

struct PooledBuffer {
    buffer: wgpu::Buffer,
    size: u64,
    usage: wgpu::BufferUsages,
    last_used: u64,
    in_use: bool,
}

#[derive(Default)]
struct Inner {
    frame: u64,
    slots: Vec<PooledBuffer>,
    active: HashMap<TransientKey, usize>,
    /// The last scheduled pass that declares each resource name.
    last_uses: HashMap<TransientKey, usize>,
    /// The names leased this frame and the pass each ends after.
    leases: Vec<(TransientKey, usize)>,
}

/// What a pooled buffer is held under: a pass's own scratch name, or the
/// column a lease was taken for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransientKey {
    Scratch(&'static str),
    Column(usize),
}

impl From<&'static str> for TransientKey {
    fn from(name: &'static str) -> Self {
        Self::Scratch(name)
    }
}

impl From<usize> for TransientKey {
    fn from(column: usize) -> Self {
        Self::Column(column)
    }
}

/// Graph-owned pool of reusable GPU buffers aliased across disjoint stages.
#[derive(Default)]
pub struct TransientBufferPool {
    inner: Mutex<Inner>,
}

impl TransientBufferPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Rounds an allocation size up slightly to reduce churn on minor resizes
    /// while avoiding wasting 2× memory on multi-hundred-MiB ray streams.
    fn bucket_size(size: u64) -> u64 {
        let min = size.max(256);
        // Align to 64 KiB below 4 MiB, or 1 MiB above 4 MiB (never rounds up >25%).
        let align = if min < 4 * 1024 * 1024 {
            64 * 1024
        } else {
            1024 * 1024
        };
        let mask = align - 1;
        (min + mask) & !mask
    }

    /// Advances the frame clock, reclaims any unreleased leases from the
    /// previous frame, and drops buffers idle longer than [`IDLE_FRAMES`].
    /// Returns the ones it dropped: their memory goes once nothing else holds
    /// them.
    #[must_use]
    pub fn begin_frame(&mut self) -> Vec<wgpu::Buffer> {
        let inner = self.inner.get_mut().unwrap_or_else(|p| p.into_inner());
        inner.frame = inner.frame.wrapping_add(1);
        inner.leases.clear();
        for (_, idx) in inner.active.drain() {
            if let Some(slot) = inner.slots.get_mut(idx) {
                slot.in_use = false;
            }
        }
        let frame = inner.frame;
        let idle: Vec<wgpu::Buffer> = inner
            .slots
            .extract_if(.., |slot| {
                frame.saturating_sub(slot.last_used) > IDLE_FRAMES
            })
            .map(|slot| slot.buffer)
            .collect();
        for buffer in &idle {
            // A bind group over it would keep its memory.
            crate::gpu_cache::release_replaced_buffer(buffer);
        }
        idle
    }

    /// The last scheduled pass that declares each resource name, from the
    /// graph's schedule.
    pub(crate) fn set_last_uses(&mut self, last_uses: HashMap<TransientKey, usize>) {
        let inner = self.inner.get_mut().unwrap_or_else(|p| p.into_inner());
        inner.last_uses = last_uses;
    }

    /// A buffer of at least `size` bytes ([`LEASE_USAGE`]) for the graph
    /// resource `name`, which the calling pass declares it writes, until the
    /// last scheduled pass that declares `name` has recorded (the frame's end
    /// where nothing declares it). See the module docs for what it holds.
    pub fn lease(
        &self,
        device: &wgpu::Device,
        name: impl Into<TransientKey>,
        label: &'static str,
        size: u64,
    ) -> wgpu::Buffer {
        let name = name.into();
        let buffer = self.acquire(
            device,
            name,
            TransientBufferDesc {
                label,
                size: size.max(16),
                usage: LEASE_USAGE,
            },
        );
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if !inner.leases.iter().any(|(leased, _)| *leased == name) {
            let last = inner.last_uses.get(&name).copied().unwrap_or(usize::MAX);
            inner.leases.push((name, last));
        }
        buffer
    }

    /// Ends the leases no pass after `pass` declares.
    pub(crate) fn end_pass(&mut self, pass: usize) {
        let inner = self.inner.get_mut().unwrap_or_else(|p| p.into_inner());
        let Inner {
            slots,
            active,
            leases,
            ..
        } = inner;
        leases.retain(|&(name, last)| {
            if last > pass {
                return true;
            }
            if let Some(slot) = active.remove(&name).and_then(|index| slots.get_mut(index)) {
                slot.in_use = false;
            }
            false
        });
    }

    /// Acquires a buffer supporting `desc.usage` and at least `desc.size` bytes,
    /// bound to logical lease `key` until [`Self::release`] or the next frame.
    ///
    /// Calling `acquire` again for the same `key` within the same frame returns
    /// the existing buffer if it still satisfies `desc.usage` and `desc.size`.
    pub fn acquire(
        &self,
        device: &wgpu::Device,
        key: impl Into<TransientKey>,
        desc: TransientBufferDesc,
    ) -> wgpu::Buffer {
        let key = key.into();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let frame = inner.frame;
        if let Some(&idx) = inner.active.get(&key) {
            let slot = &mut inner.slots[idx];
            if slot.size >= desc.size && slot.usage.contains(desc.usage) {
                slot.last_used = frame;
                return slot.buffer.clone();
            }
            slot.in_use = false;
            inner.active.remove(&key);
        }

        // Best-fit free buffer that satisfies size and usage flags (cap wasted
        // slack at 2x + 1 MiB so a 1 KiB request never eats a 600 MiB stream).
        let max_acceptable = desc.size.saturating_mul(2).saturating_add(1024 * 1024);
        let best = inner
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                !s.in_use
                    && s.size >= desc.size
                    && s.size <= max_acceptable
                    && s.usage.contains(desc.usage)
            })
            .min_by_key(|(_, s)| s.size)
            .map(|(i, _)| i);

        let idx = if let Some(idx) = best {
            let slot = &mut inner.slots[idx];
            slot.in_use = true;
            slot.last_used = frame;
            idx
        } else {
            let size = Self::bucket_size(desc.size);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{} (shared)", desc.label)),
                size,
                usage: desc.usage,
                mapped_at_creation: false,
            });
            let idx = inner.slots.len();
            inner.slots.push(PooledBuffer {
                buffer,
                size,
                usage: desc.usage,
                last_used: frame,
                in_use: true,
            });
            idx
        };

        inner.active.insert(key, idx);
        inner.slots[idx].buffer.clone()
    }

    /// Releases the buffer leased under `key`, allowing subsequent
    /// non-overlapping stages in the same frame to alias it.
    pub fn release(&self, key: impl Into<TransientKey>) {
        let key = key.into();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(idx) = inner.active.remove(&key) {
            if let Some(slot) = inner.slots.get_mut(idx) {
                slot.in_use = false;
            }
        }
    }

    /// Total physical VRAM bytes currently retained by all pooled buffers.
    pub fn physical_bytes(&self) -> u64 {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.slots.iter().map(|s| s.size).sum()
    }

    /// Number of physical backing buffers currently retained.
    pub fn allocation_count(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.slots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_stages_alias_the_same_physical_buffer() {
        let (device, _queue) = wgpu::Device::noop(&Default::default());
        let mut pool = TransientBufferPool::new();
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

        let a = pool.acquire(
            &device,
            "stage_a",
            TransientBufferDesc {
                label: "a",
                size: 8 * 1024 * 1024,
                usage,
            },
        );
        assert_eq!(pool.allocation_count(), 1);
        let bytes = pool.physical_bytes();
        pool.release("stage_a");

        let b = pool.acquire(
            &device,
            "stage_b",
            TransientBufferDesc {
                label: "b",
                size: 8 * 1024 * 1024,
                usage,
            },
        );
        assert_eq!(a, b);
        assert_eq!(pool.allocation_count(), 1);
        assert_eq!(pool.physical_bytes(), bytes);

        // Idle eviction after IDLE_FRAMES frames without use.
        let dropped: Vec<_> = (0..=IDLE_FRAMES + 1)
            .flat_map(|_| pool.begin_frame())
            .collect();
        assert_eq!(dropped, [a], "what holds it is told once");
        assert_eq!(pool.allocation_count(), 0);
        assert_eq!(pool.physical_bytes(), 0);
    }

    /// A leased buffer is another stage's from the pass after the last that
    /// declares it, not before, and one nothing declares is held to the end.
    #[test]
    fn a_lease_ends_after_the_last_pass_that_declares_it() {
        let (device, _queue) = wgpu::Device::noop(&Default::default());
        let mut pool = TransientBufferPool::new();
        pool.set_last_uses(HashMap::from([("rays".into(), 2), ("later".into(), 4)]));
        let bytes = 8 * 1024 * 1024;
        for _ in 0..3 {
            assert!(pool.begin_frame().is_empty());
            let rays = pool.lease(&device, "rays", "rays", bytes);
            pool.end_pass(0);
            pool.end_pass(1);
            let beside = pool.lease(&device, "undeclared", "undeclared", bytes);
            assert_ne!(rays, beside, "read until pass 2");
            pool.end_pass(2);
            assert_eq!(rays, pool.lease(&device, "later", "later", bytes));
            pool.end_pass(4);
            let last = pool.lease(&device, "last", "last", bytes);
            assert_eq!(rays, last, "`later` ended, the undeclared one is held");
            assert_eq!(pool.allocation_count(), 2, "every frame the same two");
        }
    }

    #[test]
    fn tiny_request_does_not_steal_huge_free_buffer() {
        let (device, _queue) = wgpu::Device::noop(&Default::default());
        let pool = TransientBufferPool::new();
        let usage = wgpu::BufferUsages::STORAGE;
        let _big = pool.acquire(
            &device,
            "big",
            TransientBufferDesc {
                label: "big",
                size: 64 * 1024 * 1024,
                usage,
            },
        );
        pool.release("big");
        let small = pool.acquire(
            &device,
            "small",
            TransientBufferDesc {
                label: "small",
                size: 1024,
                usage,
            },
        );
        assert_eq!(pool.allocation_count(), 2);
        assert!(small.size() < 1024 * 1024);
    }
}
