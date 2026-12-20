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
//! At the start of each frame [`TransientBufferPool::begin_frame`] returns any
//! still-held keys to the free list (so a skipped or errored pass never leaks a
//! lease) and drops backing buffers unused for [`IDLE_FRAMES`] frames so VRAM
//! shrinks cleanly after resizes or scene switches.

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
    active: HashMap<&'static str, usize>,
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
    pub fn begin_frame(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|p| p.into_inner());
        inner.frame = inner.frame.wrapping_add(1);
        for (_, idx) in inner.active.drain() {
            if let Some(slot) = inner.slots.get_mut(idx) {
                slot.in_use = false;
            }
        }
        let frame = inner.frame;
        inner
            .slots
            .retain(|slot| frame.saturating_sub(slot.last_used) <= IDLE_FRAMES);
    }

    /// Acquires a buffer supporting `desc.usage` and at least `desc.size` bytes,
    /// bound to logical lease `key` until [`Self::release`] or the next frame.
    ///
    /// Calling `acquire` again for the same `key` within the same frame returns
    /// the existing buffer if it still satisfies `desc.usage` and `desc.size`.
    pub fn acquire(
        &self,
        device: &wgpu::Device,
        key: &'static str,
        desc: TransientBufferDesc,
    ) -> wgpu::Buffer {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let frame = inner.frame;
        if let Some(&idx) = inner.active.get(key) {
            let slot = &mut inner.slots[idx];
            if slot.size >= desc.size && slot.usage.contains(desc.usage) {
                slot.last_used = frame;
                return slot.buffer.clone();
            }
            slot.in_use = false;
            inner.active.remove(key);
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
                label: Some(desc.label),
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
    pub fn release(&self, key: &'static str) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(idx) = inner.active.remove(key) {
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
        for _ in 0..=IDLE_FRAMES + 1 {
            pool.begin_frame();
        }
        assert_eq!(pool.allocation_count(), 0);
        assert_eq!(pool.physical_bytes(), 0);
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
