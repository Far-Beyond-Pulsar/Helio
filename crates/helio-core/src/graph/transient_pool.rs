//! Frame-graph transient aliasing pool for buffers and textures (Frostbite
//! FrameGraph / UE5 RDG).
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
//!
//! Textures work the same way, for what a pass sizes per view or makes only
//! when it runs: [`TransientBufferPool::acquire_texture`] with a key and
//! [`TransientBufferPool::release_texture`] once the commands that read it are
//! recorded, or [`TransientBufferPool::lease_texture`] for a column the pass
//! publishes. A free texture is taken only at its exact size and format, and
//! one nothing took for [`TEXTURE_IDLE_FRAMES`] frames is dropped. It holds
//! whatever its last user left: its writer writes every texel that is read.

use std::collections::HashMap;
use std::sync::Mutex;

/// Frames an unused backing buffer stays pooled before being freed.
pub const IDLE_FRAMES: u64 = 120;

/// Frames a free texture stays pooled. It is only taken at its exact size, so
/// one left this long is of a size or a user that is gone.
pub const TEXTURE_IDLE_FRAMES: u64 = 4;

/// A 2D texture of one mip level and layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransientTextureDesc {
    pub label: &'static str,
    pub size: [u32; 2],
    pub format: wgpu::TextureFormat,
    pub usage: wgpu::TextureUsages,
}

/// A texture and its whole view, the same view for as long as the texture
/// lives (so bind groups over it can be cached).
#[derive(Clone, Debug)]
pub struct TransientTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

impl TransientTextureDesc {
    /// A new texture of this description, for one the caller keeps itself
    /// (read next frame) in the same shape as the pooled ones.
    pub fn create(&self, device: &wgpu::Device) -> TransientTexture {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(self.label),
            size: wgpu::Extent3d {
                width: self.size[0],
                height: self.size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: self.usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        TransientTexture { texture, view }
    }
}

struct PooledTexture {
    held: TransientTexture,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    last_used: u64,
    holder: Option<TransientKey>,
}

impl PooledTexture {
    fn serves(&self, desc: &TransientTextureDesc) -> bool {
        self.size == desc.size && self.format == desc.format && self.usage.contains(desc.usage)
    }
}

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

/// One buffer lease of the last recorded frame
/// ([`TransientBufferPool::leased`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeasedBuffer {
    pub key: TransientKey,
    /// Which allocation it was given: equal numbers share memory.
    pub memory: usize,
    /// The allocation's size, which may be more than was asked for.
    pub size: u64,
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
    /// Every name that leased a buffer this frame and the buffer's slot,
    /// ended leases included: what a capture lists.
    leased: Vec<(TransientKey, usize)>,
    textures: Vec<PooledTexture>,
}

impl Inner {
    fn record_lease(&mut self, name: TransientKey) {
        if !self.leases.iter().any(|(leased, _)| *leased == name) {
            let last = self.last_uses.get(&name).copied().unwrap_or(usize::MAX);
            self.leases.push((name, last));
        }
    }

    fn free_texture(&mut self, key: TransientKey) {
        for slot in &mut self.textures {
            if slot.holder == Some(key) {
                slot.holder = None;
            }
        }
    }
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

/// Graph-owned pool of reusable GPU buffers and textures aliased across disjoint stages.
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
        inner.leased.clear();
        for (_, idx) in inner.active.drain() {
            if let Some(slot) = inner.slots.get_mut(idx) {
                slot.in_use = false;
            }
        }
        let frame = inner.frame;
        for slot in &mut inner.textures {
            slot.holder = None;
        }
        let idle_textures: Vec<wgpu::Texture> = inner
            .textures
            .extract_if(.., |slot| {
                frame.saturating_sub(slot.last_used) > TEXTURE_IDLE_FRAMES
            })
            .map(|slot| slot.held.texture)
            .collect();
        // A bind group over one would keep its memory.
        crate::gpu_cache::release_replaced(&idle_textures, &[]);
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
        inner.record_lease(name);
        if let Some(&slot) = inner.active.get(&name) {
            match inner.leased.iter_mut().find(|(leased, _)| *leased == name) {
                Some(entry) => entry.1 = slot,
                None => inner.leased.push((name, slot)),
            }
        }
        buffer
    }

    /// The buffers leased in the frame recorded last, in the order they were
    /// first leased.
    pub fn leased(&self) -> Vec<LeasedBuffer> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .leased
            .iter()
            .filter_map(|&(key, memory)| {
                inner.slots.get(memory).map(|slot| LeasedBuffer {
                    key,
                    memory,
                    size: slot.size,
                })
            })
            .collect()
    }

    /// A texture for the graph resource `name`, held as a [`Self::lease`]d
    /// buffer is.
    pub fn lease_texture(
        &self,
        device: &wgpu::Device,
        name: impl Into<TransientKey>,
        desc: TransientTextureDesc,
    ) -> TransientTexture {
        let name = name.into();
        let texture = self.acquire_texture(device, name, desc);
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.record_lease(name);
        texture
    }

    /// The texture held under `key`, or else a free one of `desc`'s size,
    /// format and usage (or a new one), held until [`Self::release_texture`]
    /// or the next frame.
    pub fn acquire_texture(
        &self,
        device: &wgpu::Device,
        key: impl Into<TransientKey>,
        desc: TransientTextureDesc,
    ) -> TransientTexture {
        let key = key.into();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let frame = inner.frame;
        // The first that fits: a frame that asks in the same order gets the
        // same textures, and its bind groups stay cached.
        let found = inner
            .textures
            .iter()
            .position(|s| s.holder == Some(key) && s.serves(&desc))
            .or_else(|| {
                inner.free_texture(key);
                inner
                    .textures
                    .iter()
                    .position(|s| s.holder.is_none() && s.serves(&desc))
            });
        let index = found.unwrap_or_else(|| {
            inner.textures.push(PooledTexture {
                held: desc.create(device),
                size: desc.size,
                format: desc.format,
                usage: desc.usage,
                last_used: frame,
                holder: None,
            });
            inner.textures.len() - 1
        });
        let slot = &mut inner.textures[index];
        slot.holder = Some(key);
        slot.last_used = frame;
        slot.held.clone()
    }

    /// Releases the texture held under `key`: what is recorded from here on
    /// may write over it.
    pub fn release_texture(&self, key: impl Into<TransientKey>) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.free_texture(key.into());
    }

    /// Textures currently retained.
    pub fn texture_count(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.textures.len()
    }

    /// Ends the leases no pass after `pass` declares.
    pub(crate) fn end_pass(&mut self, pass: usize) {
        let inner = self.inner.get_mut().unwrap_or_else(|p| p.into_inner());
        let Inner {
            slots,
            active,
            leases,
            textures,
            ..
        } = inner;
        leases.retain(|&(name, last)| {
            if last > pass {
                return true;
            }
            if let Some(slot) = active.remove(&name).and_then(|index| slots.get_mut(index)) {
                slot.in_use = false;
            }
            for slot in textures.iter_mut() {
                if slot.holder == Some(name) {
                    slot.holder = None;
                }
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

    /// Passes that take textures one after another get the same ones, ones
    /// held together never do, a leased one waits for its last reader, and one
    /// nothing takes any more is dropped.
    #[test]
    fn textures_are_shared_between_users_that_do_not_overlap() {
        let (device, _queue) = wgpu::Device::noop(&Default::default());
        let mut pool = TransientBufferPool::new();
        pool.set_last_uses(HashMap::from([(7.into(), 1)]));
        let desc = TransientTextureDesc {
            label: "scratch",
            size: [64, 32],
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING,
        };
        assert!(pool.begin_frame().is_empty());
        let out = pool.lease_texture(&device, 7, desc);
        let a = pool.acquire_texture(&device, "a", desc);
        assert_ne!(out.texture, a.texture);
        pool.release_texture("a");
        pool.end_pass(0);
        let b = pool.acquire_texture(&device, "b", desc);
        assert_eq!(a.texture, b.texture);
        assert_eq!(a.view, b.view, "bind groups over it stay");
        let c = pool.acquire_texture(&device, "c", desc);
        assert_ne!(c.texture, out.texture, "read until pass 1");
        pool.end_pass(1);
        assert_eq!(
            pool.acquire_texture(&device, "d", desc).texture,
            out.texture
        );
        let other = TransientTextureDesc {
            size: [32, 32],
            ..desc
        };
        pool.acquire_texture(&device, "e", other);
        assert_eq!(pool.texture_count(), 4);
        for _ in 0..=TEXTURE_IDLE_FRAMES {
            let _ = pool.begin_frame();
        }
        assert_eq!(pool.texture_count(), 0);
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
