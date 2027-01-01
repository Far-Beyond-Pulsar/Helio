//! GPU objects kept across frames for passes that would otherwise make them
//! every frame.
//!
//! Every wgpu object is a driver object (a Vulkan buffer or descriptor set,
//! a D3D12 heap range) that the driver tracks until the GPU is done with it:
//! objects made and dropped each frame cost CPU in submit and poll, and grow
//! driver memory. What a pass binds is almost always the same from frame to
//! frame, so a [`GpuCache`] keeps:
//!
//! - bind groups by their layout and the resources they bind (wgpu objects
//!   compare by identity): a frame that binds the same buffers and views as
//!   the last one gets the same bind group back;
//! - texture views by texture and descriptor, so bind groups over them are
//!   the same too;
//! - small immutable buffers (no `COPY_DST`, not mappable) by contents and
//!   usage: the placeholder a pass binds when it has nothing to upload is the
//!   same buffer every frame.
//!
//! A cache belongs to what binds through it (a chunk world, a pass), on that
//! owner's device, and goes with it: nothing outlives its owner or device.
//! The owner ends its frames ([`GpuCache::end_frame`]) where its frames
//! happen, and clears the cache where it replaces what it binds (pool
//! growth). An entry unused for [`KEEP_FRAMES`] frames is dropped, a bound on
//! anything else. Entries hold what they name, so an id is never reused while
//! an entry compares against it.
//!
//! Screen-sized targets need no owner's help: what replaces them (a graph or
//! renderer resize) calls [`release_replaced`], which drops the entries over
//! them in every cache of the process at once. Neither do buffers that grow
//! (a scene pool): the host calls [`release_replaced_buffer`] with each one a
//! growth replaced, and no cache or slot keeps it, drawing or idle. So a pass
//! holds a bind group over a scene buffer in one of these, not in a field of
//! its own.
//!
//! [`BindGroupSlot`]: the one bind group of a binding site whose resources are
//! replaced over time, for groups too large to keep old ones of (a texture
//! table's: on D3D12 each takes the table's whole capacity of the
//! shader-visible descriptor heap).
//!
//! [`ReadbackPool`]: `MAP_READ` buffers handed out by size and returned when
//! dropped, for readbacks consumed in order.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Frames an unused entry is kept: longer than anything bound periodically
/// (ping-ponged targets, a level traced every 30 frames). Owners drop what
/// they replace at once ([`GpuCache::clear`] on resize or pool growth), so
/// this only bounds what an owner forgets to.
pub const KEEP_FRAMES: u64 = 120;
/// Entries past which the least recently used are dropped even between
/// frames (an owner that never ends a frame).
const MAX_ENTRIES: usize = 4096;
/// The largest buffer [`GpuCache::buffer_init`] shares by contents.
const MAX_SHARED_BYTES: usize = 4096;

struct Binding {
    buffer: wgpu::Buffer,
    offset: u64,
    size: Option<wgpu::BufferSize>,
}

enum Bound {
    Buffer(Binding),
    Buffers(Vec<Binding>),
    Sampler(wgpu::Sampler),
    Samplers(Vec<wgpu::Sampler>),
    View(wgpu::TextureView),
    Views(Vec<wgpu::TextureView>),
    Tlas(wgpu::Tlas),
    Tlases(Vec<wgpu::Tlas>),
}

/// What a bind group binds, by the resources' identity, and its layout.
pub(crate) struct GroupKey {
    layout: wgpu::BindGroupLayout,
    entries: Vec<(u32, Bound)>,
}

#[derive(PartialEq, Eq, Hash)]
struct ViewKey {
    texture: wgpu::Texture,
    format: Option<wgpu::TextureFormat>,
    dimension: Option<wgpu::TextureViewDimension>,
    usage: Option<wgpu::TextureUsages>,
    aspect: wgpu::TextureAspect,
    mips: (u32, Option<u32>),
    layers: (u32, Option<u32>),
}

#[derive(PartialEq, Eq, Hash)]
struct BufferKey {
    usage: wgpu::BufferUsages,
    contents: Vec<u8>,
}

struct Entry<V> {
    value: V,
    used: u64,
}

#[derive(Default)]
pub(crate) struct Caches {
    frame: u64,
    /// By [`group_hash`]; an entry's own key says whether it is the one asked for.
    groups: HashMap<u64, Entry<HeldGroup>>,
    views: HashMap<ViewKey, Entry<wgpu::TextureView>>,
    buffers: HashMap<BufferKey, Entry<wgpu::Buffer>>,
    created: Created,
}

/// Objects a cache created (its misses), for tests and diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Created {
    pub bind_groups: u64,
    pub views: u64,
    pub buffers: u64,
}

/// Bind groups, views and small immutable buffers kept across the frames of
/// one owner (see the module doc).
pub struct GpuCache {
    caches: Arc<Mutex<Caches>>,
}

impl Default for GpuCache {
    fn default() -> Self {
        let caches = Arc::default();
        let mut all = lock(&crate::runtime::shared().gpu_caches);
        all.retain(|cache| cache.strong_count() > 0);
        all.push(Arc::downgrade(&caches));
        Self { caches }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Textures that were replaced and will not be bound again (the targets of
/// the size before a resize): drops every cached bind group and view over one,
/// in every cache of the process, so their memory goes now and not after
/// [`KEEP_FRAMES`] frames of each owner.
///
/// A cache that bound one belongs to what was resized, so its entries over its
/// own writable targets (attachment or storage textures) of one of
/// `old_sizes`, which it replaced in the same resize, go too. `old_sizes` are
/// the sizes no longer drawn at.
///
/// Everything else stays: buffers, samplers, textures of other sizes, and the
/// caches that bound none of `replaced`. Dropping an entry only drops this
/// reference; wgpu keeps what recorded or submitted work uses alive until the
/// GPU is done with it.
pub fn release_replaced(replaced: &[wgpu::Texture], old_sizes: &[[u32; 2]]) {
    if replaced.is_empty() {
        return;
    }
    let replaced: HashSet<&wgpu::Texture> = replaced.iter().collect();
    let caches: Vec<_> = lock(&crate::runtime::shared().gpu_caches)
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .collect();
    for cache in caches {
        lock(&cache).release(&replaced, old_sizes);
    }
}

/// `buffer` was replaced by a larger or smaller one and will not be bound
/// again: drops every bind group over it, in every [`GpuCache`] and
/// [`BindGroupSlot`] of the process. An owner that draws nothing for a while
/// would keep it otherwise, a whole scene pool for each such pass and growth.
///
/// A thread that looked the buffer up just before it was replaced can still
/// bind it after this; the buffer is noted, and that thread's frame end
/// ([`release_late_binds`]) drops the group.
///
/// Work recorded with it is not touched: wgpu keeps the buffer until the GPU is
/// done.
pub fn release_replaced_buffer(buffer: &wgpu::Buffer) {
    let shared = crate::runtime::shared();
    // Noted before the sweep: a bind the sweep misses is made after this, so
    // its frame ends after this too and reads the note.
    shared.replaced.note(identity(buffer));
    drop_groups_over(shared, |held| held == buffer);
}

/// Drops the bind groups made over a replaced buffer since `seen`, and moves
/// `seen` up to now. Each render graph calls it as its frame ends, with its own
/// `seen`: whatever the frame looked up before a growth and bound after it is
/// let go of here, so an idle owner keeps no old buffer.
pub(crate) fn release_late_binds(seen: &mut u64) {
    let shared = crate::runtime::shared();
    let Some(replaced) = shared.replaced.since(seen) else {
        return;
    };
    drop_groups_over(shared, |held| replaced.contains(&identity(held)));
}

/// Drops the bind groups over a buffer `gone` names, in every cache and slot.
fn drop_groups_over(shared: &crate::runtime::Shared, gone: impl Fn(&wgpu::Buffer) -> bool) {
    let caches: Vec<_> = lock(&shared.gpu_caches)
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .collect();
    for cache in caches {
        lock(&cache).groups.retain(|_, e| !e.value.0.binds(&gone));
    }
    let slots: Vec<_> = lock(&shared.bind_group_slots)
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .collect();
    for slot in slots {
        let mut held = lock(&slot);
        if held.as_ref().is_some_and(|(key, _)| key.binds(&gone)) {
            *held = None;
        }
    }
}

/// A buffer's identity without a reference to it, so noting a replaced one
/// does not keep it. A later buffer can only have the same one after this one
/// is freed, and then all it costs is a bind group made again.
fn identity(buffer: &wgpu::Buffer) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    buffer.hash(&mut hasher);
    hasher.finish()
}

/// Replacements noted; older ones than this are forgotten. Far more than a
/// level load makes between two frames.
const REPLACED_KEPT: usize = 1024;

/// The identities of the buffers replaced lately, for the frames that were
/// being drawn when they were.
#[derive(Default)]
pub(crate) struct ReplacedLog {
    /// Replacements noted since the process started, for a frame end with
    /// nothing new to do without a lock.
    count: AtomicU64,
    /// The latest of them, oldest first.
    latest: Mutex<VecDeque<u64>>,
}

impl ReplacedLog {
    fn note(&self, identity: u64) {
        let mut latest = lock(&self.latest);
        if latest.len() == REPLACED_KEPT {
            latest.pop_front();
        }
        latest.push_back(identity);
        self.count.fetch_add(1, Ordering::Release);
    }

    /// Those noted since `seen`, which moves up to now; `None` when there are
    /// none.
    fn since(&self, seen: &mut u64) -> Option<HashSet<u64>> {
        if self.count.load(Ordering::Acquire) == *seen {
            return None;
        }
        let latest = lock(&self.latest);
        let count = self.count.load(Ordering::Acquire);
        let new = (count - *seen).min(latest.len() as u64) as usize;
        *seen = count;
        Some(latest.iter().rev().take(new).copied().collect())
    }
}

impl Bound {
    /// Whether this is `resource`, compared without a copy of it.
    fn is(&self, resource: &wgpu::BindingResource<'_>) -> bool {
        let same = |held: &Binding, b: &wgpu::BufferBinding<'_>| {
            held.buffer == *b.buffer && held.offset == b.offset && held.size == b.size
        };
        match (self, resource) {
            (Self::Buffer(held), wgpu::BindingResource::Buffer(b)) => same(held, b),
            (Self::Buffers(held), wgpu::BindingResource::BufferArray(bs)) => {
                held.len() == bs.len() && held.iter().zip(*bs).all(|(held, b)| same(held, b))
            }
            (Self::Sampler(held), wgpu::BindingResource::Sampler(s)) => held == *s,
            (Self::Samplers(held), wgpu::BindingResource::SamplerArray(ss)) => {
                held.iter().eq(ss.iter().copied())
            }
            (Self::View(held), wgpu::BindingResource::TextureView(v)) => held == *v,
            (Self::Views(held), wgpu::BindingResource::TextureViewArray(vs)) => {
                held.iter().eq(vs.iter().copied())
            }
            (Self::Tlas(held), wgpu::BindingResource::AccelerationStructure(t)) => held == *t,
            (Self::Tlases(held), wgpu::BindingResource::AccelerationStructureArray(ts)) => {
                held.iter().eq(ts.iter().copied())
            }
            _ => false,
        }
    }
}

impl GroupKey {
    /// Whether a bind group of this key is what `desc` describes. Making
    /// another key to compare would copy every resource array, and a TLAS's
    /// list of instances.
    pub(crate) fn describes(&self, desc: &wgpu::BindGroupDescriptor<'_>) -> bool {
        self.layout == *desc.layout
            && self.entries.len() == desc.entries.len()
            && (self.entries.iter().zip(desc.entries))
                .all(|((binding, bound), e)| *binding == e.binding && bound.is(&e.resource))
    }

    /// Whether it binds a buffer `gone` names.
    fn binds(&self, gone: &impl Fn(&wgpu::Buffer) -> bool) -> bool {
        self.entries.iter().any(|(_, bound)| match bound {
            Bound::Buffer(binding) => gone(&binding.buffer),
            Bound::Buffers(bindings) => bindings.iter().any(|b| gone(&b.buffer)),
            _ => false,
        })
    }
}

impl Caches {
    fn release(&mut self, replaced: &HashSet<&wgpu::Texture>, old_sizes: &[[u32; 2]]) {
        let before = self.groups.len() + self.views.len();
        self.drop_over(|texture| replaced.contains(texture));
        if before == self.groups.len() + self.views.len() {
            return;
        }
        let writable =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::STORAGE_BINDING;
        self.drop_over(|texture| {
            texture.usage().intersects(writable)
                && old_sizes.contains(&[texture.width(), texture.height()])
        });
    }

    /// Drops the bind groups and views over a texture `gone` names.
    fn drop_over(&mut self, gone: impl Fn(&wgpu::Texture) -> bool) {
        self.groups.retain(|_, held| {
            !held.value.0.entries.iter().any(|(_, bound)| match bound {
                Bound::View(view) => gone(view.texture()),
                Bound::Views(views) => views.iter().any(|view| gone(view.texture())),
                _ => false,
            })
        });
        self.views.retain(|key, _| !gone(&key.texture));
    }
}

/// In a full map, the least recently used half goes.
fn make_room<K: Hash + Eq, V>(map: &mut HashMap<K, Entry<V>>) {
    if map.len() < MAX_ENTRIES {
        return;
    }
    let mut used: Vec<u64> = map.values().map(|e| e.used).collect();
    let (_, median, _) = used.select_nth_unstable(map.len() / 2);
    let cut = *median;
    map.retain(|_, e| e.used > cut);
}

fn get<K: Hash + Eq, V: Clone>(
    map: &mut HashMap<K, Entry<V>>,
    frame: u64,
    key: K,
    make: impl FnOnce() -> V,
) -> (V, bool) {
    if let Some(entry) = map.get_mut(&key) {
        entry.used = frame;
        return (entry.value.clone(), false);
    }
    make_room(map);
    let value = make();
    map.insert(
        key,
        Entry {
            value: value.clone(),
            used: frame,
        },
    );
    (value, true)
}

/// The hash of what `desc` binds, by identity, without a copy of it: a copy
/// counts a reference up and down on every resource, which other threads
/// finishing encoders do to the same ones. `None` as for [`group_key`].
fn group_hash(state: &impl BuildHasher, desc: &wgpu::BindGroupDescriptor<'_>) -> Option<u64> {
    let mut hasher = state.build_hasher();
    let buffer = |b: &wgpu::BufferBinding<'_>, hasher: &mut _| {
        b.buffer.hash(hasher);
        (b.offset, b.size).hash(hasher);
    };
    desc.layout.hash(&mut hasher);
    for entry in desc.entries {
        entry.binding.hash(&mut hasher);
        match &entry.resource {
            wgpu::BindingResource::Buffer(b) => buffer(b, &mut hasher),
            wgpu::BindingResource::BufferArray(bs) => {
                bs.iter().for_each(|b| buffer(b, &mut hasher));
            }
            wgpu::BindingResource::Sampler(s) => s.hash(&mut hasher),
            wgpu::BindingResource::SamplerArray(ss) => ss.hash(&mut hasher),
            wgpu::BindingResource::TextureView(v) => v.hash(&mut hasher),
            wgpu::BindingResource::TextureViewArray(vs) => vs.hash(&mut hasher),
            wgpu::BindingResource::AccelerationStructure(t) => t.hash(&mut hasher),
            wgpu::BindingResource::AccelerationStructureArray(ts) => ts.hash(&mut hasher),
            _ => return None,
        }
    }
    Some(hasher.finish())
}

/// What `desc` binds, by identity; `None` over external textures, which are
/// never kept.
pub(crate) fn group_key(desc: &wgpu::BindGroupDescriptor<'_>) -> Option<GroupKey> {
    let binding = |b: &wgpu::BufferBinding<'_>| Binding {
        buffer: b.buffer.clone(),
        offset: b.offset,
        size: b.size,
    };
    let entries: Option<Vec<(u32, Bound)>> = desc
        .entries
        .iter()
        .map(|entry| {
            let bound = match &entry.resource {
                wgpu::BindingResource::Buffer(b) => Bound::Buffer(binding(b)),
                wgpu::BindingResource::BufferArray(bs) => {
                    Bound::Buffers(bs.iter().map(binding).collect())
                }
                wgpu::BindingResource::Sampler(s) => Bound::Sampler((*s).clone()),
                wgpu::BindingResource::SamplerArray(ss) => {
                    Bound::Samplers(ss.iter().map(|s| (*s).clone()).collect())
                }
                wgpu::BindingResource::TextureView(v) => Bound::View((*v).clone()),
                wgpu::BindingResource::TextureViewArray(vs) => {
                    Bound::Views(vs.iter().map(|v| (*v).clone()).collect())
                }
                wgpu::BindingResource::AccelerationStructure(t) => Bound::Tlas((*t).clone()),
                wgpu::BindingResource::AccelerationStructureArray(ts) => {
                    Bound::Tlases(ts.iter().map(|t| (*t).clone()).collect())
                }
                // External textures (and anything newer) are not cached.
                _ => return None,
            };
            Some((entry.binding, bound))
        })
        .collect();
    Some(GroupKey {
        layout: desc.layout.clone(),
        entries: entries?,
    })
}

/// What a [`BindGroupSlot`] holds: the bind group and what it binds.
pub(crate) type HeldGroup = (GroupKey, wgpu::BindGroup);

/// One binding site's bind group: made when what it binds changes, the one it
/// replaces dropped at once (so it goes as soon as the GPU is done with it), and
/// dropped without being asked for when a buffer it binds is replaced
/// ([`release_replaced_buffer`]).
pub struct BindGroupSlot {
    held: Arc<Mutex<Option<HeldGroup>>>,
    created: AtomicU64,
}

impl Default for BindGroupSlot {
    fn default() -> Self {
        let held = Arc::default();
        let mut all = lock(&crate::runtime::shared().bind_group_slots);
        all.retain(|slot| slot.strong_count() > 0);
        all.push(Arc::downgrade(&held));
        Self {
            held,
            created: Default::default(),
        }
    }
}

impl BindGroupSlot {
    /// The bind group `desc` describes: the held one when it binds the same.
    pub fn get(
        &self,
        device: &wgpu::Device,
        desc: &wgpu::BindGroupDescriptor<'_>,
    ) -> wgpu::BindGroup {
        let mut held = lock(&self.held);
        if let Some((_, group)) = held.as_ref().filter(|(bound, _)| bound.describes(desc)) {
            return group.clone();
        }
        let Some(key) = group_key(desc) else {
            return device.create_bind_group(desc);
        };
        *held = None;
        let group = device.create_bind_group(desc);
        self.created.fetch_add(1, Ordering::Relaxed);
        *held = Some((key, group.clone()));
        group
    }

    /// The bind group it holds now, for a second use in the frame that asked
    /// for it. A site that kept the group itself would keep what it binds past
    /// a buffer's replacement.
    pub fn held(&self) -> Option<wgpu::BindGroup> {
        lock(&self.held).as_ref().map(|(_, group)| group.clone())
    }

    /// [`Self::get`] for whole buffers, `buffers[i]` at binding `i`.
    pub fn buffers(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        buffers: &[&wgpu::Buffer],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        self.get(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            },
        )
    }

    /// Bind groups made so far.
    pub fn created(&self) -> u64 {
        self.created.load(Ordering::Relaxed)
    }

    /// Whether it holds one now.
    pub fn is_empty(&self) -> bool {
        lock(&self.held).is_none()
    }
}

impl GpuCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Caches> {
        lock(&self.caches)
    }

    /// The bind group `desc` describes: the cached one when the same layout
    /// binds the same resources, else a new one (cached). Bind groups over
    /// external textures are never cached.
    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        desc: &wgpu::BindGroupDescriptor<'_>,
    ) -> wgpu::BindGroup {
        let mut caches = self.lock();
        let Some(hash) = group_hash(caches.groups.hasher(), desc) else {
            return device.create_bind_group(desc);
        };
        let frame = caches.frame;
        if let Some(entry) = caches.groups.get_mut(&hash) {
            let (key, group) = &entry.value;
            if key.describes(desc) {
                entry.used = frame;
                return group.clone();
            }
        }
        let group = device.create_bind_group(desc);
        if let Some(key) = group_key(desc) {
            make_room(&mut caches.groups);
            let value = (key, group.clone());
            caches.groups.insert(hash, Entry { value, used: frame });
        }
        caches.created.bind_groups += 1;
        group
    }

    /// The whole-texture view of `texture` (`view_with` the default
    /// descriptor).
    pub fn view(&self, texture: &wgpu::Texture) -> wgpu::TextureView {
        self.view_with(texture, &Default::default())
    }

    /// The view `desc` describes of `texture`: cached by the texture and the
    /// descriptor (its label is the first view's).
    pub fn view_with(
        &self,
        texture: &wgpu::Texture,
        desc: &wgpu::TextureViewDescriptor<'_>,
    ) -> wgpu::TextureView {
        let key = ViewKey {
            texture: texture.clone(),
            format: desc.format,
            dimension: desc.dimension,
            usage: desc.usage,
            aspect: desc.aspect,
            mips: (desc.base_mip_level, desc.mip_level_count),
            layers: (desc.base_array_layer, desc.array_layer_count),
        };
        let mut caches = self.lock();
        let frame = caches.frame;
        let (view, made) = get(&mut caches.views, frame, key, || texture.create_view(desc));
        caches.created.views += u64::from(made);
        view
    }

    /// A buffer holding `desc.contents`: immutable ones (neither `COPY_DST`
    /// nor mappable) up to 4 KiB are shared by contents and usage, others are
    /// new.
    pub fn buffer_init(
        &self,
        device: &wgpu::Device,
        desc: &wgpu::util::BufferInitDescriptor<'_>,
    ) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        let writable = wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::MAP_READ
            | wgpu::BufferUsages::MAP_WRITE;
        if desc.usage.intersects(writable) || desc.contents.len() > MAX_SHARED_BYTES {
            return device.create_buffer_init(desc);
        }
        let key = BufferKey {
            usage: desc.usage,
            contents: desc.contents.to_vec(),
        };
        let mut caches = self.lock();
        let frame = caches.frame;
        let (buffer, made) = get(&mut caches.buffers, frame, key, || {
            device.create_buffer_init(desc)
        });
        caches.created.buffers += u64::from(made);
        buffer
    }

    /// The owner's frame ended: entries unused for [`KEEP_FRAMES`] frames
    /// are dropped, releasing what they held.
    pub fn end_frame(&self) {
        let mut caches = self.lock();
        caches.frame += 1;
        let frame = caches.frame;
        let alive = |used: u64| frame - used <= KEEP_FRAMES;
        caches.groups.retain(|_, e| alive(e.used));
        caches.views.retain(|_, e| alive(e.used));
        caches.buffers.retain(|_, e| alive(e.used));
    }

    /// Drop every entry now (the owner replaced what it binds wholesale).
    pub fn clear(&self) {
        let mut caches = self.lock();
        caches.groups.clear();
        caches.views.clear();
        caches.buffers.clear();
    }

    /// Objects created so far.
    pub fn created(&self) -> Created {
        self.lock().created
    }

    /// Entries held now.
    pub fn len(&self) -> usize {
        let caches = self.lock();
        caches.groups.len() + caches.views.len() + caches.buffers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// `MAP_READ | COPY_DST` buffers by power-of-two size, handed out as
/// [`PooledBuffer`]s that come back to the pool when dropped (unmapped).
/// Clones share the pool.
#[derive(Clone)]
pub struct ReadbackPool {
    label: &'static str,
    free: Arc<Mutex<HashMap<u64, Vec<wgpu::Buffer>>>>,
}

/// Free buffers kept per size: readbacks in flight at once.
const POOL_PER_SIZE: usize = 8;

impl ReadbackPool {
    pub fn new(label: &'static str) -> Self {
        Self {
            label,
            free: Default::default(),
        }
    }

    /// A buffer of at least `size` bytes.
    pub fn get(&self, device: &wgpu::Device, size: u64) -> PooledBuffer {
        let size = size.max(wgpu::MAP_ALIGNMENT).next_power_of_two();
        let reused = self
            .free
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get_mut(&size)
            .and_then(Vec::pop);
        let buffer = reused.unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        PooledBuffer {
            buffer: Some(buffer),
            pool: self.free.clone(),
            state: Default::default(),
        }
    }
}

/// A [`ReadbackPool`] buffer: back to the pool (unmapped) when dropped.
/// Map it with [`map_read`](Self::map_read), which tracks whether it is
/// mapped (wgpu does not say, and unmapping an unmapped buffer is an error).
pub struct PooledBuffer {
    buffer: Option<wgpu::Buffer>,
    pool: Arc<Mutex<HashMap<u64, Vec<wgpu::Buffer>>>>,
    state: Arc<std::sync::atomic::AtomicU8>,
}

const IDLE: u8 = 0;
const PENDING: u8 = 1;
const MAPPED: u8 = 2;

impl PooledBuffer {
    /// Map the whole buffer for reading; `ready` is set once it is mapped.
    pub fn map_read(&self, ready: Arc<std::sync::atomic::AtomicBool>) {
        self.state.store(PENDING, Ordering::Release);
        let state = self.state.clone();
        self.slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let mapped = result.is_ok();
                state.store(if mapped { MAPPED } else { IDLE }, Ordering::Release);
                if mapped {
                    ready.store(true, Ordering::Release);
                }
            });
    }

    /// Unmap it if mapped (shadows `wgpu::Buffer::unmap`, which errors on an
    /// unmapped buffer).
    pub fn unmap(&self) {
        if self
            .state
            .compare_exchange(MAPPED, IDLE, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            (**self).unmap();
        }
    }
}

impl std::ops::Deref for PooledBuffer {
    type Target = wgpu::Buffer;

    fn deref(&self) -> &wgpu::Buffer {
        self.buffer.as_ref().expect("held until dropped")
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        // A buffer whose map is still pending is not reused; a mapped one
        // is unmapped, and the next copy into it is queued after the last.
        match self.state.load(std::sync::atomic::Ordering::Acquire) {
            PENDING => return,
            MAPPED => buffer.unmap(),
            _ => {}
        }
        let mut free = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        let list = free.entry(buffer.size()).or_default();
        if list.len() < POOL_PER_SIZE {
            list.push(buffer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        pollster::block_on(adapter.request_device(&Default::default())).ok()
    }

    fn storage(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        })
    }

    fn group(
        cache: &GpuCache,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        cache.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            },
        )
    }

    fn allocated(device: &wgpu::Device) -> Option<u64> {
        device
            .generate_allocator_report()
            .map(|r| r.total_allocated_bytes)
    }

    /// A thread looks a pool up, another grows it, then the first binds what it
    /// looked up: its frame end lets that group go.
    #[test]
    fn a_group_bound_after_its_buffer_was_replaced_goes_at_the_frame_end() {
        let Some((device, _queue)) = gpu() else {
            return;
        };
        let (cache, slot) = (GpuCache::new(), BindGroupSlot::default());
        let layout = layout(&device);
        let (old, kept) = (storage(&device, 64), storage(&device, 64));
        let mut seen = 0;
        release_late_binds(&mut seen);

        group(&cache, &device, &layout, &kept);
        release_replaced_buffer(&old);
        // The late bind: the notice has already gone out.
        group(&cache, &device, &layout, &old);
        slot.buffers(&device, &layout, "late", &[&old]);
        assert_eq!(cache.len(), 2);
        assert!(!slot.is_empty());

        release_late_binds(&mut seen);
        assert_eq!(cache.len(), 1, "only the group over the old buffer goes");
        assert!(slot.is_empty());
        // Nothing new: nothing is looked at.
        release_late_binds(&mut seen);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn the_replaced_log_forgets_the_oldest_and_answers_once() {
        let log = ReplacedLog::default();
        let mut seen = 0;
        assert!(log.since(&mut seen).is_none());
        for identity in 0..REPLACED_KEPT as u64 + 3 {
            log.note(identity);
        }
        let new = log.since(&mut seen).unwrap();
        assert_eq!(new.len(), REPLACED_KEPT);
        assert!(!new.contains(&2) && new.contains(&3));
        assert!(log.since(&mut seen).is_none());
        log.note(7);
        assert_eq!(log.since(&mut seen).unwrap(), HashSet::from([7]));
    }

    #[test]
    fn frames_binding_the_same_resources_share_one_bind_group() {
        let Some((device, _queue)) = gpu() else {
            return;
        };
        let cache = GpuCache::new();
        let layout = layout(&device);
        let (a, b) = (storage(&device, 64), storage(&device, 64));
        let first = group(&cache, &device, &layout, &a);
        for _ in 0..20 {
            assert_eq!(group(&cache, &device, &layout, &a), first);
            cache.end_frame();
        }
        assert_ne!(group(&cache, &device, &layout, &b), first);
        // Another part of the same buffer is another group.
        let part = cache.bind_group(
            &device,
            &wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &a,
                        offset: 0,
                        size: wgpu::BufferSize::new(16),
                    }),
                }],
            },
        );
        assert_ne!(part, first);
        assert_eq!(group(&cache, &device, &layout, &a), first);
        assert_eq!(cache.created().bind_groups, 3);
        // The same contents, the same immutable buffer.
        let init = |contents: &[u8]| {
            cache.buffer_init(
                &device,
                &wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                },
            )
        };
        assert_eq!(init(&[1, 2, 3, 4]), init(&[1, 2, 3, 4]));
        assert_ne!(init(&[1, 2, 3, 4]), init(&[4, 3, 2, 1]));
    }

    #[test]
    fn a_slot_keeps_one_group_until_what_it_binds_changes() {
        let Some((device, _queue)) = gpu() else {
            return;
        };
        let layout = layout(&device);
        let (a, b) = (storage(&device, 64), storage(&device, 64));
        let slot = BindGroupSlot::default();
        let get = |buffer: &wgpu::Buffer| {
            slot.get(
                &device,
                &wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                },
            )
        };
        let first = get(&a);
        assert_eq!(get(&a), first);
        let second = get(&b);
        assert_ne!(second, first);
        assert_eq!(get(&b), second);
        assert_ne!(get(&a), first, "the replaced group was not kept");
    }

    /// Growth of what idle owners bound: every cache and slot lets go of the old
    /// buffer at once, and keeps the rest.
    #[test]
    fn a_replaced_buffer_is_released_by_owners_that_draw_nothing() {
        let Some((device, _queue)) = gpu() else {
            return;
        };
        let Some(before) = allocated(&device) else {
            return;
        };
        let layout = layout(&device);
        let (cache, slot, other) = (
            GpuCache::new(),
            BindGroupSlot::default(),
            BindGroupSlot::default(),
        );
        let small = storage(&device, 64);
        let kept = other.buffers(&device, &layout, "kept", &[&small]);
        group(&cache, &device, &layout, &small);
        let mut pool = storage(&device, 32 << 20);
        for _ in 0..4 {
            group(&cache, &device, &layout, &pool);
            slot.buffers(&device, &layout, "pool", &[&pool]);
            let old = std::mem::replace(&mut pool, storage(&device, 32 << 20));
            release_replaced_buffer(&old);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert!(slot.is_empty());
        assert_eq!(cache.len(), 1, "the entry over the small buffer stays");
        assert_eq!(other.buffers(&device, &layout, "kept", &[&small]), kept);
        assert_eq!((slot.created(), other.created()), (4, 1));
        assert!(
            allocated(&device).unwrap() < before + (33 << 20),
            "one pool is left"
        );
    }

    /// A resource its owner dropped is released a few frames later.
    #[test]
    fn replaced_resources_are_released_after_a_few_frames() {
        let Some((device, _queue)) = gpu() else {
            return;
        };
        let Some(before) = allocated(&device) else {
            return;
        };
        let cache = GpuCache::new();
        let layout = layout(&device);
        let big = storage(&device, 64 << 20);
        group(&cache, &device, &layout, &big);
        drop(big);
        assert!(
            allocated(&device).unwrap() >= before + (64 << 20),
            "the cache keeps it for now"
        );
        for _ in 0..=KEEP_FRAMES {
            cache.end_frame();
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert!(cache.is_empty());
        assert!(
            allocated(&device).unwrap() < before + (1 << 20),
            "released once the entry expired"
        );
    }

    /// An owner that replaces what it binds clears the cache: the old
    /// resources go at once, not after the keep window.
    #[test]
    fn a_cleared_cache_releases_at_once() {
        let Some((device, _queue)) = gpu() else {
            return;
        };
        let Some(before) = allocated(&device) else {
            return;
        };
        let cache = GpuCache::new();
        let layout = layout(&device);
        let big = storage(&device, 64 << 20);
        group(&cache, &device, &layout, &big);
        drop(big);
        cache.clear();
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert!(allocated(&device).unwrap() < before + (1 << 20));
    }

    /// Devices made and dropped one after another in one process, each with
    /// its owners' caches (a test suite's worlds): nothing outlives them.
    #[test]
    fn caches_go_with_their_owners_and_devices() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        // Held by each device's lost callback, so it goes when the device does,
        // and a device goes only after every resource made from it.
        let mut live = Vec::new();
        for _ in 0..4 {
            let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default()))
            else {
                return;
            };
            let Ok((device, _queue)) =
                pollster::block_on(adapter.request_device(&Default::default()))
            else {
                return;
            };
            let alive = std::sync::Arc::new(());
            live.push(std::sync::Arc::downgrade(&alive));
            device.set_device_lost_callback(move |_, _| _ = &alive);
            let cache = GpuCache::new();
            let layout = layout(&device);
            let buffer = storage(&device, 16 << 20);
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 512,
                    height: 512,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            for _ in 0..8 {
                group(&cache, &device, &layout, &buffer);
                cache.view(&texture);
                cache.end_frame();
            }
            // Cache, resources and device dropped, in no particular order.
        }
        assert_eq!(
            live.iter()
                .filter(|device| device.strong_count() > 0)
                .count(),
            0
        );
    }

    fn target(device: &wgpu::Device, size: u32, usage: wgpu::TextureUsages) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    /// A resize drops what was bound over the replaced targets and the owner's
    /// own old-sized ones, and nothing that does not depend on the size.
    #[test]
    fn a_resize_releases_old_targets_and_keeps_the_rest() {
        let Some((device, _queue)) = gpu() else {
            return;
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let frame = target(&device, 64, attachment);
        let history = target(&device, 64, attachment);
        let table = target(&device, 16, wgpu::TextureUsages::STORAGE_BINDING);
        let asset = target(&device, 64, wgpu::TextureUsages::COPY_DST);
        let layout = layout(&device);
        let buffer = storage(&device, 64);

        let owner = GpuCache::new();
        for texture in [&frame, &history, &table, &asset] {
            owner.view(texture);
        }
        group(&owner, &device, &layout, &buffer);
        // An owner that bound none of the replaced targets keeps its own,
        // whatever their size.
        let other = GpuCache::new();
        other.view(&history);

        release_replaced(&[frame], &[[64, 64]]);
        assert_eq!(owner.len(), 3, "the table, the asset and the buffer group");
        assert_eq!(other.len(), 1);
        let made = owner.created();
        owner.view(&table);
        owner.view(&asset);
        group(&owner, &device, &layout, &buffer);
        assert_eq!(owner.created(), made);
    }

    /// Two sizes drawn in turn through one owner (two views, two eyes) are
    /// each made once: only a replaced target drops its entries.
    #[test]
    fn alternating_sizes_are_not_made_again() {
        let Some((device, _queue)) = gpu() else {
            return;
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let large = target(&device, 64, attachment);
        let small = target(&device, 32, attachment);
        let cache = GpuCache::new();
        for _ in 0..50 {
            for texture in [&large, &small] {
                cache.view(texture);
                cache.end_frame();
            }
        }
        assert_eq!(cache.created().views, 2);
        // Another renderer's resize, even from the same size.
        release_replaced(&[target(&device, 64, attachment)], &[[64, 64]]);
        cache.view(&large);
        cache.view(&small);
        assert_eq!(cache.created().views, 2);
    }

    #[test]
    fn readback_buffers_come_back_to_the_pool() {
        let Some((device, queue)) = gpu() else { return };
        let pool = ReadbackPool::new("test readback");
        let first = pool.get(&device, 100);
        let id = (*first).clone();
        drop(first);
        assert_eq!(*pool.get(&device, 120), id, "the same size class is reused");
        assert_ne!(*pool.get(&device, 1000), id);
        // Mapped, read, dropped with or without unmapping: reusable.
        for unmap in [true, false] {
            let buffer = pool.get(&device, 100);
            queue.submit([]);
            let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
            buffer.map_read(ready.clone());
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            assert!(ready.load(std::sync::atomic::Ordering::Acquire));
            drop(buffer.slice(..).get_mapped_range());
            if unmap {
                buffer.unmap();
            }
            drop(buffer);
            let again = pool.get(&device, 100);
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&again, 0, None);
            queue.submit([encoder.finish()]);
        }
    }
}
